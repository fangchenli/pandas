"""
The order in which the tables of several inner joins are joined.

Inner joins can be done in any order as long as no one sees the order of the rows
(``row_order.joins_in_any_order``) and no column changes its name. The joins next to one
another in a plan, also with filters and selections of columns between them, are taken
as one block: tables (any subplans), and classes of columns that the joins make equal.
If ``a = b`` and ``b = c`` then ``a`` can be joined with ``c`` too.

From each table one order is followed that takes, at each step, the table that leaves
the fewest rows of those that a key ties to the ones before. Of these orders and the
written one the cheapest is kept, and the written one unless another is clearly cheaper:
the numbers of rows are estimates (from samples, or from the footers of files), and an
order that someone wrote is often a good one.

What a join costs is the rows that it leaves, and, several times as dear, the rows that
go into a table of keys to look up: those of the right side that match (the others are
filtered first, see semijoin.py).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import (
    dataclass,
    field,
    replace,
)
import math
from typing import (
    TYPE_CHECKING,
    TypeAlias,
)

from pandas.lazy.expr import Expr
from pandas.lazy.expr_props import is_row_wise
from pandas.lazy.ir import FieldRef
from pandas.lazy.optimize.base import PlanVisitor
from pandas.lazy.optimize.filtered_keys import rows_in_range
from pandas.lazy.optimize.project_lift import selected_names
from pandas.lazy.optimize.row_order import joins_in_any_order
from pandas.lazy.optimize.utils import get_referenced_columns
from pandas.lazy.plan import (
    Aggregate,
    CSVSource,
    Filter,
    Join,
    ParquetSource,
    Project,
    join_merged_keys,
)
from pandas.lazy.walk import (
    each_node,
    reader_counts,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    from pandas.lazy.optimize.cardinality import ColumnStats
    from pandas.lazy.plan import LogicalPlan

# The rows of a table that cannot be estimated.
_DEFAULT_ROWS = 10_000

# Smaller tables are joined as written: the joins take less time than the estimates.
_MIN_REORDER_ROWS = 50_000

# Another order must cost less than this share of what the written one does.
_CONFIDENCE = 0.9

# A row in a table of keys costs as much as this number of rows that a join leaves.
_COST_OF_BUILDING = 3.0

# An order that starts with another table than the largest costs this much more.
# The rows of the first table go through all joins in batches, on all threads and
# without a table of keys; a large table on the right has to be held.
_LARGEST_NOT_FIRST = 2.0

# The counts of distinct values come from a sample: a join that is estimated to keep
# more than this share of the rows is taken to keep them all.
_KEEPS_ALL = 0.8

# An anti join keeps at least this share: that all keys match cannot be told from a
# sample, and the best place for a join depends on it.
_ANTI_KEEPS = 0.2

FILES = ParquetSource, CSVSource

# The order that was written: a table, or the two sides of a join.
_Tree: TypeAlias = "int | tuple[_Tree, _Tree]"


@dataclass
class _Block:
    """Inner joins next to one another, as tables and the columns made equal."""

    tables: list[LogicalPlan] = field(default_factory=list)
    # columns that are equal in the result, as (table, column)
    classes: list[set[tuple[int, str]]] = field(default_factory=list)
    names: list[frozenset[str]] = field(default_factory=list)
    # conditions between the joins, on columns of several tables
    filters: list[Expr] = field(default_factory=list)
    # columns selected above a join of the block
    selected: set[str] = field(default_factory=set)
    # names that a join gave to columns that both of its sides have
    renamed: set[str] = field(default_factory=set)

    def add(self, table: LogicalPlan) -> int:
        self.tables.append(table)
        self.names.append(frozenset(table.resolve_schema().names))
        return len(self.tables) - 1

    def equate(self, left: Iterable[int], a: str, right: Iterable[int], b: str) -> bool:
        """Make column ``a`` of the tables ``left`` equal to ``b`` of ``right``. False
        if there is none (a join gave the column another name)."""
        here = {(i, a) for i in left if a in self.names[i]}
        there = {(i, b) for i in right if b in self.names[i]}
        if not here or not there:
            return False
        members = here | there
        apart = []
        for known in self.classes:
            if known & members:
                members |= known
            else:
                apart.append(known)
        self.classes = [*apart, members]
        return True

    def select(self, tables: Iterable[int], kept: Iterable[str]) -> None:
        """Drop the columns of ``tables`` that are neither ``kept`` nor read by the
        joins and filters of the block."""
        read = {member for members in self.classes for member in members}
        self.selected.update(kept)
        needed = set(kept).union(*map(get_referenced_columns, self.filters))
        for i in tables:
            names = self.names[i]
            left = [
                name
                for name in self.tables[i].resolve_schema().names
                if name in names and (name in needed or (i, name) in read)
            ]
            if len(left) < len(names):
                columns = tuple(Expr(FieldRef(name)) for name in left)
                self.tables[i] = Project(self.tables[i], columns)
                self.names[i] = frozenset(left)

    def is_free(self) -> bool:
        """Whether every order gives the same columns, and keys can be joined with
        all others of their class."""
        read = self.selected.union(*map(get_referenced_columns, self.filters))
        if read & self.renamed:
            return False
        home: dict[str, int] = {}
        for k, members in enumerate(self.classes):
            types = {self.tables[i].resolve_schema()[name] for i, name in members}
            if len({table for table, _ in members}) < len(members) or len(types) > 1:
                return False
            for _, name in members:
                if home.setdefault(name, k) != k:
                    return False
        seen: set[str] = set()
        for names in self.names:
            others = names - home.keys()
            if others & seen:
                return False
            seen |= others
        # a name of a key is also not the name of another table's other column
        return all(
            (i, name) in self.classes[k]
            for name, k in home.items()
            for i, names in enumerate(self.names)
            if name in names
        )


class _Estimates:
    """Rows and costs of the joins of a block."""

    def __init__(
        self,
        block: _Block,
        rows: dict[int, float] | None = None,
        counted: bool = False,
    ) -> None:
        self.block = block
        # whether the rows that a filter leaves of a small table are counted
        self._counted = counted
        # those of tables, where they are known
        self._rows: dict[int, float] = rows or {}
        self._growths: dict[tuple[int, tuple[tuple[int, str], ...]], float] = {}
        self._known: dict[tuple[int, str], ColumnStats | None] = {}
        # for each table its keys, with the class of each
        self._keys: list[list[tuple[str, int]]] = [[] for _ in block.tables]
        for k, members in enumerate(block.classes):
            for table, name in sorted(members):
                self._keys[table].append((name, k))

    def rows(self, table: int) -> float:
        """The estimated rows of ``table``."""
        if table not in self._rows:
            plan = self.block.tables[table]
            self._rows[table] = rows_of_joins(plan) or _rows(plan)
        return self._rows[table]

    def pairs(self, joined: Iterable[int], table: int) -> list[tuple[int, str, str]]:
        """The keys that tie ``table`` to those ``joined``: (table, column there,
        column here)."""
        found = {}
        for name, k in self._keys[table]:
            there = [m for m in self.block.classes[k] if m[0] in joined]
            if there:
                found[name] = there
        # a table that has all keys is better than one for each: their combinations
        # are those of its rows
        shared = Counter(i for there in found.values() for i, _ in there)
        out = []
        for name, there in found.items():
            # (a column of the same name, if there is one, becomes one with it)
            i, other = min(
                there,
                key=lambda m: (
                    m[1] != name,
                    -shared[m[0]],
                    # (of two tables with several keys the shorter: this one is then
                    # filtered by the keys that it has)
                    self.rows(m[0]) if len(found) > 1 else 0,
                    m,
                ),
            )
            out.append((i, other, name))
        return out

    def growth(self, joined: Iterable[int], table: int) -> float | None:
        """Rows after joining ``table`` for each row before; None without a key."""
        pairs = self.pairs(joined, table)
        if not pairs:
            return None
        key = (table, tuple((i, name) for i, name, _ in pairs))
        if key not in self._growths:
            self._growths[key] = self._estimate(table, pairs)
        return self._growths[key]

    def _estimate(self, table: int, pairs: list[tuple[int, str, str]]) -> float:
        most, here, there = 1, 1, 1
        rows = self.rows(table)
        homes = set()
        for i, other, name in pairs:
            a, b = self._distinct(i, other), self._distinct(table, name)
            in_a, in_b = self._shares_in_common(i, other, table, name)
            a, b = max(1, int(a * in_a)), max(1, int(b * in_b))
            rows = min(rows, self._rows_in_range(i, other, table, name, in_b))
            most, here, there = max(most, a, b), here * b, there * a
            homes.add(i)
        if len(pairs) > 1:
            # no more combinations than a table has rows
            here = min(here, self._all_rows(table, pairs[0][2]))
            if len(homes) == 1:
                there = min(there, self._all_rows(homes.pop(), pairs[0][1]))
            # (if each row of the smaller table has a combination of its own, the
            # larger one may repeat them, or have others: between both)
            most = max(most, round(math.sqrt(here * there)))
        growth = rows / most
        return 1.0 if _KEEPS_ALL < growth < 1 / _KEEPS_ALL else growth

    def _statistics(self, table: int, name: str) -> ColumnStats | None:
        key = (table, name)
        if key not in self._known:
            self._known[key] = self.block.tables[table].column_statistics(name)
        return self._known[key]

    def _distinct(self, table: int, name: str) -> int:
        """The number of distinct values of a column before any filter."""
        stats = self._statistics(table, name)
        # a guess where it is not known: each value ten times
        guess = max(1, self._all_rows(table, name) // 10)
        return (stats.ndv if stats is not None else None) or guess

    def share_of_firsts(self, table: int) -> float:
        """The share of the rows of ``table`` that are the first with their keys."""
        values = 1
        for name, _ in self._keys[table]:
            stats = self._statistics(table, name)
            if stats is None or stats.ndv is None:
                return 1.0
            values *= max(1, stats.ndv)
        return min(1.0, values / self.rows(table))

    def _rows_in_range(
        self, i: int, other: str, table: int, name: str, share: float
    ) -> int:
        """The rows of ``table`` whose key is among the ``share`` of its values that
        ``other`` of table ``i`` has too. If a filter leaves few rows, those may be
        spread over all values or all be among them (the days of one year): the
        geometric mean of both is taken, if they are not ``counted``."""
        everything = self._all_rows(table, name) * share
        rows = self.rows(table)
        stats = self._statistics(i, other) if self._counted else None
        low, high = (stats.min_val, stats.max_val) if stats else (None, None)
        if low is not None and high is not None:
            found = rows_in_range(self.block.tables[table], name, low, high)
            if found is not None:
                return max(1, found)
        return max(1, round(math.sqrt(min(rows, everything) * rows * share)))

    def _all_rows(self, table: int, name: str) -> int:
        """The rows of ``table`` before any filter."""
        stats = self._statistics(table, name)
        if stats is not None and stats.row_count:
            # (fewer than ``_rows_of_table`` found for the groups of a chain of joins;
            # not ``rows``, which would count each join below over and over)
            return max(stats.row_count, int(self._rows.get(table, 0)))
        return all_rows(self.block.tables[table])

    def _shares_in_common(self, i: int, a: str, j: int, b: str) -> tuple[float, float]:
        """The shares of the values of two columns that lie in the range of both: a
        table of all dates has many outside the years of the sales."""
        ranges = []
        for table, name in ((i, a), (j, b)):
            stats = self._statistics(table, name)
            if stats is None or stats.min_val is None or stats.max_val is None:
                return 1.0, 1.0
            ranges.append((stats.min_val, stats.max_val))
        (low, high), (other_low, other_high) = ranges
        if not all(map(math.isfinite, (low, high, other_low, other_high))):
            return 1.0, 1.0
        width = min(high, other_high) - max(low, other_low) + 1
        if width < 1:
            return 1.0, 1.0
        return width / (high - low + 1), width / (other_high - other_low + 1)

    def from_table(self, first: int) -> tuple[list[int], float] | None:
        """The order that starts with ``first`` and its cost; None if the tables are
        not all tied by keys."""
        order, joined = [first], {first}
        left = set(range(len(self.block.tables))) - joined
        rows, cost = float(self.rows(first)), 0.0
        while left:
            best = None
            for table in left:
                growth = self.growth(joined, table)
                if growth is None:
                    continue
                candidate = (growth, self.rows(table), table)
                if best is None or candidate < best:
                    best = candidate
            if best is None:
                return None
            growth, size, table = best
            rows = max(1.0, rows * growth)
            cost += _cost(rows, size)
            order.append(table)
            joined.add(table)
            left.remove(table)
        return order, cost

    def of_tree(self, tree: _Tree) -> tuple[set[int], float, float]:
        """The tables, rows and cost of the joins as they were written."""
        if isinstance(tree, int):
            return {tree}, float(self.rows(tree)), 0.0
        (tables, rows, cost), (others, size, more) = map(self.of_tree, tree)
        growths = [(self.growth(tables, table), table) for table in others]
        tied = [(growth, table) for growth, table in growths if growth is not None]
        # (a key of several tables on the right is counted once, for the smallest)
        used: set[int] = set()
        rows *= size
        for growth, table in sorted(tied):
            classes = {k for _, k in self._keys[table]}
            if not classes <= used:
                rows *= growth / self.rows(table)
            used |= classes
        rows = max(1.0, rows)
        return tables | others, rows, cost + more + _cost(rows, size)


def _cost(rows: float, size: float) -> float:
    """What a join costs that leaves ``rows``, with ``size`` rows on its right."""
    return rows + _COST_OF_BUILDING * min(rows, size)


def _rows(plan: LogicalPlan) -> int:
    return max(1, plan.estimate_row_count() or _DEFAULT_ROWS)


def _table_of(plan: LogicalPlan) -> LogicalPlan:
    """What is below the filters of ``plan``, also semi and anti joins."""
    while True:
        if isinstance(plan, (Filter, Project)):
            plan = plan.input
        elif isinstance(plan, Join) and plan.how in ("semi", "anti"):
            plan = plan.left
        else:
            return plan


def all_rows(plan: LogicalPlan) -> int:
    """The rows of ``plan`` before any filter, also one by a semi or anti join."""
    plan = _table_of(plan)
    if isinstance(plan, FILES) and plan.predicate is not None:
        plan = replace(plan, predicate=None)
    return _rows(plan)


class JoinReorder(PlanVisitor):
    """Put blocks of inner joins in the order that is estimated to cost least."""

    def optimize(self, plan: LogicalPlan) -> LogicalPlan:
        if sum(isinstance(node, Join) for node in each_node(plan)) < 2:
            return plan
        self._visit_memo = {}
        self._in_any_order = joins_in_any_order(plan)
        # joins that are part of the block of another
        self._as_written: set[int] = set()
        self._readers = reader_counts(plan)
        return self.visit(plan)

    def visit_join(self, plan: Join) -> LogicalPlan:
        return self._reordered(plan, plan) or self.over_visited(plan)

    def visit_filter(self, plan: Filter) -> LogicalPlan:
        # (its condition may go below some of the joins in their new order)
        node: LogicalPlan = plan
        n_filters = 0
        while self._readers[id(node)] < 2:
            if isinstance(node, Filter) and is_row_wise(node.predicate._ir):
                n_filters += 1
            elif not isinstance(node, Project) or selected_names(node) is None:
                break
            node = node.input
        found = None
        if isinstance(node, Join) and self._readers[id(node)] < 2:
            found = self._reordered(plan, node, n_filters)
        return found or self.over_visited(plan)

    def _reordered(
        self, plan: LogicalPlan, join: Join, n_filters: int = 0
    ) -> LogicalPlan | None:
        """``plan``, which has ``n_filters`` filters above ``join``, with the joins of
        its block in another order; None if they stay, or no filter goes below one."""
        free = id(join) in self._in_any_order and id(join) not in self._as_written
        if join.how != "inner" or not free:
            return None
        block = _Block()
        as_written = set(self._as_written)
        if n_filters:
            tree = self._collect(plan, block)
            # others between the joins take the chain of joins apart already: one more
            # that keeps most rows would do so again
            if len(block.filters) > n_filters:
                self._as_written = as_written  # (the joins are visited without them)
                return None
        else:
            tree = self._collect_join(join, block)
        block.selected.update(plan.resolve_schema().names)
        if tree is None or len(block.tables) < 3 or not block.is_free():
            return None
        rows = {i: _rows_of_table(table) for i, table in enumerate(block.tables)}
        estimates = _Estimates(block, rows)
        order = _best_order(estimates, tree)
        if order is None:
            return None
        if n_filters:
            names = {name for table in order[:-1] for name in block.names[table]}
            if not any(get_referenced_columns(f) <= names for f in block.filters):
                self._as_written = as_written
                return None
        return _with_columns_of(plan, _joined(estimates, order))

    def _collect(self, plan: LogicalPlan, block: _Block) -> _Tree | None:
        """Add the tables and keys below ``plan`` to ``block``."""
        # (a join that others read as well is done once, and is a table here)
        filters: list[Expr] = []
        kept: tuple[str, ...] | None = None
        node = plan
        while self._readers[id(node)] < 2:
            if isinstance(node, Filter) and is_row_wise(node.predicate._ir):
                filters.append(node.predicate)
                node = node.input
                continue
            if isinstance(node, Project):
                names = selected_names(node)
                if names is None:
                    break
                kept = kept or names
                node = node.input
                continue
            if isinstance(node, Join) and node.how == "inner":
                block.filters.extend(filters)
                first = len(block.tables)
                tree = self._collect_join(node, block)
                if kept is not None:
                    block.select(range(first, len(block.tables)), kept)
                return tree
            break
        return block.add(self.visit(plan))

    def _collect_join(self, plan: Join, block: _Block) -> _Tree | None:
        self._as_written.add(id(plan))
        keys = plan.key_pairs()
        block.renamed |= _renamed(plan)
        first = len(block.tables)
        left = self._collect(plan.left, block)
        middle = len(block.tables)
        right = self._collect(plan.right, block)
        if not keys or left is None or right is None:
            return None
        for a, b in keys:
            end = len(block.tables)
            if not block.equate(range(first, middle), a, range(middle, end), b):
                return None
        return left, right


class SemiJoinsLater(PlanVisitor):
    """A semi or anti join below an inner join that keeps fewer rows, above it instead.

    Both keep the rows of the left side in their order, so the result is the same.
    Not a semi join whose keys are read elsewhere too: they have then filtered the other
    side of the inner join already (semijoin.py), and it keeps no fewer rows.
    """

    def optimize(self, plan: LogicalPlan) -> LogicalPlan:
        self._readers = reader_counts(plan)
        self._stay: dict[int, LogicalPlan] = {}
        return super().optimize(plan)

    def visit_filter(self, plan: Filter) -> LogicalPlan:
        return self._stays_if_shared(plan)

    def visit_project(self, plan: Project) -> LogicalPlan:
        return self._stays_if_shared(plan)

    def _stays_if_shared(self, plan: Filter | Project) -> LogicalPlan:
        visited = self.over_visited(plan)
        if self._readers[id(plan)] > 1:
            self._stay[id(visited)] = visited
        return visited

    def visit_join(self, plan: Join) -> LogicalPlan:
        visited = self.over_visited(plan)
        if visited.how in ("semi", "anti"):
            if self._readers[id(plan)] > 1 or not self.may_move(plan):
                self._stay[id(visited)] = visited
            return visited
        return self._below(visited) if visited.how == "inner" else visited

    def may_move(self, semi: Join) -> bool:
        return self._readers[id(semi.right)] == 1

    def goes_first(self, inner: Join, semi: Join) -> bool:
        """Whether ``inner`` is done before ``semi``, which is on its left."""
        return _keeps_fewer(inner, semi)

    def _below(self, inner: Join) -> LogicalPlan:
        """``inner`` below the semi and anti joins on its left that keep more rows, and
        below the filters and selections of columns between them."""
        semi, tests = inner.left, []
        while id(semi) not in self._stay:
            if isinstance(semi, Filter) and is_row_wise(semi.predicate._ir):
                tests.append(semi.predicate)
            elif not isinstance(semi, Project) or selected_names(semi) is None:
                break
            semi = semi.input
        if (
            not isinstance(semi, Join)
            or semi.how not in ("semi", "anti")
            or id(semi) in self._stay
        ):
            return inner
        # the columns that must keep their names: those read above the join, and those
        # that were dropped before it
        kept = {name for name, _ in semi.key_pairs()}
        kept = kept.union(*map(get_referenced_columns, tests))
        kept |= set(semi.resolve_schema().names) - set(
            inner.left.resolve_schema().names
        )
        renamed = kept & set(inner.right.resolve_schema().names)
        if renamed - set(join_merged_keys(inner)) or not self.goes_first(inner, semi):
            return inner
        plan: LogicalPlan = replace(
            semi, left=self._below(replace(inner, left=semi.left))
        )
        for test in reversed(tests):
            plan = Filter(plan, test)
        return _with_columns_of(inner, plan)


def _keeps_fewer(inner: Join, semi: Join) -> bool:
    """Whether the rows of ``semi.left`` that match in ``inner`` are clearly fewer than
    those that ``semi`` keeps."""
    table = semi.left
    while isinstance(table, Join):
        table = table.left
    if all_rows(table) < _MIN_REORDER_ROWS:
        return False
    matched, found = (growth_of_join(semi.left, join) for join in (inner, semi))
    if matched is None or found is None:
        return False
    return matched < _CONFIDENCE * found


def drops_rows(left: LogicalPlan, join: Join) -> bool:
    """Whether ``join`` would leave clearly fewer rows than ``left`` has."""
    growth = growth_of_join(left, join)
    return growth is not None and growth < _CONFIDENCE


def growth_of_join(
    left: LogicalPlan, join: Join, counted: bool = False
) -> float | None:
    """The rows that ``join`` would give for each row of ``left``, if known."""
    block = _Block()
    block.add(left)
    block.add(join.right)
    for a, b in join.key_pairs():
        if not block.equate([0], a, [1], b):
            return None
    estimates = _Estimates(block, counted=counted)
    growth = estimates.growth([0], 1)
    if growth is None or join.how not in ("semi", "anti"):
        return growth
    matched = min(1.0, growth * estimates.share_of_firsts(1))
    return matched if join.how == "semi" else max(_ANTI_KEEPS, 1.0 - matched)


def rows_of_joins(plan: LogicalPlan, counted: bool = False) -> float | None:
    """The rows of a chain of joins, from the distinct keys of each; None if that is
    not known. (``estimate_row_count`` takes the smaller side of an inner join.)

    With ``counted``, small filtered tables are asked how many of their rows match
    (``rows_in_range``). Orders of joins do without: with all estimates six times too
    low they are as good."""
    if isinstance(plan, (Filter, Project)):
        rows = rows_of_joins(plan.input, counted)
        return rows and rows * _rows(plan) / _rows(plan.input)
    if not isinstance(plan, Join):
        return _rows(plan)
    if plan.how not in ("inner", "semi", "anti"):
        return None
    rows = rows_of_joins(plan.left, counted)
    growth = None if rows is None else growth_of_join(plan.left, plan, counted)
    if rows is None or growth is None:
        return None
    return max(1.0, rows * growth)


def _rows_of_table(plan: LogicalPlan) -> float:
    """The rows of a table of a block, which may be the groups of a chain of joins."""
    if isinstance(plan, (Filter, Project)):
        return _rows_of_table(plan.input) * _rows(plan) / _rows(plan.input)
    if isinstance(plan, Aggregate) and plan.group_by:
        rows = rows_of_joins(plan.input) or _rows(plan.input)
        return float(plan.groups_among(int(rows)))
    return rows_of_joins(plan) or _rows(plan)


def _renamed(plan: Join) -> set[str]:
    """The names with a suffix that ``plan`` gives to columns of both sides."""
    left, right = plan.left.resolve_schema().names, plan.right.resolve_schema().names
    both = set(left) & set(right) - set(join_merged_keys(plan))
    return {name + suffix for name in both for suffix in plan.suffix if suffix}


def _best_order(estimates: _Estimates, tree: _Tree) -> list[int] | None:
    """The order of the tables that costs clearly less than ``tree``, if any does."""
    block = estimates.block
    largest = max(map(estimates.rows, range(len(block.tables))))
    if max(largest, *map(all_rows, block.tables)) < _MIN_REORDER_ROWS:
        return None
    orders = [estimates.from_table(i) for i in range(len(block.tables))]
    found = [order for order in orders if order is not None]
    if not found:
        return None

    def weighed(first: int, cost: float) -> float:
        return cost * (1 if estimates.rows(first) == largest else _LARGEST_NOT_FIRST)

    cost, order = min((weighed(order[0], cost), order) for order, cost in found)
    _, _, written = estimates.of_tree(tree)
    first = tree
    while not isinstance(first, int):
        first = first[0]
    return order if cost < _CONFIDENCE * weighed(first, written) else None


def _with_columns_of(plan: LogicalPlan, joined: LogicalPlan) -> LogicalPlan:
    """``joined`` with the columns of ``plan`` in their order."""
    names = plan.resolve_schema().names
    if joined.resolve_schema().names == names:
        return joined
    return Project(joined, tuple(Expr(FieldRef(name)) for name in names))


def _inner_join(
    left: LogicalPlan, right: LogicalPlan, pairs: list[tuple[int, str, str]]
) -> Join:
    """A join of a block, whose order of rows is not seen."""
    left_keys = tuple(name for _, name, _ in pairs)
    right_keys = tuple(name for _, _, name in pairs)
    if left_keys == right_keys:
        return Join(left, right, on=left_keys, how="inner", any_order=True)
    return Join(
        left, right, left_on=left_keys, right_on=right_keys, how="inner", any_order=True
    )


def _joined(estimates: _Estimates, order: list[int]) -> LogicalPlan:
    """The tables joined in ``order``, each condition where its columns are there."""
    block = estimates.block
    names = set(block.names[order[0]])
    filters = [(get_referenced_columns(test), test) for test in block.filters]
    plan = block.tables[order[0]]
    done = order[:1]
    for table in order[1:]:
        plan = _inner_join(plan, block.tables[table], estimates.pairs(done, table))
        done.append(table)
        names |= block.names[table]
        for read, test in filters:
            if read <= names:
                plan = Filter(plan, test)
        filters = [each for each in filters if not each[0] <= names]
    return plan
