"""
Group-bys joined to one another: the smaller first, the larger only for its keys.

TPC-DS q74 groups the sales of the shops and those of the web by customer and year,
and joins the years of a customer::

    Join(inner, on customer)
      Filter(year = 2001)
        Aggregate(store sales, customers)
      Filter(year = 2001)
        Aggregate(web sales, customers)

One customer in twenty bought on the web in both years. The store sales are grouped for
these alone: their customers table keeps those that the groups of the web sales have
(by a semi join). A group of another customer has no match in the inner join.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import (
    dataclass,
    field,
)
import math
from typing import (
    TYPE_CHECKING,
    TypeAlias,
    TypeGuard,
)

from pandas.lazy.expr import Expr
from pandas.lazy.expr_props import is_row_wise
from pandas.lazy.ir import FieldRef
from pandas.lazy.optimize.base import PlanVisitor
from pandas.lazy.optimize.join_reorder import (
    all_rows,
    rows_of_joins,
)
from pandas.lazy.optimize.utils import (
    build_join_column_mapping,
    build_project_lineage,
    get_source_column_name,
    reads_no_star,
)
from pandas.lazy.plan import (
    Aggregate,
    Distinct,
    Filter,
    Join,
    Project,
)
from pandas.lazy.walk import (
    each_node,
    reader_counts,
)

if TYPE_CHECKING:
    from collections import Counter

    from pandas.lazy.plan import LogicalPlan

# The number of a table of a block, and the name of one of its columns
_Column: TypeAlias = tuple[int, str]

# Rows of a group-by that make it worth looking its keys up in the others first
_GROUPED_MIN_ROWS = 100_000
# The most of its keys that these are expected to have. (Half of them is too many:
# TPC-H q21 at scale 10 takes 11% longer.)
_MOST_KEPT = 0.25
# The share of the groups that a filter of them is taken to keep
_FILTERED = 0.5


class SmallerGroupsFirst(PlanVisitor):
    """Cut what a group-by reads to the keys of smaller ones that it is joined to."""

    def optimize(self, plan: LogicalPlan) -> LogicalPlan:
        nodes = [*each_node(plan)]
        if sum(isinstance(node, Aggregate) for node in nodes) < 2:
            return plan
        readers = reader_counts(plan)
        # by the id of a table: the tables whose keys its rows must be among
        self._cuts: dict[int, list[_Keys]] = {}
        seen: set[int] = set()
        for node in nodes:  # (a join comes before those below it)
            if _is_inner(node) and id(node) not in seen:
                block = _Block(node, readers)
                seen |= block.joins
                self._cuts.update(block.cuts())
        return super().optimize(plan) if self._cuts else plan

    def visit(self, plan: LogicalPlan) -> LogicalPlan:
        visited = super().visit(plan)
        for keys in self._cuts.get(id(plan), ()):
            asked = Project(self.visit(keys.table), (Expr(FieldRef(keys.name)),))
            visited = Join(
                visited,
                asked,
                left_on=(keys.on,),
                right_on=(keys.name,),
                how="semi",
                may_keep_more=True,
            )
        return visited


@dataclass(frozen=True)
class _Keys:
    """The keys ``name`` of ``table``, for the column ``on`` of another."""

    table: LogicalPlan
    name: str
    on: str


@dataclass
class _Groups:
    """A group-by, and the tables of a block of joins that are made of it."""

    node: Aggregate
    key: str
    # each with the name that the key has there, and whether it has all of the groups
    tables: list[tuple[LogicalPlan, str, bool]] = field(default_factory=list)
    # the nodes from the tables down to the group-by, and what reads them, by id
    readers: dict[int, set[int]] = field(default_factory=lambda: defaultdict(set))

    def rows(self) -> float:
        below = self.node.input
        return rows_of_joins(below) or below.estimate_row_count() or 0

    def is_all_read(self, readers: Counter[int]) -> bool:
        """Whether nothing but ``tables`` is made of the groups."""
        return all(readers[at] == len(by) for at, by in self.readers.items())


class _Block:
    """Inner joins next to one another, and the group-bys that they join."""

    def __init__(self, top: Join, readers: Counter[int]) -> None:
        self._readers = readers
        self.joins: set[int] = set()
        self._tables: list[LogicalPlan] = []
        # columns that are equal in the result, as (table, name)
        self._equal: list[set[_Column]] = []
        self._collect(top)

    def _collect(self, plan: Join) -> dict[str, _Column]:
        """Add the tables and keys below ``plan``; where each of its columns is from."""
        self.joins.add(id(plan))
        left, right = (self._columns_of(side) for side in plan.children())
        for a, b in plan.key_pairs():
            if a in left and b in right:
                self._equate(left[a], right[b])
        origin = build_join_column_mapping(plan)
        out = {
            name: left[there]
            for name, there in origin.left_columns.items()
            if there in left
        }
        for name, there in origin.right_columns.items():
            if there in right:
                out[name] = right[there]
        return out

    def _columns_of(self, plan: LogicalPlan) -> dict[str, _Column]:
        between: list[LogicalPlan] = []
        node = plan
        while self._readers[id(node)] == 1 and _is_row_wise(node):
            between.append(node)
            node = node.children()[0]
        if self._readers[id(node)] == 1 and _is_inner(node):
            columns = self._collect(node)
            for above in reversed(between):
                if isinstance(above, Project):
                    read = build_project_lineage(above)
                    columns = {
                        name: columns[ir.name]
                        for name, ir in read.items()
                        if isinstance(ir, FieldRef) and ir.name in columns
                    }
            return columns
        self._tables.append(plan)
        at = len(self._tables) - 1
        return {name: (at, name) for name in plan.resolve_schema().names}

    def _equate(self, a: _Column, b: _Column) -> None:
        members = {a, b}
        apart = []
        for known in self._equal:
            if known & members:
                members |= known
            else:
                apart.append(known)
        self._equal = [*apart, members]

    def cuts(self) -> dict[int, list[_Keys]]:
        """For what the larger group-bys read: the keys that are asked for."""
        found: dict[int, list[_Keys]] = {}
        done: set[int] = set()
        for members in self._equal:
            # (as many rows: by their first table, so that no two are cut to the keys of
            # each other)
            groups = sorted(self._groups(members), key=_Groups.rows)
            for i, larger in enumerate(groups):
                if id(larger.node) in done or not larger.is_all_read(self._readers):
                    continue
                first = _first_table(larger, self._readers)
                if first is None:
                    continue
                table, on = first
                smaller = [
                    others
                    for others in groups[:i]
                    if _same_type(others, table, on)
                    and all(node is not larger.node for node in each_node(others.node))
                ]
                if smaller and _worth_it(larger, table, on, smaller):
                    done.add(id(larger.node))
                    found[id(table)] = [
                        _Keys(made, name, on)
                        for others in smaller
                        for made, name, _ in others.tables
                    ]
        return found

    def _groups(self, members: set[_Column]) -> list[_Groups]:
        """The group-bys that have one of the equal columns ``members`` as a key."""
        found: dict[tuple[int, str], _Groups] = {}
        for at, name in sorted(members):
            node = table = self._tables[at]
            key: str | None = name
            readers = {id(table): at}
            has_all = True
            while key is not None and _is_row_wise(node):
                if isinstance(node, Filter):
                    has_all = False
                else:
                    key = get_source_column_name(build_project_lineage(node), key)
                readers[id(node.input)] = id(node)
                node = node.input
            if key is not None and isinstance(node, Aggregate):
                groups = found.setdefault((id(node), key), _Groups(node, key))
                groups.tables.append((table, name, has_all))
                for read, by in readers.items():
                    groups.readers[read].add(by)
        return [*found.values()]


def _is_inner(node: LogicalPlan) -> TypeGuard[Join]:
    return isinstance(node, Join) and node.how == "inner"


def _is_row_wise(node: LogicalPlan) -> TypeGuard[Filter | Project]:
    """Whether ``node`` keeps, drops or changes each row by itself."""
    if isinstance(node, Filter):
        return is_row_wise(node.predicate._ir)
    if isinstance(node, Project):
        return reads_no_star(node.exprs) and all(is_row_wise(e._ir) for e in node.exprs)
    return False


def _column_below(plan: LogicalPlan, name: str) -> tuple[LogicalPlan, str] | None:
    """The input of ``plan`` that has its column ``name``, and the name there. All rows
    of a value can be dropped there: that drops the same rows of ``plan``."""
    there: str | None = None
    if _is_row_wise(plan) and isinstance(plan, Filter):
        there = name
    elif _is_row_wise(plan) and isinstance(plan, Project):
        there = get_source_column_name(build_project_lineage(plan), name)
    elif isinstance(plan, Aggregate) and plan.group_by:
        keys = Project(plan.input, plan.group_by)
        if all(is_row_wise(key._ir) for key in keys.exprs):
            there = get_source_column_name(build_project_lineage(keys), name)
    elif isinstance(plan, Distinct):
        there = name if plan.subset is None or name in plan.subset else None
    elif isinstance(plan, Join) and plan.how in ("inner", "left", "semi", "anti"):
        origin = build_join_column_mapping(plan)
        if name in origin.left_columns:
            return plan.left, origin.left_columns[name]
        if plan.how == "inner" and name in origin.right_columns:
            return plan.right, origin.right_columns[name]
    return None if there is None else (plan.children()[0], there)


def _first_table(
    groups: _Groups, readers: Counter[int]
) -> tuple[LogicalPlan, str] | None:
    """The table furthest down that the key of a group-by comes from, and its name
    there; None if it is computed, or others read that table too."""
    found = None
    below = _column_below(groups.node, groups.key)
    while below is not None and readers[id(below[0])] == 1:
        found = below
        below = _column_below(*found)
    return found


def _same_type(groups: _Groups, table: LogicalPlan, on: str) -> bool:
    here = groups.node.resolve_schema()[groups.key]
    there = table.resolve_schema()[on]
    return here.as_nullable() == there.as_nullable() and not here.categorical


def _worth_it(
    larger: _Groups, table: LogicalPlan, on: str, smaller: list[_Groups]
) -> bool:
    """Whether many rows are grouped, and few of their keys are expected to be asked
    for."""
    rows = larger.rows()
    if rows < _GROUPED_MIN_ROWS:
        return False
    stats = table.column_statistics(on)
    in_all = all_rows(table)
    different = stats.ndv if stats is not None else None
    if different is None or different > in_all / 2:
        # not known (or the range of a file's values, which has gaps): a table of keys
        # that is joined has each once, others have each value ten times
        different = in_all if in_all < rows else in_all // 10
    share = 1.0
    for groups in smaller:
        # (its rows may have any of the keys)
        found = -math.expm1(-groups.rows() / max(1, different))
        for _, _, has_all in groups.tables:
            share *= found if has_all else found * _FILTERED
    return share <= _MOST_KEPT
