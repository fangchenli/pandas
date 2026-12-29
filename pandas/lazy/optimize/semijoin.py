"""Semi-join reduction of grouped inputs (sideways information passing).

An inner join keeps only the groups of an aggregate (or rows of a distinct)
whose key the other side has. When the other side is small, filtering the
aggregate's *input* to those keys first skips grouping rows that the join
would drop: TPC-H q20 groups a year of lineitem (910k rows) by part and
supplier, then joins on the ~2% of parts named "forest%"; q4 deduplicates
3.8M lineitem order keys, then joins a quarter's orders.

The rewrite is exact. Filtering by group key removes whole groups, and the
remaining groups keep their values and relative order, so the join sees the
same matching rows in the same order. The other side's subplan becomes
shared by the join and the semi-join (executed once through the planner's
shared-subplan cache).

When the grouped input is itself a chain of inner joins, the filter goes
further down, onto the table the key column comes from, so the chain joins
only rows of surviving groups: TPC-H q2 takes the cheapest European supplier
of each part (partsupp joined to supplier, nation and region, 160k rows in
118k groups) and joins that to the ~500 brass parts of one size. If the
same chain is also joined to the reducing side directly, that use reads the
filtered chain too, so the chain still runs once.

A semi or anti join's own right side is reduced the same way when it is a
large filtered table and the left side a small, selective one: only right
rows whose key the left has can decide anything, so they are kept first and
the right side's filters test only those (`_reduce_semi_right`).

The tables are frames or Parquet files; a file whose row groups hold ranges of the key
is left alone, unless the keys are few (``_can_filter``).

Only plain integer keys qualify: pd.merge matches missing keys to each other
and a semi-join need not, and integers have none.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from pandas.lazy.expr import Expr
from pandas.lazy.expr_props import is_row_wise
from pandas.lazy.ir import (
    FieldRef,
)
from pandas.lazy.naming import renamed_column
from pandas.lazy.optimize.base import PlanVisitor
from pandas.lazy.optimize.join_reorder import rows_of_joins
from pandas.lazy.optimize.key_sets import is_plain_int_key
from pandas.lazy.optimize.utils import (
    build_join_column_mapping,
    get_referenced_columns,
)
from pandas.lazy.plan import (
    Aggregate,
    DataFrameSource,
    Distinct,
    Filter,
    Join,
    LogicalPlan,
    ParquetSource,
    Project,
    with_fields,
)
from pandas.lazy.walk import reader_counts

if TYPE_CHECKING:
    from collections.abc import Callable

_TABLES = (DataFrameSource, ParquetSource)

# Rewrite only when the reducing side is estimated this much smaller than
# the input it filters: a semi-join over every row costs a few percent of
# grouping them, and estimates are rough.
_RATIO = 4
# ... or this much smaller than a file whose row groups hold ranges of the key
_RATIO_IN_RANGES = 100
# Below this the grouping is cheap anyway.
_MIN_ROWS = 100_000
# ... and only by a side that keeps at most this share of its table's keys:
# q21's "status F" orders (half of them) cost more to test than they save.
_MAX_KEPT = 0.15
# Filter the key's table under a grouped join chain (off: only above it).
_THROUGH_JOINS = True


def _right_names(plan: Join) -> set[str]:
    """The right table's columns in the result of a join: a semi or anti join has
    the left ones alone."""
    if plan.how in ("semi", "anti"):
        return set()
    return set(plan.right.resolve_schema().names)


def _key_sources(
    plan: LogicalPlan, name: str, out: list[tuple[LogicalPlan, str]]
) -> None:
    """Collect (relation, column) pairs whose values bound ``plan``'s column
    ``name``: the plan itself, and through joins the input it comes from. An
    inner or semi join also bounds a key by the other side's equal key."""
    out.append((plan, name))
    if isinstance(plan, (Filter, Distinct)):
        _key_sources(plan.input, name, out)
        return
    if isinstance(plan, Project):
        for e in plan.exprs:
            f = renamed_column(e)
            if f is not None and f[0] == name:
                _key_sources(plan.input, f[1], out)
                return
        return
    if not (isinstance(plan, Join) and plan.how in ("inner", "left", "semi", "anti")):
        return
    lnames = set(plan.left.resolve_schema().names)
    rnames = _right_names(plan)
    pairs = plan.key_pairs()
    if not pairs:
        return
    on = set(plan.on or ())
    if name in lnames and (name not in rnames or name in on):
        _key_sources(plan.left, name, out)
        if plan.how in ("left", "anti"):
            return
        for lk, rk in pairs:
            if lk == name:
                _key_sources(plan.right, rk, out)
    elif plan.how == "inner" and name in rnames and name not in lnames:
        _key_sources(plan.right, name, out)
        for lk, rk in pairs:
            if rk == name:
                _key_sources(plan.left, lk, out)


def _can_filter(plan: LogicalPlan, name: str, keys: float) -> bool:
    """Whether a semi join on column ``name`` of a table to so many ``keys`` may pay
    off: a plain integer, and only few keys if the row groups of a file hold ranges.
    Such a file is grouped a piece at a time, about as fast as each row's key is looked
    up."""
    if not is_plain_int_key(plan, name):
        return False
    node = plan
    while isinstance(node, Filter) or _is_selection(node):
        if isinstance(node, Project):
            sources = (renamed_column(e) for e in node.exprs)
            name = next((f[1] for f in sources if f is not None and f[0] == name), name)
        node = node.input  # type: ignore[attr-defined]
    if not isinstance(node, ParquetSource):
        return True
    stats = node.column_statistics(name)
    if stats is None or not stats.in_ranges:
        return True
    return keys * _RATIO_IN_RANGES <= (stats.row_count or 0)


def _kept_fraction(rel: LogicalPlan) -> float:
    """Estimated share of its source's rows a filtered relation keeps (1.0
    when it is not filters and projections over one source). A key filtered
    to that share of a table's rows (its primary key) keeps about that
    share of the rows it reduces."""
    node = rel
    while isinstance(node, (Filter, Project)):
        node = node.input
    if isinstance(node, ParquetSource) and node.limit is None:
        node = replace(node, predicate=None)  # (its filters are in the scan)
    elif not isinstance(node, DataFrameSource) or node is rel:
        return 1.0
    total = node.estimate_row_count()
    rows = rel.estimate_row_count()
    if not total or rows is None:
        return 1.0
    return rows / total


def _smallest_key_source(plan: LogicalPlan, name: str) -> tuple[LogicalPlan, str]:
    """The most selective filtered table that bounds ``plan``'s column ``name``.

    An inner join's keys are a subset of each side's keys, so q20's
    reduction can read the ~2k "forest" parts instead of their join with
    partsupp, and a join chain is not split by sharing its inner part."""
    found: list[tuple[LogicalPlan, str]] = []
    _key_sources(plan, name, found)
    best = (plan, name)
    best_kept = 1.0
    for rel, c in found:
        kept = _kept_fraction(rel)
        if kept < best_kept:
            best, best_kept = (rel, c), kept
    return best


def _reduce(
    plan: LogicalPlan,
    keys: dict[str, Project],
    pushed: list[tuple[LogicalPlan, LogicalPlan, str, Project]],
) -> LogicalPlan | None:
    """Push ``key in other-side`` filters down to a grouped input.

    ``keys`` maps a column of ``plan`` to the (single-column) plan holding the
    other side's values. Returns the rewritten plan, or None if no aggregate
    or distinct is reached through projections and filters.
    """
    if not _is_row_wise(plan):
        return None  # (a sum of all groups needs all)
    if isinstance(plan, Filter):
        inner = _reduce(plan.input, keys, pushed)
        return None if inner is None else Filter(inner, plan.predicate)
    if isinstance(plan, Project):
        down: dict[str, Project] = {}
        for e in plan.exprs:
            f = renamed_column(e)
            if f is not None and f[0] in keys:
                down[f[1]] = keys[f[0]]
        if not down:
            return None
        inner = _reduce(plan.input, down, pushed)
        return None if inner is None else Project(inner, plan.exprs)
    if isinstance(plan, Aggregate):
        if not all(is_row_wise(e._ir) for e in plan.group_by):
            return None
        down = {}
        for e in plan.group_by:
            f = renamed_column(e)
            if f is not None and f[0] in keys:
                down[f[1]] = keys[f[0]]
        target = plan.input
    elif isinstance(plan, Distinct):
        down = {
            k: v for k, v in keys.items() if plan.subset is None or k in plan.subset
        }
        target = plan.input
    else:
        return None
    if not down:
        return None
    if _THROUGH_JOINS and not _is_table(target):
        # a join chain: filter the table the key comes from, under the joins
        for name, other in down.items():
            path: list[tuple[LogicalPlan, LogicalPlan, str]] = []
            reduced = _push_through_joins(target, name, other, path)
            if reduced is None:
                continue
            pushed.extend((old, new, c, other) for old, new, c in path)
            if isinstance(plan, Aggregate):
                return Aggregate(reduced, plan.group_by, plan.agg_exprs)
            return Distinct(reduced, plan.subset)
    rows = target.estimate_row_count() or 0
    if rows < _MIN_ROWS:
        return None
    best = None
    for name, other in down.items():
        other_rows = other.estimate_row_count()
        if (
            other_rows is None
            or other_rows * _RATIO > rows
            or not _can_filter(target, name, other_rows)
        ):
            continue
        if best is None or other_rows < best[2]:
            best = (name, other, other_rows)
    if best is None:
        return None
    name, other, _ = best
    needed: set[str] = {name}
    if isinstance(plan, Aggregate):
        for e in (*plan.group_by, *plan.agg_exprs):
            needed |= get_referenced_columns(e)
    else:
        needed |= set(target.resolve_schema().names)
    reduced = _semi_below_filters(target, name, other, needed)
    if reduced is None:
        return None
    if isinstance(plan, Aggregate):
        return Aggregate(reduced, plan.group_by, plan.agg_exprs)
    return Distinct(reduced, plan.subset)


def _is_selection(plan: LogicalPlan) -> bool:
    """A projection of plain columns (no computed or renamed-star entry)."""
    return isinstance(plan, Project) and all(
        isinstance(e._ir, FieldRef) and e._ir.name != "*" for e in plan.exprs
    )


def _semi_below_filters(
    target: LogicalPlan, name: str, other: Project, needed: set[str]
) -> LogicalPlan | None:
    """``target`` with its rows semi-joined to ``other`` on ``name``, the
    semi-join placed under ``target``'s filters and column selections.

    The semi-join is the cheaper test (a bitmap lookup) and usually the
    more selective, so the filters then see few rows (q4's date comparison,
    q20's date range). ``needed`` names the columns read above ``target``.
    """
    src = other.resolve_schema().names[0]
    layers: list[Filter | Project] = []
    base = target
    while (isinstance(base, Filter) and _is_row_wise(base)) or _is_selection(base):
        layers.append(base)  # type: ignore[arg-type]
        base = base.input  # type: ignore[attr-defined]
    # the semi-join hands on every input column: keep only the ones read
    # above it, or it gathers all of them
    names = base.resolve_schema().names
    needed = set(needed)
    for layer in layers:
        if isinstance(layer, Filter):
            needed |= get_referenced_columns(layer.predicate)
        else:
            for e in layer.exprs:
                needed |= get_referenced_columns(e)
    if name not in names or not needed <= set(names):
        return None
    if needed < set(names):
        base = Project(base, tuple(Expr(FieldRef(c)) for c in names if c in needed))
    reduced: LogicalPlan = Join(
        base, other, left_on=(name,), right_on=(src,), how="semi"
    )
    for layer in reversed(layers):
        if isinstance(layer, Filter):
            reduced = Filter(reduced, layer.predicate)
        else:
            reduced = Project(reduced, layer.exprs)
    return reduced


def _is_row_wise(plan: LogicalPlan) -> bool:
    """Whether a filter or projection computes each row from that row alone, so that
    it gives the same without some of the others. True for any other node."""
    if isinstance(plan, Filter):
        return is_row_wise(plan.predicate._ir)
    if isinstance(plan, Project):
        return all(is_row_wise(e._ir) for e in plan.exprs)
    return True


def _is_table(plan: LogicalPlan) -> bool:
    """Filters and column selections over one source."""
    while (isinstance(plan, Filter) and _is_row_wise(plan)) or _is_selection(plan):
        plan = plan.input  # type: ignore[attr-defined]
    return isinstance(plan, _TABLES)


def _push_through_joins(
    plan: LogicalPlan,
    name: str,
    other: Project,
    replaced: list[tuple[LogicalPlan, LogicalPlan, str]],
) -> LogicalPlan | None:
    """Semi-join the table that column ``name`` of a chain of joins comes
    from to ``other``, or None when that table is small or not reached.

    A filter on one side's column commutes with these joins, and filtered
    rows keep their relative order, so the chain yields exactly its rows
    whose ``name`` is in ``other``, in the same order. ``replaced`` collects
    (node, rewritten node, the key's name in it) for every node on the way
    down.
    """
    new: LogicalPlan | None
    if _is_table(plan):
        rows = plan.estimate_row_count() or 0
        other_rows = other.estimate_row_count()
        if (
            rows < _MIN_ROWS
            or other_rows is None
            or other_rows * _RATIO > rows
            or not _can_filter(plan, name, other_rows)
        ):
            return None
        new = _semi_below_filters(plan, name, other, set(plan.resolve_schema().names))
    elif isinstance(plan, Filter) and _is_row_wise(plan):
        inner = _push_through_joins(plan.input, name, other, replaced)
        new = None if inner is None else Filter(inner, plan.predicate)
    elif _is_selection(plan):
        assert isinstance(plan, Project)
        below = None
        for e in plan.exprs:
            f = renamed_column(e)
            if f is not None and f[0] == name:
                below = f[1]
        if below is None:
            return None
        inner = _push_through_joins(plan.input, below, other, replaced)
        new = None if inner is None else Project(inner, plan.exprs)
    elif isinstance(plan, Join) and plan.how in ("inner", "left", "semi", "anti"):
        # (a filter of the left table's rows commutes with each of them)
        lnames = set(plan.left.resolve_schema().names)
        rnames = _right_names(plan)
        if name in lnames and (name not in rnames or name in (plan.on or ())):
            inner = _push_through_joins(plan.left, name, other, replaced)
            left: LogicalPlan | None = inner
            right: LogicalPlan | None = plan.right
        elif plan.how == "inner" and name in rnames and name not in lnames:
            inner = _push_through_joins(plan.right, name, other, replaced)
            left, right = plan.left, inner
        else:
            return None
        if inner is None:
            return None
        assert left is not None
        assert right is not None
        new = replace(plan, left=left, right=right)
    else:
        return None
    if new is not None:
        replaced.append((plan, new, name))
    return new


def _reads_only_keys_of(plan: LogicalPlan, name: str, other: Project) -> bool:
    """Are the values of ``plan``'s column ``name`` all among ``other``'s
    (a one-column selection of a relation)?"""
    column = renamed_column(other.exprs[0])
    found: list[tuple[LogicalPlan, str]] = []
    _key_sources(plan, name, found)
    return column is not None and any(
        r is other.input and c == column[1] for r, c in found
    )


def _use_reduced(
    plan: LogicalPlan,
    replaced: dict[int, tuple[LogicalPlan, LogicalPlan, str]],
    other: Project,
) -> LogicalPlan:
    """``plan`` with a chain that was reduced elsewhere replaced by its
    reduced form wherever an inner join matches it to keys of ``other`` only.

    ``replaced`` maps a node's id to (node, reduced node, key column). The
    reduced chain lacks only rows whose key is not in ``other``; a join that
    pairs that key with a column holding nothing but keys of ``rel`` never
    matched those rows.
    """
    if not _is_row_wise(plan):
        return plan
    if isinstance(plan, (Filter, Project)):
        inner = _use_reduced(plan.input, replaced, other)
        return with_fields(plan, input=inner)
    if not (isinstance(plan, Join) and plan.how == "inner"):
        return plan
    pairs = plan.key_pairs()
    if not pairs:
        return plan
    left, right = plan.left, plan.right
    hit = replaced.get(id(right))
    if hit is not None and any(
        rk == hit[2] and _reads_only_keys_of(left, lk, other) for lk, rk in pairs
    ):
        right = hit[1]
    else:
        hit = replaced.get(id(left))
        if hit is not None and any(
            lk == hit[2] and _reads_only_keys_of(right, rk, other) for lk, rk in pairs
        ):
            left = hit[1]
    if left is plan.left:
        left = _use_reduced(left, replaced, other)
    if right is plan.right:
        right = _use_reduced(right, replaced, other)
    return with_fields(plan, left=left, right=right)


def _reduce_base(
    src: LogicalPlan, dst: LogicalPlan, keys: dict[str, Project]
) -> LogicalPlan | None:
    """Semi-join a large build-side table to a filtered relation that the
    probe side was already joined with on an equal key.

    TPC-H q9 joins lineitem to the "green" parts, then to partsupp on
    (suppkey, partkey): only partsupp rows of green parts can match, so
    building the 800k-row composite-key table for all of them is wasted.
    Rows the semi-join drops have no match, so the join's rows and their
    order are unchanged. A relation joined directly to the build side is
    left alone: that join already filters. Only composite-key joins are
    reduced (the caller checks)."""
    node = dst
    while isinstance(node, (Filter, Project)):
        node = node.input
    if not isinstance(node, _TABLES):
        return None
    rows = dst.estimate_row_count() or 0
    if rows < _MIN_ROWS:
        return None
    direct = set()
    node = src
    while True:
        direct.add(id(node))
        if not isinstance(node, (Filter, Project)):
            break
        node = node.input
    best = None
    for name, other in keys.items():
        rel = other.input  # Project(rel, key)
        if id(rel) in direct:
            continue
        other_rows = other.estimate_row_count()
        if (
            other_rows is None
            or other_rows * _RATIO > rows
            or not _can_filter(dst, name, other_rows)
        ):
            continue
        if best is None or other_rows < best[2]:
            best = (name, other, other_rows)
    if best is None:
        return None
    name, other, _ = best
    return Join(
        dst,
        other,
        left_on=(name,),
        right_on=(other.resolve_schema().names[0],),
        how="semi",
    )


def _reduce_semi_right(plan: Join) -> LogicalPlan:
    """A semi or anti join's large right side, filtered first to the keys
    of a small, selective left side.

    Only right rows whose key the left has can decide anything, so the
    answer is unchanged; the right side's own filters then test only those
    rows, and its key is gathered for them only (a quarter's orders against
    the late lineitem rows: 33 ms -> 13, as the inner join with a distinct
    right side already ran)."""
    pairs = plan.key_pairs()
    if not pairs:
        return plan
    if len(pairs) != 1:
        return plan
    ((lk, rk),) = pairs
    left, right = plan.left, plan.right
    if not (_is_table(right) and is_plain_int_key(left, lk)):
        return plan
    rows = right.estimate_row_count() or 0
    if rows < _MIN_ROWS:
        return plan
    rel, c = _smallest_key_source(left, lk)
    other_rows = rel.estimate_row_count()
    if (
        other_rows is None
        or other_rows * _RATIO > rows
        or _kept_fraction(rel) > _MAX_KEPT
        or not _can_filter(right, rk, other_rows)
    ):
        return plan
    reduced = _semi_below_filters(right, rk, Project(rel, (Expr(FieldRef(c)),)), {rk})
    if reduced is None:
        return plan
    return replace(plan, left=left, right=reduced)


class SemiJoinReduction(PlanVisitor):
    """Filter an aggregate/distinct joined on its keys to the other side's keys."""

    def visit_join(self, plan: Join) -> LogicalPlan:
        plan = self.over_visited(plan)
        if plan.how in ("semi", "anti"):
            return _reduce_semi_right(plan)
        if plan.how != "inner":
            return plan
        pairs = plan.key_pairs()
        if not pairs:
            return plan
        left, right = plan.left, plan.right
        for flip in (False, True):
            src, dst = (left, right) if not flip else (right, left)
            keys: dict[str, Project] = {}
            for lk, rk in pairs:
                a, b = (lk, rk) if not flip else (rk, lk)
                if is_plain_int_key(src, a) and is_plain_int_key(dst, b):
                    rel, c = _smallest_key_source(src, a)
                    if _kept_fraction(rel) <= _MAX_KEPT:
                        keys[b] = Project(rel, (Expr(FieldRef(c)),))
            if not keys:
                continue
            pushed: list[tuple[LogicalPlan, LogicalPlan, str, Project]] = []
            reduced = _reduce(dst, keys, pushed)
            if reduced is None and not flip and len(pairs) > 1:
                # a single int key is probed about as fast as the semi-join
                # would test it (q5's and q10's lineitem lost 40%); a
                # composite key's hash build is what it saves (q9)
                reduced = _reduce_base(src, dst, keys)
            if reduced is None:
                continue
            if not flip:
                right = reduced
            else:
                left = reduced
            if pushed:
                # the other side may join the same chain to the same keys
                by = pushed[0][3]
                nodes = {id(old): (old, new, c) for old, new, c, _ in pushed}
                if not flip:
                    left = _use_reduced(left, nodes, by)
                else:
                    right = _use_reduced(right, nodes, by)
            break
        return with_fields(plan, left=left, right=right)


# The left side of a semi join must be estimated this much smaller than a table on
# its right for ``SemiJoinSides``.
_CHAIN_RATIO = 20
# ... and have at most this share of the keys of that table.
_MOST_KEYS = 0.5
# ... or this one for a group-by that is joined: with a 20th of the keys two semi joins
# took longer than TPC-H q21's group-bys, whose keys come in runs.
_MOST_KEYS_OF_GROUPS = 0.01
# ... or this one for a group-by that is read elsewhere too, and is then done once more:
# with a quarter and a tenth of the keys TPC-DS q23 took 15% longer.
_MOST_KEYS_OF_SHARED = 0.01


class SemiJoinSides(PlanVisitor):
    """The right side of a semi or anti join above a chain of joins that keeps few
    rows, computed for the keys of those rows alone.

    TPC-DS q95 asks which of a few hundred sales belong to orders that several
    warehouses sent, a group-by of all 720 thousand. The same for a group-by that is
    joined to such a chain (q16, by the same question).

    (``_reduce_semi_right`` does this where the keys come from one filtered table.)
    """

    def optimize(self, plan: LogicalPlan) -> LogicalPlan:
        self._readers = reader_counts(plan)
        return super().optimize(plan)

    def _is_shared(self, plan: LogicalPlan) -> bool:
        """Whether ``plan`` is a group-by, or what is taken from its groups, that is
        read elsewhere too."""
        shared = self._readers[id(plan)] > 1
        while isinstance(plan, (Filter, Project)):
            plan = plan.input
            shared = shared or self._readers[id(plan)] > 1
        return shared and isinstance(plan, (Aggregate, Distinct))

    def visit_join(self, plan: Join) -> LogicalPlan:
        shared = self._is_shared(plan.right)
        plan = self.over_visited(plan)
        if plan.how not in ("semi", "anti") and not (
            plan.how == "inner" and _is_grouped(plan.right)
        ):
            return plan
        pairs = plan.key_pairs()
        left = plan.left
        if len(pairs) != 1 or _is_table(left):
            return plan
        ((name, right_name),) = pairs
        most_keys = _MOST_KEYS_OF_SHARED if shared else _MOST_KEYS
        table = left
        if plan.how == "inner":
            most_keys = _MOST_KEYS_OF_GROUPS
            while isinstance(table, Join) and _groups_below(table.right) is not None:
                # (how many of the groups a filter leaves is a guess)
                table = table.left
        rows = rows_of_joins(table)
        if rows is None or not is_plain_int_key(left, name):
            return plan
        keys = Project(left, (Expr(FieldRef(name)),))
        right = _of_keys(plan.right, right_name, keys, rows, most_keys)
        return plan if right is None else replace(plan, right=right)


def _groups_below(plan: LogicalPlan) -> Aggregate | Distinct | None:
    """The group-by whose groups are the rows of ``plan``."""
    while isinstance(plan, (Filter, Project)):
        plan = plan.input
    return plan if isinstance(plan, (Aggregate, Distinct)) else None


def reads_groups(plan: LogicalPlan) -> bool:
    """Whether the rows of ``plan`` are those of a group-by or distinct."""
    return _groups_below(plan) is not None


def only_for_keys(
    plan: LogicalPlan, name: str, keys: Project, key_rows: float
) -> LogicalPlan | None:
    """``plan`` without rows whose ``name`` is not in ``keys``, about ``key_rows``;
    None if it does not read a large table for them, or the keys may be most of its."""
    return _of_keys(plan, name, keys, key_rows, _MOST_KEYS)


def _is_grouped(plan: LogicalPlan) -> bool:
    """Whether the rows of ``plan`` are groups of a table's rows, or of its joins, and
    no semi join has reduced that table yet."""
    groups = _groups_below(plan)
    if groups is None:
        return False
    plan = groups.input
    while not _is_table(plan):
        if isinstance(plan, (Filter, Project)):
            plan = plan.input
        elif not isinstance(plan, Join) or (
            plan.how == "semi" and _is_table(plan.left)
        ):
            return False
        else:
            plan = plan.left
    return True


def _of_keys(
    plan: LogicalPlan, name: str, keys: Project, key_rows: float, most_keys: float
) -> LogicalPlan | None:
    """``plan`` without rows whose ``name`` is not in ``keys``, about ``key_rows``,
    which are dropped from its large tables. None if there is no such table, or if the
    keys may be more than ``most_keys`` of those that it has."""

    def below(source: LogicalPlan, column: str) -> LogicalPlan | None:
        return _of_keys(source, column, keys, key_rows, most_keys)

    if _is_table(plan):
        rows = plan.estimate_row_count() or 0
        needed = _CHAIN_RATIO * key_rows
        if rows < max(needed, _MIN_ROWS) or not _can_filter(plan, name, needed):
            return None
        stats = plan.column_statistics(name)
        if stats and stats.ndv and key_rows > most_keys * stats.ndv:
            return None
        return _semi_below_filters(plan, name, keys, set(plan.resolve_schema().names))
    if not _is_row_wise(plan):
        return None
    if isinstance(plan, Filter):
        inner = below(plan.input, name)
        return None if inner is None else Filter(inner, plan.predicate)
    if isinstance(plan, (Project, Aggregate)):
        given = plan.exprs if isinstance(plan, Project) else plan.group_by
        if not all(is_row_wise(e._ir) for e in given):
            return None
        columns = [renamed_column(e) for e in given]
        sources = [column[1] for column in columns if column and column[0] == name]
        inner = below(plan.input, sources[0]) if sources else None
        return None if inner is None else replace(plan, input=inner)
    if isinstance(plan, Distinct) and (plan.subset is None or name in plan.subset):
        inner = below(plan.input, name)
        return None if inner is None else replace(plan, input=inner)
    if isinstance(plan, Join) and plan.how in ("inner", "left", "semi", "anti"):
        return _joined_of_keys(plan, name, below)
    return None


def _joined_of_keys(
    plan: Join, name: str, below: Callable[[LogicalPlan, str], LogicalPlan | None]
) -> Join | None:
    """``_of_keys`` for a join, whose rows are those of the left side with ``name``, or
    with the column that equals it."""
    origin = build_join_column_mapping(plan)
    source = origin.left_columns.get(name)
    if source is None and plan.how == "inner":
        there = origin.right_columns.get(name)
        equal = (a for a, b in plan.key_pairs() if b == there)
        source = next(equal, None)
    if source is None:
        return None
    left, right = below(plan.left, source), None
    for column, other in plan.key_pairs():
        if column == source and is_plain_int_key(plan.right, other):
            right = below(plan.right, other)
    if left is None and right is None:
        return None
    return replace(plan, left=left or plan.left, right=right or plan.right)
