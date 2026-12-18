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

Only plain integer keys qualify: pd.merge matches missing keys to each other
and a semi-join need not, and integers have none.
"""

from __future__ import annotations

import numpy as np

from pandas.lazy.expr import Expr
from pandas.lazy.ir import (
    Alias,
    FieldRef,
)
from pandas.lazy.optimize.base import PlanVisitor
from pandas.lazy.optimize.utils import get_referenced_columns
from pandas.lazy.plan import (
    Aggregate,
    DataFrameSource,
    Distinct,
    Filter,
    Join,
    LogicalPlan,
    Project,
)

# Rewrite only when the reducing side is estimated this much smaller than
# the input it filters: a semi-join over every row costs a few percent of
# grouping them, and estimates are rough.
_RATIO = 4
# Below this the grouping is cheap anyway.
_MIN_ROWS = 100_000
# ... and only by a side that keeps at most this share of its table's keys:
# q21's "status F" orders (half of them) cost more to test than they save.
_MAX_KEPT = 0.15


def _int_key(plan: LogicalPlan, name: str) -> bool:
    try:
        dt = plan.resolve_schema().fields.get(name)
    except Exception:
        return False
    return (
        dt is not None
        and dt.arrow_type is None
        and not dt.nullable
        and dt.numpy_dtype is not None
        and np.dtype(dt.numpy_dtype).kind in "iu"
    )


def _key_sources(plan: LogicalPlan, name: str, out: list) -> None:
    """Collect (relation, column) pairs whose values bound ``plan``'s column
    ``name``: the plan itself, and through inner joins the input it comes
    from and the other side's equal key."""
    out.append((plan, name))
    if isinstance(plan, Project):
        for e in plan.exprs:
            f = _field(e)
            if f is not None and f[0] == name:
                _key_sources(plan.input, f[1], out)
                return
        return
    if not (isinstance(plan, Join) and plan.how == "inner"):
        return
    try:
        lnames = set(plan.left.resolve_schema().names)
        rnames = set(plan.right.resolve_schema().names)
    except Exception:
        return
    if plan.on is not None:
        pairs = [(c, c) for c in plan.on]
    elif plan.left_on and plan.right_on:
        pairs = list(zip(plan.left_on, plan.right_on, strict=True))
    else:
        return
    on = set(plan.on or ())
    if name in lnames and (name not in rnames or name in on):
        _key_sources(plan.left, name, out)
        for lk, rk in pairs:
            if lk == name:
                _key_sources(plan.right, rk, out)
    elif name in rnames and name not in lnames:
        _key_sources(plan.right, name, out)
        for lk, rk in pairs:
            if rk == name:
                _key_sources(plan.left, lk, out)


def _kept_fraction(rel: LogicalPlan) -> float:
    """Estimated share of its source's rows a filtered relation keeps (1.0
    when it is not filters and projections over one source). A key filtered
    to that share of a table's rows (its primary key) keeps about that
    share of the rows it reduces."""
    node = rel
    while isinstance(node, (Filter, Project)):
        node = node.input
    if not isinstance(node, DataFrameSource) or node is rel:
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
    found: list = []
    _key_sources(plan, name, found)
    best = (plan, name)
    best_kept = 1.0
    for rel, c in found:
        kept = _kept_fraction(rel)
        if kept < best_kept:
            best, best_kept = (rel, c), kept
    return best


def _field(e: Expr) -> tuple[str, str] | None:
    """(output name, input name) of a plain column reference."""
    ir = e._ir
    out = ir.name if isinstance(ir, Alias) else None
    if isinstance(ir, Alias):
        ir = ir.arg
    if not isinstance(ir, FieldRef):
        return None
    return (out or ir.name, ir.name)


def _reduce(plan: LogicalPlan, keys: dict[str, LogicalPlan]):
    """Push ``key in other-side`` filters down to a grouped input.

    ``keys`` maps a column of ``plan`` to the (single-column) plan holding the
    other side's values. Returns the rewritten plan, or None if no aggregate
    or distinct is reached through projections and filters.
    """
    if isinstance(plan, Filter):
        inner = _reduce(plan.input, keys)
        return None if inner is None else Filter(inner, plan.predicate)
    if isinstance(plan, Project):
        down: dict[str, LogicalPlan] = {}
        for e in plan.exprs:
            f = _field(e)
            if f is not None and f[0] in keys:
                down[f[1]] = keys[f[0]]
        if not down:
            return None
        inner = _reduce(plan.input, down)
        return None if inner is None else Project(inner, plan.exprs)
    if isinstance(plan, Aggregate):
        down = {}
        for e in plan.group_by:
            f = _field(e)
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
    rows = target.estimate_row_count() or 0
    if rows < _MIN_ROWS:
        return None
    best = None
    for name, other in down.items():
        if not _int_key(target, name):
            continue
        other_rows = other.estimate_row_count()
        if other_rows is None or other_rows * _RATIO > rows:
            continue
        if best is None or other_rows < best[2]:
            best = (name, other, other_rows)
    if best is None:
        return None
    name, other, _ = best
    src = other.resolve_schema().names[0]
    # Filters go above the semi-join: it is the cheaper test (a bitmap
    # lookup) and usually the more selective, so the filters then see few
    # rows (q4's date comparison, q20's date range).
    # Filters (and plain column selections) go above the semi-join: it is
    # the cheaper test (a bitmap lookup) and usually the more selective, so
    # the filters then see few rows (q4's date comparison, q20's range).
    layers: list[LogicalPlan] = []
    base = target
    while isinstance(base, Filter) or (
        isinstance(base, Project)
        and all(isinstance(e._ir, FieldRef) and e._ir.name != "*" for e in base.exprs)
    ):
        layers.append(base)
        base = base.input
    # the semi-join hands on every input column: keep only the ones read
    # above it, or it gathers all of them
    names = base.resolve_schema().names
    needed: set[str] = {name}
    if isinstance(plan, Aggregate):
        for e in (*plan.group_by, *plan.agg_exprs):
            needed |= get_referenced_columns(e)
    else:
        needed |= set(target.resolve_schema().names)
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
    if isinstance(plan, Aggregate):
        return Aggregate(reduced, plan.group_by, plan.agg_exprs)
    return Distinct(reduced, plan.subset)


def _reduce_base(
    src: LogicalPlan, dst: LogicalPlan, keys: dict[str, LogicalPlan]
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
    if not isinstance(node, DataFrameSource):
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
        if id(rel) in direct or not _int_key(dst, name):
            continue
        other_rows = other.estimate_row_count()
        if other_rows is None or other_rows * _RATIO > rows:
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


class SemiJoinReduction(PlanVisitor):
    """Filter an aggregate/distinct joined on its keys to the other side's keys."""

    def visit_join(self, plan: Join) -> LogicalPlan:
        plan = super().visit_join(plan)
        if not isinstance(plan, Join) or plan.how != "inner":
            return plan
        if plan.on is not None:
            pairs = [(c, c) for c in plan.on]
        elif plan.left_on and plan.right_on:
            pairs = list(zip(plan.left_on, plan.right_on, strict=True))
        else:
            return plan
        left, right = plan.left, plan.right
        for flip in (False, True):
            src, dst = (left, right) if not flip else (right, left)
            keys: dict[str, LogicalPlan] = {}
            for lk, rk in pairs:
                a, b = (lk, rk) if not flip else (rk, lk)
                if _int_key(src, a) and _int_key(dst, b):
                    rel, c = _smallest_key_source(src, a)
                    if _kept_fraction(rel) <= _MAX_KEPT:
                        keys[b] = Project(rel, (Expr(FieldRef(c)),))
            if not keys:
                continue
            reduced = _reduce(dst, keys)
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
            break
        if left is plan.left and right is plan.right:
            return plan
        return Join(
            left,
            right,
            on=plan.on,
            left_on=plan.left_on,
            right_on=plan.right_on,
            how=plan.how,
            suffix=plan.suffix,
        )
