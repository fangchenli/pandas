"""Count before joining (eager aggregation).

TPC-H q13 left-joins 150k customers to 1.5M orders only to count each
customer's orders::

    customer.join(orders, left_on="c_custkey", right_on="o_custkey", how="left")
            .group_by("c_custkey").agg(col("o_orderkey").count())

Counting the orders per ``o_custkey`` first and joining the 150k counts gives
the same numbers while the join moves 10x fewer rows (Yan & Larson, "Eager
Aggregation and Lazy Aggregation", VLDB 1995).

Exactness: a left row with key ``k`` appears ``max(m, 1)`` times in the join,
where ``m`` is the number of right rows with key ``k``, and its group counts
the non-missing right values of those rows (none for an unmatched row). So
the group's count is ``d * c``, ``d`` the number of left rows with key ``k``
and ``c`` the non-missing count over the right rows with key ``k``. Grouping
the left side by its key keeps the original group order (the join is
left-row-major, so first appearances are the same), and the join of two
unique-keyed sides keeps it too. Only ``count`` of right-side columns,
grouped by exactly the left key, with plain integer keys (no missing keys,
which pd.merge would match to each other) is rewritten.
"""

from __future__ import annotations

import numpy as np

from pandas.lazy.expr import Expr
from pandas.lazy.ir import (
    Alias,
    Call,
    FieldRef,
)
from pandas.lazy.optimize.base import PlanVisitor
from pandas.lazy.plan import (
    Aggregate,
    Join,
    LogicalPlan,
    Project,
)

# Pre-aggregating pays off only when the right side is large.
_MIN_RIGHT_ROWS = 100_000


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


class EagerCountAggregation(PlanVisitor):
    """Group-by-count over a join of a key to many rows: count, then join."""

    def visit_aggregate(self, plan: Aggregate) -> LogicalPlan:
        plan = super().visit_aggregate(plan)
        if not isinstance(plan, Aggregate):
            return plan
        rewritten = self._rewrite(plan)
        return plan if rewritten is None else rewritten

    def _rewrite(self, plan: Aggregate) -> LogicalPlan | None:
        join = plan.input
        if not isinstance(join, Join) or join.how not in ("left", "inner"):
            return None
        if join.left_on is None or join.right_on is None:
            return None
        if len(join.left_on) != 1 or len(plan.group_by) != 1:
            return None
        lk, rk = join.left_on[0], join.right_on[0]
        g = plan.group_by[0]._ir
        if not isinstance(g, FieldRef) or g.name != lk:
            return None
        left, right = join.left, join.right
        lnames = set(left.resolve_schema().names)
        rnames = right.resolve_schema().names
        if lk not in lnames or rk not in rnames or rk in lnames:
            return None
        if not (_int_key(left, lk) and _int_key(right, rk)):
            return None
        rows = right.estimate_row_count()
        if rows is None or rows < _MIN_RIGHT_ROWS:
            return None
        counts = []  # (output name, right column)
        for e in plan.agg_exprs:
            ir = e._ir
            if not isinstance(ir, Alias):
                return None
            call = ir.arg
            if not (
                isinstance(call, Call)
                and call.function == "count"
                and call.is_aggregate
                and not call.kwargs
                and len(call.args) == 1
                and isinstance(call.args[0], FieldRef)
            ):
                return None
            c = call.args[0].name
            if c not in rnames or c in lnames or c == rk:
                return None
            counts.append((ir.name, c))
        if not counts:
            return None

        taken = lnames | set(rnames) | {name for name, _ in counts}
        dup = "__eager_dup__"
        tmp = [f"__eager_count_{i}__" for i in range(len(counts))]
        if dup in taken or taken.intersection(tmp):
            return None

        def count(c: str, name: str) -> Expr:
            return Expr(Alias(Call("count", (FieldRef(c),), is_aggregate=True), name))

        left_counts = Aggregate(
            Project(left, (Expr(FieldRef(lk)),)),
            (Expr(FieldRef(lk)),),
            (count(lk, dup),),
        )
        right_counts = Aggregate(
            right,
            (Expr(FieldRef(rk)),),
            tuple(count(c, t) for (_, c), t in zip(counts, tmp, strict=True)),
        )
        joined = Join(
            left_counts,
            right_counts,
            left_on=(lk,),
            right_on=(rk,),
            how=join.how,
            suffix=join.suffix,
        )
        dup_e = Expr(FieldRef(dup))
        outs = [Expr(FieldRef(lk))]
        for (name, _), t in zip(counts, tmp, strict=True):
            outs.append(
                (Expr(FieldRef(t)).fill_null(0) * dup_e).cast("int64").alias(name)
            )
        return Project(joined, tuple(outs))
