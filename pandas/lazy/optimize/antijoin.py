"""Left join + "right key is null" filter as an anti-join.

``left.join(right, how="left").filter(right_key.is_null())`` keeps the left
rows with no match: the usual way to write NOT EXISTS / NOT IN with joins
(TPC-H q16's suppliers without complaints, q22's customers without orders).
Run as written, the join gathers every column for every left row and the
filter gathers the kept rows again. When the consumer right above reads no
right-side column, the pair is exactly an anti-join, which tests key
membership and gathers the kept left rows once.

Exact only for a non-nullable integer key pair: the right key is then null
in the join's output precisely on the unmatched rows, and integer keys have
no missing values for pd.merge to match to each other. Unmatched rows keep
their left order in both forms.
"""

from __future__ import annotations

from pandas.lazy.ir import (
    Call,
    FieldRef,
)
from pandas.lazy.optimize.base import PlanVisitor
from pandas.lazy.optimize.utils import (
    get_referenced_columns,
    is_plain_int_key,
)
from pandas.lazy.plan import (
    Aggregate,
    Filter,
    Join,
    LogicalPlan,
    Project,
)


def _as_anti_join(plan: LogicalPlan, used: set[str]) -> LogicalPlan | None:
    """``plan`` as an anti-join when it is ``Filter(is_null(right key))``
    over a single-key left join and ``used`` (the columns read above) are
    all left columns."""
    if not isinstance(plan, Filter):
        return None
    join = plan.input
    ir = plan.predicate._ir
    if not (
        isinstance(join, Join)
        and join.how == "left"
        and join.on is None
        and join.left_on is not None
        and join.right_on is not None
        and len(join.left_on) == len(join.right_on) == 1
        and isinstance(ir, Call)
        and ir.function == "is_null"
        and len(ir.args) == 1
        and not ir.kwargs
        and isinstance(ir.args[0], FieldRef)
    ):
        return None
    lk, rk = join.left_on[0], join.right_on[0]
    try:
        left_names = set(join.left.resolve_schema().names)
        right_names = set(join.right.resolve_schema().names)
    except Exception:
        return None
    if (
        ir.args[0].name != rk
        or left_names & right_names  # suffixed columns: names shift
        or not used <= left_names
        or not is_plain_int_key(join.left, lk)
        or not is_plain_int_key(join.right, rk)
    ):
        return None
    return Join(join.left, join.right, left_on=(lk,), right_on=(rk,), how="anti")


class AntiJoinRewrite(PlanVisitor):
    """Rewrite left-join-then-null-filter under an aggregate or projection."""

    def visit_aggregate(self, plan: Aggregate) -> LogicalPlan:
        visited = super().visit_aggregate(plan)
        if not isinstance(visited, Aggregate):
            return visited
        plan = visited
        used: set[str] = set()
        for e in (*plan.group_by, *plan.agg_exprs):
            used |= get_referenced_columns(e)
        anti = _as_anti_join(plan.input, used)
        if anti is None:
            return plan
        return Aggregate(anti, plan.group_by, plan.agg_exprs)

    def visit_project(self, plan: Project) -> LogicalPlan:
        visited = super().visit_project(plan)
        if not isinstance(visited, Project):
            return visited
        plan = visited
        used: set[str] = set()
        for e in plan.exprs:
            used |= get_referenced_columns(e)
        anti = _as_anti_join(plan.input, used)
        if anti is None:
            return plan
        return Project(anti, plan.exprs)
