"""Left join + "right column is null" filter as an anti-join.

``left.join(right, how="left").filter(right_key.is_null())`` keeps the left
rows with no match: the usual way to write NOT EXISTS / NOT IN with joins
(TPC-H q16's suppliers without complaints, q22's customers without orders,
TPC-DS q78's sales that were not returned). Run as written, the join gathers
every column for every left row and the filter gathers the kept rows again. When
no node above reads a right-side column, the pair is exactly an anti-join, which
tests key membership and gathers the kept left rows once.

Exact only if the tested column is null on no row with a match: it has no missing
value, or it is a key whose partner on the left has none (missing keys match each
other). Unmatched rows keep their left order in both forms.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pandas.lazy.expr import Expr
from pandas.lazy.expr_props import (
    is_row_wise,
    split_conjuncts,
)
from pandas.lazy.ir import (
    Call,
    FieldRef,
)
from pandas.lazy.optimize.base import PlanVisitor
from pandas.lazy.optimize.filter_pushdown import PredicatePushdown
from pandas.lazy.optimize.key_sets import never_missing
from pandas.lazy.optimize.predicates import all_of
from pandas.lazy.optimize.projection_pruning import (
    ProjectionPruning,
    columns_read,
)
from pandas.lazy.optimize.utils import (
    build_join_column_mapping,
    get_referenced_columns,
)
from pandas.lazy.plan import (
    Aggregate,
    Concat,
    Filter,
    Join,
    LogicalPlan,
    Project,
    with_fields,
)

if TYPE_CHECKING:
    from pandas.lazy.ir import IRNode


def _as_anti_join(plan: Filter, used: set[str]) -> LogicalPlan | None:
    """``plan`` as an anti-join when it keeps the rows of a left join without a match
    and ``used`` (the columns read above) are all left columns."""
    join = plan.input
    if not (isinstance(join, Join) and join.how == "left"):
        return None
    if not is_row_wise(plan.predicate._ir):
        return None
    columns = build_join_column_mapping(join)
    # (a suffix is gone with the other column of the same name)
    left = {out for out, name in columns.left_columns.items() if out == name}
    tests: list[IRNode] = []
    rest: list[IRNode] = []
    for part in split_conjuncts(plan.predicate._ir):
        name = _tested_for_null(part)
        found = name is not None and _shows_no_match(
            join, columns.right_columns.get(name)
        )
        (tests if found else rest).append(part)
    for part in rest:
        used = used | get_referenced_columns(Expr(part))
    if not tests or not used <= left:
        return None
    anti = Join(
        join.left,
        join.right,
        on=join.on,
        left_on=join.left_on,
        right_on=join.right_on,
        how="anti",
    )
    # (a merged key has the finer time unit of both sides)
    before, after = join.resolve_schema(), anti.resolve_schema()
    if any(before[name] != after[name] for name in used):
        return None
    return PredicatePushdown()._push_filter(anti, all_of(rest)) if rest else anti


def _tested_for_null(part: IRNode) -> str | None:
    if isinstance(part, Call) and part.function == "is_null" and not part.kwargs:
        (tested,) = part.args
        if isinstance(tested, FieldRef):
            return tested.name
    return None


def _shows_no_match(join: Join, name: str | None) -> bool:
    """Whether the column ``name`` of the right side of ``join`` is missing only on
    rows without a match."""
    if name is None:
        return False
    if never_missing(join.right, name):
        return True
    pairs = zip(join.left_on or (), join.right_on or (), strict=True)
    return any(b == name and never_missing(join.left, a) for a, b in pairs)


class AntiJoinRewrite(PlanVisitor):
    """Rewrite left-join-then-null-filter where no right column is read above."""

    def optimize(self, plan: LogicalPlan) -> LogicalPlan:
        self._plan = plan
        self._read: dict[int, set[str]] | None = None
        return super().optimize(plan)

    def visit_concat(self, plan: Concat) -> LogicalPlan:
        visited = tuple(self.visit(source) for source in plan.inputs)
        if all(new is old for new, old in zip(visited, plan.inputs, strict=True)):
            return plan
        # (an input that is an anti-join now has no columns of its right side)
        return Concat(ProjectionPruning.same_columns(plan, visited))

    def visit_project(self, plan: Project) -> LogicalPlan:
        return self._without_lost(plan, "exprs")

    def visit_aggregate(self, plan: Aggregate) -> LogicalPlan:
        return self._without_lost(plan, "agg_exprs")

    def _without_lost(self, plan: Project | Aggregate, field: str) -> LogicalPlan:
        """``plan`` over its visited input, without the ``field`` expressions over a
        column that an anti-join there no longer has: nothing above reads them."""
        visited = self.over_visited(plan)
        if visited is plan:
            return plan
        there = set(visited.input.resolve_schema().names)
        exprs: tuple[Expr, ...] = getattr(plan, field)
        kept = tuple(e for e in exprs if get_referenced_columns(e) <= there)
        if len(kept) == len(exprs):
            return visited
        # (a plan of no columns has no rows)
        return with_fields(visited, **{field: kept}) if kept else plan

    def visit_filter(self, plan: Filter) -> LogicalPlan:
        visited = self.over_visited(plan)
        if not (isinstance(visited.input, Join) and visited.input.how == "left"):
            return visited
        if self._read is None:
            self._read = columns_read(self._plan)
        return _as_anti_join(visited, self._read[id(plan)]) or visited
