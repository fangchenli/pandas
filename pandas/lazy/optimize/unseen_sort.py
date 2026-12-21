"""
Drop a sort whose order no result can show: the right side of a join.

An inner or left join gives its rows in the order of the left side; the
right side's order only orders the matches of one left row among
themselves. So a Sort under the right side is unseen when that side has at
most one row per join key (it is grouped by the keys, or made distinct on
them). Under a semi or anti join the right side only decides which left
rows are kept, so its order never shows. Eager-style code sorts a
group-by result before merging it (captured TPC-H q21 did).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pandas.lazy.ir import (
    Alias,
    FieldRef,
)
from pandas.lazy.optimize.base import PlanVisitor
from pandas.lazy.plan import (
    Aggregate,
    Distinct,
    Filter,
    Join,
    Project,
    Sort,
)

if TYPE_CHECKING:
    from pandas.lazy.plan import LogicalPlan


def _plain_name(expr_ir: object) -> tuple[str, str] | None:
    """(output name, input name) of a plain or renamed column reference."""
    if isinstance(expr_ir, FieldRef):
        return expr_ir.name, expr_ir.name
    if isinstance(expr_ir, Alias) and isinstance(expr_ir.arg, FieldRef):
        return expr_ir.name, expr_ir.arg.name
    return None


def unique_on(plan: LogicalPlan, keys: frozenset[str]) -> bool:
    """Whether ``plan`` is known to have at most one row per value of
    ``keys`` (False when not known)."""
    if isinstance(plan, Aggregate):
        names = []
        for expr in plan.group_by:
            plain = _plain_name(expr._ir)
            if plain is None:
                return False
            names.append(plain[0])
        return bool(names) and set(names) <= keys
    if isinstance(plan, Distinct):
        subset = plan.subset
        if subset is None:
            subset = tuple(plan.input.resolve_schema().names)
        return set(subset) <= keys
    if isinstance(plan, (Filter, Sort)):
        return unique_on(plan.input, keys)
    if isinstance(plan, Project):
        renamed: dict[str, str] = {}
        for expr in plan.exprs:
            plain = _plain_name(expr._ir)
            if plain is not None:
                renamed[plain[0]] = plain[1]
        if not keys <= renamed.keys():
            return False
        return unique_on(plan.input, frozenset(renamed[k] for k in keys))
    return False


def _right_keys(plan: Join) -> frozenset[str]:
    if plan.on is not None:
        return frozenset(plan.on)
    if plan.right_on is not None:
        return frozenset(plan.right_on)
    return frozenset()


def _without_sort(plan: LogicalPlan) -> LogicalPlan | None:
    """``plan`` with a Sort at its top (or under plain projections) taken
    out; None when there is none."""
    if isinstance(plan, Sort):
        return plan.input
    if isinstance(plan, Project):
        inner = _without_sort(plan.input)
        if inner is not None:
            return Project(inner, plan.exprs)
    return None


class UnseenSortRemoval(PlanVisitor):
    """Remove a Sort under the right side of a join where it cannot show."""

    def visit_join(self, plan: Join) -> LogicalPlan:
        left = self.visit(plan.left)
        right = self.visit(plan.right)
        unsorted = _without_sort(right)
        if unsorted is not None:
            keys = _right_keys(plan)
            if plan.how in ("semi", "anti") or (
                plan.how in ("inner", "left") and keys and unique_on(unsorted, keys)
            ):
                right = unsorted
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
