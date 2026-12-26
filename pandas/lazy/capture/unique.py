"""What a plan alone says about the values of its columns."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pandas.lazy.ir import (
    Alias,
    Call,
    FieldRef,
)
from pandas.lazy.naming import extract_output_name
from pandas.lazy.plan import (
    Aggregate,
    Distinct,
    Filter,
    Limit,
    Project,
    Sort,
    TopK,
)

if TYPE_CHECKING:
    from collections.abc import Set as AbstractSet

    from pandas.lazy.expr import Expr
    from pandas.lazy.ir import IRNode
    from pandas.lazy.plan import LogicalPlan

_SAME_COLUMNS = (Filter, Limit, Sort, TopK)
# aggregates that have a value for every group
_ALWAYS_GIVEN = {"sum", "count", "n_unique", "size", "product"}


def is_unique(plan: LogicalPlan, names: AbstractSet[str]) -> bool:
    """Whether no two rows have the same values in all of the columns ``names``."""
    if isinstance(plan, Aggregate):
        return {extract_output_name(key) for key in plan.group_by} <= names
    if isinstance(plan, Distinct):
        if {*(plan.subset or plan.resolve_schema().names)} <= names:
            return True
        return is_unique(plan.input, names)
    if isinstance(plan, Project):
        made_of = (_unaliased(e) for e in plan.exprs if extract_output_name(e) in names)
        return is_unique(
            plan.input, {ir.name for ir in made_of if isinstance(ir, FieldRef)}
        )
    return isinstance(plan, _SAME_COLUMNS) and is_unique(plan.input, names)


def is_a_count_or_sum(plan: LogicalPlan, name: str) -> bool:
    """Whether a column is such an aggregate of groups, which is never missing."""
    if isinstance(plan, (Aggregate, Project)):
        exprs = plan.agg_exprs if isinstance(plan, Aggregate) else plan.exprs
        for expr in exprs:
            if extract_output_name(expr) == name:
                ir = _unaliased(expr)
                if isinstance(plan, Aggregate):
                    return isinstance(ir, Call) and ir.function in _ALWAYS_GIVEN
                return isinstance(ir, FieldRef) and is_a_count_or_sum(
                    plan.input, ir.name
                )
        return False
    return isinstance(plan, _SAME_COLUMNS) and is_a_count_or_sum(plan.input, name)


def _unaliased(expr: Expr) -> IRNode:
    ir = expr._ir
    while isinstance(ir, Alias):
        ir = ir.arg
    return ir
