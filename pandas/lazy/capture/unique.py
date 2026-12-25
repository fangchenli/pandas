"""Whether a plan alone says that no value of a column comes twice."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pandas.lazy.ir import (
    Alias,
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
    from pandas.lazy.plan import LogicalPlan


def is_unique(plan: LogicalPlan, name: str) -> bool:
    if isinstance(plan, Aggregate):
        return [extract_output_name(key) for key in plan.group_by] == [name]
    if isinstance(plan, Distinct):
        if list(plan.subset or plan.resolve_schema().names) == [name]:
            return True
        return is_unique(plan.input, name)
    if isinstance(plan, Project):
        for expr in plan.exprs:
            if extract_output_name(expr) == name:
                ir = expr._ir
                while isinstance(ir, Alias):
                    ir = ir.arg
                return isinstance(ir, FieldRef) and is_unique(plan.input, ir.name)
        return False
    if isinstance(plan, (Filter, Limit, Sort, TopK)):
        return is_unique(plan.input, name)
    return False
