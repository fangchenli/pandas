"""Which operators work on each row by itself, so that they can run batch by batch."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pandas.lazy.expr_props import is_row_wise
from pandas.lazy.physical.base import PhysicalMaterialize
from pandas.lazy.physical.fused import PhysicalFusedPipeline
from pandas.lazy.physical.project_filter import (
    PhysicalFilter,
    PhysicalProject,
)

if TYPE_CHECKING:
    from pandas.lazy.physical.base import PhysicalPlan


def works_by_row(op: PhysicalPlan) -> bool:
    """Whether ``op`` gives the same rows run on each batch as on all."""
    if isinstance(op, PhysicalMaterialize):
        return True
    if isinstance(op, PhysicalProject):
        return all(is_row_wise(e._ir) for e in op.exprs)
    if isinstance(op, PhysicalFilter):
        return is_row_wise(op.predicate._ir)
    if isinstance(op, PhysicalFusedPipeline):
        return all(f.op_type != "limit" and f.is_row_wise for f in op.operations)
    return False


def filters(op: PhysicalPlan) -> bool:
    """Whether ``op``, which works by row, may leave rows out."""
    if isinstance(op, PhysicalFusedPipeline):
        return any(f.op_type == "filter" for f in op.operations)
    return isinstance(op, PhysicalFilter)
