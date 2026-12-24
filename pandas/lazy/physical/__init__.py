"""
Physical plan representation for lazy pandas.

This package defines physical plan nodes (concrete execution strategies) and the
planner that converts an optimized logical plan into one. It was split out of a
single ~8k-line ``physical.py`` module; the submodules are:

- ``base`` — :class:`PhysicalPlan`, :class:`ExecutionContext`,
  :class:`PhysicalMaterialize`, shared helpers.
- ``scans`` — scan nodes (DataFrame/Parquet/CSV).
- ``project_filter`` — projection and filter nodes.
- ``groupby`` — package: the hash-aggregate node and the ways it takes.
- ``join`` — package: joins of two tables, join chains and the ways they take.
- ``reshape`` — convert, set/reset index, concat, cached subplan.
- ``fused`` — fused pipeline / filter-agg / join-agg nodes.
- ``sort_limit`` — sort, top-k, limit, distinct, group-by-head.
- ``gather``, ``string_keys``, ``batching``, ``partitions``, ``range_parts`` —
  shared by operators: taking rows, text keys as codes, cutting and reading
  ahead batches, rows split by key or by ranges of a key.
- ``planner`` — :class:`PhysicalPlanner` and :func:`execute_physical_plan`
  (above the pipeline engine; loaded on first use).

Everything public is re-exported here, so ``from pandas.lazy.physical import X``
keeps working unchanged.
"""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
)

from pandas.lazy.physical.base import (
    ExecutionContext,
    PhysicalMaterialize,
    PhysicalPlan,
)
from pandas.lazy.physical.fused import (
    FusedOperation,
    PhysicalFusedFilterAgg,
    PhysicalFusedJoinAgg,
    PhysicalFusedPipeline,
)
from pandas.lazy.physical.groupby.aggregate import (
    PhysicalHashAggregate,
    relevant_storage,
)
from pandas.lazy.physical.join.chain import PhysicalJoinChain
from pandas.lazy.physical.join.hash_join import PhysicalHashJoin
from pandas.lazy.physical.project_filter import (
    PhysicalFilter,
    PhysicalProject,
)
from pandas.lazy.physical.reshape import (
    PhysicalAsofJoin,
    PhysicalCachedSubplan,
    PhysicalConcat,
    PhysicalResetIndex,
    PhysicalSetIndex,
    PhysicalTimeRolling,
)
from pandas.lazy.physical.scans import (
    PhysicalCSVScan,
    PhysicalParquetScan,
    PhysicalScan,
)
from pandas.lazy.physical.sort_limit import (
    PhysicalDistinct,
    PhysicalGroupByHead,
    PhysicalLimit,
    PhysicalSort,
    PhysicalTopK,
)

if TYPE_CHECKING:
    from pandas.lazy.physical.planner import (
        PhysicalPlanner,
        execute_physical_plan,
        write_physical_plan,
    )


def __getattr__(name: str) -> Any:
    # The planner sits above the pipeline engine, which sits above the
    # operators of this package: importing it here would make every
    # operator module depend on the engine.
    if name in ("PhysicalPlanner", "execute_physical_plan", "write_physical_plan"):
        from pandas.lazy.physical import planner

        return getattr(planner, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ExecutionContext",
    "FusedOperation",
    "PhysicalAsofJoin",
    "PhysicalCSVScan",
    "PhysicalCachedSubplan",
    "PhysicalConcat",
    "PhysicalDistinct",
    "PhysicalFilter",
    "PhysicalFusedFilterAgg",
    "PhysicalFusedJoinAgg",
    "PhysicalFusedPipeline",
    "PhysicalGroupByHead",
    "PhysicalHashAggregate",
    "PhysicalHashJoin",
    "PhysicalJoinChain",
    "PhysicalLimit",
    "PhysicalMaterialize",
    "PhysicalParquetScan",
    "PhysicalPlan",
    "PhysicalPlanner",
    "PhysicalProject",
    "PhysicalResetIndex",
    "PhysicalScan",
    "PhysicalSetIndex",
    "PhysicalSort",
    "PhysicalTimeRolling",
    "PhysicalTopK",
    "execute_physical_plan",
    "relevant_storage",
    "write_physical_plan",
]
