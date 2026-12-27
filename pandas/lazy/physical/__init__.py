"""
Physical plan representation for lazy pandas.

The operators that a query runs, as nodes of a physical plan:

- ``base`` — :class:`PhysicalPlan`, :class:`ExecutionContext`,
  :class:`PhysicalMaterialize`, shared helpers.
- ``scan`` — package: scans of frames, Parquet and CSV files.
- ``project_filter`` — projection and filter nodes.
- ``groupby`` — package: the hash-aggregate node and the ways it takes.
- ``join`` — package: joins of two tables, join chains and the ways they take.
- ``reshape`` — convert, set/reset index, concat, cached subplan.
- ``fused`` — fused pipeline / filter-agg / join-agg nodes.
- ``sort`` — package: sorts and top-k.
- ``distinct`` — package: distinct rows.
- ``limit`` — the first or last rows, of a table or of each group.
- ``gather``, ``string_keys``, ``batching``, ``partitions``, ``range_parts`` —
  shared by operators: taking rows, text keys as codes, cutting and reading
  ahead batches, rows split by key or by ranges of a key.

``pandas.lazy.planning``, above the pipeline engine, makes and runs plans of them.
"""

from __future__ import annotations

from pandas.lazy.physical.base import (
    ExecutionContext,
    PhysicalMaterialize,
    PhysicalPlan,
)
from pandas.lazy.physical.distinct.distinct import PhysicalDistinct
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
from pandas.lazy.physical.limit import (
    PhysicalGroupByHead,
    PhysicalLimit,
)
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
from pandas.lazy.physical.scan.csv import PhysicalCSVScan
from pandas.lazy.physical.scan.frame import PhysicalScan
from pandas.lazy.physical.scan.parquet import PhysicalParquetScan
from pandas.lazy.physical.sort.sort import PhysicalSort
from pandas.lazy.physical.sort.top_k import PhysicalTopK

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
    "PhysicalProject",
    "PhysicalResetIndex",
    "PhysicalScan",
    "PhysicalSetIndex",
    "PhysicalSort",
    "PhysicalTimeRolling",
    "PhysicalTopK",
    "relevant_storage",
]
