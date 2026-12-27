"""The small Parquet files of a query read side by side, before its pipelines run.

The pipelines of a query run one after the other, and most of a small read is work that
no other thread helps with: a query that joins six small tables spent 25 ms on them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pandas.lazy.engine import key_filters
from pandas.lazy.engine.batches import (
    streams_into_concat,
    streams_into_join,
)
from pandas.lazy.engine.graph import NodeSink
from pandas.lazy.physical import (
    PhysicalFilter,
    PhysicalMaterialize,
    PhysicalParquetScan,
    PhysicalProject,
)
from pandas.lazy.threads import (
    READ_PREFIX,
    on_engine_thread,
    shared_pool,
    thread_count,
)

if TYPE_CHECKING:
    from pandas.lazy.engine.graph import (
        Pipeline,
        PipelineGraph,
    )
    from pandas.lazy.physical import ExecutionContext


def start_small_reads(
    graph: PipelineGraph, context: ExecutionContext
) -> list[PhysicalParquetScan]:
    """Start to read the small files that joins and concats take whole. The scans, whose
    reads are to be cancelled if the query ends without them."""
    if thread_count() <= 1 or context.source_index_read or on_engine_thread():
        return []
    scans = [
        pipeline.source_node
        for pipeline in graph.pipelines
        if _is_small_read(pipeline, context)
    ]
    found = [scan for scan in scans if isinstance(scan, PhysicalParquetScan)]
    if len(found) < 2:
        return []
    pool = shared_pool(READ_PREFIX + "-small")
    for scan in found:
        scan.read_ahead(pool, context)
    return found


def _is_small_read(pipeline: Pipeline, context: ExecutionContext) -> bool:
    """Whether ``pipeline`` reads a small file whole, for a join or concat."""
    scan, sink = pipeline.source_node, pipeline.sink
    return (
        isinstance(scan, PhysicalParquetScan)
        and isinstance(sink, NodeSink)
        and sink.n_slots > 1
        and scan.limit is None
        and scan.shared is None
        and scan.file_rows() < key_filters._MIN_ROWS
        and scan.reads_whole()
        and all(
            isinstance(op, (PhysicalMaterialize, PhysicalProject, PhysicalFilter))
            for op in pipeline.operators
        )
        and not streams_into_join(pipeline, context)
        and not streams_into_concat(pipeline)
    )
