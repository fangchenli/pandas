"""Which pipelines take the rows of their source in batches, and which hand their
result on so."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pandas.lazy.engine.batch_ops import (
    CUTS_ROWS,
    batch_taker,
    cheap,
    through,
)
from pandas.lazy.engine.graph import (
    FILE_SCANS,
    BatchSink,
    NodeSink,
    Pipeline,
    PipelineGraph,
)
from pandas.lazy.engine.group_batches import (
    few_computed_groups,
    few_groups,
    many_rows,
)
from pandas.lazy.expr_props import is_cheap
from pandas.lazy.physical import (
    ExecutionContext,
    PhysicalConcat,
    PhysicalCSVScan,
    PhysicalDistinct,
    PhysicalFilter,
    PhysicalHashAggregate,
    PhysicalMaterialize,
    PhysicalParquetScan,
    PhysicalPlan,
    PhysicalProject,
    PhysicalSort,
    window_stream,
)
from pandas.lazy.physical.base import (
    Again,
    StreamedBatches,
)
from pandas.lazy.physical.batching import read_ahead
from pandas.lazy.physical.by_row import works_by_row
from pandas.lazy.physical.children import with_inputs
from pandas.lazy.physical.join import memory as join_memory
from pandas.lazy.physical.join.chain import PhysicalJoinChain
from pandas.lazy.physical.join.hash_join import PhysicalHashJoin
from pandas.lazy.physical.sort.sort import sorts_in_parts

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pandas.lazy.backends.types import ArrayDict
    from pandas.lazy.physical.join.memory import SplitTable


def scan_reads_whole(pipeline: Pipeline) -> bool:
    """Whether a file-scan pipeline reads its file in one piece and then
    runs as a pipeline over an in-memory source does (morsel-parallel
    operators, partial aggregates): a Parquet scan that agrees to
    or CSV scan that agrees to (``reads_whole``) under operators that work row by
    row. A limit among them wants the batches, to stop the read early, and a filter
    those of a CSV file, which come one by one from the parser."""
    return (
        isinstance(pipeline.source_node, FILE_SCANS)
        and all(
            isinstance(op, (PhysicalProject, PhysicalFilter))
            for op in pipeline.operators
        )
        and not (
            isinstance(pipeline.source_node, PhysicalCSVScan)
            and any(isinstance(op, CUTS_ROWS) for op in pipeline.operators)
        )
        and pipeline.source_node.reads_whole()
    )


def streamed_aggregate(
    pipeline: Pipeline, ctx: ExecutionContext
) -> PhysicalPlan | None:
    """The group-by or distinct a pipeline ends in, when it takes the
    batches of the scan or join chain below as they come
    (physical/groupby/stream.py, physical/distinct/stream.py). Those of a scan
    that could be read whole it takes where that is faster."""
    node = batch_taker(pipeline.sink)
    if node is None:
        return None
    scan = pipeline.source_node
    if scan is None:
        # the batches of a join or a concat
        return node if all(map(works_by_row, pipeline.operators)) else None
    if isinstance(node, PhysicalSort):
        return node
    budget = ctx.memory_budget
    if budget is None or not isinstance(scan, FILE_SCANS):
        return node if isinstance(node, PhysicalHashAggregate) else None
    if budget.too_big_to_read_whole(
        budget.choice(scan, "scan_size", lambda: scan.decoded_size())
    ):
        return node
    if (
        isinstance(scan, PhysicalParquetScan)
        and scan.shared is not None
        and scan.shared.has_many_users(ctx)
    ):
        return None
    if isinstance(scan, PhysicalCSVScan):
        # (its parts come from the parser, to join them is an extra step)
        return node if isinstance(node, PhysicalHashAggregate) else None
    if isinstance(node, (PhysicalHashAggregate, PhysicalDistinct)) and budget.choice(
        node,
        "in_batches",
        lambda: (
            few_groups(scan, node)
            or few_computed_groups(pipeline, scan, node, ctx)
            or many_rows(pipeline, scan, node, ctx)
        ),
    ):
        if node.ties_checked:
            # (there is room to keep their order: to find ties would mean to
            # run the query again, and counts nearly always tie)
            node.order_free = node.ties_checked = False
        return node
    return None


def scanned_again(
    pipeline: Pipeline, node: PhysicalPlan, ctx: ExecutionContext
) -> Again | None:
    """How the batches of ``node``, the scan of a pipeline that hands them on and
    what runs on each, are read once more for a distinct; None where that is not
    cheap, or the file may be another by then."""
    scan, sink = pipeline.source_node, pipeline.sink
    if (
        not isinstance(scan, PhysicalParquetScan)
        or not isinstance(sink, NodeSink)
        or not isinstance(sink.node, (PhysicalDistinct, PhysicalConcat))
        or scan.limit is not None
        or ctx.source_index_read
        or not scan.can_read_again(ctx.writes_to)
        or not all(map(cheap, pipeline.operators))
        or (scan.predicate is not None and not is_cheap(scan.predicate._ir))
    ):
        return None
    return Again(lambda: read_ahead(node.execute_batches(ctx)), scan.file_rows())


def put_together_again(
    pipeline: Pipeline, source: NodeSink, ctx: ExecutionContext
) -> Again | None:
    """As ``scanned_again``, for the scans that a concat puts together."""
    if not isinstance(source.node, PhysicalConcat) or not isinstance(
        batch_taker(pipeline.sink), PhysicalDistinct
    ):
        return None
    if not all(map(cheap, pipeline.operators)):
        return None
    parts = [m.again for m in source.morsels() if m.again is not None]
    if len(parts) < source.n_slots:
        return None
    concat = source.node

    def batches() -> Iterator[ArrayDict]:
        inputs = [
            StreamedBatches(part.batches(), child.output_schema)
            for part, child in zip(parts, concat.children(), strict=True)
        ]
        plan = with_inputs(concat, list(inputs))
        return through(pipeline.operators, plan.execute_batches(ctx), ctx)

    return Again(batches, sum(part.rows for part in parts))


def streams_into_join(pipeline: Pipeline, ctx: ExecutionContext) -> bool:
    """Whether a pipeline that reads a file scan into a join hands the
    join the scan's batches: a chain the table that streams through the
    others (physical/join/stream.py), or one that is split by key; a left,
    semi or anti join either table (physical/join/side.py)."""
    slot = chain_slot(pipeline, ctx)
    if slot is not None:
        return (
            slot == pipeline.sink_slot or chain_split(pipeline, ctx, slot) is not None
        )
    return pipeline.sink_slot in streamed_sides(pipeline, ctx)


def streamed_sides(
    pipeline: Pipeline, ctx: ExecutionContext
) -> dict[int, join_memory.StreamedSide]:
    """The tables that the left, outer, semi or anti join which ``pipeline``, a
    file scan alone, feeds takes batch by batch."""
    sink = pipeline.sink
    if (
        isinstance(sink, NodeSink)
        and isinstance(sink.node, PhysicalHashJoin)
        and _reads_scan_alone(pipeline)
        and _joins_in_batches(ctx)
    ):
        return join_memory.streamed_sides(sink.node, ctx.memory_budget)
    return {}


def _joins_in_batches(ctx: ExecutionContext) -> bool:
    """Whether joins may take a table in batches: not when an index goes
    through them."""
    return not (ctx.preserve_index or ctx.user_set_index)


def _reads_scan_alone(pipeline: Pipeline) -> bool:
    """Whether a pipeline is a file scan and only what ``join_memory.base_scan`` looks
    through: a choice of columns, or for a CSV file what works row by row."""
    if isinstance(pipeline.source_node, PhysicalCSVScan):
        return pipeline.source_node.in_batches() and all(
            map(works_by_row, pipeline.operators)
        )
    return isinstance(pipeline.source_node, PhysicalParquetScan) and all(
        isinstance(op, PhysicalMaterialize) or join_memory.picks_columns(op)
        for op in pipeline.operators
    )


def takes_join_batches(pipeline: Pipeline, ctx: ExecutionContext) -> bool:
    """Whether a pipeline over the batches of a join or concat that streams
    hands them on: to a group-by, distinct or sort that takes them, to the
    left side of a join whose rows come in that side's order, to a join chain
    as the table that streams through it, or to a concat."""
    if streamed_aggregate(pipeline, ctx) is not None:
        return True
    return all(map(works_by_row, pipeline.operators)) and (
        is_streamed_left(pipeline, ctx)
        or is_streamed_base(pipeline, ctx)
        or feeds_concat(pipeline)
    )


def is_streamed_base(pipeline: Pipeline, ctx: ExecutionContext) -> bool:
    """Whether a pipeline feeds a join chain with the concat of files, or the distinct
    rows of one, that streams through it."""
    source, sink = pipeline.source_sink, pipeline.sink
    return (
        isinstance(source, NodeSink)
        and isinstance(source.node, (PhysicalConcat, PhysicalDistinct))
        and isinstance(sink, NodeSink)
        and isinstance(sink.node, PhysicalJoinChain)
        and _joins_in_batches(ctx)
        and join_memory.stream_slot(sink.node, ctx.memory_budget) == pipeline.sink_slot
    )


def _takes_batches(pipeline: Pipeline, ctx: ExecutionContext) -> bool:
    """Whether a pipeline takes the result of a join or concat in batches."""
    return (
        streams_out(pipeline)
        or takes_join_batches(pipeline, ctx)
        or window_stream.window_stages(pipeline.operators) is not None
    )


def feeds_concat(pipeline: Pipeline) -> bool:
    """Whether a pipeline feeds a concat whose result is taken in batches."""
    return isinstance(pipeline.sink, NodeSink) and pipeline.sink.gives_batches


def note_batches(graph: PipelineGraph, ctx: ExecutionContext) -> None:
    """Note which concats give their result in batches, those whose consumer
    takes them so (``NodeSink.gives_batches``), and for which of these the
    file scans they put together are too big to read whole
    (``NodeSink.scans_stream``). Also which outer joins do
    (``PhysicalHashJoin.gives_batches``), and which sorts of batches
    (``NodeSink.stream_out``): not those of a frame or a scan read whole, and none
    that may find ties, for which the query runs again."""
    budget = ctx.memory_budget
    if budget is None or ctx.source_index_read or not _joins_in_batches(ctx):
        return
    sizes: dict[int, int] = {}
    sorts: set[int] = set()
    # (a consumer comes after what it reads)
    for pipeline in reversed(graph.pipelines):
        source, scan, sink = pipeline.source_sink, pipeline.source_node, pipeline.sink
        if isinstance(sink, NodeSink) and id(sink) in sorts:
            sink.stream_out = scan is None or (
                isinstance(scan, FILE_SCANS)
                and budget.too_big_to_read_whole(scan.decoded_size())
            )
        if isinstance(source, NodeSink) and isinstance(source.node, PhysicalSort):
            node = source.node
            if (
                not (source.stream_out or node.check_ties or node.tie_sources)
                and sorts_in_parts(node)
                and _takes_batches(pipeline, ctx)
            ):
                sorts.add(id(source))
        elif isinstance(source, NodeSink) and isinstance(source.node, PhysicalConcat):
            source.gives_batches = source.node.fits_in_batches() and _takes_batches(
                pipeline, ctx
            )
            # (the chain has chosen this table for its size)
            source.scans_stream = is_streamed_base(pipeline, ctx)
        elif isinstance(source, NodeSink) and isinstance(source.node, PhysicalHashJoin):
            source.node.gives_batches = _takes_batches(pipeline, ctx)
        elif isinstance(scan, FILE_SCANS) and feeds_concat(pipeline):
            assert isinstance(sink, NodeSink)
            size = sizes.get(id(sink), 0) + scan.decoded_size()
            sizes[id(sink)] = size
            sink.scans_stream |= budget.too_big_to_read_whole(size)


def streams_into_concat(pipeline: Pipeline) -> bool:
    """Whether a pipeline that reads a file scan hands its batches to a
    concat."""
    return (
        feeds_concat(pipeline)
        and isinstance(pipeline.sink, NodeSink)
        and pipeline.sink.scans_stream
        and isinstance(pipeline.source_node, FILE_SCANS)
        and all(map(works_by_row, pipeline.operators))
    )


def is_streamed_left(pipeline: Pipeline, ctx: ExecutionContext) -> bool:
    """Whether a pipeline feeds the left side of a join that takes it in
    batches."""
    sink = pipeline.sink
    return (
        isinstance(sink, NodeSink)
        and pipeline.sink_slot == 0
        and isinstance(sink.node, PhysicalHashJoin)
        and _joins_in_batches(ctx)
        and join_memory.takes_left_batches(sink.node)
    )


def window_stages(
    pipeline: Pipeline, ctx: ExecutionContext
) -> window_stream.WindowStages | None:
    """How a pipeline with windows over partitions runs part by part
    (physical/window_stream.py): over a file scan too big to read whole,
    or a join or distinct that gives its rows in batches."""
    budget = ctx.memory_budget
    if (
        budget is None
        or not _joins_in_batches(ctx)
        or ctx.source_index_read
        or not window_stream.has_windows(pipeline.operators)
    ):
        return None
    scan, source = pipeline.source_node, pipeline.source_sink
    if isinstance(scan, FILE_SCANS):
        if not budget.too_big_to_read_whole(
            budget.choice(scan, "scan_size", lambda: scan.decoded_size())
        ):
            return None
    elif not (isinstance(source, NodeSink) and source.streams):
        return None
    return window_stream.window_stages(pipeline.operators)


def chain_split(
    pipeline: Pipeline, ctx: ExecutionContext, slot: int
) -> SplitTable | None:
    """How the chain that ``pipeline`` feeds splits its table by key."""
    sink = pipeline.sink
    assert isinstance(sink, NodeSink) and isinstance(sink.node, PhysicalJoinChain)
    splits = join_memory.split_tables(sink.node, slot, ctx.memory_budget)
    return splits.get(pipeline.sink_slot)


def chain_slot(pipeline: Pipeline, ctx: ExecutionContext) -> int | None:
    """The base that streams through the join chain that ``pipeline``, a
    file scan alone, feeds; None when it feeds none or none streams."""
    sink = pipeline.sink
    if (
        isinstance(sink, NodeSink)
        and isinstance(sink.node, PhysicalJoinChain)
        and _reads_scan_alone(pipeline)
        and _joins_in_batches(ctx)
    ):
        return join_memory.stream_slot(sink.node, ctx.memory_budget)
    return None


def warn_of_large_joins(graph: PipelineGraph, ctx: ExecutionContext) -> None:
    """Warn, before anything is read, of joins that will hold more than the
    memory budget (``join_memory.warn_of_large_joins``)."""
    if ctx.memory_budget is None:
        return
    joins = {}
    for pipeline in graph.pipelines:
        sink = pipeline.sink
        if isinstance(sink, NodeSink) and isinstance(
            sink.node, (PhysicalJoinChain, PhysicalHashJoin)
        ):
            joins[id(sink.node)] = sink.node
    join_memory.warn_of_large_joins(
        ((node, _joins_in_batches(ctx)) for node in joins.values()), ctx.memory_budget
    )


def streams_out(pipeline: Pipeline) -> bool:
    """Whether the last pipeline of a ``BatchSink`` graph is row-wise
    operators only, so it can take its source batch by batch."""
    return isinstance(pipeline.sink, BatchSink) and all(
        works_by_row(op) for op in pipeline.operators
    )
