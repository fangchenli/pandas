"""Run one pipeline.

Each operator, and each sink, runs through its own ``execute``: its input is replaced
by one that has the rows already (``PrecomputedInput``, or batches of them).
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

from pandas.lazy.engine import parallel
from pandas.lazy.engine.batch_ops import (
    CUTS_ROWS,
    batch_taker,
    carried_codes,
    through,
)
from pandas.lazy.engine.batches import (
    chain_slot,
    chain_split,
    feeds_concat,
    is_streamed_base,
    is_streamed_left,
    put_together_again,
    scan_reads_whole,
    scanned_again,
    streamed_aggregate,
    streamed_sides,
    streams_into_concat,
    streams_into_join,
    streams_out,
    takes_join_batches,
    window_stages,
)
from pandas.lazy.engine.graph import (
    FILE_SCANS,
    BatchSink,
    Morsel,
    NodeSink,
    Pipeline,
)
from pandas.lazy.engine.parallel import concat_morsel_results
from pandas.lazy.physical import (
    ExecutionContext,
    PhysicalCSVScan,
    PhysicalFusedPipeline,
    PhysicalHashAggregate,
    PhysicalMaterialize,
    PhysicalParquetScan,
    PhysicalPlan,
    PhysicalProject,
    window_stream,
)
from pandas.lazy.physical.base import (
    OnEachBatch,
    PrecomputedInput,
    concat_batches,
    empty_schema_arrays,
    take_finished,
)
from pandas.lazy.physical.batching import (
    gathered,
    read_ahead,
    stream_rows,
)
from pandas.lazy.physical.by_row import works_by_row
from pandas.lazy.physical.children import with_inputs
from pandas.lazy.physical.fused import (
    projected_schema,
    runs_on_dropped_rows,
)
from pandas.lazy.physical.groupby.acero_batches import takes_morsels
from pandas.lazy.physical.join import (
    memory as join_memory,
    stream as join_stream,
)
from pandas.lazy.physical.join.chain import PhysicalJoinChain
from pandas.lazy.physical.reshape import PhysicalCachedSubplan

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pandas.lazy.backends.types import ArrayDict
    from pandas.lazy.expr import Expr
    from pandas.lazy.types import Schema


# The rows of a batch whose text keys are to be numbered
_NUMBERED_ROWS = 1 << 19


def _takes_selection(pipeline: Pipeline) -> bool:
    """Whether ``pipeline`` carries a shared subplan's result straight to
    a consumer that reads a row selection (``SelectedArrays``): a join
    chain, or an aggregate that may group the kept rows in place."""
    from pandas.lazy.physical.base import PhysicalMaterialize

    if not isinstance(pipeline.source_node, PhysicalCachedSubplan):
        return False
    if not all(isinstance(op, PhysicalMaterialize) for op in pipeline.operators):
        return False
    sink = pipeline.sink
    if not isinstance(sink, NodeSink):
        return False
    if isinstance(sink.node, PhysicalJoinChain):
        return True
    return isinstance(sink.node, PhysicalHashAggregate) and (
        sink.node.takes_selection()
    )


def run_pipeline(pipeline: Pipeline, context: ExecutionContext) -> None:
    """Take what the source of ``pipeline`` gives, run its operators on that and hand
    the result to the sink."""
    # An input of a join or concat has a context of its own: the index of its rows
    # goes with the morsel, and the node decides which input's index counts.
    isolated = isinstance(pipeline.sink, NodeSink) and pipeline.sink.n_slots > 1
    ctx = context.clone_for_subplan() if isolated else context
    # (what the join chain of an input left for the aggregate that this
    # pipeline takes its rows from)
    ctx.key_dictionaries = context.key_dictionaries
    ctx.deferred_columns = context.deferred_columns
    ctx.table_keys = context.table_keys
    morsel = _in_batches(pipeline, ctx)
    if morsel is None:
        morsel = _through_operators(pipeline, _source_rows(pipeline, ctx), ctx)
    if isolated and morsel.stream is None:
        morsel.index_names = ctx.index_names
        morsel.index_is_multi = ctx.index_is_multi
        morsel.user_set_index = ctx.user_set_index
    pipeline.sink.consume(morsel, pipeline.sink_slot, ctx)
    del morsel
    if context.memory_budget is not None:
        # what the pipeline freed goes back to the system, for those after it
        context.memory_budget.trim()


def _in_batches(pipeline: Pipeline, ctx: ExecutionContext) -> Morsel | None:
    """The result of a pipeline that takes the rows of its source batch by batch;
    None for one that takes them whole."""
    if streams_into_join(pipeline, ctx):
        return _batches_for_join(pipeline, ctx)
    windows = window_stages(pipeline, ctx)
    if windows is not None:
        return _windows_by_parts(pipeline, windows, ctx)
    if isinstance(pipeline.source_sink, NodeSink):
        return _batches_of_sink(pipeline, pipeline.source_sink, ctx)
    scan = pipeline.source_node
    if not isinstance(scan, FILE_SCANS):
        return None
    taker: PhysicalPlan | None = streamed_aggregate(pipeline, ctx)
    if taker is None and (streams_out(pipeline) or streams_into_concat(pipeline)):
        # the result written, or put together, as the scan reads it
        taker = scan
    if taker is not None:
        return _batches_of_scan(pipeline, scan, taker, ctx)
    if scan_reads_whole(pipeline):
        return None
    return _joined_batches_of_scan(pipeline, scan, ctx)


def _batches_for_join(pipeline: Pipeline, ctx: ExecutionContext) -> Morsel:
    """The batches of a file scan for a join that takes them so."""
    scan = pipeline.source_node
    assert isinstance(scan, FILE_SCANS)
    assert ctx.memory_budget is not None
    rows = join_memory.batch_rows(ctx.memory_budget, scan.output_schema)
    node: PhysicalPlan
    if isinstance(scan, PhysicalCSVScan):
        # each batch through them on the thread that parsed it
        node = dataclasses.replace(scan, batch_ops=tuple(pipeline.operators))
    else:
        node = dataclasses.replace(scan, stream_rows=rows)
        for op in pipeline.operators:
            if not isinstance(op, PhysicalMaterialize):
                node = with_inputs(op, [node])
    # batches a filter thinned out are joined back to about ``rows``
    stream = read_ahead(gathered(node.execute_batches(ctx), rows))
    morsel = Morsel({}, stream=stream)
    slot = chain_slot(pipeline, ctx)
    if slot is not None:
        morsel.split = chain_split(pipeline, ctx, slot)
    else:
        side = streamed_sides(pipeline, ctx)[pipeline.sink_slot]
        morsel.key_range, morsel.split, morsel.sample_key = side
    return morsel


def _windows_by_parts(
    pipeline: Pipeline, windows: window_stream.WindowStages, ctx: ExecutionContext
) -> Morsel:
    """The result of a pipeline with windows, computed part by part of their keys: in
    batches where the sink takes them."""
    scan = pipeline.source_node
    if isinstance(scan, FILE_SCANS):
        node = dataclasses.replace(scan, batch_ops=tuple(windows.before))
        if isinstance(node, PhysicalParquetScan):
            rows = stream_rows(ctx.memory_budget, node.output_schema)
            node = dataclasses.replace(node, stream_rows=rows)
        batches: Iterator[ArrayDict] = read_ahead(node.execute_batches(ctx))
    else:
        source = pipeline.source_sink
        assert isinstance(source, NodeSink)
        parts = source.bound().execute_batches(ctx)
        batches = through(windows.before, parts, ctx)
    stream = window_stream.run_stages(
        windows.stages, batches, ctx, ordered=not pipeline.hides_order
    )
    sink = pipeline.sink
    if (
        isinstance(sink, BatchSink)
        or feeds_concat(pipeline)
        or batch_taker(sink) is not None
        or is_streamed_left(pipeline, ctx)
    ):
        return Morsel({}, stream=stream)
    schema = pipeline.operators[-1].output_schema
    return Morsel(concat_batches(list(stream), schema))


def _batches_of_sink(
    pipeline: Pipeline, source: NodeSink, ctx: ExecutionContext
) -> Morsel | None:
    """The result of a join, concat or sort that gives it in batches, where the sink
    of ``pipeline`` takes them, or a filter leaves out rows of each."""
    ops = pipeline.operators

    def batches() -> Iterator[ArrayDict]:
        return through(ops, source.bound().execute_batches(ctx), ctx)

    if streams_out(pipeline) and (source.streams or source.stream_out):
        return Morsel({}, stream=batches())
    if not source.streams:
        return None
    if takes_join_batches(pipeline, ctx):
        stream = batches()
        if is_streamed_base(pipeline, ctx):
            assert ctx.memory_budget is not None
            schema = source.node.output_schema
            stream = gathered(stream, join_memory.batch_rows(ctx.memory_budget, schema))
        return Morsel(
            {}, stream=stream, again=put_together_again(pipeline, source, ctx)
        )
    if any(isinstance(op, CUTS_ROWS) for op in ops) and all(map(works_by_row, ops)):
        # filtered batch by batch, and only then joined
        return Morsel(join_stream.joined(batches()))
    return None


def _batches_of_scan(
    pipeline: Pipeline,
    scan: PhysicalParquetScan | PhysicalCSVScan,
    taker: PhysicalPlan,
    ctx: ExecutionContext,
) -> Morsel:
    """The batches of a file scan, for ``taker`` or to be written."""
    coded = carried_codes(pipeline, scan, ctx)
    scan = dataclasses.replace(scan, coded=coded)
    if isinstance(scan, PhysicalParquetScan):
        rows = stream_rows(ctx.memory_budget, scan.output_schema)
        if coded and isinstance(taker, PhysicalHashAggregate):
            # (its texts are numbered on other threads as they are read)
            rows = min(rows, _NUMBERED_ROWS)
        scan = dataclasses.replace(scan, stream_rows=rows)
    # (the batches are taken as they are: there is nothing to join)
    ops = [op for op in pipeline.operators if not isinstance(op, PhysicalMaterialize)]
    node = _scan_with_operators(scan, ops, ctx)
    on_each = None
    if isinstance(node, PhysicalParquetScan) and not ctx.source_index_read:
        if _may_mark_rows(node, taker):
            node = dataclasses.replace(node, marks_rows=True)
        if coded and isinstance(taker, PhysicalHashAggregate):
            on_each = OnEachBatch()
            node = dataclasses.replace(node, on_each=on_each)
    stream = node.execute_batches(ctx)
    if not (isinstance(scan, PhysicalParquetScan) and scan.starts_at_once()):
        stream = read_ahead(stream)
    return Morsel(
        {},
        stream=stream,
        coded=coded,
        again=scanned_again(pipeline, node, ctx),
        on_each=on_each,
    )


def _may_mark_rows(scan: PhysicalParquetScan, taker: PhysicalPlan) -> bool:
    """Whether ``taker`` is a group-by that may get the rows that ``scan`` drops too,
    with a mask, and what runs on each batch as well."""
    if not isinstance(taker, PhysicalHashAggregate) or not taker.group_by:
        return False
    schema: Schema | None = scan.output_schema
    for op in scan.batch_ops:
        steps: list[tuple[Expr, ...] | None]
        if isinstance(op, PhysicalProject):
            steps = [op.exprs]
        elif isinstance(op, PhysicalFusedPipeline):
            steps = [step.exprs for step in op.operations]
        else:
            return False
        for exprs in steps:
            # (None: a filter or a limit)
            if exprs is None or not all(
                runs_on_dropped_rows(e._ir, schema) for e in exprs
            ):
                return False
            schema = projected_schema(exprs, schema)
    return True


def _joined_batches_of_scan(
    pipeline: Pipeline,
    scan: PhysicalParquetScan | PhysicalCSVScan,
    ctx: ExecutionContext,
) -> Morsel:
    """The rows of a file scan, read in batches so that a limit ends the read early
    and a filter leaves out rows of each."""
    ops = pipeline.operators
    if isinstance(scan, PhysicalCSVScan):
        node = _scan_with_operators(scan, ops, ctx)
    else:
        node = scan
        for op in ops:
            node = with_inputs(op, [node])
    batches = list(node.execute_batches(ctx))
    if batches:
        return Morsel(concat_morsel_results(batches))
    # an empty result keeps its columns (a scan filtered to nothing, or a limit of 0)
    return Morsel(empty_schema_arrays([scan, *ops][-1].output_schema))


def _scan_with_operators(
    scan: PhysicalParquetScan | PhysicalCSVScan,
    ops: list[PhysicalPlan],
    ctx: ExecutionContext,
) -> PhysicalPlan:
    """``ops`` over ``scan``: where all work by row, each batch goes through them on
    the thread that read it."""
    if ops and not ctx.source_index_read and all(map(works_by_row, ops)):
        by_row = [op for op in ops if not isinstance(op, PhysicalMaterialize)]
        return dataclasses.replace(scan, batch_ops=tuple(by_row))
    node: PhysicalPlan = scan
    for op in ops:
        node = with_inputs(op, [node])
    return node


def _source_rows(pipeline: Pipeline, ctx: ExecutionContext) -> ArrayDict:
    """All rows of the source of ``pipeline``."""
    node, sink = pipeline.source_node, pipeline.source_sink
    if node is not None:
        if _takes_selection(pipeline):
            # only a shared subplan is asked for its selection
            return node.execute_selection(ctx)  # type: ignore[attr-defined]
        return node.execute(ctx)
    assert sink is not None
    return sink.take(ctx) if isinstance(sink, NodeSink) else sink.finalize(ctx)


def _through_operators(
    pipeline: Pipeline, arrays: ArrayDict, ctx: ExecutionContext
) -> Morsel:
    """``arrays`` run through the operators of ``pipeline``: in slices side by side
    where that is faster, else as they are."""
    operators = pipeline.operators
    if operators:
        # the source may hand over its consumer's finished output
        finished = take_finished(operators[0], arrays)
        if finished is not None:
            arrays = finished
            operators = operators[1:]
    # (``dict.values``: a late column is not gathered for its length)
    n_rows = len(next(iter(dict.values(arrays)))) if arrays else 0
    if (
        operators is pipeline.operators
        and n_rows >= parallel.MIN_PARALLEL_ROWS
        and parallel.pipeline_is_morsel_parallel(pipeline)
    ):
        sink = pipeline.sink
        if (
            isinstance(sink, NodeSink)
            and sink.n_slots == 1
            and isinstance(sink.node, PhysicalHashAggregate)
            and takes_morsels(sink.node)
        ):
            # the group-by takes the slices as they are, without joining them
            batches = parallel.run_morsel_parallel(
                pipeline, arrays, ctx, n_rows, return_batches=True
            )
            return Morsel({}, batches=batches)
        return Morsel(parallel.run_morsel_parallel(pipeline, arrays, ctx, n_rows))
    for op in operators:
        child = op.children()[0]
        source = PrecomputedInput(arrays=arrays, schema=child.output_schema)
        arrays = with_inputs(op, [source]).execute(ctx)
    return Morsel(arrays)
