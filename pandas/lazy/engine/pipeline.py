"""
Pipeline graph: the M1 execution model from lazy_dev/docs/ENGINE_DESIGN.md.

Every physical plan compiles to an explicit graph of Pipelines. A
Pipeline is a source, an ordered chain of streaming operators, and a
Sink. Pipeline breakers (sort, aggregate, join, distinct, ...) become
sinks; a sink's finalized output is the source of downstream pipelines.

Execution still flows through every node's existing ``execute()``: each
operator/breaker is applied by swapping its plan input(s) for a
``PrecomputedInput`` adapter holding already-materialized arrays
(``dataclasses.replace``), so operator logic, context mutations, spill
behavior, and semantics match the recursive executor.

Current state (beyond M1):

- ``PipelineExecutor`` runs pipelines one at a time, in dependency order.
- A pipeline whose operators are all row-wise and which contains a
  compute-bound kernel runs morsel-parallel (``engine/parallel.py``,
  M3); everything else flows as a single morsel.
- Morsel batches feeding an eligible aggregate are handed over
  unconcatenated (``PrecomputedBatches``, G4) and partial-aggregated by
  the aggregate's streaming path on the calling thread.
- Sinks consume whole materialized inputs; there is no incremental
  per-thread sink state yet.
"""

from __future__ import annotations

from abc import (
    ABC,
    abstractmethod,
)
from collections.abc import Generator
import dataclasses
from dataclasses import (
    dataclass,
    field,
)
import threading
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np
import pyarrow as pa

from pandas.lazy import engine_entry
from pandas.lazy.backends.arrow.groupby import distinct_rows
from pandas.lazy.backends.arrow.text_keys import is_text_type
from pandas.lazy.backends.types import n_rows

# gates and entry points of ``parallel`` are read through the module, so
# that a test patching them there is seen here
from pandas.lazy.engine import parallel
from pandas.lazy.engine.parallel import (
    concat_morsel_results,
)
from pandas.lazy.expr_props import is_cheap
from pandas.lazy.naming import extract_output_name
from pandas.lazy.physical import (
    ExecutionContext,
    PhysicalConcat,
    PhysicalCSVScan,
    PhysicalDistinct,
    PhysicalFilter,
    PhysicalFusedPipeline,
    PhysicalHashAggregate,
    PhysicalLimit,
    PhysicalMaterialize,
    PhysicalParquetScan,
    PhysicalPlan,
    PhysicalProject,
    PhysicalScan,
    PhysicalSort,
    PhysicalTopK,
    fused,
    window_stream,
)
from pandas.lazy.physical.base import (
    SELECTION_COL,
    Again,
    PrecomputedInput,
    StreamedBatches,
    TiesSeen,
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
from pandas.lazy.physical.distinct_one_table import fits_one_table
from pandas.lazy.physical.gather import take_all_columns
from pandas.lazy.physical.groupby.acero_batches import takes_morsels
from pandas.lazy.physical.groupby.keys import coded_by_runs
from pandas.lazy.physical.groupby.over_sort import over_sorts
from pandas.lazy.physical.groupby.partials import takes_batches
from pandas.lazy.physical.groupby.stream import (
    batches_per_key,
    table_key_words,
)
from pandas.lazy.physical.join import (
    memory as join_memory,
    stream as join_stream,
)
from pandas.lazy.physical.join.chain import PhysicalJoinChain
from pandas.lazy.physical.join.hash_join import PhysicalHashJoin
from pandas.lazy.physical.reshape import PhysicalCachedSubplan
from pandas.lazy.physical.sort_limit import sorts_in_parts
from pandas.lazy.physical.text_codes import carried_columns
from pandas.lazy.threads import (
    INPUTS_PREFIX,
    runs_pipeline,
    shared_pool,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )

    import pyarrow.dataset as ds

    from pandas.lazy.backends.types import ArrayDict
    from pandas.lazy.engine.decisions import PipelineDecisions
    from pandas.lazy.physical.join.memory import SplitTable
    from pandas.lazy.physical.range_parts import KeySample
    from pandas.lazy.threads import LazyPool
    from pandas.lazy.types import Schema


# Nodes that are pipeline sources (no plan inputs).
_FILE_SCANS = (PhysicalParquetScan, PhysicalCSVScan)
SOURCE_TYPES = (PhysicalScan, *_FILE_SCANS)


def _scan_reads_whole(pipeline: Pipeline) -> bool:
    """Whether a file-scan pipeline reads its file in one piece and then
    runs as a pipeline over an in-memory source does (morsel-parallel
    operators, partial aggregates): a Parquet scan that agrees to
    or CSV scan that agrees to (``reads_whole``) under operators that work row by
    row. A limit among them wants the batches, to stop the read early, and a filter
    those of a CSV file, which come one by one from the parser."""
    return (
        isinstance(pipeline.source_node, _FILE_SCANS)
        and all(
            isinstance(op, (PhysicalProject, PhysicalFilter))
            for op in pipeline.operators
        )
        and not (
            isinstance(pipeline.source_node, PhysicalCSVScan)
            and any(isinstance(op, _CUTS_ROWS) for op in pipeline.operators)
        )
        and pipeline.source_node.reads_whole()
    )


def _batch_taker(sink: Sink) -> PhysicalPlan | None:
    """The group-by, distinct or sort of ``sink`` when it takes its input
    batch by batch."""
    if not (isinstance(sink, NodeSink) and sink.n_slots == 1):
        return None
    node = sink.node
    if (
        (isinstance(node, PhysicalSort) and sink.stream_out)
        or (isinstance(node, PhysicalHashAggregate) and takes_batches(node))
        or isinstance(node, PhysicalDistinct)
    ):
        return node
    return None


def _streamed_aggregate(
    pipeline: Pipeline, ctx: ExecutionContext
) -> PhysicalPlan | None:
    """The group-by or distinct a pipeline ends in, when it takes the
    batches of the scan or join chain below as they come
    (physical/groupby/stream.py, physical/distinct_stream.py). Those of a scan
    that could be read whole it takes where that is faster."""
    node = _batch_taker(pipeline.sink)
    if node is None:
        return None
    scan = pipeline.source_node
    if scan is None:
        # the batches of a join or a concat
        return node if all(map(works_by_row, pipeline.operators)) else None
    if isinstance(node, PhysicalSort):
        return node
    budget = ctx.memory_budget
    if budget is None or not isinstance(scan, _FILE_SCANS):
        return node if isinstance(node, PhysicalHashAggregate) else None
    if budget.too_big_to_read_whole(
        budget.choice(scan, "scan_size", lambda: scan.decoded_size())
    ):
        return node
    if isinstance(scan, PhysicalCSVScan):
        # (its parts come from the parser, to join them is an extra step)
        return node if isinstance(node, PhysicalHashAggregate) else None
    if isinstance(node, (PhysicalHashAggregate, PhysicalDistinct)) and budget.choice(
        node,
        "in_batches",
        lambda: (
            _few_groups(scan, node)
            or _few_computed_groups(pipeline, scan, node, ctx)
            or _many_rows(pipeline, scan, node, ctx)
        ),
    ):
        if node.ties_checked:
            # (there is room to keep their order: to find ties would mean to
            # run the query again, and counts nearly always tie)
            node.order_free = node.ties_checked = False
        return node
    return None


def _scanned_again(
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
        or not all(map(_cheap, pipeline.operators))
        or (scan.predicate is not None and not is_cheap(scan.predicate._ir))
    ):
        return None
    return Again(lambda: read_ahead(node.execute_batches(ctx)), scan.file_rows())


def _put_together_again(
    pipeline: Pipeline, source: NodeSink, ctx: ExecutionContext
) -> Again | None:
    """As ``_scanned_again``, for the scans that a concat puts together."""
    if not isinstance(source.node, PhysicalConcat) or not isinstance(
        _batch_taker(pipeline.sink), PhysicalDistinct
    ):
        return None
    if not all(map(_cheap, pipeline.operators)):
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
        return _through(pipeline.operators, plan.execute_batches(ctx), ctx)

    return Again(batches, sum(part.rows for part in parts))


# The dictionaries of text columns that a sort carries as codes take at most
# this share of the budget, as stored in the file
_CODES_SHARE = 0.005


def _carried_codes(
    pipeline: Pipeline,
    scan: PhysicalParquetScan | PhysicalCSVScan,
    ctx: ExecutionContext,
) -> dict[str, pa.DataType]:
    """The text columns of a scan that the sort or distinct it feeds takes as
    codes (physical/text_codes.py)."""
    if not all(map(works_by_row, pipeline.operators)):
        # (others may join the batches, and the codes become text)
        return {}
    node = _batch_taker(pipeline.sink)
    names = scan.output_schema.names
    if isinstance(node, PhysicalDistinct) and not node.sorted_by:
        # (it numbers the values of a dictionary, and not each row's)
        return scan.codable(carried_columns(names, pipeline.operators, ()), None)
    if isinstance(node, PhysicalHashAggregate) and not node.sorted_by:
        keys, specs = node._keys_and_specs()
        read = {col for _, col, func in specs if func != "count"}
        carried = carried_columns(names, pipeline.operators, ())
        return scan.codable(carried & (set(keys) - read), None)
    if not isinstance(node, PhysicalSort) or ctx.memory_budget is None:
        return {}
    carried = carried_columns(names, pipeline.operators, node.by)
    return scan.codable(carried, ctx.memory_budget.share(_CODES_SHARE))


def _few_groups(
    scan: PhysicalParquetScan, node: PhysicalHashAggregate | PhysicalDistinct
) -> bool:
    """Whether a group-by or distinct over a scan has few groups: then each batch
    shrinks to a small partial table, and reading and grouping batch by batch, on
    all cores at once, is faster than reading whole (TPC-H q1: 4 groups, 2.6 s
    against 4.7). With many groups the batches barely shrink, and the in-memory
    group-by over the whole input is faster (ClickBench q33: 1.2 s against 2.6).

    The groups in the file's first row group tell. Where these are some more, so do
    the range of the key and whether other row groups have the same. A group-by
    without keys always has few."""
    if isinstance(node, PhysicalDistinct):
        keys = _compared(node)
        if scan.file_rows() < _DISTINCT_MIN_ROWS:
            return False
    else:
        keys = [extract_output_name(e) for e in node.group_by]
    if not keys:
        return True
    sample = scan.group_sample(keys, _GROUP_SAMPLE_ROWS)
    if sample is None:
        # (such as for keys computed on the way)
        return False
    groups, rows = sample
    if groups.num_rows <= _FEW_GROUPS * rows:
        return True
    if scan.file_rows() < _SOME_GROUPS_MIN_ROWS:
        return False
    if len(keys) == 1 and isinstance(node, PhysicalHashAggregate):
        ends = scan.key_range(keys[0])
        if ends is not None and ends[1] - ends[0] < _SOME_VALUES:
            return True
    if groups.num_rows > _SOME_GROUPS * rows:
        return False
    for place in (1.0, 0.5):
        sample = scan.group_sample(keys, _GROUP_SAMPLE_ROWS // 4, place)
        if sample is None:
            return False
        others, rows = sample
        both = distinct_rows(pa.concat_tables([groups, others]))
        if both.num_rows - groups.num_rows > _FEW_GROUPS * rows:
            return False
    return True


def _few_computed_groups(
    pipeline: Pipeline,
    scan: PhysicalParquetScan,
    node: PhysicalHashAggregate | PhysicalDistinct,
    ctx: ExecutionContext,
) -> bool:
    """``_few_groups`` for a group-by whose keys are computed on the way, such as the
    year of a date: rows of the first row group tell."""
    keys = _compared(node)
    if (
        isinstance(node, PhysicalDistinct)
        or set(keys) <= set(scan.output_schema.names)
        or scan.file_rows() < _COMPUTED_GROUPS_MIN_ROWS
        or not all(map(_cheap, pipeline.operators))
    ):
        return False
    found = _sampled(pipeline, scan, scan.matching_groups()[:1], ctx)
    if found is None:
        return False
    sample = found[0]
    try:
        table = pa.table({key: pa.array(sample[key]) for key in keys})
        groups = distinct_rows(table)
    except (KeyError, TypeError, pa.ArrowException):
        return False
    return groups.num_rows <= _FEW_GROUPS * table.num_rows


# A group-by or distinct takes the batches of a Parquet scan too big to read
# whole (``MemoryBudget.too_big_to_read_whole``), and where its groups are few
# (``_few_groups``): at most this share of a sample's rows.
_FEW_GROUPS = 0.01
# (up to this share, more samples tell, over files of so many rows)
_SOME_GROUPS = 0.25
_SOME_GROUPS_MIN_ROWS = 1 << 23
# (over fewer rows both ways take about as long where the keys are computed)
_COMPUTED_GROUPS_MIN_ROWS = 1 << 21
# (a whole-number key with so many values at most has few groups in any case)
_SOME_VALUES = 1 << 17
# (over fewer rows a distinct is done at once, in batches or not)
_DISTINCT_MIN_ROWS = 1 << 21
_GROUP_SAMPLE_ROWS = 1 << 16


def _many_rows(
    pipeline: Pipeline,
    scan: PhysicalParquetScan,
    node: PhysicalHashAggregate | PhysicalDistinct,
    ctx: ExecutionContext,
) -> bool:
    """Whether so many rows of a scan reach a group-by or distinct that adding
    batches to one table is faster than reading whole, judged by a sample.

    A group-by needs keys and aggregates that the table takes (groupby/table.py).
    One whole-number key is faster read whole, where its values serve as places,
    and text sooner in batches, as the codes that the file stores, unless nearly
    every row has its own. Keys that come several times in a row are faster read
    whole too.
    """
    if (
        _one_key(node)
        or scan.limit is not None
        or not all(map(_cheap, pipeline.operators))
        or scan.file_rows() < _least_rows(node)
    ):
        return False
    groups = scan.matching_groups()
    rows = sum(n for _, _, n in groups)
    if rows < _least_rows(node):
        return False
    # One row group is mostly enough to say no; a yes takes more of them
    spread = groups[:: max(len(groups) // _SAMPLED_ROW_GROUPS, 1)]
    samples = []
    words = 1
    for some in (groups[:1], spread[1 : _SAMPLED_ROW_GROUPS + 1]):
        if not some:
            continue
        found = _sampled(pipeline, scan, some, ctx)
        if found is None:
            return False
        sample, share = found
        if share * rows < _least_rows(node):
            return False
        if isinstance(node, PhysicalDistinct):
            coded = _carried_codes(pipeline, scan, ctx).keys()
            if not fits_one_table(sample, _compared(node), coded):
                return False
        else:
            needed = table_key_words(node, sample)
            if not needed:
                return False
            words = max(words, needed)
        samples.append(sample)
    keys = _compared(node)
    if isinstance(node, PhysicalHashAggregate) and all(
        coded_by_runs([sample[k] for k in keys], rows) for sample in samples
    ):
        return False
    if words == 1:
        return True
    return len(samples) == 2 and (
        batches_per_key(samples[0], samples[1], keys, share * rows)
        >= _LEAST_BATCHES_PER_KEY
    )


def _sampled(
    pipeline: Pipeline,
    scan: PhysicalParquetScan,
    groups: list[tuple[ds.ParquetFileFragment, int, int]],
    ctx: ExecutionContext,
) -> tuple[ArrayDict, float] | None:
    """Rows of the row groups ``groups`` as they reach the sink of ``pipeline``, and
    the share of the scan's rows that do."""
    found = scan.sample_rows(groups, _GROUP_SAMPLE_ROWS // _SAMPLED_ROW_GROUPS)
    if found is None:
        return None
    sample, n_read = found
    sub = ctx.clone_for_subplan()
    batch = next(_through(pipeline.operators, iter([sample]), sub))
    selection = batch.get(SELECTION_COL)
    if selection is not None:
        batch = take_all_columns(batch, np.flatnonzero(selection))
    return batch, n_rows(batch) / n_read


def _one_key(node: PhysicalHashAggregate | PhysicalDistinct) -> bool:
    """Whether ``node`` has one key, and that is no text, for a distinct a whole
    number."""
    names = _compared(node)
    if len(names) > 1 or any(_are_text(node)):
        return False
    if isinstance(node, PhysicalHashAggregate):
        return True
    dtype = node.output_schema.fields[names[0]].numpy_dtype
    return dtype is not None and dtype.kind in "iu"


def _are_text(node: PhysicalHashAggregate | PhysicalDistinct) -> list[bool]:
    """Which of the keys are text."""
    fields = node.output_schema.fields
    return [
        name in fields and is_text_type(fields[name].arrow_type)
        for name in _compared(node)
    ]


def _least_rows(node: PhysicalHashAggregate | PhysicalDistinct) -> int:
    """From how many rows on batches are faster."""
    if not all(_are_text(node)):
        return _TABLE_MIN_ROWS
    if isinstance(node, PhysicalDistinct):
        return _DISTINCT_MIN_ROWS
    return _TEXT_GROUPS_MIN_ROWS


def _compared(node: PhysicalHashAggregate | PhysicalDistinct) -> list[str]:
    if isinstance(node, PhysicalHashAggregate):
        return [extract_output_name(e) for e in node.group_by]
    return list(node.subset or node.output_schema.names)


# (at 12M rows both ways took as long, at 24M batches 0.5 to 0.9 of the time)
_TABLE_MIN_ROWS = 1 << 24
# (at 5M rows a little slower than whole, at 20M 0.3 to 0.95 of the time)
_TEXT_GROUPS_MIN_ROWS = 1 << 23
_SAMPLED_ROW_GROUPS = 4
# Where the table's keys have two words
_LEAST_BATCHES_PER_KEY = 1.5

# The rows of a batch whose text keys are to be numbered
_NUMBERED_ROWS = 1 << 19


def _streams_into_join(pipeline: Pipeline, ctx: ExecutionContext) -> bool:
    """Whether a pipeline that reads a file scan into a join hands the
    join the scan's batches: a chain the table that streams through the
    others (physical/join/stream.py), or one that is split by key; a left,
    semi or anti join either table (physical/join/side.py)."""
    slot = _chain_slot(pipeline, ctx)
    if slot is not None:
        return (
            slot == pipeline.sink_slot or _chain_split(pipeline, ctx, slot) is not None
        )
    return pipeline.sink_slot in _streamed_sides(pipeline, ctx)


def _streamed_sides(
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
    through them, or they spill as a whole."""
    return not (ctx.spill_enabled or ctx.preserve_index or ctx.user_set_index)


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


def _takes_join_batches(pipeline: Pipeline, ctx: ExecutionContext) -> bool:
    """Whether a pipeline over the batches of a join or concat that streams
    hands them on: to a group-by, distinct or sort that takes them, to the
    left side of a join whose rows come in that side's order, to a join chain
    as the table that streams through it, or to a concat."""
    if _streamed_aggregate(pipeline, ctx) is not None:
        return True
    return all(map(works_by_row, pipeline.operators)) and (
        _is_streamed_left(pipeline, ctx)
        or _is_streamed_base(pipeline, ctx)
        or _feeds_concat(pipeline)
    )


def _is_streamed_base(pipeline: Pipeline, ctx: ExecutionContext) -> bool:
    """Whether a pipeline feeds a join chain with the concat of files that
    streams through it."""
    source, sink = pipeline.source_sink, pipeline.sink
    return (
        isinstance(source, NodeSink)
        and isinstance(source.node, PhysicalConcat)
        and isinstance(sink, NodeSink)
        and isinstance(sink.node, PhysicalJoinChain)
        and _joins_in_batches(ctx)
        and join_memory.stream_slot(sink.node, ctx.memory_budget) == pipeline.sink_slot
    )


def _takes_batches(pipeline: Pipeline, ctx: ExecutionContext) -> bool:
    """Whether a pipeline takes the result of a join or concat in batches."""
    return (
        _streams_out(pipeline)
        or _takes_join_batches(pipeline, ctx)
        or window_stream.window_stages(pipeline.operators) is not None
    )


def _feeds_concat(pipeline: Pipeline) -> bool:
    """Whether a pipeline feeds a concat whose result is taken in batches."""
    return isinstance(pipeline.sink, NodeSink) and pipeline.sink.gives_batches


def _note_batches(graph: PipelineGraph, ctx: ExecutionContext) -> None:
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
                isinstance(scan, _FILE_SCANS)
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
            source.scans_stream = _is_streamed_base(pipeline, ctx)
        elif isinstance(source, NodeSink) and isinstance(source.node, PhysicalHashJoin):
            source.node.gives_batches = _takes_batches(pipeline, ctx)
        elif isinstance(scan, _FILE_SCANS) and _feeds_concat(pipeline):
            assert isinstance(sink, NodeSink)
            size = sizes.get(id(sink), 0) + scan.decoded_size()
            sizes[id(sink)] = size
            sink.scans_stream |= budget.too_big_to_read_whole(size)


def _streams_into_concat(pipeline: Pipeline) -> bool:
    """Whether a pipeline that reads a file scan hands its batches to a
    concat."""
    return (
        _feeds_concat(pipeline)
        and isinstance(pipeline.sink, NodeSink)
        and pipeline.sink.scans_stream
        and isinstance(pipeline.source_node, _FILE_SCANS)
        and all(map(works_by_row, pipeline.operators))
    )


def _is_streamed_left(pipeline: Pipeline, ctx: ExecutionContext) -> bool:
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


def _window_stages(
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
    if isinstance(scan, _FILE_SCANS):
        if not budget.too_big_to_read_whole(
            budget.choice(scan, "scan_size", lambda: scan.decoded_size())
        ):
            return None
    elif not (isinstance(source, NodeSink) and source.streams):
        return None
    return window_stream.window_stages(pipeline.operators)


def _chain_split(
    pipeline: Pipeline, ctx: ExecutionContext, slot: int
) -> SplitTable | None:
    """How the chain that ``pipeline`` feeds splits its table by key."""
    sink = pipeline.sink
    assert isinstance(sink, NodeSink) and isinstance(sink.node, PhysicalJoinChain)
    splits = join_memory.split_tables(sink.node, slot, ctx.memory_budget)
    return splits.get(pipeline.sink_slot)


def _chain_slot(pipeline: Pipeline, ctx: ExecutionContext) -> int | None:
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


def _warn_of_large_joins(graph: PipelineGraph, ctx: ExecutionContext) -> None:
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


def _through(
    operators: list[PhysicalPlan], batches: Iterator[ArrayDict], ctx: ExecutionContext
) -> Iterator[ArrayDict]:
    """Each batch run through a pipeline's row-wise operators (a
    materialize has nothing to join: the consumer takes batches)."""
    for arrays in batches:
        ops = operators
        if ops:
            finished = take_finished(ops[0], arrays)
            if finished is not None:
                arrays = finished
                ops = ops[1:]
        for op in ops:
            if isinstance(op, PhysicalMaterialize):
                continue
            child = op.children()[0]
            arrays = with_inputs(
                op, [PrecomputedInput(arrays=arrays, schema=child.output_schema)]
            ).execute(ctx)
        yield join_stream.materialized_batch(arrays)


# Nodes that stream morsel-by-morsel and therefore chain inside one
# pipeline. Everything else terminates a pipeline as a sink.
# PhysicalMaterialize is included: with a PrecomputedInput input its
# execute() is a pass-through plus bookkeeping, identical to today.
STREAMING_TYPES = (
    PhysicalFilter,
    PhysicalProject,
    PhysicalFusedPipeline,
    PhysicalLimit,
    PhysicalMaterialize,
)


@dataclass
class Morsel:
    """A unit of data flowing through a pipeline.

    M1 uses a single morsel per pipeline (the whole input); ``seq``
    exists for the order-preserving merges of M3+. Index metadata rides
    along when the producing pipeline ran in an isolated sub-context
    (multi-input sinks), mirroring how join/concat capture each side's
    metadata from their per-side cloned contexts.
    """

    arrays: ArrayDict
    seq: int = 0
    # G4: when set, the producing pipeline skipped concatenation and the
    # consuming (aggregate) sink streams these batches instead.
    batches: list[Any] | None = None
    # a file scan's batches, read as the consuming group-by asks for them
    stream: Iterator[ArrayDict] | None = None
    # how the join it goes to splits this table
    split: SplitTable | None = None
    # the range of the key, when a semi or anti join only marks it
    key_range: tuple[int, int] | None = None
    # values of the key of ``stream``, for a join in ranges of it
    sample_key: Callable[[], list[KeySample]] | None = None
    # the text columns of ``stream`` that are codes
    coded: dict[str, pa.DataType] | None = None
    # how ``stream`` is read once more
    again: Again | None = None
    index_names: list[Any] | None = None
    index_is_multi: bool = False
    user_set_index: bool = False


@dataclasses.dataclass
class PrecomputedBatches:
    """Adapter: a plan input whose result is a list of ready batches.

    ``supports_streaming`` is True, so PhysicalHashAggregate's existing
    streaming (map/reduce) path consumes the batches via
    ``execute_batches`` — partial-aggregating each instead of requiring
    one materialized input (the G4 win: no full-width concatenation of a
    filtered 17M-row intermediate). Batches are coalesced to ~2M rows per
    yield to amortize per-batch aggregation overhead.
    """

    batches: list[Any]
    schema: Schema | None = None
    COALESCE_ROWS = 2_000_000

    supports_streaming = True

    def execute(self, context: ExecutionContext) -> ArrayDict:

        return concat_morsel_results(self.batches) if self.batches else {}

    def execute_batches(self, context: ExecutionContext) -> Iterator[Any]:

        group: list[ArrayDict] = []
        rows = 0
        for b in self.batches:
            group.append(b)
            rows += len(next(iter(b.values()))) if b else 0
            if rows >= self.COALESCE_ROWS:
                yield concat_morsel_results(group)
                group, rows = [], 0
        if group:
            yield concat_morsel_results(group)

    def children(self) -> list[PhysicalPlan]:
        return []

    @property
    def output_schema(self) -> Schema:
        return self.schema  # type: ignore[return-value]


class Sink(ABC):
    """A pipeline terminator: consumes morsels, produces a result."""

    @abstractmethod
    def consume(self, morsel: Morsel, slot: int, context: ExecutionContext) -> None:
        """Accept a morsel from the pipeline feeding input ``slot``."""

    @abstractmethod
    def finalize(self, context: ExecutionContext) -> ArrayDict:
        """Produce the sink's output after all inputs are consumed."""


class CollectSink(Sink):
    """Terminal sink: the query result."""

    def __init__(self) -> None:
        self._arrays: ArrayDict | None = None

    def consume(self, morsel: Morsel, slot: int, context: ExecutionContext) -> None:
        self._arrays = morsel.arrays

    def finalize(self, context: ExecutionContext) -> ArrayDict:
        assert self._arrays is not None, "CollectSink finalized before consume"
        return self._arrays


class BatchSink(CollectSink):
    """Terminal sink that hands the result on batch by batch
    (``LazyFrame.sink_parquet``): ``write`` is called for each, and
    nothing is kept. The last pipeline streams into it where it can: from
    a file scan, a join chain that streams, or a sort that merges spilled
    runs."""

    def __init__(self, write: Callable[[ArrayDict], None]) -> None:
        super().__init__()
        self._write = write

    def consume(self, morsel: Morsel, slot: int, context: ExecutionContext) -> None:
        if morsel.stream is not None:
            stream = morsel.stream
            try:
                for batch in stream:
                    self._write(batch)
            finally:
                # (an error of ``write`` keeps it alive in its traceback)
                if isinstance(stream, Generator):
                    stream.close()
        elif morsel.batches is not None:
            for batch in morsel.batches:
                self._write(batch)
        else:
            self._write(morsel.arrays)

    def finalize(self, context: ExecutionContext) -> ArrayDict:
        return {}


def _streams_out(pipeline: Pipeline) -> bool:
    """Whether the last pipeline of a ``BatchSink`` graph is row-wise
    operators only, so it can take its source batch by batch."""
    return isinstance(pipeline.sink, BatchSink) and all(
        works_by_row(op) for op in pipeline.operators
    )


# the row-wise operators that may leave rows out
_CUTS_ROWS = (PhysicalFilter, PhysicalFusedPipeline)


def _cheap(op: PhysicalPlan) -> bool:
    """Whether to run ``op`` on every row once more costs little."""
    if isinstance(op, PhysicalMaterialize):
        return True
    if isinstance(op, PhysicalProject):
        return all(is_cheap(e._ir) for e in op.exprs)
    if isinstance(op, PhysicalFilter):
        return is_cheap(op.predicate._ir)
    if isinstance(op, PhysicalFusedPipeline):
        return all(
            is_cheap(e._ir)
            for f in op.operations
            for e in (f.predicate, *(f.exprs or ()))
            if e is not None
        )
    return False


class NodeSink(Sink):
    """A pipeline breaker, wrapping the node's existing execution logic.

    M1 form: collect each input pipeline's (single) morsel into its
    slot, then run the node with PrecomputedInput inputs. M4/M5 replace
    specific NodeSinks with truly parallel accumulate/merge sinks
    behind this same interface.
    """

    def __init__(self, node: PhysicalPlan, n_slots: int) -> None:
        self.node = node
        self.n_slots = n_slots
        self._slots: list[Morsel | None] = [None] * n_slots
        self._result: ArrayDict | None = None
        # a sort whose consumer takes its result in batches
        self.stream_out = False
        # a concat whose consumer takes its result in batches
        self.gives_batches = False
        # and whether that comes from the batches of the scans it reads
        self.scans_stream = False

    def consume(self, morsel: Morsel, slot: int, context: ExecutionContext) -> None:
        self._slots[slot] = morsel

    def morsels(self) -> list[Morsel]:
        """What came for each input."""
        return [m for m in self._slots if m is not None]

    @property
    def streams(self) -> bool:
        """Whether an input is a file scan's batches, read as they are
        asked for."""
        return any(m is not None and m.stream is not None for m in self._slots)

    def finalize(self, context: ExecutionContext) -> ArrayDict:
        if self._result is None:
            self._result = self.bound().execute(context)
            # the inputs are not needed again
            self._slots = [None] * self.n_slots
        return self._result

    def take(self, context: ExecutionContext) -> ArrayDict:
        """The result, for the one pipeline that reads it: the sink keeps
        nothing after (a finished input of a later operator would stay
        held until the query ends)."""
        result = self.finalize(context)
        self._result = None
        return result

    def bound(self) -> PhysicalPlan:
        """The node over its inputs as they came."""
        children = self.node.children()
        # PrecomputedBatches stands in for a plan without being one
        inputs: list[Any] = [
            (
                StreamedBatches(
                    batches=m.stream,  # type: ignore[union-attr]
                    schema=child.output_schema,
                    split=m.split,  # type: ignore[union-attr]
                    key_range=m.key_range,  # type: ignore[union-attr]
                    coded=m.coded,  # type: ignore[union-attr]
                    sample_key=m.sample_key,  # type: ignore[union-attr]
                    again=m.again,  # type: ignore[union-attr]
                )
                if m.stream is not None  # type: ignore[union-attr]
                else PrecomputedBatches(
                    batches=m.batches,  # type: ignore[union-attr]
                    schema=child.output_schema,
                )
                if m.batches is not None  # type: ignore[union-attr]
                else PrecomputedInput(
                    arrays=m.arrays,  # type: ignore[union-attr]
                    schema=child.output_schema,
                    index_names=m.index_names,  # type: ignore[union-attr]
                    index_is_multi=m.index_is_multi,  # type: ignore[union-attr]
                    user_set_index=m.user_set_index,  # type: ignore[union-attr]
                )
            )
            for m, child in zip(self._slots, children, strict=True)
        ]
        return with_inputs(self.node, inputs)


@dataclass
class Pipeline:
    """source → [streaming operators] → sink (one input slot of it)."""

    pid: int
    # Exactly one of the two sources is set:
    source_node: PhysicalPlan | None  # a scan
    source_sink: Sink | None  # upstream breaker's output
    operators: list[PhysicalPlan]
    sink: Sink
    sink_slot: int
    # Set by the decision layer (engine/decisions.py)
    decisions: PipelineDecisions | None = None
    # whether nothing sees the order of the rows it hands its sink
    hides_order: bool = False

    def describe(self) -> str:
        if self.source_node is not None:
            src = type(self.source_node).__name__
        else:
            src = f"sink:{type(self.source_sink).__name__}"
            if isinstance(self.source_sink, NodeSink):
                src = f"sink:{type(self.source_sink.node).__name__}"
        ops = " -> ".join(type(op).__name__ for op in self.operators) or "(passthrough)"
        dst = type(self.sink).__name__
        if isinstance(self.sink, NodeSink):
            dst = f"{type(self.sink.node).__name__}Sink"
        text = f"P{self.pid}: {src} -> [{ops}] -> {dst}[slot {self.sink_slot}]"
        if self.decisions is not None:
            text += f"\n      {self.decisions.describe()}"
        return text


@dataclass
class PipelineGraph:
    """All pipelines of a query, in execution (topological) order."""

    pipelines: list[Pipeline] = field(default_factory=list)
    collect_sink: CollectSink | None = None

    def describe(self) -> str:
        lines = ["Pipeline graph:"]
        lines += [f"  {p.describe()}" for p in self.pipelines]
        return "\n".join(lines)


@dataclass
class _OpenPipeline:
    """Compiler state: a pipeline whose sink is not yet assigned."""

    source_node: PhysicalPlan | None
    source_sink: Sink | None
    operators: list[PhysicalPlan]


class PipelineCompiler:
    """Compile a physical plan tree into a PipelineGraph."""

    def __init__(self) -> None:
        self._graph = PipelineGraph()
        self._next_pid = 1

    def compile(self, plan: PhysicalPlan) -> PipelineGraph:
        open_pipeline = self._compile(plan)
        sink = CollectSink()
        self._close(open_pipeline, sink, slot=0)
        self._graph.collect_sink = sink
        return self._graph

    def _compile(self, node: PhysicalPlan) -> _OpenPipeline:
        if isinstance(node, SOURCE_TYPES):
            return _OpenPipeline(source_node=node, source_sink=None, operators=[])

        if isinstance(node, STREAMING_TYPES):
            open_pipeline = self._compile(node.children()[0])
            open_pipeline.operators.append(node)
            return open_pipeline

        # Breaker (or any node without special handling): terminate each
        # input's pipeline into a NodeSink wrapping this node.
        children = node.children()
        if not children:
            # Leaf node we don't recognize as a source (defensive):
            # treat as a source.
            return _OpenPipeline(source_node=node, source_sink=None, operators=[])
        sink = NodeSink(node, n_slots=len(children))
        for slot, child in enumerate(children):
            self._close(self._compile(child), sink, slot)
        return _OpenPipeline(source_node=None, source_sink=sink, operators=[])

    def _close(self, open_pipeline: _OpenPipeline, sink: Sink, slot: int) -> None:
        self._graph.pipelines.append(
            Pipeline(
                pid=self._next_pid,
                source_node=open_pipeline.source_node,
                source_sink=open_pipeline.source_sink,
                operators=open_pipeline.operators,
                sink=sink,
                sink_slot=slot,
            )
        )
        self._next_pid += 1


# An input of a multi-input sink gets its own thread when it does real work
# over at least this many rows (see ``_subtree_rows``).
_CONCURRENT_INPUT_MIN_ROWS = 100_000


def _plan_rows(node: PhysicalPlan, counted: set[int], top: bool = True) -> int:
    """Rows of the largest scan that ``node``'s subtree does real work on;
    0 for a bare scan under projections, and for a shared subplan already
    counted for another input (it runs once; the other input waits)."""
    from pandas.lazy.physical.base import PhysicalMaterialize
    from pandas.lazy.physical.project_filter import PhysicalProject
    from pandas.lazy.physical.scans import PhysicalScan

    if isinstance(node, PhysicalCachedSubplan):
        if id(node.inner) in counted:
            return 0
        counted.add(id(node.inner))
        return _plan_rows(node.inner, counted, top=False) or _scan_rows(node.inner)
    if isinstance(node, PhysicalScan):
        return 0
    children = node.children()
    if isinstance(node, (PhysicalMaterialize, PhysicalProject)):
        return max((_plan_rows(c, counted, False) for c in children), default=0)
    if isinstance(node, PhysicalFusedPipeline) and node.chain_selection:
        # the join chain above runs this filter; here it stays pending
        if (
            not node.shared_selection
            and _scan_rows(node) >= fused._CHAIN_PENDING_MIN_ROWS
        ):
            return 0
    return _scan_rows(node)


def _scan_rows(node: PhysicalPlan) -> int:
    from pandas.lazy.physical.scans import PhysicalScan

    best = 0
    stack = [node]
    while stack:
        cur = stack.pop()
        if isinstance(cur, PhysicalScan):
            best = max(best, len(cur.df))
        inner = getattr(cur, "inner", None)
        if inner is not None and not cur.children():
            stack.append(inner)
        stack.extend(cur.children())
    return best


def _subtree_rows(
    feeder: Pipeline, producers: dict[int, list[Pipeline]], counted: set[int]
) -> int:
    """``_plan_rows`` over the pipelines that feed ``feeder``."""
    best = 0
    stack = [feeder]
    while stack:
        p = stack.pop()
        if p.source_sink is not None:
            stack.extend(producers.get(id(p.source_sink), []))
            node = getattr(p.source_sink, "node", None)
            if node is not None:
                # a breaker (join, aggregate, sort...) over its inputs
                best = max(best, _breaker_rows(node, counted))
        elif p.source_node is not None and p.operators:
            rows = _plan_rows(p.source_node, counted) or _scan_rows(p.source_node)
            work = [op for op in p.operators if _plan_rows_op(op, rows) > 0]
            if work:
                best = max(best, rows)
        elif p.source_node is not None:
            best = max(best, _plan_rows(p.source_node, counted))
    return best


def _plan_rows_op(op: PhysicalPlan, rows: int) -> int:
    """``rows`` when the streaming operator ``op`` does work on them."""
    from pandas.lazy.physical.base import PhysicalMaterialize
    from pandas.lazy.physical.project_filter import PhysicalProject

    if isinstance(op, (PhysicalMaterialize, PhysicalProject)):
        return 0
    if isinstance(op, PhysicalFusedPipeline) and op.chain_selection:
        if not op.shared_selection and rows >= fused._CHAIN_PENDING_MIN_ROWS:
            return 0
    return rows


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


def _breaker_rows(node: PhysicalPlan, counted: set[int]) -> int:
    return _scan_rows(node)


def _inputs_pool() -> LazyPool:
    """Threads for the inputs of multi-input sinks (see ``run_inputs``).
    They mostly wait on the pools their inputs use, so their number does
    not follow the thread count."""
    return shared_pool(INPUTS_PREFIX, workers=8)


class PipelineExecutor:
    """Run a PipelineGraph.

    Children close before parents during compilation, so graph order is
    topological: every pipeline's source sink is finalized before the
    pipeline runs. ``execute`` runs the graph either in that order on one
    thread, or (parallel-engine phase 1) by walking dependencies from the
    collect sink and running the independent input subtrees of each
    multi-input sink (join sides, concat parts) on their own threads.
    """

    def execute(self, graph: PipelineGraph, context: ExecutionContext) -> ArrayDict:
        _note_batches(graph, context)
        _warn_of_large_joins(graph, context)
        if _concurrent_pipelines_enabled(graph, context):
            self._execute_concurrent(graph, context)
        else:
            for pipeline in graph.pipelines:
                self._run_pipeline(pipeline, context)
        assert graph.collect_sink is not None
        return graph.collect_sink.finalize(context)

    def _execute_concurrent(
        self, graph: PipelineGraph, context: ExecutionContext
    ) -> None:
        """Dependency-driven execution with concurrent independent subtrees.

        Each subtree feeding one input of a multi-input sink runs in its
        own cloned context (index metadata, CSE cache and deferred columns
        start fresh, as for the isolated pipeline that already fed that
        input), so concurrent subtrees share no mutable execution state
        except the shared-subplan cache, which is per-key locked.
        """

        producers: dict[int, list[Pipeline]] = {}
        for p in graph.pipelines:
            producers.setdefault(id(p.sink), []).append(p)
        done: set[int] = set()
        done_lock = threading.Lock()

        def run_subtree(p: Pipeline, ctx: ExecutionContext) -> None:
            if p.source_sink is not None:
                run_inputs(p.source_sink, ctx)
            with done_lock:
                if p.pid in done:
                    return
                done.add(p.pid)
            self._run_pipeline(p, ctx)

        def run_inputs(sink: Sink, ctx: ExecutionContext) -> None:
            feeders = producers.get(id(sink), [])
            if len(feeders) <= 1:
                for f in feeders:
                    run_subtree(f, ctx)
                return
            errors: list[BaseException] = []

            def side(f: Pipeline) -> None:
                try:
                    run_subtree(f, ctx.clone_for_subplan())
                except BaseException as exc:  # re-raised on the caller
                    errors.append(exc)

            # Only inputs with real work over many rows are worth a thread:
            # a bare scan or a small filter is Python glue, and two threads
            # of that only hand the GIL back and forth (q11, q14, q12 and
            # q13 were ~10% slower with every input on its own thread).
            counted: set[int] = set()
            heavy = [
                f
                for f in feeders
                if _subtree_rows(f, producers, counted) >= _CONCURRENT_INPUT_MIN_ROWS
            ]
            if len(heavy) < 2:
                for f in feeders:
                    side(f)
                    if errors:
                        raise errors[0]
                return
            # the first heavy input and the light ones run here, the other
            # heavy ones on a kept pool (starting a thread per input cost
            # ~0.2 ms each). An input the pool has not started by the time
            # this thread is free is taken back and run here, so a thread
            # never waits on a pool it occupies.
            pool = _inputs_pool()
            futures = [(f, pool.submit(side, f)) for f in heavy[1:]]
            side(heavy[0])
            for f in feeders:
                if not any(f is h for h in heavy):
                    side(f)
            for f, fut in reversed(futures):
                if fut.cancel():
                    side(f)
            with runs_pipeline(False):
                for _, fut in futures:
                    if not fut.cancelled():
                        fut.result()
            if errors:
                raise errors[0]

        terminal = [p for p in graph.pipelines if p.sink is graph.collect_sink]
        for p in terminal:
            run_subtree(p, context)
        # anything the walk did not reach (defensive) runs in graph order
        for p in graph.pipelines:
            if p.pid not in done:
                done.add(p.pid)
                self._run_pipeline(p, context)

    def _run_pipeline(self, pipeline: Pipeline, context: ExecutionContext) -> None:
        with runs_pipeline():
            self._run_one(pipeline, context)
        budget = context.memory_budget
        if budget is not None:
            # what the pipeline freed goes back to the system, for the
            # pipelines after it
            budget.trim()

    def _run_one(self, pipeline: Pipeline, context: ExecutionContext) -> None:
        # Pipelines feeding a multi-input sink run in an isolated
        # sub-context, mirroring how join/concat executed each side
        # in a clone before; their metadata is captured on the
        # morsel and replayed by PrecomputedInput inside the node's own
        # per-side clones, so the node's existing metadata-merge
        # logic (join: left wins; concat: first wins) is unchanged.
        isolated = isinstance(pipeline.sink, NodeSink) and pipeline.sink.n_slots > 1
        ctx = context.clone_for_subplan() if isolated else context
        # (what the join chain of an input left for the aggregate that this
        # pipeline takes its rows from)
        ctx.key_dictionaries = context.key_dictionaries
        ctx.deferred_columns = context.deferred_columns
        ctx.table_keys = context.table_keys
        node: PhysicalPlan

        # M6 / streaming restoration: file-scan-sourced pipelines run
        # through the nodes' native execute_batches protocol — the
        # scan's batches are the natural morsels, and embedded limits
        # terminate the read early (a head(1000) over a multi-file
        # glob must not read every file). Materializing the scan via
        # execute() before applying the chain — M1's original shape —
        # read 4 files completely for 1000 rows (2,788 ms vs 137 ms).
        if _streams_into_join(pipeline, ctx):
            scan = pipeline.source_node
            assert isinstance(scan, _FILE_SCANS)
            assert ctx.memory_budget is not None
            rows = join_memory.batch_rows(ctx.memory_budget, scan.output_schema)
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
            slot = _chain_slot(pipeline, ctx)
            if slot is not None:
                morsel.split = _chain_split(pipeline, ctx, slot)
            else:
                side = _streamed_sides(pipeline, ctx)[pipeline.sink_slot]
                morsel.key_range, morsel.split, morsel.sample_key = side
            pipeline.sink.consume(morsel, pipeline.sink_slot, ctx)
            return
        windows = _window_stages(pipeline, ctx)
        if windows is not None:
            self._run_windows(pipeline, windows, ctx)
            return
        if (
            pipeline.source_node is not None
            and isinstance(pipeline.source_node, _FILE_SCANS)
            and (
                _streamed_aggregate(pipeline, ctx) is not None
                or _streams_out(pipeline)
                or _streams_into_concat(pipeline)
                or not _scan_reads_whole(pipeline)
            )
        ):
            node = pipeline.source_node
            streamed: PhysicalPlan | None = _streamed_aggregate(pipeline, ctx)
            if streamed is None and (
                _streams_out(pipeline) or _streams_into_concat(pipeline)
            ):
                # the result written, or put together, as the scan reads it
                streamed = pipeline.source_node
            ops = pipeline.operators
            coded: dict[str, pa.DataType] = {}
            if streamed is not None:
                coded = _carried_codes(pipeline, node, ctx)
                node = dataclasses.replace(node, coded=coded)
                if isinstance(node, PhysicalParquetScan):
                    rows = stream_rows(ctx.memory_budget, node.output_schema)
                    if coded and isinstance(streamed, PhysicalHashAggregate):
                        # (its texts are numbered on other threads as they are read)
                        rows = min(rows, _NUMBERED_ROWS)
                    node = dataclasses.replace(node, stream_rows=rows)
            if (
                (streamed is not None or isinstance(node, PhysicalCSVScan))
                and not ctx.source_index_read
                and ops
                and all(works_by_row(op) for op in ops)
            ):
                # each batch through them on the thread that read it
                node = dataclasses.replace(
                    node,
                    batch_ops=tuple(
                        op for op in ops if not isinstance(op, PhysicalMaterialize)
                    ),
                )
                ops = []
            for op in ops:
                if streamed is not None and isinstance(op, PhysicalMaterialize):
                    # the group-by takes the batches unjoined
                    continue
                node = with_inputs(op, [node])
            if streamed is not None:
                pipeline.sink.consume(
                    Morsel(
                        {},
                        stream=read_ahead(node.execute_batches(ctx)),
                        coded=coded,
                        again=_scanned_again(pipeline, node, ctx),
                    ),
                    pipeline.sink_slot,
                    ctx,
                )
                return
            batches = list(node.execute_batches(ctx))

            if batches:
                arrays = concat_morsel_results(batches)
            else:
                # an empty result keeps its columns (a scan filtered to
                # nothing, or a limit of 0)
                last = [pipeline.source_node, *pipeline.operators][-1]
                arrays = empty_schema_arrays(last.output_schema)
        else:
            if pipeline.source_node is not None:
                if _takes_selection(pipeline):
                    # only a shared subplan is asked for its selection
                    arrays = pipeline.source_node.execute_selection(ctx)  # type: ignore[attr-defined]
                else:
                    arrays = pipeline.source_node.execute(ctx)
            else:
                source = pipeline.source_sink
                assert source is not None
                if (
                    isinstance(source, NodeSink)
                    and _streams_out(pipeline)
                    and (source.streams or source.stream_out)
                ):
                    # the result written as the chain or the sort gives it
                    parts = source.bound().execute_batches(ctx)
                    stream = _through(pipeline.operators, parts, ctx)
                    pipeline.sink.consume(
                        Morsel({}, stream=stream), pipeline.sink_slot, ctx
                    )
                    return
                if (
                    isinstance(source, NodeSink)
                    and source.streams
                    and _takes_join_batches(pipeline, ctx)
                ):
                    # a join streaming a scan through: its result is taken
                    # batch by batch
                    parts = source.bound().execute_batches(ctx)
                    stream = _through(pipeline.operators, parts, ctx)
                    again = _put_together_again(pipeline, source, ctx)
                    if _is_streamed_base(pipeline, ctx):
                        assert ctx.memory_budget is not None
                        schema = source.node.output_schema
                        rows = join_memory.batch_rows(ctx.memory_budget, schema)
                        stream = gathered(stream, rows)
                    pipeline.sink.consume(
                        Morsel({}, stream=stream, again=again), pipeline.sink_slot, ctx
                    )
                    return
                if (
                    isinstance(source, NodeSink)
                    and source.streams
                    and any(isinstance(op, _CUTS_ROWS) for op in pipeline.operators)
                    and all(map(works_by_row, pipeline.operators))
                ):
                    # filtered batch by batch, and only then joined
                    parts = source.bound().execute_batches(ctx)
                    arrays = join_stream.joined(
                        _through(pipeline.operators, parts, ctx)
                    )
                    pipeline.sink.consume(Morsel(arrays), pipeline.sink_slot, ctx)
                    return
                arrays = (
                    source.take(ctx)
                    if isinstance(source, NodeSink)
                    else source.finalize(ctx)
                )

            # M3: stateless pipelines over in-memory sources run their
            # operator chain morsel-parallel (engine/parallel.py); the
            # sequential single-morsel path remains the universal
            # default.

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
                # G4: a pipeline feeding an eligible aggregate hands its
                # morsels over unconcatenated; the aggregate's streaming
                # map/reduce path partial-aggregates them, skipping the
                # full-width materialization of the filtered intermediate.
                sink_node = (
                    pipeline.sink.node
                    if isinstance(pipeline.sink, NodeSink)
                    and pipeline.sink.n_slots == 1
                    else None
                )
                if isinstance(sink_node, PhysicalHashAggregate) and takes_morsels(
                    sink_node
                ):
                    batches = parallel.run_morsel_parallel(
                        pipeline, arrays, ctx, n_rows, return_batches=True
                    )
                    morsel = Morsel({}, batches=batches)
                    pipeline.sink.consume(morsel, pipeline.sink_slot, ctx)
                    return
                arrays = parallel.run_morsel_parallel(pipeline, arrays, ctx, n_rows)
            else:
                for op in operators:
                    child = op.children()[0]
                    bound = with_inputs(
                        op,
                        [PrecomputedInput(arrays=arrays, schema=child.output_schema)],
                    )
                    arrays = bound.execute(ctx)

        morsel = Morsel(arrays)
        if isolated:
            morsel.index_names = ctx.index_names
            morsel.index_is_multi = ctx.index_is_multi
            morsel.user_set_index = ctx.user_set_index
        pipeline.sink.consume(morsel, pipeline.sink_slot, ctx)

    @staticmethod
    def _run_windows(
        pipeline: Pipeline, windows: window_stream.WindowStages, ctx: ExecutionContext
    ) -> None:
        """Run a pipeline with windows part by part of their keys, its
        result handed on in batches where the sink takes them."""
        scan = pipeline.source_node
        if isinstance(scan, _FILE_SCANS):
            node = dataclasses.replace(scan, batch_ops=tuple(windows.before))
            if isinstance(node, PhysicalParquetScan):
                rows = stream_rows(ctx.memory_budget, node.output_schema)
                node = dataclasses.replace(node, stream_rows=rows)
            batches = read_ahead(node.execute_batches(ctx))
        else:
            source = pipeline.source_sink
            assert isinstance(source, NodeSink)
            parts = source.bound().execute_batches(ctx)
            batches = _through(windows.before, parts, ctx)
        stream = window_stream.run_stages(
            windows.stages, batches, ctx, ordered=not pipeline.hides_order
        )
        sink = pipeline.sink
        if (
            isinstance(sink, BatchSink)
            or _feeds_concat(pipeline)
            or _batch_taker(sink) is not None
            or _is_streamed_left(pipeline, ctx)
        ):
            morsel = Morsel({}, stream=stream)
        else:
            schema = pipeline.operators[-1].output_schema
            morsel = Morsel(concat_batches(list(stream), schema))
        sink.consume(morsel, pipeline.sink_slot, ctx)


def _concurrent_pipelines_enabled(
    graph: PipelineGraph, context: ExecutionContext
) -> bool:
    """Run independent pipeline subtrees concurrently? Off for spilling
    (the spill manager is not thread-safe) and for index preservation
    (index metadata flows through the shared context)."""
    try:
        import pandas as pd

        enabled = pd.get_option("compute.lazy.concurrent_pipelines")
    except (ImportError, KeyError, OSError):
        enabled = True
    return (
        bool(enabled)
        and len(graph.pipelines) > 2
        and not context.preserve_index
        and context._spill_config is None
        and context._spill_manager is None
    )


def write_as_pipelines(
    plan: PhysicalPlan, context: ExecutionContext, write: Callable[[ArrayDict], None]
) -> None:
    """Run ``plan`` and hand its result to ``write`` batch by batch
    (``BatchSink``). No sort checks for ties: rows already written could
    not be taken back."""
    from pandas.lazy.engine.decisions import annotate_decisions

    plan = over_sorts(plan, context)
    graph = annotate_decisions(
        PipelineCompiler().compile(plan), order_relaxed=context.order_relaxed
    )
    out = BatchSink(write)
    collect = graph.collect_sink
    for pipeline in graph.pipelines:
        if pipeline.sink is not collect:
            continue
        pipeline.sink = out
        source = pipeline.source_sink
        if (
            isinstance(source, NodeSink)
            and isinstance(source.node, PhysicalSort)
            and _streams_out(pipeline)
            and sorts_in_parts(source.node)
        ):
            source.stream_out = True
            source.node.codes_out = all(
                isinstance(op, PhysicalMaterialize) for op in pipeline.operators
            )
    graph.collect_sink = out
    PipelineExecutor().execute(graph, context)


def execute_as_pipelines(plan: PhysicalPlan, context: ExecutionContext) -> ArrayDict:
    """Compile a physical plan to a pipeline graph and execute it."""
    from pandas.lazy.engine.decisions import annotate_decisions

    plan = over_sorts(plan, context)
    graph = annotate_decisions(
        PipelineCompiler().compile(plan),
        order_relaxed=context.order_relaxed,
        check_ties=True,
    )
    try:
        return PipelineExecutor().execute(graph, context)
    except TiesSeen:
        pass
    # a sort found ties among rows whose order a join chain did not keep:
    # run again keeping it
    _keep_orders(plan)
    context.key_dictionaries.clear()
    context.deferred_columns.clear()
    context.table_keys.clear()
    graph = annotate_decisions(
        PipelineCompiler().compile(plan), order_relaxed=context.order_relaxed
    )
    return PipelineExecutor().execute(graph, context)


def _keep_orders(plan: PhysicalPlan) -> None:
    """Undo the decisions that let a join or a group-by drop its
    order for a sort that checks for ties (the decision layer then makes
    the others)."""
    stack = [plan]
    seen: set[int] = set()
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, (PhysicalSort, PhysicalTopK)):
            node.check_ties = False
            node.tie_sources = ()
        elif isinstance(node, PhysicalJoinChain):
            node.order_free = False
        elif isinstance(
            node, (PhysicalHashAggregate, PhysicalHashJoin, PhysicalDistinct)
        ):
            node.order_free = False
            node.order_dropped.seen = False
            node.ties_checked = False
        stack.extend(node.children())


def render_pipelines(plan: PhysicalPlan) -> str:
    """Render the pipeline graph for explain(physical=True)."""
    from pandas.lazy.engine.decisions import annotate_decisions

    return annotate_decisions(PipelineCompiler().compile(plan)).describe()


engine_entry.execute_plan = execute_as_pipelines
