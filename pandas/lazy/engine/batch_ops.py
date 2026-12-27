"""What a pipeline does with single batches of rows."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pandas.lazy.engine.graph import (
    NodeSink,
    Pipeline,
    Sink,
)
from pandas.lazy.expr_props import is_cheap
from pandas.lazy.physical import (
    ExecutionContext,
    PhysicalCSVScan,
    PhysicalDistinct,
    PhysicalFilter,
    PhysicalFusedPipeline,
    PhysicalHashAggregate,
    PhysicalMaterialize,
    PhysicalParquetScan,
    PhysicalPlan,
    PhysicalProject,
    PhysicalSort,
)
from pandas.lazy.physical.base import (
    PrecomputedInput,
    take_finished,
)
from pandas.lazy.physical.by_row import works_by_row
from pandas.lazy.physical.children import with_inputs
from pandas.lazy.physical.groupby.partials import takes_batches
from pandas.lazy.physical.join import stream as join_stream
from pandas.lazy.physical.text_codes import carried_columns

if TYPE_CHECKING:
    from collections.abc import Iterator

    import pyarrow as pa

    from pandas.lazy.backends.types import ArrayDict


def batch_taker(sink: Sink) -> PhysicalPlan | None:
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


# The dictionaries of text columns that a sort carries as codes take at most
# this share of the budget, as stored in the file
_CODES_SHARE = 0.005


def carried_codes(
    pipeline: Pipeline,
    scan: PhysicalParquetScan | PhysicalCSVScan,
    ctx: ExecutionContext,
) -> dict[str, pa.DataType]:
    """The text columns of a scan that the sort or distinct it feeds takes as
    codes (physical/text_codes.py)."""
    if not all(map(works_by_row, pipeline.operators)):
        # (others may join the batches, and the codes become text)
        return {}
    node = batch_taker(pipeline.sink)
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


def through(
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


# the row-wise operators that may leave rows out
CUTS_ROWS = (PhysicalFilter, PhysicalFusedPipeline)


def cheap(op: PhysicalPlan) -> bool:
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
