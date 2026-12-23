"""
A join chain whose largest table streams through it.

When the largest base of a join chain is a Parquet scan that decodes to
more than a share of the query's memory budget (``STREAM_SHARE``), the
pipeline engine hands the chain that scan's batches as they are read
(``StreamedBatches``) instead of the whole table. A chain is all inner
joins, so its result is the union of each batch's result: the other
tables are run and their lookups built once, for the first batch
(``jointree.KeptTables``), and every batch is probed through them. The
consumer above takes the results batch by batch where it can (a group-by
that takes batches, physical/groupby_stream.py), or joined into one.

Only a chain whose consumer does not see the row order streams
(``order_free``), and not one that leaves columns for the aggregate above
to gather (``deferred``): those are published once for the whole result.
"""

from __future__ import annotations

import dataclasses
from typing import (
    TYPE_CHECKING,
    cast,
)

from pandas.lazy import engine_entry
from pandas.lazy.backends.budget import trim_heap
from pandas.lazy.physical.base import (
    PhysicalMaterialize,
    Projected,
    StreamedBatches,
    concat_batches,
    empty_schema_arrays,
)
from pandas.lazy.physical.join import (
    ChainBatch,
    PhysicalJoinChain,
    _morsel_pipelines,
    string_codes,
)
from pandas.lazy.physical.late import LateColumns
from pandas.lazy.physical.scans import PhysicalParquetScan

if TYPE_CHECKING:
    from collections.abc import (
        Iterable,
        Iterator,
    )

    import numpy as np
    import pyarrow as pa

    from pandas.lazy.backends.budget import MemoryBudget
    from pandas.lazy.backends.types import ArrayDict, ArrayLike
    from pandas.lazy.physical.base import (
        ExecutionContext,
        PhysicalPlan,
    )
    from pandas.lazy.physical.join import Encoder
    from pandas.lazy.types import Schema

# A base streams when its columns decode to more than this share of the
# budget (and it is the chain's largest).
STREAM_SHARE = 0.25
# The batches of a streamed base: their bytes, with the read ahead and the
# joined rows a batch gives, stay within this share of the budget.
_BATCH_SHARE = 0.25
_BATCHES_HELD = 4
_MIN_BATCH_ROWS = 1 << 16
_MAX_BATCH_ROWS = 1 << 23
# String columns of the other tables with at most this many rows are coded
# once for all batches (a nation name); longer ones are gathered.
_CODE_MAX_ROWS = 1 << 16


def base_scan(base: PhysicalPlan) -> PhysicalParquetScan | None:
    """The Parquet scan a chain base reads, under its materialize."""
    while isinstance(base, PhysicalMaterialize):
        base = base.input
    return base if isinstance(base, PhysicalParquetScan) else None


def stream_slot(chain: PhysicalJoinChain, budget: MemoryBudget | None) -> int | None:
    """The base of ``chain`` to stream, or None (see the module docstring);
    the same answer for every pipeline of a query that asks."""
    if (
        budget is None
        or not chain.order_free
        or chain.restore_order
        or chain.deferred
        or not chain.steps
        or not _morsel_pipelines()
    ):
        return None
    return budget.choice(chain, "stream_slot", lambda: _largest_scan(chain, budget))


def _largest_scan(chain: PhysicalJoinChain, budget: MemoryBudget) -> int | None:
    sizes = []
    for base in chain.bases:
        scan = base_scan(base)
        sizes.append(
            -1 if scan is None or scan.limit is not None else scan.decoded_size()
        )
    slot = max(range(len(sizes)), key=sizes.__getitem__)
    if sizes[slot] <= budget.share(STREAM_SHARE):
        return None
    return slot


def batch_rows(budget: MemoryBudget, schema: Schema | None) -> int:
    """Rows per batch of a streamed chain base: as many as the budget
    allows (each batch pays a fixed cost to link and finish the chain)."""
    row_bytes = 64
    if schema is not None:
        row_bytes += sum(
            dt.numpy_dtype.itemsize
            if dt.numpy_dtype is not None and dt.numpy_dtype.kind in "iufbmM"
            else 16
            for dt in schema.fields.values()
        )
    rows = budget.share(_BATCH_SHARE) // (row_bytes * _BATCHES_HELD)
    return int(min(max(rows, _MIN_BATCH_ROWS), _MAX_BATCH_ROWS))


def _shared_codes() -> Encoder:
    """``string_codes``, computed once per column: every batch's codes
    of a column of the kept tables agree, under one dictionary. A column
    of a large table is not coded (None): its batches gather the strings,
    as a chain run whole does when its joined rows are few."""
    made: dict[int, tuple[ArrayLike, tuple[np.ndarray, pa.Array] | None]] = {}

    def encode(arr: ArrayLike) -> tuple[np.ndarray, pa.Array] | None:
        if len(arr) > _CODE_MAX_ROWS:
            return None
        hit = made.get(id(arr))
        if hit is None or hit[0] is not arr:
            hit = made[id(arr)] = (arr, string_codes(arr))
        return hit[1]

    return encode


def chain_batches(
    chain: PhysicalJoinChain,
    context: ExecutionContext,
    base_arrays: list[ArrayDict | StreamedBatches],
    slot: int,
) -> Iterator[ArrayDict]:
    """``chain``'s result, one part per batch of base ``slot`` (the
    ``StreamedBatches`` in ``base_arrays``)."""
    streamed = base_arrays[slot]
    assert isinstance(streamed, StreamedBatches)
    root_names = set(streamed.schema.fields) if streamed.schema is not None else set()
    # a column of the streamed base would be coded batch by batch, each
    # with its own dictionary
    node = dataclasses.replace(
        chain, coded=tuple(c for c in chain.coded if c not in root_names)
    )
    batch = ChainBatch(
        root=slot, kept=engine_entry.kept_tables(), encode=_shared_codes()
    )
    arrays = list(base_arrays)
    budget = context.memory_budget
    trim = budget is not None and budget.explicit
    given = False
    try:
        for part in streamed.execute_batches(context):
            if not part or not len(next(iter(dict.values(part)))):
                continue
            arrays[slot] = part
            given = True
            yield node.execute_arrays(context, cast("list[ArrayDict]", arrays), batch)
            if trim:
                # the batch's joins freed about a batch's worth in many
                # small arrays, which glibc would otherwise keep
                trim_heap()
        if not given:
            arrays[slot] = (
                {} if streamed.schema is None else empty_schema_arrays(streamed.schema)
            )
            yield node.execute_arrays(context, cast("list[ArrayDict]", arrays))
    finally:
        batch.kept.release()


def materialized_batch(arrays: ArrayDict) -> ArrayDict:
    """A batch's late columns gathered (it outlives the batch's arrays)."""
    if isinstance(arrays, LateColumns):
        return dict(arrays.items())
    return arrays


def joined(parts: Iterable[ArrayDict]) -> ArrayDict:
    """The parts of a streamed chain's result as one, a ``Projected``
    result staying one."""
    got = [materialized_batch(p) for p in parts]
    out = concat_batches(got, None)
    if not out and got:
        out = got[0]
    if got and isinstance(got[0], Projected):
        projected = Projected(out)
        projected.levels = got[0].levels
        return projected
    return out
