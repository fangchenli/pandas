"""
A join chain whose largest table streams through it.

When the largest base of a join chain is a file scan too big to read
whole (``MemoryBudget.too_big_to_read_whole``), the pipeline engine hands
the chain that scan's batches as they are read (``StreamedBatches``)
instead of the whole table. A chain is all inner
joins, so its result is the union of each batch's result: the other
tables are run and their lookups built once, for the first batch
(``jointree.KeptTables``), and every batch is probed through them. The
consumer above takes the results batch by batch where it can (a group-by
that takes batches, physical/groupby/stream.py), or joined into one. The
distinct rows of such a scan stream through a chain in the same way.

A chain whose consumer sees the row order streams its first table only: the
rows come in that table's order, and each batch's are put in the order of the
joins as written. No chain streams that leaves columns for the aggregate above
to gather (``deferred``): those are published once for the whole result.

Which table streams, and which of the others would not fit and are split by
key, is decided before anything is read (physical/join/memory.py). A split
table's batches are written to disk part by part, and the chain runs once
for each group of parts (physical/join/split.py).
"""

from __future__ import annotations

import dataclasses
from typing import (
    TYPE_CHECKING,
    cast,
)

from pandas.lazy import engine_entry
from pandas.lazy.backends.arrow.chunks import in_one_piece
from pandas.lazy.physical.base import (
    Projected,
    StreamedBatches,
    concat_batches,
    empty_schema_arrays,
)
from pandas.lazy.physical.join.chain import ChainBatch
from pandas.lazy.physical.join.composite import SelectedArrays
from pandas.lazy.physical.join.split import (
    Run,
    split_runs,
)
from pandas.lazy.physical.late import LateColumns
from pandas.lazy.physical.string_keys import string_codes

if TYPE_CHECKING:
    from collections.abc import (
        Iterable,
        Iterator,
    )

    import numpy as np
    import pyarrow as pa

    from pandas.lazy.backends.types import (
        ArrayDict,
        ArrayLike,
    )
    from pandas.lazy.physical.base import (
        ExecutionContext,
    )
    from pandas.lazy.physical.join.chain import (
        Encoder,
        PhysicalJoinChain,
    )

# String columns of the other tables with at most this many rows are coded
# once for all batches (a nation name); longer ones are gathered.
_CODE_MAX_ROWS = 1 << 16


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
    splits = {
        i: arrays.split
        for i, arrays in enumerate(base_arrays)
        if isinstance(arrays, StreamedBatches) and arrays.split is not None
    }
    # a column of the streamed base, or of a split one, would be coded
    # batch by batch, each with its own dictionary
    changing: set[str] = set()
    for i in (slot, *splits):
        schema = cast("StreamedBatches", base_arrays[i]).schema
        changing |= set() if schema is None else set(schema.fields)
    # (not again for each batch: the joins that the morsels do not take with it)
    first = None if splits else chain.joins_first(_columns(base_arrays))
    if first is not None and first < slot:
        head, chain = chain.in_two(_columns(base_arrays), first)
        held = cast("list[ArrayDict]", base_arrays[: first + 1])
        base_arrays = [head.execute_arrays(context, held), *base_arrays[first + 1 :]]
        slot -= first
    node = dataclasses.replace(
        chain, coded=tuple(c for c in chain.coded if c not in changing)
    )
    batch = ChainBatch(
        root=slot, kept=engine_entry.kept_tables(), encode=_shared_codes()
    )
    runs: Iterable[Run]
    if splits:
        runs = split_runs(chain, context, base_arrays, slot, splits)
    else:
        runs = [Run({}, streamed.execute_batches(context))]
    # (every batch gathers from the other tables' columns)
    arrays = [in_one_piece(a) if type(a) is dict else a for a in base_arrays]
    budget = context.memory_budget
    given = False
    try:
        for run in runs:
            for i in run.tables:
                # (the rows before are let go first)
                arrays[i] = {}
                batch.kept.renew(i)
            for i, load in run.tables.items():
                arrays[i] = in_one_piece(load())
            for part in run.batches:
                if not part or not len(next(iter(dict.values(part)))):
                    continue
                arrays[slot] = part
                given = True
                yield node.execute_arrays(
                    context, cast("list[ArrayDict]", arrays), batch
                )
                if budget is not None:
                    # the batch's joins freed about a batch's worth in many
                    # small arrays, which glibc would otherwise keep
                    budget.trim()
        if not given:
            for i in (slot, *splits):
                schema = cast("StreamedBatches", base_arrays[i]).schema
                arrays[i] = {} if schema is None else empty_schema_arrays(schema)
            yield node.execute_arrays(context, cast("list[ArrayDict]", arrays))
    finally:
        batch.kept.release()


def _columns(tables: list[ArrayDict | StreamedBatches]) -> list[Iterable[str]]:
    """The names of the columns of each table."""
    return [
        (table.schema.fields if table.schema is not None else ())
        if isinstance(table, StreamedBatches)
        else table
        for table in tables
    ]


def materialized_batch(arrays: ArrayDict) -> ArrayDict:
    """A batch's late columns gathered (it outlives the batch's arrays), and only the
    rows that a filter below a join marked."""
    if isinstance(arrays, SelectedArrays):
        return arrays.materialize()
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
