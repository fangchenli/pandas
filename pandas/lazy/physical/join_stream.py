"""
A join chain whose largest table streams through it.

When the largest base of a join chain is a Parquet scan too big to read
whole (``MemoryBudget.too_big_to_read_whole``), the pipeline engine hands
the chain that scan's batches as they are read (``StreamedBatches``)
instead of the whole table. A chain is all inner
joins, so its result is the union of each batch's result: the other
tables are run and their lookups built once, for the first batch
(``jointree.KeptTables``), and every batch is probed through them. The
consumer above takes the results batch by batch where it can (a group-by
that takes batches, physical/groupby_stream.py), or joined into one.

Only a chain whose consumer does not see the row order streams
(``order_free``), and not one that leaves columns for the aggregate above
to gather (``deferred``): those are published once for the whole result.

What a join holds from start to end (the kept tables, or every table of one
that does not stream) has to fit in memory whatever the budget. Before a
query reads any data, ``warn_of_large_joins`` works that size out from the
Parquet footers and warns when it is more than the budget.
"""

from __future__ import annotations

import dataclasses
import functools
import math
import warnings
from typing import (
    TYPE_CHECKING,
    cast,
)

from pandas.util._exceptions import find_stack_level

from pandas.lazy import engine_entry
from pandas.lazy.backends.budget import MemoryBudgetWarning
from pandas.lazy.physical.base import (
    PhysicalMaterialize,
    Projected,
    StreamedBatches,
    concat_batches,
    empty_schema_arrays,
)
from pandas.lazy.physical.join import (
    ChainBatch,
    PhysicalHashJoin,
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

# The batches of a streamed base: their bytes, with the read ahead and the
# joined rows a batch gives, stay within this share of the budget.
_BATCH_SHARE = 0.15
_BATCHES_HELD = 4
_MIN_BATCH_ROWS = 1 << 16
_MAX_BATCH_ROWS = 1 << 23
# String columns of the other tables with at most this many rows are coded
# once for all batches (a nation name); longer ones are gathered.
_CODE_MAX_ROWS = 1 << 16
# The tables a warning of a join too big for the budget names: those of at
# least this share of what it holds
_NAMED_SHARE = 0.1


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
    if not budget.too_big_to_read_whole(sizes[slot]):
        return None
    return slot


def _probed_from(
    chain: PhysicalJoinChain, slot: int
) -> dict[int, tuple[int, list[str]]] | None:
    """The tables of ``chain`` in the order they are reached from base
    ``slot``: each base's ``(base that probes it, its key columns)``. None
    when a step joins to columns of two tables."""
    owner: dict[str, int] = dict.fromkeys(chain.bases[0].output_schema.fields, 0)
    links: list[tuple[int, list[str], int, list[str]]] = []
    for i, step in enumerate(chain.steps, start=1):
        pairs = step.key_pairs() or []
        owners = {owner.get(left) for left, _ in pairs}
        parent = owners.pop() if len(owners) == 1 else None
        if parent is None:
            return None
        links.append((parent, [p[0] for p in pairs], i, [p[1] for p in pairs]))
        for name in chain.bases[i].output_schema.fields:
            owner.setdefault(name, i)
    found: dict[int, tuple[int, list[str]]] = {}
    reached = [slot]
    for base in reached:
        for a, a_keys, b, b_keys in links:
            for here, there, keys in ((a, b, b_keys), (b, a, a_keys)):
                if here == base and there != slot and there not in found:
                    found[there] = (base, keys)
                    reached.append(there)
    return found


def _lookup_size(scan: PhysicalParquetScan, n_rows: int, keys: list[str]) -> int:
    """About the bytes of the lookup over all ``n_rows`` rows of ``scan``."""
    spans = [scan.key_span(key) for key in keys]
    span = math.prod(s for s in spans if s is not None) if None not in spans else None
    # (a table read only for its keys filters: its lookup gives no rows)
    member = set(scan.output_schema.fields) <= set(keys)
    return engine_entry.lookup_bytes(n_rows, span, member)


def held_tables(
    join: PhysicalJoinChain | PhysicalHashJoin, slot: int | None
) -> tuple[dict[str, int], bool]:
    """``(bytes per Parquet file, whether that is all)`` that ``join``
    holds until it ends: every table but the one that streams (base
    ``slot``) and the lookups those are probed through. Without a ``slot``
    every table is read whole; their lookups, which depend on how the join
    runs, are left out.

    A table is counted when its rows are known before it is read: a scan
    without a filter. So is its lookup, unless a table below it may drop
    some of its rows first."""
    bases = join.children()
    scans = [base_scan(base) for base in bases]
    rows = [None if scan is None else scan.row_count() for scan in scans]
    held: dict[str, int] = {}
    known = True
    for i, (scan, n_rows) in enumerate(zip(scans, rows, strict=True)):
        if i == slot:
            continue
        if scan is None or n_rows is None:
            known = False
            continue
        held[scan.path] = held.get(scan.path, 0) + scan.held_size(n_rows)
    if slot is None or not isinstance(join, PhysicalJoinChain):
        return held, known and slot is not None
    probed = _probed_from(join, slot)
    if probed is None:
        return held, False
    filtered = {i for i, n_rows in enumerate(rows) if n_rows is None}
    # (from the far end of the tree, so a table comes after those below it)
    for i, (parent, keys) in reversed(probed.items()):
        scan, n_rows = scans[i], rows[i]
        if i in filtered or scan is None or n_rows is None:
            filtered.add(parent)
            known = False
        else:
            held[scan.path] += _lookup_size(scan, n_rows, keys)
    return held, known


def warn_of_large_joins(
    joins: Iterable[tuple[PhysicalJoinChain | PhysicalHashJoin, int | None]],
    budget: MemoryBudget,
) -> None:
    """Warn of each of a query's ``joins`` (with the base that streams, if
    one does) that holds more than ``budget`` for as long as it runs. Each
    is looked at once a query, also when ties make the query run again."""
    for join, slot in joins:
        budget.choice(
            join, "size_checked", functools.partial(_warn_if_large, join, slot, budget)
        )


def _warn_if_large(
    join: PhysicalJoinChain | PhysicalHashJoin, slot: int | None, budget: MemoryBudget
) -> None:
    held, known = held_tables(join, slot)
    total = sum(held.values())
    if total <= budget.limit:
        return
    tables = ", ".join(
        f"{path}: {_gb(size)}"
        for path, size in sorted(held.items(), key=lambda item: -item[1])
        if size >= _NAMED_SHARE * total
    )
    warnings.warn(
        f"lazy: a join will hold {'about' if known else 'at least'} "
        f"{_gb(total)} in memory ({tables}), more than the memory budget of "
        f"{_gb(budget.limit)}. The query may run out of memory: filter these "
        "tables, or read fewer of their columns, before the join, or raise "
        "memory_budget if more memory is free.",
        MemoryBudgetWarning,
        stacklevel=find_stack_level(),
    )


def _gb(nbytes: int) -> str:
    if nbytes < 10**8:
        return f"{nbytes / 1e6:.3g} MB"
    return f"{nbytes / 1e9:.1f} GB"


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
    given = False
    try:
        for part in streamed.execute_batches(context):
            if not part or not len(next(iter(dict.values(part)))):
                continue
            arrays[slot] = part
            given = True
            yield node.execute_arrays(context, cast("list[ArrayDict]", arrays), batch)
            if budget is not None:
                # the batch's joins freed about a batch's worth in many
                # small arrays, which glibc would otherwise keep
                budget.trim()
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
