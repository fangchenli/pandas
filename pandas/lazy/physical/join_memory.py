"""
Which tables a join holds in memory, from the Parquet footers alone.

A join chain keeps every table but the one that streams through it
(physical/join_stream.py), with their lookups, from its first batch to its
last. Before a query reads any data this module decides

- which table streams (``stream_slot``: the largest);
- which of the others are split by key because together they may not fit
  (``split_tables``; they are joined group by group, physical/join_split.py);
- whether what is left, or a join that does not stream at all, is more than
  the budget (``warn_of_large_joins``).
"""

from __future__ import annotations

import functools
import warnings
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    NamedTuple,
)

import numpy as np
import pyarrow as pa

from pandas.lazy import engine_entry
from pandas.lazy.backends.budget import (
    MemoryBudget,
    MemoryBudgetWarning,
)
from pandas.lazy.physical.base import PhysicalMaterialize
from pandas.lazy.physical.groupby_stream import (
    PART_BITS,
    PARTS,
    key_hashes,
)
from pandas.lazy.physical.join import (
    PhysicalHashJoin,
    PhysicalJoinChain,
    _morsel_pipelines,
)
from pandas.lazy.physical.scans import PhysicalParquetScan
from pandas.util._exceptions import find_stack_level

if TYPE_CHECKING:
    from collections.abc import (
        Collection,
        Iterable,
        Sequence,
    )

    from pandas.lazy.backends.types import ArrayDict
    from pandas.lazy.physical.base import PhysicalPlan
    from pandas.lazy.types import (
        LazyDtype,
        Schema,
    )

# The batches of a streamed base: their bytes, with the read ahead and the
# joined rows a batch gives, stay within this share of the budget.
_BATCH_SHARE = 0.15
_BATCHES_HELD = 4
_MIN_BATCH_ROWS = 1 << 16
_MAX_BATCH_ROWS = 1 << 23
# The most of the budget the kept tables of a chain take before the large
# ones are split by key; the rest is for the batches and the group-by above
KEPT_SHARE = 0.5
# A table is worth splitting from this share of the budget
_MIN_SPLIT_SHARE = 0.05
_SPLIT_JOINS = True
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
    return budget.choice(
        chain, "stream_slot", lambda: _largest_scan(chain.bases, budget)
    )


def integer_keys(join: PhysicalHashJoin) -> bool:
    """Whether the join's keys are integers in NumPy storage on both sides:
    what the lookups that a streamed table probes are built from."""
    pairs = join.key_pairs()
    if not pairs:
        return False
    left, right = join.left.output_schema, join.right.output_schema
    return all(
        _is_integer(left.fields[a]) and _is_integer(right.fields[b]) for a, b in pairs
    )


def _is_integer(dtype: LazyDtype) -> bool:
    kind = None if dtype.numpy_dtype is None else dtype.numpy_dtype.kind
    return dtype.arrow_type is None and kind is not None and kind in "iu"


def streams_alone(
    join: PhysicalHashJoin, memory_budget: int | str | MemoryBudget | None
) -> bool:
    """Whether a join of two tables, a file scan too big to read whole under
    ``memory_budget`` among them, can run as a chain that streams it."""
    if join.how != "inner" or not integer_keys(join):
        return False
    if all(base_scan(side) is None for side in join.children()):
        return False
    budget = MemoryBudget.from_setting(memory_budget)
    return budget is not None and _largest_scan(join.children(), budget) is not None


def _largest_scan(bases: Sequence[PhysicalPlan], budget: MemoryBudget) -> int | None:
    scans = [base_scan(base) for base in bases]
    sizes = [
        -1 if scan is None or scan.limit is not None else scan.decoded_size()
        for scan in scans
    ]
    slot = max(range(len(sizes)), key=sizes.__getitem__)
    scan = scans[slot]
    if scan is None or sizes[slot] < 0:
        return None
    # (dictionary-coded columns can take several times what they decode to)
    if not budget.too_big_to_read_whole(sizes[slot]) and (
        scan.held_size(scan.file_rows()) <= budget.share(KEPT_SHARE)
    ):
        return None
    return slot


class Probe(NamedTuple):
    """How a base of a chain is reached: the base that probes it, by which
    of that base's columns, and its own key columns."""

    parent: int
    parent_keys: list[str]
    keys: list[str]


def probes_from(chain: PhysicalJoinChain, slot: int) -> dict[int, Probe] | None:
    """The tables of ``chain`` in the order they are reached from base
    ``slot``, and how. None when a step joins to columns of two tables."""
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
    found: dict[int, Probe] = {}
    reached = [slot]
    for base in reached:
        for a, a_keys, b, b_keys in links:
            for here, here_keys, there, keys in (
                (a, a_keys, b, b_keys),
                (b, b_keys, a, a_keys),
            ):
                if here == base and there != slot and there not in found:
                    found[there] = Probe(base, here_keys, keys)
                    reached.append(there)
    return found


@dataclass
class SplitTable:
    """A table of a join chain that is split by key into ``PARTS`` parts,
    as the table that streams is by the key columns that probe it."""

    base: int
    keys: list[str]
    root_keys: list[str]
    # the values the parts divide evenly between them, for keys that fill
    # their range (their lookup addresses it directly: a part's then
    # addresses the part's share of it); None to split by a hash
    key_range: tuple[int, int] | None
    # how many values the lookup's key can take
    span: int | None
    member: bool
    # whether a filter drops some of its rows
    filtered: bool
    # about the bytes it and its lookup take, before that filter
    size: int = 0

    def parts(self, arrays: ArrayDict, keys: list[str]) -> np.ndarray:
        """Each row's part, by its ``keys``."""
        if self.key_range is None:
            hashed = key_hashes(arrays, keys)
            return (hashed >> np.uint64(64 - PART_BITS)).astype(np.intp)
        low, high = self.key_range
        width = (high - low) // PARTS + 1
        values = np.asarray(arrays[keys[0]]).astype(np.int64, copy=False)
        # (a key outside the range matches nothing, wherever it goes)
        return np.clip((values - low) // width, 0, PARTS - 1).astype(np.intp)

    def held(self, nbytes: int, n_rows: int, bits: int = 0) -> int:
        """About the bytes that ``n_rows`` rows in ``nbytes`` and their
        lookup take, being one of ``2**bits`` groups of the parts."""
        span = self.span
        if span is not None and self.key_range is not None:
            span = max(span >> bits, 1)
        return nbytes + engine_entry.lookup_bytes(max(n_rows, 1), span, self.member)


def _split_table(
    base: int, probe: Probe, scan: PhysicalParquetScan, root: Schema
) -> SplitTable | None:
    """How to split ``scan``, probed from the streamed base; None when its
    keys are not integers on both sides."""
    schema = scan.output_schema
    for table, keys in ((schema, probe.keys), (root, probe.parent_keys)):
        for key in keys:
            dtype = table.fields[key]
            if not _is_integer(dtype) or dtype.numpy_dtype == np.dtype("uint64"):
                return None
    first = scan.key_range(probe.keys[0])
    if first is not None:
        # does a lookup of this key address its range directly?
        size = engine_entry.lookup_bytes(scan.file_rows(), _width(first))
        if size != 4 * _width(first):
            first = None
    return SplitTable(
        base,
        probe.keys,
        probe.parent_keys,
        first,
        _key_span(scan, probe.keys),
        _only_filters(scan, probe.keys),
        scan.predicate is not None,
    )


def _width(key_range: tuple[int, int]) -> int:
    return key_range[1] - key_range[0] + 1


def _storable(schema: Schema) -> bool:
    """Whether every column can go to disk and back as it is."""
    for dt in schema.fields.values():
        if dt.arrow_type is not None:
            if pa.types.is_dictionary(dt.arrow_type) or pa.types.is_nested(
                dt.arrow_type
            ):
                return False
        elif dt.numpy_dtype is None or dt.numpy_dtype.kind not in "iufbmM":
            return False
    return True


def split_tables(
    chain: PhysicalJoinChain, slot: int | None, budget: MemoryBudget | None
) -> dict[int, SplitTable]:
    """The tables of ``chain`` to split by key, when what it keeps while
    base ``slot`` streams may pass ``KEPT_SHARE`` of the budget: the large
    Parquet scans that the streamed table probes itself. A table with a
    filter counts as if it kept every row; how many it does is known once
    they are written (physical/join_split.py)."""
    if slot is None or budget is None or not _SPLIT_JOINS:
        return {}
    return budget.choice(
        chain, "split_tables", functools.partial(_split_tables, chain, slot, budget)
    )


def _split_tables(
    chain: PhysicalJoinChain, slot: int, budget: MemoryBudget
) -> dict[int, SplitTable]:
    probes = probes_from(chain, slot)
    root = chain.bases[slot].output_schema
    if probes is None or not _storable(root):
        return {}
    total = 0
    found = {}
    for i, probe in probes.items():
        scan = base_scan(chain.bases[i])
        if scan is None or scan.limit is not None:
            continue
        n_rows = scan.file_rows()
        nbytes = scan.held_size(n_rows)
        table = _split_table(i, probe, scan, root) if probe.parent == slot else None
        size = nbytes
        if table is not None:
            size = table.size = table.held(nbytes, n_rows)
        total += size
        if (
            table is not None
            and size > budget.share(_MIN_SPLIT_SHARE)
            and _storable(scan.output_schema)
        ):
            found[i] = table
    return found if total > budget.share(KEPT_SHARE) else {}


def _lookup_size(scan: PhysicalParquetScan, n_rows: int, keys: list[str]) -> int:
    """About the bytes of the lookup over all ``n_rows`` rows of ``scan``."""
    member = _only_filters(scan, keys)
    return engine_entry.lookup_bytes(n_rows, _key_span(scan, keys), member)


def _only_filters(scan: PhysicalParquetScan, keys: list[str]) -> bool:
    """Whether a table is read for its keys only (its lookup then gives no
    rows, only whether a key is there)."""
    return set(scan.output_schema.fields) <= set(keys)


def _key_span(scan: PhysicalParquetScan, keys: list[str]) -> int | None:
    """How many values the lookup's key can take (two keys are packed into
    one number); None when the footers do not tell."""
    span = 1
    for key in keys:
        found = scan.key_range(key)
        if found is None:
            return None
        span *= _width(found)
    return span


def held_tables(
    join: PhysicalJoinChain | PhysicalHashJoin,
    slot: int | None,
    split: Collection[int] = (),
) -> tuple[dict[str, int], bool]:
    """``(bytes per Parquet file, whether that is all)`` that ``join``
    holds until it ends: every table but the one that streams (base
    ``slot``) and those ``split`` by key, which take what the budget leaves
    them, and the lookups those are probed through. Without a ``slot``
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
        if i == slot or i in split:
            continue
        if scan is None or n_rows is None:
            known = False
            continue
        held[scan.path] = held.get(scan.path, 0) + scan.held_size(n_rows)
    if slot is None or not isinstance(join, PhysicalJoinChain):
        return held, known and slot is not None
    probes = probes_from(join, slot)
    if probes is None:
        return held, False
    filtered = {i for i, n_rows in enumerate(rows) if n_rows is None}
    # (from the far end of the tree, so a table comes after those below it)
    for i, probe in reversed(probes.items()):
        scan, n_rows = scans[i], rows[i]
        if i in filtered or scan is None or n_rows is None:
            filtered.add(probe.parent)
            known = False
        elif i not in split:
            held[scan.path] += _lookup_size(scan, n_rows, probe.keys)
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
    split = {}
    if isinstance(join, PhysicalJoinChain):
        split = split_tables(join, slot, budget)
    held, known = held_tables(join, slot, split)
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
