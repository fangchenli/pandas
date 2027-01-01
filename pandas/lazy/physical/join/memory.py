"""
Which tables a join holds in memory, from the Parquet footers alone (or the first block
of a CSV file, physical/join/csv_tables.py).

A join chain keeps every table but the one that streams through it
(physical/join/stream.py), with their lookups, from its first batch to its
last. Before a query reads any data this module decides

- which table streams (``stream_slot``: the largest, a file scan or the distinct rows
  of one);
- which of the others are split by key because together they may not fit
  (``split_tables``; they are joined group by group, physical/join/split.py);
- which tables of a left, semi or anti join are read batch by batch
  (``streamed_sides``, physical/join/side.py);
- whether what is left, or a join that does not stream at all, is more than
  the budget (``warn_of_large_joins``).
"""

from __future__ import annotations

from dataclasses import dataclass
import functools
from typing import (
    TYPE_CHECKING,
    NamedTuple,
)
import warnings

import numpy as np
import pyarrow as pa

from pandas._libs.lazy_rows import range_parts
from pandas.util._exceptions import find_stack_level

from pandas.lazy import engine_entry
from pandas.lazy.backends.arrow.text_keys import text_keys_bytes
from pandas.lazy.backends.budget import (
    MemoryBudget,
    MemoryBudgetWarning,
)
from pandas.lazy.backends.join_keys import (
    as_i8,
    int_values,
    is_arrow_i64,
    kind_of_time,
)
from pandas.lazy.backends.types import is_text_type
from pandas.lazy.ir import FieldRef
from pandas.lazy.physical.base import PhysicalMaterialize
from pandas.lazy.physical.by_row import works_by_row
from pandas.lazy.physical.distinct.distinct import PhysicalDistinct
from pandas.lazy.physical.join.chain import (
    PhysicalJoinChain,
    runs_morsels,
)
from pandas.lazy.physical.join.csv_tables import CSVTable
from pandas.lazy.physical.partitions import (
    PART_BITS,
    PARTS,
    key_hashes,
)
from pandas.lazy.physical.project_filter import PhysicalProject
from pandas.lazy.physical.reshape import PhysicalConcat
from pandas.lazy.physical.scan.csv import PhysicalCSVScan
from pandas.lazy.physical.scan.parquet import PhysicalParquetScan
from pandas.lazy.types import arrow_type_of_times

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Collection,
        Iterable,
        Sequence,
    )

    from pandas.lazy.backends.join_keys import TimeKind
    from pandas.lazy.backends.types import ArrayDict
    from pandas.lazy.physical.base import PhysicalPlan
    from pandas.lazy.physical.join.hash_join import PhysicalHashJoin
    from pandas.lazy.physical.range_parts import KeySample
    from pandas.lazy.types import (
        LazyDtype,
        Schema,
    )

    type _FileScan = PhysicalParquetScan | CSVTable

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
# A join's row numbers, left and right, for one row of its result.
_ROW_PAIR_BYTES = 16
# A semi or anti join reads its right table for the keys alone, marked in a
# byte per value of their range, when that takes at most this share
_MARKED_SHARE = 0.2
# The tables a warning of a join too big for the budget names: those of at
# least this share of what it holds
_NAMED_SHARE = 0.1


def base_scan(base: PhysicalPlan) -> _FileScan | None:
    """The file scan a join's table reads: a Parquet one under its materialize and
    projections that only leave out or reorder columns, or a CSV one under operators
    that work row by row."""
    if (table := CSVTable.of(base)) is not None:
        return table
    while isinstance(base, PhysicalMaterialize) or picks_columns(base):
        base = base.children()[0]
    return base if isinstance(base, PhysicalParquetScan) else None


def _scans_of(base: PhysicalPlan) -> list[_FileScan]:
    """The file scans whose batches make up a join's table: its scan, or
    those that a concat puts together; none when it is another one."""
    while isinstance(base, PhysicalMaterialize) or picks_columns(base):
        base = base.children()[0]
    tables = [base]
    if isinstance(base, PhysicalConcat):
        tables = list(base.inputs) if base.fits_in_batches() else []
    scans = [base_scan(table) for table in tables]
    if any(scan is None or scan.limit is not None for scan in scans):
        return []
    return [scan for scan in scans if scan is not None]


def picks_columns(op: PhysicalPlan) -> bool:
    """Whether ``op`` is a projection to columns as they are."""
    return isinstance(op, PhysicalProject) and all(
        isinstance(e._ir, FieldRef) for e in op.exprs
    )


def stream_slot(chain: PhysicalJoinChain, budget: MemoryBudget | None) -> int | None:
    """The base of ``chain`` to stream, or None (see the module docstring);
    the same answer for every pipeline of a query that asks."""
    if (
        budget is None
        or not (chain.order_free or chain.restore_order)
        or chain.deferred
        or not chain.steps
        or not runs_morsels()
    ):
        return None
    # where the rows come in the first table's order, only its batches, one after the
    # other, give them so
    bases = chain.bases if chain.order_free else chain.bases[:1]
    return budget.choice(
        chain,
        _slot_choice(chain),
        lambda: _largest_scan(bases, budget, distincts=True),
    )


def _slot_choice(chain: PhysicalJoinChain) -> str:
    # (the query may run again with its order seen)
    return "stream_slot" if chain.order_free else "ordered_slot"


class StreamedSide(NamedTuple):
    """How a left, semi or anti join takes a table batch by batch
    (physical/join/side.py)."""

    # the range of the key of a right table that is only marked
    key_range: tuple[int, int] | None = None
    # how a right table is split by key when the left one streams too
    split: SplitTable | None = None
    # values of its key, for an outer join by ranges (physical/join/ranges.py)
    sample_key: Callable[[], list[KeySample]] | None = None


def streamed_sides(
    join: PhysicalHashJoin, budget: MemoryBudget | None
) -> dict[int, StreamedSide]:
    """The tables of ``join`` (0 the left, 1 the right) read batch by batch,
    as file scans too big to read whole."""
    if budget is None:
        return {}
    if join.how == "outer" and not join.order_free and join.gives_batches:
        return budget.choice(
            join, "ranged_sides", functools.partial(_ranged_sides, join, budget)
        )
    if not takes_left_batches(join):
        return {}
    return budget.choice(
        join, _sides_choice(join), functools.partial(_streamed_sides, join, budget)
    )


def _sides_choice(join: PhysicalHashJoin) -> str:
    return "free_sides" if join.order_free else "ordered_sides"


def read_whole_after_all(
    join: PhysicalJoinChain | PhysicalHashJoin,
    slot: int,
    scan: PhysicalParquetScan,
    share: float,
    budget: MemoryBudget | None,
) -> None:
    """Read the file ``scan``, the only table that ``join`` was to take in batches,
    whole if ``share`` of its rows fit: the keys of the others rule out the rest."""
    if budget is None or _is_too_big(
        int(share * scan.decoded_size()),
        int(share * scan.held_size(scan.file_rows())),
        budget,
    ):
        return
    if isinstance(join, PhysicalJoinChain):
        if stream_slot(join, budget) == slot:
            budget.choose(join, _slot_choice(join), None)
    elif streamed_sides(join, budget) == {slot: StreamedSide()}:
        budget.choose(join, _sides_choice(join), {})


def takes_left_batches(join: PhysicalHashJoin) -> bool:
    """Whether ``join`` gives its rows batch by batch of its left table: a
    left, semi or anti join, or an outer one whose row order nobody sees (it
    is that of the keys), on keys that a lookup takes. Columns of
    a table whose rows may be missing have to be of types that can be."""
    if join.how not in ("left", "outer", "semi", "anti") or not runs_morsels():
        return False
    if join.how == "outer" and not join.order_free:
        return False
    pairs = join.key_pairs()
    if not pairs or not lookup_keys(join):
        return False
    left, right = join.left.output_schema.fields, join.right.output_schema.fields
    if asks_only(join):
        return True
    if any(
        a == b
        and (left[a].numpy_dtype, left[a].arrow_type, left[a].na_semantics)
        != (right[b].numpy_dtype, right[b].arrow_type, right[b].na_semantics)
        for a, b in pairs
    ):
        # the shared key takes the wider type
        return False
    optional = [*right.values(), *(left.values() if join.how == "outer" else ())]
    return all(
        dt.arrow_type is not None
        or dt.na_semantics == "na"
        or arrow_type_of_times(dt) is not None
        or (dt.numpy_dtype is not None and dt.numpy_dtype.kind in "iufmM")
        for dt in optional
    )


def _ranged_sides(
    join: PhysicalHashJoin, budget: MemoryBudget
) -> dict[int, StreamedSide]:
    """The tables, file scans, that an outer join whose row order is seen
    reads batch by batch into ranges of its key; none when they and the result
    fit."""
    pairs = join.key_pairs()
    if (
        not pairs
        or not lookup_keys(join)
        or not runs_morsels()
        or not all(_storable(side.output_schema) for side in join.children())
    ):
        return {}
    sides = {}
    size = 0
    for i, (side, key) in enumerate(zip(join.children(), pairs[0], strict=True)):
        scan = base_scan(side)
        if scan is not None and scan.limit is None:
            sides[i] = StreamedSide(sample_key=functools.partial(scan.sample, key))
            n_rows = scan.file_rows()
            result = scan.held_size(n_rows) + _ROW_PAIR_BYTES * n_rows
            size += scan.decoded_size() + result
    return sides if budget.too_big_to_read_whole(size) else {}


def asks_only(join: PhysicalHashJoin) -> bool:
    """Whether ``join`` only asks which left rows have a match."""
    return join.how in ("semi", "anti")


def _streamed_sides(
    join: PhysicalHashJoin, budget: MemoryBudget
) -> dict[int, StreamedSide]:
    sides = {}
    if _largest_scan([join.left], budget) is not None:
        sides[0] = StreamedSide()
    pairs = join.key_pairs()
    scan = base_scan(join.right)
    if not pairs or scan is None or scan.limit is not None:
        return sides
    too_big = _largest_scan([join.right], budget) is not None
    if not too_big and not asks_only(join) and join.order_free and not sides:
        # The result, whole too, has about every right row again.
        n_rows = scan.file_rows()
        result = scan.held_size(n_rows) + _ROW_PAIR_BYTES * n_rows
        too_big = budget.too_big_to_read_whole(scan.decoded_size() + result)
    if not too_big:
        return sides
    if asks_only(join) and len(pairs) == 1:
        found = scan.key_range(pairs[0][1])
        if found is not None and _width(found) <= budget.share(_MARKED_SHARE):
            return {**sides, 1: StreamedSide(key_range=found)}
    left, right = join.left.output_schema, join.right.output_schema
    split = None
    if join.order_free and _storable(left) and _storable(right):
        probe = Probe(0, [a for a, _ in pairs], [b for _, b in pairs])
        split = _split_table(1, probe, scan, right, left)
        if split is not None:
            n_rows = scan.file_rows()
            split.size = split.held(scan.held_size(n_rows), n_rows)
    # Through the lookup of a left table that is held: a left join then gives
    # its rows in the right table's order. When both stream they are split.
    if split is not None or (0 not in sides and (asks_only(join) or join.order_free)):
        sides[1] = StreamedSide(split=split)
    return sides


def lookup_keys(join: PhysicalHashJoin) -> bool:
    """Whether each of the join's keys is one that lookups are built from:
    integers on both sides (but uint64), text on both, or times of one kind."""
    pairs = join.key_pairs()
    if not pairs:
        return False
    left, right = join.left.output_schema, join.right.output_schema
    return all(_joinable(left.fields[a], right.fields[b]) for a, b in pairs)


def reads_keys_in_place(join: PhysicalHashJoin) -> bool:
    """Whether a join of two tables alone may be one for the morsels: numbers for keys,
    in Arrow or as floats (``jointree._reads_keys_in_place`` then sees the tables)."""
    left, right = join.left.output_schema, join.right.output_schema
    keys = [
        dtype
        for a, b in join.key_pairs()
        for dtype in (left.fields[a], right.fields[b])
    ]
    return all(key.is_numeric() for key in keys) and any(
        # (a masked column comes in Arrow)
        key.storage_backend == "arrow" or key.nullable or not _is_integer(key)
        for key in keys
    )


def number_keys(join: PhysicalHashJoin) -> bool:
    """Whether each of the join's keys is a number on both sides, also a float (a whole
    number in a column with missing values, as only the tables tell)."""
    left, right = join.left.output_schema, join.right.output_schema
    return all(
        left.fields[a].is_numeric() and right.fields[b].is_numeric()
        for a, b in join.key_pairs()
    )


def _joinable(left: LazyDtype, right: LazyDtype) -> bool:
    if (_is_integer(left) and _is_integer(right)) or (
        is_text_type(left.arrow_type) and is_text_type(right.arrow_type)
    ):
        return True
    kind = _time_kind(left)
    return kind is not None and kind == _time_kind(right)


def _time_kind(dtype: LazyDtype) -> TimeKind | None:
    if dtype.pandas_dtype is not None:
        return kind_of_time(arrow_type_of_times(dtype))
    return kind_of_time(dtype.arrow_type or dtype.numpy_dtype)


def _is_integer(dtype: LazyDtype) -> bool:
    if dtype.arrow_type is not None:
        return is_arrow_i64(dtype.arrow_type)
    # (a masked column too)
    return (
        dtype.numpy_dtype is not None
        and dtype.numpy_dtype.kind in "iu"
        and dtype.numpy_dtype != np.dtype("uint64")
    )


def _is_numbered(dtype: LazyDtype) -> bool:
    """Whether an integer key is held in Arrow, so its numbers are a column
    of their own."""
    return dtype.arrow_type is not None or dtype.na_semantics == "na"


def fits_whole(
    join: PhysicalHashJoin, memory_budget: int | str | MemoryBudget | None
) -> bool:
    """Whether no table of a join is a file scan too big to read whole."""
    budget = MemoryBudget.from_setting(memory_budget)
    return budget is None or _largest_scan(join.children(), budget) is None


def _largest_scan(
    bases: Sequence[PhysicalPlan], budget: MemoryBudget, distincts: bool = False
) -> int | None:
    """The largest of ``bases`` when it is too big to read whole: file scans, and with
    ``distincts`` a distinct of a scan's batches, which gives its own."""
    tables = [_scans_of(base) for base in bases]
    sizes = [sum(scan.decoded_size() for scan in scans) for scans in tables]
    deduplicated = set()
    if distincts:
        for i, base in enumerate(bases):
            scan = None if tables[i] else _scan_of_distinct(base)
            if scan is not None:
                # (of the rows before the distinct: it may keep them all)
                sizes[i] = budget.choice(scan, "scan_size", scan.decoded_size)
                deduplicated.add(i)
    slot = max(range(len(sizes)), key=sizes.__getitem__)
    if slot in deduplicated:
        # (so the distinct takes batches: ``streamed_aggregate`` of engine/batches.py)
        return slot if budget.too_big_to_read_whole(sizes[slot]) else None
    if not tables[slot]:
        return None
    held = sum(scan.held_size(scan.file_rows()) for scan in tables[slot])
    return slot if _is_too_big(sizes[slot], held, budget) else None


def _scan_of_distinct(
    base: PhysicalPlan,
) -> PhysicalParquetScan | PhysicalCSVScan | None:
    """The file scan of which ``base`` is the distinct rows, with nothing but operators
    that work row by row below and above the distinct."""
    while works_by_row(base):
        base = base.children()[0]
    if not isinstance(base, PhysicalDistinct) or base.sorted_by:
        return None
    base = base.input
    while works_by_row(base):
        base = base.children()[0]
    if isinstance(base, PhysicalCSVScan) and not base.in_batches():
        return None
    if isinstance(base, (PhysicalParquetScan, PhysicalCSVScan)) and base.limit is None:
        return base
    return None


def _is_too_big(decoded: int, held: int, budget: MemoryBudget) -> bool:
    """Whether a table is too big to read whole. (Columns in dictionary codes can take
    several times what they decode to.)"""
    return budget.too_big_to_read_whole(decoded) or held > budget.share(KEPT_SHARE)


class Probe(NamedTuple):
    """How a base of a chain is reached: the base that probes it, by which
    of that base's columns, and its own key columns."""

    parent: int
    parent_keys: list[str]
    keys: list[str]


def probes_from(
    chain: PhysicalJoinChain, slot: int, each_key: bool = False
) -> dict[int, Probe] | None:
    """The tables of ``chain`` in the order they are reached from base
    ``slot``, and how. None when a step joins to columns of two tables, unless
    ``each_key``: a table is then reached by some of its keys."""
    owner: dict[str, int] = dict.fromkeys(chain.bases[0].output_schema.fields, 0)
    links: list[tuple[int, list[str], int, list[str]]] = []
    for i, step in enumerate(chain.steps, start=1):
        by_parent: dict[int | None, list[tuple[str, str]]] = {}
        for left, right in step.key_pairs():
            by_parent.setdefault(owner.get(left), []).append((left, right))
        if None in by_parent or (len(by_parent) != 1 and not each_key):
            return None
        for parent, pairs in by_parent.items():
            assert parent is not None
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
    # bytes a row takes for the keys as numbers, and how many keys are text
    number_bytes: int = 0
    n_texts: int = 0
    # about the bytes it and its lookup take, before that filter
    size: int = 0

    def parts(self, arrays: ArrayDict, keys: list[str]) -> np.ndarray:
        """Each row's part, by its ``keys``."""
        if self.key_range is None:
            hashed = key_hashes(arrays, keys)
            return (hashed >> np.uint64(64 - PART_BITS)).astype(np.intp)
        low, high = self.key_range
        width = (high - low) // PARTS + 1
        # (missing keys go together, and a key outside the range matches
        # nothing, wherever it goes)
        values = as_i8(int_values(arrays[keys[0]], low))
        return range_parts(values, low, width, PARTS)

    def held(self, nbytes: int, n_rows: int, bits: int = 0) -> int:
        """About the bytes that ``n_rows`` rows in ``nbytes`` and their
        lookup take, being one of ``2**bits`` groups of the parts."""
        span = self.span
        if span is not None and self.key_range is not None:
            span = max(span >> bits, 1)
        n_rows = max(n_rows, 1)
        nbytes += self.n_texts * text_keys_bytes(n_rows) + self.number_bytes * n_rows
        return nbytes + engine_entry.lookup_bytes(n_rows, span, self.member)


def _split_table(
    base: int, probe: Probe, scan: _FileScan, schema: Schema, root: Schema
) -> SplitTable | None:
    """How to split a table of columns ``schema``, read by ``scan`` and
    probed from the streamed base; None when its keys are not the same kind,
    integers or text, on both sides."""
    for key, parent_key in zip(probe.keys, probe.parent_keys, strict=True):
        pair = schema.fields[key], root.fields[parent_key]
        if not _joinable(*pair):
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
        _only_filters(schema, probe.keys),
        scan.row_count() is None,
        _number_bytes(schema, probe.keys),
        _n_texts(schema, probe.keys),
    )


def _n_texts(schema: Schema, keys: list[str]) -> int:
    return sum(is_text_type(schema.fields[key].arrow_type) for key in keys)


def _number_bytes(schema: Schema, keys: list[str]) -> int:
    """The bytes a row takes for integer keys that are not used as they are
    (backends/join_keys.py): held in Arrow, or packed with others."""
    each = [schema.fields[key] for key in keys]
    copied = sum(not is_text_type(dt.arrow_type) and _is_numbered(dt) for dt in each)
    return 8 * (copied + (len(keys) > 2))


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
        elif arrow_type_of_times(dt) is None and (
            dt.numpy_dtype is None or dt.numpy_dtype.kind not in "iufbmM"
        ):
            return False
    return True


def split_tables(
    chain: PhysicalJoinChain, slot: int | None, budget: MemoryBudget | None
) -> dict[int, SplitTable]:
    """The tables of ``chain`` to split by key, when what it keeps while
    base ``slot`` streams may pass ``KEPT_SHARE`` of the budget: the large
    file scans that the streamed table probes itself. A table with a
    filter counts as if it kept every row; how many it does is known once
    they are written (physical/join/split.py)."""
    if slot is None or budget is None or not chain.order_free or not _SPLIT_JOINS:
        # (the rows of a chain split by key come part by part)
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
        schema = chain.bases[i].output_schema
        table = None
        if probe.parent == slot:
            table = _split_table(i, probe, scan, schema, root)
        size = nbytes
        if table is not None:
            size = table.size = table.held(nbytes, n_rows)
        total += size
        if (
            table is not None
            and size > budget.share(_MIN_SPLIT_SHARE)
            and _storable(schema)
        ):
            found[i] = table
    return found if total > budget.share(KEPT_SHARE) else {}


def _lookup_size(scan: _FileScan, schema: Schema, n_rows: int, keys: list[str]) -> int:
    """About the bytes of the lookup over all ``n_rows`` rows of ``scan``,
    of which the join takes the columns ``schema``."""
    member = _only_filters(schema, keys)
    size = engine_entry.lookup_bytes(n_rows, _key_span(scan, keys), member)
    size += _number_bytes(schema, keys) * n_rows
    return size + _n_texts(schema, keys) * text_keys_bytes(n_rows)


def _only_filters(schema: Schema, keys: list[str]) -> bool:
    """Whether a table is read for its keys only (its lookup then gives no
    rows, only whether a key is there)."""
    return set(schema.fields) <= set(keys)


def _key_span(scan: _FileScan, keys: list[str]) -> int | None:
    """How many values the lookup's key can take (several keys are packed
    into one number); None when the footers do not tell."""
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
    """``(bytes per file, whether that is all)`` that ``join``
    holds until it ends: every table but the one that streams (base
    ``slot``) and those ``split`` by key, which take what the budget leaves
    them, and the lookups those are probed through. The lookups of a join
    that is no chain, or that streams no table, are left out: they depend on
    how it runs.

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
            schema = bases[i].output_schema
            held[scan.path] += _lookup_size(scan, schema, n_rows, probe.keys)
    return held, known


def warn_of_large_joins(
    joins: Iterable[tuple[PhysicalJoinChain | PhysicalHashJoin, bool]],
    budget: MemoryBudget,
) -> None:
    """Warn of each of a query's ``joins`` (with whether it may take tables
    in batches) that holds more than ``budget`` for as long as it runs. Each
    is looked at once a query, also when ties make the query run again."""
    for join, batches in joins:
        budget.choice(
            join,
            "size_checked",
            functools.partial(_warn_if_large, join, batches, budget),
        )


def _warn_if_large(
    join: PhysicalJoinChain | PhysicalHashJoin, batches: bool, budget: MemoryBudget
) -> None:
    slot = None
    split: Collection[int] = ()
    if isinstance(join, PhysicalJoinChain):
        slot = stream_slot(join, budget) if batches else None
        split = split_tables(join, slot, budget)
    elif batches:
        split = streamed_sides(join, budget)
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
