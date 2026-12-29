"""Parquet files that a join reads last, only at the rows whose keys the other tables
have (``physical/scan/key_filter.py``)."""

from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING

import numpy as np
import pyarrow.compute as pc

from pandas.lazy.backends.join_keys import (
    int_values,
    is_number_key,
    whole_keys,
)
from pandas.lazy.backends.types import (
    is_text,
    n_rows,
)
from pandas.lazy.engine.batches import (
    chain_slot,
    streamed_sides,
    streams_into_join,
)
from pandas.lazy.engine.graph import NodeSink
from pandas.lazy.ir import (
    FieldRef,
    unaliased,
)
from pandas.lazy.naming import extract_output_name
from pandas.lazy.physical import (
    PhysicalFilter,
    PhysicalMaterialize,
    PhysicalParquetScan,
    PhysicalProject,
)
from pandas.lazy.physical.gather import take_column
from pandas.lazy.physical.join.chain import PhysicalJoinChain
from pandas.lazy.physical.join.composite import selected_rows
from pandas.lazy.physical.join.hash_join import PhysicalHashJoin
from pandas.lazy.physical.join.memory import (
    Probe,
    probes_from,
    read_whole_after_all,
    split_tables,
)
from pandas.lazy.physical.scan.key_filter import (
    KeyFilter,
    takes_key_filters,
)

if TYPE_CHECKING:
    from pandas.lazy.backends.types import ArrayLike
    from pandas.lazy.engine.graph import (
        Pipeline,
        Sink,
    )
    from pandas.lazy.physical import ExecutionContext

# A file of fewer rows is read at once with the other tables.
_MIN_ROWS = 200_000
# A key that more of the values have does not leave out enough rows to look it up, ...
_MOST_SHARE = 0.7
# ... nor do several together that keep more than this share of the rows.
_MOST_KEPT = 0.25
# Where so few are left, no more keys are looked up.
_FEW = 0.002
# Keys whose row groups have more of the rows are not compared with the statistics.
_MOST_GROUPS = 0.9

# Texts of a column are looked up among at most so many keys.
_FEW_TEXTS = 10_000
# A file this many times shorter than another may leave out most of its row groups.
_SMALL_FILE = 10


def read_first(
    feeders: list[Pipeline], sink: Sink, context: ExecutionContext
) -> list[Pipeline]:
    """The small files of a join beside a large one that shares its read with other
    scans: if one of them has no rows, the large one is not read (``read_last``)."""
    if not isinstance(sink, NodeSink) or context.source_index_read:
        return []
    slots: set[int] = set()
    for feeder in feeders:
        scan = feeder.source_node
        if (
            isinstance(scan, PhysicalParquetScan)
            and scan.shared is not None
            and scan.file_rows() >= _MIN_ROWS
        ):
            slots |= _probes(sink, feeder.sink_slot).keys()
    return [
        feeder
        for feeder in feeders
        if feeder.sink_slot in slots
        and isinstance(feeder.source_node, PhysicalParquetScan)
        and _is_plain_scan(feeder, feeder.source_node)
        and feeder.source_node.file_rows() < _MIN_ROWS
        and not streams_into_join(feeder, context)
    ]


def _is_plain_scan(feeder: Pipeline, scan: PhysicalParquetScan) -> bool:
    return scan.limit is None and all(
        isinstance(op, (PhysicalMaterialize, PhysicalProject, PhysicalFilter))
        for op in feeder.operators
    )


def read_last(
    feeders: list[Pipeline], sink: Sink, context: ExecutionContext
) -> list[Pipeline]:
    """The inputs of a join to read after the others, as these may leave out rows of
    them: large Parquet files, the smaller ones first."""
    if not isinstance(sink, NodeSink) or context.source_index_read:
        return []
    found = []
    for feeder in feeders:
        scan = feeder.source_node
        if (
            isinstance(scan, PhysicalParquetScan)
            and _is_plain_scan(feeder, scan)
            and not _is_split(feeder, context)
            and (rows := scan.file_rows()) >= _MIN_ROWS
            and (probes := _probes(sink, feeder.sink_slot))
            and (
                scan.shared is None
                or any(_rows_of(sink, slot) == 0 for slot in probes)
                or _may_read_alone(feeder, scan, probes, feeders)
            )
        ):
            found.append((rows, feeder.pid, feeder))
    return [feeder for _, _, feeder in sorted(found)]


def _may_read_alone(
    feeder: Pipeline,
    scan: PhysicalParquetScan,
    probes: dict[int, Probe],
    feeders: list[Pipeline],
) -> bool:
    """Whether a scan that shares its read may need few row groups for itself: they hold
    ranges of a key that it is joined by to a small file."""
    small = {
        other.sink_slot
        for other in feeders
        if isinstance(other.source_node, PhysicalParquetScan)
        and other.source_node.file_rows() * _SMALL_FILE <= scan.file_rows()
    }
    columns = {
        _column_of_file(feeder, name)
        for slot, probe in probes.items()
        if slot in small and probe.parent == feeder.sink_slot
        for name in probe.parent_keys
    }
    return any(column and scan.has_ranges(column) for column in columns)


def _is_split(feeder: Pipeline, context: ExecutionContext) -> bool:
    """Whether the join takes the scan of ``feeder`` in batches and splits a table by
    key: the keys of that one are not known before."""
    if not streams_into_join(feeder, context):
        return False
    slot = chain_slot(feeder, context)
    if slot is None:
        sides = streamed_sides(feeder, context)
        return len(sides) > 1 or any(
            side.split or side.sample_key for side in sides.values()
        )
    assert isinstance(feeder.sink, NodeSink)
    chain = feeder.sink.node
    assert isinstance(chain, PhysicalJoinChain)
    return bool(split_tables(chain, slot, context.memory_budget))


def filter_by_keys(feeder: Pipeline, sink: NodeSink, context: ExecutionContext) -> None:
    """Let the scan of ``feeder`` leave out rows by the keys of the inputs that
    ``sink`` has already. One that shares its read with other scans only reads alone if
    whole row groups are left out, so many that this is less than its part of a read."""
    scan = feeder.source_node
    assert isinstance(scan, PhysicalParquetScan)
    probes = _probes(sink, feeder.sink_slot)
    file_rows = scan.file_rows()
    inputs = []
    for slot, probe in probes.items():
        rows = _rows_of(sink, slot)
        if probe.parent == feeder.sink_slot and rows is not None and rows <= file_rows:
            inputs.append((rows, slot, probe))
    # by column: the share of the rows it keeps, ...
    kept: dict[str, tuple[float, KeyFilter]] = {}
    # ... and those that leave out whole row groups
    skipping = []
    least_groups = 1.0
    for _, slot, probe in sorted(inputs, key=lambda found: found[0]):
        for name, key in zip(probe.parent_keys, probe.keys, strict=True):
            column = _column_of_file(feeder, name)
            ends = None if column is None else _range_of(scan, column)
            if column is None or ends is None:
                continue
            keys = _keys(sink, probes, slot, key)
            found = None if keys is None else KeyFilter.of(column, keys)
            if found is None:
                continue
            share = found.share(*ends)
            if share > _MOST_GROUPS:
                continue
            groups = scan.share_of_groups(found)
            if groups <= _MOST_GROUPS:
                skipping.append(found)
                least_groups = min(least_groups, groups)
                share = min(share / groups, 1.0) if groups else 1.0
            if (
                share <= _MOST_SHARE
                and _share_kept(kept) >= _FEW
                and (column not in kept or share < kept[column][0])
            ):
                kept[column] = share, found
    if _share_kept(kept) > _MOST_KEPT:
        kept = {}
    if scan.shared is not None:
        if least_groups * scan.shared.users > 1:
            return
        scan.shared.leave(context)
    if kept or skipping:
        fewest_first = sorted(kept.values(), key=lambda pair: pair[0])
        feeder.source_node = dataclasses.replace(
            scan,
            key_filters=tuple(found for _, found in fewest_first),
            group_filters=tuple(skipping),
            shared=None,
        )
        if skipping:
            assert isinstance(sink.node, (PhysicalJoinChain, PhysicalHashJoin))
            read_whole_after_all(
                sink.node, feeder.sink_slot, scan, least_groups, context.memory_budget
            )


def _range_of(scan: PhysicalParquetScan, column: str) -> tuple[float, float] | None:
    """The least and the greatest value of a column of numbers in the file; None for
    other columns, or if it is not known."""
    schema = scan.dataset().schema
    if column in schema.names and takes_key_filters(schema.field(column).type):
        return scan.number_range(column)
    return None


def _share_kept(kept: dict[str, tuple[float, KeyFilter]]) -> float:
    """About the share of the rows that all these filters keep."""
    return math.prod(share for share, _ in kept.values())


def _rows_of(sink: NodeSink, slot: int) -> int | None:
    """The rows of an input that ``sink`` has whole, else None."""
    morsel = sink.taken(slot)
    if morsel is None or morsel.stream is not None or morsel.batches is not None:
        return None
    rows = selected_rows(morsel.arrays)
    return n_rows(morsel.arrays) if rows is None else len(rows)


def _probes(sink: NodeSink, slot: int) -> dict[int, Probe]:
    """The inputs of a join whose keys decide which rows of the input ``slot`` have a
    match, and how they are reached from it."""
    node = sink.node
    if isinstance(node, PhysicalJoinChain):
        return probes_from(node, slot, each_key=True) or {}
    if not isinstance(node, PhysicalHashJoin):
        return {}
    if not (
        node.how in ("inner", "semi") or (slot == 1 and node.how in ("left", "anti"))
    ):
        return {}
    pairs = node.key_pairs()
    if slot == 1:
        pairs = [(right, left) for left, right in pairs]
    return {1 - slot: Probe(slot, [a for a, _ in pairs], [b for _, b in pairs])}


def _column_of_file(feeder: Pipeline, name: str) -> str | None:
    """The column of the scan that ``feeder`` hands on under ``name``; None if it is
    computed."""
    for op in reversed(feeder.operators):
        if isinstance(op, PhysicalProject):
            expr = next((e for e in op.exprs if extract_output_name(e) == name), None)
            ir = None if expr is None else unaliased(expr._ir)
            if not isinstance(ir, FieldRef):
                return None
            name = ir.name
    return name


def _keys(
    sink: NodeSink, probes: dict[int, Probe], slot: int, name: str
) -> ArrayLike | None:
    """The keys in the column ``name`` of the input ``slot``, without those of rows that
    have no match in the inputs behind it; None if it has not run."""
    morsel = sink.taken(slot)
    if morsel is None or morsel.stream is not None or morsel.batches is not None:
        return None
    arrays = morsel.arrays
    if name not in arrays:
        return None
    rows = selected_rows(arrays)
    for behind, probe in probes.items():
        if probe.parent != slot:
            continue
        for own, other in zip(probe.parent_keys, probe.keys, strict=True):
            keys = _keys(sink, probes, behind, other)
            if keys is not None and own in arrays:
                rows = _rows_among(arrays[own], rows, keys)
    return arrays[name] if rows is None else take_column(arrays[name], rows)


def _rows_among(
    column: ArrayLike, rows: np.ndarray | None, keys: ArrayLike
) -> np.ndarray | None:
    """The ``rows`` (all: None) of ``column`` whose value is among ``keys``; ``rows``
    itself where that is not a quick test."""
    if len(keys) <= _FEW_TEXTS and is_text(column) and is_text(keys):
        values = pc.unique(keys).cast(column.type)
        kept = pc.is_in(column, value_set=values).to_numpy(zero_copy_only=False)
        return np.flatnonzero(kept) if rows is None else rows[kept[rows]]
    found = KeyFilter.of("", keys)
    whole = whole_keys(column) if found and is_number_key(column) else None
    if found is None or whole is None:
        return rows
    members = found.members
    kept = members.mask(int_values(whole, members.outside))
    if members.missing and not isinstance(whole, np.ndarray):
        kept |= np.asarray(whole.is_null())
    if rows is None:
        return np.flatnonzero(kept)
    return rows[kept[rows]]
