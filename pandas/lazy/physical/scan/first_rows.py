"""
The row groups of a Parquet scan that can hold the first rows of a sort above it.

``filter(...).sort("time").head(10)`` needs only the row groups with the earliest times.
Those whose statistics start first are read before the others, and only the column that
is sorted by, with those the predicate reads. The tenth time found is a bound: a row
group in which every time is later has none of the ten rows (ClickBench q24, q25, q27).
"""

from __future__ import annotations

from dataclasses import (
    dataclass,
    replace,
)
import json
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

from pandas.lazy.backends.ledger import (
    copied_to_arrow,
    copied_to_numpy,
)

if TYPE_CHECKING:
    import pyarrow.parquet as pq

    from pandas.lazy.backends.types import ArrayLike
    from pandas.lazy.physical.base import ExecutionContext
    from pandas.lazy.physical.scan.parquet import PhysicalParquetScan

# Smaller files are read as fast whole.
_MIN_ROWS = 1 << 20
# The share of the rows whose row groups are read to find the bound, at most
_MOST_FIRST = 0.25
# The row groups must have ranges of their own: on average at most this share of the
# whole range of the column
_MOST_RANGE = 0.5
# Of a larger number of rows the bound rules out little.
MOST_ROWS = 10_000

_UNITS = {"milliseconds": "ms", "microseconds": "us", "nanoseconds": "ns"}


@dataclass(frozen=True)
class FirstRows:
    """The first ``k`` rows by ``column`` are wanted, and those that tie with the last
    of them."""

    column: str
    descending: bool
    k: int


@dataclass(frozen=True)
class _Group:
    fragment: ds.ParquetFileFragment
    number: int
    rows: int
    # its first value in the order of the sort, and its last
    first: float
    last: float


def with_first_rows(
    scan: PhysicalParquetScan, wanted: FirstRows, context: ExecutionContext
) -> PhysicalParquetScan:
    """``scan`` without the row groups that have none of the rows ``wanted``."""
    scan = replace(scan, first_rows=None)
    dataset = scan.dataset()
    if (
        scan.pieces is not None
        or scan.limit is not None
        or wanted.k < 1
        # (the numbers of the rows in the file)
        or context.source_index_read
        or not isinstance(dataset, ds.FileSystemDataset)
        # (the values of all row groups are the categories of a categorical)
        or any(pa.types.is_dictionary(kind) for kind in dataset.schema.types)
        or scan.file_rows() < _MIN_ROWS
    ):
        return scan
    unit = _unit_of(dataset, wanted.column)
    groups = _groups(scan, wanted) if unit is not None else None
    if not groups or unit is None:
        return scan
    start, end = min(g.first for g in groups), max(g.last for g in groups)
    if (
        sum(g.last - g.first for g in groups)
        > (end - start) * len(groups) * _MOST_RANGE
    ):
        return scan
    rows, bound = 0, None
    for group in sorted(groups, key=lambda g: g.first):
        rows += group.rows
        if rows > _MOST_FIRST * sum(g.rows for g in groups):
            # (the row groups that start with one value are read together)
            bound = group.first
            break
    before = [g for g in groups if bound is not None and g.first < bound]
    if not before:
        return scan
    sample = replace(
        _of_groups(scan, before), columns=(wanted.column,), top_k_above=False
    )
    values = _numbers(sample._read_whole(context)[wanted.column], unit)
    n = len(values)
    if n < wanted.k:
        return scan
    place = n - wanted.k if wanted.descending else wanted.k - 1
    last = np.partition(values, place)[place].item()
    if wanted.descending:
        last = -last
    left = [g for g in groups if g.first <= last]
    return scan if len(left) == len(groups) else _of_groups(scan, left)


def _of_groups(scan: PhysicalParquetScan, groups: list[_Group]) -> PhysicalParquetScan:
    """``scan`` of the row groups ``groups``, which are in the order of the files."""
    dataset = scan.dataset()
    numbers: dict[str, list[int]] = {}
    fragments = {}
    for group in groups:
        numbers.setdefault(group.fragment.path, []).append(group.number)
        fragments[group.fragment.path] = group.fragment
    some = ds.FileSystemDataset(
        [fragments[path].subset(row_group_ids=ids) for path, ids in numbers.items()],
        dataset.schema,
        dataset.format,
        filesystem=dataset.filesystem,
    )
    return replace(scan, opened={(str(scan.path), id(scan.pieces)): some})


def _unit_of(dataset: ds.FileSystemDataset, column: str) -> str | None:
    """What the statistics of ``column`` count: "" for a number, "day", or the unit of a
    time; None where they do not tell, or the files differ."""
    found = {
        None if chunk is None else _unit(chunk)
        for fragment in dataset.get_fragments()
        for chunk in [_schema_of(fragment.metadata, column)]
    }
    return found.pop() if len(found) == 1 else None


def _schema_of(metadata: pq.FileMetaData, column: str) -> pq.ColumnSchema | None:
    schema = metadata.schema
    chunks = (schema.column(i) for i in range(metadata.num_columns))
    return next((chunk for chunk in chunks if chunk.path == column), None)


def _unit(column: pq.ColumnSchema) -> str | None:
    kind, stored = column.logical_type.type, column.physical_type
    about = json.loads(column.logical_type.to_json())
    if kind == "TIMESTAMP" and stored == "INT64":
        return _UNITS.get(about["timeUnit"])
    if kind == "DATE" and stored == "INT32":
        return "day"
    numbers = ("INT32", "INT64", "FLOAT", "DOUBLE")
    if kind == "NONE" or (kind == "INT" and about["isSigned"]):
        return "" if stored in numbers else None
    return None


def _groups(scan: PhysicalParquetScan, wanted: FirstRows) -> list[_Group] | None:
    """The row groups that the predicate leaves; None if the statistics of one do not
    tell its range."""
    found = []
    places: dict[str, int] = {}
    for fragment, number, rows in scan.matching_groups():
        metadata = fragment.metadata
        if fragment.path not in places:
            names = [
                metadata.schema.column(i).path for i in range(metadata.num_columns)
            ]
            places[fragment.path] = names.index(wanted.column)
        chunk = metadata.row_group(number).column(places[fragment.path])
        stats = chunk.statistics
        if stats is None or not stats.has_min_max:
            return None
        kind = stats.logical_type.type
        low, high = (
            (stats.min_raw, stats.max_raw)
            if kind in ("TIMESTAMP", "DATE")
            else (stats.min, stats.max)
        )
        if not low <= high:  # (NaN)
            return None
        ends = (-high, -low) if wanted.descending else (low, high)
        found.append(_Group(fragment, number, rows, *ends))
    return found


def _numbers(column: ArrayLike, unit: str) -> np.ndarray:
    """The values of ``column`` that are not missing, as the statistics count them."""
    values = copied_to_arrow(column, "values", from_pandas=True)
    if isinstance(values, pa.ChunkedArray):
        values = values.combine_chunks()
    values = values.drop_null()
    if unit == "day":
        values = values.cast(pa.date32()).cast(pa.int32())
    elif unit:
        kind = pa.timestamp(unit, values.type.tz)
        values = values.cast(kind, safe=False).cast(pa.int64())
    elif pa.types.is_floating(values.type):
        values = values.filter(pc.invert(pc.is_nan(values)))
    return copied_to_numpy(values, "values")
