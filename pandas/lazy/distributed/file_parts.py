"""
Which row groups of a Parquet file each partition reads.

Files are often written in the order of a key, as the orders of a day after those of the
day before. When the statistics say so, a partition can end where one value of the key
ends, and no value is on two partitions: groups by that key are whole where they are
read, and two scans cut at the same values can be joined there. The rows of the scan are
still consecutive runs, in their order.
"""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING

import pyarrow as pa

from pandas.lazy.backends.parquet_files import kept
from pandas.lazy.distributed.placement import Apart
from pandas.lazy.files import files_at
from pandas.lazy.parquet_pieces import (
    FilePiece,
    ParquetPieces,
    find_pieces,
)
from pandas.lazy.physical.scan.parquet import PhysicalParquetScan

if TYPE_CHECKING:
    from pandas.lazy.plan import ParquetSource

    # the smallest and largest value of a column, by file and row group
    Ranges = dict[tuple[str, int], tuple[object, object]]

# The largest partition has at most this many times the rows of the average one. With too
# few places to cut, the others would wait for it longer than an exchange takes.
_MOST_UNEVEN = 1.25


def read_by(source: ParquetSource) -> ParquetPieces:
    """The row groups that ``source`` reads. Those in which nothing passes the filter
    are left out before the rest is divided: in a sorted file the others would all go
    to a few partitions."""
    scan = PhysicalParquetScan(
        source.path,
        source.resolve_schema(),
        predicate=source.predicate,
        limit=source.limit,
        dtype_backend=source.dtype_backend,
        pieces=find_pieces(source.path),
    )
    return scan.pieces_that_can_match()


def parts_of(source: ParquetSource, n: int, by: str | None) -> list[ParquetPieces]:
    """What each of ``n`` partitions reads: about as many rows, or with ``by`` the
    column of ``apart_by``, cut where a value of it ends."""
    pieces = read_by(source)
    if by is not None:
        found = _cut(source, pieces, n, by)
        assert found is not None
        return found[0]
    return pieces.split(n)


def apart_by(source: ParquetSource, n: int) -> Apart | None:
    """A column of which no value has to be on two of ``n`` partitions, and where they
    are cut; None without one."""
    if n < 2 or source.limit is not None or source.pieces is not None:
        return None
    pieces = None
    stored = find_pieces(source.path).schema
    for name in source.resolve_schema().names:
        # (statistics of text may be cut short, those of floats leave out NaN)
        if name not in stored.names or not _is_counted(stored.field(name).type):
            continue
        if _ranges(source.path, name) is None:
            continue
        if pieces is None:
            pieces = read_by(source)
        if (found := _cut(source, pieces, n, name)) is not None:
            return Apart(frozenset({name}), found[1])
    return None


def _is_counted(kind: pa.DataType) -> bool:
    return (
        pa.types.is_integer(kind)
        or pa.types.is_date(kind)
        or pa.types.is_timestamp(kind)
    )


def _cut(
    source: ParquetSource, pieces: ParquetPieces, n: int, name: str
) -> tuple[list[ParquetPieces], tuple[object, ...]] | None:
    """``pieces`` in ``n`` parts with no value of ``name`` in two of them, and the
    first value of each part but the first. None when that is not possible."""
    ranges = _ranges(source.path, name)
    if ranges is None:
        return None
    groups = [
        (piece.file, group, rows)
        for piece in pieces.files
        for group, rows in zip(piece.row_groups, piece.rows, strict=True)
        if rows
    ]
    total = sum(rows for _, _, rows in groups)
    # where a part may end: after which row groups, and how many rows are before
    ends, before = [], [0]
    for i, (_, _, rows) in enumerate(groups):
        before.append(before[-1] + rows)
        if i and ranges[groups[i - 1][:2]][1] < ranges[groups[i][:2]][0]:  # type: ignore[operator]
            ends.append(i)
    bounds = [0]
    at = 0
    for part in range(1, n):
        wanted = total * part / n
        while at + 1 < len(ends) and (
            abs(before[ends[at + 1]] - wanted) <= abs(before[ends[at]] - wanted)
        ):
            at += 1
        if at >= len(ends) or ends[at] <= bounds[-1]:
            return None
        bounds.append(ends[at])
    bounds.append(len(groups))
    parts = []
    for lo, hi in itertools.pairwise(bounds):
        if before[hi] - before[lo] > _MOST_UNEVEN * total / n:
            return None
        files: dict[str, list[tuple[int, int]]] = {}
        for file, group, rows in groups[lo:hi]:
            files.setdefault(file, []).append((group, rows))
        parts.append(pieces.only(_pieces_of(files)))
    return parts, tuple(ranges[groups[i][:2]][0] for i in bounds[1:-1])


def _pieces_of(files: dict[str, list[tuple[int, int]]]) -> tuple[FilePiece, ...]:
    return tuple(
        FilePiece(file, *map(tuple, zip(*members, strict=True)))
        for file, members in files.items()
    )


def _ranges(path: str, name: str) -> Ranges | None:
    """The range of ``name`` in each row group at ``path``, when neither end ever goes
    down from one to the next and no value is missing. Known until the files change."""
    return kept(f"ranges of {name}", files_at(path), lambda: _find_ranges(path, name))


def _find_ranges(path: str, name: str) -> Ranges | None:
    ranges: Ranges = {}
    last = None
    pieces = find_pieces(path)
    for piece, (footer, groups) in zip(pieces.files, pieces.metadata(), strict=True):
        at = None
        for group in groups:
            row_group = footer.row_group(group)
            if not row_group.num_rows:
                continue
            if at is None:
                columns = map(row_group.column, range(row_group.num_columns))
                names = [column.path_in_schema for column in columns]
                if name not in names:
                    return None
                at = names.index(name)
            stats = row_group.column(at).statistics
            if (
                stats is None
                or not stats.has_min_max
                or not stats.has_null_count
                or stats.null_count
            ):
                return None
            low, high = stats.min, stats.max
            if last is not None and (
                type(low) is not type(last[0]) or low < last[0] or high < last[1]
            ):
                return None
            ranges[piece.file, group] = last = (low, high)
    return ranges
