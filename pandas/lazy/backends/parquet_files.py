"""
What Parquet files say of themselves, kept from one query to the next.

A query needs a file's schema, its statistics and its row groups at several
points, and reading them takes as long as a small query: 36 ms for TPC-H's line
items at SF-10 (485 row groups). They are kept while the files stay as they are.
"""

from __future__ import annotations

from collections import OrderedDict
import os
import stat
import threading
import time
from typing import (
    TYPE_CHECKING,
    Any,
)

import pyarrow as pa
import pyarrow.parquet as pq

from pandas.lazy.backends.types import is_text_type
from pandas.lazy.files import (
    REQUESTS_AT_ONCE,
    changed_at,
    filesystem_of,
    is_url,
)
from pandas.lazy.threads import shared_pool

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Sequence,
    )

    import pyarrow.dataset as ds

_Stamp = tuple[int, ...]

# Files whose footers are kept, those of the latest queries
_MOST_FILES = 4096
# A file that changed less than this many nanoseconds ago may change again without
# another time of change: the clock of a file system has steps
_SETTLED = 2_000_000_000

_kept: OrderedDict[tuple[str, tuple[str, ...]], tuple[list[_Stamp], Any]] = (
    OrderedDict()
)
_lock = threading.Lock()
# Lists of values that take more bytes than this in a file are not read to plan
_LONG_LIST = 1 << 16


def _stamps(paths: tuple[str, ...]) -> list[_Stamp] | None:
    """What changes with the files; None where that does not tell."""
    now = time.time_ns()
    if any(map(is_url, paths)):
        found = changed_at(paths) if all(map(is_url, paths)) else None
        if found is None or any(now - changed < _SETTLED for changed, _ in found):
            return None
        return list(found)
    out: list[_Stamp] = []
    for path in paths:
        try:
            info = os.stat(path)
        except (OSError, ValueError):
            return None
        changed = max(info.st_mtime_ns, info.st_ctime_ns)
        if not stat.S_ISREG(info.st_mode) or now - changed < _SETTLED:
            return None
        times = (info.st_mtime_ns, info.st_ctime_ns)
        out.append((info.st_dev, info.st_ino, info.st_size, *times))
    return out


def kept[T](what: str, paths: Sequence[str], make: Callable[[], T]) -> T:
    """What ``make`` gives for the files ``paths``, or gave under the name ``what``
    if they have not changed since. Nobody may change it. For files that are not
    known by their paths alone it is made each time."""
    files = tuple(p if is_url(p) else os.path.abspath(p) for p in paths)
    stamps = _stamps(files) if 0 < len(files) <= _MOST_FILES else None
    if stamps is None:
        return make()
    key = (what, files)
    with _lock:
        found = _kept.get(key)
        if found is not None and found[0] == stamps:
            _kept.move_to_end(key)
            return found[1]
    value = make()
    if _stamps(files) == stamps:
        with _lock:
            _kept[key] = stamps, value
            _kept.move_to_end(key)
            while sum(len(files) for _, files in _kept) > 4 * _MOST_FILES:
                _kept.popitem(last=False)
    return value


class LocalFile(pq.ParquetFile):
    """A ``ParquetFile`` that keeps the list of the file's columns for the next time:
    with a hundred of them it takes longer to make than to open the file."""

    def __init__(self, path: str, **kwargs: Any) -> None:
        self._path = path
        super().__init__(path, **kwargs)

    def _build_nested_paths(self) -> dict[str, list[int]]:
        return kept("column places", [self._path], super()._build_nested_paths)


def parquet_file(
    path: str, metadata: pq.FileMetaData | None = None, **kwargs: Any
) -> pq.ParquetFile:
    """The Parquet file ``path``, opened to be read in a few places."""
    if not is_url(path):
        return LocalFile(path, metadata=metadata, **kwargs)
    filesystem, inside = filesystem_of(path)
    return pq.ParquetFile(inside, metadata=metadata, filesystem=filesystem, **kwargs)


def read_footers(files: Sequence[str]) -> None:
    """Read the footers of ``files`` at URLs that are not kept yet, side by side."""
    new = [file for file in files if is_url(file) and ("footer", (file,)) not in _kept]
    if len(new) > 1:
        pool = shared_pool("lazy-requests", workers=REQUESTS_AT_ONCE)
        for done in [pool.submit(footer, file) for file in new]:
            done.result()


def footer(path: str) -> pq.FileMetaData:
    """The metadata of the file ``path``."""
    return kept("footer", [path], lambda: parquet_file(path).metadata)


def arrow_schema(path: str) -> pa.Schema:
    """The schema of the file ``path``."""
    return kept("schema", [path], lambda: parquet_file(path, footer(path)).schema_arrow)


def group_rows(fragment: ds.ParquetFileFragment) -> list[tuple[int, int]]:
    """The numbers of the row groups of a file that are scanned, and their rows."""
    metadata = fragment.metadata
    n = metadata.num_row_groups
    if fragment.num_row_groups < n:
        return [(group.id, group.num_rows) for group in fragment.row_groups]
    # (Arrow makes an object for each: a thousand take longer than a small query)
    return kept(
        "row groups",
        [fragment.path],
        lambda: [(i, metadata.row_group(i).num_rows) for i in range(n)],
    )


def reads_as_codes(chunk: pq.ColumnChunkMetaData) -> bool:
    """Whether Arrow can give the texts of a column chunk as dictionary codes: it raises
    for the delta encodings, which files of version 2 have beside or after pages with a
    dictionary."""
    return not any(encoding.startswith("DELTA") for encoding in chunk.encodings)


def distinct_texts(files: Sequence[str], name: str) -> tuple[int, int] | None:
    """How many texts the column ``name`` has in a row group of the ``files``, the most
    of a few, and the rows of that. From the lists of values that the file has; None if
    it does not have them, or if they are long."""

    def read() -> tuple[int, int] | None:
        groups = [
            (path, g) for path in files for g in range(footer(path).num_row_groups)
        ]
        most = None
        for i in sorted({0, len(groups) // 2, len(groups) - 1}) if groups else ():
            path, g = groups[i]
            place = arrow_schema(path).get_field_index(name)
            if place < 0 or not is_text_type(arrow_schema(path).field(place).type):
                return None
            group = footer(path).row_group(g)
            chunks = map(group.column, range(place, group.num_columns))
            chunk = next((c for c in chunks if c.path_in_schema == name), None)
            if chunk is None or not chunk.has_dictionary_page:
                return None
            if not reads_as_codes(chunk):
                return None
            if chunk.data_page_offset - chunk.dictionary_page_offset > _LONG_LIST:
                return None
            file = parquet_file(path, footer(path), read_dictionary=[name])
            first = next(file.iter_batches(64, row_groups=[g], columns=[name]), None)
            if first is None or not pa.types.is_dictionary(first.schema.field(0).type):
                continue
            found = len(first.column(0).dictionary), group.num_rows
            most = found if most is None else max(most, found)
        return most

    return kept(f"distinct {name}", files, read)


def has_missing(files: list[str], name: str) -> bool:
    """Whether the column ``name`` has a missing value, read from the ``files``."""

    def read() -> bool:
        for path in files:
            file = parquet_file(path, footer(path))
            if name not in file.schema_arrow.names:
                return True
            for batch in file.iter_batches(1 << 20, columns=[name]):
                if batch.column(0).null_count:
                    return True
        return False

    return kept(f"missing {name}", files, read)
