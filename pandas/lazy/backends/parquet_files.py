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

import pyarrow.parquet as pq

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Sequence,
    )

    import pyarrow as pa

_Stamp = tuple[int, ...]

# Files whose footers are kept, those of the latest queries
_MOST_FILES = 512
# A file that changed less than this many nanoseconds ago may change again without
# another time of change: the clock of a file system has steps
_SETTLED = 2_000_000_000

_kept: OrderedDict[tuple[str, tuple[str, ...]], tuple[list[_Stamp], Any]] = (
    OrderedDict()
)
_lock = threading.Lock()


def _stamps(paths: tuple[str, ...]) -> list[_Stamp] | None:
    """What changes with the files; None where that does not tell."""
    now = time.time_ns()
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
    local, or not known by their paths alone, it is made each time."""
    files = tuple(map(os.path.abspath, paths))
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


def footer(path: str) -> pq.FileMetaData:
    """The metadata of the file ``path``."""
    return kept("footer", [path], lambda: pq.ParquetFile(path).metadata)


def arrow_schema(path: str) -> pa.Schema:
    """The schema of the file ``path``."""
    return kept("schema", [path], lambda: pq.ParquetFile(path).schema_arrow)


def has_missing(files: list[str], name: str) -> bool:
    """Whether the column ``name`` has a missing value, read from the ``files``."""

    def read() -> bool:
        for path in files:
            file = pq.ParquetFile(path, metadata=footer(path))
            if name not in file.schema_arrow.names:
                return True
            for batch in file.iter_batches(1 << 20, columns=[name]):
                if batch.column(0).null_count:
                    return True
        return False

    return kept(f"missing {name}", files, read)
