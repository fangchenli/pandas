"""
Parts of files at URLs, fetched before a thread decodes them.

A store answers a request after some 30 ms, and sends each at a fraction of what a
machine can receive. So many are open at a time, for the parts that come next, and no
thread that decodes waits while there is something to decode.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import deque
import io
import threading
from typing import (
    TYPE_CHECKING,
    NamedTuple,
    Self,
)

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from pandas.lazy.files import request_pool
from pandas.lazy.threads import thread_count

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
        Sequence,
    )
    from concurrent.futures import Future

    import pyarrow.fs as pafs

# What one request asks for: less takes more requests, and more of them waits for
# the slowest part of what a thread needs next
_REQUEST_BYTES = 1 << 22
# Bytes between two columns that are read with them, to save a request
_HOLE_BYTES = 1 << 18
# Fetched ahead for each thread that decodes. At 30 to 60 MB/s a request, this many
# requests bring what a thread decodes in the same time.
AHEAD_BYTES = 1 << 25


class Range(NamedTuple):
    start: int
    stop: int


def ranges_of(
    metadata: pq.FileMetaData, groups: Iterable[int], columns: Sequence[str]
) -> list[Range]:
    """Where the ``columns`` of row groups are in a file, close ones together."""
    wanted = set(columns)
    places = [
        i
        for i in range(metadata.num_columns)
        if (path := metadata.schema.column(i).path) in wanted
        or any(path.startswith(f"{name}.") for name in wanted)
    ]
    found = []
    for g in groups:
        group = metadata.row_group(g)
        for i in places:
            chunk = group.column(i)
            start = chunk.data_page_offset
            if chunk.has_dictionary_page and chunk.dictionary_page_offset:
                start = min(start, chunk.dictionary_page_offset)
            found.append(Range(start, start + chunk.total_compressed_size))
    found.sort()
    joined: list[Range] = []
    for at in found:
        if joined and at.start - joined[-1].stop <= _HOLE_BYTES:
            last = joined.pop()
            at = Range(last.start, max(last.stop, at.stop))
        joined.append(at)
    return joined


class StoredFile:
    """A file of a store, opened by the first request for it."""

    def __init__(self, filesystem: pafs.FileSystem, path: str) -> None:
        self._filesystem = filesystem
        self._path = path
        self._lock = threading.Lock()
        self._opened: pa.NativeFile | None = None

    def opened(self) -> pa.NativeFile:
        with self._lock:
            if self._opened is None:
                self._opened = self._filesystem.open_input_file(self._path)
            return self._opened

    def size(self) -> int:
        return int(self.opened().size())

    def read(self, at: int, n: int) -> pa.Buffer:
        data = self.opened().get_stream(at, n).read_buffer(n)
        if data.size < n:
            raise OSError(f"{self._path} ends before its footer says")
        return data


class Fetched:
    """The bytes of some ranges of a file, on their way."""

    def __init__(self, file: StoredFile, ranges: list[Range]) -> None:
        self.file = file
        self._ranges = ranges
        self.n_bytes = sum(stop - start for start, stop in ranges)
        self._buffers = [pa.allocate_buffer(stop - start) for start, stop in ranges]
        pool = request_pool()
        self._requests: list[Future[None]] = [
            pool.submit(self._request, i, at)
            for i, (start, stop) in enumerate(ranges)
            for at in range(start, stop, _REQUEST_BYTES)
        ]

    def _request(self, i: int, at: int) -> None:
        start, stop = self._ranges[i]
        n = min(_REQUEST_BYTES, stop - at)
        place = np.frombuffer(self._buffers[i], np.uint8)[at - start : at - start + n]
        np.copyto(place, np.frombuffer(self.file.read(at, n), np.uint8))

    def buffers(self) -> list[pa.Buffer]:
        """The bytes of each range. Waits for them."""
        for request in self._requests:
            request.result()
        return self._buffers

    def parquet(
        self, metadata: pq.FileMetaData, read_dictionary: list[str]
    ) -> pq.ParquetFile:
        """The file, for a reader of these ranges. Waits for them."""
        self.buffers()
        return pq.ParquetFile(
            pa.PythonFile(_Ranges(self), mode="r"),
            metadata=metadata,
            read_dictionary=read_dictionary,
            pre_buffer=False,
        )

    def cancel(self) -> None:
        for request in self._requests:
            request.cancel()

    def read(self, at: int, n: int) -> pa.Buffer:
        i = bisect_right(self._ranges, at, key=lambda found: found.start) - 1
        if i >= 0 and at + n <= self._ranges[i].stop:
            return self._buffers[i].slice(at - self._ranges[i].start, n)
        # (nothing that is known to be read; the store has it)
        return self.file.read(at, n)


class _Ranges(io.RawIOBase):
    """``Fetched`` as the file that it is a part of."""

    def __init__(self, fetched: Fetched) -> None:
        super().__init__()
        self._fetched = fetched
        self._at = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._at

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        before = {io.SEEK_SET: 0, io.SEEK_CUR: self._at, io.SEEK_END: self.size()}
        self._at = before[whence] + offset
        return self._at

    def size(self) -> int:
        return self._fetched.file.size()

    def read(self, n: int = -1) -> pa.Buffer:
        left = self.size() - self._at
        n = left if n is None or n < 0 else min(n, left)
        data = self._fetched.read(self._at, n)
        self._at += n
        return data


class Ahead[T]:
    """Iterates over ``parts``, each with its bytes on their way (None: no store has
    them, and nothing is done ahead).

    Those of more parts are fetched ahead once ``go_on`` was called: before that there
    may be need of no more than the first ones.
    """

    def __init__(
        self, parts: Iterable[T], fetch: Callable[[T], Fetched | None]
    ) -> None:
        self._parts = iter(parts)
        self._fetch = fetch
        self._waiting: deque[tuple[T, Fetched | None]] = deque()
        self._n_bytes = 0
        self._most_bytes = AHEAD_BYTES * max(thread_count(), 1)

    def _start_one(self) -> bool:
        for part in self._parts:
            fetched = self._fetch(part)
            self._waiting.append((part, fetched))
            if fetched is None:
                return False
            self._n_bytes += fetched.n_bytes
            return True
        return False

    def __iter__(self) -> Self:
        return self

    def __next__(self) -> tuple[T, Fetched | None]:
        if not self._waiting:
            self._start_one()
        if not self._waiting:
            raise StopIteration
        part, fetched = self._waiting.popleft()
        if fetched is not None:
            self._n_bytes -= fetched.n_bytes
        return part, fetched

    def go_on(self) -> None:
        while self._n_bytes < self._most_bytes and self._start_one():
            pass

    def stop(self) -> None:
        for _, fetched in self._waiting:
            if fetched is not None:
                fetched.cancel()
