"""
A temporary file of bytes at known places, for rows moved out of memory
(``physical/partitions.py``).

What is where is kept in memory by who writes it, and the file is only read
by the process that wrote it, so it needs no format. Several threads write
and read it at once, each at a place of its own.
"""

from __future__ import annotations

import os
import threading
from typing import (
    IO,
    TYPE_CHECKING,
)
import weakref

import numpy as np

from pandas._libs.lazy_rows import read_pieces

if TYPE_CHECKING:
    from collections.abc import (
        Buffer,
        Sequence,
    )
    from pathlib import Path

_AT_PLACES = hasattr(os, "pwrite") and hasattr(os, "pread")


class RawFile:
    """A file of which ``write`` returns the place."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._file = path.open("w+b", buffering=0)
        # (a query that ends early leaves rows behind: the file goes with its owner)
        self._remove = weakref.finalize(self, _remove, self._file, path)
        self._lock = threading.Lock()
        self._end = 0

    def write(self, buffers: Sequence[Buffer]) -> int:
        """Write ``buffers`` one after the other; where they start."""
        views = [v for b in buffers if (v := memoryview(b).cast("B"))]
        with self._lock:
            start = at = self._end
            self._end += sum(map(len, views))
        for view in views:
            while view:
                # (a system call writes 2 GB at most)
                if _AT_PLACES:
                    done = os.pwrite(self._file.fileno(), view, at)
                else:
                    with self._lock:
                        self._file.seek(at)
                        done = self._file.write(view)
                at += done
                view = view[done:]
        return start

    def read(self, places: Sequence[int], sizes: Sequence[int]) -> np.ndarray:
        """The bytes of the pieces that start at ``places`` and have ``sizes``
        bytes, one piece after the other."""
        starts = np.array(places, dtype=np.int64)
        lengths = np.array(sizes, dtype=np.int64)
        out = np.empty(int(lengths.sum()), dtype=np.uint8)
        if _AT_PLACES:
            done = read_pieces(self._file.fileno(), starts, lengths, out)
        else:
            done = 0
            for at, size in zip(places, sizes, strict=True):
                with self._lock:
                    self._file.seek(at)
                    done += self._file.readinto(out[done : done + size])
        if done < len(out):
            raise EOFError(f"{self.path} cannot be read, or ends too early")
        return out

    def remove(self) -> None:
        self._remove()


def _remove(file: IO[bytes], path: Path) -> None:
    file.close()
    path.unlink(missing_ok=True)


def as_bytes(arr: np.ndarray) -> np.ndarray:
    """The values of a one-dimensional array as bytes, without a copy when
    they are next to each other."""
    return np.ascontiguousarray(arr).view(np.uint8)
