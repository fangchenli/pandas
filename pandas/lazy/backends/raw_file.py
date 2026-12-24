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
    TYPE_CHECKING,
)

import numpy as np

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

    def read_into(self, out: np.ndarray, at: int) -> None:
        """Fill the contiguous array ``out`` with the bytes from ``at`` on."""
        view = memoryview(as_bytes(out))
        while view:
            if _AT_PLACES and hasattr(os, "preadv"):
                done = os.preadv(self._file.fileno(), [view], at)
            else:
                with self._lock:
                    self._file.seek(at)
                    done = self._file.readinto(view)
            if not done:
                raise EOFError(f"{self.path} ends before {at + len(view)}")
            at += done
            view = view[done:]

    def remove(self) -> None:
        self._file.close()
        self.path.unlink(missing_ok=True)


def as_bytes(arr: np.ndarray) -> np.ndarray:
    """The values of a one-dimensional array as bytes, without a copy when
    they are next to each other."""
    return np.ascontiguousarray(arr).view(np.uint8)
