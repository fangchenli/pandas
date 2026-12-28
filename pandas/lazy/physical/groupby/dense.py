"""
The state of a streamed group-by over a whole-number key whose values lie
close together: a place for each value the key may have, which every batch is
added to.

Customer, order and part numbers are such keys. With many groups each batch
has rows of most of them, so a partial table for each batch is as large as
its rows, and merging those was most of the time of a group-by above a join.
Here a batch only adds to the places of its rows, on all threads: each takes a
range of the places, so they share nothing, and a range is small enough for
the thread's cache.
"""

from __future__ import annotations

import functools
from typing import (
    TYPE_CHECKING,
)

import numpy as np

from pandas._libs.lazy_rows import add_at_keys

from pandas.lazy.backends.numpy.slices import min_max
from pandas.lazy.threads import (
    shared_pool,
    threads_for,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Sequence,
    )

    from pandas.lazy.backends.types import (
        AggSpec,
        ArrayDict,
        ArrayLike,
    )

_INT64 = np.iinfo(np.int64)
# (aggregate, float values) -> the kernel's step, what a place starts with
_STEPS: dict[tuple[str, bool], tuple[int, float]] = {
    ("sum", True): (0, 0.0),
    ("sum", False): (1, 0),
    ("count", False): (2, 0),
    ("count", True): (3, 0),
    ("min", True): (4, np.nan),
    ("max", True): (5, np.nan),
    ("min", False): (6, _INT64.max),
    ("max", False): (7, _INT64.min),
}
_COUNT_ROWS = 2
# (a partial sum that is NaN met infinities of both signs, and stays NaN)
_ADD_SUMS = 8
# As many places as this for each row seen so far are worth their memory
_PLACES_PER_ROW = 4
# Rows below which one thread adds a batch
_SHARED_ROWS = 1 << 15
# Places read out as one piece
_PIECE = 1 << 19


def is_whole(arr: ArrayLike) -> bool:
    return (
        isinstance(arr, np.ndarray)
        and arr.dtype.kind in "iu"
        and arr.dtype != np.dtype("uint64")
    )


def is_float(arr: ArrayLike) -> bool:
    return isinstance(arr, np.ndarray) and arr.dtype == np.float64


class DenseGroups:
    """The aggregates ``specs`` of the groups of ``key``. ``like``: a table of
    them as the group-by makes it, for the types."""

    def __init__(self, key: str, specs: Sequence[AggSpec], like: ArrayDict) -> None:
        self.key = key
        self.specs = specs
        self.types = {
            name: arr.dtype for name, arr in like.items() if isinstance(arr, np.ndarray)
        }
        self.low = 0
        self.size = 0
        # the rows from which the places asked for last pay
        self.pays_from = 0
        self.places: dict[str, np.ndarray] = {}
        # the rows of each key, which tell whether it came at all
        self.rows = np.zeros(0, dtype=np.int64)

    @property
    def nbytes(self) -> int:
        return self._bytes_of(self.size)

    def _bytes_of(self, places: int) -> int:
        return 8 * places * (len(self.specs) + 1)

    def takes(self, specs: Sequence[AggSpec], arrays: ArrayDict) -> bool:
        """Whether ``arrays`` can be added: whole numbers and floats, of the
        kind that the places have (a computed column may be whole numbers in
        some batches and floats in others)."""
        if not is_whole(arrays[self.key]):
            return False
        for out, col, func in specs:
            floats = is_float(arrays[col])
            if func not in ("sum", "count", "min", "max") or not (
                floats or is_whole(arrays[col])
            ):
                return False
            if (
                func != "count"
                and out in self.places
                and is_float(self.places[out]) != floats
            ):
                return False
        return True

    def reach(
        self,
        tables: list[ArrayDict],
        specs: Sequence[AggSpec],
        rows_seen: int,
        reserve: Callable[[int], bool],
    ) -> bool:
        """Have places for the keys of ``tables``, the first of which is added by
        ``specs``.
        False, with nothing changed, when the keys lie too far apart for the
        ``rows_seen`` or the places cannot be reserved."""
        ranges = [min_max(k) for t in tables if len(k := np.asarray(t[self.key]))]
        if not ranges:
            return True
        low, high = min(r[0] for r in ranges), max(r[1] for r in ranges)
        if self.size:
            last = self.low + self.size - 1
            if self.low <= low and high <= last:
                return True
            # (some room where the keys grow, not to move all for each batch)
            room = self.size // 2
            low = self.low if low >= self.low else max(low - room, int(_INT64.min))
            high = last if high <= last else min(high + room, int(_INT64.max))
        size = high - low + 1
        self.pays_from = size // _PLACES_PER_ROW
        if rows_seen < self.pays_from:
            return False
        if not reserve(self._bytes_of(size) - self.nbytes):
            self.pays_from = int(_INT64.max)
            return False
        at = self.low - low

        def moved(old: np.ndarray | None, start: float, dtype: type) -> np.ndarray:
            new: np.ndarray = np.full(size, start, dtype=dtype)
            if old is not None:
                new[at : at + len(old)] = old
            return new

        self.rows = moved(self.rows if self.size else None, 0, np.int64)
        for (out, _, func), (_, col, _) in zip(self.specs, specs, strict=True):
            floats = is_float(tables[0][col])
            self.places[out] = moved(
                self.places.get(out),
                _STEPS[func, floats][1],
                np.float64 if floats and func != "count" else np.int64,
            )
        self.low, self.size = low, size
        return True

    def add(
        self,
        arrays: ArrayDict,
        specs: Sequence[AggSpec],
        selection: np.ndarray | None,
        merges: bool = False,
    ) -> None:
        """Add rows whose keys have their places, or a partial table with the
        ``specs`` that merge it (``merges``)."""
        keys = np.ascontiguousarray(arrays[self.key], dtype=np.int64)
        steps: list[tuple[int, np.ndarray, np.ndarray | None]] = [
            (_COUNT_ROWS, self.rows, None)
        ]
        for out, col, func in specs:
            floats = is_float(arrays[col])
            values = np.ascontiguousarray(
                arrays[col], dtype=np.float64 if floats else np.int64
            )
            kind = _STEPS[func, floats][0]
            if merges and func == "sum" and floats:
                kind = _ADD_SUMS
            steps.append(
                (kind, self.places[out], None if kind == _COUNT_ROWS else values)
            )
        chosen = None if selection is None else selection.view(np.uint8)
        n = threads_for(len(keys), _SHARED_ROWS)
        cuts = [self.size * i // n for i in range(n + 1)]

        def add(lo: int, hi: int) -> None:
            add_at_keys(keys, self.low, lo, hi, chosen, steps)

        if n == 1:
            add(0, self.size)
        else:
            list(
                shared_pool("lazy-group-places", takes_turns=True).map(
                    add, cuts[:-1], cuts[1:]
                )
            )

    def pieces(self) -> list[tuple[int, Callable[[], ArrayDict]]]:
        """The groups by ranges of their key: about the bytes of each piece,
        and what reads it."""
        return [
            (self._bytes_of(_PIECE), functools.partial(self._read, lo, lo + _PIECE))
            for lo in range(0, self.size, _PIECE)
        ]

    def _read(self, lo: int, hi: int) -> ArrayDict:
        at = np.flatnonzero(self.rows[lo:hi])
        out: ArrayDict = {
            self.key: (at + (self.low + lo)).astype(self.types[self.key], copy=False)
        }
        for name, _, _ in self.specs:
            values = self.places[name][lo:hi][at]
            out[name] = values.astype(self.types[name], copy=False)
        return out
