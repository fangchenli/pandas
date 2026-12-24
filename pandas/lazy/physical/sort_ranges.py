"""
A sort of rows that do not fit, by ranges of its first key.

The first batches give a sample of the key, whose quantiles cut its values
into ranges (``Cuts``). The rows are put in parts by those ranges as they come,
several batches side by side, in memory while they fit and on disk after
(``RangeParts``). Every range is then sorted alone, several at a time, and the
results one after the other are the sorted rows. So each row is written, read
and sorted once, where sorted runs are written, read, and sorted again to be
merged (physical/sort_stream.py).

The rows of a range keep the order of the input, so the sort stays stable, and
rows with the same first key are in one range. A range that is too large to
sort in memory goes through the external sort by itself.

Input in about the order of the key already is left to the sorted runs, which
hardly overlap then: a sample of its beginning says nothing about the rest.
"""

from __future__ import annotations

import functools
from typing import (
    TYPE_CHECKING,
)

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas.lazy.backends.arrow.chunks import one_chunk
from pandas.lazy.backends.arrow.text_keys import is_text_type
from pandas.lazy.physical.base import concat_batches
from pandas.lazy.physical.groupby_stream import _storable
from pandas.lazy.physical.join_ranges import (
    RangeParts,
    key_bounds,
    key_ranges,
)
from pandas.lazy.physical.partitions import bounded_map
from pandas.lazy.threads import thread_count

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
        Iterator,
    )

    from pandas.lazy.backends.budget import MemoryBudget
    from pandas.lazy.backends.types import (
        ArrayDict,
        ArrayLike,
    )
    from pandas.lazy.types import Schema

    # A sort's first key of a batch, and whether it is descending
    type Lead = tuple[Callable[[ArrayDict], ArrayLike], bool]

_RANGES = 256
# Rows of the sample taken of the first batches
_SAMPLE_ROWS = 1 << 16
# What the ranges being sorted take at most, all together
_WORK_SHARE = 0.4
# Sorting a range takes about this many times its size
_WORK_FACTOR = 3
# Ranges next to each other are sorted together up to this many bytes
_SORT_BYTES = 1 << 25
# A range this small is sorted in memory, whatever the budget
_SMALL_RANGE = 1 << 20
# A range with more of the rows than this is not cut again
_ONE_RANGE = 0.9
# Rows read at a time of a range that is sorted by itself
_REREAD_ROWS = 1 << 18
# The input is about in order when more than this share of the later sampled
# rows is outside the middle of the earlier ones (its 5% to 95% quantiles)
_DRIFTS = 0.5

_LAST = np.iinfo(np.int64).max


class Cuts:
    """Ranges of a sort's first key, in the order of the sort: equal values in
    one range, missing ones in the last."""

    def __init__(self, bounds: ArrayLike, kind: str, descending: bool) -> None:
        self.bounds = bounds
        self.kind = kind
        self.descending = descending

    @classmethod
    def of(cls, keys: list[ArrayLike], descending: bool, n: int) -> Cuts | None:
        """About ``n`` ranges with the same number of rows each, by the
        ``keys`` of the first batches. None when the key has no such ranges
        or the batches are about in its order."""
        kinds = {_kind(key) for key in keys}
        if len(kinds) != 1:
            return None
        (kind,) = kinds
        if kind is None:
            return None
        step = max(sum(map(len, keys)) // _SAMPLE_ROWS, 1)
        picked = [_every(key, step) for key in keys]
        sample: ArrayLike
        if kind == "text":
            texts = [one_chunk(pc.cast(key, "large_string")) for key in picked]
            sample = pa.concat_arrays(texts)
        else:
            sample = np.concatenate([_rising(key, kind, descending) for key in picked])
        if _drifts(sample):
            return None
        bounds = key_bounds([(sample, 1.0)], n)
        return cls(bounds, kind, descending) if len(bounds) else None

    @property
    def n_ranges(self) -> int:
        return len(self.bounds) + 1

    def __call__(self, key: ArrayLike) -> np.ndarray:
        """The range of each value of ``key``."""
        if self.kind != "text":
            return key_ranges(_rising(key, self.kind, self.descending), self.bounds)
        out = key_ranges(key, self.bounds)
        if self.descending:
            np.subtract(len(self.bounds), out, out=out)
            if key.null_count:  # type: ignore[union-attr]
                out[np.asarray(pc.is_null(key))] = len(self.bounds)
        return out


def _drifts(sample: ArrayLike) -> bool:
    """Whether the values come about in their order, or the other way round:
    most of the second half is outside the middle of the first."""
    half = len(sample) // 2
    if not half:
        return False
    if isinstance(sample, np.ndarray):
        low, high = np.quantile(sample[:half], [0.05, 0.95], method="nearest")
        later = sample[half:]
        return bool(np.mean((later < low) | (later > high)) > _DRIFTS)
    early = sample.slice(0, half).drop_null()
    if not len(early):
        return False
    places = pa.array([len(early) // 20, len(early) * 19 // 20])
    low, high = early.take(pc.sort_indices(early).take(places))
    later = sample.slice(half)
    outside = pc.or_(pc.less(later, low), pc.greater(later, high))
    return bool((pc.sum(outside).as_py() or 0) > _DRIFTS * len(later))


def _every(key: ArrayLike, step: int) -> ArrayLike:
    if isinstance(key, np.ndarray):
        return key[::step]
    return key.take(pa.array(np.arange(0, len(key), step)))


def _kind(key: ArrayLike) -> str | None:
    """How the values of ``key`` are compared; None when not known here."""
    if isinstance(key, np.ndarray):
        return {
            **dict.fromkeys("iub", "int"),
            "f": "float",
            **dict.fromkeys("mM", "time"),
        }.get(key.dtype.kind)
    t = key.type
    if is_text_type(t):
        return "text"
    if pa.types.is_integer(t) or pa.types.is_boolean(t):
        return "int"
    if pa.types.is_float32(t) or pa.types.is_float64(t):
        return "float"
    if pa.types.is_timestamp(t) or pa.types.is_date(t) or pa.types.is_duration(t):
        return "time"
    return None


def _rising(key: ArrayLike, kind: str, descending: bool) -> np.ndarray:
    """An int64 for each value of ``key`` that is no smaller for a value that
    sorts later, and the largest there is for a missing one.

    A computed column may be integers in some batches and floats in others:
    both are put on the scale of ``kind``, that of the first batches."""
    missing: np.ndarray | None = None
    if not isinstance(key, np.ndarray):
        if key.null_count:
            missing = np.asarray(pc.is_null(key))
        t = key.type
        if pa.types.is_null(t):
            return np.full(len(key), _LAST)
        if pa.types.is_boolean(t):
            key = key.cast(pa.int8())
        elif pa.types.is_date32(t):
            key = key.cast(pa.int32())
        elif pa.types.is_temporal(t):
            key = key.cast(pa.int64())
        if missing is not None:
            key = key.fill_null(0)
        key = np.asarray(key)
    if key.dtype.kind in "mM":
        key = key.view(np.int64)
        missing = key == np.iinfo(np.int64).min
    elif key.dtype.kind == "f":
        nan = np.isnan(key)
        missing = nan if missing is None else missing | nan
    if kind == "float":
        # (their bits as integers, those of negative numbers the other way
        # round; -0.0 as 0.0)
        out = (key.astype(np.float64) + 0.0).view(np.int64)
        out ^= (out >> 63) & _LAST
    elif key.dtype.kind == "f":
        floor = np.floor(np.nan_to_num(key, nan=0.0, posinf=np.inf, neginf=-np.inf))
        inside = np.abs(floor) < 2.0**63
        out = np.where(inside, floor, 0).astype(np.int64)
        out[~inside] = np.where(floor[~inside] > 0, _LAST, -_LAST - 1)
    elif key.dtype == np.uint64:
        out = np.minimum(key, np.uint64(_LAST)).astype(np.int64)
    else:
        out = key.astype(np.int64, copy=False)
    if descending:
        out = ~out
    if missing is not None and missing.any():
        out = np.where(missing, _LAST, out)
    return out


def first_cuts(
    held: list[ArrayDict], lead: Lead, budget: MemoryBudget, size: int | None
) -> Cuts | None:
    """The ranges to sort the rows in of which ``held`` are the first batches,
    ``size`` bytes in all if that is known."""
    if not all(_storable(arr, False) for arr in held[0].values()):
        return None
    key, descending = lead
    n = _RANGES
    if size is not None:
        n = min(2 * size // max(_together(budget), 1) + 2, n)
    return Cuts.of([key(batch) for batch in held], descending, n)


def _together(budget: MemoryBudget) -> int:
    """The bytes of ranges that are sorted together, when each has fewer."""
    share = budget.share(_WORK_SHARE) // (_WORK_FACTOR * (thread_count() + 1))
    return min(max(share, _SMALL_RANGE), _SORT_BYTES)


def sorted_ranges(
    batches: Iterable[ArrayDict],
    cuts: Cuts,
    lead: Lead,
    order: Callable[[ArrayDict], np.ndarray],
    budget: MemoryBudget,
    schema: Schema | None,
    by_itself: Callable[[Iterator[ArrayDict], int | None], Iterator[ArrayDict]],
) -> Iterator[ArrayDict]:
    """``batches`` sorted by ``order``. ``by_itself`` sorts the batches of a
    range too large to sort in memory, given its size when it may be cut
    again."""
    from pandas.lazy.physical.sort_stream import _take

    key, _ = lead
    split = RangeParts(lambda batch: cuts(key(batch)), cuts.n_ranges, budget)
    parts = split.parts

    def sort(lo: int, hi: int) -> ArrayDict:
        rows = concat_batches([parts.read_parts(lo, hi)], schema)
        for i in range(lo, hi):
            parts.remove(i)
        return _take(rows, order(rows))

    try:
        for batch in batches:
            split.add(batch)
        split.placing.finish()
        whole = sum(parts.sizes)
        limit = budget.share(_WORK_SHARE)
        most = max(limit // _WORK_FACTOR, _SMALL_RANGE)
        together = _together(budget)
        tasks: list[tuple[int, Callable[[], ArrayDict]]] = []
        lo = 0
        while lo < parts.n_parts:
            size = parts.sizes[lo]
            hi = lo + 1
            if size > most:
                yield from bounded_map(tasks, limit)
                tasks = []
                rows = parts.batches(lo, _REREAD_ROWS)
                again = size < whole * _ONE_RANGE
                yield from by_itself(rows, size if again else None)
                parts.remove(lo)
                lo = hi
                continue
            while hi < parts.n_parts and size + parts.sizes[hi] <= together:
                size += parts.sizes[hi]
                hi += 1
            if size:
                tasks.append((size * _WORK_FACTOR, functools.partial(sort, lo, hi)))
            lo = hi
        yield from bounded_map(tasks, limit)
    finally:
        split.remove()
