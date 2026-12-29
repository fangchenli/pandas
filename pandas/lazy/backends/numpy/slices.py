"""Long columns computed a slice at a time, on several threads. A slice's intermediate
results stay in the processor's cache."""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from pandas._libs.lazy_filter import choose

from pandas.lazy import threads
from pandas.lazy.backends.times import times_as
from pandas.lazy.threads import (
    in_parts,
    in_slices,
    slice_rows,
)

if TYPE_CHECKING:
    from collections.abc import Callable


def by_slices(
    n: int, dtype: np.dtype | type, values: Callable[[int, int], Any]
) -> np.ndarray:
    """A column of ``n`` rows, those of a slice from ``values(lo, hi)``."""
    out = np.empty(n, dtype=dtype)

    def fill(lo: int, hi: int) -> None:
        out[lo:hi] = values(lo, hi)

    in_slices(n, fill)
    return out


def row_numbers(n: int) -> np.ndarray:
    return by_slices(n, np.int64, np.arange)


def any_row(n: int, test: Callable[[int, int], np.ndarray]) -> bool:
    """Whether ``test(lo, hi)`` has a true row for some slice of ``n`` rows."""

    def part(lo: int, hi: int) -> bool:
        step = slice_rows()
        return any(
            bool(test(at, min(at + step, hi)).any()) for at in range(lo, hi, step)
        )

    return any(in_parts(n, part, threads.SLICED_MIN_ROWS))


def min_max(values: np.ndarray) -> tuple[int, int]:
    """The smallest and the largest of integers or booleans, at least one."""
    step = slice_rows()
    if len(values) <= step:
        return int(values.min()), int(values.max())

    def ends(lo: int, hi: int) -> tuple[int, int]:
        # (both of a slice while the processor's cache has it)
        slices = [values[a : min(a + step, hi)] for a in range(lo, hi, step)]
        found = [(some.min(), some.max()) for some in slices]
        return int(min(low for low, _ in found)), int(max(high for _, high in found))

    parts = in_parts(len(values), ends, threads.SLICED_MIN_ROWS)
    return min(low for low, _ in parts), max(high for _, high in parts)


def are_rows_of(rows: np.ndarray, n: int) -> bool:
    """Whether all ``rows`` (integers) are among ``n`` rows, from 0."""
    if not len(rows):
        return True
    low, high = min_max(rows)
    return low >= 0 and high < n


def any_missing(codes: np.ndarray) -> bool:
    """Whether one of the ``codes`` is below 0."""
    return any_row(len(codes), lambda lo, hi: codes[lo:hi] < 0)


def as_int64(values: np.ndarray, less: int = 0) -> np.ndarray:
    """Whole numbers ``less`` that one, as int64 in memory of their own if any of them
    changes."""
    if values.dtype == np.int64 and not less:
        return values
    return by_slices(
        len(values),
        np.int64,
        lambda lo, hi: values[lo:hi].astype(np.int64, copy=False) - less,
    )


def taken(table: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """``table[codes]``, for a table that the processor's cache holds."""
    return by_slices(len(codes), table.dtype, lambda lo, hi: table[codes[lo:hi]])


def put(out: np.ndarray, places: np.ndarray, values: np.ndarray) -> None:
    """``out[places] = values``, each place once."""

    def part(lo: int, hi: int) -> None:
        out[places[lo:hi]] = values[lo:hi]

    in_slices(len(places), part)


def joined(parts: list[np.ndarray]) -> np.ndarray:
    """``np.concatenate`` of columns of one type, or of numbers."""
    if len(parts) == 1:
        return parts[0]
    dtype = parts[0].dtype
    if any(part.dtype != dtype for part in parts):
        if any(part.dtype.kind not in "iuf" for part in parts):
            return np.concatenate(parts)
        dtype = np.result_type(*(part.dtype for part in parts))
    lengths = np.array([len(part) for part in parts])
    ends = np.cumsum(lengths)
    begins, n = ends - lengths, int(ends[-1])
    out = np.empty(n, dtype=dtype)

    def fill(lo: int, hi: int) -> None:
        first = int(np.searchsorted(ends, lo, side="right"))
        for i in range(first, len(parts)):
            begin = int(begins[i])
            if begin >= hi:
                break
            a, b = max(lo, begin), min(hi, int(ends[i]))
            out[a:b] = parts[i][a - begin : b - begin]

    in_parts(n, fill, threads.SLICED_MIN_ROWS)
    return out


def where(condition: np.ndarray, value: Any, other: Any) -> np.ndarray:
    """``np.where`` of a column's condition."""
    kinds = "iufmMb"
    if (
        condition.ndim != 1
        or condition.dtype != bool
        or any(
            np.ndim(v) > 1
            or (np.ndim(v) == 1 and len(v) != len(condition))
            or np.asarray(v).dtype.kind not in kinds
            for v in (value, other)
        )
    ):
        return np.where(condition, value, other)

    def rows(values: Any, lo: int, hi: int) -> Any:
        return values[lo:hi] if np.ndim(values) else values

    # (the type that NumPy gives them)
    like = np.where(condition[:0], rows(value, 0, 0), rows(other, 0, 0)).dtype
    if like.kind in "mM":
        value, other = (times_as(np.asarray(v), like) for v in (value, other))
    chosen = _chosen(condition, value, other, like)
    if chosen is not None:
        return chosen
    return by_slices(
        len(condition),
        like,
        lambda lo, hi: np.where(
            condition[lo:hi], rows(value, lo, hi), rows(other, lo, hi)
        ),
    )


def _chosen(
    condition: np.ndarray, value: object, other: object, like: np.dtype
) -> np.ndarray | None:
    """``where`` for a result ``like`` of eight bytes; None for other types, or a
    column that has to be converted or does not lie in one piece."""
    if like.itemsize != 8:
        return None
    sides: list[np.ndarray] = []
    for side in (value, other):
        if not isinstance(side, np.ndarray) or not side.ndim:
            column = np.full(1, side, dtype=like)
        elif side.dtype != like or not side.flags.c_contiguous:
            return None
        else:
            column = side
        sides.append(column.view(np.int64))
    if not condition.flags.c_contiguous:
        return None
    rows = condition.view(np.uint8)
    out = np.empty(len(rows), dtype=like)

    def fill(lo: int, hi: int) -> None:
        one, two = (side[lo:hi] if len(side) > 1 else side for side in sides)
        choose(rows[lo:hi], one, two, out[lo:hi].view(np.int64))

    in_parts(len(rows), fill, threads.SLICED_MIN_ROWS)
    return out


def mixed_radix(terms: list[tuple[np.ndarray, int]], n: int) -> tuple[np.ndarray, bool]:
    """The codes of several keys, each with how many it has, as one number for each
    row, -1 where one of them is below 0; and whether there is such a row."""
    comp = np.empty(n, dtype=np.int64)
    missing = []

    def fill(lo: int, hi: int) -> None:
        part = comp[lo:hi]
        part[:] = terms[0][0][lo:hi]
        null = part < 0
        for codes, k in terms[1:]:
            here = codes[lo:hi]
            part *= k
            part += here
            if codes.dtype.kind == "i":
                null |= here < 0
        if null.any():
            part[null] = -1
            missing.append(lo)

    in_slices(n, fill)
    return comp, bool(missing)


# (NumPy's branches on each row: 1.0 ms for a mixed mask of 512K rows that
# the kernel writes in 0.3)
_KERNEL_NONZERO_MIN_ROWS = 10_000
_PARALLEL_NONZERO_MIN_ROWS = 2_000_000
# With fewer rows kept, one thread is as fast: the kernel passes over 64 dropped
# rows at once.
_PARALLEL_NONZERO_MIN_KEPT = 100_000


def nonzero_rows(mask: np.ndarray) -> np.ndarray:
    """``np.flatnonzero`` of a boolean mask, by row slices on the
    elementwise pool for large masks (3.5 ms serial at 6M rows)."""

    n = len(mask)
    if (
        n < _KERNEL_NONZERO_MIN_ROWS
        or mask.dtype != np.bool_
        or mask.ndim != 1
        or not mask.flags.c_contiguous
    ):
        return np.flatnonzero(mask)

    from pandas._libs.lazy_fused_agg import mask_rows

    kept = int(np.count_nonzero(mask))
    if (
        n < _PARALLEL_NONZERO_MIN_ROWS
        or kept < _PARALLEL_NONZERO_MIN_KEPT
        or threads.on_elementwise_thread()
    ):
        rows = np.empty(kept, dtype=np.intp)
        mask_rows(mask.view(np.uint8), 0, n, rows, 0)
        return rows

    pool = threads.elementwise_pool()
    step = -(-n // threads.threads_for(n, _PARALLEL_NONZERO_MIN_ROWS))
    starts = range(0, n, step)
    counts = list(
        pool.map(lambda lo: int(np.count_nonzero(mask[lo : lo + step])), starts)
    )
    ats = np.concatenate(([0], np.cumsum(counts)))
    out = np.empty(int(ats[-1]), dtype=np.intp)
    bytes_ = mask.view(np.uint8)
    # each slice writes its rows straight into its share of the output
    list(
        pool.map(
            lambda j: mask_rows(
                bytes_, starts[j], min(starts[j] + step, n), out, int(ats[j])
            ),
            range(len(starts)),
        )
    )
    return out
