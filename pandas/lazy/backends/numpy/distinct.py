"""Distinct values of NumPy arrays.

NumPy 2.5's ``np.unique`` hashes integer arrays and is 10-25x slower than a
sort there (65,536 random int64: 12 ms against 0.6 ms; floats still sort, at
0.6 ms). Code that only needs the distinct values of integers goes through
``sorted_distinct``.

``first_rows`` finds the first row of each distinct combination of columns
that are given as 64-bit integers, in a hash table a thread.
"""

from __future__ import annotations

from functools import partial

import numpy as np

from pandas.lazy.backends.numpy import slices
from pandas.lazy.backends.numpy.join import by_slices
from pandas.lazy.backends.numpy.slices import nonzero_rows
from pandas.lazy.threads import (
    on_engine_thread,
    shared_pool,
    threads_for,
)

_PARALLEL_MIN_ROWS = 1 << 18


def sorted_distinct(arr: np.ndarray) -> np.ndarray:
    """``np.unique(arr)`` of a 1-D array: the distinct values, sorted.

    Integers and booleans are sorted and compared with their neighbours;
    other kinds (NaN is one value to ``np.unique``) go to ``np.unique``.
    """
    if arr.dtype.kind not in "iub" or arr.ndim != 1:
        return np.unique(arr)
    ordered = np.sort(arr)
    if len(ordered) < 2:
        return ordered
    keep = np.empty(len(ordered), dtype=bool)
    keep[0] = True
    np.not_equal(ordered[1:], ordered[:-1], out=keep[1:])
    return ordered[keep]


def distinct_count(arr: np.ndarray) -> int:
    """``len(np.unique(arr))`` of a 1-D array."""
    return len(sorted_distinct(arr))


def _one_zero(arr: np.ndarray) -> np.ndarray:
    """``arr`` as float64 with one kind of zero and one of NaN."""
    values = arr.astype(np.float64, copy=False) + 0.0
    nan = np.isnan(values)
    if nan.any():
        values[nan] = np.nan
    return values


def equality_values(arr: np.ndarray) -> np.ndarray | None:
    """An int64 for each value of ``arr``, the same for two values where
    they are one to ``np.unique`` (-0.0 and 0.0, every NaN, every NaT); None
    for a type that has none."""
    kind = arr.dtype.kind
    if kind in "mM" or arr.dtype == np.uint64:
        out = arr.view(np.int64)
    elif kind in "iub":
        out = arr.astype(np.int64, copy=False)
    elif kind == "f" and arr.dtype.itemsize <= 8:
        out = slices.by_slices(
            len(arr), np.float64, lambda lo, hi: _one_zero(arr[lo:hi])
        )
        out = out.view(np.int64)
    else:
        return None
    return np.ascontiguousarray(out)


def first_rows(columns: list[np.ndarray]) -> np.ndarray:
    """The first row of each distinct combination of the int64 ``columns``,
    ascending."""
    from pandas._libs.lazy_rows import (
        hash_column,
        mark_first_rows,
    )

    n = len(columns[0])
    hashes = np.zeros(n, dtype=np.uint64)
    for column in columns:
        by_slices(n, partial(hash_column, column, hashes))
    first = np.zeros(n, dtype=np.uint8)
    n_tasks = 1
    if not on_engine_thread():
        n_tasks = threads_for(n, _PARALLEL_MIN_ROWS)
    list(
        shared_pool("lazy-distinct", takes_turns=True).map(
            lambda part: mark_first_rows(columns, hashes, part, n_tasks, first),
            range(n_tasks),
        )
    )
    return nonzero_rows(first.view(bool))
