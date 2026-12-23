"""Distinct values of NumPy arrays.

NumPy 2.5's ``np.unique`` hashes integer arrays and is 10-25x slower than a
sort there (65,536 random int64: 12 ms against 0.6 ms; floats still sort, at
0.6 ms). Code that only needs the distinct values of integers goes through
``sorted_distinct``.
"""

from __future__ import annotations

import numpy as np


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
