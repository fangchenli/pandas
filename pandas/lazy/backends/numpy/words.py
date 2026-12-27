"""Several columns of whole numbers as one: one sort, one table, for all of them.

The kernels are in ``pandas/_libs/lazy_words.pyx``."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from pandas._libs import lazy_words

from pandas.lazy.backends.numpy.distinct import first_rows
from pandas.lazy.backends.numpy.slices import nonzero_rows
from pandas.lazy.threads import (
    in_parts,
    in_slices,
    on_threads,
)

if TYPE_CHECKING:
    from collections.abc import Sequence


def in_one_word(
    keys: Sequence[np.ndarray],
    most_bits: int = 63,
    descending: Sequence[bool] | None = None,
    ranges: Sequence[tuple[int, int]] | None = None,
) -> np.ndarray | None:
    """Columns of whole numbers as one uint64 column of at most ``most_bits`` bits,
    equal where all keys are and in the wanted order, missing ones last. None if it has
    not enough bits, or if a key has other values. ``ranges``: what the keys lie in, if
    that is known (all are whole numbers then)."""
    n = len(keys[0])
    if not n:
        return None
    down = [False] * len(keys) if descending is None else descending
    parts = []
    bits = 0
    for i, (key, desc) in enumerate(zip(keys, down, strict=True)):
        found = whole_range(key) if ranges is None else ranges[i]
        if found is None:
            return None
        low, high = found
        if low == high and key.dtype.kind != "f":
            continue
        # (one number more, for the missing)
        width = (high - low + 1).bit_length()
        parts.append((_plain(key), width, low, high, desc))
        bits += width
        if bits > most_bits:
            return None
    words = np.empty(n, dtype=np.uint64)

    def fill(lo: int, hi: int) -> None:
        words[lo:hi] = 0
        for values, width, low, high, desc in parts:
            lazy_words.append(values, words, lo, hi, width, low, high, desc)

    in_slices(n, fill)
    return words


def shared_words(
    left: Sequence[object], right: Sequence[object]
) -> tuple[np.ndarray, np.ndarray] | None:
    """The key columns of two tables as one int64 column each, equal where all keys
    are, missing ones too. None as for ``in_one_word``."""
    firsts, seconds, ranges = [], [], []
    for a, b in zip(left, right, strict=True):
        if not isinstance(a, np.ndarray) or not isinstance(b, np.ndarray):
            return None
        if (a.dtype == bool) != (b.dtype == bool):
            return None
        of_a = whole_range(a)
        of_b = None if of_a is None else whole_range(b)
        if of_a is None or of_b is None:
            return None
        firsts.append(a)
        seconds.append(b)
        ranges.append((min(of_a[0], of_b[0]), max(of_a[1], of_b[1])))
    one = in_one_word(firsts, ranges=ranges)
    two = None if one is None else in_one_word(seconds, ranges=ranges)
    if one is None or two is None:
        return None
    return one.view(np.int64), two.view(np.int64)


def _plain(key: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(key.view(np.uint8) if key.dtype == bool else key)


def _ends(key: np.ndarray) -> tuple[int, int] | None:
    values = _plain(key)
    found = in_parts(
        len(key), lambda lo, hi: lazy_words.ends(values, lo, hi), _MIN_ROWS
    )
    ends = [part for part in found if part is not None]
    if len(ends) < len(found):
        return None
    return min(low for low, _ in ends), max(high for _, high in ends)


# Rows from which a column is looked through on several threads
_MIN_ROWS = 200_000


def int_range(key: np.ndarray) -> tuple[int, int]:
    """The smallest and largest of a column of integers or booleans with rows."""
    if key.dtype == np.uint64:
        return int(key.min()), int(key.max())
    ends = _ends(key)
    assert ends is not None
    return ends


def whole_range(key: np.ndarray) -> tuple[int, int] | None:
    """``int_range`` of a column of whole numbers below 2 ** 53, also held as floats
    with gaps; None for others."""
    if not len(key) or not (
        key.dtype == bool
        or (key.dtype.kind in "iu" and key.dtype != np.uint64)
        or key.dtype == np.float64
    ):
        return None
    ends = _ends(key)
    # (also if all are missing)
    if ends is None or not -(2**53) < ends[0] <= ends[1] < 2**53:
        return None
    return ends


# Rows of a part of ``first_of_words``: its table then stays in the processor's cache
_PART_ROWS = 1 << 14
_MOST_PART_BITS = 10


def first_of_words(words: np.ndarray) -> np.ndarray:
    """The first row of each distinct word below 2 ** 63, ascending."""
    n = len(words)
    if n > np.iinfo(np.uint32).max:
        return first_rows([words.view(np.int64)])
    part_bits = min(max((n // _PART_ROWS).bit_length(), 1), _MOST_PART_BITS)

    def count(lo: int, hi: int) -> tuple[int, int, np.ndarray]:
        counts = np.zeros(1 << part_bits, dtype=np.int64)
        lazy_words.count_parts(words, lo, hi, part_bits, counts)
        return lo, hi, counts

    pieces = in_parts(n, count, _MIN_ROWS)
    counts = np.array([piece[2] for piece in pieces])
    starts = np.concatenate([[0], np.cumsum(counts.sum(axis=0))])
    # (the rows of a part one piece after another: they stay in order)
    places = np.ascontiguousarray(starts[:-1] + np.cumsum(counts, axis=0) - counts)
    by_part = np.empty(n, dtype=np.uint64)
    rows = np.empty(n, dtype=np.uint32)

    def move(piece: int) -> None:
        lo, hi, _ = pieces[piece]
        lazy_words.to_parts(words, lo, hi, part_bits, places[piece], by_part, rows)

    on_threads(move, range(len(pieces)))
    first = np.zeros(n, dtype=np.uint8)
    in_parts(
        1 << part_bits,
        lambda lo, hi: lazy_words.mark_first(by_part, rows, starts, lo, hi, first),
        max((_MIN_ROWS << part_bits) // max(n, 1), 1),
    )
    return nonzero_rows(first.view(bool))
