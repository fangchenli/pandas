"""
The rows of a table whose key another table has, by a hash table of the keys.

A hash table of millions of keys is far larger than the caches of a core, so that most
lookups wait for the memory. Before it is made, each key of the shorter table sets a few
bits of a small table (a Bloom filter). Rows of the longer one whose bits are not all
set have no match, and often that is most of them.
"""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    TypeAlias,
)

import numpy as np

from pandas._libs.lazy_morsel import (
    StoredKeys,
    probe_unique,
)
from pandas._libs.lazy_rows import (
    rows_with_bits,
    set_key_bits,
)

from pandas.lazy import (
    engine_entry,
    threads,
)
from pandas.lazy.backends.join_keys import (
    is_number_key,
    stored_words,
)
from pandas.lazy.backends.numpy.slices import joined
from pandas.lazy.threads import in_parts

if TYPE_CHECKING:
    from pandas.lazy.backends.types import ArrayLike

# One int64 for each row, there or made as the rows are read
_Keys: TypeAlias = "np.ndarray | StoredKeys"

# Bits for each key: about one row in a hundred without a match has all of its bits set
_BITS_PER_KEY = 16
# Tables of keys that are worth it
_BITS_MIN_ROWS = 100_000
# How many times the rows of the other table make a table long (``rows_for_few``)
_MANY_TIMES = 8
# Rows looked up by several threads, from so many on
_ON_THREADS_MIN_ROWS = 100_000


def rows_among_several(
    left: list[ArrayLike],
    right: list[ArrayLike],
    semi: bool,
    may_keep_more: bool = False,
) -> np.ndarray | None:
    """``rows_among`` for several columns of numbers, also of floats; None for columns
    of other types, or numbers that do not fit one int64 for each row."""
    if not all(map(is_number_key, [*left, *right])):
        return None
    words = stored_words(right, left, {})
    if words is None:
        return None
    return rows_among(words[1], words[0], semi, may_keep_more)


def rows_among(
    left: _Keys, right: _Keys, semi: bool, may_keep_more: bool = False
) -> np.ndarray:
    """The rows of ``left`` whose key is among those of ``right``, or without ``semi``
    those whose key is not. Keys may repeat, and be any int64. All rows if most have a
    match, and those without one do not matter (``may_keep_more``)."""
    n = len(left)
    rows = None
    if _BITS_MIN_ROWS <= len(right) <= n:
        bits = _bits_of(_all(right))
        if may_keep_more and _most_have(left, bits):
            return np.arange(n, dtype=np.intp)
        rows, left = _with_bits_of(left, bits)
    if len(right) >= max(_BITS_MIN_ROWS, 2 * len(left)):
        # (the few rows that are left, or were there to begin with)
        left = _all(left)
        _, right = _with_bits_of(right, _bits_of(left))
    found = _found(left, _all(right))
    if rows is not None:
        found = rows.take(found)
    if semi:
        return found
    alone = np.ones(n, dtype=bool)
    alone[found] = False
    return np.flatnonzero(alone)


def rows_for_few(
    few: list[ArrayLike], many: list[ArrayLike]
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """For a join on several columns of numbers of a short table and a much longer one:
    its keys, those of the other table that may be among them, and the rows of these.
    None for other tables."""
    if len(many[0]) < max(_BITS_MIN_ROWS, _MANY_TIMES * len(few[0])):
        return None
    if not all(map(is_number_key, [*few, *many])):
        return None
    words = stored_words(few, many, {})
    if words is None:
        return None
    keys = _all(words[0])
    rows, others = _with_bits_of(words[1], _bits_of(keys))
    return keys, others, rows


def _part(keys: _Keys, lo: int, hi: int) -> np.ndarray:
    if isinstance(keys, np.ndarray):
        return np.ascontiguousarray(keys[lo:hi], dtype=np.int64)
    out = np.empty(hi - lo, dtype=np.int64)
    keys.load(None, lo, hi - lo, out)
    return out


def _all(keys: _Keys) -> np.ndarray:
    if isinstance(keys, np.ndarray):
        return np.ascontiguousarray(keys, dtype=np.int64)
    out = np.empty(len(keys), dtype=np.int64)
    in_parts(
        len(out),
        lambda lo, hi: keys.load(None, lo, hi - lo, out[lo:hi]),
        _ON_THREADS_MIN_ROWS,
    )
    return out


def _as_words(keys: np.ndarray) -> np.ndarray:
    return keys.view(np.uint64).reshape(-1, 1)


def _bits_of(keys: np.ndarray) -> np.ndarray:
    bits = np.zeros(max(len(keys) * _BITS_PER_KEY // 64, 64), dtype=np.uint64)
    words = _as_words(keys)

    def mark(lo: int, hi: int) -> None:
        unread = np.empty(threads.SLICE_ROWS, dtype=np.int64)
        for at in range(lo, hi, threads.SLICE_ROWS):
            set_key_bits(words[at : min(at + threads.SLICE_ROWS, hi)], bits, unread)

    in_parts(len(keys), mark, _ON_THREADS_MIN_ROWS)
    return bits


def _with_bits_of(keys: _Keys, bits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The rows of ``keys`` that may be among those with ``bits``, and their keys."""

    def part(lo: int, hi: int) -> tuple[np.ndarray, np.ndarray]:
        found = np.empty(threads.SLICE_ROWS, dtype=np.int64)
        rows, there = [found[:0]], [_part(keys, 0, 0)]
        for at in range(lo, hi, threads.SLICE_ROWS):
            some = _part(keys, at, min(at + threads.SLICE_ROWS, hi))
            kept = found[: rows_with_bits(_as_words(some), bits, found)]
            rows.append(kept + at)
            there.append(some.take(kept))
        return joined(rows), joined(there)

    parts = in_parts(len(keys), part, _ON_THREADS_MIN_ROWS)
    return joined([rows for rows, _ in parts]), joined([there for _, there in parts])


def _most_have(keys: _Keys, bits: np.ndarray) -> bool:
    """Whether more than half of the rows, by a sample, have their bits set."""
    n = len(keys)
    starts = np.linspace(0, max(n - 64, 0), 64).astype(np.int64).tolist()
    some = joined([_part(keys, lo, min(lo + 64, n)) for lo in starts])
    found = np.empty(len(some), dtype=np.int64)
    return rows_with_bits(_as_words(some), bits, found) * 2 > len(some)


def _found(left: _Keys, right: np.ndarray) -> np.ndarray:
    """The rows of ``left`` whose key is in ``right``."""
    if not len(left) or not len(right):
        return np.empty(0, dtype=np.intp)
    # (a repeated key has one slot, like the others)
    slots = engine_entry.hash_build(right)[0]

    def part(lo: int, hi: int) -> np.ndarray:
        out = []
        rows, *unread = np.empty((3, threads.SLICE_ROWS), dtype=np.intp)
        for at in range(lo, hi, threads.SLICE_ROWS):
            some = _part(left, at, min(at + threads.SLICE_ROWS, hi))
            n = probe_unique(some, None, 0, len(some), slots, rows, *unread)
            out.append(rows[:n] + at)
        return joined(out)

    return joined(in_parts(len(left), part, _ON_THREADS_MIN_ROWS))
