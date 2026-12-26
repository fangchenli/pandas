"""
A distinct of rows that hardly repeat, by reading its input twice
(lazy_dev/docs/LARGER_THAN_MEMORY.md).

The rows that count are nearly all of them, so putting them on disk by key, and
once more to have them in order again, moves the whole table to find a few rows
that go. Instead the first pass finds the keys that may come more than once, by a
few bits of memory for each row (``lazy_rows.set_key_bits``); they are far fewer.
The second pass lets every row through whose key is not one of them, and of the
others the first of each key, in the order of the input, by a table of the keys
that came. Keys are told apart as in physical/seen_keys.py, exactly.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import numpy as np

from pandas._libs.lazy_rows import (
    rows_with_bits,
    set_key_bits,
)

from pandas.lazy.backends.budget import arrays_nbytes
from pandas.lazy.backends.types import n_rows
from pandas.lazy.physical.batching import with_first
from pandas.lazy.physical.gather import take_all_columns
from pandas.lazy.physical.partitions import (
    STATE_SHARE,
    bounded_map,
)
from pandas.lazy.physical.seen_keys import (
    KeyTable,
    key_words,
    pack_plan,
    packed,
    without_key,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )

    from pandas.lazy.backends.budget import MemoryBudget
    from pandas.lazy.backends.types import ArrayDict
    from pandas.lazy.physical.base import Again
    from pandas.lazy.physical.seen_keys import PackedColumn

# The bits for each row in the first pass, where the memory allows, and the
# fewest: with fewer, too many rows look like repeats
_BITS = 16
_FEWEST_BITS = 6
# ... and for the keys found, in the second pass: there are far fewer
_FOUND_BITS = 2
# The batches worked on take this share of the budget in each of two steps
_WORK_SHARE = 0.15


class _TooManyRepeat(Exception):
    """More keys may repeat than there is memory for."""


class Memory:
    """What a distinct holds of the budget."""

    def __init__(self, budget: MemoryBudget | None) -> None:
        self.budget = budget
        self.held = 0

    def fits(self, size: int) -> bool:
        budget = self.budget
        return budget is None or budget.used + size <= budget.share(STATE_SHARE)

    def take(self, size: int) -> bool:
        if self.budget is not None and not (
            self.fits(size) and self.budget.reserve(size)
        ):
            return False
        self.held += size
        return True

    def give(self, size: int | None = None) -> None:
        """Give back ``size`` bytes, or all."""
        size = self.held if size is None else size
        if self.budget is not None:
            self.budget.release(size)
        self.held -= size

    def work_limit(self) -> int | None:
        """What the batches worked on may take."""
        return None if self.budget is None else self.budget.share(_WORK_SHARE)


def distinct_in_two_passes(
    first: ArrayDict,
    repeats: float,
    rest: Iterator[ArrayDict],
    again: Again,
    keys: list[str],
    budget: MemoryBudget | None,
) -> Iterator[ArrayDict] | None:
    """The first row of each value of ``keys``, of the batches ``first`` (a share
    ``repeats`` of whose rows repeat others) and ``rest``, in their order; None
    when that cannot be done so, and ``again`` has to be read from its start.

    The first pass is done when this returns."""
    columns = pack_plan(first, keys)
    if columns is None:
        return None
    memory = Memory(budget)
    words = key_words(columns)
    # Of twice the rows twice the share repeats, if the keys come at random
    share = min(repeats * again.rows / max(n_rows(first), 1), 1)
    if not memory.fits(KeyTable.size_for(int(share * again.rows), words)):
        return None
    try:
        bits = _bits(again.rows, memory)
        if bits is None:
            return None
        repeated, n_keys = _repeated(first, rest, columns, bits, memory)
        memory.give(bits.nbytes)
        del bits
        if not memory.take(KeyTable.size_for(n_keys, words)):
            raise _TooManyRepeat
    except _TooManyRepeat:
        memory.give()
        return None
    except BaseException:
        memory.give()
        raise
    batches = _first_rows(again.batches(), columns, repeated, n_keys, memory)
    next(batches)  # so that closing it gives the memory back, read or not
    return batches


def _bits(rows: int, memory: Memory) -> np.ndarray | None:
    """Memory for the bits of ``rows`` rows; None when there is too little."""
    for each in range(_BITS, _FEWEST_BITS - 1, -2):
        words = max(rows * each // 64, 64)
        if words < 1 << 32 and memory.take(8 * words):
            return np.zeros(words, dtype=np.uint64)
    return None


def _repeated(
    first: ArrayDict,
    rest: Iterator[ArrayDict],
    columns: list[PackedColumn],
    bits: np.ndarray,
    memory: Memory,
) -> tuple[np.ndarray, int]:
    """The bits of every key that comes more than once, and of a few others;
    about how many keys have them, at most."""
    found = np.zeros(max(len(bits) * _FOUND_BITS // _BITS, 64), dtype=np.uint64)
    if not memory.take(found.nbytes):
        raise _TooManyRepeat

    def mark(arrays: ArrayDict) -> int:
        keys = packed(arrays, columns)
        if without_key(keys).any():  # (it could not be told from others)
            raise _TooManyRepeat
        rows = np.empty(len(keys), dtype=np.int64)
        keys = keys.take(rows[: set_key_bits(keys, bits, rows)], axis=0)
        set_key_bits(keys, found, rows)
        return len(keys)

    total, words = 0, key_words(columns)
    for n in _side_by_side(with_first(first, rest), mark, memory):
        total += n
        # (the bits held now are given back before the table is made)
        if not memory.fits(KeyTable.size_for(total, words) - bits.nbytes):
            raise _TooManyRepeat
    return found, total


def _first_rows(
    batches: Iterator[ArrayDict],
    columns: list[PackedColumn],
    repeated: np.ndarray,
    n_keys: int,
    memory: Memory,
) -> Iterator[ArrayDict]:
    """The rows of ``batches`` whose key has not its bits in ``repeated``, and
    the first row of each of the other keys; before them an empty batch, by which
    it has the ``memory`` to give back."""
    came = KeyTable(n_keys, key_words(columns))

    def look_up(arrays: ArrayDict) -> tuple[ArrayDict, np.ndarray, np.ndarray]:
        keys = packed(arrays, columns)
        rows = np.empty(len(keys), dtype=np.int64)
        rows = rows[: rows_with_bits(keys, repeated, rows)]
        return arrays, rows, keys.take(rows, axis=0)

    def chosen() -> Iterator[tuple[int, Callable[[], ArrayDict]]]:
        nonlocal came
        for arrays, rows, keys in _side_by_side(batches, look_up, memory):
            # in the order of the batches
            new = np.zeros(len(rows), dtype=np.uint8)
            while not came.enter(keys, new):
                # (more keys than expected look like repeats)
                came = came.larger()
            goes = rows[new == 0]
            yield 2 * arrays_nbytes(arrays), functools.partial(_without, arrays, goes)

    try:
        yield {}
        for piece in bounded_map(chosen(), memory.work_limit()):
            if n_rows(piece):
                yield piece
    finally:
        memory.give()


def _without(arrays: ArrayDict, goes: np.ndarray) -> ArrayDict:
    """``arrays`` without the rows ``goes``."""
    if not len(goes):
        return arrays
    stays = np.ones(n_rows(arrays), dtype=bool)
    stays[goes] = False
    return dict(take_all_columns(arrays, np.flatnonzero(stays), late=False))


def _side_by_side[T](
    batches: Iterator[ArrayDict], work: Callable[[ArrayDict], T], memory: Memory
) -> Iterator[T]:
    return bounded_map(
        (
            (2 * arrays_nbytes(batch), functools.partial(work, batch))
            for batch in batches
            if n_rows(batch)
        ),
        memory.work_limit(),
    )
