"""
The order of a long text column, eight bytes at a time.

Arrow sorts rows by comparing their texts on one thread. Here the first eight bytes of
each text, read as a number, are sorted by radix on several threads; the rows that tie
are sorted by the next eight, and so on. A column of few different texts is sorted by
their ranks.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas.lazy.backends.arrow.chunks import (
    _offsets,
    one_chunk,
)
from pandas.lazy.backends.ledger import copied_to_numpy
from pandas.lazy.backends.numpy.sort import stable_argsort
from pandas.lazy.backends.types import is_text_type
from pandas.lazy.threads import (
    elementwise_pool,
    on_engine_thread,
    thread_count,
)

if TYPE_CHECKING:
    from pandas.lazy.backends.types import PyArrowArray

TEXT_SORT_MIN_ROWS = 50_000
# texts that are the same for longer than this are left to Arrow
_MOST_WORDS = 16


def text_order(arr: PyArrowArray, descending: bool) -> np.ndarray | None:
    """The rows in the order of their texts, those with one text in their order, the
    missing ones last. None if ``arr`` is short or not text."""
    found = _ordered(arr, descending)
    return None if found is None else found[0]


def text_ranks(arr: PyArrowArray, descending: bool) -> np.ndarray | None:
    """A number for each row, in the order of the texts; missing ones have the
    largest. None as for ``text_order``."""
    found = _ordered(arr, descending)
    if found is None:
        return None
    order, is_new = found
    ranks = np.empty(len(order), dtype=np.int64)
    ranks[order] = np.cumsum(is_new)
    return ranks


def _ordered(
    arr: PyArrowArray, descending: bool
) -> tuple[np.ndarray, np.ndarray] | None:
    """The order, and whether a row in it has another text than the one before."""
    if len(arr) < TEXT_SORT_MIN_ROWS or not is_text_type(arr.type):
        return None
    texts = one_chunk(arr)
    if _has_few_texts(texts):
        return _ordered_by_rank(texts, descending)
    rows = np.empty(0, dtype=np.int64)
    if texts.null_count:
        rows = np.flatnonzero(copied_to_numpy(texts.is_valid(), "mask"))
    words = _Words(texts, descending)
    found = _ordered_by_words(words, rows, len(rows) if texts.null_count else len(arr))
    if found is None or not texts.null_count:
        return found
    order, is_new = found
    missing = np.flatnonzero(copied_to_numpy(texts.is_null(), "mask"))
    ends = np.zeros(len(missing), dtype=bool)
    ends[0] = True
    return np.concatenate([order, missing]), np.concatenate([is_new, ends])


def _has_few_texts(texts: pa.Array) -> bool:
    some = texts.take(pa.array(np.arange(0, len(texts), max(1, len(texts) // 2_000))))
    return len(some.unique()) < len(some) // 2


def _ordered_by_rank(
    texts: pa.Array, descending: bool
) -> tuple[np.ndarray, np.ndarray]:
    encoded = texts.dictionary_encode()
    order = "descending" if descending else "ascending"
    ranks = pc.rank(encoded.dictionary, sort_keys=order, tiebreaker="dense")
    count = len(encoded.dictionary)
    ranked = ranks.to_numpy().astype(np.int64)
    of_code = np.concatenate((ranked, [count + 1]), dtype=np.int64)
    of_row = of_code[encoded.indices.fill_null(count).to_numpy()]
    by_rank = stable_argsort(of_row)
    return by_rank, _starts_run(of_row[by_rank])


def _ordered_by_words(
    words: _Words, rows: np.ndarray, n: int
) -> tuple[np.ndarray, np.ndarray] | None:
    if n == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=bool)
    first = words.of(rows, n)
    while words.longest > words.depth and first.min() == first.max():
        first = words.of(rows, n)  # a start that all share
        if words.depth > 8 * _MOST_WORDS:
            return None
    by_word = stable_argsort(first)
    is_new = _starts_run(first[by_word])
    order = rows[by_word] if len(rows) else by_word
    # the places in the order whose rows may still differ
    places = _tied(is_new)
    while len(places) and words.longest > words.depth:
        if words.depth > 8 * _MOST_WORDS:
            return None
        _sort_ties(order, is_new, places, words.of(order[places], len(places)))
        places = places[_tied(is_new[places])]
    if len(places) and words.have_zeros():
        # texts that differ by zeros at the end: the shorter comes first
        _sort_ties(order, is_new, places, words.lengths(order[places]))
    return order, is_new


def _sort_ties(
    order: np.ndarray, is_new: np.ndarray, places: np.ndarray, keys: np.ndarray
) -> None:
    """Sort the rows at ``places`` by ``keys`` within each run, in place."""
    run = np.cumsum(is_new[places])
    by_key = stable_argsort(keys)
    sorted_by = by_key[stable_argsort(run[by_key])]
    order[places] = order[places][sorted_by]
    is_new[places] |= _starts_run(keys[sorted_by])


def _starts_run(values: np.ndarray) -> np.ndarray:
    out = np.empty(len(values), dtype=bool)
    out[:1] = True
    np.not_equal(values[1:], values[:-1], out=out[1:])
    return out


def _tied(is_new: np.ndarray) -> np.ndarray:
    """The places of runs of more than one row."""
    follows = ~is_new
    follows[:-1] |= follows[1:]
    return np.flatnonzero(follows)


class _Words:
    """Eight bytes after the other of texts, as numbers in the order wanted."""

    def __init__(self, texts: pa.Array, descending: bool) -> None:
        wide = pa.types.is_large_string(texts.type)
        width = np.int64 if wide else np.int32
        self._offsets = np.ascontiguousarray(_offsets(texts, width), dtype=np.int64)
        data = texts.buffers()[2]
        self._data = np.frombuffer(data if data is not None else b"", dtype=np.uint8)
        self._descending = descending
        self.depth = 0
        self.longest = 1  # of the texts read last

    def of(self, rows: np.ndarray, n: int) -> np.ndarray:
        """The next eight bytes of the ``n`` texts of ``rows`` (of all if empty)."""
        from pandas._libs.lazy_string import words_of_texts

        out = np.empty(n, dtype=np.uint64)
        parts = 1 if on_engine_thread() or n < 50_000 else thread_count()

        def read(part: int) -> int:
            lo, hi = part * n // parts, (part + 1) * n // parts
            return words_of_texts(
                self._offsets, self._data, rows, self.depth, out, lo, hi
            )

        self.longest = max(
            map(read, range(parts))
            if parts == 1
            else elementwise_pool().map(read, range(parts))
        )
        self.depth += 8
        return np.invert(out, out=out) if self._descending else out

    def have_zeros(self) -> bool:
        return not self._data.all()

    def lengths(self, rows: np.ndarray) -> np.ndarray:
        lengths = self._offsets[rows + 1] - self._offsets[rows]
        return -lengths if self._descending else lengths
