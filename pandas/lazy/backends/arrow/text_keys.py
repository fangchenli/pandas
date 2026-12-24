"""
The text keys of a join as integers.

A join on text is run as one on integers: ``TextKeys`` numbers the distinct
texts of one side, in a hash table built across threads
(``pandas._libs.lazy_text_join``), and finds the numbers of the other side's.
The integer join kernels take it from there, in memory as well as batch by
batch. The numbers are rows of the numbered side, so without repeated texts
they are 0, 1, 2, ..., which those kernels look up by position.

A missing value is a text of its own: as in ``pd.merge``, it joins to the
missing values of the other side. A semi or anti join takes it to match nothing
(``match_missing``).
"""

from __future__ import annotations

import functools
from typing import (
    TYPE_CHECKING,
    TypeGuard,
)

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas.lazy.backends.arrow.chunks import one_chunk

if TYPE_CHECKING:
    from pandas._libs.lazy_text_join import TextColumn

    from pandas.lazy.backends.types import (
        ArrayLike,
        PyArrowArray,
    )

# A table has twice as many slots as rows, or this share more when it is
# large (the search for a text gets longer, the table does not outgrow its
# column).
_LARGE_ROWS = 1 << 24
_LARGE_SLOTS = 1.5
_MAX_ROWS = int(2**32 / 2) - 1
_SLOT_BYTES = 8


def is_text(arr: ArrayLike | None) -> TypeGuard[PyArrowArray]:
    """Whether ``arr`` is a plain Arrow text column."""
    return isinstance(arr, (pa.Array, pa.ChunkedArray)) and is_text_type(arr.type)


def is_text_type(typ: pa.DataType | None) -> bool:
    return typ is not None and (
        pa.types.is_string(typ) or pa.types.is_large_string(typ)
    )


def text_keys_bytes(n: int) -> int:
    """The bytes the numbers of ``n`` rows and their table take."""
    return _SLOT_BYTES * (_n_slots(n) + n)


def _n_slots(n: int) -> int:
    return max(16, int(n * (2 if n < _LARGE_ROWS else _LARGE_SLOTS)))


def _column(arr: pa.Array) -> TextColumn:
    from pandas._libs.lazy_text_join import TextColumn

    valid, offsets, data = arr.buffers()
    width = np.int64 if pa.types.is_large_string(arr.type) else np.int32
    if offsets is None or not len(arr):
        starts = np.zeros(1, dtype=width)
    else:
        starts = np.frombuffer(offsets, dtype=width)[
            arr.offset : arr.offset + len(arr) + 1
        ]
    empty = np.empty(0, dtype=np.uint8)
    return TextColumn(
        starts,
        empty if data is None else np.frombuffer(data, dtype=np.uint8),
        np.frombuffer(valid, dtype=np.uint8) if valid and arr.null_count else None,
        arr.offset,
    )


class TextKeys:
    """The distinct texts of ``arr`` numbered; ``codes`` are its rows'."""

    def __init__(self, arr: PyArrowArray, match_missing: bool = True) -> None:
        from pandas._libs.lazy_text_join import TextTable

        from pandas.lazy.backends.numpy.join import by_slices

        if isinstance(arr, pa.ChunkedArray) and arr.nbytes >= 2**31:
            # (more text than 32-bit offsets reach in one array)
            arr = arr.cast(pa.large_string())
        whole = one_chunk(arr)
        n = len(whole)
        if n > _MAX_ROWS:
            raise OverflowError("too many rows for a table of text keys")
        column = _column(whole)
        # (numbers that nothing else has: -1 is a text that was not found)
        own_null, found_null = -2, -1
        if match_missing and whole.null_count:
            own_null = found_null = int(whole.is_null().index(True).as_py())
        slots = np.zeros(_n_slots(n), dtype=np.uint64)
        self._table = TextTable(column, slots, own_null, found_null)
        self.codes = np.empty(n, dtype=np.int64)
        by_slices(n, self._enter)

    def find(self, arr: PyArrowArray) -> np.ndarray:
        """The number of each text of ``arr``, -1 for one that ``codes``
        does not have."""
        from pandas.lazy.backends.numpy.join import by_slices

        out = np.empty(len(arr), dtype=np.int64)
        at = 0
        for chunk in arr.chunks if isinstance(arr, pa.ChunkedArray) else [arr]:
            part = out[at : at + len(chunk)]
            by_slices(len(chunk), functools.partial(self._find, _column(chunk), part))
            at += len(chunk)
        return out

    def _enter(self, lo: int, hi: int) -> None:
        self._table.insert(lo, hi, self.codes)

    def _find(self, column: TextColumn, part: np.ndarray, lo: int, hi: int) -> None:
        self._table.find(column, lo, hi, part)


def ranked_codes(
    left: PyArrowArray, right: PyArrowArray
) -> tuple[np.ndarray, np.ndarray]:
    """Two text columns as integers in the texts' order, equal where these
    are; missing values come last."""
    chunks = [
        chunk
        for arr in (left, right)
        for chunk in (arr.chunks if isinstance(arr, pa.ChunkedArray) else [arr])
    ]
    # (wide offsets: the two may be too long together for the others)
    wide = pa.large_string()
    both = pa.chunked_array([chunk.cast(wide) for chunk in chunks], type=wide)
    codes = TextKeys(both).codes
    first = np.flatnonzero(codes == np.arange(len(codes)))
    # (missing values come out last)
    order = pc.sort_indices(one_chunk(both).take(pa.array(first))).to_numpy()
    rank = np.empty(len(codes), dtype=np.int64)
    rank[first[order]] = np.arange(len(first))
    ranks = rank[codes]
    return ranks[: len(left)], ranks[len(left) :]


def paired_codes(
    left: PyArrowArray, right: PyArrowArray, match_missing: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Two text columns as integers that are equal where the texts are."""
    if len(right) <= len(left):
        keys = TextKeys(right, match_missing)
        return keys.find(left), keys.codes
    keys = TextKeys(left, match_missing)
    return keys.codes, keys.find(right)
