"""
PROTOTYPE: an index engine for Arrow-backed strings that reads the Arrow
buffers (offsets, bytes, validity bits) instead of converting every label to a
Python string.

The hash table (``pandas._libs.text_table.TextTable``) is built once from the
index's own Arrow data and kept. Lookups of many labels read the target's Arrow
buffers; a single label is hashed from its UTF-8 bytes. Everything the table
does not answer (repeated labels, sortedness, targets that are not all
strings) goes to today's object engine, which is only built when needed.
"""

from __future__ import annotations

import numpy as np

from pandas._libs import index as libindex
from pandas._libs.missing import checknull
from pandas._libs.text_table import (
    TextColumn,
    TextTable,
)

# switched on by the benchmark and the tests of the prototype
USE = False

_OWN_NULL = -2
_EMPTY = np.empty(0, dtype=np.uint8)


def _column(chunk) -> TextColumn:
    """One Arrow string array (string or large_string) as a TextColumn."""
    import pyarrow as pa

    n = len(chunk)
    validity, offsets, data = chunk.buffers()
    wide = pa.types.is_large_string(chunk.type)
    dtype = np.int64 if wide else np.int32
    if offsets is None or n == 0:
        offs = np.zeros(1, dtype=dtype)
    else:
        offs = np.frombuffer(offsets, dtype=dtype)[chunk.offset : chunk.offset + n + 1]
    raw = _EMPTY if data is None or data.size == 0 else np.frombuffer(data, np.uint8)
    valid = None
    if validity is not None and chunk.null_count:
        valid = np.frombuffer(validity, dtype=np.uint8)
    return TextColumn(offs, raw, valid, chunk.offset)


def _plain_text(pa_type) -> bool:
    import pyarrow as pa

    return pa.types.is_string(pa_type) or pa.types.is_large_string(pa_type)


class ArrowTextEngine:
    def __init__(self, arr, na_value) -> None:
        self._arr = arr
        self._na_value = na_value
        self._table = None
        self._slots = None
        self._unique = False
        self._na_loc = -1
        self._objects = None

    # ------------------------------------------------------------------
    # the two tables

    def _ensure_table(self):
        if self._table is None:
            import pyarrow as pa

            pa_arr = self._arr._pa_array
            if isinstance(pa_arr, pa.ChunkedArray):
                if pa_arr.num_chunks == 1:
                    pa_arr = pa_arr.chunk(0)
                else:
                    pa_arr = pa_arr.combine_chunks()
            if not _plain_text(pa_arr.type):
                pa_arr = pa_arr.cast(pa.large_string())
            n = len(pa_arr)
            column = _column(pa_arr)
            slots = np.zeros(max(16, n + n // 2 + 1), dtype=np.uint64)
            table = TextTable(column, slots, _OWN_NULL, -1)
            first = np.empty(n, dtype=np.int64)
            table.insert(0, n, first)
            expected = np.arange(n, dtype=np.int64)
            if pa_arr.null_count:
                nulls = np.flatnonzero(first == _OWN_NULL)
                self._na_loc = int(nulls[0])
                expected[nulls[0]] = _OWN_NULL
            self._unique = bool((first == expected).all())
            self._slots = slots
            self._table = table
        return self._table

    def _object_engine(self):
        if self._objects is None:
            self._objects = libindex.StringObjectEngine(
                self._arr.astype(object), self._na_value
            )
        return self._objects

    @property
    def values(self):
        return self._object_engine().values

    @property
    def is_mapping_populated(self) -> bool:
        return self._table is not None

    def clear_mapping(self) -> None:
        self._table = None
        self._slots = None
        self._objects = None

    def _update_from_sliced(self, other, reverse: bool) -> None:
        pass

    def sizeof(self, deep: bool = False) -> int:
        size = 0 if self._slots is None else self._slots.nbytes
        if self._objects is not None:
            size += self._objects.sizeof(deep=deep)
        return size

    # ------------------------------------------------------------------

    @property
    def is_unique(self) -> bool:
        self._ensure_table()
        return self._unique

    @property
    def is_monotonic_increasing(self) -> bool:
        return self._object_engine().is_monotonic_increasing

    @property
    def is_monotonic_decreasing(self) -> bool:
        return self._object_engine().is_monotonic_decreasing

    def get_loc(self, val):
        table = self._ensure_table()
        if isinstance(val, str):
            try:
                row = table.find_text(val)
            except UnicodeEncodeError:
                raise KeyError(val) from None
            if row < 0:
                raise KeyError(val)
            if self._unique:
                return row
        elif checknull(val):
            if self._unique:
                if self._na_loc < 0:
                    raise KeyError(val)
                return self._na_loc
        else:
            try:
                hash(val)
            except TypeError:
                raise TypeError(f"'{val}' is an invalid key") from None
            raise KeyError(val)
        return self._object_engine().get_loc(val)

    def __contains__(self, val: object) -> bool:
        hash(val)
        try:
            self.get_loc(val)
        except KeyError:
            return False
        return True

    def _target_chunks(self, target):
        """The target as Arrow string arrays, or None when it is not text."""
        import pyarrow as pa

        if isinstance(target, np.ndarray):
            try:
                target = pa.array(target, type=pa.large_string(), from_pandas=True)
            except (pa.ArrowInvalid, pa.ArrowTypeError, UnicodeEncodeError):
                return None
            return [target]
        pa_arr = getattr(target, "_pa_array", None)
        if pa_arr is None:
            return None
        if not _plain_text(pa_arr.type):
            if not (
                pa.types.is_string_view(pa_arr.type) or pa.types.is_null(pa_arr.type)
            ):
                return None
            pa_arr = pa_arr.cast(pa.large_string())
        if isinstance(pa_arr, pa.ChunkedArray):
            return pa_arr.chunks
        return [pa_arr]

    def get_indexer(self, target) -> np.ndarray:
        table = self._ensure_table()
        chunks = self._target_chunks(target) if self._unique else None
        if chunks is None:
            if not isinstance(target, np.ndarray):
                target = target.astype(object)
            return self._object_engine().get_indexer(target)
        out = np.empty(sum(len(c) for c in chunks), dtype=np.int64)
        start = 0
        for chunk in chunks:
            n = len(chunk)
            if n:
                piece = out[start : start + n]
                table.find(_column(chunk), 0, n, piece)
                if chunk.null_count and self._na_loc >= 0:
                    piece[np.asarray(chunk.is_null())] = self._na_loc
            start += n
        return out.astype(np.intp, copy=False)

    def get_indexer_non_unique(self, target):
        if not isinstance(target, np.ndarray):
            target = target.astype(object)
        return self._object_engine().get_indexer_non_unique(target)
