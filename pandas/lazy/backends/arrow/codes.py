"""
Dictionary codes of low-cardinality string columns, kept per column.

A test of a string column against literals (``==``, ``isin``,
``str.startswith`` ...) scans every row's bytes. When the column holds few
distinct values (TPC-H ship modes, brands, containers) the same test over
its dictionary is a handful of string compares, and each row then needs one
byte: ``table[code]``.

The codes are computed once per column and kept for as long as the Arrow
array is alive. An Arrow array is immutable (assigning into an Arrow-backed
pandas column replaces the array), so its codes cannot go stale; NumPy
columns can be written in place and are never cached here.

Encoding costs about as much as one test of the column, so a column is
encoded the first time it is tested.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
)
import weakref

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas.lazy.backends.convert import selection_to_numpy
from pandas.lazy.backends.ledger import (
    copied_to_arrow,
    copied_to_numpy,
)
from pandas.lazy.backends.types import (
    is_arrow,
    is_text_type,
)
from pandas.lazy.ir import (
    Call,
    FieldRef,
    Literal,
)
from pandas.lazy.threads import (
    elementwise_pool,
    on_elementwise_thread,
    threads_for,
)

if TYPE_CHECKING:
    from pandas.lazy.backends.types import (
        ArrayLike,
        PyArrowArray,
    )
    from pandas.lazy.ir import IRNode
    from pandas.lazy.threads import LazyPool


# Columns shorter than this are tested as strings (fast enough as they are).
_MIN_ROWS = 50_000
# Distinct values a coded column may hold; code 255 is a null.
_MAX_VALUES = 255
_NULL_CODE = 255
_SAMPLE = 4096
_PARALLEL_MIN_ROWS = 64_000

# id(array) -> (weakref to the array, its codes); None: too many distinct values
_CACHE: dict[int, tuple[weakref.ref[Any], CodedColumn | None]] = {}


@dataclass
class CodedColumn:
    """uint8 ``codes`` into ``dictionary``; a null row has code 255."""

    codes: np.ndarray
    dictionary: pa.Array
    has_null: bool

    def test_values(self) -> pa.Array:
        """The values a row-wise test must be evaluated on: the dictionary,
        followed by a null when the column has one (so the test's own null
        handling decides those rows)."""
        if not self.has_null:
            return self.dictionary
        return pa.concat_arrays(
            [self.dictionary, pa.nulls(1, type=self.dictionary.type)]
        )

    def lookup(self, table: np.ndarray) -> np.ndarray:
        """``table[code]`` per row as a bool array; ``table`` is indexed
        like ``test_values()``."""
        full = np.zeros(256, dtype=bool)
        n_values = len(self.dictionary)
        full[:n_values] = table[:n_values]
        if self.has_null:
            full[_NULL_CODE] = table[n_values]
        return self.lookup_table(full)

    def lookup_table(self, table: np.ndarray) -> np.ndarray:
        """``table[code]`` per row for a 256-entry bool table."""
        from pandas._libs.lazy_string import lookup_u8

        full = np.ascontiguousarray(table).view(np.uint8)
        codes = self.codes
        n = len(codes)
        out = np.empty(n, dtype=np.uint8)
        if n >= _PARALLEL_MIN_ROWS and not on_elementwise_thread():
            pool = _pool()
            step = -(-n // threads_for(n, _PARALLEL_MIN_ROWS))
            list(
                pool.map(
                    lambda lo: lookup_u8(codes, lo, min(lo + step, n), full, out),
                    range(0, n, step),
                )
            )
        else:
            lookup_u8(codes, 0, n, full, out)
        return out.view(bool)


def _pool() -> LazyPool:

    return elementwise_pool()


def _enabled() -> bool:
    from pandas import get_option

    return bool(get_option("compute.lazy.string_code_cache"))


def _encode(values: PyArrowArray) -> CodedColumn | None:
    """Codes of a text column; None when it holds too many distinct values."""
    from pandas._libs.lazy_string import codes_of_texts

    n = len(values)
    chunks = values.chunks if isinstance(values, pa.ChunkedArray) else [values]
    chunks = [chunk for chunk in chunks if len(chunk)] or [pa.nulls(0, values.type)]
    # (odd, as every second row of a column may hold the same text)
    step = n // _SAMPLE | 1
    samples = [chunk.take(pa.array(np.arange(0, len(chunk), step))) for chunk in chunks]
    # (most columns have no other text than their sample)
    known = pc.unique(pa.chunked_array(samples)).drop_null().cast(pa.large_string())
    out = np.empty(n, dtype=np.uint8)
    buffers = [_buffers(chunk) for chunk in chunks]
    tasks = []
    at = 0
    size = max(-(-n // threads_for(n, _PARALLEL_MIN_ROWS)), 1)
    if on_elementwise_thread():
        size = n
    for i, chunk in enumerate(chunks):
        tasks += [
            (i, at, lo, min(lo + size, len(chunk))) for lo in range(0, len(chunk), size)
        ]
        at += len(chunk)

    some = _SAMPLE
    while len(known) <= _MAX_VALUES:
        texts = _buffers(known)

        def fill(task: tuple[int, ...]) -> int:
            i, at, lo, hi = task
            offsets, data, valid = buffers[i]
            part = out[at : at + len(chunks[i])]
            first = chunks[i].offset
            return codes_of_texts(
                offsets, data, valid, first, lo, hi, texts[0], texts[1], part
            )

        if len(tasks) > 1 and not on_elementwise_thread():
            missed = list(_pool().map(fill, tasks))
        else:
            missed = list(map(fill, tasks))
        if not any(missed):
            has_null = any(chunk.null_count for chunk in chunks)
            return CodedColumn(out, known.cast(values.type), has_null)
        found = [known]
        for (i, at, lo, hi), misses in zip(tasks, missed, strict=True):
            if misses:
                rows = lo + np.flatnonzero(out[at + lo : at + hi] == _NULL_CODE)[:some]
                new = pc.unique(chunks[i].take(pa.array(rows))).drop_null()
                found.append(new.cast(pa.large_string()))
        known = pc.unique(pa.concat_arrays(found))
        some *= 16
    return None


def _buffers(texts: pa.Array) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The offsets, the bytes and the bits of the rows with a value (none if all have
    one) of a text array, for all rows of its buffers."""
    valid, offsets, data = texts.buffers()
    wide = pa.types.is_large_string(texts.type)
    return (
        np.frombuffer(offsets or bytes(8), np.int64 if wide else np.int32),
        np.frombuffer(data or b"", np.uint8),
        np.frombuffer(valid if texts.null_count else b"", np.uint8),
    )


def column_codes(arr: ArrayLike | None, *, peek: bool = False) -> CodedColumn | None:
    """The codes of a text column; None when it cannot be coded.

    ``peek`` only reports codes that already exist.
    """
    if not is_arrow(arr) or len(arr) < _MIN_ROWS or not _enabled():
        return None
    key = id(arr)
    entry = _CACHE.get(key)
    if entry is not None and entry[0]() is arr:
        return entry[1]
    if peek or not is_text_type(arr.type):
        return None
    coded = _encode(arr)
    if entry is None:
        weakref.finalize(arr, _CACHE.pop, key, None)
    _CACHE[key] = (weakref.ref(arr), coded)
    return coded


# Row-wise tests of one string column against literals whose result for a
# row depends on that row's value alone.
_CODED_TESTS = frozenset(
    {
        "equal",
        "not_equal",
        "less",
        "less_equal",
        "greater",
        "greater_equal",
        "isin",
        "is_null",
        "is_not_null",
        "str_startswith",
        "str_endswith",
        "str_contains",
        "str_match",
    }
)


_COMBINATORS = frozenset({"and_", "or_", "invert"})


def coded_test_column(node: IRNode) -> str | None:
    """The column of ``node`` when it is a test a coded column can answer
    from its dictionary: ``f(column, literals...)`` with ``f`` in
    ``_CODED_TESTS``, or such tests of ONE column joined by and/or/not."""

    if not (isinstance(node, Call) and node.args):
        return None
    if node.function in _COMBINATORS and not node.kwargs:
        names = {coded_test_column(a) for a in node.args}
        if len(names) == 1:
            return names.pop()
        return None
    if node.function not in _CODED_TESTS:
        return None
    first = node.args[0]
    if not isinstance(first, FieldRef):
        return None
    if not all(isinstance(a, Literal) for a in node.args[1:]):
        return None
    return first.name


def spread(
    result: PyArrowArray, coded: CodedColumn, chunked: bool
) -> pa.ChunkedArray | None:
    """A test's result on ``coded.test_values()`` as its result per row, in
    the storage the test itself returned; None when the result is not a
    boolean array."""
    if isinstance(result, np.ndarray):
        if result.dtype != bool:
            return None
        return coded.lookup(result)
    if isinstance(result, pa.ChunkedArray):
        result = result.combine_chunks()
    if not (isinstance(result, pa.Array) and pa.types.is_boolean(result.type)):
        return None
    if result.null_count:
        valid = coded.lookup(np.asarray(result.is_valid()))
        values = coded.lookup(copied_to_numpy(result.fill_null(False), "mask"))
        out = copied_to_arrow(values, "result", mask=~valid)
    else:
        out = copied_to_arrow(coded.lookup(copied_to_numpy(result, "mask")), "result")
    return pa.chunked_array([out]) if chunked else out


def selection_table(result: PyArrowArray, coded: CodedColumn) -> np.ndarray | None:
    """A test's result on ``coded.test_values()`` as a 256-entry bool table
    indexed by code, a null result selecting nothing; None when the result
    is not a boolean array."""
    if isinstance(result, pa.ChunkedArray):
        result = result.combine_chunks()
    if isinstance(result, pa.Array) and pa.types.is_boolean(result.type):
        result = copied_to_numpy(result.fill_null(False), "mask")
    if not (isinstance(result, np.ndarray) and result.dtype == bool):
        return None
    table = np.zeros(256, dtype=bool)
    n_values = len(coded.dictionary)
    table[:n_values] = result[:n_values]
    if coded.has_null:
        table[_NULL_CODE] = result[n_values]
    return table


def selection(result: PyArrowArray, coded: CodedColumn) -> np.ndarray | None:
    """``spread`` as a NumPy selection mask: a null result selects nothing.
    None when the result is not a boolean array."""
    table = selection_table(result, coded)
    if table is None:
        return None
    return coded.lookup_table(table)


def index_codes(indices: pa.Array) -> np.ndarray:
    """The indices of a dictionary column as int64 codes, -1 where missing."""
    if pa.types.is_unsigned_integer(indices.type):
        indices = indices.cast(pa.int64())  # (these cannot hold the -1)
    return selection_to_numpy(indices.fill_null(-1)).astype(np.int64, copy=False)
