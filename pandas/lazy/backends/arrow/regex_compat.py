"""
Python's ``re`` semantics for the Arrow regex kernels.

A ``str`` or ``string[pyarrow]`` column holds Arrow data, and eager pandas
runs its regex methods with Arrow's kernels (RE2) where RE2 and Python's
``re`` agree, and with Python's ``re`` where they do not
(``ArrowStringArrayMixin._needs_python_regex``). So eager, and lazy's
``collect()`` that calls it, answer with Python's semantics. The Arrow
kernels of the physical engine called RE2 on every row and answered
differently for, among others, a text ending in a newline under ``$``,
non-ASCII text under ``\\w`` / ``\\d`` / ``\\b``, and ``\\s`` (RE2 misses
``\\x0b``); ``\\Z`` is spelled ``\\z`` in RE2.

This module applies the same rule, but by row where the difference
depends on the row: RE2 answers every row, then the rows where the two
engines can differ (a non-ASCII text for the Unicode-aware classes, a text
ending in a newline for ``$``) are answered again with Python's ``re``. A
pattern RE2 cannot run at all, or one whose difference does not depend on
the row (``\\s``, lookarounds, backreferences, ``\\u`` escapes), is left to
eager pandas for the whole column.

An ``ArrowDtype`` string column is not concerned: eager runs RE2 on it
as it is, and so does lazy.
"""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Literal,
)

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas.core.arrays._arrow_string_mixins import (
    ArrowStringArrayMixin,
    _escaped_unicode_char,
)
from pandas.core.arrays.string_arrow import _unescaped_end_anchor
from pandas.lazy.backends.convert import in_one_piece
from pandas.lazy.threads import (
    elementwise_pool,
    on_elementwise_thread,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from pandas.lazy.backends.types import PyArrowArray


class PythonRows:
    """Which rows of a column need Python's ``re`` for a pattern:
    ``whole`` (the column), or the rows that are not ASCII and / or end in
    a newline."""

    __slots__ = ("non_ascii", "trailing_newline", "whole")

    def __init__(
        self,
        whole: bool = False,
        non_ascii: bool = False,
        trailing_newline: bool = False,
    ) -> None:
        self.whole = whole
        self.non_ascii = non_ascii
        self.trailing_newline = trailing_newline

    def any_rows(self) -> bool:
        return self.non_ascii or self.trailing_newline

    def mask(self, arr: PyArrowArray) -> np.ndarray | None:
        """The rows of ``arr`` to answer with Python's ``re`` (a missing
        value never is), or None when there are none."""
        found = None
        if self.non_ascii:
            found = pc.invert(pc.string_is_ascii(arr))
        rows = None
        if found is not None:
            rows = np.asarray(
                pc.fill_null(
                    in_one_piece(found)
                    if isinstance(found, pa.ChunkedArray)
                    else found,
                    False,
                )
            )
        if self.trailing_newline:
            ends = _ends_in_newline(arr)
            rows = ends if rows is None else rows | ends
        if rows is None:
            return None
        return rows if rows.any() else None


_ROWS_PER_TASK = 65_536


def _ends_in_newline(arr: PyArrowArray) -> np.ndarray:
    """Does each value end in a newline (False for a missing one)? Reads
    the last byte of each value from the buffers: ``pc.ends_with`` took
    32 ms on two million URLs, one thread."""
    if isinstance(arr, pa.ChunkedArray):
        if arr.num_chunks == 0:
            return np.zeros(0, dtype=bool)
        if arr.num_chunks > 1 and not on_elementwise_thread():
            # the chunks side by side (each one on its thread, not split)
            return np.concatenate(
                list(elementwise_pool().map(_ends_in_newline, arr.chunks))
            )
        return np.concatenate([_ends_in_newline(c) for c in arr.chunks])
    n = len(arr)
    _, offsets_buf, data_buf = arr.buffers()[:3]
    if n == 0 or data_buf is None:
        return np.zeros(n, dtype=bool)
    width = np.int64 if pa.types.is_large_string(arr.type) else np.int32
    offsets: np.ndarray = np.frombuffer(offsets_buf, dtype=width)[
        arr.offset : arr.offset + n + 1
    ].astype(np.int64, copy=False)
    data = np.frombuffer(data_buf, dtype=np.uint8)
    out = np.zeros(n, dtype=bool)

    def part(lo: int, hi: int) -> None:
        starts, ends = offsets[lo:hi], offsets[lo + 1 : hi + 1]
        nonempty = ends > starts
        out[lo:hi][nonempty] = data[ends[nonempty] - 1] == 10

    # one cache miss a row (~13 ns): split over the threads when large
    if n >= 2 * _ROWS_PER_TASK and not on_elementwise_thread():
        pool = elementwise_pool()
        step = max(_ROWS_PER_TASK, -(-n // pool._max_workers))
        list(pool.map(lambda lo: part(lo, min(lo + step, n)), range(0, n, step)))
    else:
        part(0, n)
    if arr.null_count:
        out &= np.asarray(arr.is_valid())
    return out


_NEVER = PythonRows()
_ALWAYS = PythonRows(whole=True)


def python_rows(pattern: str) -> PythonRows:
    """Where ``pattern`` needs Python's ``re`` (the rule of
    ``ArrowStringArrayMixin._needs_python_regex``, applied by row)."""
    if _escaped_unicode_char.search(pattern) is not None:
        return _ALWAYS
    parser = ArrowStringArrayMixin._re_parser()
    nodes = ArrowStringArrayMixin._regex_nodes(pattern)
    if any(
        op in (parser.ASSERT, parser.ASSERT_NOT, parser.GROUPREF) for op, _ in nodes
    ):
        return _ALWAYS
    categories = {arg for op, arg in nodes if op == parser.CATEGORY}
    at = {arg for op, arg in nodes if op == parser.AT}
    if categories & {parser.CATEGORY_SPACE, parser.CATEGORY_NOT_SPACE}:
        return _ALWAYS
    unicode_aware = bool(
        categories
        & {
            parser.CATEGORY_WORD,
            parser.CATEGORY_NOT_WORD,
            parser.CATEGORY_DIGIT,
            parser.CATEGORY_NOT_DIGIT,
        }
        or at & {parser.AT_BOUNDARY, parser.AT_NON_BOUNDARY}
    )
    trailing = parser.AT_END in at
    if not (unicode_aware or trailing):
        return _NEVER
    return PythonRows(non_ascii=unicode_aware, trailing_newline=trailing)


def re2_pattern(pattern: str) -> str:
    """``pattern`` in RE2's spelling: Python's ``\\Z`` is RE2's ``\\z``."""
    return _unescaped_end_anchor.sub(r"\1\\z", pattern)


def answer_in_python(
    arr: PyArrowArray,
    result: PyArrowArray,
    rows: PythonRows,
    per_row: Callable[[str], object],
) -> PyArrowArray:
    """``result`` with the rows ``rows`` selects of ``arr`` answered by
    ``per_row`` (Python's ``re``) instead."""
    if not rows.any_rows():
        return result
    mask = rows.mask(arr)
    if mask is None:
        return result
    at = np.flatnonzero(mask)
    taken = _values_at(arr, at).to_pylist()
    answers = pa.array([per_row(s) for s in taken], type=result.type)
    if not isinstance(result, pa.ChunkedArray):
        return pc.replace_with_mask(result, pa.array(mask), answers)
    # only the chunks that hold such a row are built again (the column is
    # often millions of rows, and a few rows need Python)
    chunks = []
    start = 0
    for chunk in result.chunks:
        stop = start + len(chunk)
        lo, hi = np.searchsorted(at, [start, stop])
        if hi > lo:
            chunk = pc.replace_with_mask(
                chunk, pa.array(mask[start:stop]), answers.slice(lo, hi - lo)
            )
        chunks.append(chunk)
        start = stop
    return pa.chunked_array(chunks, type=result.type)


def _values_at(arr: PyArrowArray, at: np.ndarray) -> pa.Array:
    """The values of ``arr`` at the sorted positions ``at``, taken chunk by
    chunk (``take`` of a chunked array first joins every chunk)."""
    if not isinstance(arr, pa.ChunkedArray):
        return arr.take(pa.array(at))
    parts = []
    start = 0
    for chunk in arr.chunks:
        stop = start + len(chunk)
        lo, hi = np.searchsorted(at, [start, stop])
        if hi > lo:
            parts.append(chunk.take(pa.array(at[lo:hi] - start)))
        start = stop
    if not parts:
        return pa.array([], type=arr.type)
    return pa.concat_arrays(parts)


def python_semantics(
    pattern: str,
) -> tuple[PythonRows, str] | Literal["eager"]:
    """(the rows to answer in Python, the pattern for RE2), or ``"eager"``
    when the whole column must go to eager pandas."""
    rows = python_rows(pattern)
    if rows.whole:
        return "eager"
    return rows, re2_pattern(pattern)
