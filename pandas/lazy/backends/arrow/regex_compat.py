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
``\\x0b`` and ``\\x1c`` to ``\\x1f``); ``\\Z`` is spelled ``\\z`` in RE2.

This module applies the same rule, but by row where the difference
depends on the row: RE2 answers every row, then the rows where the two
engines can differ (a non-ASCII text for the Unicode-aware classes, a text
ending in a newline for ``$``) are answered again with Python's ``re``. A
pattern RE2 cannot run at all, or one whose difference does not depend on
the row (lookarounds, backreferences, ``\\u`` escapes), is left to eager
pandas for the whole column. ``\\s`` is written for RE2 as the class of
Python's whitespace below 128, so it is one of the Unicode-aware classes.

An ``ArrowDtype`` string column is not concerned: eager runs RE2 on it
as it is, and so does lazy.
"""

from __future__ import annotations

import re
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
from pandas.lazy.backends.arrow.chunks import unsliced
from pandas.lazy.backends.ledger import copied_to_arrow
from pandas.lazy.threads import (
    elementwise_pool,
    in_parts,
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
                    unsliced(found) if isinstance(found, pa.ChunkedArray) else found,
                    False,
                )
            )
        if self.trailing_newline:
            ends = _ends_in_newline(arr)
            rows = ends if rows is None else rows | ends
        if rows is None:
            return None
        return rows if rows.any() else None


_PARALLEL_MIN_ROWS = 131_072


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

    # (one cache miss a row, ~13 ns)
    in_parts(n, part, _PARALLEL_MIN_ROWS)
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
        # (under the flag "a" Python's own class is another)
        if re.compile(pattern).flags & re.ASCII or _with_spaces(pattern) is None:
            return _ALWAYS
    unicode_aware = bool(
        categories
        & {
            parser.CATEGORY_SPACE,
            parser.CATEGORY_NOT_SPACE,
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


def counts_as_eager(pattern: str) -> bool:
    """Whether Arrow's count of ``pattern`` is what eager pandas gives.

    Arrow searches on from the end of each match as if the text began there, so
    ``^`` and ``\\b`` are found again ("77" has two ``^\\d``). Eager has the same
    count where it asks Arrow, but not for a pattern with ``\\s``, which it gives
    to Python.
    """
    parser = ArrowStringArrayMixin._re_parser()
    nodes = ArrowStringArrayMixin._regex_nodes(pattern)
    spaces = {parser.CATEGORY_SPACE, parser.CATEGORY_NOT_SPACE}
    found_again = {
        parser.AT_BEGINNING,
        parser.AT_BEGINNING_STRING,
        parser.AT_BOUNDARY,
        parser.AT_NON_BOUNDARY,
    }
    return not (
        any(op == parser.CATEGORY and arg in spaces for op, arg in nodes)
        and any(op == parser.AT and arg in found_again for op, arg in nodes)
    )


def re2_pattern(pattern: str) -> str:
    """``pattern`` in RE2's spelling: Python's ``\\Z`` is RE2's ``\\z``, and its
    ``\\s`` a class."""
    pattern = _unescaped_end_anchor.sub(r"\1\\z", pattern)
    return _with_spaces(pattern) or pattern


# Python's ``\s`` below 128, inside a class. RE2's own leaves out \x0b and \x1c to
# \x1f.
_SPACES = r"\t-\r\x1c-\x20"


def _with_spaces(pattern: str) -> str | None:
    """``pattern`` with ``\\s`` and ``\\S`` written as classes of ``_SPACES``; None
    if a class cannot say it (``[\\S,]``)."""
    out = []
    at = 0
    in_class = False
    while at < len(pattern):
        char = pattern[at]
        if char == "\\" and at + 1 < len(pattern):
            escaped = pattern[at + 1]
            if escaped == "s":
                out.append(_SPACES if in_class else f"[{_SPACES}]")
            elif escaped == "S" and in_class:
                return None
            elif escaped == "S":
                out.append(f"[^{_SPACES}]")
            else:
                out.append(char + escaped)
            at += 2
            continue
        out.append(char)
        at += 1
        if in_class:
            in_class = char != "]"
        elif char == "[":
            in_class = True
            # ("^" and a first "]" belong to the class)
            for first in "^]":
                if pattern.startswith(first, at):
                    out.append(first)
                    at += 1
    return "".join(out)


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
    answers = [per_row(s) for s in taken]
    if not isinstance(result, pa.ChunkedArray):
        return pc.replace_with_mask(
            result, pa.array(mask), copied_to_arrow(answers, "result", type=result.type)
        )
    # only the chunks that hold such a row are built again (the column is
    # often millions of rows, and a few rows need Python)
    chunks = []
    start = 0
    for chunk in result.chunks:
        stop = start + len(chunk)
        lo, hi = np.searchsorted(at, [start, stop])
        if hi > lo:
            # (not a slice of all: Arrow 16 reads one from its start)
            some = copied_to_arrow(answers[lo:hi], "result", type=result.type)
            chunk = pc.replace_with_mask(chunk, pa.array(mask[start:stop]), some)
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
        return pa.nulls(0, arr.type)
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
