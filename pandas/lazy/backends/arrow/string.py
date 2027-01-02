"""Kernels of text held in Arrow."""

from __future__ import annotations

from functools import partial
import re
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas.core.arrays import ArrowExtensionArray
from pandas.lazy.backends import (
    KernelUnavailable,
    register_kernel,
)
from pandas.lazy.backends.arrow.chunks import unsliced
from pandas.lazy.backends.arrow.core import parallel_elementwise
from pandas.lazy.backends.arrow.regex_compat import (
    PythonRows,
    answer_in_python,
    counts_as_eager,
    python_semantics,
)
from pandas.lazy.backends.arrow.regex_tail import cached_split_tail
from pandas.lazy.backends.ledger import (
    copied_to_arrow,
    copied_to_numpy,
)
from pandas.lazy.backends.types import is_text_type
from pandas.lazy.threads import (
    elementwise_pool,
    in_parts,
    on_elementwise_thread,
    threads_for,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from pandas import Series
    from pandas.lazy.backends.types import PyArrowArray


def part_of_text(text: Series, by: str, at: int, limit: int | None) -> Series:
    """The part number ``at`` of each text, split at ``by`` at most ``limit`` times;
    missing where there are fewer."""
    from pandas import Series

    def part(arr: pa.Array) -> pa.Array:
        parts = pc.split_pattern(arr, by, max_splits=limit)
        there = pc.greater(pc.list_value_length(parts), at)
        place = pc.add(parts.offsets[:-1], at)
        return parts.values.take(pc.if_else(there, place, None))

    given = pa.chunked_array(pa.array(text, from_pandas=True))
    if not is_text_type(given.type):  # of no values
        given = given.cast(pa.large_string())
    out = pa.chunked_array(map(part, given.chunks), type=given.type)
    found = ArrowExtensionArray(out)
    return Series(found, index=text.index, name=text.name).astype(text.dtype)


def _on_all_threads(kernel: Callable[..., Any]) -> Callable[..., PyArrowArray]:
    return lambda arr: parallel_elementwise(kernel, arr)


for _name, _kernel in {
    "lower": _on_all_threads(pc.utf8_lower),
    "upper": _on_all_threads(pc.utf8_upper),
    "strip": _on_all_threads(pc.utf8_trim_whitespace),
    "lstrip": _on_all_threads(pc.utf8_ltrim_whitespace),
    "rstrip": _on_all_threads(pc.utf8_rtrim_whitespace),
    "len_bytes": _on_all_threads(pc.binary_length),
    "capitalize": pc.utf8_capitalize,
    "title": pc.utf8_title,
    "swapcase": pc.utf8_swapcase,
    "reverse": pc.utf8_reverse,
    "normalize": pc.utf8_normalize,
    "is_alnum": pc.utf8_is_alnum,
    "is_alpha": pc.utf8_is_alpha,
    "is_decimal": pc.utf8_is_decimal,
    "is_digit": pc.utf8_is_digit,
    "is_lower": pc.utf8_is_lower,
    "is_upper": pc.utf8_is_upper,
    "is_numeric": pc.utf8_is_numeric,
    "is_space": pc.utf8_is_space,
    "is_title": pc.utf8_is_title,
    "repeat": lambda arr, repeats: pc.binary_repeat(arr, repeats),
}.items():
    register_kernel(f"str_{_name}", "arrow")(_kernel)

if hasattr(pc, "utf8_zfill"):  # (else by eager pandas)
    register_kernel("str_zfill", "arrow")(lambda arr, width: pc.utf8_zfill(arr, width))


@register_kernel("str_pad", "arrow")
def arrow_str_pad(
    arr: PyArrowArray, width: int, side: str = "left", fillchar: str = " "
) -> PyArrowArray:
    pads = {"left": pc.utf8_lpad, "right": pc.utf8_rpad, "both": pc.utf8_center}
    return pads[side](arr, width, padding=fillchar)


@register_kernel("str_ljust", "arrow")
def arrow_str_ljust(arr: PyArrowArray, width: int, fillchar: str = " ") -> PyArrowArray:
    return pc.utf8_rpad(arr, width, padding=fillchar)


@register_kernel("str_rjust", "arrow")
def arrow_str_rjust(arr: PyArrowArray, width: int, fillchar: str = " ") -> PyArrowArray:
    return pc.utf8_lpad(arr, width, padding=fillchar)


@register_kernel("str_center", "arrow")
def arrow_str_center(
    arr: PyArrowArray, width: int, fillchar: str = " "
) -> PyArrowArray:
    return pc.utf8_center(arr, width, padding=fillchar)


@register_kernel("str_split", "arrow")
def arrow_str_split(
    arr: PyArrowArray, pattern: str = " ", n: int = -1, regex: bool = False
) -> PyArrowArray:
    """The pieces between the matches of ``pattern``, at most ``n`` splits if n > 0."""
    # pandas treats n <= 0 (and None) as unlimited; only n > 0 caps the splits.
    max_splits = n if n > 0 else None
    if regex:
        return pc.split_pattern_regex(arr, pattern=pattern, max_splits=max_splits)
    return pc.split_pattern(arr, pattern=pattern, max_splits=max_splits)


@register_kernel("str_rsplit", "arrow")
def arrow_str_rsplit(
    arr: PyArrowArray, pattern: str = " ", n: int = -1
) -> PyArrowArray:
    """As ``str_split`` of a text, but the ``n`` splits are counted from the right."""
    if n <= 0:
        return pc.split_pattern(arr, pattern=pattern)
    # (Arrow splits from the left only)
    backwards = pc.split_pattern(
        pc.utf8_reverse(arr), pattern=pattern[::-1], max_splits=n
    )
    pieces = [
        None if row is None else [piece[::-1] for piece in reversed(row)]
        for row in backwards.to_pylist()
    ]
    return pa.array(pieces, backwards.type)


@register_kernel("str_get", "arrow")
def arrow_str_get(arr: PyArrowArray, index: int) -> PyArrowArray:
    """The character at ``index`` (from the end if negative), or missing."""
    # (the last character ends at None, not at 0)
    sliced = pc.utf8_slice_codeunits(arr, index, index + 1 or None)
    return pc.if_else(pc.equal(sliced, ""), pa.scalar(None, type=sliced.type), sliced)


@register_kernel("str_count", "arrow")
def arrow_str_count(
    arr: PyArrowArray,
    pattern: str,
    regex: bool = True,
    python_regex: bool = False,
) -> PyArrowArray:
    """How often ``pattern`` is found (``python_regex``: see ``regex_compat``)."""
    if regex:
        if python_regex and not counts_as_eager(pattern):
            raise KernelUnavailable("a count that Arrow starts again in the text")
        rows, pattern_re2 = _regex_semantics(pattern, python_regex)
        result = pc.count_substring_regex(arr, pattern=pattern_re2)
        if rows is not None:
            compiled = re.compile(pattern)
            result = answer_in_python(
                arr, result, rows, lambda s: len(compiled.findall(s))
            )
        return result
    return pc.count_substring(arr, pattern=pattern)


@register_kernel("str_find", "arrow")
def arrow_str_find(
    arr: PyArrowArray,
    pattern: str,
    start: int = 0,
    end: int | None = None,
    regex: bool = False,
) -> PyArrowArray:
    """The place of the first match of ``pattern``, -1 if there is none."""
    chunked = pa.chunked_array([arr]) if isinstance(arr, pa.Array) else arr
    # (Arrow counts bytes, and searches whole texts for plain text only)
    if not regex and start == 0 and end is None:
        all_ascii = pc.all(
            pc.equal(pc.utf8_length(chunked), pc.binary_length(chunked))
        ).as_py()
        if all_ascii:
            # int64 as eager's (Arrow gives int32 for a string column)
            return pc.find_substring(arr, pattern=pattern).cast(pa.int64())
    raise KernelUnavailable("str_find needs character offsets")


@register_kernel("str_match", "arrow")
def arrow_str_match(
    arr: PyArrowArray,
    pattern: str,
    regex: bool = True,
    python_regex: bool = False,
) -> PyArrowArray:
    """Whether each text begins with a match of ``pattern``."""
    # pandas .str.match is anchored at the start of the string (re.match),
    # whereas Arrow's match_substring[_regex] match anywhere. Anchor to agree.
    if regex:
        rows, pattern_re2 = _regex_semantics(pattern, python_regex)
        result = pc.match_substring_regex(arr, pattern="^(?:" + pattern_re2 + ")")
        if rows is not None:
            compiled = re.compile(pattern)
            result = answer_in_python(
                arr, result, rows, lambda s: compiled.match(s) is not None
            )
        return result
    return pc.starts_with(arr, pattern=pattern)


@register_kernel("str_len", "arrow")
def arrow_str_len(arr: PyArrowArray) -> PyArrowArray:
    """Get string lengths (in characters)."""
    counted = _char_lengths(arr)
    if counted is not None:
        return counted
    return parallel_elementwise(pc.utf8_length, arr)


def _char_lengths(arr: PyArrowArray) -> PyArrowArray | None:
    """``pc.utf8_length`` through the Cython count (bytes less UTF-8
    continuation bytes, pandas/_libs/lazy_string.pyx), split across threads:
    Arrow's kernel decodes each character (~40 ns a URL on one thread).
    The type and the nulls are Arrow's. None for an array of another type."""
    from pandas._libs.lazy_string import utf8_char_lengths

    chunks = _string_chunks(arr)
    if chunks is None:
        return None
    out_chunks = []
    for ch in chunks:
        n = len(ch)
        offsets, data = _string_buffers(ch)
        lengths = np.empty(n, dtype=np.int64)
        in_parts(
            n,
            lambda lo, hi: utf8_char_lengths(offsets, data, lo, hi, lengths),
            _CHAIN_MIN_ROWS,
        )
        out_type = pa.int64() if pa.types.is_large_string(ch.type) else pa.int32()
        mask = copied_to_numpy(ch.is_null(), "mask") if ch.null_count else None
        out_chunks.append(
            copied_to_arrow(
                lengths.astype(out_type.to_pandas_dtype(), copy=False),
                "result",
                mask=mask,
            )
        )
    if isinstance(arr, pa.ChunkedArray):
        return pa.chunked_array(
            out_chunks, type=out_chunks[0].type if out_chunks else pa.int32()
        )
    return out_chunks[0]


@register_kernel("str_contains", "arrow")
def arrow_str_contains(
    arr: PyArrowArray,
    pattern: str,
    *,
    regex: bool = True,
    two_valued: bool | None = None,
    python_regex: bool = False,
) -> PyArrowArray:
    """Check if strings contain pattern.

    ``python_regex``: answer as Python's ``re`` does (see
    ``regex_compat``), for a ``str`` / ``string[pyarrow]`` column."""
    if regex:
        rows, pattern_re2 = _regex_semantics(pattern, python_regex)
        literals = _literal_chain(pattern_re2)
        result = None
        if literals is not None:
            result = _contains_literal_chain(arr, pattern_re2, literals)
        if result is None:
            result = parallel_elementwise(
                lambda a: pc.match_substring_regex(a, pattern_re2), arr
            )
        if rows is not None:
            compiled = re.compile(pattern)
            result = answer_in_python(
                arr, result, rows, lambda s: compiled.search(s) is not None
            )
    else:
        # a literal is a chain of one: the same search, nothing to recheck
        result = None
        if pattern:
            result = _contains_literal_chain(
                arr, re.escape(pattern), [pattern.encode()]
            )
        if result is None:
            result = parallel_elementwise(lambda a: pc.match_substring(a, pattern), arr)
    return _str_predicate(arr, result, two_valued)


def _regex_semantics(pattern: str, python_regex: bool) -> tuple[PythonRows | None, str]:
    """(rows to answer with Python's ``re`` or None, the pattern for RE2);
    raises ``KernelUnavailable`` when eager pandas must answer for the whole
    column."""
    if not python_regex:
        return None, pattern
    semantics = python_semantics(pattern)
    if semantics == "eager":
        raise KernelUnavailable("pattern needs Python's re for every row")
    rows, pattern_re2 = semantics
    return (rows if rows.any_rows() else None), pattern_re2


# the flag with which ``.`` also matches a newline
_ANY_CHARACTER = "(?s)"


_REGEX_META = frozenset(".^$*+?{}[]\\|()")


# rows from which the bytes of texts are read on several threads
_CHAIN_MIN_ROWS = 131_072


def _literal_chain(pattern: str) -> list[bytes] | None:
    """The literals of a regex that is plain text pieces joined by ``.*``
    (after ``(?s)``: by anything, newlines included), else None."""
    pieces = pattern.removeprefix(_ANY_CHARACTER).split(".*")
    if not 1 <= len(pieces) <= 16:
        return None
    if any(not p or _REGEX_META.intersection(p) for p in pieces):
        return None
    return [p.encode("utf-8") for p in pieces]


def _string_buffers(ch: pa.Array) -> tuple[np.ndarray, np.ndarray]:
    """(int64 offsets, uint8 data) of a string / large_string chunk."""
    n = len(ch)
    bufs = ch.buffers()
    if bufs[1] is None:
        offsets = np.zeros(n + 1, dtype=np.int64)
    else:
        off_dtype = np.int64 if pa.types.is_large_string(ch.type) else np.int32
        offsets = np.ascontiguousarray(
            np.frombuffer(bufs[1], dtype=off_dtype)[
                ch.offset : ch.offset + n + 1
            ].astype(np.int64, copy=False)
        )
    data = (
        np.frombuffer(bufs[2], dtype=np.uint8)
        if bufs[2] is not None and len(bufs[2])
        else np.zeros(1, dtype=np.uint8)
    )
    return offsets, data


def _string_chunks(arr: PyArrowArray) -> list[pa.Array] | None:
    """The chunks of a plain string array, or None."""
    chunks = arr.chunks if isinstance(arr, pa.ChunkedArray) else [arr]
    if not all(is_text_type(c.type) for c in chunks):
        return None
    return chunks


def grouped_text_extremes(
    arr: PyArrowArray, codes: np.ndarray, n_groups: int, want_max: bool
) -> PyArrowArray | None:
    """Each group's smallest (``want_max``: largest) value of a string
    column, by byte order (code point order, as Arrow and Python compare
    text), missing for a group with no value: the row of group ``codes[i]``
    (out of ``0..n_groups-1``: dropped). Threads take a share of each
    chunk's rows and the shares are merged. None for a column of another
    type."""
    from pandas._libs.lazy_string import (
        grouped_text_extreme,
        merge_text_extremes,
    )

    chunks = _string_chunks(arr)
    if chunks is None or len(codes) != len(arr):
        return None
    codes = np.ascontiguousarray(codes, dtype=np.int64)
    pieces = []
    base = 0
    for ch in chunks:
        offsets, data = _string_buffers(ch)
        valid = (
            copied_to_numpy(ch.is_valid(), "mask").view(np.uint8)
            if ch.null_count
            else np.zeros(0, dtype=np.uint8)
        )
        pieces.append((offsets, data, valid, codes[base : base + len(ch)], base))
        base += len(ch)
    n_parts = 1
    if not on_elementwise_thread():
        n_parts = threads_for(len(codes), _CHAIN_MIN_ROWS)
    best = np.full((n_parts, n_groups), -1, dtype=np.int64)
    best_ptr = np.zeros((n_parts, n_groups), dtype=np.uint64)
    best_len = np.zeros((n_parts, n_groups), dtype=np.int64)

    def run(part: int) -> None:
        for offsets, data, valid, chunk_codes, row_base in pieces:
            n = len(chunk_codes)
            step = -(-n // n_parts)
            grouped_text_extreme(
                offsets,
                data,
                valid,
                chunk_codes,
                min(part * step, n),
                min((part + 1) * step, n),
                row_base,
                best[part],
                best_ptr[part],
                best_len[part],
                want_max,
            )

    if n_parts > 1:
        list(elementwise_pool().map(run, range(n_parts)))
        merge_text_extremes(best, best_ptr, best_len, want_max)
    else:
        run(0)
    found = best[0]
    taken = arr.take(pa.array(found, mask=found < 0))
    return unsliced(taken)


def _bool_result(arr: PyArrowArray, chunks_out: list[pa.Array]) -> PyArrowArray:
    if isinstance(arr, pa.ChunkedArray):
        return pa.chunked_array(chunks_out, type=pa.bool_())
    return chunks_out[0]


# Kept share (1/N) from which the masked string test reads every row: a
# full scan costs ~4.6 ns/row, a skipped-to row ~100 ns of cache misses.
_MASKED_STRING_DENSE_DIV = 16


def string_literals_mask(
    arr: PyArrowArray, literals: list[str], mask: np.ndarray
) -> np.ndarray | None:
    """``mask & (arr equals one of literals)`` as a new NumPy bool mask, for
    a plain string array, reading only the rows ``mask`` still keeps; None
    when the input is not a plain string array. A null string is False (a
    filter drops it either way)."""
    from pandas._libs.lazy_string import literals_equal_masked

    chunks = _string_chunks(arr)
    if chunks is None or not 1 <= len(literals) <= 16:
        return None
    if not all(isinstance(v, str) for v in literals):
        return None
    encoded = [v.encode("utf-8") for v in literals]
    out = mask.copy().view(np.uint8)
    # most rows still kept: test every row without branching on the mask
    dense = bool(np.count_nonzero(mask) * _MASKED_STRING_DENSE_DIV >= len(mask))
    pos = 0
    for ch in chunks:
        n = len(ch)
        offsets, data = _string_buffers(ch)
        part = out[pos : pos + n]
        if ch.null_count:
            part[copied_to_numpy(ch.is_null(), "mask")] = 0
        test = partial(literals_equal_masked, offsets, data, encoded)
        in_parts(
            n,
            lambda lo, hi: test(lo, hi, part, dense),
            _CHAIN_MIN_ROWS,
        )
        pos += n
    return out.view(bool)


def _contains_literal_chain(
    arr: PyArrowArray, pattern: str, literals: list[bytes]
) -> PyArrowArray | None:
    """``match_substring_regex`` for a literal-chain pattern through the
    Cython search (see pandas/_libs/lazy_string.pyx); None when the input is
    not a plain string array."""
    from pandas._libs.lazy_string import literal_chain_match

    chunks = _string_chunks(arr)
    if chunks is None:
        return None
    dotted = len(literals) > 1 and not pattern.startswith(_ANY_CHARACTER)
    out_chunks = []
    for ch in chunks:
        n = len(ch)
        offsets, data = _string_buffers(ch)
        status = np.zeros(n, dtype=np.uint8)
        in_parts(
            n,
            lambda lo, hi: literal_chain_match(
                offsets, data, literals, lo, hi, status, dotted
            ),
            _CHAIN_MIN_ROWS,
        )
        hit = status == 1
        unsure = np.flatnonzero(status == 2)
        if len(unsure):
            recheck = pc.match_substring_regex(ch.take(unsure), pattern)
            hit[unsure] = copied_to_numpy(recheck, "mask")
        mask = None
        if ch.null_count:
            mask = copied_to_numpy(ch.is_null(), "mask")
        out_chunks.append(copied_to_arrow(hit, "result", type=pa.bool_(), mask=mask))
    return _bool_result(arr, out_chunks)


@register_kernel("str_startswith", "arrow")
def arrow_str_startswith(
    arr: PyArrowArray, pattern: str, *, two_valued: bool | None = None
) -> PyArrowArray:
    """Check if strings start with pattern."""
    result = parallel_elementwise(lambda a: pc.starts_with(a, pattern), arr)
    return _str_predicate(arr, result, two_valued)


@register_kernel("str_endswith", "arrow")
def arrow_str_endswith(
    arr: PyArrowArray, pattern: str, *, two_valued: bool | None = None
) -> PyArrowArray:
    """Check if strings end with pattern."""
    result = parallel_elementwise(lambda a: pc.ends_with(a, pattern), arr)
    return _str_predicate(arr, result, two_valued)


def _str_predicate(
    arr: PyArrowArray, result: PyArrowArray, two_valued: bool | None
) -> PyArrowArray:
    """A ``str`` column's predicate is False for a missing value, as eager's
    NumPy bool; ``string`` and ArrowDtype strings keep the null.

    ``two_valued`` is the column's semantics when the caller knows its
    dtype; without it a ``large_string`` column is taken to be ``str``.
    """
    if two_valued is None:
        two_valued = pa.types.is_large_string(arr.type)
    if two_valued and result.null_count:
        return pc.fill_null(result, False)
    return result


@register_kernel("str_replace", "arrow")
def arrow_str_replace(
    arr: PyArrowArray,
    pattern: str,
    replacement: str,
    *,
    regex: bool = True,
    python_regex: bool = False,
) -> PyArrowArray:
    """Replace pattern in strings (``python_regex``: see ``arrow_str_contains``)."""
    if regex:
        if python_regex and r"\g<" in replacement:
            raise KernelUnavailable("named group reference in the replacement")
        rows, pattern_re2 = _regex_semantics(pattern, python_regex)
        tail = cached_split_tail(pattern_re2, replacement)
        if tail is not None:
            result = parallel_elementwise(tail.apply, arr)
        else:
            result = parallel_elementwise(
                lambda a: pc.replace_substring_regex(a, pattern_re2, replacement), arr
            )
        if rows is not None:
            compiled = re.compile(pattern)
            result = answer_in_python(
                arr, result, rows, lambda s: compiled.sub(replacement, s)
            )
        return result
    return parallel_elementwise(
        lambda a: pc.replace_substring(a, pattern, replacement), arr
    )


@register_kernel("str_slice", "arrow")
def arrow_str_slice(
    arr: PyArrowArray,
    *,
    start: int | None = None,
    stop: int | None = None,
) -> PyArrowArray:
    """Slice strings."""
    start = start or 0
    if stop is None:
        return parallel_elementwise(lambda a: pc.utf8_slice_codeunits(a, start), arr)
    # utf8_slice_codeunits' third positional arg is the stop index, not a
    # length -- passing (stop - start) truncated every slice.
    return parallel_elementwise(lambda a: pc.utf8_slice_codeunits(a, start, stop), arr)
