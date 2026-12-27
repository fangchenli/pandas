"""
Core Arrow kernel implementations.

This module contains basic operations:
- String operations (major performance wins over pandas)
- Null handling: is_null, is_not_null, fill_null
- Arithmetic: add, subtract, multiply, divide, etc.
- Comparison: equal, not_equal, less, greater, etc.
- Logical: and, or, invert
- Aggregation: sum, mean, min, max, count, std, var
- Filter, sort, take, unique operations
- Cast/type conversion
- If-else / case-when operations
"""

from __future__ import annotations

import re
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas.lazy.backends import (
    KernelUnavailable,
    register_kernel,
)
from pandas.lazy.backends.arrow.chunks import (
    one_chunk,
    take_numbers,
)
from pandas.lazy.backends.arrow.regex_compat import (
    PythonRows,
    answer_in_python,
    python_semantics,
)
from pandas.lazy.backends.arrow.regex_tail import cached_split_tail
from pandas.lazy.backends.arrow.text_sort import text_order
from pandas.lazy.backends.convert import (
    in_one_piece,
    mask_nan_to_null,
)
from pandas.lazy.threads import (
    elementwise_pool,
    on_elementwise_thread,
    thread_count,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Sequence,
    )

    from pandas.lazy.backends.types import PyArrowArray


# String Operations (Major performance wins over pandas)
# =============================================================================


@register_kernel("str_lower", "arrow")
def arrow_str_lower(arr: PyArrowArray) -> PyArrowArray:
    """Convert strings to lowercase."""
    return parallel_elementwise(pc.utf8_lower, arr)


@register_kernel("str_upper", "arrow")
def arrow_str_upper(arr: PyArrowArray) -> PyArrowArray:
    """Convert strings to uppercase."""
    return parallel_elementwise(pc.utf8_upper, arr)


@register_kernel("str_len", "arrow")
def arrow_str_len(arr: PyArrowArray) -> PyArrowArray:
    """Get string lengths (in characters)."""
    counted = _char_lengths(arr)
    if counted is not None:
        return counted
    return parallel_elementwise(pc.utf8_length, arr)


@register_kernel("str_len_bytes", "arrow")
def arrow_str_len_bytes(arr: PyArrowArray) -> PyArrowArray:
    """Get string lengths in bytes."""
    return parallel_elementwise(pc.binary_length, arr)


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
        _run_rows(lambda lo, hi: utf8_char_lengths(offsets, data, lo, hi, lengths), n)
        out_type = pa.int64() if pa.types.is_large_string(ch.type) else pa.int32()
        mask = ch.is_null().to_numpy(zero_copy_only=False) if ch.null_count else None
        out_chunks.append(
            pa.array(lengths.astype(out_type.to_pandas_dtype(), copy=False), mask=mask)
        )
    if isinstance(arr, pa.ChunkedArray):
        return pa.chunked_array(
            out_chunks, type=out_chunks[0].type if out_chunks else pa.int32()
        )
    return out_chunks[0]


@register_kernel("str_strip", "arrow")
def arrow_str_strip(arr: PyArrowArray) -> PyArrowArray:
    """Strip whitespace from both ends."""
    return parallel_elementwise(pc.utf8_trim_whitespace, arr)


@register_kernel("str_lstrip", "arrow")
def arrow_str_lstrip(arr: PyArrowArray) -> PyArrowArray:
    """Strip whitespace from left."""
    return parallel_elementwise(pc.utf8_ltrim_whitespace, arr)


@register_kernel("str_rstrip", "arrow")
def arrow_str_rstrip(arr: PyArrowArray) -> PyArrowArray:
    """Strip whitespace from right."""
    return parallel_elementwise(pc.utf8_rtrim_whitespace, arr)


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
# rows per thread task of the literal-chain search
_CHAIN_MIN_ROWS = 65_536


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
    if not all(
        pa.types.is_string(c.type) or pa.types.is_large_string(c.type) for c in chunks
    ):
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
            ch.is_valid().to_numpy(zero_copy_only=False).view(np.uint8)
            if ch.null_count
            else np.zeros(0, dtype=np.uint8)
        )
        pieces.append((offsets, data, valid, codes[base : base + len(ch)], base))
        base += len(ch)
    n_parts = thread_count()
    if n_parts < 2 or len(codes) < 2 * _CHAIN_MIN_ROWS or on_elementwise_thread():
        n_parts = 1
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
    return in_one_piece(taken) if isinstance(taken, pa.ChunkedArray) else taken


def _run_rows(kernel: Callable[..., Any], n: int) -> None:
    """``kernel(lo, hi)`` over row ranges of ``0..n``, on the elementwise
    pool when large (not from inside the pool: waiting on it there can
    deadlock)."""
    if n > 0 and n >= 2 * _CHAIN_MIN_ROWS and not on_elementwise_thread():
        pool = elementwise_pool()
        step = max(_CHAIN_MIN_ROWS, -(-n // pool._max_workers))
        list(pool.map(lambda lo: kernel(lo, min(lo + step, n)), range(0, n, step)))
    else:
        kernel(0, n)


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
            part[ch.is_null().to_numpy(zero_copy_only=False)] = 0
        _run_rows(
            lambda lo, hi, offsets=offsets, data=data, part=part: literals_equal_masked(
                offsets, data, encoded, lo, hi, part, dense
            ),
            n,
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
        _run_rows(
            lambda lo, hi: literal_chain_match(
                offsets, data, literals, lo, hi, status, dotted
            ),
            n,
        )
        hit = status == 1
        unsure = np.flatnonzero(status == 2)
        if len(unsure):
            recheck = pc.match_substring_regex(ch.take(unsure), pattern)
            hit[unsure] = recheck.to_numpy(zero_copy_only=False)
        mask = None
        if ch.null_count:
            mask = ch.is_null().to_numpy(zero_copy_only=False)
        out_chunks.append(pa.array(hit, type=pa.bool_(), mask=mask))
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


# =============================================================================
# Null Operations (Native Arrow support)
# =============================================================================


@register_kernel("is_null", "arrow")
def arrow_is_null(arr: PyArrowArray) -> PyArrowArray:
    """Check for null values.

    pandas treats NaN as null (``pd.isna(np.nan)`` is True), but Arrow's
    ``pc.is_null`` distinguishes NaN from null by default. A float NaN — e.g.
    the way an unmatched integer key surfaces after a left join — would be
    missed without ``nan_is_null=True``, breaking the left-join + ``is_null``
    anti-join idiom whenever the frame is Arrow-backed.
    """
    return pc.is_null(arr, nan_is_null=True)


@register_kernel("is_not_null", "arrow")
def arrow_is_not_null(arr: PyArrowArray) -> PyArrowArray:
    """Check for non-null values (NaN counts as null, matching pandas)."""
    return pc.invert(pc.is_null(arr, nan_is_null=True))


@register_kernel("fill_null", "arrow")
def arrow_fill_null(arr: PyArrowArray, fill_value: Any) -> PyArrowArray:
    """Fill null values with a scalar or array."""
    if pa.types.is_dictionary(arr.type) and not isinstance(
        fill_value, (pa.Array, pa.ChunkedArray)
    ):
        if isinstance(arr, pa.ChunkedArray):
            return pa.chunked_array(
                [_fill_dictionary_nulls(c, fill_value) for c in arr.chunks],
                type=arr.type,
            )
        return _fill_dictionary_nulls(arr, fill_value)
    return pc.fill_null(arr, fill_value)


def _fill_dictionary_nulls(arr: pa.DictionaryArray, value: Any) -> pa.Array:
    """A categorical's missing rows as ``value``, its dictionary kept in its
    order (a category's place is its sort order; Arrow's ``fill_null``
    builds the dictionary anew in order of appearance). A value that is not
    a category is left to Arrow."""
    if not arr.null_count:
        return arr
    if isinstance(value, pa.Scalar):
        value = value.as_py()
    try:
        found = pc.index(arr.dictionary, pa.scalar(value, arr.dictionary.type))
    except (pa.ArrowInvalid, pa.ArrowTypeError, TypeError):
        found = None
    if found is None or found.as_py() < 0:
        return pc.fill_null(arr, value)
    filled = pc.fill_null(arr.indices.cast(pa.int64()), found.as_py())
    return pa.DictionaryArray.from_arrays(
        filled.cast(arr.type.index_type), arr.dictionary, ordered=arr.type.ordered
    )


@register_kernel("coalesce", "arrow")
def arrow_coalesce(*arrays: PyArrowArray) -> PyArrowArray:
    """Return first non-null value from arrays."""
    return pc.coalesce(*arrays)


# Arrow's elementwise kernels run on one thread per call; a large input is
# split into row slices (zero-copy) evaluated in a pool (the kernels release
# the GIL) and the results joined as chunks of one ChunkedArray. Morsel-sized
# inputs from the parallel pipeline engine stay below the threshold, so this
# never nests inside an already-parallel stage. Measured on TPC-H SF-1:
# string ``isin``/``==`` over 6M-row columns (q12, q19).
_PARALLEL_ELEMENTWISE_MIN_ROWS = 1_000_000


def parallel_elementwise(func: Callable[..., Any], *operands: Any) -> PyArrowArray:
    """``func(*operands)`` for an elementwise Arrow kernel, split by rows
    across threads when the array operands are large. Scalars and
    non-Arrow operands are passed to every slice unchanged."""
    arrays = [op for op in operands if isinstance(op, (pa.Array, pa.ChunkedArray))]
    n_threads = thread_count()
    if (
        not arrays
        or n_threads < 2
        or len(arrays[0]) < _PARALLEL_ELEMENTWISE_MIN_ROWS
        # not from inside the pool: waiting on it there can deadlock
        or on_elementwise_thread()
        or any(len(a) != len(arrays[0]) for a in arrays)
    ):
        return func(*operands)
    n = len(arrays[0])
    step = -(-n // n_threads)

    def run(lo: Any) -> PyArrowArray:
        return func(
            *(
                op.slice(lo, step)
                if isinstance(op, (pa.Array, pa.ChunkedArray))
                else op
                for op in operands
            )
        )

    results = list(elementwise_pool().map(run, range(0, n, step)))
    if not all(isinstance(r, (pa.Array, pa.ChunkedArray)) for r in results):
        return func(*operands)  # not elementwise after all
    chunks: list[pa.Array] = []
    for r in results:
        chunks.extend(r.chunks if isinstance(r, pa.ChunkedArray) else [r])
    return pa.chunked_array(chunks, type=results[0].type)


def _to_the_nanosecond(
    values: Sequence[object], stored: pa.DataType, inferred: pa.Array
) -> pa.Array:
    """The times that a column of type ``stored`` can hold. (Arrow infers
    microseconds and drops the rest of a ``Timestamp``.)"""
    if (stored.tz is None) != (inferred.type.tz is None):
        return inferred
    if stored.unit != "ns":
        values = [value for value in values if not getattr(value, "nanosecond", 0)]
    return pa.array(values, type=pa.timestamp("ns", stored.tz)).cast(stored)


@register_kernel("isin", "arrow")
def arrow_isin(arr: PyArrowArray, *, values: list[Any]) -> PyArrowArray:
    """
    Check if values are contained in a set of values.

    Parameters
    ----------
    arr : PyArrowArray
        Input array.
    values : list
        Set of values to check membership against.

    Returns
    -------
    PyArrowArray
        Boolean array indicating membership.
    """
    # Convert values list to Arrow array for is_in
    # an empty list has no type of its own (Arrow infers null, which is_in
    # refuses against a typed column)
    value_set = pa.array(values) if len(values) else pa.array([], type=arr.type)
    if pa.types.is_timestamp(value_set.type) and pa.types.is_timestamp(arr.type):
        if any(getattr(value, "nanosecond", 0) for value in values):
            value_set = _to_the_nanosecond(values, arr.type, value_set)
    return parallel_elementwise(lambda a: pc.is_in(a, value_set), arr)


# =============================================================================
# Arithmetic Operations
# =============================================================================


def _is_string_type(val: Any) -> bool:
    """Check if value is a string type (Arrow array, scalar, or Python str)."""
    if isinstance(val, str):
        return True
    if isinstance(val, (pa.Array, pa.ChunkedArray)):
        return pa.types.is_string(val.type) or pa.types.is_large_string(val.type)
    if isinstance(val, pa.Scalar):
        return pa.types.is_string(val.type) or pa.types.is_large_string(val.type)
    return False


def _get_string_type(val: Any) -> pa.DataType | None:
    """Get the string type of a value, or None if not string."""
    if isinstance(val, (pa.Array, pa.ChunkedArray)):
        if pa.types.is_large_string(val.type):
            return pa.large_string()
        if pa.types.is_string(val.type):
            return pa.string()
    if isinstance(val, pa.Scalar):
        if pa.types.is_large_string(val.type):
            return pa.large_string()
        if pa.types.is_string(val.type):
            return pa.string()
    return None


def _to_string_scalar(val: Any, target_type: pa.DataType) -> Any:
    """Convert a value to a string scalar of the target type."""
    if isinstance(val, str):
        return pa.scalar(val, type=target_type)
    if isinstance(val, pa.Scalar):
        if val.type == target_type:
            return val
        return val.cast(target_type)
    if isinstance(val, (pa.Array, pa.ChunkedArray)):
        if val.type == target_type:
            return val
        return val.cast(target_type)
    # Try to create a scalar from the value
    return pa.scalar(str(val), type=target_type)


@register_kernel("add", "arrow")
def arrow_add(left: PyArrowArray, right: PyArrowArray | float | int) -> PyArrowArray:
    """Add two arrays or array and scalar.

    For string types, performs concatenation using binary_join_element_wise.
    """
    # Check if either operand is a string type
    left_is_string = _is_string_type(left)
    right_is_string = _is_string_type(right)

    if left_is_string or right_is_string:
        # String concatenation
        # Determine target type (prefer large_string if either uses it)
        left_type = _get_string_type(left)
        right_type = _get_string_type(right)

        # Default to large_string (pandas Arrow strings use this)
        if left_type == pa.large_string() or right_type == pa.large_string():
            target_type = pa.large_string()
        elif left_type == pa.string() or right_type == pa.string():
            target_type = pa.string()
        else:
            # Both are Python strings, use large_string by default
            target_type = pa.large_string()

        # Convert both to target type
        left_conv = _to_string_scalar(left, target_type)
        right_conv = _to_string_scalar(right, target_type)

        # Empty separator for concatenation
        sep = pa.scalar("", type=target_type)

        return pc.binary_join_element_wise(left_conv, right_conv, sep)

    # Numeric addition
    return pc.add(left, right)


@register_kernel("subtract", "arrow")
def arrow_subtract(
    left: PyArrowArray, right: PyArrowArray | float | int
) -> PyArrowArray:
    """Subtract two arrays or array and scalar."""
    return pc.subtract(left, right)


@register_kernel("multiply", "arrow")
def arrow_multiply(
    left: PyArrowArray, right: PyArrowArray | float | int
) -> PyArrowArray:
    """Multiply two arrays or array and scalar."""
    return pc.multiply(left, right)


def _is_int_arrow(x: Any) -> bool:
    return isinstance(x, (pa.Array, pa.ChunkedArray)) and pa.types.is_integer(x.type)


def _both_integer(left: Any, right: Any) -> bool:
    def _int(x: Any) -> bool:
        return _is_int_arrow(x) or (isinstance(x, int) and not isinstance(x, bool))

    return _int(left) and _int(right)


def _as_float64(x: Any) -> Any:
    return pc.cast(x, pa.float64(), safe=False) if _is_int_arrow(x) else float(x)


@register_kernel("divide", "arrow")
def arrow_divide(left: PyArrowArray, right: PyArrowArray | float | int) -> PyArrowArray:
    """True-divide two arrays or array and scalar."""
    # pc.divide truncates int / int (and raises on a zero divisor), so both
    # operands go to float64 first, as ``ArrowExtensionArray.__truediv__``
    # does (GH 56645).
    if _both_integer(left, right):
        left, right = _as_float64(left), _as_float64(right)
    return pc.divide(left, right)


def _true_floor_quotient(left: Any, right: Any) -> PyArrowArray:
    """floor(left / right) rounded toward -inf (pandas), not toward zero.

    pc.divide truncates toward zero for integer operands and pc.floor on an
    integer is a no-op, so the division is done in float to make floor a real
    floor. Casting the dividend to float is enough to float-promote the result.
    """
    dividend = pc.cast(left, pa.float64()) if _is_int_arrow(left) else left
    return pc.floor(pc.divide(dividend, right))


def _signed_operand(x: object) -> bool:
    """A signed Arrow integer array or a Python int in the int64 range."""
    if isinstance(x, (pa.Array, pa.ChunkedArray)):
        return pa.types.is_signed_integer(x.type)
    return (
        isinstance(x, (int, np.integer))
        and not isinstance(x, (bool, np.bool_))
        and -(1 << 63) <= int(x) < (1 << 63)
    )


def _integer_floor_divmod(
    left: PyArrowArray | int, right: PyArrowArray | int
) -> tuple[PyArrowArray, PyArrowArray]:
    """Exact floor quotient and remainder of signed integers, in int64
    (through float, values past 2**53 lost digits or failed the cast). A
    division by zero is missing in both."""
    a = pc.cast(left, pa.int64()) if not isinstance(left, int) else left
    b = pc.cast(right, pa.int64()) if not isinstance(right, int) else right
    if isinstance(b, int):
        if b == 0:
            n = len(a) if not isinstance(a, int) else 1
            empty = pa.nulls(n, pa.int64())
            return empty, empty
        zero = None
        safe = b
    else:
        zero = pc.equal(b, 0)
        safe = pc.if_else(zero, 1, b)
    quotient = pc.divide(a, safe)  # truncates toward zero
    remainder = pc.subtract(a, pc.multiply(quotient, safe))
    if isinstance(safe, int) and safe > 0 and not isinstance(a, int):
        lowest = pc.min(a).as_py()
        if lowest is None or lowest >= 0:
            return quotient, remainder  # (truncated is floored)
    # floor: one less where the remainder and the divisor differ in sign
    behind = pc.and_(
        pc.not_equal(remainder, 0),
        pc.not_equal(pc.less(remainder, 0), pc.less(safe, 0)),
    )
    quotient = pc.subtract(quotient, pc.cast(behind, pa.int64()))
    remainder = pc.if_else(behind, pc.add(remainder, safe), remainder)
    if zero is not None:
        missing = pa.scalar(None, pa.int64())
        quotient = pc.if_else(zero, missing, quotient)
        remainder = pc.if_else(zero, missing, remainder)
    return quotient, remainder


@register_kernel("floor_divide", "arrow")
def arrow_floor_divide(
    left: PyArrowArray, right: PyArrowArray | float | int
) -> PyArrowArray:
    """Floor divide two arrays or array and scalar (rounds toward -inf)."""
    if _signed_operand(left) and _signed_operand(right):
        quotient, _ = _integer_floor_divmod(left, right)
        target = left.type if _is_int_arrow(left) else pa.int64()
        return pc.cast(quotient, target)
    result = _true_floor_quotient(left, right)
    # int // int -> int in pandas, in the left operand's type (int64 for a
    # Python int on the left), as ``ArrowExtensionArray.__floordiv__`` does.
    if _both_integer(left, right):
        target = left.type if _is_int_arrow(left) else pa.int64()
        result = pc.cast(result, target)
    return result


@register_kernel("modulo", "arrow")
def arrow_modulo(left: PyArrowArray, right: PyArrowArray | float | int) -> PyArrowArray:
    """Modulo of two arrays or array and scalar (result follows sign of divisor)."""
    # a % b = a - floor(a / b) * b, with floor toward -inf so the sign follows
    # the divisor (pandas semantics), unlike a truncating integer divide.
    if _signed_operand(left) and _signed_operand(right):
        _, remainder = _integer_floor_divmod(left, right)
        return remainder
    quotient = _true_floor_quotient(left, right)
    result = pc.subtract(left, pc.multiply(quotient, right))
    if _both_integer(left, right):
        result = pc.cast(result, pa.int64())
    return result


@register_kernel("power", "arrow")
def arrow_power(left: PyArrowArray, right: PyArrowArray | float | int) -> PyArrowArray:
    """Raise array to power."""
    return pc.power(left, right)


@register_kernel("negate", "arrow")
def arrow_negate(arr: PyArrowArray) -> PyArrowArray:
    """Negate array."""
    return pc.negate(arr)


@register_kernel("abs", "arrow")
def arrow_abs(arr: PyArrowArray) -> PyArrowArray:
    """Absolute value."""
    return pc.abs(arr)


# =============================================================================
# Comparison Operations
# =============================================================================


def _two_valued_operand(*operands: Any) -> bool:
    """Whether a comparison has eager NumPy-bool semantics, by Arrow type.

    The fallback when the caller does not pass ``two_valued`` (the dtype
    decides; ``string[pyarrow]`` stores ``large_string`` too). A ``str``
    column (``large_string``) or a categorical (dictionary) compares to a
    NumPy bool in eager, a missing value comparing False (``!=``: True).
    Other Arrow columns are ArrowDtype, whose comparisons keep Kleene nulls.
    """
    for op in operands:
        t = getattr(op, "type", None)
        if isinstance(t, pa.DataType) and (
            pa.types.is_large_string(t) or pa.types.is_dictionary(t)
        ):
            return True
    return False


def _compare(
    func: Callable[..., Any],
    left: PyArrowArray,
    right: Any,
    missing: bool = False,
    two_valued: bool | None = None,
) -> PyArrowArray:
    result = parallel_elementwise(func, left, right)
    if two_valued is None:
        two_valued = _two_valued_operand(left, right)
    if two_valued and result.null_count:
        result = pc.fill_null(result, missing)
    return result


def _order_compare(
    func: Callable[..., Any],
    left: PyArrowArray,
    right: Any,
    two_valued: bool | None = None,
) -> PyArrowArray:
    if any(
        isinstance(getattr(op, "type", None), pa.DataType)
        and pa.types.is_dictionary(op.type)
        for op in (left, right)
    ):
        # eager compares an ordered categorical by its category order, and
        # raises for an unordered one
        raise KernelUnavailable("categorical ordering comparison")
    return _compare(func, left, right, two_valued=two_valued)


@register_kernel("equal", "arrow")
def arrow_equal(
    left: PyArrowArray,
    right: PyArrowArray | float | int | str,
    *,
    two_valued: bool | None = None,
) -> PyArrowArray:
    """Check equality."""
    return _compare(pc.equal, left, right, two_valued=two_valued)


@register_kernel("not_equal", "arrow")
def arrow_not_equal(
    left: PyArrowArray,
    right: PyArrowArray | float | int | str,
    *,
    two_valued: bool | None = None,
) -> PyArrowArray:
    """Check inequality."""
    return _compare(pc.not_equal, left, right, missing=True, two_valued=two_valued)


@register_kernel("less", "arrow")
def arrow_less(
    left: PyArrowArray,
    right: PyArrowArray | float | int,
    *,
    two_valued: bool | None = None,
) -> PyArrowArray:
    """Check less than."""
    return _order_compare(pc.less, left, right, two_valued)


@register_kernel("less_equal", "arrow")
def arrow_less_equal(
    left: PyArrowArray,
    right: PyArrowArray | float | int,
    *,
    two_valued: bool | None = None,
) -> PyArrowArray:
    """Check less than or equal."""
    return _order_compare(pc.less_equal, left, right, two_valued)


@register_kernel("greater", "arrow")
def arrow_greater(
    left: PyArrowArray,
    right: PyArrowArray | float | int,
    *,
    two_valued: bool | None = None,
) -> PyArrowArray:
    """Check greater than."""
    return _order_compare(pc.greater, left, right, two_valued)


@register_kernel("greater_equal", "arrow")
def arrow_greater_equal(
    left: PyArrowArray,
    right: PyArrowArray | float | int,
    *,
    two_valued: bool | None = None,
) -> PyArrowArray:
    """Check greater than or equal."""
    return _order_compare(pc.greater_equal, left, right, two_valued)


# =============================================================================
# Logical Operations
# =============================================================================


@register_kernel("and_", "arrow")
def arrow_and(left: PyArrowArray, right: PyArrowArray) -> PyArrowArray:
    """Logical AND, with Kleene null logic as pandas' nullable booleans."""
    return pc.and_kleene(left, right)


@register_kernel("or_", "arrow")
def arrow_or(left: PyArrowArray, right: PyArrowArray) -> PyArrowArray:
    """Logical OR, with Kleene null logic as pandas' nullable booleans."""
    return pc.or_kleene(left, right)


@register_kernel("invert", "arrow")
def arrow_invert(arr: PyArrowArray) -> PyArrowArray:
    """Logical NOT."""
    return pc.invert(arr)


# =============================================================================
# Aggregation Operations
# =============================================================================
# All scalar aggregations apply mask_nan_to_null first: pandas treats NaN
# as missing (skipna), while Arrow only skips nulls.


def _skipna(arr: PyArrowArray) -> PyArrowArray:

    return mask_nan_to_null(arr)


@register_kernel("sum", "arrow")
def arrow_sum(arr: PyArrowArray) -> float:
    """Sum of array elements."""
    result = pc.sum(_skipna(arr), min_count=0)
    return result.as_py()


@register_kernel("mean", "arrow")
def arrow_mean(arr: PyArrowArray) -> float:
    """Mean of array elements."""
    result = pc.mean(_skipna(arr))
    return result.as_py()


@register_kernel("min", "arrow")
def arrow_min(arr: PyArrowArray) -> Any:
    """Minimum of array elements."""
    if pa.types.is_dictionary(arr.type):
        # eager takes an ordered categorical's min in category order (and
        # raises for an unordered one); Arrow has no dictionary min
        raise KernelUnavailable("categorical min")
    result = pc.min(_skipna(arr))
    return result.as_py()


@register_kernel("max", "arrow")
def arrow_max(arr: PyArrowArray) -> Any:
    """Maximum of array elements."""
    if pa.types.is_dictionary(arr.type):
        # eager takes an ordered categorical's max in category order (and
        # raises for an unordered one); Arrow has no dictionary max
        raise KernelUnavailable("categorical max")
    result = pc.max(_skipna(arr))
    return result.as_py()


@register_kernel("count", "arrow")
def arrow_count(arr: PyArrowArray) -> int:
    """Count non-null (and non-NaN, matching pandas) elements."""
    result = pc.count(_skipna(arr))
    return result.as_py()


@register_kernel("std", "arrow")
def arrow_std(arr: PyArrowArray, *, ddof: int = 1) -> float:
    """Standard deviation."""
    result = pc.stddev(_skipna(arr), ddof=ddof)
    return result.as_py()


@register_kernel("var", "arrow")
def arrow_var(arr: PyArrowArray, *, ddof: int = 1) -> float:
    """Variance."""
    result = pc.variance(_skipna(arr), ddof=ddof)
    return result.as_py()


@register_kernel("n_unique", "arrow")
def arrow_n_unique(arr: PyArrowArray) -> int:
    """Count unique values, excluding nulls (pandas nunique dropna=True)."""
    # len(pc.unique(arr)) counts null (and NaN) as a distinct value, which is
    # an off-by-one vs pandas nunique.
    if pa.types.is_floating(arr.type):
        arr = pc.add(arr, pa.scalar(0.0, arr.type))  # -0.0 is 0.0
        found = pc.count_distinct(arr, mode="only_valid").as_py()
        return found - bool(pc.any(pc.is_nan(arr)).as_py())  # (NaN is missing)
    if pa.types.is_dictionary(arr.type):
        return pc.count_distinct(arr, mode="only_valid").as_py()
    # (no NaN outside floats) unique, less the null, is about twice as fast
    # as count_distinct (20K strings: 0.6 against 1.0 ms)
    return len(pc.unique(arr)) - (1 if arr.null_count else 0)


@register_kernel("median", "arrow")
def arrow_median(arr: PyArrowArray) -> float:
    """Median of array elements (exact, skipping nulls/NaN)."""
    # pc.approximate_median is a t-digest approximation; pandas median is
    # exact. pc.quantile is exact and skips nulls and NaN, so the column stays
    # in Arrow.
    result = pc.quantile(arr, q=0.5, interpolation="linear").to_pylist()
    if not result or result[0] is None:
        return float("nan")
    return float(result[0])


@register_kernel("any", "arrow")
def arrow_any(arr: PyArrowArray) -> bool:
    """Check if any element is True/truthy, nulls skipped: False with no
    value (eager's answer; Arrow's default ``min_count`` gives null)."""
    result = pc.any(arr, min_count=0)
    return result.as_py()


@register_kernel("all", "arrow")
def arrow_all(arr: PyArrowArray) -> bool:
    """Check if all elements are True/truthy, nulls skipped: True with no
    value, as in eager."""
    result = pc.all(arr, min_count=0)
    return result.as_py()


@register_kernel("quantile", "arrow")
def arrow_quantile(
    arr: PyArrowArray, q: float = 0.5, interpolation: str = "linear"
) -> Any:
    """
    Compute quantile of array elements.

    Parameters
    ----------
    arr : PyArrowArray
        Input array.
    q : float, default 0.5
        Quantile to compute (0.0 to 1.0).
    interpolation : str, default "linear"
        Interpolation method.

    Returns
    -------
    scalar
        Quantile value.
    """
    result = pc.quantile(arr, q=q, interpolation=interpolation)
    # pc.quantile returns an array; get the first element
    if hasattr(result, "__len__") and len(result) > 0:
        return result[0].as_py()
    return result.as_py() if hasattr(result, "as_py") else result


@register_kernel("product", "arrow")
def arrow_product(arr: PyArrowArray) -> Any:
    """Product of array elements."""
    result = pc.product(arr)
    return result.as_py()


@register_kernel("first", "arrow")
def arrow_first(arr: PyArrowArray) -> Any:
    """Get first non-null value."""
    # Find first non-null
    if len(arr) == 0:
        return None
    for i in range(len(arr)):
        val = arr[i]
        if val.is_valid:
            return val.as_py()
    return None


@register_kernel("last", "arrow")
def arrow_last(arr: PyArrowArray) -> Any:
    """Get last non-null value."""
    if len(arr) == 0:
        return None
    for i in range(len(arr) - 1, -1, -1):
        val = arr[i]
        if val.is_valid:
            return val.as_py()
    return None


# =============================================================================
# Filter Operation
# =============================================================================


@register_kernel("filter", "arrow")
def arrow_filter(arr: PyArrowArray, mask: PyArrowArray) -> PyArrowArray:
    """Filter array by boolean mask."""
    return pc.filter(arr, mask)


# =============================================================================
# Sort Operations
# =============================================================================


@register_kernel("sort_indices", "arrow")
def arrow_sort_indices(
    arr: PyArrowArray,
    *,
    descending: bool = False,
    null_placement: str = "at_end",
) -> PyArrowArray:
    """
    Return indices that would sort the array.

    Parameters
    ----------
    arr : PyArrowArray
        Array to sort.
    descending : bool, default False
        Sort in descending order.
    null_placement : str, default "at_end"
        Where to place nulls: "at_start" or "at_end".

    Returns
    -------
    PyArrowArray
        Indices that would sort the array.
    """
    if null_placement == "at_end":
        rows = text_order(arr, descending)
        if rows is not None:
            return pa.array(rows)
    return pc.sort_indices(
        arr,
        sort_keys=[("", "descending" if descending else "ascending")],
        null_placement=null_placement,
    )


@register_kernel("array_sort_indices", "arrow")
def arrow_array_sort_indices(
    arr: PyArrowArray,
    *,
    order: str = "ascending",
    null_placement: str = "at_end",
) -> PyArrowArray:
    """
    Return indices that would sort the array (simpler API).

    Parameters
    ----------
    arr : PyArrowArray
        Array to sort.
    order : str, default "ascending"
        Sort order: "ascending" or "descending".
    null_placement : str, default "at_end"
        Where to place nulls: "at_start" or "at_end".

    Returns
    -------
    PyArrowArray
        Indices that would sort the array.
    """
    if null_placement == "at_end":
        rows = text_order(arr, order == "descending")
        if rows is not None:
            return pa.array(rows)
    return pc.array_sort_indices(arr, order=order, null_placement=null_placement)


# =============================================================================
# Take/Gather Operations
# =============================================================================


@register_kernel("take", "arrow")
def arrow_take(
    arr: PyArrowArray,
    indices: PyArrowArray | np.ndarray,
) -> PyArrowArray:
    """
    Select elements from array by indices.

    Parameters
    ----------
    arr : PyArrowArray
        Source array.
    indices : PyArrowArray or np.ndarray
        Indices to select.

    Returns
    -------
    PyArrowArray
        Elements at the specified indices.
    """
    if isinstance(arr, pa.ChunkedArray) and arr.num_chunks > 1:
        taken = _take_chunked(arr, indices)
        if taken is not None:
            return taken
    if isinstance(indices, np.ndarray):
        indices = pa.array(indices)
    return pc.take(arr, indices)


def _take_chunked(
    arr: pa.ChunkedArray, indices: PyArrowArray | np.ndarray
) -> pa.ChunkedArray | None:
    """``pc.take`` of a chunked array chunk by chunk: Arrow's joins the
    chunks into one array first, copying every value (1.5 s for 9,000 rows
    of 20M titles read from Parquet, or an offset overflow). None for
    indices it does not take (missing ones, out of range)."""
    if isinstance(indices, (pa.Array, pa.ChunkedArray)):
        if indices.null_count:
            return None
        indices = indices.to_numpy()
    idx = np.asarray(indices)
    if idx.dtype.kind not in "iu" or idx.ndim != 1:
        return None
    taken = take_numbers(arr, idx.astype(np.int64, copy=False))
    if taken is not None:
        return taken
    n = len(arr)
    if len(idx) and (idx.min() < 0 or idx.max() >= n):
        return None
    idx = idx.astype(np.int64, copy=False)
    lengths = np.fromiter((len(c) for c in arr.chunks), np.int64, arr.num_chunks)
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    owner = np.searchsorted(starts, idx, side="right") - 1
    ordered = len(idx) < 2 or bool((owner[1:] >= owner[:-1]).all())
    if not ordered and 2 * len(idx) >= n and arr.nbytes < 2**31:
        # most rows, in another order: joining the chunks is less work than
        # gathering twice
        return pa.chunked_array([pc.take(one_chunk(arr), pa.array(idx))])
    order = None if ordered else np.argsort(owner, kind="stable")
    by_chunk = owner if order is None else owner[order]
    rows = idx if order is None else idx[order]
    bounds = np.searchsorted(by_chunk, np.arange(arr.num_chunks + 1), side="left")
    parts = []
    for i in range(arr.num_chunks):
        lo, hi = bounds[i], bounds[i + 1]
        if hi > lo:
            parts.append(pc.take(arr.chunk(i), pa.array(rows[lo:hi] - starts[i])))
    out = pa.chunked_array(parts, type=arr.type)
    if order is None:
        return out
    # back to the order asked: the result is as long as the indices
    back = np.empty_like(order)
    back[order] = np.arange(len(order))
    return pa.chunked_array([pc.take(out.combine_chunks(), pa.array(back))])


# =============================================================================
# Unique/Distinct Operations
# =============================================================================


@register_kernel("unique", "arrow")
def arrow_unique(arr: PyArrowArray) -> PyArrowArray:
    """
    Return unique values in the array.

    Parameters
    ----------
    arr : PyArrowArray
        Input array.

    Returns
    -------
    PyArrowArray
        Unique values.
    """
    return pc.unique(arr)


# =============================================================================
# Set Membership Operations
# =============================================================================


@register_kernel("is_in", "arrow")
def arrow_is_in(
    arr: PyArrowArray,
    value_set: PyArrowArray,
) -> PyArrowArray:
    """
    Check if elements are in a set of values.

    Parameters
    ----------
    arr : PyArrowArray
        Input array.
    value_set : PyArrowArray
        Set of values to check membership against.

    Returns
    -------
    PyArrowArray
        Boolean array indicating membership.
    """
    return pc.is_in(arr, value_set)


# =============================================================================
# Ranking Operations (for TopK)
# =============================================================================


@register_kernel("rank", "arrow")
def arrow_rank(
    arr: PyArrowArray,
    *,
    method: str = "min",
    ascending: bool = True,
) -> PyArrowArray:
    """
    Rank each element as eager ``Series.rank`` ranks an Arrow column.

    Parameters
    ----------
    arr : PyArrowArray
        Input array.
    method : str, default "min"
        How to handle ties: "min", "max", "first", "dense" or "average".
    ascending : bool, default True
        Rank in ascending order.

    Returns
    -------
    PyArrowArray
        1-based ranks as uint64 (float64 for "average"); a null stays null
        (``na_option="keep"``).
    """
    from pandas.compat import pa_version_under25p0

    if pa.types.is_dictionary(arr.type):
        # eager ranks a categorical by its category order
        raise KernelUnavailable("dictionary rank")
    if isinstance(arr, pa.ChunkedArray):
        arr = in_one_piece(arr)
    order = "ascending" if ascending else "descending"

    def ranked(tiebreaker: str) -> PyArrowArray:
        if pa_version_under25p0:
            return pc.rank(
                arr, sort_keys=order, null_placement="at_end", tiebreaker=tiebreaker
            )
        return pc.rank(arr, sort_keys=[("", order, "at_end")], tiebreaker=tiebreaker)

    if method == "average":
        # Arrow has no average tiebreaker: the mean of the min and max ranks
        ranks = pc.divide(
            pc.add(ranked("min").cast(pa.float64()), ranked("max").cast(pa.float64())),
            2.0,
        )
    else:
        ranks = ranked(method)
    if arr.null_count:
        ranks = pc.if_else(pc.is_null(arr), pa.scalar(None, type=ranks.type), ranks)
    return ranks


@register_kernel("dense_rank", "arrow")
def arrow_dense_rank(arr: PyArrowArray) -> PyArrowArray:
    """Dense rank (no gaps) as eager ``Series.rank(method="dense")``."""
    return arrow_rank(arr, method="dense")


@register_kernel("select_k_unstable", "arrow")
def arrow_select_k_unstable(
    arr: PyArrowArray,
    k: int,
    *,
    sort_keys: list[tuple[str, str]] | None = None,
) -> PyArrowArray:
    """
    Select k smallest or largest elements (indices).

    Note: This operates on a table/struct, so for single arrays,
    use sort_indices + take with slicing.

    Parameters
    ----------
    arr : PyArrowArray
        Input array (will be wrapped in a table).
    k : int
        Number of elements to select.
    sort_keys : list of tuples, optional
        List of (name, order) tuples for sorting.

    Returns
    -------
    PyArrowArray
        Indices of selected elements.
    """
    # For a single array, we can use sort_indices and slice
    order = "ascending"
    if sort_keys and len(sort_keys) > 0:
        order = sort_keys[0][1]
    indices = pc.array_sort_indices(arr, order=order)
    return indices[:k]


# =============================================================================
# If-Else / Case-When Operations
# =============================================================================


@register_kernel("if_else", "arrow")
def arrow_if_else(
    condition: PyArrowArray,
    true_value: PyArrowArray,
    false_value: PyArrowArray,
) -> PyArrowArray:
    """
    Choose elements based on condition.

    Parameters
    ----------
    condition : PyArrowArray
        Boolean condition array.
    true_value : PyArrowArray
        Values to use where condition is True.
    false_value : PyArrowArray
        Values to use where condition is False.

    Returns
    -------
    PyArrowArray
        Result array.
    """
    return pc.if_else(condition, true_value, false_value)


@register_kernel("case_when", "arrow")
def arrow_case_when(
    *args: Any,
) -> PyArrowArray:
    """
    Case-when expression (multiple conditions).

    Parameters
    ----------
    *args : PyArrowArray
        Alternating (condition, value) pairs, ending with a default value.
        E.g., (cond1, val1, cond2, val2, default)

    Returns
    -------
    PyArrowArray
        Result array.
    """
    return pc.case_when(*args)


# =============================================================================
