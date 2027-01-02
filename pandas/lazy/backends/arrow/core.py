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

from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas._config import is_nan_na

from pandas.lazy.backends import (
    KernelUnavailable,
    register_kernel,
)
from pandas.lazy.backends.arrow.chunks import (
    one_chunk,
    take_numbers,
    take_texts,
    takes_texts,
    worth_taking,
    worth_threads,
)
from pandas.lazy.backends.arrow.gaps import (
    filled,
    has_nan,
)
from pandas.lazy.backends.ledger import copied_to_arrow
from pandas.lazy.backends.numpy.slices import are_rows_of
from pandas.lazy.backends.times import (
    as_time,
    comparison_in_unit,
    in_utc,
    is_missing_or_zoned,
    members_in_unit,
)
from pandas.lazy.backends.types import (
    is_arrow,
    is_text_type,
)
from pandas.lazy.threads import (
    elementwise_pool,
    on_elementwise_thread,
    threads_for,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Sequence,
    )

    from pandas.lazy.backends.types import PyArrowArray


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
    if pa.types.is_dictionary(arr.type) and not is_arrow(fill_value):
        if isinstance(arr, pa.ChunkedArray):
            return pa.chunked_array(
                [_fill_dictionary_nulls(c, fill_value) for c in arr.chunks],
                type=arr.type,
            )
        return _fill_dictionary_nulls(arr, fill_value)
    if not arr.null_count and not is_arrow(fill_value):
        return arr
    found = filled(arr, fill_value)
    if found is not None:
        return found
    return parallel_elementwise(pc.fill_null, arr, fill_value)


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


# Arrow's elementwise kernels run on one thread per call; a large input is
# split into row slices (zero-copy) evaluated in a pool (the kernels release
# the GIL) and the results joined as chunks of one ChunkedArray. Morsel-sized
# inputs from the parallel pipeline engine stay below the threshold, so this
# never nests inside an already-parallel stage. Measured on TPC-H SF-1:
# string ``isin``/``==`` over 6M-row columns (q12, q19).
_PARALLEL_ELEMENTWISE_MIN_ROWS = 1_000_000
# (a text takes longer than a number; the parts of so few rows are joined again)
_PARALLEL_TEXTS_MIN_ROWS = 50_000


def arrow_nan_to_null(result: PyArrowArray) -> PyArrowArray:
    """Make a float NaN in an Arrow arithmetic result null.

    With NaN treated as NA (the default), ``ArrowExtensionArray`` arithmetic
    replaces the NaNs it produces (``0 / 0``, ``inf - inf``) by nulls.
    """
    if not is_arrow(result) or not pa.types.is_floating(result.type) or not is_nan_na():
        return result
    if not pa.types.is_float16(result.type) and not has_nan(result):
        return result
    nan = pc.is_nan(result)
    if not pc.any(nan).as_py():
        return result
    return pc.if_else(nan, pa.scalar(None, type=result.type), result)


def parallel_elementwise(func: Callable[..., Any], *operands: Any) -> PyArrowArray:
    """``func(*operands)`` for an elementwise Arrow kernel, split by rows
    across threads when the array operands are large. Scalars and
    non-Arrow operands are passed to every slice unchanged."""
    arrays = [op for op in operands if is_arrow(op)]
    least = _PARALLEL_ELEMENTWISE_MIN_ROWS
    if any(is_text_type(op.type) for op in arrays):
        least = min(least, _PARALLEL_TEXTS_MIN_ROWS)
    n_threads = threads_for(len(arrays[0]), least) if arrays else 1
    if (
        not arrays
        or n_threads < 2
        or len(arrays[0]) < least
        # not from inside the pool: waiting on it there can deadlock
        or on_elementwise_thread()
        or any(len(a) != len(arrays[0]) for a in arrays)
    ):
        return func(*operands)
    n = len(arrays[0])
    step = -(-n // n_threads)

    def run(lo: Any) -> PyArrowArray:
        return func(*(op.slice(lo, step) if is_arrow(op) else op for op in operands))

    results = list(elementwise_pool().map(run, range(0, n, step)))
    if not all(is_arrow(r) for r in results):
        return func(*operands)  # not elementwise after all
    chunks: list[pa.Array] = []
    for r in results:
        chunks.extend(r.chunks if isinstance(r, pa.ChunkedArray) else [r])
    out = pa.chunked_array(chunks, type=results[0].type)
    if n >= _PARALLEL_ELEMENTWISE_MIN_ROWS:
        return out
    whole = out.combine_chunks()
    if any(isinstance(op, pa.ChunkedArray) for op in arrays):
        return pa.chunked_array([whole])
    return whole


def time_set(values: Sequence[object], stored: pa.DataType) -> pa.Array | None:
    """The times among ``values`` that a column of type ``stored`` can hold, for
    ``is_in``; None if that is no type of times. (Arrow would infer microseconds
    and drop the rest of a ``Timestamp``.)"""
    if pa.types.is_timestamp(stored) and stored.tz is not None:
        values = [in_utc(value) for value in values if is_missing_or_zoned(value)]
        kind = "M"
    else:
        found = time_kind(stored)
        if found is None:
            return None
        kind = found
    ticks = members_in_unit(values, kind, stored.unit)
    return copied_to_arrow(ticks, "key", type=pa.int64()).cast(stored)


def with_both_zeros(value_set: pa.Array, column: pa.DataType) -> pa.Array:
    """``value_set`` for ``is_in`` on a ``column`` type: a zero among them stands for
    0.0 and -0.0. (Arrow tells the two apart there, but not in ``equal``.)"""
    kind = value_set.type
    if not pa.types.is_floating(column) or not (
        pa.types.is_floating(kind) or pa.types.is_integer(kind)
    ):
        return value_set
    if not pc.any(pc.equal(value_set, 0)).as_py():
        return value_set
    if pa.types.is_integer(kind):
        try:
            value_set = value_set.cast(column)
        except pa.ArrowInvalid:  # (is_in then compares whole numbers)
            return value_set
    zeros = pa.array([0.0, -0.0]).cast(value_set.type)
    return pa.concat_arrays([value_set, zeros])


@register_kernel("isin", "arrow")
def arrow_isin(arr: PyArrowArray, *, values: list[Any]) -> PyArrowArray:
    """Check if values are contained in a set of values."""
    # Convert values list to Arrow array for is_in
    # an empty list has no type of its own (Arrow infers null, which is_in
    # refuses against a typed column)
    value_set = time_set(values, arr.type)
    if value_set is None:
        value_set = (
            copied_to_arrow(values, "key") if len(values) else pa.nulls(0, arr.type)
        )
    value_set = with_both_zeros(value_set, arr.type)
    return parallel_elementwise(lambda a: pc.is_in(a, value_set), arr)


def _is_string_type(val: Any) -> bool:
    """Check if value is a string type (Arrow array, scalar, or Python str)."""
    if isinstance(val, str):
        return True
    if is_arrow(val):
        return is_text_type(val.type)
    if isinstance(val, pa.Scalar):
        return is_text_type(val.type)
    return False


def _get_string_type(val: Any) -> pa.DataType | None:
    """Get the string type of a value, or None if not string."""
    if is_arrow(val):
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
    if is_arrow(val):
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


def _is_int_arrow(x: Any) -> bool:
    return is_arrow(x) and pa.types.is_integer(x.type)


def _both_integer(left: Any, right: Any) -> bool:
    def _int(x: Any) -> bool:
        return _is_int_arrow(x) or (
            isinstance(x, (int, np.integer)) and not isinstance(x, bool)
        )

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
    if is_arrow(x):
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


for _name, _kernel in {
    "subtract": pc.subtract,
    "multiply": pc.multiply,
    "power": pc.power,
    "negate": pc.negate,
    "abs": pc.abs,
    "and_": pc.and_kleene,
    "or_": pc.or_kleene,
    "invert": pc.invert,
    "coalesce": pc.coalesce,
}.items():
    register_kernel(_name, "arrow")(_kernel)


@register_kernel("round_away", "arrow")
def arrow_round_away(arr: PyArrowArray, decimals: int) -> PyArrowArray:
    """Numbers to a number of decimals, halves away from zero."""
    values = arr if pa.types.is_floating(arr.type) else pc.cast(arr, pa.float64())
    scale = pa.scalar(10.0 ** abs(decimals), values.type)

    def run(part: PyArrowArray) -> PyArrowArray:
        grow, shrink = pc.multiply, pc.divide
        if decimals < 0:
            grow, shrink = shrink, grow
        size = grow(pc.abs(part), scale)
        whole = pc.floor(size)
        up = pc.greater_equal(pc.subtract(size, whole), pa.scalar(0.5, part.type))
        size = shrink(pc.add(whole, pc.cast(up, part.type)), scale)
        return pc.if_else(pc.less(part, pa.scalar(0, part.type)), pc.negate(size), size)

    return parallel_elementwise(run, values)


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
    result = parallel_elementwise(*_with_time_in_unit(func, left, right))
    if two_valued is None:
        two_valued = _two_valued_operand(left, right)
    if two_valued and result.null_count:
        result = pc.fill_null(result, missing)
    return result


_REFLECTED = {"less": "greater", "less_equal": "greater_equal"}
_REFLECTED |= {name: reflected for reflected, name in _REFLECTED.items()}


def _with_time_in_unit(
    func: Callable[..., PyArrowArray], left: object, right: object
) -> tuple[Callable[..., PyArrowArray], object, object]:
    """A comparison, with a constant time in the unit of the column beside it."""
    found = None
    if is_arrow(left) and not is_arrow(right):
        column, found = left, time_test(func.__name__, left.type, right)
    elif is_arrow(right) and not is_arrow(left):
        column, found = right, time_test(func.__name__, right.type, left, False)
    if found is None:
        return func, left, right
    return getattr(pc, found[0]), column, found[1]


def time_test(
    name: str, stored: pa.DataType, value: object, column_first: bool = True
) -> tuple[str, pa.Scalar] | None:
    """The comparison ``name`` of a column of type ``stored`` with ``value``, as one
    with a scalar of that type; None if they are no times that compare."""
    kind = time_kind(stored)
    if pa.types.is_timestamp(stored) and stored.tz is not None:
        kind, value = "M", in_utc(value) if is_missing_or_zoned(value) else None
    time = None if kind is None else as_time(value, kind)
    if time is None:
        return None
    if not column_first:
        name = _REFLECTED.get(name, name)
    found = comparison_in_unit(name, time, stored.unit)
    return None if found is None else (found[0], pa.scalar(found[1], stored))


def time_kind(type_: pa.DataType) -> str | None:
    """NumPy's kind of a type of times without a zone, or of spans of time."""
    if pa.types.is_timestamp(type_) and type_.tz is None:
        return "M"
    return "m" if pa.types.is_duration(type_) else None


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


# All scalar aggregations apply mask_nan_to_null first: pandas treats NaN
# as missing (skipna), while Arrow only skips nulls.


@register_kernel("take", "arrow")
def arrow_take(
    arr: PyArrowArray,
    indices: PyArrowArray | np.ndarray,
) -> PyArrowArray:
    """Select elements from array by indices."""
    if isinstance(arr, pa.ChunkedArray) and arr.num_chunks > 1:
        taken = _take_chunked(arr, indices)
        if taken is not None:
            return taken
    elif takes_texts(arr) and worth_threads(len(indices)):
        rows = _row_numbers(indices)
        texts = None if rows is None else take_texts(arr, rows)
        if texts is not None:
            return texts if isinstance(arr, pa.Array) else pa.chunked_array([texts])
    elif worth_taking(arr, len(indices)):
        rows = _row_numbers(indices)
        # (a row before the first is an error, not a missing value)
        if rows is not None and are_rows_of(rows, len(arr)):
            taken = take_numbers(arr, rows)
            if taken is not None:
                return taken
    if isinstance(indices, np.ndarray):
        indices = pa.array(indices)
    return pc.take(arr, indices)


def _row_numbers(indices: PyArrowArray | np.ndarray) -> np.ndarray | None:
    """``indices`` as int64; None for other than row numbers, and with missing ones."""
    if is_arrow(indices):
        if indices.null_count:
            return None
        indices = indices.to_numpy()
    idx = np.asarray(indices)
    if idx.dtype.kind not in "iu" or idx.ndim != 1:
        return None
    return idx.astype(np.int64, copy=False)


def _take_chunked(
    arr: pa.ChunkedArray, indices: PyArrowArray | np.ndarray
) -> pa.ChunkedArray | None:
    """``pc.take`` of a chunked array chunk by chunk: Arrow's joins the
    chunks into one array first, copying every value (1.5 s for 9,000 rows
    of 20M titles read from Parquet, or an offset overflow). None for
    indices it does not take (missing ones, out of range)."""
    idx = _row_numbers(indices)
    if idx is None:
        return None
    if takes_texts(arr):
        texts = take_texts(arr, idx)
        if texts is not None:
            return pa.chunked_array([texts])
    taken = take_numbers(arr, idx)
    if taken is not None:
        return taken
    n = len(arr)
    if not are_rows_of(idx, n):
        return None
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


# Ranking Operations (for TopK)


@register_kernel("clip", "arrow")
def arrow_clip(arr: PyArrowArray, lower: Any = None, upper: Any = None) -> PyArrowArray:
    """Clip (limit) array values to a given range."""
    result = arr
    if lower is not None:
        result = pc.if_else(pc.less(result, lower), lower, result)
    if upper is not None:
        result = pc.if_else(pc.greater(result, upper), upper, result)
    return result


@register_kernel("between", "arrow")
def arrow_between(
    arr: PyArrowArray, left: Any, right: Any, inclusive: str = "both"
) -> PyArrowArray:
    above = pc.greater_equal if inclusive in ("both", "left") else pc.greater
    below = pc.less_equal if inclusive in ("both", "right") else pc.less
    return pc.and_(
        _compare(above, arr, left, two_valued=False),
        _compare(below, arr, right, two_valued=False),
    )
