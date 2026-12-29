"""
Core NumPy kernel implementations.

This module contains basic operations:
- Arithmetic: add, subtract, multiply, divide, etc.
- Comparison: equal, not_equal, less, greater, etc.
- Logical: and, or, invert
- Null handling: is_null, is_not_null, fill_null, coalesce
- Aggregation: sum, mean, min, max, count, std, var
- Filter, sort, take, unique operations
- Cast/type conversion
- If-else / where operations
"""

from __future__ import annotations

from functools import partial
import operator
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from pandas._libs.missing import NA
from pandas._libs.tslibs import (
    NaT,
    iNaT,
)

from pandas.lazy.backends import (
    KernelUnavailable,
    register_kernel,
)
from pandas.lazy.backends.numpy.objects import (
    codes_of_objects,
    compared_dates,
)
from pandas.lazy.backends.numpy.slices import (
    are_rows_of,
    by_slices,
    taken,
    where,
)
from pandas.lazy.backends.times import (
    as_time,
    members_in_unit,
    ticks_in_unit,
    times_as,
)
from pandas.lazy.threads import (
    in_parts,
    in_slices,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

    from pandas.lazy.backends.types import ArrayLike

# The ufunc of each elementwise function of the IR
UFUNCS: dict[str, np.ufunc] = {
    "add": np.add,
    "subtract": np.subtract,
    "multiply": np.multiply,
    "divide": np.divide,
    "floor_divide": np.floor_divide,
    "modulo": np.mod,
    "power": np.power,
    "negate": np.negative,
    "abs": np.absolute,
    "and_": np.logical_and,
    "or_": np.logical_or,
    "invert": np.logical_not,
    "equal": np.equal,
    "not_equal": np.not_equal,
    "less": np.less,
    "less_equal": np.less_equal,
    "greater": np.greater,
    "greater_equal": np.greater_equal,
}


def _register_ufunc(name: str, ufunc: np.ufunc) -> None:
    def kernel(*args: Any) -> np.ndarray:
        # (no warnings, as in eager pandas)
        with np.errstate(all="ignore"):
            return ufunc(*args)

    register_kernel(name, "numpy")(kernel)


for _name in (
    "add",
    "subtract",
    "multiply",
    "divide",
    "floor_divide",
    "modulo",
    "power",
    "negate",
    "abs",
    "and_",
    "or_",
    "invert",
):
    _register_ufunc(_name, UFUNCS[_name])


_REFLECTED = {
    operator.eq: operator.eq,
    operator.ne: operator.ne,
    operator.lt: operator.gt,
    operator.le: operator.ge,
    operator.gt: operator.lt,
    operator.ge: operator.le,
}


def _compare(op: Callable[..., Any], left: ArrayLike, right: Any) -> np.ndarray:
    """``op(left, right)``; an object operand compares as eager compares it.

    NumPy's object comparison calls each element's operator, which raises for
    ``None < "b"``; eager's object comparison (``comparison_op``) makes a
    missing value compare False (``!=``: True).
    """
    if isinstance(left, np.ndarray) and left.dtype == object:
        from pandas.core.ops.array_ops import comparison_op

        found = compared_dates(op, left, right)
        return np.asarray(comparison_op(left, right, op)) if found is None else found
    if isinstance(right, np.ndarray) and right.dtype == object:
        from pandas.core.ops.array_ops import comparison_op

        op = _REFLECTED[op]
        found = compared_dates(op, right, left)
        return np.asarray(comparison_op(right, left, op)) if found is None else found
    if _units_differ(left, right):
        # NumPy brings the two to the finer unit. A value that does not fit
        # it raises, and before NumPy 2.5 it wrapped around.
        from pandas import Series

        if isinstance(left, np.ndarray):
            return np.asarray(op(Series(left, copy=False), right), dtype=bool)
        return np.asarray(op(left, Series(right, copy=False)), dtype=bool)
    return op(left, right)


def _units_differ(left: object, right: object) -> bool:
    """Whether both are times, or both spans of time, of different units."""
    units = []
    for side in (left, right):
        kind = getattr(getattr(side, "dtype", None), "kind", None)
        if kind not in ("M", "m"):
            for name in ("to_datetime64", "to_timedelta64"):
                if hasattr(side, name):
                    side = getattr(side, name)()
        dtype = getattr(side, "dtype", None)
        if not isinstance(dtype, np.dtype) or dtype.kind not in "mM":
            return False
        units.append(dtype)
    return units[0].kind == units[1].kind and units[0] != units[1]


for _name, _op in {
    "equal": operator.eq,
    "not_equal": operator.ne,
    "less": operator.lt,
    "less_equal": operator.le,
    "greater": operator.gt,
    "greater_equal": operator.ge,
}.items():
    register_kernel(_name, "numpy")(partial(_compare, _op))


@register_kernel("coalesce", "numpy")
def numpy_coalesce(*args: Any) -> Any:
    """The first non-missing value per row, as ``pc.coalesce``.

    Missing is NaN/NaT/None (``numpy_is_null``); NumPy int and bool arrays
    have no missing values, so they end the search. A fill that would change
    the first array's dtype (a str fill of a float column) is left to eager.
    """
    import pandas as pd

    result = None
    missing: Any = None
    for arg in args:
        if not isinstance(arg, np.ndarray) and (
            hasattr(arg, "__arrow_c_array__") or hasattr(arg, "__arrow_c_stream__")
        ):
            raise KernelUnavailable("coalesce of NumPy and Arrow operands")
        if result is None:
            if isinstance(arg, np.ndarray):
                result = arg
                missing = numpy_is_null(arg)
            elif not pd.isna(arg):
                # a non-missing scalar before any column: every row takes it
                return arg
            continue
        if not missing.any():
            break
        filled = where(missing, arg, result)
        if filled.dtype != result.dtype:
            raise KernelUnavailable(
                f"coalesce would change {result.dtype} to {filled.dtype}"
            )
        result = filled
        missing = numpy_is_null(result)
    return result


@register_kernel("is_null", "numpy")
def numpy_is_null(arr: np.ndarray) -> np.ndarray:
    """Check for null/NaN values."""
    # NaN, NaT, and object None / NaN / NaT / pd.NA, as eager ``isna``
    if arr.dtype.kind in ("f", "c"):  # float or complex
        return by_slices(len(arr), bool, lambda lo, hi: np.isnan(arr[lo:hi]))
    elif arr.dtype.kind in ("m", "M"):
        return by_slices(len(arr), bool, lambda lo, hi: np.isnat(arr[lo:hi]))
    elif arr.dtype.kind == "O":  # object
        import pandas as pd

        repeated = codes_of_objects(arr)
        if repeated is None:
            return pd.isna(arr)
        codes, objects = repeated
        return taken(pd.isna(objects), codes)
    else:
        # Integer and other types don't have NaN
        return np.zeros(len(arr), dtype=bool)


@register_kernel("is_not_null", "numpy")
def numpy_is_not_null(arr: np.ndarray) -> np.ndarray:
    """Check for non-null values."""
    n = len(arr)
    if arr.dtype.kind == "f":
        return by_slices(n, bool, lambda lo, hi: arr[lo:hi] == arr[lo:hi])
    if arr.dtype.kind in "mM":
        return by_slices(n, bool, lambda lo, hi: ~np.isnat(arr[lo:hi]))
    return ~numpy_is_null(arr)


@register_kernel("fill_null", "numpy")
def numpy_fill_null(arr: np.ndarray, fill_value: Any) -> np.ndarray:
    """Fill null values with a scalar or array.

    A datetime or timedelta column whose unit cannot hold the fill value
    exactly takes the finer unit of the two, as eager does: filling
    ``datetime64[s]`` with half a second must not drop the half second.
    """
    if arr.dtype.kind in "mM" and not isinstance(fill_value, np.ndarray):
        value = as_time(fill_value, arr.dtype.kind)
        if value is not None:
            if ticks_in_unit(value, np.datetime_data(arr.dtype)[0]) is None:
                arr = times_as(arr, np.result_type(arr.dtype, value.dtype))
            fill_value = times_as(np.array([value]), arr.dtype)[0]
    elif arr.dtype.kind in "mM" and fill_value.dtype.kind == arr.dtype.kind:
        arr = times_as(arr, np.result_type(arr, fill_value))
        fill_value = times_as(fill_value, arr.dtype)
    result = np.empty_like(arr)

    def fill(lo: int, hi: int) -> None:
        part, filled = arr[lo:hi], result[lo:hi]
        filled[:] = part
        mask = numpy_is_null(part)
        if isinstance(fill_value, np.ndarray):
            filled[mask] = fill_value[lo:hi][mask]
        else:
            filled[mask] = fill_value

    in_slices(len(arr), fill)
    return result


@register_kernel("isin", "numpy")
def numpy_isin(arr: np.ndarray, *, values: list[Any]) -> np.ndarray:
    """Whether each value is one of ``values``."""
    if arr.dtype.kind in "mM":
        unit = np.datetime_data(arr.dtype)[0]
        members = members_in_unit(values, arr.dtype.kind, unit)
        if None in members and not any(
            value is NaT or as_time(value, arr.dtype.kind) is not None
            for value in values
        ):
            # as eager, which takes None for a missing time only beside a time
            members = [m for m in members if m is not None]
        arr, values = arr.view("int64"), [iNaT if m is None else m for m in members]
    table = _small_int_isin(arr, values)
    if table is not None:
        return table
    exact = _integer_members(arr, values)
    if exact is None:
        return np.isin(arr, values)
    found = _hashed_isin(arr, exact)
    return np.isin(arr, exact) if found is None else found


def _integer_members(arr: np.ndarray, values: object) -> np.ndarray | None:
    """The numbers among ``values`` that an integer column can hold, as
    that column's dtype, or None when ``arr`` is not an integer column or a
    value is not a number.

    ``np.isin`` of int64 against a float compares both as float64, so
    ``2**53 + 1`` matched ``float(2**53)``. A float equals an integer
    only when it is integral, so it is turned into that integer exactly;
    a value the dtype cannot hold, text and a missing value match no row.
    """
    if not (
        isinstance(arr, np.ndarray)
        and arr.dtype.kind in "iu"
        and isinstance(values, (list, tuple))
    ):
        return None
    info = np.iinfo(arr.dtype)
    kept: list[int] = []
    for v in values:
        if isinstance(v, (bool, np.bool_, int, np.integer)):
            iv = int(v)
        elif isinstance(v, (float, np.floating)):
            if not np.isfinite(v) or not float(v).is_integer():
                continue
            iv = int(v)
        elif v is None or v is NA or v is NaT or isinstance(v, (str, bytes)):
            continue
        else:
            return None
        if info.min <= iv <= info.max:
            kept.append(iv)
    return np.array(kept, dtype=arr.dtype)


_ISIN_TABLE_MIN_ROWS = 4096
_ISIN_TABLE_MAX_SPAN = 1 << 16
_ISIN_PARALLEL_MIN_ROWS = 1_000_000


def _small_int_isin(arr: np.ndarray, values: Any) -> np.ndarray | None:
    """``np.isin`` of an integer column against a few integers close
    together, through a byte table over their range (one read per row;
    ``np.isin`` took 1.8 ms for 200K part sizes against 8 values). None
    for any other input."""
    if not (
        isinstance(arr, np.ndarray)
        and arr.dtype.kind in "iu"
        and arr.dtype != np.dtype("uint64")
        and arr.ndim == 1
        and len(arr) >= _ISIN_TABLE_MIN_ROWS
        and isinstance(values, (list, tuple))
        and values
        and all(type(v) is int for v in values)
    ):
        return None
    lo, hi = min(values), max(values)
    if hi - lo >= _ISIN_TABLE_MAX_SPAN or lo < -(2**62) or hi > 2**62:
        return None
    from pandas._libs.lazy_join import dense_member_chunk

    arr = np.ascontiguousarray(arr, dtype=np.int64)
    table = np.zeros(hi - lo + 1, dtype=np.uint8)
    table[np.array(values, dtype=np.int64) - lo] = 1
    out = np.empty(len(arr), dtype=np.uint8)
    in_parts(
        len(arr),
        lambda first, end: dense_member_chunk(arr, first, end, lo, table, out),
        _ISIN_PARALLEL_MIN_ROWS,
    )
    return out.view(bool)


_ISIN_HASHED_MIN_ROWS = 1 << 16
_ISIN_HASHED_MOST = 64
_ISIN_SLOT_BITS = 12


def _hashed_isin(arr: np.ndarray, members: np.ndarray) -> np.ndarray | None:
    """``np.isin`` of an integer column against a few integers of its type, anywhere
    in its range: each row is compared with the one member that its hash allows.
    (10M rows, 10 members: 7 ms on four threads, ``np.isin`` 60.) None for other
    input, or if no hash tells the members apart."""
    if (
        arr.ndim != 1
        or len(arr) < _ISIN_HASHED_MIN_ROWS
        or not 0 < len(members) <= _ISIN_HASHED_MOST
    ):
        return None
    from pandas._libs.lazy_join import hashed_member_chunk

    shift = np.uint64(64 - _ISIN_SLOT_BITS)
    members = np.unique(members)
    words = members.astype(np.uint64)
    rng = np.random.default_rng(0)
    for _ in range(20):
        factor = rng.integers(1 << 63, dtype=np.uint64) * np.uint64(2) + np.uint64(1)
        slots = (words * factor) >> shift
        if len(np.unique(slots)) == len(members):
            break
    else:
        return None
    # (a member in the slots of others: no row that hashes to them equals it)
    table = np.full(1 << _ISIN_SLOT_BITS, members[0], dtype=arr.dtype)
    table[slots] = members
    out = np.empty(len(arr), dtype=np.uint8)
    in_parts(
        len(arr),
        lambda first, end: hashed_member_chunk(
            arr, first, end, int(factor), int(shift), table, out
        ),
        _ISIN_PARALLEL_MIN_ROWS,
    )
    return out.view(bool)


# Note: NumPy string operations are generally slower than Arrow.
# The router should prefer Arrow for string ops, but we provide
# these for completeness when data is already NumPy.


_TAKE_CLIP_MIN_ROWS = 10_000


@register_kernel("take", "numpy")
def numpy_take(
    arr: np.ndarray,
    indices: np.ndarray,
) -> np.ndarray:
    """Select elements from array by indices."""
    n = len(indices)
    if (
        n >= _TAKE_CLIP_MIN_ROWS
        and arr.ndim == 1
        and isinstance(indices, np.ndarray)
        and indices.dtype.kind in "iu"
        and not arr.dtype.hasobject
        and are_rows_of(indices, len(arr))
    ):
        # In bounds and non-negative, so ``mode="clip"`` gives the same
        # result; the default ``"raise"`` goes through a buffered path that
        # is slower and does not scale across threads.
        out = np.empty(n, dtype=arr.dtype)
        np.take(arr, indices, out=out, mode="clip")
        return out
    return np.take(arr, indices)


@register_kernel("round_away", "numpy")
def numpy_round_away(arr: np.ndarray, decimals: int) -> np.ndarray:
    """Numbers to a number of decimals, halves away from zero."""
    dtype = arr.dtype if arr.dtype.kind == "f" else np.dtype("float64")
    scale = 10.0 ** abs(decimals)
    larger: tuple[np.ufunc, np.ufunc] = (np.multiply, np.divide)
    grow, shrink = larger if decimals > 0 else larger[::-1]
    out = np.empty(len(arr), dtype=dtype)

    def run(lo: int, hi: int) -> None:
        values, whole = arr[lo:hi].astype(dtype, copy=False), out[lo:hi]
        with np.errstate(all="ignore"):
            size = np.abs(values)
            if decimals:
                grow(size, scale, out=size)
            np.floor(size, out=whole)
            np.subtract(size, whole, out=size)
            whole += size >= 0.5
            if decimals:
                shrink(whole, scale, out=whole)
            np.copysign(whole, values, out=whole)

    in_slices(len(arr), run)
    return out


# Ranking Operations (for TopK)


@register_kernel("clip", "numpy")
def numpy_clip(arr: np.ndarray, lower: Any = None, upper: Any = None) -> np.ndarray:
    """Clip (limit) array values to a given range."""
    return np.clip(arr, lower, upper)


@register_kernel("between", "numpy")
def numpy_between(
    arr: np.ndarray, left: Any, right: Any, inclusive: str = "both"
) -> np.ndarray:
    above = operator.ge if inclusive in ("both", "left") else operator.gt
    below = operator.le if inclusive in ("both", "right") else operator.lt
    return _compare(above, arr, left) & _compare(below, arr, right)
