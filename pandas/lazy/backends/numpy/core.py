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

import operator
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from pandas._libs.missing import NA
from pandas._libs.tslibs import NaT

from pandas.lazy.backends import (
    KernelUnavailable,
    register_kernel,
)
from pandas.lazy.backends._bottleneck import (
    bn,
    use_bottleneck,
)
from pandas.lazy.backends.numpy.distinct import (
    distinct_count,
    sorted_distinct,
)
from pandas.lazy.backends.numpy.objects import factorized
from pandas.lazy.threads import (
    LazyPool,
    elementwise_pool,
    on_elementwise_thread,
    on_engine_thread,
    thread_count,
)

if TYPE_CHECKING:
    from collections.abc import Callable

# Rows from which columns are gone through on several threads, and those of a slice
_SLICED_MIN_ROWS = 500_000
_SLICE_ROWS = 1 << 16


def in_slices(n: int, run: Callable[[int, int], object]) -> None:
    """``run(lo, hi)`` for each slice of ``n`` rows, or once for a short column."""
    if n < _SLICED_MIN_ROWS or on_engine_thread() or on_elementwise_thread():
        run(0, n)
        return
    ends = range(0, n, _SLICE_ROWS)
    list(elementwise_pool().map(lambda lo: run(lo, min(lo + _SLICE_ROWS, n)), ends))


def _has_nan(arr: np.ndarray) -> bool:
    """Fast NaN presence check for float arrays via Bottleneck's short-circuit.

    Only floats can hold NaN, so callers gate on ``dtype.kind == "f"`` before
    using this.
    """
    return bool(bn.anynan(arr))


# =============================================================================
# Arithmetic Operations
# =============================================================================


@register_kernel("add", "numpy")
def numpy_add(left: np.ndarray, right: np.ndarray | float | int) -> np.ndarray:
    """Add two arrays or array and scalar."""
    return np.add(left, right)


@register_kernel("subtract", "numpy")
def numpy_subtract(left: np.ndarray, right: np.ndarray | float | int) -> np.ndarray:
    """Subtract two arrays or array and scalar."""
    return np.subtract(left, right)


@register_kernel("multiply", "numpy")
def numpy_multiply(left: np.ndarray, right: np.ndarray | float | int) -> np.ndarray:
    """Multiply two arrays or array and scalar."""
    return np.multiply(left, right)


@register_kernel("divide", "numpy")
def numpy_divide(left: np.ndarray, right: np.ndarray | float | int) -> np.ndarray:
    """Divide two arrays or array and scalar."""
    # by zero without a warning, as eager pandas
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.divide(left, right)


@register_kernel("floor_divide", "numpy")
def numpy_floor_divide(left: np.ndarray, right: np.ndarray | float | int) -> np.ndarray:
    """Floor divide two arrays or array and scalar."""
    return np.floor_divide(left, right)


@register_kernel("modulo", "numpy")
def numpy_modulo(left: np.ndarray, right: np.ndarray | float | int) -> np.ndarray:
    """Modulo of two arrays or array and scalar."""
    return np.mod(left, right)


@register_kernel("power", "numpy")
def numpy_power(left: np.ndarray, right: np.ndarray | float | int) -> np.ndarray:
    """Raise array to power."""
    return np.power(left, right)


@register_kernel("negate", "numpy")
def numpy_negate(arr: np.ndarray) -> np.ndarray:
    """Negate array."""
    return np.negative(arr)


@register_kernel("abs", "numpy")
def numpy_abs(arr: np.ndarray) -> np.ndarray:
    """Absolute value."""
    return np.abs(arr)


# =============================================================================
# Comparison Operations
# =============================================================================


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

        return np.asarray(comparison_op(left, right, op))
    if isinstance(right, np.ndarray) and right.dtype == object:
        from pandas.core.ops.array_ops import comparison_op

        return np.asarray(comparison_op(right, left, _REFLECTED[op]))
    try:
        return op(left, right)
    except OverflowError:
        # a datetime literal outside the range of the column's unit: NumPy
        # cannot convert it; eager's datetime comparison can order the two
        from pandas import Series

        if isinstance(left, np.ndarray) and left.dtype.kind == "M":
            return np.asarray(op(Series(left, copy=False), right), dtype=bool)
        if isinstance(right, np.ndarray) and right.dtype.kind == "M":
            return np.asarray(op(left, Series(right, copy=False)), dtype=bool)
        raise


@register_kernel("equal", "numpy")
def numpy_equal(left: np.ndarray, right: np.ndarray | float | int | str) -> np.ndarray:
    """Check equality."""
    return _compare(operator.eq, left, right)


@register_kernel("not_equal", "numpy")
def numpy_not_equal(
    left: np.ndarray, right: np.ndarray | float | int | str
) -> np.ndarray:
    """Check inequality."""
    return _compare(operator.ne, left, right)


@register_kernel("less", "numpy")
def numpy_less(left: np.ndarray, right: np.ndarray | float | int) -> np.ndarray:
    """Check less than."""
    return _compare(operator.lt, left, right)


@register_kernel("less_equal", "numpy")
def numpy_less_equal(left: np.ndarray, right: np.ndarray | float | int) -> np.ndarray:
    """Check less than or equal."""
    return _compare(operator.le, left, right)


@register_kernel("greater", "numpy")
def numpy_greater(left: np.ndarray, right: np.ndarray | float | int) -> np.ndarray:
    """Check greater than."""
    return _compare(operator.gt, left, right)


@register_kernel("greater_equal", "numpy")
def numpy_greater_equal(
    left: np.ndarray, right: np.ndarray | float | int
) -> np.ndarray:
    """Check greater than or equal."""
    return _compare(operator.ge, left, right)


# =============================================================================
# Logical Operations
# =============================================================================


@register_kernel("and_", "numpy")
def numpy_and(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Logical AND."""
    return np.logical_and(left, right)


@register_kernel("or_", "numpy")
def numpy_or(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Logical OR."""
    return np.logical_or(left, right)


@register_kernel("invert", "numpy")
def numpy_invert(arr: np.ndarray) -> np.ndarray:
    """Logical NOT."""
    return np.logical_not(arr)


# =============================================================================
# Null Operations
# =============================================================================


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
        filled = np.where(missing, arg, result)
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
        out = np.empty(len(arr), dtype=bool)
        in_slices(len(arr), lambda lo, hi: np.isnan(arr[lo:hi], out=out[lo:hi]))
        return out
    elif arr.dtype.kind in ("m", "M"):
        return np.isnat(arr)
    elif arr.dtype.kind == "O":  # object
        import pandas as pd

        return pd.isna(arr)
    else:
        # Integer and other types don't have NaN
        return np.zeros(len(arr), dtype=bool)


@register_kernel("is_not_null", "numpy")
def numpy_is_not_null(arr: np.ndarray) -> np.ndarray:
    """Check for non-null values."""
    return ~numpy_is_null(arr)


def _time_scalar(value: object, kind: str) -> np.datetime64 | np.timedelta64 | None:
    """A datetime (``kind`` "M") or timedelta ("m") fill value as NumPy's
    scalar in its own unit; None for NaT or any other value."""
    to_numpy = getattr(
        value, "to_datetime64" if kind == "M" else "to_timedelta64", None
    )
    scalar = to_numpy() if callable(to_numpy) else value
    if (
        isinstance(scalar, (np.datetime64, np.timedelta64))
        and scalar.dtype.kind == kind
        and not np.isnat(scalar)
    ):
        return scalar
    return None


@register_kernel("fill_null", "numpy")
def numpy_fill_null(arr: np.ndarray, fill_value: Any) -> np.ndarray:
    """Fill null values with a scalar or array.

    A datetime or timedelta column whose unit cannot hold the fill value
    exactly takes the finer unit of the two, as eager does: filling
    ``datetime64[s]`` with half a second must not drop the half second.
    """
    if arr.dtype.kind in "mM" and not isinstance(fill_value, np.ndarray):
        value = _time_scalar(fill_value, arr.dtype.kind)
        if value is not None:
            if value.astype(arr.dtype) != value:
                arr = arr.astype(np.result_type(arr.dtype, value.dtype))
            fill_value = value.astype(arr.dtype)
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
    """
    Check if values are contained in a set of values.

    Parameters
    ----------
    arr : np.ndarray
        Input array.
    values : list
        Set of values to check membership against.

    Returns
    -------
    np.ndarray
        Boolean array indicating membership.
    """
    table = _small_int_isin(arr, values)
    if table is not None:
        return table
    exact = _integer_members(arr, values)
    if exact is not None:
        return np.isin(arr, exact)
    return np.isin(arr, values)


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
    n = len(arr)
    out = np.empty(n, dtype=np.uint8)
    if n >= 1_000_000 and not threading.current_thread().name.startswith(
        "lazy-arrow-elementwise"
    ):
        pool = elementwise_pool()
        step = -(-n // pool._max_workers)
        list(
            pool.map(
                lambda s: dense_member_chunk(arr, s, min(s + step, n), lo, table, out),
                range(0, n, step),
            )
        )
    else:
        dense_member_chunk(arr, 0, n, lo, table, out)
    return out.view(bool)


# =============================================================================
# Aggregation Operations
# =============================================================================


@register_kernel("sum", "numpy")
def numpy_sum(arr: np.ndarray) -> Any:
    """Sum of array elements (ignoring NaN).

    On float data with Bottleneck enabled, route by NaN presence: the plain
    ``sum`` is much faster than ``np.nansum`` when there are no NaNs, and
    ``bn.nansum`` is ~2x faster than ``np.nansum`` when there are. The
    ``bn.anynan`` probe short-circuits, so the check is cheap. Both branches
    equal ``np.nansum`` (0.0 for empty/all-NaN).
    """
    if arr.dtype == np.float32:
        # added up in float64 and rounded once: the float32 nearest the sum
        return np.float32(np.nansum(arr, dtype=np.float64))
    if use_bottleneck() and arr.dtype.kind == "f":
        # one pass when nothing is missing: a NaN total means a NaN (or
        # inf - inf, which the NaN-skipping sum gives as NaN too)
        total = arr.sum()
        return bn.nansum(arr) if np.isnan(total) else total
    return np.nansum(arr)


def _has_more_than(arr: np.ndarray, n: int) -> bool:
    """Whether more than ``n`` values are not NaN. The mean, or a spread
    with ``ddof=n``, of fewer is NaN, which NumPy gives with a warning."""
    n_missing = np.isnan(arr).sum() if arr.dtype.kind == "f" else 0
    return len(arr) - n_missing > n


@register_kernel("mean", "numpy")
def numpy_mean(arr: np.ndarray) -> Any:
    """Mean of array elements (ignoring NaN)."""
    if arr.dtype == np.float32:
        # as the sum: float64 accumulation, one rounding
        if not _has_more_than(arr, 0):
            return np.float32(np.nan)
        return np.float32(np.nanmean(arr, dtype=np.float64))
    if use_bottleneck() and arr.dtype.kind == "f":
        if len(arr) == 0:
            return np.nan
        # one pass when nothing is missing (as the sum above)
        mean = arr.mean()
        return bn.nanmean(arr) if np.isnan(mean) else mean
    return np.nanmean(arr) if _has_more_than(arr, 0) else np.nan


def _missing_extreme(arr: np.ndarray) -> Any:
    """The minimum / maximum of no values, as eager pandas gives it: NaT
    for datetimes and timedeltas, else NaN (NumPy raises)."""
    if arr.dtype.kind in "mM":
        return np.array("NaT", dtype=arr.dtype)[()]
    return np.nan


def _no_value(arr: np.ndarray) -> object:
    """The first / last of no values: missing as the column writes it."""
    return _missing_extreme(arr) if arr.dtype.kind in "iufmM" else None


def _object_extreme(arr: np.ndarray, reduce: np.ufunc) -> object:
    """The minimum / maximum of an object column (times with a time zone)
    skipping missing values as eager does (``np.nanmin`` stands +inf in
    for a NaT, which a Timestamp cannot compare with)."""
    from pandas._libs import missing as libmissing

    kept = arr[~libmissing.isnaobj(arr)]
    if len(kept):
        return reduce.reduce(kept)
    from pandas import NaT

    return NaT if any(v is NaT for v in arr) else np.nan


@register_kernel("min", "numpy")
def numpy_min(arr: np.ndarray) -> Any:
    """Minimum of array elements (ignoring NaN)."""
    if arr.size == 0:
        return _missing_extreme(arr)
    if arr.dtype.kind in "mM":
        # the integer view reduces several times faster; NaT is its
        # smallest value, so a minimum that is NaT means one is present
        least = arr.view(np.int64).min()
        if least != np.iinfo(np.int64).min:
            return np.array(least).view(arr.dtype)[()]
    if arr.dtype.kind in "fmM":
        # ``np.nanmin`` without its warning for a column of only NaN, whose
        # minimum is NaN in eager pandas too
        return np.fmin.reduce(arr)
    if arr.dtype == object:
        return _object_extreme(arr, np.minimum)
    return np.nanmin(arr)


@register_kernel("max", "numpy")
def numpy_max(arr: np.ndarray) -> Any:
    """Maximum of array elements (ignoring NaN)."""
    if arr.size == 0:
        return _missing_extreme(arr)
    if arr.dtype.kind in "mM":
        # NaT is the smallest integer: it is the maximum only of all NaT
        most = arr.view(np.int64).max()
        if most != np.iinfo(np.int64).min:
            return np.array(most).view(arr.dtype)[()]
    if arr.dtype.kind in "fmM":
        return np.fmax.reduce(arr)
    if arr.dtype == object:
        return _object_extreme(arr, np.maximum)
    return np.nanmax(arr)


# Past this many rows a whole-column sum / mean / min / max of one NumPy
# column runs by row slices on the elementwise pool, the parts combined
# after (the mean of 2M int64 on one core: ~1.3 ms, a ClickBench query)
_SLICED_REDUCE_MIN_ROWS = 1_000_000
_SLICED_KINDS = {"sum": "iub", "mean": "iub", "min": "iubfmM", "max": "iubfmM"}
_SLICED_KERNELS = {"sum": numpy_sum, "min": numpy_min, "max": numpy_max}


def sliced_reduce(name: str, arr: np.ndarray) -> np.generic | None:
    """``name`` (sum, mean, min or max, NaN skipped) of a long column, by
    row slices in parallel; None when not taken (short, other dtypes or
    already on a pool thread). Integer sums wrap as the one-pass sum does;
    float sums and means add the slices' totals (within rounding of it)."""
    kinds = _SLICED_KINDS.get(name)
    if (
        kinds is None
        or arr.ndim != 1
        or len(arr) < _SLICED_REDUCE_MIN_ROWS
        or (arr.dtype.kind not in kinds and arr.dtype != np.float64)
        or thread_count() <= 1
        or on_engine_thread()
    ):
        return None
    n = len(arr)
    pool = elementwise_pool()
    step = -(-n // pool._max_workers)
    starts = range(0, n, step)
    if name == "mean":

        def part(lo: int) -> tuple[float, int]:
            piece = arr[lo : lo + step]
            if piece.dtype.kind != "f":
                return float(np.add.reduce(piece, dtype=np.float64)), len(piece)
            total = piece.sum()
            if not np.isnan(total):
                return float(total), len(piece)
            missing = np.isnan(piece)
            return float(np.nansum(piece)), len(piece) - int(missing.sum())

        parts = list(pool.map(part, starts))
        count = sum(c for _, c in parts)
        if count == 0:
            return np.float64(np.nan)
        return np.float64(np.add.reduce(np.array([t for t, _ in parts])) / count)
    kernel = _SLICED_KERNELS[name]
    found = list(pool.map(lambda lo: kernel(arr[lo : lo + step]), starts))
    if name == "sum":
        # integer totals in their own type (wrapping as one pass does)
        return np.add.reduce(np.array(found))
    return kernel(np.array(found, dtype=arr.dtype))


@register_kernel("count", "numpy")
def numpy_count(arr: np.ndarray) -> int:
    """Count non-missing elements (NaN, NaT, None and pd.NA are missing)."""
    if arr.dtype.kind in ("f", "c"):
        return len(arr) - int(np.count_nonzero(np.isnan(arr)))
    elif arr.dtype.kind in "mM":
        return len(arr) - int(np.count_nonzero(np.isnat(arr)))
    elif arr.dtype.kind == "O":
        import pandas as pd

        return int(np.sum(~pd.isna(arr)))
    else:
        return len(arr)


@register_kernel("std", "numpy")
def numpy_std(arr: np.ndarray, *, ddof: int = 1) -> Any:
    """Standard deviation (ignoring NaN)."""
    if use_bottleneck() and arr.dtype.kind == "f":
        if len(arr) <= ddof:
            return arr.dtype.type(np.nan)
        return bn.nanstd(arr, ddof=ddof) if _has_nan(arr) else arr.std(ddof=ddof)
    if not _has_more_than(arr, ddof):
        return arr.dtype.type(np.nan) if arr.dtype.kind == "f" else np.nan
    return np.nanstd(arr, ddof=ddof)


@register_kernel("var", "numpy")
def numpy_var(arr: np.ndarray, *, ddof: int = 1) -> Any:
    """Variance (ignoring NaN)."""
    if use_bottleneck() and arr.dtype.kind == "f":
        if len(arr) <= ddof:
            return arr.dtype.type(np.nan)
        return bn.nanvar(arr, ddof=ddof) if _has_nan(arr) else arr.var(ddof=ddof)
    if not _has_more_than(arr, ddof):
        return arr.dtype.type(np.nan) if arr.dtype.kind == "f" else np.nan
    return np.nanvar(arr, ddof=ddof)


@register_kernel("n_unique", "numpy")
def numpy_n_unique(arr: np.ndarray) -> int:
    """Count distinct values; missing ones are not counted (eager ``nunique``)."""
    if arr.dtype.kind == "O":
        from pandas.core.dtypes.missing import isna

        from pandas import unique

        distinct = unique(arr)
        return int(len(distinct) - isna(distinct).sum())
    if arr.dtype.kind == "f":
        arr = arr[~np.isnan(arr)]
        if arr.dtype.itemsize == 8:
            # by their bits, with -0.0 as 0.0
            arr = (arr + 0.0).view(np.int64)
    elif arr.dtype.kind in "mM":
        arr = arr[~np.isnat(arr)]
    if len(arr) > 4096:
        parted = _parted_n_unique(arr)
        if parted is not None:
            return parted
        # a hash table, not a sort: several times faster on many rows
        from pandas import unique

        return len(unique(arr))
    return distinct_count(arr)


_PARTED_N_UNIQUE_MIN_ROWS = 300_000


def _parted_n_unique(arr: np.ndarray) -> int | None:
    """Distinct 64-bit values of a long column on the elementwise pool: each
    thread reads every row and counts the values that hash to its part
    (UserID, 2M rows: 23 ms in pandas' serial table, 6.4 ms on 4 threads).
    None when not taken."""
    nt = thread_count()
    if (
        len(arr) < _PARTED_N_UNIQUE_MIN_ROWS
        or arr.ndim != 1
        or arr.dtype.kind not in "iumM"
        or arr.dtype.itemsize != 8
        or nt <= 1
        or on_engine_thread()
    ):
        return None
    from pandas._libs.lazy_groupby import values_nunique_raw_part

    vals = np.ascontiguousarray(arr).view(np.int64)
    return sum(
        elementwise_pool().map(
            lambda part: values_nunique_raw_part(vals, None, part, nt), range(nt)
        )
    )


@register_kernel("median", "numpy")
def numpy_median(arr: np.ndarray) -> Any:
    """Median of array elements (ignoring NaN)."""
    if use_bottleneck() and arr.dtype.kind == "f":
        return bn.nanmedian(arr) if _has_nan(arr) else np.median(arr)
    return np.nanmedian(arr)


@register_kernel("any", "numpy")
def numpy_any(arr: np.ndarray) -> bool:
    """Check if any element is True/truthy; NaN is skipped, as in eager
    (``np.any`` counts it true)."""
    if arr.dtype.kind == "f":
        return bool(np.any((arr != 0) & ~np.isnan(arr)))
    return bool(np.any(arr))


@register_kernel("all", "numpy")
def numpy_all(arr: np.ndarray) -> bool:
    """Check if all elements are True/truthy."""
    return bool(np.all(arr))


@register_kernel("quantile", "numpy")
def numpy_quantile(
    arr: np.ndarray, q: float = 0.5, interpolation: str = "linear"
) -> Any:
    """
    Compute quantile of array elements.

    Parameters
    ----------
    arr : np.ndarray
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
    if arr.dtype.kind in "mM":
        return _temporal_quantile(arr, q, interpolation)
    return np.nanquantile(arr, q, method=interpolation)  # type: ignore[call-overload]


def _temporal_quantile(arr: np.ndarray, q: float, interpolation: str) -> np.generic:
    """The quantile of a datetime / timedelta column by eager's own code
    (exact on the ticks; NumPy's quantile of datetimes rounds through
    float64); NaT, in the column's unit, when no value is there."""
    from pandas.core.array_algos.quantile import quantile_with_mask

    nat = np.array(["NaT"], dtype=arr.dtype)[0]  # (in the column's unit)
    found = quantile_with_mask(
        arr, np.isnat(arr), nat, np.array([q], dtype=np.float64), interpolation
    )
    return found[0]


@register_kernel("product", "numpy")
def numpy_product(arr: np.ndarray) -> Any:
    """Product of array elements (ignoring NaN)."""
    return np.nanprod(arr)


def _first_value(arr: np.ndarray) -> object:
    """The first value that is not missing."""
    import pandas as pd

    # (most columns have one at the start: the rest is not looked at)
    for part in (arr[:16], arr[16:]):
        found = np.asarray(pd.notna(part))
        if found.any():
            return part[int(found.argmax())]
    return _no_value(arr)


@register_kernel("first", "numpy")
def numpy_first(arr: np.ndarray) -> Any:
    """Get first non-null value."""
    return _first_value(arr)


@register_kernel("last", "numpy")
def numpy_last(arr: np.ndarray) -> Any:
    """Get last non-null value."""
    return _first_value(arr[::-1])


# =============================================================================
# Filter Operation
# =============================================================================


@register_kernel("filter", "numpy")
def numpy_filter(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Filter array by boolean mask."""
    return arr[mask]


# =============================================================================
# String Operations
# Note: NumPy string operations are generally slower than Arrow.
# The router should prefer Arrow for string ops, but we provide
# these for completeness when data is already NumPy.
# =============================================================================


@register_kernel("str_lower", "numpy")
def numpy_str_lower(arr: np.ndarray) -> np.ndarray:
    """Convert strings to lowercase."""
    return np.char.lower(arr)


@register_kernel("str_upper", "numpy")
def numpy_str_upper(arr: np.ndarray) -> np.ndarray:
    """Convert strings to uppercase."""
    return np.char.upper(arr)


@register_kernel("str_len", "numpy")
def numpy_str_len(arr: np.ndarray) -> np.ndarray:
    """Get string lengths."""
    return np.char.str_len(arr)


@register_kernel("str_len_bytes", "numpy")
def numpy_str_len_bytes(arr: np.ndarray) -> np.ndarray:
    """Get string lengths in bytes of UTF-8."""
    return np.char.str_len(np.char.encode(arr, "utf-8"))


@register_kernel("str_strip", "numpy")
def numpy_str_strip(arr: np.ndarray) -> np.ndarray:
    """Strip whitespace from both ends."""
    return np.char.strip(arr)


# =============================================================================
# Sort Operations
# =============================================================================


import threading
from typing import TYPE_CHECKING

from pandas.lazy.cost import RADIX_MIN_ROWS

if TYPE_CHECKING:
    from collections.abc import Callable

    from pandas.lazy.backends.types import ArrayLike


_SIGN64 = np.uint64(0x8000000000000000)

# Below this the radix runs single-threaded. Measured crossover: the
# parallel path already wins ~1.2x at 500K and ~1.7x at 1M; 1M is the
# robust threshold (the 500K margin is thin enough to invert under load).
RADIX_PARALLEL_MIN_ROWS = 1_000_000
_RADIX_BITS = 11


def _radix_sort_parallel(keys: np.ndarray, n_threads: int, bits: int) -> np.ndarray:
    """Thread-parallel stable LSD radix argsort over ``uint64`` keys, each
    below ``2 ** bits``.

    pandas avoids OpenMP, so the parallelism is driven here: the input is
    split into ``n_threads`` contiguous chunks and each pass runs in three
    steps — a parallel per-chunk histogram, a serial combine that turns the
    local histograms into each chunk's per-digit write offsets, and a
    parallel scatter where every chunk writes to its own disjoint slice of
    each bucket. Chunks are ordered contiguous ranges, so the result is the
    same stable permutation the serial kernel produces.

    Where a key and a row number fit in 64 bits together, the passes move one
    word a row (``pack_chunk``) instead of the two of ``scatter_chunk``.

    The nogil phase kernels live in ``pandas._libs.lazy_radix``; the GIL is
    released for their hot loops, so the worker threads run concurrently.
    """

    from pandas._libs.lazy_radix import (
        histogram_chunk,
        pack_chunk,
        scatter_chunk,
        scatter_words,
    )

    n = len(keys)
    p = n_threads
    bounds = [(n * c) // p for c in range(p + 1)]
    row_bits = (n - 1).bit_length()
    packed = bits + row_bits <= 64
    passes = -(-bits // _RADIX_BITS)
    digit = -(-bits // passes)
    mask = (1 << digit) - 1
    keys = keys.copy()  # consumed: each pass scatters keys into the buffer
    kb = np.empty(n, dtype=np.uint64)
    if not packed:
        idx = np.arange(n, dtype=np.int64)
        ib = np.empty(n, dtype=np.int64)

    with LazyPool(p) as ex:

        def each_chunk(
            kernel: Callable[..., None],
            columns: tuple[np.ndarray, ...],
            shift: int,
            tables: np.ndarray,
            out: tuple[np.ndarray, ...] = (),
        ) -> None:
            def run(c: int) -> None:
                lo, hi = bounds[c], bounds[c + 1]
                kernel(*columns, lo, hi, shift, mask, tables[c], *out)

            list(ex.map(run, range(p)))

        if packed:
            list(
                ex.map(
                    lambda c: pack_chunk(keys, bounds[c], bounds[c + 1], row_bits),
                    range(p),
                )
            )
        for chunk_pass in range(passes):
            shift = chunk_pass * digit + (row_bits if packed else 0)
            local_hist = np.zeros((p, mask + 1), dtype=np.int64)
            each_chunk(histogram_chunk, (keys,), shift, local_hist)

            # Combine: offset[c, b] = (start of bucket b) + (count of b in
            # chunks before c). Bucket starts are the exclusive prefix sum of
            # per-bucket totals; the per-chunk part is the exclusive prefix
            # sum down the chunk axis.
            bucket_base = np.zeros(mask + 1, dtype=np.int64)
            np.cumsum(local_hist.sum(axis=0)[:-1], out=bucket_base[1:])
            thread_prefix = np.zeros((p, mask + 1), dtype=np.int64)
            np.cumsum(local_hist[:-1], axis=0, out=thread_prefix[1:])
            offsets = np.ascontiguousarray(bucket_base[None, :] + thread_prefix)

            if packed:
                each_chunk(scatter_words, (keys,), shift, offsets, (kb,))
            else:
                each_chunk(scatter_chunk, (keys, idx), shift, offsets, (kb, ib))
                idx, ib = ib, idx
            keys, kb = kb, keys
        if not packed:
            return idx
        rows = keys.view(np.int64)

        def unpack(c: int) -> None:
            chunk = rows[bounds[c] : bounds[c + 1]]
            chunk &= (1 << row_bits) - 1

        list(ex.map(unpack, range(p)))
    return rows


def _radix_argsort(arr: np.ndarray) -> np.ndarray | None:
    """Stable ascending argsort via the Cython LSD radix kernel.

    Builds order-preserving ``uint64`` keys (vectorized) and defers the
    radix passes to ``pandas._libs.lazy_radix``. Order-preservation:

    - unsigned ints widen to ``uint64`` unchanged;
    - signed ints widen to ``int64`` and flip the sign bit;
    - floats widen to ``float64``; a set sign bit (negative) flips all
      bits, an unset one flips just the sign bit, giving a monotonic
      ``uint64`` image of IEEE-754 order. NaN never reaches here — the
      caller (`numpy_sort_indices`) replaces it with +/-inf first.

    Returns ``None`` for dtypes the kernel does not cover, so the caller
    falls back to NumPy.
    """
    kind = arr.dtype.kind
    if kind == "f":
        u = np.ascontiguousarray(arr, dtype=np.float64).view(np.uint64)
        # -0.0's bit pattern is exactly the sign bit (_SIGN64). It equals
        # +0.0, so it must not sort before it; excluding it from the
        # negative branch maps its key onto +0.0's, keeping the tie stable.
        neg = ((u >> np.uint64(63)) != 0) & (u != _SIGN64)
        keys = np.where(neg, ~u, u | _SIGN64).astype(np.uint64, copy=False)
    elif kind == "i":
        u = np.ascontiguousarray(arr, dtype=np.int64).view(np.uint64)
        keys = u ^ _SIGN64
    elif kind == "u":
        keys = np.ascontiguousarray(arr, dtype=np.uint64)
    else:
        return None

    if not len(keys):
        return np.empty(0, dtype=np.int64)
    # only the bits that the keys differ in are sorted by
    low = keys.min()
    bits = int(keys.max() - low).bit_length()
    if not bits:
        return np.arange(len(keys), dtype=np.int64)
    keys = keys - low

    if len(keys) >= RADIX_PARALLEL_MIN_ROWS:
        n_threads = thread_count()
        if n_threads > 1:
            return _radix_sort_parallel(keys, n_threads, bits)

    from pandas._libs.lazy_radix import radix_argsort_u64

    return radix_argsort_u64(keys, bits)


def stable_argsort(arr: np.ndarray) -> np.ndarray:
    """Stable argsort, accelerated for large numeric arrays.

    Stability is part of the lazy sort contract: it is the only tie
    order on which the eager evaluator, the NumPy engine, and the Arrow
    engine (whose sorts are stable) can all agree.

    Integer/unsigned/float arrays go through the Cython LSD radix argsort
    (`_radix_argsort`): thread-parallel above ``RADIX_PARALLEL_MIN_ROWS``,
    serial below. ``np.argsort`` handles small or non-numeric arrays.
    """
    if len(arr) >= RADIX_MIN_ROWS and arr.dtype.kind in "iuf":
        result = _radix_argsort(arr)
        if result is not None:
            return result
    return np.argsort(arr, kind="stable")


@register_kernel("sort_indices", "numpy")
def numpy_sort_indices(
    arr: np.ndarray,
    *,
    descending: bool = False,
    null_placement: str = "at_end",
) -> np.ndarray:
    """
    Return indices that would sort the array.

    Parameters
    ----------
    arr : np.ndarray
        Array to sort.
    descending : bool, default False
        Sort in descending order.
    null_placement : str, default "at_end"
        Where to place nulls: "at_start" or "at_end".

    Returns
    -------
    np.ndarray
        Indices that would sort the array.
    """
    # Missing values (NaN, NaT, None) go to one end in their original order,
    # in either direction, as eager ``sort_values(na_position=...)`` does;
    # they must not take part in the value sort (NaT compares as int64 min,
    # and object comparisons with NaT/None are undefined).
    missing = _sort_missing_mask(arr)
    if missing is None:
        return _stable_order(_sortable_values(arr), descending)
    valid_idx = np.flatnonzero(~missing)
    order = valid_idx[_stable_order(_sortable_values(arr[valid_idx]), descending)]
    missing_idx = np.flatnonzero(missing)
    if null_placement == "at_end":
        return np.concatenate([order, missing_idx])
    return np.concatenate([missing_idx, order])


def _sort_missing_mask(arr: np.ndarray) -> np.ndarray | None:
    """Mask of NaN / NaT / None entries, or None when there are none."""
    kind = arr.dtype.kind
    if kind in "fc":
        mask = np.isnan(arr)
    elif kind in "mM":
        mask = np.isnat(arr)
    elif kind == "O":
        import pandas as pd

        mask = pd.isna(arr)
    else:
        return None
    return mask if mask.any() else None


def _sortable_values(arr: np.ndarray) -> np.ndarray:
    """``arr`` (no missing values) in a form ``stable_argsort`` orders correctly:
    object values become sorted factorize codes, times their ticks."""
    if arr.dtype.kind in "mM":
        return arr.view(np.int64)
    if arr.dtype.kind == "O":
        return factorized(arr, sort=True)[0]
    return arr


def _stable_order(values: np.ndarray, descending: bool) -> np.ndarray:
    if descending:
        # Stable descending: a plain indices[::-1] would reverse the
        # order of tied rows. Stable-argsort the reversed view and map
        # positions back; ties keep their original relative order.
        n = len(values)
        return (n - 1 - stable_argsort(values[::-1]))[::-1]
    return stable_argsort(values)


@register_kernel("array_sort_indices", "numpy")
def numpy_array_sort_indices(
    arr: np.ndarray,
    *,
    order: str = "ascending",
    null_placement: str = "at_end",
) -> np.ndarray:
    """
    Return indices that would sort the array (simpler API).

    Parameters
    ----------
    arr : np.ndarray
        Array to sort.
    order : str, default "ascending"
        Sort order: "ascending" or "descending".
    null_placement : str, default "at_end"
        Where to place nulls: "at_start" or "at_end".

    Returns
    -------
    np.ndarray
        Indices that would sort the array.
    """
    return numpy_sort_indices(
        arr,
        descending=(order == "descending"),
        null_placement=null_placement,
    )


def _keys_in_one_word(
    keys: list[np.ndarray], descending: tuple[bool, ...]
) -> np.ndarray | None:
    """Keys of whole numbers as one number in the wanted order, missing ones last: one
    sort in place of one for each. None if a key has other values, or if the number
    and that of a row do not fit 64 bits."""
    n = len(keys[0])
    if len(keys) < 2 or n < max(RADIX_MIN_ROWS, 1):
        return None
    ranges = []
    bits = n.bit_length()
    for key in keys:
        found = _whole_range(key)
        if found is None:
            return None
        ranges.append(found)
        # (one number more, for the missing)
        bits += (found[1] - found[0] + 1).bit_length()
    if bits > 64:
        return None
    word = np.empty(n, dtype=np.uint64)

    def fill(lo: int, hi: int) -> None:
        out = np.zeros(hi - lo, dtype=np.int64)
        for key, (low, high), desc in zip(keys, ranges, descending, strict=True):
            values = key[lo:hi]
            if values.dtype.kind == "f":
                missing = low - 1 if desc else high + 1
                values = np.where(np.isnan(values), missing, values)
            values = values.astype(np.int64, copy=False)
            out <<= (high - low + 1).bit_length()
            out += (high - values) if desc else (values - low)
        word[lo:hi] = out.view(np.uint64)

    in_slices(n, fill)
    return word


def _whole_range(key: np.ndarray) -> tuple[int, int] | None:
    """The smallest and largest of a column of whole numbers below 2 ** 53, also held as
    floats with gaps; None for others."""
    if key.dtype not in (np.int64, np.int32, np.float64):
        return None
    floats = key.dtype.kind == "f"
    found: list[tuple[float, float]] = []

    def part(lo: int, hi: int) -> None:
        values = key[lo:hi]
        if not floats:
            found.append((values.min(), values.max()))
            return
        low, high = np.fmin.reduce(values), np.fmax.reduce(values)
        whole = (np.rint(values) == values) | np.isnan(values)
        # (below it for a column of other numbers)
        found.append((low, high) if whole.all() else (-np.inf, np.inf))

    if floats and np.rint(key[0]) != key[0] and not np.isnan(key[0]):
        return None
    in_slices(len(key), part)
    low = np.fmin.reduce([low for low, _ in found])
    high = np.fmax.reduce([high for _, high in found])
    if not (-(2**53) < low <= high < 2**53):  # (also if all are missing)
        return None
    return int(low), int(high)


def radix_lexsort(keys: list[np.ndarray], descending: tuple[bool, ...]) -> np.ndarray:
    """Stable multi-key argsort by composing per-key radix sorts.

    Lexicographic order results from stably sorting by each key from least-
    to most-significant: the final, most-significant sort groups by the
    primary key while every earlier sort survives as the tie-breaker. Each
    per-key sort goes through ``numpy_sort_indices`` (NaN placement,
    descending, and the parallel radix kernel for large numeric keys), so
    per-key direction is handled natively — no lexsort negate trick.

    ``keys`` are primary-first (``keys[0]`` is the primary sort key). At 10M
    rows / 2 numeric keys this is ~6x faster than Arrow's table
    ``sort_indices`` (382 ms vs 2200 ms) and beats NumPy's ``lexsort`` by
    ~26x. Caller guarantees every key is a numeric NumPy array.

    The least-significant-key-first stable composition is the textbook
    radix approach to multi-field keys (Knuth, TAOCP Vol. 3, §5.2.5) and is
    exactly the contract of ``numpy.lexsort`` (last key primary, stable) —
    https://numpy.org/doc/stable/reference/generated/numpy.lexsort.html —
    which this matches while sourcing each per-key sort from the parallel
    radix kernel instead of NumPy's timsort.
    """
    word = _keys_in_one_word(keys, descending)
    if word is not None:
        return stable_argsort(word)
    perm: np.ndarray | None = None
    for i in range(len(keys) - 1, -1, -1):
        key_in_order = keys[i] if perm is None else keys[i][perm]
        sub = numpy_sort_indices(key_in_order, descending=descending[i])
        perm = sub if perm is None else perm[sub]
    assert perm is not None  # keys is non-empty for a multi-key sort
    return perm


# =============================================================================
# Take/Gather Operations
# =============================================================================


_TAKE_CLIP_MIN_ROWS = 10_000


@register_kernel("take", "numpy")
def numpy_take(
    arr: np.ndarray,
    indices: np.ndarray,
) -> np.ndarray:
    """
    Select elements from array by indices.

    Parameters
    ----------
    arr : np.ndarray
        Source array.
    indices : np.ndarray
        Indices to select.

    Returns
    -------
    np.ndarray
        Elements at the specified indices.
    """
    n = len(indices)
    if (
        n >= _TAKE_CLIP_MIN_ROWS
        and arr.ndim == 1
        and isinstance(indices, np.ndarray)
        and indices.dtype.kind in "iu"
        and not arr.dtype.hasobject
        and 0 <= int(indices.min())
        and int(indices.max()) < len(arr)
    ):
        # In bounds and non-negative, so ``mode="clip"`` gives the same
        # result; the default ``"raise"`` goes through a buffered path that
        # is slower and does not scale across threads.
        out = np.empty(n, dtype=arr.dtype)
        np.take(arr, indices, out=out, mode="clip")
        return out
    return np.take(arr, indices)


# =============================================================================
# Unique/Distinct Operations
# =============================================================================


@register_kernel("unique", "numpy")
def numpy_unique(arr: np.ndarray) -> np.ndarray:
    """
    Return unique values in the array.

    Parameters
    ----------
    arr : np.ndarray
        Input array.

    Returns
    -------
    np.ndarray
        Unique values (sorted).
    """
    return sorted_distinct(arr)


@register_kernel("unique_indices", "numpy")
def numpy_unique_indices(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Return unique values and their first occurrence indices.

    Parameters
    ----------
    arr : np.ndarray
        Input array.

    Returns
    -------
    tuple of np.ndarray
        (unique_values, indices of first occurrence, ascending)
    """
    # Sortedness-aware first-occurrence detection. np.unique(return_index=
    # True) forces a stable argsort, which made Distinct scale superlinearly
    # on random keys (TPC-H q22 at SF-3: 17x slower than hashing) - but on
    # already-sorted keys the sort is nearly free while hashing pays full
    # price (q4's ordered l_orderkey: 159 ms sort vs 407 ms hash). So:
    # sorted integer input (O(n) check, short-circuits fast on random data)
    # -> diff-based run starts with no sort or hash at all; anything else ->
    # pandas' hash-based duplicated(). Indices are ascending in both paths.
    if arr.dtype.kind in "iu" and len(arr):
        if not bool((arr[1:] < arr[:-1]).any()):  # already sorted
            change = np.flatnonzero(arr[1:] != arr[:-1])
            indices = np.concatenate(([0], change + 1))
            return arr[indices], indices
    import pandas as pd

    mask = pd.Series(arr).duplicated().to_numpy()
    indices = np.flatnonzero(~mask)
    return arr[indices], indices


# =============================================================================
# Set Membership Operations
# =============================================================================


@register_kernel("is_in", "numpy")
def numpy_is_in(
    arr: np.ndarray,
    value_set: np.ndarray,
) -> np.ndarray:
    """
    Check if elements are in a set of values.

    Parameters
    ----------
    arr : np.ndarray
        Input array.
    value_set : np.ndarray
        Set of values to check membership against.

    Returns
    -------
    np.ndarray
        Boolean array indicating membership.
    """
    return np.isin(arr, value_set)


# =============================================================================
# Ranking Operations (for TopK)
# =============================================================================


# shorter columns are ranked in eager pandas
RANK_MIN_ROWS = 20_000


@register_kernel("rank", "numpy")
def numpy_rank(
    arr: np.ndarray,
    *,
    method: str = "min",
    ascending: bool = True,
) -> np.ndarray:
    """
    Rank each element as eager ``Series.rank`` ranks a NumPy column.

    Parameters
    ----------
    arr : np.ndarray
        Input array.
    method : str, default "min"
        How to handle ties: "min", "max", "first", "dense", "average".
    ascending : bool, default True
        Rank in ascending order.

    Returns
    -------
    np.ndarray
        1-based ranks as float64; a missing value (NaN, NaT, None) stays NaN.
    """
    if len(arr) >= RANK_MIN_ROWS and arr.dtype.kind in "iuf":
        ranks = _rank_by_radix_sort(arr, method, ascending)
        if ranks is not None:
            return ranks
    from pandas.core.algorithms import rank

    return rank(arr, method=method, ascending=ascending)  # type: ignore[arg-type]


def _rank_by_radix_sort(
    arr: np.ndarray, method: str, ascending: bool
) -> np.ndarray | None:
    """``numpy_rank`` of a long column of numbers, sorted on several threads (2M
    floats: 330 ms in eager pandas, 90 here)."""
    missing = np.isnan(arr) if arr.dtype.kind == "f" else None
    rows = None
    if missing is not None and missing.any():
        rows = np.flatnonzero(~missing)
        arr = arr[rows]
    if not ascending:
        # ties stay in the order of the rows
        arr = -arr if arr.dtype.kind == "f" else ~arr
    order = _radix_argsort(arr)
    if order is None or not len(order):
        return None
    in_order = arr[order]
    n = len(order)
    if method == "first":
        by_place = np.arange(1, n + 1, dtype=np.float64)
    else:
        is_new = np.empty(n, dtype=bool)
        is_new[0] = True
        np.not_equal(in_order[1:], in_order[:-1], out=is_new[1:])
        starts = np.flatnonzero(is_new)
        if method == "dense":
            of_run = np.arange(1, len(starts) + 1, dtype=np.float64)
        else:
            ends = np.append(starts[1:], n)
            of_run = {
                "min": starts + 1.0,
                "max": ends * 1.0,
                "average": (starts + 1 + ends) / 2,
            }[method]
        by_place = (
            of_run if len(starts) == n else np.repeat(of_run, np.diff(starts, append=n))
        )
    if rows is not None:
        assert missing is not None
        out = np.full(len(missing), np.nan)
        out[rows[order]] = by_place
    else:
        out = np.empty(n)
        out[order] = by_place
    return out


@register_kernel("dense_rank", "numpy")
def numpy_dense_rank(arr: np.ndarray) -> np.ndarray:
    """Dense rank (no gaps) as eager ``Series.rank(method="dense")``."""
    return numpy_rank(arr, method="dense")


# Largest k selected with a heap rather than np.partition.
_HEAP_SELECT_MAX_K = 1024


@register_kernel("select_k_unstable", "numpy")
def numpy_select_k(
    arr: np.ndarray,
    k: int,
    *,
    order: str = "ascending",
) -> np.ndarray:
    """
    Select indices of k smallest or largest elements.

    Parameters
    ----------
    arr : np.ndarray
        Input array.
    k : int
        Number of elements to select.
    order : str, default "ascending"
        "ascending" for smallest, "descending" for largest.

    Returns
    -------
    np.ndarray
        Indices of selected elements (sorted by value), as a stable sort
        followed by ``[:k]`` gives them: tied rows keep their input order, and
        a tie at the k-th place keeps the earliest rows.
    """
    if k <= 0:
        return np.array([], dtype=np.intp)
    if k >= len(arr) or arr.dtype.kind == "O" or _sort_missing_mask(arr) is not None:
        # missing values must go last in either direction: the full sort
        # places them; argpartition would treat NaN as largest
        return numpy_sort_indices(arr, descending=order == "descending")[:k]

    descending = order == "descending"
    # the k-th value in the requested order; partition leaves ties unordered,
    # so the rows are chosen by comparison with it, in position order
    kth = len(arr) - k if descending else k - 1
    # a datetime without NaT orders as its integer, which NumPy selects on
    # several times faster
    values = arr.view(np.int64) if arr.dtype.kind in "mM" else arr
    if k <= _HEAP_SELECT_MAX_K and (
        values.dtype.kind == "i" or (values.dtype.kind == "u" and values.itemsize < 8)
    ):
        # one pass with a heap of k: np.partition degenerates on values that
        # nearly all tie (20M group counts of 1 with a few 2s, the k-th
        # from the top: 1.2 s against 0.08 for random values)
        from pandas._libs.lazy_groupby import top_k_positions

        chosen = top_k_positions(
            np.ascontiguousarray(values, dtype=np.int64),
            np.arange(len(values), dtype=np.int64),
            k,
            descending,
        )
        selected = np.sort(chosen.astype(np.intp, copy=False))
        return selected[_stable_order(arr[selected], descending)]
    boundary = np.partition(values, kth)[kth]
    better = np.flatnonzero(values > boundary if descending else values < boundary)
    ties = np.flatnonzero(values == boundary)[: k - len(better)]
    selected = np.sort(np.concatenate([better, ties]))
    return selected[_stable_order(arr[selected], descending)]


# =============================================================================
# If-Else / Where Operations
# =============================================================================


@register_kernel("if_else", "numpy")
def numpy_if_else(
    condition: np.ndarray,
    true_value: np.ndarray | float | int,
    false_value: np.ndarray | float | int,
) -> np.ndarray:
    """
    Choose elements based on condition.

    Parameters
    ----------
    condition : np.ndarray
        Boolean condition array.
    true_value : np.ndarray or scalar
        Values to use where condition is True.
    false_value : np.ndarray or scalar
        Values to use where condition is False.

    Returns
    -------
    np.ndarray
        Result array.
    """
    return np.where(condition, true_value, false_value)


@register_kernel("case_when", "numpy")
def numpy_case_when(
    *args: Any,
) -> np.ndarray:
    """
    Case-when expression (multiple conditions).

    Parameters
    ----------
    *args
        Alternating (condition, value) pairs, ending with a default value.
        E.g., (cond1, val1, cond2, val2, default)

    Returns
    -------
    np.ndarray
        Result array.
    """
    if len(args) < 3:
        raise ValueError(
            "case_when requires at least one condition-value pair and a default"
        )

    # Last arg is the default
    default = args[-1]

    # Start with default and work backwards
    if isinstance(default, np.ndarray):
        result = default.copy()
    else:
        # Need to determine size from conditions
        size = len(args[0])
        result = np.full(size, default)

    # Apply conditions in reverse order (later conditions override earlier)
    for i in range(len(args) - 3, -1, -2):
        condition = args[i]
        value = args[i + 1]
        result = np.where(condition, value, result)

    return result


# =============================================================================
