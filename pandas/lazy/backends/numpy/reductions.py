"""Totals of a whole column held in NumPy (missing values skipped)."""

from __future__ import annotations

from typing import Any

import numpy as np

from pandas.lazy.backends import register_kernel
from pandas.lazy.backends._bottleneck import (
    bn,
    use_bottleneck,
)
from pandas.lazy.backends.numpy.distinct import distinct_count
from pandas.lazy.threads import (
    elementwise_pool,
    on_engine_thread,
    thread_count,
    threads_for,
)


def _has_nan(arr: np.ndarray) -> bool:
    """Fast NaN presence check for float arrays via Bottleneck's short-circuit.

    Only floats can hold NaN, so callers gate on ``dtype.kind == "f"`` before
    using this.
    """
    return bool(bn.anynan(arr))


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
    step = -(-n // threads_for(n, _SLICED_REDUCE_MIN_ROWS))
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
    nt = threads_for(len(arr), _PARTED_N_UNIQUE_MIN_ROWS)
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
    """Compute quantile of array elements."""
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
