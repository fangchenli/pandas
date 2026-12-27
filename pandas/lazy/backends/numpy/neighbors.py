"""Kernels that read the rows before or after, for a column held in NumPy: shifts,
differences, fills and interpolation."""

from __future__ import annotations

from typing import Any

import numpy as np

from pandas.lazy.backends import register_kernel
from pandas.lazy.backends._bottleneck import (
    bn,
    use_bottleneck,
)


@register_kernel("shift", "numpy")
def numpy_shift(
    arr: np.ndarray, periods: int = 1, fill_value: Any = None
) -> np.ndarray:
    """Shift array values by specified number of periods."""
    n = len(arr)
    dtype = arr.dtype

    # Determine fill value
    fill_val: Any
    if fill_value is None:
        if dtype.kind in "mM":
            fill_val = np.array("NaT", dtype=dtype)[()]
        elif np.issubdtype(dtype, np.floating):
            fill_val = np.nan
        elif np.issubdtype(dtype, np.integer):
            # Convert to float to support NaN
            arr = arr.astype(float)
            fill_val = np.nan
        else:
            # an object column, as eager: NaN beside booleans, None
            # beside anything else
            fill_val = np.nan if dtype.kind == "b" else None
            arr = arr.astype(object)
    else:
        fill_val = fill_value

    result = np.empty(n, dtype=arr.dtype)

    if periods > 0:
        result[:periods] = fill_val
        if periods < n:
            result[periods:] = arr[:-periods]
    elif periods < 0:
        result[periods:] = fill_val
        if -periods < n:
            result[:periods] = arr[-periods:]
    else:
        result = arr.copy()

    return result


@register_kernel("lag", "numpy")
def numpy_lag(arr: np.ndarray, periods: int = 1, fill_value: Any = None) -> np.ndarray:
    """The values ``periods`` rows before."""
    return numpy_shift(arr, abs(periods), fill_value)


@register_kernel("lead", "numpy")
def numpy_lead(arr: np.ndarray, periods: int = 1, fill_value: Any = None) -> np.ndarray:
    """The values ``periods`` rows after."""
    return numpy_shift(arr, -abs(periods), fill_value)


@register_kernel("diff", "numpy")
def numpy_diff(arr: np.ndarray, periods: int = 1) -> np.ndarray:
    """Calculate the difference between consecutive values."""
    if arr.dtype.kind not in "iu":
        arr = arr.astype(float)
    n = len(arr)
    result = np.empty(n)
    if arr.dtype.kind == "i" and 0 < abs(periods) < n and _int64_differences_fit(arr):
        # the integer loop, cast as it is written out: exact, one pass
        if periods > 0:
            result[:periods] = np.nan
            np.subtract(arr[periods:], arr[:-periods], out=result[periods:])
        else:
            result[periods:] = np.nan
            np.subtract(arr[:periods], arr[-periods:], out=result[:periods])
        return result
    result[:] = np.nan

    if periods == 0:
        result = _difference(arr, arr)  # 0, missing where the value is
    elif periods > 0 and periods < n:
        result[periods:] = _difference(arr[periods:], arr[:-periods])
    elif periods < 0 and -periods < n:
        result[:periods] = _difference(arr[:periods], arr[-periods:])

    return result


def _int64_differences_fit(arr: np.ndarray) -> bool:
    """Whether every difference of two values of a signed integer array
    fits in int64 (always for a narrower type)."""
    if arr.dtype.itemsize < 8:
        return True
    return int(arr.max()) - int(arr.min()) < 2**63


def _difference(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """``x - y`` as float64, the integers subtracted exactly first.

    Casting to float first loses the difference of two integers above
    2**53 (``2**53 + 1 - 2**53`` would be 0). Signed integers subtract in
    int64; where that overflows, the floats are subtracted instead. An
    unsigned 64-bit difference is taken in the direction that does not wrap.
    """
    if x.dtype.kind == "f":
        return x - y
    if x.dtype == np.uint64:
        ge = x >= y
        return np.where(ge, (x - y).astype(np.float64), -(y - x).astype(np.float64))
    x = x.astype(np.int64, copy=False)
    y = y.astype(np.int64, copy=False)
    d = x - y
    out = d.astype(np.float64)
    overflow = ((x ^ y) & (x ^ d)) < 0
    if overflow.any():
        out[overflow] = x[overflow].astype(np.float64) - y[overflow].astype(np.float64)
    return out


@register_kernel("pct_change", "numpy")
def numpy_pct_change(arr: np.ndarray, periods: int = 1) -> np.ndarray:
    """Calculate percentage change between consecutive values."""
    arr = arr.astype(float)
    n = len(arr)
    result = np.full(n, np.nan)

    if periods > 0 and periods < n:
        with np.errstate(divide="ignore", invalid="ignore"):
            result[periods:] = (arr[periods:] - arr[:-periods]) / arr[:-periods]
    elif periods < 0 and -periods < n:
        with np.errstate(divide="ignore", invalid="ignore"):
            result[:periods] = (arr[:periods] - arr[-periods:]) / arr[-periods:]

    return result


@register_kernel("ffill", "numpy")
def numpy_ffill(arr: np.ndarray, limit: int | None = None) -> np.ndarray:
    """Forward fill missing values.

    Uses Bottleneck's push when available, otherwise O(n) vectorized algorithm.
    """
    # Convert to float for NaN support
    if not np.issubdtype(arr.dtype, np.floating):
        arr = arr.astype(np.float64)

    n = len(arr)
    if n == 0:
        return arr.copy()

    # Try Bottleneck fast path
    # bn.push: n parameter is the fill limit (None = fill all)
    if use_bottleneck():
        try:
            return bn.push(arr, n=limit)
        except (TypeError, ValueError):
            pass  # Fall through to NumPy implementation

    # Check for NaN - if none, return copy
    mask = np.isnan(arr)
    if not mask.any():
        return arr.copy()

    # Vectorized forward fill using maximum.accumulate trick
    # Create index array where valid values have their own index, NaN have 0
    idx = np.where(~mask, np.arange(n), 0)
    # Use maximum.accumulate to propagate valid indices forward
    np.maximum.accumulate(idx, out=idx)
    # Use the propagated indices to fill values
    result = arr[idx]

    # Handle limit if specified
    if limit is not None:
        # Compute cumulative count of consecutive NaNs
        cumsum_nan = np.cumsum(mask)
        # At each position, count consecutive NaNs = cumsum_nan - cumsum_nan[last_valid]
        # Find the cumsum at last valid index for each position
        last_valid_cumsum = np.where(~mask, cumsum_nan, 0)
        np.maximum.accumulate(last_valid_cumsum, out=last_valid_cumsum)
        consecutive_nans = cumsum_nan - last_valid_cumsum
        # Reset values that exceed limit
        exceed_mask = consecutive_nans > limit
        if exceed_mask.any():
            result = result.copy()  # Only copy if we need to modify
            result[exceed_mask] = np.nan

    return result


@register_kernel("bfill", "numpy")
def numpy_bfill(arr: np.ndarray, limit: int | None = None) -> np.ndarray:
    """``ffill`` from the last row to the first."""
    return numpy_ffill(arr[::-1], limit)[::-1].copy()


@register_kernel("interpolate_linear", "numpy")
def numpy_interpolate_linear(arr: np.ndarray) -> np.ndarray:
    """Linearly interpolate missing values."""
    result = arr.copy().astype(float)
    n = len(result)

    # Find indices of valid values
    mask = ~np.isnan(result)
    if not mask.any():
        return result

    valid_indices = np.where(mask)[0]
    valid_values = result[valid_indices]

    # Interpolate
    all_indices = np.arange(n)
    result = np.interp(all_indices, valid_indices, valid_values)

    # Leading NaNs stay NaN (pandas' default limit_direction="forward" cannot
    # fill before the first valid value). Trailing NaNs are forward-filled with
    # the last valid value -- which np.interp's edge-clamp already produced, so
    # they are intentionally NOT re-masked here.
    if valid_indices[0] > 0:
        result[: valid_indices[0]] = np.nan

    return result
