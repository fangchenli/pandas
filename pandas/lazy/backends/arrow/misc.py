"""
Arrow miscellaneous kernel implementations.

This module contains:
- Shift/Lag/Lead operations
- Fill NA variants

diff, pct_change and interpolate have no Arrow kernel: their earlier versions
round-tripped through NumPy. Storage decides, so an Arrow column's diff runs in
eager pandas instead (see ``ArrayEvaluator._eager_call``).

NOTE: Rolling window operations (rolling_sum, rolling_mean, rolling_min, rolling_max,
rolling_std, rolling_var, rolling_median, rolling_argmin, rolling_argmax, rolling_rank)
are NOT implemented for Arrow because PyArrow doesn't have native rolling window
functions. The kernel dispatcher should route these to the NumPy backend instead,
which has optimized O(n) implementations with optional Bottleneck acceleration.
See pandas/lazy/backends/numpy/misc.py for the implementations.
"""

from typing import Any

import pyarrow as pa
import pyarrow.compute as pc

from pandas.lazy.backends import (
    KernelUnavailable,
    register_kernel,
)
from pandas.lazy.backends.convert import in_one_piece
from pandas.lazy.backends.types import PyArrowArray

# =============================================================================
# Shift/Lag/Lead Kernels
# =============================================================================


@register_kernel("shift", "arrow")
def arrow_shift(
    arr: PyArrowArray, periods: int = 1, fill_value: Any = None
) -> PyArrowArray:
    """
    Shift array values by specified number of periods.

    Parameters
    ----------
    arr : PyArrowArray
        Input array.
    periods : int, default 1
        Number of periods to shift. Positive shifts forward, negative shifts backward.
    fill_value : Any, default None
        Value to use for filling gaps.

    Returns
    -------
    PyArrowArray
        Shifted array.
    """
    # Arrow-native: slice and pad with nulls (or fill_value). Ints keep their
    # type (nulls, not a float NaN cast) and the column never leaves Arrow.
    if isinstance(arr, pa.ChunkedArray):
        arr = in_one_piece(arr)
    n = len(arr)
    k = min(abs(periods), n)
    if fill_value is None:
        pad = pa.nulls(k, type=arr.type)
    else:
        fill = pa.scalar(fill_value)
        if fill.type != arr.type:
            fill = fill.cast(arr.type)
        pad = pa.repeat(fill, k)
    if periods >= 0:
        return pa.concat_arrays([pad, arr.slice(0, n - k)])
    return pa.concat_arrays([arr.slice(k), pad])


@register_kernel("lag", "arrow")
def arrow_lag(
    arr: PyArrowArray, periods: int = 1, fill_value: Any = None
) -> PyArrowArray:
    """
    Get lagged values (shift forward).

    This is an alias for shift with positive periods.

    Parameters
    ----------
    arr : PyArrowArray
        Input array.
    periods : int, default 1
        Number of periods to lag.
    fill_value : Any, default None
        Value to use for filling gaps.

    Returns
    -------
    PyArrowArray
        Lagged array.
    """
    return arrow_shift(arr, periods=abs(periods), fill_value=fill_value)


@register_kernel("lead", "arrow")
def arrow_lead(
    arr: PyArrowArray, periods: int = 1, fill_value: Any = None
) -> PyArrowArray:
    """
    Get lead values (shift backward).

    This is an alias for shift with negative periods.

    Parameters
    ----------
    arr : PyArrowArray
        Input array.
    periods : int, default 1
        Number of periods to lead.
    fill_value : Any, default None
        Value to use for filling gaps.

    Returns
    -------
    PyArrowArray
        Lead array.
    """
    return arrow_shift(arr, periods=-abs(periods), fill_value=fill_value)


# =============================================================================
# Fill NA Variant Kernels
# =============================================================================


@register_kernel("ffill", "arrow")
def arrow_ffill(arr: PyArrowArray, limit: int | None = None) -> PyArrowArray:
    """
    Forward fill missing values.

    Parameters
    ----------
    arr : PyArrowArray
        Input array with potential missing values.
    limit : int or None
        Maximum number of consecutive NaN values to forward fill.

    Returns
    -------
    PyArrowArray
        Array with forward-filled values.
    """
    # PyArrow has fill_null_forward
    if limit is None:
        return pc.fill_null_forward(arr)

    # A limited fill has no Arrow kernel; eager pandas handles it.
    raise KernelUnavailable("ffill with limit")


@register_kernel("bfill", "arrow")
def arrow_bfill(arr: PyArrowArray, limit: int | None = None) -> PyArrowArray:
    """
    Backward fill missing values.

    Parameters
    ----------
    arr : PyArrowArray
        Input array with potential missing values.
    limit : int or None
        Maximum number of consecutive NaN values to backward fill.

    Returns
    -------
    PyArrowArray
        Array with backward-filled values.
    """
    # PyArrow has fill_null_backward
    if limit is None:
        return pc.fill_null_backward(arr)

    # A limited fill has no Arrow kernel; eager pandas handles it.
    raise KernelUnavailable("bfill with limit")


# =============================================================================
# Clip/Between Kernels
# =============================================================================


@register_kernel("clip", "arrow")
def arrow_clip(arr: PyArrowArray, lower: Any = None, upper: Any = None) -> PyArrowArray:
    """
    Clip (limit) array values to a given range.

    Parameters
    ----------
    arr : PyArrowArray
        Input array.
    lower : scalar, optional
        Minimum value. Values below this will be set to lower.
    upper : scalar, optional
        Maximum value. Values above this will be set to upper.

    Returns
    -------
    PyArrowArray
        Clipped array.
    """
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
    """
    Check if values are between left and right bounds.

    Parameters
    ----------
    arr : PyArrowArray
        Input array.
    left : scalar
        Left bound.
    right : scalar
        Right bound.
    inclusive : str, default "both"
        Include boundaries: "both", "neither", "left", or "right".

    Returns
    -------
    PyArrowArray
        Boolean array indicating if values are in range.
    """
    if inclusive == "both":
        return pc.and_(pc.greater_equal(arr, left), pc.less_equal(arr, right))
    elif inclusive == "neither":
        return pc.and_(pc.greater(arr, left), pc.less(arr, right))
    elif inclusive == "left":
        return pc.and_(pc.greater_equal(arr, left), pc.less(arr, right))
    elif inclusive == "right":
        return pc.and_(pc.greater(arr, left), pc.less_equal(arr, right))
    else:
        raise ValueError(f"Invalid inclusive value: {inclusive}")
