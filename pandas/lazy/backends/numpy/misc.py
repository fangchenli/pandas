"""
NumPy miscellaneous kernel implementations.

This module contains:
- Rolling window operations (with optional Bottleneck acceleration)
- Shift/Lag/Lead operations
- Fill NA variants (vectorized)

When Bottleneck is installed and enabled via pd.set_option("compute.use_bottleneck"),
rolling window and fill operations use Bottleneck's C-optimized implementations
for significantly better performance.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from pandas.lazy.backends import register_kernel
from pandas.lazy.backends._bottleneck import (
    bn,
    use_bottleneck,
)

# =============================================================================
# Rolling Window Helper Functions (Vectorized)
# =============================================================================


def _get_rolling_valid_counts(arr: np.ndarray, window: int) -> np.ndarray:
    """
    Compute rolling count of valid (non-NaN) values using O(n) cumsum.

    Returns array of length n with valid counts for each position.
    """
    n = len(arr)
    is_valid = ~np.isnan(arr)
    valid_cumsum = np.cumsum(is_valid)

    # For positions < window, the count is just cumsum up to that point
    # For positions >= window, count = cumsum[i] - cumsum[i - window]
    counts = np.zeros(n, dtype=np.int64)

    # Ramp-up: counts[i] = valid_cumsum[i]
    ramp_up_end = min(window - 1, n)
    counts[:ramp_up_end] = valid_cumsum[:ramp_up_end]

    # Main: counts[i] = valid_cumsum[i] - valid_cumsum[i - window]
    if n >= window:
        counts[window - 1 :] = valid_cumsum[window - 1 :] - np.concatenate(
            [[0], valid_cumsum[: n - window]]
        )

    return counts


_QUIET_REDUCE = {np.nanmin: np.fmin.reduce, np.nanmax: np.fmax.reduce}


def _rolling_apply_vectorized(
    arr: np.ndarray,
    window: int,
    min_periods: int,
    agg_func: Any,
    handle_nan: bool = True,
) -> np.ndarray:
    """
    Vectorized rolling window aggregation using sliding_window_view.

    Used for min/max where cumsum trick doesn't apply.
    """
    n = len(arr)
    arr = arr.astype(float)
    result = np.full(n, np.nan)

    if n == 0 or window <= 0:
        return result

    # A window with no value answers NaN. NumPy's nan-functions warn on
    # one (nanargmin raises), so min and max reduce with fmin / fmax,
    # which skip NaN quietly, and the others see only windows with a value.
    reduce = _QUIET_REDUCE.get(agg_func)

    # Compute valid counts using O(n) cumsum method
    valid_counts = _get_rolling_valid_counts(arr, window)

    # For the "ramp-up" period (first window-1 elements), we need special handling
    for i in range(min(window - 1, n)):
        window_data = arr[: i + 1]
        if handle_nan:
            if valid_counts[i] >= max(min_periods, 1):
                result[i] = agg_func(window_data)
        elif len(window_data) >= min_periods and valid_counts[i]:
            result[i] = agg_func(window_data)

    # For the main portion, use sliding_window_view
    if n >= window:
        windows = sliding_window_view(arr, window)
        counts = valid_counts[window - 1 :]
        if reduce is not None:
            agg_values = reduce(windows, axis=1)
        else:
            some = counts > 0
            if some.all():
                agg_values = agg_func(windows, axis=1)
            else:
                agg_values = np.full(len(counts), np.nan)
                if some.any():
                    agg_values[some] = agg_func(windows[some], axis=1)

        if handle_nan:
            mask = counts >= min_periods
            result[window - 1 :] = np.where(mask, agg_values, np.nan)
        else:
            result[window - 1 :] = agg_values

    return result


# Rolling Window Kernels
# =============================================================================


@register_kernel("rolling_sum", "numpy")
def numpy_rolling_sum(
    arr: np.ndarray, window: int, min_periods: int | None = None
) -> np.ndarray:
    """
    Calculate rolling sum over a window.

    Eager's algorithm, which keeps what rounding loses: a difference of
    running totals (Bottleneck's too) stays wrong after one inf or one very
    large value.

    Parameters
    ----------
    arr : np.ndarray
        Input numeric array.
    window : int
        Size of the rolling window.
    min_periods : int or None
        Minimum number of observations required. Defaults to window size.

    Returns
    -------
    np.ndarray
        Rolling sum values.
    """
    return _pandas_rolling(arr, window, min_periods).sum().to_numpy()


@register_kernel("rolling_mean", "numpy")
def numpy_rolling_mean(
    arr: np.ndarray, window: int, min_periods: int | None = None
) -> np.ndarray:
    """
    Calculate rolling mean over a window.

    Eager's algorithm, which keeps what rounding loses: a difference of
    running totals (Bottleneck's too) stays wrong after one inf or one very
    large value.

    Parameters
    ----------
    arr : np.ndarray
        Input numeric array.
    window : int
        Size of the rolling window.
    min_periods : int or None
        Minimum number of observations required. Defaults to window size.

    Returns
    -------
    np.ndarray
        Rolling mean values.
    """
    return _pandas_rolling(arr, window, min_periods).mean().to_numpy()


def _infinite_as_missing(arr: np.ndarray) -> np.ndarray:
    """A float column with +-inf as NaN: eager's rolling windows read an
    infinite value as missing (on every storage), so a window holding one
    has one value fewer."""
    if arr.dtype.kind == "f":
        inf = np.isinf(arr)
        if inf.any():
            return np.where(inf, np.nan, arr)
    return arr


@register_kernel("rolling_min", "numpy")
def numpy_rolling_min(
    arr: np.ndarray, window: int, min_periods: int | None = None
) -> np.ndarray:
    """
    Calculate rolling minimum over a window.

    Uses Bottleneck's move_min when available.

    Parameters
    ----------
    arr : np.ndarray
        Input numeric array.
    window : int
        Size of the rolling window.
    min_periods : int or None
        Minimum number of observations required. Defaults to window size.

    Returns
    -------
    np.ndarray
        Rolling minimum values.
    """
    if min_periods is None:
        min_periods = window
    arr = _infinite_as_missing(arr)

    # Try Bottleneck fast path
    if use_bottleneck() and arr.dtype != object:
        try:
            arr_float = arr.astype(np.float64, copy=False)
            return bn.move_min(arr_float, window, min_count=min_periods)
        except (TypeError, ValueError):
            pass  # Fall through to NumPy implementation

    # NumPy fallback
    return _rolling_apply_vectorized(arr, window, min_periods, np.nanmin)


@register_kernel("rolling_max", "numpy")
def numpy_rolling_max(
    arr: np.ndarray, window: int, min_periods: int | None = None
) -> np.ndarray:
    """
    Calculate rolling maximum over a window.

    Uses Bottleneck's move_max when available.

    Parameters
    ----------
    arr : np.ndarray
        Input numeric array.
    window : int
        Size of the rolling window.
    min_periods : int or None
        Minimum number of observations required. Defaults to window size.

    Returns
    -------
    np.ndarray
        Rolling maximum values.
    """
    if min_periods is None:
        min_periods = window
    arr = _infinite_as_missing(arr)

    # Try Bottleneck fast path
    if use_bottleneck() and arr.dtype != object:
        try:
            arr_float = arr.astype(np.float64, copy=False)
            return bn.move_max(arr_float, window, min_count=min_periods)
        except (TypeError, ValueError):
            pass  # Fall through to NumPy implementation

    # NumPy fallback
    return _rolling_apply_vectorized(arr, window, min_periods, np.nanmax)


@register_kernel("rolling_std", "numpy")
def numpy_rolling_std(
    arr: np.ndarray, window: int, min_periods: int | None = None, ddof: int = 1
) -> np.ndarray:
    """
    Calculate rolling standard deviation over a window.

    Eager's algorithm, which keeps what rounding loses: a difference of
    running totals (Bottleneck's too) stays wrong after one inf or one very
    large value.

    Parameters
    ----------
    arr : np.ndarray
        Input numeric array.
    window : int
        Size of the rolling window.
    min_periods : int or None
        Minimum number of observations required. Defaults to window size.
    ddof : int, default 1
        Delta degrees of freedom.

    Returns
    -------
    np.ndarray
        Rolling standard deviation values.
    """
    return _pandas_rolling(arr, window, min_periods).std(ddof=ddof).to_numpy()


@register_kernel("rolling_var", "numpy")
def numpy_rolling_var(
    arr: np.ndarray, window: int, min_periods: int | None = None, ddof: int = 1
) -> np.ndarray:
    """
    Calculate rolling variance over a window.

    Eager's algorithm, which keeps what rounding loses: a difference of
    running totals (Bottleneck's too) stays wrong after one inf or one very
    large value.

    Parameters
    ----------
    arr : np.ndarray
        Input numeric array.
    window : int
        Size of the rolling window.
    min_periods : int or None
        Minimum number of observations required. Defaults to window size.
    ddof : int, default 1
        Delta degrees of freedom.

    Returns
    -------
    np.ndarray
        Rolling variance values.
    """
    return _pandas_rolling(arr, window, min_periods).var(ddof=ddof).to_numpy()


@register_kernel("rolling_median", "numpy")
def numpy_rolling_median(
    arr: np.ndarray, window: int, min_periods: int | None = None
) -> np.ndarray:
    """
    Calculate rolling median over a window.

    Uses Bottleneck's move_median when available (much faster).

    Parameters
    ----------
    arr : np.ndarray
        Input numeric array.
    window : int
        Size of the rolling window.
    min_periods : int or None
        Minimum number of observations required. Defaults to window size.

    Returns
    -------
    np.ndarray
        Rolling median values.
    """
    if min_periods is None:
        min_periods = window
    arr = _infinite_as_missing(arr)

    # Try Bottleneck fast path
    if use_bottleneck() and arr.dtype != object:
        try:
            arr_float = arr.astype(np.float64, copy=False)
            return bn.move_median(arr_float, window, min_count=min_periods)
        except (TypeError, ValueError):
            pass  # Fall through to NumPy implementation

    # NumPy fallback using sliding_window_view + np.nanmedian
    return _rolling_apply_vectorized(arr, window, min_periods, np.nanmedian)


@register_kernel("rolling_argmin", "numpy")
def numpy_rolling_argmin(
    arr: np.ndarray, window: int, min_periods: int | None = None
) -> np.ndarray:
    """
    Calculate rolling argmin - index of minimum value in each window.

    The index counts from the window's start; missing values are skipped,
    and a window with no value gives NaN.

    Parameters
    ----------
    arr : np.ndarray
        Input numeric array.
    window : int
        Size of the rolling window.
    min_periods : int or None
        Minimum number of observations required. Defaults to window size.

    Returns
    -------
    np.ndarray
        Rolling argmin values (index within window).
    """
    if min_periods is None:
        min_periods = window

    # Not Bottleneck's move_argmin: it counts from the window's end and
    # takes the last of equal values; this counts from the window's start
    # and takes the first, as the pandas evaluator does.
    # ±inf is missing, as to every rolling statistic of the pandas evaluator
    arr = _infinite_as_missing(arr)
    return _rolling_apply_vectorized(arr, window, min_periods, np.nanargmin)


@register_kernel("rolling_argmax", "numpy")
def numpy_rolling_argmax(
    arr: np.ndarray, window: int, min_periods: int | None = None
) -> np.ndarray:
    """
    Calculate rolling argmax - index of maximum value in each window.

    The index counts from the window's start; missing values are skipped,
    and a window with no value gives NaN.

    Parameters
    ----------
    arr : np.ndarray
        Input numeric array.
    window : int
        Size of the rolling window.
    min_periods : int or None
        Minimum number of observations required. Defaults to window size.

    Returns
    -------
    np.ndarray
        Rolling argmax values (index within window).
    """
    if min_periods is None:
        min_periods = window

    # Not Bottleneck's move_argmax: it counts from the window's end and
    # takes the last of equal values; this counts from the window's start
    # and takes the first, as the pandas evaluator does.
    # ±inf is missing, as to every rolling statistic of the pandas evaluator
    arr = _infinite_as_missing(arr)
    return _rolling_apply_vectorized(arr, window, min_periods, np.nanargmax)


def _pandas_rolling(arr: np.ndarray, window: int, min_periods: int | None) -> Any:
    """``arr`` as eager's rolling window, for the statistics computed by
    pandas itself (their edge rules, such as how few values a skewness
    needs, are pandas')."""
    import pandas as pd

    return pd.Series(arr).rolling(window, min_periods=min_periods)


@register_kernel("rolling_rank", "numpy")
def numpy_rolling_rank(
    arr: np.ndarray, window: int, min_periods: int | None = None, pct: bool = False
) -> np.ndarray:
    """Rank of each value within its window (ties share their average
    rank; a fraction of the window's size with ``pct``), as
    ``Series.rolling(window).rank``."""
    return _pandas_rolling(arr, window, min_periods).rank(pct=pct).to_numpy()


@register_kernel("rolling_count", "numpy")
def numpy_rolling_count(
    arr: np.ndarray, window: int, min_periods: int | None = None
) -> np.ndarray:
    """Number of non-missing values in each window, as
    ``Series.rolling(window).count``."""
    return _pandas_rolling(arr, window, min_periods).count().to_numpy()


@register_kernel("rolling_quantile", "numpy")
def numpy_rolling_quantile(
    arr: np.ndarray, window: int, quantile: float, min_periods: int | None = None
) -> np.ndarray:
    """Quantile of each window (linear interpolation), as
    ``Series.rolling(window).quantile``."""
    return _pandas_rolling(arr, window, min_periods).quantile(quantile).to_numpy()


@register_kernel("rolling_skew", "numpy")
def numpy_rolling_skew(
    arr: np.ndarray, window: int, min_periods: int | None = None
) -> np.ndarray:
    """Unbiased skewness of each window, as ``Series.rolling(window).skew``."""
    return _pandas_rolling(arr, window, min_periods).skew().to_numpy()


def _compute_skewness(x: np.ndarray) -> float:
    """Compute sample skewness (Fisher's definition)."""
    n = len(x)
    if n < 3:
        return np.nan
    mean = np.mean(x)
    m2 = np.sum((x - mean) ** 2) / n
    m3 = np.sum((x - mean) ** 3) / n
    if m2 == 0:
        return 0.0
    # Fisher's skewness with bias correction
    g1 = m3 / (m2**1.5)
    # Bias correction factor
    return g1 * np.sqrt(n * (n - 1)) / (n - 2)


@register_kernel("rolling_kurt", "numpy")
def numpy_rolling_kurt(
    arr: np.ndarray, window: int, min_periods: int | None = None
) -> np.ndarray:
    """Unbiased excess kurtosis of each window, as
    ``Series.rolling(window).kurt``."""
    return _pandas_rolling(arr, window, min_periods).kurt().to_numpy()


def _compute_kurtosis(x: np.ndarray) -> float:
    """Compute sample excess kurtosis (Fisher's definition)."""
    n = len(x)
    if n < 4:
        return np.nan
    mean = np.mean(x)
    m2 = np.sum((x - mean) ** 2) / n
    m4 = np.sum((x - mean) ** 4) / n
    if m2 == 0:
        return 0.0
    # Fisher's kurtosis (excess kurtosis)
    g2 = m4 / (m2**2) - 3.0
    # Bias correction factor
    return ((n - 1) / ((n - 2) * (n - 3))) * ((n + 1) * g2 + 6)


@register_kernel("rolling_apply", "numpy")
def numpy_rolling_apply(
    arr: np.ndarray,
    window: int,
    func: Any,
    min_periods: int | None = None,
    raw: bool = True,
) -> np.ndarray:
    """
    Apply a custom function to a rolling window.

    Parameters
    ----------
    arr : np.ndarray
        Input array.
    window : int
        Size of the rolling window.
    func : callable
        Function to apply to each window. Should accept an array and return a scalar.
    min_periods : int or None
        Minimum number of observations required. Defaults to window size.
    raw : bool, default True
        If True, pass raw numpy array to function.
        If False, pass a pandas Series (not supported here).

    Returns
    -------
    np.ndarray
        Array of function results for each window.
    """
    if min_periods is None:
        min_periods = window

    n = len(arr)
    arr = arr.astype(float)
    result = np.full(n, np.nan)

    if n == 0 or window <= 0:
        return result

    valid_counts = _get_rolling_valid_counts(arr, window)

    # Ramp-up period
    for i in range(min(window - 1, n)):
        if valid_counts[i] >= min_periods:
            window_data = arr[: i + 1]
            result[i] = func(window_data)

    # Main portion
    if n >= window:
        windows = sliding_window_view(arr, window)
        for j, w in enumerate(windows):
            i = j + window - 1
            if valid_counts[i] >= min_periods:
                result[i] = func(w)

    return result


def _rolling_cov_corr_cumsum(
    arr1: np.ndarray,
    arr2: np.ndarray,
    window: int,
    min_periods: int,
    compute_corr: bool = False,
) -> np.ndarray:
    """
    Rolling covariance/correlation using cumsum - O(n) time complexity.

    Uses the formula: Cov(X,Y) = E[XY] - E[X]E[Y]
    And for correlation: Corr = Cov(X,Y) / (std(X) * std(Y))
    """
    n = len(arr1)
    result = np.full(n, np.nan)

    if n == 0 or window <= 0 or len(arr2) != n:
        return result

    # Both must be non-NaN for a valid pair
    is_nan = np.isnan(arr1) | np.isnan(arr2)
    arr1_filled = np.where(is_nan, 0.0, arr1)
    arr2_filled = np.where(is_nan, 0.0, arr2)
    prod_filled = arr1_filled * arr2_filled
    arr1_sq_filled = arr1_filled**2
    arr2_sq_filled = arr2_filled**2

    # Cumulative sums
    cumsum1 = np.cumsum(arr1_filled)
    cumsum2 = np.cumsum(arr2_filled)
    cumsum_prod = np.cumsum(prod_filled)
    cumsum1_sq = np.cumsum(arr1_sq_filled)
    cumsum2_sq = np.cumsum(arr2_sq_filled)
    valid_cumsum = np.cumsum(~is_nan)

    ddof = 1

    if n >= window:
        # Prepend 0 for subtraction
        c1_padded = np.concatenate([[0], cumsum1])
        c2_padded = np.concatenate([[0], cumsum2])
        cp_padded = np.concatenate([[0], cumsum_prod])
        c1sq_padded = np.concatenate([[0], cumsum1_sq])
        c2sq_padded = np.concatenate([[0], cumsum2_sq])
        valid_padded = np.concatenate([[0], valid_cumsum])

        sum1 = c1_padded[window:] - c1_padded[:-window]
        sum2 = c2_padded[window:] - c2_padded[:-window]
        sum_prod = cp_padded[window:] - cp_padded[:-window]
        sum1_sq = c1sq_padded[window:] - c1sq_padded[:-window]
        sum2_sq = c2sq_padded[window:] - c2sq_padded[:-window]
        valid_counts = valid_padded[window:] - valid_padded[:-window]

        with np.errstate(invalid="ignore", divide="ignore"):
            mean1 = sum1 / valid_counts
            mean2 = sum2 / valid_counts
            mean_prod = sum_prod / valid_counts

            # Cov = E[XY] - E[X]E[Y], adjusted for sample
            cov = (valid_counts / (valid_counts - ddof)) * (mean_prod - mean1 * mean2)

            if compute_corr:
                var1 = (valid_counts / (valid_counts - ddof)) * (
                    sum1_sq / valid_counts - mean1**2
                )
                var2 = (valid_counts / (valid_counts - ddof)) * (
                    sum2_sq / valid_counts - mean2**2
                )
                var1 = np.maximum(var1, 0.0)
                var2 = np.maximum(var2, 0.0)
                std1 = np.sqrt(var1)
                std2 = np.sqrt(var2)
                corr = cov / (std1 * std2)
                values = corr
            else:
                values = cov

        mask = (valid_counts >= min_periods) & (valid_counts > ddof)
        result[window - 1 :] = np.where(mask, values, np.nan)

    # Ramp-up period
    for i in range(min(window - 1, n)):
        valid_count = valid_cumsum[i]
        if valid_count >= min_periods and valid_count > ddof:
            s1 = cumsum1[i]
            s2 = cumsum2[i]
            sp = cumsum_prod[i]
            s1sq = cumsum1_sq[i]
            s2sq = cumsum2_sq[i]
            m1 = s1 / valid_count
            m2 = s2 / valid_count
            mp = sp / valid_count
            cov = (valid_count / (valid_count - ddof)) * (mp - m1 * m2)

            if compute_corr:
                var1 = (valid_count / (valid_count - ddof)) * (
                    s1sq / valid_count - m1**2
                )
                var2 = (valid_count / (valid_count - ddof)) * (
                    s2sq / valid_count - m2**2
                )
                var1 = max(var1, 0.0)
                var2 = max(var2, 0.0)
                if var1 > 0 and var2 > 0:
                    result[i] = cov / (np.sqrt(var1) * np.sqrt(var2))
            else:
                result[i] = cov

    return result


@register_kernel("rolling_cov", "numpy")
def numpy_rolling_cov(
    arr1: np.ndarray,
    arr2: np.ndarray,
    window: int,
    min_periods: int | None = None,
    ddof: int = 1,
) -> np.ndarray:
    """
    Calculate rolling covariance between two arrays.

    Parameters
    ----------
    arr1 : np.ndarray
        First input array.
    arr2 : np.ndarray
        Second input array.
    window : int
        Size of the rolling window.
    min_periods : int or None
        Minimum number of observations required. Defaults to window size.
    ddof : int, default 1
        Delta degrees of freedom.

    Returns
    -------
    np.ndarray
        Rolling covariance values.
    """
    if min_periods is None:
        min_periods = window

    arr1 = arr1.astype(float)
    arr2 = arr2.astype(float)

    return _rolling_cov_corr_cumsum(arr1, arr2, window, min_periods, compute_corr=False)


@register_kernel("rolling_corr", "numpy")
def numpy_rolling_corr(
    arr1: np.ndarray,
    arr2: np.ndarray,
    window: int,
    min_periods: int | None = None,
) -> np.ndarray:
    """
    Calculate rolling Pearson correlation between two arrays.

    Parameters
    ----------
    arr1 : np.ndarray
        First input array.
    arr2 : np.ndarray
        Second input array.
    window : int
        Size of the rolling window.
    min_periods : int or None
        Minimum number of observations required. Defaults to window size.

    Returns
    -------
    np.ndarray
        Rolling correlation values.
    """
    if min_periods is None:
        min_periods = window

    arr1 = arr1.astype(float)
    arr2 = arr2.astype(float)

    return _rolling_cov_corr_cumsum(arr1, arr2, window, min_periods, compute_corr=True)


# =============================================================================
# Shift/Lag/Lead Kernels
# =============================================================================


@register_kernel("shift", "numpy")
def numpy_shift(
    arr: np.ndarray, periods: int = 1, fill_value: Any = None
) -> np.ndarray:
    """
    Shift array values by specified number of periods.

    Parameters
    ----------
    arr : np.ndarray
        Input array.
    periods : int, default 1
        Number of periods to shift. Positive shifts forward, negative shifts backward.
    fill_value : Any, default None
        Value to use for filling gaps.

    Returns
    -------
    np.ndarray
        Shifted array.
    """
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
    """
    Get lagged values (shift forward).

    This is an alias for shift with positive periods.

    Parameters
    ----------
    arr : np.ndarray
        Input array.
    periods : int, default 1
        Number of periods to lag.
    fill_value : Any, default None
        Value to use for filling gaps.

    Returns
    -------
    np.ndarray
        Lagged array.
    """
    return numpy_shift(arr, periods=abs(periods), fill_value=fill_value)


@register_kernel("lead", "numpy")
def numpy_lead(arr: np.ndarray, periods: int = 1, fill_value: Any = None) -> np.ndarray:
    """
    Get lead values (shift backward).

    This is an alias for shift with negative periods.

    Parameters
    ----------
    arr : np.ndarray
        Input array.
    periods : int, default 1
        Number of periods to lead.
    fill_value : Any, default None
        Value to use for filling gaps.

    Returns
    -------
    np.ndarray
        Lead array.
    """
    return numpy_shift(arr, periods=-abs(periods), fill_value=fill_value)


# =============================================================================
# Fill NA Variant Kernels
# =============================================================================


@register_kernel("ffill", "numpy")
def numpy_ffill(arr: np.ndarray, limit: int | None = None) -> np.ndarray:
    """
    Forward fill missing values.

    Uses Bottleneck's push when available, otherwise O(n) vectorized algorithm.

    Parameters
    ----------
    arr : np.ndarray
        Input array with potential missing values.
    limit : int or None
        Maximum number of consecutive NaN values to forward fill.

    Returns
    -------
    np.ndarray
        Array with forward-filled values.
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
    """
    Backward fill missing values.

    Uses Bottleneck's push on reversed array when available.

    Parameters
    ----------
    arr : np.ndarray
        Input array with potential missing values.
    limit : int or None
        Maximum number of consecutive NaN values to backward fill.

    Returns
    -------
    np.ndarray
        Array with backward-filled values.
    """
    # Convert to float for NaN support
    if not np.issubdtype(arr.dtype, np.floating):
        arr = arr.astype(np.float64)

    n = len(arr)
    if n == 0:
        return arr.copy()

    # Try Bottleneck fast path (push on reversed, then reverse back)
    if use_bottleneck():
        try:
            result = bn.push(arr[::-1], n=limit)[::-1].copy()
            return result
        except (TypeError, ValueError):
            pass  # Fall through to NumPy implementation

    # Check for NaN - if none, return copy
    mask = np.isnan(arr)
    if not mask.any():
        return arr.copy()

    # Vectorized backward fill: work on reversed views
    # Create reversed view (no copy)
    arr_rev = arr[::-1]
    mask_rev = mask[::-1]

    # Create index array for reversed data
    idx = np.where(~mask_rev, np.arange(n), 0)
    np.maximum.accumulate(idx, out=idx)
    result_rev = arr_rev[idx]

    # Handle limit if specified
    if limit is not None:
        cumsum_nan = np.cumsum(mask_rev)
        last_valid_cumsum = np.where(~mask_rev, cumsum_nan, 0)
        np.maximum.accumulate(last_valid_cumsum, out=last_valid_cumsum)
        consecutive_nans = cumsum_nan - last_valid_cumsum
        exceed_mask = consecutive_nans > limit
        if exceed_mask.any():
            result_rev = result_rev.copy()
            result_rev[exceed_mask] = np.nan

    # Reverse back (copy to ensure contiguous memory)
    return result_rev[::-1].copy()


# =============================================================================
# Clip/Between Kernels
# =============================================================================


@register_kernel("clip", "numpy")
def numpy_clip(arr: np.ndarray, lower: Any = None, upper: Any = None) -> np.ndarray:
    """
    Clip (limit) array values to a given range.

    Parameters
    ----------
    arr : np.ndarray
        Input array.
    lower : scalar, optional
        Minimum value. Values below this will be set to lower.
    upper : scalar, optional
        Maximum value. Values above this will be set to upper.

    Returns
    -------
    np.ndarray
        Clipped array.
    """
    return np.clip(arr, lower, upper)


@register_kernel("between", "numpy")
def numpy_between(
    arr: np.ndarray, left: Any, right: Any, inclusive: str = "both"
) -> np.ndarray:
    """
    Check if values are between left and right bounds.

    Parameters
    ----------
    arr : np.ndarray
        Input array.
    left : scalar
        Left bound.
    right : scalar
        Right bound.
    inclusive : str, default "both"
        Include boundaries: "both", "neither", "left", or "right".

    Returns
    -------
    np.ndarray
        Boolean array indicating if values are in range.
    """
    if inclusive == "both":
        return (arr >= left) & (arr <= right)
    elif inclusive == "neither":
        return (arr > left) & (arr < right)
    elif inclusive == "left":
        return (arr >= left) & (arr < right)
    elif inclusive == "right":
        return (arr > left) & (arr <= right)
    else:
        raise ValueError(f"Invalid inclusive value: {inclusive}")


# =============================================================================
# Diff/Pct_change Kernels
# =============================================================================


@register_kernel("diff", "numpy")
def numpy_diff(arr: np.ndarray, periods: int = 1) -> np.ndarray:
    """
    Calculate the difference between consecutive values.

    Parameters
    ----------
    arr : np.ndarray
        Input numeric array.
    periods : int, default 1
        Number of periods to shift for calculating difference.

    Returns
    -------
    np.ndarray
        Array of differences.
    """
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
    """
    Calculate percentage change between consecutive values.

    Parameters
    ----------
    arr : np.ndarray
        Input numeric array.
    periods : int, default 1
        Number of periods to shift for calculating change.

    Returns
    -------
    np.ndarray
        Array of percentage changes.
    """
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


# =============================================================================
# Fill NA Variant Kernels
# =============================================================================


@register_kernel("interpolate_linear", "numpy")
def numpy_interpolate_linear(arr: np.ndarray) -> np.ndarray:
    """
    Linearly interpolate missing values.

    Parameters
    ----------
    arr : np.ndarray
        Input numeric array with potential missing values.

    Returns
    -------
    np.ndarray
        Array with linearly interpolated values.
    """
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
