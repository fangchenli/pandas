"""Kernels of running and rolling statistics of a column held in NumPy."""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from pandas.lazy.backends import register_kernel
from pandas.lazy.backends._bottleneck import (
    bn,
    use_bottleneck,
)

if TYPE_CHECKING:
    from collections.abc import Callable

# =============================================================================
# Running statistics
# =============================================================================


def _register_running(
    name: str, accumulate: Callable[[np.ndarray], np.ndarray], nothing: float
) -> None:
    """The kernel ``cumulative_<name>``: a missing value counts as ``nothing``, and its
    own row stays missing."""

    def kernel(arr: np.ndarray) -> np.ndarray:
        if arr.dtype.kind != "f":
            return accumulate(arr)
        missing = np.isnan(arr)
        result = accumulate(np.where(missing, nothing, arr))
        result[missing] = np.nan
        return result

    register_kernel(f"cumulative_{name}", "numpy")(kernel)


_register_running("sum", np.cumsum, 0.0)
_register_running("prod", np.cumprod, 1.0)
_register_running("max", np.maximum.accumulate, -np.inf)
_register_running("min", np.minimum.accumulate, np.inf)


@register_kernel("cumulative_mean", "numpy")
def numpy_cumulative_mean(arr: np.ndarray) -> np.ndarray:
    values = arr.astype(np.float64)
    missing = np.isnan(values)
    totals = np.cumsum(np.where(missing, 0.0, values))
    with np.errstate(invalid="ignore"):
        result = totals / np.cumsum(~missing)
    result[missing] = np.nan
    return result


# =============================================================================
# Rolling statistics
# =============================================================================


def _pandas_rolling(arr: np.ndarray, window: int, min_periods: int | None) -> Any:
    """``arr`` as eager's rolling window. (Its sums keep what rounding loses: a
    difference of running totals, Bottleneck's too, stays wrong after one inf or one
    very large value.)"""
    import pandas as pd

    return pd.Series(arr).rolling(window, min_periods=min_periods)


def _register_rolling(name: str) -> None:
    """The kernel ``rolling_<name>``, computed by eager pandas."""

    def kernel(
        arr: np.ndarray, window: int, min_periods: int | None = None, **options: Any
    ) -> np.ndarray:
        rolling = _pandas_rolling(arr, window, min_periods)
        return getattr(rolling, name)(**options).to_numpy()

    register_kernel(f"rolling_{name}", "numpy")(kernel)


for _name in ("sum", "mean", "std", "var", "rank", "count", "skew", "kurt"):
    _register_rolling(_name)


@register_kernel("rolling_quantile", "numpy")
def numpy_rolling_quantile(
    arr: np.ndarray, window: int, quantile: float, min_periods: int | None = None
) -> np.ndarray:
    return _pandas_rolling(arr, window, min_periods).quantile(quantile).to_numpy()


@register_kernel("rolling_apply", "numpy")
def numpy_rolling_apply(
    arr: np.ndarray,
    window: int,
    func: Callable[..., Any],
    min_periods: int | None = None,
    raw: bool = True,
) -> np.ndarray:
    return _pandas_rolling(arr, window, min_periods).apply(func, raw=raw).to_numpy()


def _register_rolling_pair(name: str) -> None:
    def kernel(
        arr: np.ndarray,
        other: np.ndarray,
        window: int,
        min_periods: int | None = None,
        **options: Any,
    ) -> np.ndarray:
        import pandas as pd

        rolling = _pandas_rolling(arr, window, min_periods)
        return getattr(rolling, name)(pd.Series(other), **options).to_numpy()

    register_kernel(f"rolling_{name}", "numpy")(kernel)


_register_rolling_pair("cov")
_register_rolling_pair("corr")


def _infinite_as_missing(arr: np.ndarray) -> np.ndarray:
    """A float column with +-inf as NaN: eager's rolling windows read an
    infinite value as missing (on every storage), so a window holding one
    has one value fewer."""
    if arr.dtype.kind == "f":
        inf = np.isinf(arr)
        if inf.any():
            return np.where(inf, np.nan, arr)
    return arr


def _register_moving(name: str) -> None:
    """The kernel ``rolling_<name>``, computed by Bottleneck where it can."""

    def kernel(
        arr: np.ndarray, window: int, min_periods: int | None = None
    ) -> np.ndarray:
        if use_bottleneck() and arr.dtype != object:
            values = _infinite_as_missing(arr).astype(np.float64, copy=False)
            least = window if min_periods is None else min_periods
            try:
                return getattr(bn, f"move_{name}")(values, window, min_count=least)
            except (TypeError, ValueError):
                pass  # such as a window longer than the column
        return getattr(_pandas_rolling(arr, window, min_periods), name)().to_numpy()

    register_kernel(f"rolling_{name}", "numpy")(kernel)


for _name in ("min", "max", "median"):
    _register_moving(_name)


def _register_rolling_place(name: str, place: Callable[..., Any], worst: float) -> None:
    """The kernel ``rolling_<name>``: the place of the first smallest or largest value,
    counted from the window's start. (Bottleneck's counts from the end.)"""

    def kernel(
        arr: np.ndarray, window: int, min_periods: int | None = None
    ) -> np.ndarray:
        n = len(arr)
        if n == 0 or window <= 0:
            return np.full(n, np.nan)
        values = _infinite_as_missing(arr.astype(np.float64))
        missing = np.isnan(values)
        # (the first windows begin before the first row)
        before = np.full(window - 1, worst)
        padded = np.concatenate([before, np.where(missing, worst, values)])
        result = place(sliding_window_view(padded, window), axis=1).astype(np.float64)
        result -= np.maximum(np.arange(window - 1, window - 1 - n, -1), 0)
        counts = np.cumsum(~missing)
        counts[window:] -= counts[:-window].copy()
        least = window if min_periods is None else max(min_periods, 1)
        result[counts < least] = np.nan
        return result

    register_kernel(f"rolling_{name}", "numpy")(kernel)


_register_rolling_place("argmin", np.argmin, np.inf)
_register_rolling_place("argmax", np.argmax, -np.inf)
