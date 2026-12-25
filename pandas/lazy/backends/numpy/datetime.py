"""
NumPy Datetime kernel implementations.

This module contains datetime extraction and manipulation operations.
"""

import re

import numpy as np
import pyarrow as pa

from pandas.lazy.backends import register_kernel
from pandas.lazy.backends.arrow.coded_text import texts_of
from pandas.lazy.threads import (
    elementwise_pool,
    on_engine_thread,
    thread_count,
)

# Datetime Extraction Functions
# =============================================================================


# An hour, minute or second as (ticks // nanoseconds of it) % its modulus
_CLOCK_FIELDS = {
    "hour": (3_600 * 10**9, 24),
    "minute": (60 * 10**9, 60),
    "second": (10**9, 60),
}


def clock_field(arr: object, field: str) -> np.ndarray | None:
    """The hour, minute or second of a tz-naive datetime64 array read off
    its ticks, as pandas gives them (int32; float64 with NaN at a NaT), by
    row slices on the pool when long; None for other input. (pandas builds
    a date for every row: 2M minutes in 29 ms, against 2 on four threads.)"""
    if (
        not isinstance(arr, np.ndarray)
        or arr.dtype.kind != "M"
        or arr.ndim != 1
        or field not in _CLOCK_FIELDS
    ):
        return None
    tick, count = np.datetime_data(arr.dtype)
    per_tick = {"s": 10**9, "ms": 10**6, "us": 10**3, "ns": 1}.get(tick)
    nanos, modulus = _CLOCK_FIELDS[field]
    if per_tick is None or count != 1:
        return None
    from pandas._libs.lazy_fused_agg import clock_field as read_field

    ticks = np.ascontiguousarray(arr).view(np.int64)
    out = np.empty(len(ticks), dtype=np.int32)
    step = nanos // per_tick
    n = len(ticks)
    if n >= _PARALLEL_FLOOR_MIN_ROWS and thread_count() > 1 and not on_engine_thread():
        pool = elementwise_pool()
        size = -(-n // pool._max_workers)
        nat = sum(
            pool.map(
                lambda lo: read_field(ticks, step, modulus, out, lo, min(n, lo + size)),
                range(0, n, size),
            )
        )
    else:
        nat = read_field(ticks, step, modulus, out, 0, n)
    if not nat:
        return out
    found = out.astype(np.float64)
    found[ticks == np.iinfo(np.int64).min] = np.nan
    return found


@register_kernel("dt_year", "numpy")
def numpy_dt_year(arr: np.ndarray) -> np.ndarray:
    """
    Extract year from datetime array.

    Parameters
    ----------
    arr : np.ndarray
        Input datetime64 array.

    Returns
    -------
    np.ndarray
        Array of years (int64).
    """
    import pandas as pd

    # Use pandas for reliable component extraction (NaT-safe, unit-agnostic),
    # matching the other dt_* kernels. The raw datetime64[Y].astype(int)+1970
    # produced a garbage year for NaT and assumed nanosecond resolution.
    return pd.DatetimeIndex(arr).year.to_numpy()


@register_kernel("dt_month", "numpy")
def numpy_dt_month(arr: np.ndarray) -> np.ndarray:
    """
    Extract month from datetime array.

    Parameters
    ----------
    arr : np.ndarray
        Input datetime64 array.

    Returns
    -------
    np.ndarray
        Array of months (1-12).
    """
    import pandas as pd

    # Use pandas for reliable datetime component extraction
    return pd.DatetimeIndex(arr).month.to_numpy()


@register_kernel("dt_day", "numpy")
def numpy_dt_day(arr: np.ndarray) -> np.ndarray:
    """
    Extract day of month from datetime array.

    Parameters
    ----------
    arr : np.ndarray
        Input datetime64 array.

    Returns
    -------
    np.ndarray
        Array of days (1-31).
    """
    import pandas as pd

    return pd.DatetimeIndex(arr).day.to_numpy()


@register_kernel("dt_hour", "numpy")
def numpy_dt_hour(arr: np.ndarray) -> np.ndarray:
    """
    Extract hour from datetime array.

    Parameters
    ----------
    arr : np.ndarray
        Input datetime64 array.

    Returns
    -------
    np.ndarray
        Array of hours (0-23).
    """
    fast = clock_field(arr, "hour")
    if fast is not None:
        return fast
    import pandas as pd

    return pd.DatetimeIndex(arr).hour.to_numpy()


@register_kernel("dt_minute", "numpy")
def numpy_dt_minute(arr: np.ndarray) -> np.ndarray:
    """
    Extract minute from datetime array.

    Parameters
    ----------
    arr : np.ndarray
        Input datetime64 array.

    Returns
    -------
    np.ndarray
        Array of minutes (0-59).
    """
    fast = clock_field(arr, "minute")
    if fast is not None:
        return fast
    import pandas as pd

    return pd.DatetimeIndex(arr).minute.to_numpy()


@register_kernel("dt_second", "numpy")
def numpy_dt_second(arr: np.ndarray) -> np.ndarray:
    """
    Extract second from datetime array.

    Parameters
    ----------
    arr : np.ndarray
        Input datetime64 array.

    Returns
    -------
    np.ndarray
        Array of seconds (0-59).
    """
    fast = clock_field(arr, "second")
    if fast is not None:
        return fast
    import pandas as pd

    return pd.DatetimeIndex(arr).second.to_numpy()


@register_kernel("dt_microsecond", "numpy")
def numpy_dt_microsecond(arr: np.ndarray) -> np.ndarray:
    """
    Extract microsecond from datetime array.

    Parameters
    ----------
    arr : np.ndarray
        Input datetime64 array.

    Returns
    -------
    np.ndarray
        Array of microseconds (0-999999).
    """
    import pandas as pd

    return pd.DatetimeIndex(arr).microsecond.to_numpy()


@register_kernel("dt_nanosecond", "numpy")
def numpy_dt_nanosecond(arr: np.ndarray) -> np.ndarray:
    """
    Extract nanosecond from datetime array.

    Parameters
    ----------
    arr : np.ndarray
        Input datetime64 array.

    Returns
    -------
    np.ndarray
        Array of nanoseconds (0-999999999).
    """
    import pandas as pd

    return pd.DatetimeIndex(arr).nanosecond.to_numpy()


@register_kernel("dt_day_of_week", "numpy")
def numpy_dt_day_of_week(arr: np.ndarray, count_from_zero: bool = True) -> np.ndarray:
    """
    Extract day of week from datetime array.

    Parameters
    ----------
    arr : np.ndarray
        Input datetime64 array.
    count_from_zero : bool, default True
        If True, returns 0-6 (Monday-Sunday).
        If False, returns 1-7 (Monday-Sunday).

    Returns
    -------
    np.ndarray
        Array of day of week values.
    """
    import pandas as pd

    dow = pd.DatetimeIndex(arr).day_of_week.to_numpy()
    if not count_from_zero:
        dow = dow + 1
    return dow


@register_kernel("dt_day_of_year", "numpy")
def numpy_dt_day_of_year(arr: np.ndarray) -> np.ndarray:
    """
    Extract day of year from datetime array.

    Parameters
    ----------
    arr : np.ndarray
        Input datetime64 array.

    Returns
    -------
    np.ndarray
        Array of day of year values (1-366).
    """
    import pandas as pd

    return pd.DatetimeIndex(arr).day_of_year.to_numpy()


@register_kernel("dt_week", "numpy")
def numpy_dt_week(arr: np.ndarray) -> np.ndarray:
    """
    Extract ISO week number from datetime array.

    Parameters
    ----------
    arr : np.ndarray
        Input datetime64 array.

    Returns
    -------
    np.ndarray
        Array of week numbers (1-53).
    """
    import pandas as pd

    return pd.DatetimeIndex(arr).isocalendar().week.to_numpy()


@register_kernel("dt_quarter", "numpy")
def numpy_dt_quarter(arr: np.ndarray) -> np.ndarray:
    """
    Extract quarter from datetime array.

    Parameters
    ----------
    arr : np.ndarray
        Input datetime64 array.

    Returns
    -------
    np.ndarray
        Array of quarters (1-4).
    """
    import pandas as pd

    return pd.DatetimeIndex(arr).quarter.to_numpy()


@register_kernel("dt_is_leap_year", "numpy")
def numpy_dt_is_leap_year(arr: np.ndarray) -> np.ndarray:
    """
    Check if datetime values fall in a leap year.

    Parameters
    ----------
    arr : np.ndarray
        Input datetime64 array.

    Returns
    -------
    np.ndarray
        Boolean array indicating leap year.
    """
    import pandas as pd

    result = pd.DatetimeIndex(arr).is_leap_year
    # is_leap_year returns ndarray directly
    if hasattr(result, "to_numpy"):
        return result.to_numpy()
    return np.asarray(result)


@register_kernel("dt_iso_year", "numpy")
def numpy_dt_iso_year(arr: np.ndarray) -> np.ndarray:
    """
    Extract ISO year from datetime array.

    Parameters
    ----------
    arr : np.ndarray
        Input datetime64 array.

    Returns
    -------
    np.ndarray
        Array of ISO years.
    """
    import pandas as pd

    return pd.DatetimeIndex(arr).isocalendar().year.to_numpy()


# a format that reads the date alone
DATE_FORMAT = re.compile(r"(?:[^%]|%[YymdjBbAaUWVGuw%])*")


def texts_of_days(arr: np.ndarray, format: str) -> pa.Array | None:
    """``strftime`` called on each day once, if ``format`` reads the date alone or all
    times are at midnight; None otherwise."""
    import pandas as pd

    if arr.dtype.kind != "M" or not len(arr):
        return None
    missing = np.isnat(arr)
    days = arr.astype("datetime64[D]")
    if DATE_FORMAT.fullmatch(format) is None and (days != arr)[~missing].any():
        return None
    numbers = days.view(np.int64)
    if missing.any():
        numbers = np.where(missing, numbers[np.argmin(missing)], numbers)
        if missing.all():
            numbers[:] = 0
    first, last = int(numbers.min()), int(numbers.max())
    if last - first < len(arr):
        each = np.arange(first, last + 1)
        codes = numbers - first
    else:
        each, codes = np.unique(numbers, return_inverse=True)
    times = pd.DatetimeIndex(each.view("datetime64[D]").astype("datetime64[s]"))
    texts = pa.array(times.strftime(format).to_numpy(), pa.large_string())
    places = pa.array(codes.astype(np.int32), mask=missing)
    return texts_of([pa.DictionaryArray.from_arrays(places, texts)])


@register_kernel("dt_strftime", "numpy")
def numpy_dt_strftime(arr: np.ndarray, format: str) -> np.ndarray:
    """
    Format datetime array to strings.

    Parameters
    ----------
    arr : np.ndarray
        Input datetime64 array.
    format : str
        strftime format string.

    Returns
    -------
    np.ndarray
        String array of formatted datetimes.
    """
    import pandas as pd

    return pd.DatetimeIndex(arr).strftime(format).to_numpy()


# =============================================================================
# Datetime Rounding/Truncation Functions
# =============================================================================


@register_kernel("dt_floor", "numpy")
def numpy_dt_floor(arr: np.ndarray, unit: str) -> np.ndarray:
    """
    Floor datetime to specified unit.

    Parameters
    ----------
    arr : np.ndarray
        Input datetime64 array.
    unit : str
        Unit to floor to.

    Returns
    -------
    np.ndarray
        Floored datetime array.
    """
    step = _fixed_step(arr, unit)
    if step is not None:
        # ``(t // step) * step`` on the ticks, as pandas floors, NaT kept
        # (Cython: an int64 remainder is slow); by row slices on the pool
        # when long
        from pandas._libs.lazy_fused_agg import floor_ticks

        ticks = np.ascontiguousarray(arr).view(np.int64)
        out = np.empty_like(ticks)

        def floor(lo: int, hi: int) -> None:
            floor_ticks(ticks, step, out, lo, hi)

        n = len(ticks)
        if (
            n >= _PARALLEL_FLOOR_MIN_ROWS
            and thread_count() > 1
            and not on_engine_thread()
        ):
            pool = elementwise_pool()
            size = -(-n // pool._max_workers)
            list(pool.map(lambda lo: floor(lo, min(n, lo + size)), range(0, n, size)))
        else:
            floor(0, n)
        return out.view(arr.dtype)
    import pandas as pd

    return pd.DatetimeIndex(arr).floor(unit).to_numpy()


# Past this many rows a fixed-step floor runs by row slices on the pool.
_PARALLEL_FLOOR_MIN_ROWS = 200_000


def _fixed_step(arr: np.ndarray, unit: str) -> int | None:
    """``unit`` (a fixed frequency: "min", "h", "5s") in ticks of the
    tz-naive datetime64 ``arr``; None when it is not a whole number of
    them or not fixed (calendar frequencies)."""
    if arr.dtype.kind != "M" or arr.ndim != 1:
        return None
    from pandas._libs.tslibs import Timedelta

    from pandas.tseries.frequencies import to_offset

    try:
        offset = to_offset(unit)
        nanos = Timedelta(offset).value  # a Tick; calendar offsets raise
    except (ValueError, TypeError):
        return None
    tick, _ = np.datetime_data(arr.dtype)
    per_tick = {"s": 10**9, "ms": 10**6, "us": 10**3, "ns": 1}.get(tick)
    if per_tick is None or nanos <= 0 or nanos % per_tick:
        return None
    return nanos // per_tick


@register_kernel("dt_ceil", "numpy")
def numpy_dt_ceil(arr: np.ndarray, unit: str) -> np.ndarray:
    """
    Ceil datetime to specified unit.

    Parameters
    ----------
    arr : np.ndarray
        Input datetime64 array.
    unit : str
        Unit to ceil to.

    Returns
    -------
    np.ndarray
        Ceiled datetime array.
    """
    import pandas as pd

    return pd.DatetimeIndex(arr).ceil(unit).to_numpy()


@register_kernel("dt_round", "numpy")
def numpy_dt_round(arr: np.ndarray, unit: str) -> np.ndarray:
    """
    Round datetime to specified unit.

    Parameters
    ----------
    arr : np.ndarray
        Input datetime64 array.
    unit : str
        Unit to round to.

    Returns
    -------
    np.ndarray
        Rounded datetime array.
    """
    import pandas as pd

    return pd.DatetimeIndex(arr).round(unit).to_numpy()


@register_kernel("dt_date", "numpy")
def numpy_dt_date(arr: np.ndarray) -> np.ndarray:
    """
    Extract date component from datetime array.

    Parameters
    ----------
    arr : np.ndarray
        Input datetime64 array.

    Returns
    -------
    np.ndarray
        Array of date objects.
    """
    import pandas as pd

    return pd.DatetimeIndex(arr).date


@register_kernel("dt_time", "numpy")
def numpy_dt_time(arr: np.ndarray) -> np.ndarray:
    """
    Extract time component from datetime array.

    Parameters
    ----------
    arr : np.ndarray
        Input datetime64 array.

    Returns
    -------
    np.ndarray
        Array of time objects.
    """
    import pandas as pd

    return pd.DatetimeIndex(arr).time


@register_kernel("dt_normalize", "numpy")
def numpy_dt_normalize(arr: np.ndarray) -> np.ndarray:
    """
    Normalize datetime to midnight (remove time component).

    Parameters
    ----------
    arr : np.ndarray
        Input datetime64 array.

    Returns
    -------
    np.ndarray
        Normalized datetime array.
    """
    import pandas as pd

    return pd.DatetimeIndex(arr).normalize().to_numpy()


@register_kernel("dt_weekday", "numpy")
def numpy_dt_weekday(arr: np.ndarray) -> np.ndarray:
    """
    Extract weekday as integer (0=Monday, 6=Sunday).

    Parameters
    ----------
    arr : np.ndarray
        Input datetime64 array.

    Returns
    -------
    np.ndarray
        Array of weekday values (0-6).
    """
    import pandas as pd

    return pd.DatetimeIndex(arr).day_of_week.to_numpy()


@register_kernel("dt_is_month_start", "numpy")
def numpy_dt_is_month_start(arr: np.ndarray) -> np.ndarray:
    """Check if datetime is first day of month."""
    import pandas as pd

    return np.asarray(pd.DatetimeIndex(arr).is_month_start)


@register_kernel("dt_is_month_end", "numpy")
def numpy_dt_is_month_end(arr: np.ndarray) -> np.ndarray:
    """Check if datetime is last day of month."""
    import pandas as pd

    return np.asarray(pd.DatetimeIndex(arr).is_month_end)


@register_kernel("dt_is_year_start", "numpy")
def numpy_dt_is_year_start(arr: np.ndarray) -> np.ndarray:
    """Check if datetime is first day of year."""
    import pandas as pd

    return np.asarray(pd.DatetimeIndex(arr).is_year_start)


@register_kernel("dt_is_year_end", "numpy")
def numpy_dt_is_year_end(arr: np.ndarray) -> np.ndarray:
    """Check if datetime is last day of year."""
    import pandas as pd

    return np.asarray(pd.DatetimeIndex(arr).is_year_end)


@register_kernel("dt_days_in_month", "numpy")
def numpy_dt_days_in_month(arr: np.ndarray) -> np.ndarray:
    """Get number of days in the month."""
    import pandas as pd

    return pd.DatetimeIndex(arr).days_in_month.to_numpy()


# =============================================================================
