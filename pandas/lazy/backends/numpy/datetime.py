"""Kernels of times and dates held in NumPy (datetime64)."""

from __future__ import annotations

from operator import attrgetter
import re
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa

from pandas.lazy.backends import register_kernel
from pandas.lazy.backends.arrow.coded_text import texts_of
from pandas.lazy.backends.ledger import copied_to_arrow
from pandas.lazy.threads import in_parts

if TYPE_CHECKING:
    from collections.abc import Callable

# Rows from which floors and clock fields are read by several threads
_PARALLEL_FLOOR_MIN_ROWS = 200_000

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
    missing = in_parts(
        len(ticks),
        lambda lo, hi: read_field(ticks, step, modulus, out, lo, hi),
        _PARALLEL_FLOOR_MIN_ROWS,
    )
    if not any(missing):
        return out
    found = out.astype(np.float64)
    found[ticks == np.iinfo(np.int64).min] = np.nan
    return found


def _register(name: str, read: Callable[..., object]) -> None:
    """The kernel ``dt_<name>``: ``read`` of the times as a ``DatetimeIndex``."""

    def kernel(arr: np.ndarray, *args: str, **kwargs: str) -> np.ndarray:
        fast = clock_field(arr, name)
        if fast is not None:
            return fast
        import pandas as pd

        return np.asarray(read(pd.DatetimeIndex(arr), *args, **kwargs))

    register_kernel(f"dt_{name}", "numpy")(kernel)


# The names under which ``DatetimeIndex`` has a field, where they differ
_FIELD_OF = {"dayofyear": "day_of_year", "weekday": "day_of_week"}

for _name in (
    "year",
    "month",
    "day",
    "hour",
    "minute",
    "second",
    "quarter",
    "weekday",
    "dayofyear",
    "days_in_month",
    "is_month_start",
    "is_month_end",
    "is_year_start",
    "is_year_end",
    "date",
    "time",
):
    _register(_name, attrgetter(_FIELD_OF.get(_name, _name)))


_register("ceil", lambda times, unit: times.ceil(unit))
_register("round", lambda times, unit: times.round(unit))
_register("normalize", lambda times: times.normalize())
_register("strftime", lambda times, format: times.strftime(format))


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
    texts = copied_to_arrow(
        times.strftime(format).to_numpy(), "result", type=pa.large_string()
    )
    places = copied_to_arrow(codes.astype(np.int32), "codes", mask=missing)
    return texts_of([pa.DictionaryArray.from_arrays(places, texts)])


@register_kernel("dt_floor", "numpy")
def numpy_dt_floor(arr: np.ndarray, unit: str) -> np.ndarray:
    step = _fixed_step(arr, unit)
    if step is None:
        import pandas as pd

        return pd.DatetimeIndex(arr).floor(unit).to_numpy()
    # ``(t // step) * step`` on the ticks, as pandas floors, NaT kept
    # (Cython: an int64 remainder is slow)
    from pandas._libs.lazy_fused_agg import floor_ticks

    ticks = np.ascontiguousarray(arr).view(np.int64)
    out = np.empty_like(ticks)
    in_parts(
        len(ticks),
        lambda lo, hi: floor_ticks(ticks, step, out, lo, hi),
        _PARALLEL_FLOOR_MIN_ROWS,
    )
    return out.view(arr.dtype)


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
