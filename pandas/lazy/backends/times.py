"""A constant time beside a column of times whose unit may not hold it.

Asked to compare the two, NumPy and Arrow bring them to one unit. That drops
digits of the constant, raises, or (NumPy before 2.5) wraps around.
"""

from __future__ import annotations

from datetime import (
    datetime,
    timedelta,
)
from typing import TYPE_CHECKING

import numpy as np

from pandas._libs.missing import NA
from pandas._libs.tslibs import (
    NaT,
    iNaT,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

_PER_SECOND = {"s": 1, "ms": 10**3, "us": 10**6, "ns": 10**9}
_LEAST = iNaT + 1
_MOST = -iNaT - 1


def as_time(value: object, kind: str) -> np.datetime64 | np.timedelta64 | None:
    """A datetime (``kind`` "M") or timedelta ("m") as NumPy's scalar in its own
    unit; None for NaT, a time in a zone or any other value."""
    from pandas import (
        Timedelta,
        Timestamp,
    )

    if value is NaT:
        return None
    if kind == "M" and isinstance(value, datetime):
        if value.tzinfo is not None:
            return None
        value = Timestamp(value).to_datetime64()
    elif kind == "m" and isinstance(value, timedelta):
        value = Timedelta(value).to_timedelta64()
    if (
        isinstance(value, (np.datetime64, np.timedelta64))
        and value.dtype.kind == kind
        and not np.isnat(value)
    ):
        return value
    return None


def _is_missing(value: object) -> bool:
    if isinstance(value, (np.datetime64, np.timedelta64)):
        return bool(np.isnat(value))
    # (a NaN is unequal to itself)
    return value is None or value is NaT or value is NA or value != value


def is_missing_or_zoned(value: object) -> bool:
    """Whether ``value`` is a missing one or a time in a zone."""
    if _is_missing(value):
        return True
    return isinstance(value, datetime) and value.tzinfo is not None


def in_utc(value: object) -> object:
    """A time in a zone as the same moment in UTC, without the zone."""
    from pandas import Timestamp

    if value is NaT or not isinstance(value, datetime):
        return value
    return Timestamp(value).tz_convert(None)


def floor_in_unit(
    value: np.datetime64 | np.timedelta64, unit: str
) -> tuple[int, bool] | None:
    """``value`` in whole ``unit``s, rounded down and of any size, and whether it is
    exactly that; None for a value without such a unit (years, picoseconds)."""
    own, count = np.datetime_data(value.dtype)
    if own not in _PER_SECOND or count != 1:
        seconds = value.astype(f"{value.dtype.kind}8[s]")
        if own in ("Y", "M", "generic") or seconds.astype(value.dtype) != value:
            return None
        value, own = seconds, "s"
    ticks, rest = divmod(int(value.view("i8")) * _PER_SECOND[unit], _PER_SECOND[own])
    return ticks, not rest


def ticks_in_unit(value: np.datetime64 | np.timedelta64, unit: str) -> int | None:
    """The integer that a column of ``unit`` holds for ``value``; None if it cannot
    hold it."""
    found = floor_in_unit(value, unit)
    if found is None or not found[1] or not _LEAST <= found[0] <= _MOST:
        return None
    return found[0]


def held_by(value: object, dtype: np.dtype) -> np.datetime64 | np.timedelta64 | None:
    """``value`` in the unit of a column of ``dtype``; None if it cannot hold it."""
    unit = np.datetime_data(dtype)[0]
    time = as_time(value, dtype.kind)
    ticks = None if time is None else ticks_in_unit(time, unit)
    return None if ticks is None else np.int64(ticks).view(dtype)


def comparison_in_unit(
    name: str, value: np.datetime64 | np.timedelta64, unit: str
) -> tuple[str, int] | None:
    """A comparison (by its name in the IR) and the integer to compare a column of
    ``unit`` with, for the same answer as with ``value`` for each time in it."""
    found = floor_in_unit(value, unit)
    if found is None:
        return None
    ticks, exact = found
    if exact and _LEAST <= ticks <= _MOST:
        return name, ticks
    if name in ("equal", "not_equal"):
        # no time equals it: a test that none passes, or all
        return ("less" if name == "equal" else "greater_equal"), _LEAST
    below = name in ("less", "less_equal")
    if ticks < _LEAST:
        return ("less" if below else "greater_equal"), _LEAST
    return ("less_equal" if below else "greater"), min(ticks, _MOST)


def members_in_unit(values: Iterable[object], kind: str, unit: str) -> list[int | None]:
    """Those of ``values`` that a column of ``unit`` can hold, as its integers, and
    None for a missing one."""
    members: list[int | None] = []
    for value in values:
        if _is_missing(value):
            members.append(None)
            continue
        time = as_time(value, kind)
        ticks = None if time is None else ticks_in_unit(time, unit)
        if ticks is not None:
            members.append(ticks)
    return members


def times_as(arr: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """``arr`` in another unit; OutOfBoundsDatetime if that cannot hold a value."""
    if arr.dtype == dtype:
        return arr
    from pandas._libs.tslibs.np_datetime import astype_overflowsafe

    return astype_overflowsafe(arr, dtype, copy=False)
