"""Kernels of times and dates held in Arrow."""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Literal,
)

import pyarrow as pa
import pyarrow.compute as pc

from pandas.lazy.backends import register_kernel
from pandas.lazy.backends.arrow.chunks import one_chunk

if TYPE_CHECKING:
    from pandas.lazy.backends.types import PyArrowArray


def _days_in_month(arr: PyArrowArray) -> PyArrowArray:
    return pc.days_between(
        pc.floor_temporal(arr, unit="month"), pc.ceil_temporal(arr, unit="month")
    )


def _time(arr: PyArrowArray) -> PyArrowArray:
    # the timestamp's own resolution, as ``Series.dt.time`` gives it
    unit = arr.type.unit if pa.types.is_timestamp(arr.type) else "ns"
    return pc.cast(arr, pa.time64(unit) if unit in ("us", "ns") else pa.time32(unit))


for _name, _kernel in {
    "year": pc.year,
    "month": pc.month,
    "day": pc.day,
    "hour": pc.hour,
    "minute": pc.minute,
    "second": pc.second,
    "quarter": pc.quarter,
    "weekday": pc.day_of_week,  # (Monday is 0)
    "dayofyear": pc.day_of_year,
    "days_in_month": _days_in_month,
    "is_month_start": lambda arr: pc.equal(pc.day(arr), 1),
    "is_month_end": lambda arr: pc.equal(pc.day(arr), _days_in_month(arr)),
    "is_year_start": lambda arr: pc.equal(pc.day_of_year(arr), 1),
    "is_year_end": lambda arr: pc.equal(
        pc.day_of_year(arr), pc.if_else(pc.is_leap_year(arr), 366, 365)
    ),
    "floor": pc.floor_temporal,
    "ceil": pc.ceil_temporal,
    "round": pc.round_temporal,
    "normalize": lambda arr: pc.floor_temporal(arr, unit="day"),
    "date": lambda arr: pc.cast(arr, pa.date32()),
    "time": _time,
}.items():
    register_kernel(f"dt_{_name}", "arrow")(_kernel)


@register_kernel("dt_strftime", "arrow")
def arrow_dt_strftime(arr: PyArrowArray, format: str) -> PyArrowArray:
    from pandas.lazy.backends.numpy.datetime import DATE_FORMAT

    if arr.type.tz is None and DATE_FORMAT.fullmatch(format):
        # each day once
        days = one_chunk(arr).cast(pa.date32(), safe=False).dictionary_encode()
        times = days.dictionary.cast(pa.timestamp("s"))
        texts = pc.strftime(times, format=format).take(days.indices)
        return texts if isinstance(arr, pa.Array) else pa.chunked_array([texts])
    return pc.strftime(arr, format=format)


@register_kernel("dt_tz_convert", "arrow")
def arrow_dt_tz_convert(arr: PyArrowArray, tz: str | None) -> PyArrowArray:
    """The same moments in another zone (None: in UTC, without one)."""
    if arr.type.tz is None:
        raise TypeError(
            "Cannot convert tz-naive timestamps, use tz_localize to localize"
        )
    return arr.cast(pa.timestamp(arr.type.unit, tz))


@register_kernel("dt_tz_localize", "arrow")
def arrow_dt_tz_localize(
    arr: PyArrowArray,
    tz: str | None,
    ambiguous: bool | Literal["raise"] = "raise",
    nonexistent: str = "raise",
) -> PyArrowArray:
    """The same local times with a zone (None: without theirs). ``ambiguous``: whether
    a time that a clock shows twice is the first of the two. ``nonexistent``: what a
    time becomes that no clock shows ("raise", "shift_forward", "shift_backward")."""
    if tz is None:
        return arr if arr.type.tz is None else pc.local_timestamp(arr)
    if arr.type.tz is not None:
        raise TypeError("Already tz-aware, use tz_convert to convert.")
    twice: bool | str = ambiguous
    if ambiguous != "raise":
        twice = "earliest" if ambiguous else "latest"
    gaps = {"shift_forward": "latest", "shift_backward": "earliest"}
    return pc.assume_timezone(
        arr, tz, ambiguous=twice, nonexistent=gaps.get(nonexistent, "raise")
    )
