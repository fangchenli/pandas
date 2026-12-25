"""
Local times of a zone, and the moments of local times.

The functions of a time (``dt.hour``, ``dt.floor``, ...) read the clock of its zone.
The engine finds the local times first (``local_times``) and computes on them as on
times without a zone. ``moments`` goes back.

A zone is a table of periods of one UTC offset (``_Table``), read from pandas. Times
that the table does not answer (past the last period of a zone that changes by a rule;
a local time that the clock shows twice or never) are left to the caller, which asks
pandas about those rows alone.
"""

from __future__ import annotations

from functools import lru_cache
from typing import (
    TYPE_CHECKING,
    NamedTuple,
)

import numpy as np

from pandas._libs.lazy_zones import (
    shift_by_period,
    zone_periods,
)

from pandas.lazy.threads import (
    elementwise_pool,
    on_engine_thread,
    thread_count,
)

if TYPE_CHECKING:
    from datetime import tzinfo

_MISSING = np.iinfo(np.int64).min
_LAST = np.iinfo(np.int64).max
_PER_SECOND = {"s": 1, "ms": 10**3, "us": 10**6, "ns": 10**9}
_DAY = 86_400
# places that the range of a table is cut into, about 16 days each for a zone
# whose clock has changed since 1900
_PLACES = 4_096
# past this many rows the loop runs on the pool
_PARALLEL_MIN_ROWS = 100_000


class _Table(NamedTuple):
    """What ``shift_by_period`` reads."""

    starts: np.ndarray
    shifts: np.ndarray
    places: np.ndarray
    origin: int
    width: int
    low: int
    high: int


def _table(starts: np.ndarray, shifts: np.ndarray, low: int, high: int) -> _Table:
    """``starts`` (ascending) with an end behind the last period, and the places."""
    first, last = int(starts[min(1, len(starts) - 1)]), int(starts[-1])
    width = max(0, ((last - first) // _PLACES).bit_length())
    edges = first + (np.arange(((last - first) >> width) + 1) << width)
    places = np.searchsorted(starts, edges, side="right") - 1
    # (a time before ``first`` is looked up in the first place)
    places[0] = 0
    return _Table(
        np.append(starts, _LAST),
        np.ascontiguousarray(shifts),
        places.astype(np.int32),
        first,
        width,
        low,
        high,
    )


@lru_cache(maxsize=64)
def _tables(tz: tzinfo, unit: str) -> tuple[_Table, _Table] | None:
    """The tables from UTC to local times and back, in ``unit``; None for a zone that
    pandas has no periods of."""
    periods = zone_periods(tz)
    if periods is None:
        return None
    starts, offsets, by_rule = periods
    second = _PER_SECOND[unit]
    per_tick = 10**9 // second
    offsets = offsets // per_tick
    first = starts[0]
    starts = starts // per_tick
    starts[0] = first
    # two days from the ends of int64, so that no shift overflows
    low, high = _MISSING + 2 * _DAY * second, _LAST - 2 * _DAY * second
    if by_rule:
        high = min(high, int(starts[-1]) - 2 * _DAY * second)
    to_local = _table(starts, offsets, low, high)

    # each clock change makes a stretch of local times that come twice or never
    before, after = starts[1:] + offsets[:-1], starts[1:] + offsets[1:]
    local_starts = np.empty(2 * len(starts) - 1, dtype=np.int64)
    local_starts[0] = first
    local_starts[1::2] = np.minimum(before, after)
    local_starts[2::2] = np.maximum(before, after)
    back = np.full(len(local_starts), _MISSING, dtype=np.int64)
    back[::2] = -offsets
    # (where one change follows another at once, their stretches become one)
    local_starts = np.maximum.accumulate(local_starts)
    return to_local, _table(local_starts, back, low, high)


def _shifted(times: np.ndarray, table: _Table) -> tuple[np.ndarray, np.ndarray]:
    """``times`` (datetime64) shifted by ``table``, and the rows it does not answer
    (which are NaT)."""
    ticks = np.ascontiguousarray(times).view(np.int64)
    out = np.empty_like(ticks)
    n = len(ticks)

    def shift(lo: int, hi: int) -> int:
        return shift_by_period(ticks, *table, out, lo, hi)

    if n >= _PARALLEL_MIN_ROWS and thread_count() > 1 and not on_engine_thread():
        pool = elementwise_pool()
        size = -(-n // pool._max_workers)
        left = sum(pool.map(lambda lo: shift(lo, min(n, lo + size)), range(0, n, size)))
    else:
        left = shift(0, n)
    rows = np.empty(0, dtype=np.intp)
    if left:
        rows = np.flatnonzero((out == _MISSING) & (ticks != _MISSING))
    return out.view(times.dtype), rows


def local_times(times: np.ndarray, tz: tzinfo) -> np.ndarray | None:
    """
    What the clocks of ``tz`` show at ``times``.

    Parameters
    ----------
    times : np.ndarray
        UTC times, datetime64 in seconds or finer.
    tz : tzinfo

    Returns
    -------
    np.ndarray or None
        datetime64 of the same unit; None for a zone without a table.
    """
    unit = np.datetime_data(times.dtype)[0]
    tables = _tables(tz, unit)
    if tables is None:
        return None
    local, rows = _shifted(times, tables[0])
    if len(rows):
        import pandas as pd

        local[rows] = (
            pd.DatetimeIndex(times[rows], tz="UTC").tz_convert(tz).tz_localize(None)
        )
    return local


def moments(local: np.ndarray, tz: tzinfo) -> tuple[np.ndarray, np.ndarray] | None:
    """
    The UTC times at which the clocks of ``tz`` show ``local``.

    Parameters
    ----------
    local : np.ndarray
        Local times, datetime64 in seconds or finer.
    tz : tzinfo

    Returns
    -------
    tuple of (np.ndarray, np.ndarray) or None
        datetime64 of the same unit, and the rows without an answer (NaT there): the
        clocks show the time twice or never, or change by a rule. None for a zone
        without a table.
    """
    tables = _tables(tz, np.datetime_data(local.dtype)[0])
    return None if tables is None else _shifted(local, tables[1])
