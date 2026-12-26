"""Where bins of time are, and the bin of each row.

Bins that divide a day are an expression of the time. For the others, such as
months, eager says where the bins are, from the first and the last time, and the
label of each row's bin becomes a column of the rows.
"""

from __future__ import annotations

import functools
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from pandas.core.dtypes.dtypes import DatetimeTZDtype

from pandas import (
    DatetimeIndex,
    Index,
    NaT,
    Series,
    Timedelta,
)
from pandas.core.groupby.ops import BinGrouper
from pandas.core.resample import TimeGrouper
from pandas.lazy.capture import kinds
from pandas.lazy.capture.columns import col
from pandas.lazy.capture.rows import (
    Rows,
    Unsupported,
    key_of,
)
from pandas.lazy.capture.unrun import UNRUN
from pandas.lazy.capture.values import dtype_of
from pandas.lazy.threads import (
    elementwise_pool,
    thread_count,
)

from pandas.tseries.offsets import (
    Day,
    Tick,
    Week,
)

if TYPE_CHECKING:
    from collections.abc import Hashable

    from pandas import DataFrame
    from pandas.lazy.capture.session import Capture
    from pandas.lazy.expr import Expr


# what says where the bins are, with what eager takes if it is not given
DEFAULTS = {"closed": "left", "label": "left", "origin": "start_day", "offset": None}


_STARTS = {"MS": "month", "QS-JAN": "quarter", "YS-JAN": "year"}


class TimeBins:
    """The bins of ``time``, a column of the rows, found when they are needed."""

    def __init__(
        self,
        session: Capture,
        rows: Rows,
        time: Expr,
        name: Hashable,
        grouper: TimeGrouper,
    ) -> None:
        self._session, self._rows, self._name = session, rows, name
        self.time, self._grouper = time, grouper
        dtype = dtype_of(rows, time)
        stored = dtype.to_pandas_dtype()
        zoned = isinstance(stored, DatetimeTZDtype)
        if not zoned and not dtype.is_datetime():
            raise Unsupported("bins of a column that is not times")
        usual = all(getattr(grouper, key) == value for key, value in DEFAULTS.items())
        self._floors = usual and not zoned and _divides_a_day(grouper.freq)
        if self._floors:
            return
        if UNRUN.get() and zoned:
            raise Unsupported("bins of times with a time zone")
        if not UNRUN.get() and not zoned and not isinstance(stored, np.dtype):
            raise Unsupported("bins of Arrow times")
        if grouper.origin in ("end", "end_day") and not isinstance(grouper.freq, Tick):
            raise Unsupported("bins from the end, which eager ignores for some")

    @functools.cached_property
    def _found(self) -> tuple[Expr, DatetimeIndex]:
        return _by_edges(self._session, self._rows, self.time, self._grouper)

    @property
    def key(self) -> Expr:
        """The bin of each row, as its label."""
        if UNRUN.get() and not self._floors:
            return self._calendar()
        if self._floors:
            return self.time.dt.floor(self._grouper.freq.freqstr)
        return self._found[0]

    def _calendar(self) -> Expr:
        """The label of a month, quarter or year, from the time alone."""
        freq, time = self._grouper.freq, self.time.dt
        usual = TimeGrouper(freq=freq)
        if freq.n == 1 and all(
            getattr(self._grouper, key) == getattr(usual, key) for key in DEFAULTS
        ):
            if freq.freqstr == "ME":
                return time.month_end()
            if freq.freqstr in _STARTS:
                return time.truncate(_STARTS[freq.freqstr])
            if isinstance(freq, Week) and freq.weekday is not None:
                # the first such day from this one on; 1970 began with a Thursday
                after = Timedelta(days=(freq.weekday - 3) % 7)
                days = time.floor("D") + (Timedelta(days=6) - after)
                return days.dt.floor("7D") + after
        raise Unsupported(f"bins of time by {freq.freqstr}")

    def step_of(self, label: Expr) -> tuple[Expr, tuple[int, str]]:
        """A time in the bin with this label, and how far from one such time to the
        next."""
        freq = self._grouper.freq
        if self._floors:
            seconds = Timedelta(freq) // Timedelta(seconds=1)
            return label, (1, "DAY") if seconds == 86400 else (seconds, "SECOND")
        if isinstance(freq, Week):
            return label, (7, "DAY")
        unit = _STARTS.get(freq.freqstr, "month")
        months = {"month": 1, "quarter": 3, "year": 12}[unit]
        return label.dt.truncate(unit), (months, "MONTH")

    def label_of(self, time: Expr) -> Expr:
        """The label of the bin that a time of ``step_of`` is in."""
        month_ends = not self._floors and self._grouper.freq.freqstr == "ME"
        return time.dt.month_end() if month_ends else time

    @property
    def fixed(self) -> bool:
        """Whether the bins would be the same for only some of the rows."""
        freq = self._grouper.freq
        if self._floors or freq.n != 1 or isinstance(freq, (Tick, Day)):
            return self._floors
        usual = TimeGrouper(freq=freq)
        return all(
            getattr(self._grouper, key) == getattr(usual, key) for key in DEFAULTS
        )

    def group(self, cells: DataFrame) -> Any:
        """How eager groups the cells, also into bins without any."""
        if self._floors:
            return cells.resample(self._grouper.freq)
        labels = self._found[1].rename(self._name)
        ends = cells.index.searchsorted(labels, side="right")
        return cells.groupby(BinGrouper(ends, labels))


def _divides_a_day(offset: Any) -> bool:
    """Whether eager's bins, counted from midnight of the first day, are the
    engine's, counted from 1970."""
    if isinstance(offset, Day):
        return offset.n == 1
    return (
        isinstance(offset, Tick)
        and Timedelta(offset) >= Timedelta(seconds=1)
        and Timedelta(days=1) % Timedelta(offset) == Timedelta(0)
    )


def search(ends: Index, numbers: np.ndarray, side: Any) -> np.ndarray:
    """``ends.searchsorted(numbers, side)``, by all cores."""
    size = max(1, -(-len(numbers) // thread_count()))
    found = np.empty(len(numbers), dtype=np.int64)

    def find(start: int) -> None:
        part = slice(start, start + size)
        found[part] = ends.searchsorted(numbers[part], side=side)

    list(elementwise_pool().map(find, range(0, len(numbers), size)))
    return found


def _by_edges(
    session: Capture, rows: Rows, time: Expr, grouper: TimeGrouper
) -> tuple[Expr, DatetimeIndex]:
    """The label of each row's bin as a column of the rows, and all labels."""
    how = (grouper.freq, *(getattr(grouper, key) for key in DEFAULTS))
    known = key_of(time._ir), how
    if known[0] is not None and known in rows.time_bins:
        return rows.time_bins[known]
    series = kinds.series(session, "time", rows, time)
    kind = series._ready()
    times = DatetimeIndex(series.to_pandas())
    labels, found = _labels_of_bins(times, grouper)
    session._record(kind, "bins of time", "of each row alone")
    out = rows.attach("bin", Series(found)), labels
    if known[0] is not None:
        rows.time_bins[known] = out
    return out


def _labels_of_bins(
    times: DatetimeIndex, grouper: TimeGrouper
) -> tuple[DatetimeIndex, DatetimeIndex]:
    """All bins that eager makes, and that of each time, by their labels."""
    if len(times) == 0 or times.isna().all():
        raise Unsupported("no times")
    ends = DatetimeIndex([times.min(), times.max()], dtype=times.dtype)
    binner, counts, labels = grouper._get_time_bins(ends)
    edges = grouper._adjust_bin_edges(binner, ends.asi8)[1]
    labels = labels[: len(counts)]
    at = _places(times, Index(edges), grouper.closed == "left")
    missing = times.isna()
    at[missing] = 0
    if at.min() < 0 or at.max() >= len(labels):
        raise Unsupported("times outside of the bins")
    found = labels.asi8[at]
    found[missing] = NaT._value
    of_rows = DatetimeIndex(found.view(f"M8[{times.unit}]"))
    if times.tz is not None:
        of_rows = of_rows.tz_localize("UTC").tz_convert(times.tz)
    return labels, of_rows


def _places(times: DatetimeIndex, edges: Index, closed_left: bool) -> np.ndarray:
    """The number of the bin between ``edges`` that has each time."""
    values = times.asi8
    if times.is_monotonic_increasing:  # which no missing time is
        begins = values.searchsorted(edges, side="left" if closed_left else "right")
        if begins[0] == 0 and begins[-1] == len(values):
            return np.repeat(np.arange(len(edges) - 1), np.diff(begins))
    return search(edges, values, "right" if closed_left else "left") - 1


def check_grouper(grouper: Any) -> TimeGrouper:
    """Refuse a ``pd.Grouper`` that is not of time, or keeps missing times."""
    if getattr(grouper, "freq", None) is None or grouper.level is not None:
        raise Unsupported("a Grouper without a freq, or of a level")
    if not grouper.dropna:
        raise Unsupported("a bin of missing times")
    return grouper


def times_of(
    rows: Rows, columns: dict[Hashable, Expr], on: Hashable
) -> tuple[Hashable, Expr]:
    """The column ``on``, or the index, and its name."""
    if on is not None:
        if on not in columns:
            raise Unsupported("times that are not a column")
        return on, columns[on]
    if rows.index.kind == "range" or len(rows.index.columns) != 1:
        raise Unsupported("an index that is not one of times")
    if rows.index.names[0] in columns:
        raise Unsupported("an index named like a column")
    return rows.index.names[0], col(rows.index.columns[0])
