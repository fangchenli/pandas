"""Rows grouped into bins of time: ``resample`` and ``pd.Grouper(freq=...)``.

The engine reduces each bin that has rows to one row, a cell. Eager then does
the same call on the cells, which are few: it adds the bins without rows, and
gives the result its index and types.

Bins that divide a day are an expression of the time. For the others, such as
months, eager says where the bins are, from the first and the last time, and the
label of each row's bin becomes a column of the rows.
"""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import (
    dataclass,
    replace,
)
import functools
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from pandas.core.dtypes.dtypes import DatetimeTZDtype

from pandas import (
    DataFrame,
    DatetimeIndex,
    Index,
    NaT,
    Series,
    Timedelta,
)
from pandas.lazy.capture import kinds
from pandas.lazy.capture.base import (
    call_eager,
    planned_method,
    wrap,
)
from pandas.lazy.capture.rows import (
    REFUSALS,
    Rows,
    Unsupported,
    key_of,
    reason,
)
from pandas.lazy.capture.udf import CALLED
from pandas.lazy.capture.reductions import refuse_objects
from pandas.lazy.capture.values import dtype_of
from pandas.lazy.expr import col
from pandas.lazy.threads import (
    elementwise_pool,
    thread_count,
)

from pandas.core.groupby.ops import BinGrouper
from pandas.core.resample import TimeGrouper
from pandas.tseries.offsets import (
    Day,
    Tick,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from pandas.lazy.capture.frame import CaptureFrame
    from pandas.lazy.capture.groupby import CaptureGroupBy
    from pandas.lazy.capture.series import CaptureSeries
    from pandas.lazy.capture.session import Capture
    from pandas.lazy.expr import Expr

# aggregate -> the one that keeps the value of a cell, and that gives a bin
# without cells what eager gives one without rows
_OF_CELLS = {
    "sum": "sum",
    "count": "sum",
    "nunique": "sum",
    "min": "min",
    "max": "max",
    "mean": "mean",
    "median": "mean",
    "std": "mean",
    "var": "mean",
    "first": "first",
    "last": "last",
}
# these depend on the order of the rows in a bin
_ORDERED = {"first", "last"}
_OHLC = {"open": "first", "high": "max", "low": "min", "close": "last"}
# rows put at the labels of the bins, which eager does at little cost
_PLACED = {"asfreq", "bfill", "ffill", "nearest"}


# where the bins are, if eager's rule for a day does not say it
_DEFAULTS = {"closed": "left", "label": "left", "origin": "start_day", "offset": None}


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
        usual = all(getattr(grouper, key) == value for key, value in _DEFAULTS.items())
        self._floors = usual and not zoned and _divides_a_day(grouper.freq)
        if self._floors:
            return
        if not zoned and not isinstance(stored, np.dtype):
            raise Unsupported("bins of Arrow times")
        if grouper.origin in ("end", "end_day") and not isinstance(grouper.freq, Tick):
            raise Unsupported("bins from the end, which eager ignores for some")

    @functools.cached_property
    def _found(self) -> tuple[Expr, DatetimeIndex]:
        return _by_edges(self._session, self._rows, self.time, self._grouper)

    @property
    def key(self) -> Expr:
        """The bin of each row, as its label."""
        if self._floors:
            return self.time.dt.floor(self._grouper.freq.freqstr)
        return self._found[0]

    @property
    def fixed(self) -> bool:
        """Whether the bins would be the same for only some of the rows."""
        freq = self._grouper.freq
        if self._floors or freq.n != 1 or isinstance(freq, (Tick, Day)):
            return self._floors
        usual = TimeGrouper(freq=freq)
        return all(
            getattr(self._grouper, key) == getattr(usual, key) for key in _DEFAULTS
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
    how = (grouper.freq, *(getattr(grouper, key) for key in _DEFAULTS))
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


@dataclass(frozen=True)
class CaptureBins:
    """Stands in for a ``Resampler``, or a group-by of one ``pd.Grouper``."""

    # what eager groups, and how
    source: CaptureFrame | CaptureSeries
    group: Callable[[Any], Any]
    # the same rows, the keys that are columns, the bins and the name of the times
    frame: CaptureFrame
    by: tuple[Hashable, ...]
    bins: TimeBins
    name: Hashable
    # how eager groups the cells, which have the bin as their index
    group_cells: Callable[[DataFrame], Any]
    selection: Any = None
    # whether it is a ``Resampler``
    resampled: bool = False
    # whether eager takes the rows of a bin in the order of time
    sorted: bool = True

    @property
    def _session(self) -> Capture:
        return self.frame._session

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, tuple) and key not in self.frame.columns:
            key = [*key]
        names = key if isinstance(key, list) else [key]
        for name in names:
            if name not in self.frame.columns:
                raise KeyError(f"Column not found: {name}")
        return replace(self, selection=key)

    def _one_column(self) -> bool:
        return self.selection is not None and not isinstance(self.selection, list)

    def _values(self) -> list[Hashable]:
        if self.selection is None:
            return [name for name in self.frame.columns if not self._is_key(name)]
        return self.selection if type(self.selection) is list else [self.selection]

    def _is_key(self, name: Hashable) -> bool:
        return name in self.by or name == self.name

    def _grouped(self, key: Expr | None = None) -> CaptureGroupBy:
        rows, columns = self.frame._plan()
        keys = {name: columns[name] for name in self.by}
        if self.name in keys:
            raise Unsupported("a key named like the times")
        keys[self.name] = self.bins.key if key is None else key
        return kinds.groupby(self.frame, {}, keys, None, as_index=True, sort=True)

    def _is_sorted(self) -> bool:
        """Whether the times are known, and in order."""
        rows, _ = self.frame._plan()
        if not rows.has_ready(self.bins.time):
            return False
        times = kinds.series(self._session, "time", rows, self.bins.time)
        return times.to_pandas().is_monotonic_increasing

    def _are_slices(self) -> bool:
        """Whether each bin is a slice of rows that are there already.

        Eager then reads only the values, and is faster than a plan.
        """
        rows, columns = self.frame._plan()
        ready = all(rows.has_ready(columns[name]) for name in self._values())
        return ready and self.sorted and not self.by and self._is_sorted()

    def _by_time(self) -> CaptureGroupBy:
        """``_grouped`` with the rows in the order of time; ties keep theirs."""
        if self._is_sorted():
            return self._grouped()
        rows, columns = self.frame._plan()
        beside: dict[Hashable, Expr] = {
            "__time": self.bins.time,
            "__bin": self.bins.key,
        }
        if beside.keys() & columns.keys():
            raise Unsupported("a column name that capture uses")
        frame = kinds.frame(self._session, rows, {**columns, **beside})
        ordered = planned_method(kinds.frame, "sort_values")(
            frame, "__time", kind="stable"
        )
        rows, columns = ordered._plan()
        del columns["__time"]
        key = columns.pop("__bin")
        frame = kinds.frame(self._session, rows, columns)
        return replace(self, frame=frame)._grouped(key)

    def _fallback(
        self, name: str, why: str, args: Any, kwargs: Any, kind: str = "fallback"
    ) -> Any:
        self._session._record(kind, f"Bins.{name}", why)
        with self._session._lines:
            grouped = self.group(self.source.to_pandas())
            if self.selection is not None and self.source is self.frame:
                grouped = grouped[self.selection]
            attr = getattr(grouped, name)
            if not callable(attr):
                return attr
            return call_eager(self._session, attr, args, kwargs)

    def _cells(self, outputs: dict[Hashable, tuple[Hashable, Any]]) -> DataFrame:
        """``outputs``: result column -> (value column, aggregate)."""
        funcs = [func for _, func in outputs.values()]
        if not outputs or not all(
            isinstance(func, str) and func in _OF_CELLS for func in funcs
        ):
            raise Unsupported("an aggregate that is not a name, or needs an order")
        if any(self._is_key(name) for name, _ in outputs.values()):
            raise Unsupported("an aggregate of a key")
        rows, columns = self.frame._plan()
        for name, func in outputs.values():
            if func in ("min", "max") and name in columns:
                refuse_objects(dtype_of(rows, columns[name]))  # bins have no such
        names = [f"__cell{i}" for i in range(len(outputs))]
        in_order = _ORDERED.isdisjoint(funcs) or not self.sorted
        grouped = self._grouped() if in_order else self._by_time()
        plan = grouped._aggregate(dict(zip(names, outputs.values(), strict=True)))
        out = self._laid_out(plan, dict(zip(names, funcs, strict=True)))
        return out.set_axis(list(outputs), axis=1)

    def _laid_out(self, plan: CaptureFrame, funcs: dict[str, str]) -> DataFrame:
        self._session._record("run", "bins of time", "result needed")
        cells = plan.to_pandas()
        if len(cells) == 0:
            raise Unsupported("no rows")
        sums = [name for name, func in funcs.items() if func == "sum"]
        if cells[sums].isna().any(axis=None):
            raise Unsupported("a sum that is missing")  # eager would add it as 0
        if self.by:
            cells = cells.reset_index(level=[*range(len(self.by))])
        return self.group_cells(cells).agg({n: _OF_CELLS[f] for n, f in funcs.items()})

    def _try(
        self, name: str, args: Any, kwargs: Any, plan: Callable[[], DataFrame]
    ) -> Any:
        with self._session._lines:
            if self._are_slices():
                why = "slices of rows that were ready"
                return self._fallback(name, why, args, kwargs, "direct")
            try:
                out: Any = plan()
            except REFUSALS as err:
                why = reason(err)
                return self._fallback(name, why, args, kwargs)
            return wrap(self._session, out)

    def _as_asked(self, out: DataFrame) -> Any:
        if not self._one_column():
            return out
        name = self.selection if self.source is self.frame else self.source.name
        return out[self.selection].rename(name)

    def _reduce(self, name: str, args: Any, kwargs: Any) -> Any:
        def plan() -> Any:
            if args or kwargs not in ({}, {"numeric_only": True}):
                raise Unsupported("arguments")
            names = self._values()
            if kwargs:
                if self._one_column():
                    raise Unsupported("numeric_only for one column")
                names = self._grouped()[names]._of_numbers()._values()
            out = self._cells({label: (label, name) for label in names})
            return self._as_asked(out)

        return self._try(name, args, kwargs, plan)

    def agg(self, func: Any = None, *args: Any, **kwargs: Any) -> Any:
        if isinstance(func, Hashable) and self._one_column():
            func = CALLED.get(func, func)
        if isinstance(func, str) and not args and not kwargs:
            return getattr(self, func)()

        def plan() -> Any:
            if args:
                raise Unsupported("arguments of the aggregate")
            if func is None and self.selection is None:
                return self._cells({out: (c, f) for out, (c, f) in kwargs.items()})
            if kwargs:
                raise Unsupported("named aggregates of a column")
            if isinstance(func, dict) and self.selection is None:
                return self._cells({c: (c, f) for c, f in func.items()})
            if type(func) is list and self._one_column() and len({*func}) == len(func):
                return self._cells({f: (self.selection, f) for f in func})
            raise Unsupported("a function, or several for several columns")

        return self._try("agg", () if func is None else (func, *args), kwargs, plan)

    aggregate = agg

    def apply(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        if self.resampled and not (args or kwargs) and self._one_column():
            return self.agg(func)  # as in eager
        return self._fallback("apply", "not captured", (func, *args), kwargs)

    def size(self) -> Any:
        def plan() -> Any:
            grouped = self._grouped()
            if self._one_column():
                grouped = grouped[self.selection]
            sizes = grouped.size().to_frame("__cell0")
            out = self._laid_out(sizes, {"__cell0": "count"})["__cell0"]
            if not self._one_column():
                return out.rename(None)
            return self._as_asked(out.to_frame(self.selection))

        return self._try("size", (), {}, plan)

    def ohlc(self, *args: Any, **kwargs: Any) -> Any:
        def plan() -> Any:
            if args or kwargs or not self._one_column():
                raise Unsupported("arguments, or ohlc of several columns")
            return self._cells({n: (self.selection, f) for n, f in _OHLC.items()})

        return self._try("ohlc", args, kwargs, plan)

    def _placed(self, name: str, args: Any, kwargs: Any) -> Any:
        if self.by or not self.resampled:
            return self._fallback(name, "not captured", args, kwargs)
        kind = self.source._ready()
        return self._fallback(name, "the rows laid out", args, kwargs, kind)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        if name in _PLACED:
            return lambda *args, **kwargs: self._placed(name, args, kwargs)
        if name in _OF_CELLS:
            return lambda *args, **kwargs: self._reduce(name, args, kwargs)
        if self.selection is None and name in self.frame.columns:
            return self[name]
        return lambda *args, **kwargs: self._fallback(
            name, "not captured", args, kwargs
        )

    def __len__(self) -> int:
        self._session._record("fallback", "Bins.__len__", "not captured")
        return len(self.group(self.source.to_pandas()))

    def __iter__(self) -> Any:
        self._session._record("fallback", "Bins.__iter__", "not captured")
        for label, part in self.group(self.source.to_pandas()):
            yield label, wrap(self._session, part)


def resample(
    source: CaptureFrame | CaptureSeries,
    frame: CaptureFrame,
    rule: Any,
    options: dict[str, Any],
) -> CaptureBins:
    """``source.resample(rule, **options)``; ``frame`` has the same rows."""
    on, given = _options(options)
    source, frame = _as_now(source, frame)
    rows, columns = frame._plan()
    name, time = times_of(rows, columns, on)
    bins = TimeBins(frame._session, rows, time, name, TimeGrouper(freq=rule, **given))
    if on is not None:
        given["on"] = on
    return CaptureBins(
        source,
        lambda eager: eager.resample(rule, **given),
        frame,
        (),
        bins,
        name,
        bins.group,
        resampled=True,
    )


def _as_now(source: Any, frame: CaptureFrame) -> tuple[Any, CaptureFrame]:
    """Both without what is written to them later, which bins do not see.

    Eager takes the rows in the order of time then, so keeps them as they were. (It
    sees some changes of a frame that was in that order.)
    """
    now = frame.copy()
    return (now if source is frame else source.copy()), now


def grouped_by_time(frame: CaptureFrame, grouper: Any, by: Any) -> CaptureBins:
    """``frame.groupby(by)``, which is ``grouper`` or a list of it."""
    check_grouper(grouper)
    _, frame = _as_now(frame, frame)
    rows, columns = frame._plan()
    name, time = times_of(rows, columns, grouper.key)
    bins = TimeBins(frame._session, rows, time, name, grouper)
    return CaptureBins(
        frame,
        lambda eager: eager.groupby(by),
        frame,
        (),
        bins,
        name,
        bins.group,
        sorted=not isinstance(by, list),
    )


def resample_groups(
    grouped: CaptureGroupBy, rule: Any, options: dict[str, Any]
) -> CaptureBins:
    """``frame.groupby(by).resample(rule, **options)``"""
    on, given = _options(options)
    frame = grouped._frame
    rows, columns = grouped._plan()
    by = (*grouped._keys,)
    if (
        not (grouped._as_index and grouped._sort and grouped._dropna)
        or grouped._planned is not None
        or any(columns.get(name) is not expr for name, expr in grouped._keys.items())
        or grouped._has_every_category(rows)
    ):
        raise Unsupported("keys that are not columns, or options of the group-by")
    if grouped._selection is not None:
        raise Unsupported("a column selected before resampling")
    _, frame = _as_now(frame, frame)
    rows, columns = frame._plan()
    name, time = times_of(rows, columns, on)
    bins = TimeBins(frame._session, rows, time, name, TimeGrouper(freq=rule, **given))
    if not bins.fixed:
        raise Unsupported("bins that begin elsewhere in each group")
    if on is not None:
        given["on"] = on
    keys = by[0] if len(by) == 1 else [*by]
    return CaptureBins(
        frame,
        lambda eager: eager.groupby(keys).resample(rule, **given),
        frame,
        by,
        bins,
        name,
        lambda cells: cells.groupby(keys).resample(rule),
    )


def _options(options: dict[str, Any]) -> tuple[Hashable, dict[str, Any]]:
    """The column of times that ``resample`` is given, and where the bins are."""
    given = {key: value for key, value in options.items() if value is not None}
    on = given.pop("on", None)
    if not given.keys() <= _DEFAULTS.keys():
        raise Unsupported("arguments")
    return on, given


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
