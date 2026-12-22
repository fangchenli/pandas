"""Rows grouped into bins of time: ``resample`` and ``pd.Grouper(freq=...)``.

The engine reduces each bin that has rows to one row, a cell. Eager then does
the same call on the cells, which are few: it adds the bins without rows, and
gives the result its index and types.
"""

from __future__ import annotations

from dataclasses import (
    dataclass,
    replace,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

from pandas.core.dtypes.dtypes import DatetimeTZDtype

from pandas import (
    DataFrame,
    Grouper,
    Timedelta,
)

from pandas.lazy.capture.rows import (
    Rows,
    Unsupported,
)

from pandas.tseries.frequencies import to_offset
from pandas.tseries.offsets import (
    Day,
    Tick,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Hashable,
    )

    from pandas.lazy.capture.proxies import (
        CaptureFrame,
        CaptureGroupBy,
        CaptureSeries,
    )
    from pandas.lazy.capture.session import Capture
    from pandas.lazy.expr import Expr
    from pandas.lazy.types import LazyDtype

# aggregate -> the one that keeps the value of a cell, and that gives a bin
# without cells what eager gives one without rows. ``first`` and ``last`` are
# not here: eager takes the rows of a bin in the order of time.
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
}


def bin_of(time: Expr, dtype: LazyDtype, freq: Any) -> Expr:
    """The start of the bin of ``time``, where eager's bins are the same.

    Eager counts them from midnight of the first day, the engine from 1970, so
    a whole number of them has to make a day.
    """
    offset = to_offset(freq)
    if not dtype.is_datetime() or isinstance(dtype.to_pandas_dtype(), DatetimeTZDtype):
        raise Unsupported("bins of a column that is not times without a zone")
    if isinstance(offset, Day):
        whole = offset.n == 1
    else:
        whole = (
            isinstance(offset, Tick)
            and Timedelta(offset) >= Timedelta(seconds=1)
            and Timedelta(days=1) % Timedelta(offset) == Timedelta(0)
        )
    if not whole:
        raise Unsupported("bins that do not divide a day")
    return time.dt.floor(offset.freqstr)


def check_grouper(grouper: Any) -> None:
    """Refuse options of a ``pd.Grouper`` that move the bins or name others."""
    if getattr(grouper, "freq", None) is None or grouper.level is not None:
        raise Unsupported("a Grouper without a freq, or of a level")
    if (
        (grouper.closed, grouper.label, grouper.origin) != ("left", "left", "start_day")
        or grouper.offset is not None
        or not grouper.dropna
    ):
        raise Unsupported("bins that are closed, named or placed otherwise")


@dataclass(frozen=True)
class CaptureBins:
    """Stands in for a ``Resampler``, or a group-by of one ``pd.Grouper``."""

    # what eager groups, and how
    source: CaptureFrame | CaptureSeries
    group: Callable[[Any], Any]
    # the same rows, the keys that are columns, the bin and its name
    frame: CaptureFrame
    by: tuple[Hashable, ...]
    key: Expr
    name: Hashable
    # how eager groups the cells, which have the bin as their index
    group_cells: Callable[[DataFrame], Any]
    selection: Any = None

    @property
    def _session(self) -> Capture:
        return self.frame._session

    def __getitem__(self, key: Any) -> Any:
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

    def _grouped(self) -> CaptureGroupBy:
        from pandas.lazy.capture.proxies import CaptureGroupBy

        rows, columns = self.frame._plan()
        keys = {name: columns[name] for name in self.by}
        if self.name in keys:
            raise Unsupported("a key named like the times")
        keys[self.name] = self.key
        return CaptureGroupBy(self.frame, {}, keys, None, as_index=True, sort=True)

    def _fallback(self, name: str, why: str, args: Any, kwargs: Any) -> Any:
        from pandas.lazy.capture.proxies import call_eager

        self._session._record("fallback", f"Bins.{name}", why)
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
        names = [f"__cell{i}" for i in range(len(outputs))]
        plan = self._grouped()._aggregate(
            dict(zip(names, outputs.values(), strict=True))
        )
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
        from pandas.lazy.capture.proxies import wrap

        with self._session._lines:
            try:
                out: Any = plan()
            except Exception as err:
                why = str(err) if isinstance(err, Unsupported) else type(err).__name__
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

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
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
        from pandas.lazy.capture.proxies import wrap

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
    on = options.pop("on", None)
    if any(value is not None for value in options.values()):
        raise Unsupported("bins that are closed, named or placed otherwise")
    name, time = _times(frame, on)
    rows = frame._plan()[0]
    given = {} if on is None else {"on": on}
    return CaptureBins(
        source,
        lambda eager: eager.resample(rule, **given),
        frame,
        (),
        bin_of(time, _dtype(rows, time), rule),
        name,
        lambda cells: cells.resample(rule),
    )


def grouped_by_time(frame: CaptureFrame, grouper: Any) -> CaptureBins:
    """``frame.groupby(grouper)``"""
    check_grouper(grouper)
    name, time = _times(frame, grouper.key)
    rows = frame._plan()[0]
    return CaptureBins(
        frame,
        lambda eager: eager.groupby(grouper),
        frame,
        (),
        bin_of(time, _dtype(rows, time), grouper.freq),
        name,
        lambda cells: cells.groupby(Grouper(freq=grouper.freq)),
    )


def resample_groups(
    grouped: CaptureGroupBy, rule: Any, options: dict[str, Any]
) -> CaptureBins:
    """``frame.groupby(by).resample(rule, **options)``"""
    on = options.pop("on", None)
    if any(value is not None for value in options.values()):
        raise Unsupported("bins that are closed, named or placed otherwise")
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
    name, time = _times(frame, on)
    keys = by[0] if len(by) == 1 else [*by]
    given = {} if on is None else {"on": on}
    return CaptureBins(
        frame,
        lambda eager: eager.groupby(keys).resample(rule, **given),
        frame,
        by,
        bin_of(time, _dtype(rows, time), rule),
        name,
        lambda cells: cells.groupby(keys).resample(rule),
    )


def _times(frame: CaptureFrame, on: Hashable) -> tuple[Hashable, Expr]:
    """The column ``on``, or the index, and its name."""
    from pandas.lazy.expr import col

    rows, columns = frame._plan()
    if on is not None:
        if on not in columns:
            raise Unsupported("times that are not a column")
        return on, columns[on]
    if rows.index.kind == "range" or len(rows.index.columns) != 1:
        raise Unsupported("an index that is not one of times")
    if rows.index.names[0] in columns:
        raise Unsupported("an index named like a column")
    return rows.index.names[0], col(rows.index.columns[0])


def _dtype(rows: Rows, expr: Expr) -> LazyDtype:
    from pandas.lazy.capture import proxies

    return proxies._dtype(rows, expr)
