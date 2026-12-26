"""Rolling windows of a fixed number of rows, of all rows or within groups."""

from __future__ import annotations

from dataclasses import (
    dataclass,
    replace,
)
from datetime import timedelta
import functools
import operator
from typing import (
    TYPE_CHECKING,
    Any,
    cast,
)

import numpy as np

from pandas import (
    CategoricalDtype,
    Timedelta,
)
from pandas.lazy.capture import kinds
from pandas.lazy.capture.base import (
    call_eager,
    wrap,
)
from pandas.lazy.capture.columns import col
from pandas.lazy.capture.numbered import holds_numbers
from pandas.lazy.capture.rows import (
    REFUSALS,
    RowIndex,
    Rows,
    Unsupported,
    reason,
)
from pandas.lazy.capture.time_bins import times_of
from pandas.lazy.capture.unrun import UNRUN
from pandas.lazy.capture.values import dtype_of
from pandas.lazy.expr import Expr
from pandas.lazy.ir import Call

from pandas.tseries.frequencies import to_offset
from pandas.tseries.offsets import (
    BaseOffset,
    Day,
    Tick,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Hashable,
        Iterator,
    )

    from pandas.lazy.capture.frame import CaptureFrame
    from pandas.lazy.capture.groupby import CaptureGroupBy
    from pandas.lazy.capture.series import CaptureSeries
    from pandas.lazy.capture.session import Capture

ROLLED = frozenset({"sum", "mean", "min", "max", "std", "var", "median", "count"})


@dataclass(frozen=True)
class Window:
    """The arguments of ``rolling`` that have a plan."""

    size: int | Timedelta  # rows, or how long before each time
    min_periods: int | None

    @classmethod
    def of(cls, window: Any, min_periods: Any = None, **options: Any) -> Window:
        if options.pop("center", False) is not False or any(
            value is not None for value in options.values()
        ):
            raise Unsupported("windows that are centered, weighted or closed otherwise")
        if UNRUN.get() and isinstance(window, (str, timedelta, BaseOffset)):
            window = _length_of(window)
            if min_periods is not None and (
                type(min_periods) is not int or min_periods < 0
            ):
                raise Unsupported("min_periods outside the window")
            return cls(window, min_periods)
        if type(window) is not int or window < 1:
            raise Unsupported("windows that are not a number of rows")
        if min_periods is not None and (
            type(min_periods) is not int or not 0 <= min_periods <= window
        ):
            raise Unsupported("min_periods outside the window")
        return cls(window, min_periods)

    def over(
        self,
        rows: Rows,
        expr: Expr,
        func: str,
        keys: list[str | Expr] | None,
        ddof: int = 1,
    ) -> Expr:
        """``func`` of the window that ends at each row."""
        dtype = dtype_of(rows, expr)
        if not (holds_numbers(dtype) or dtype.is_boolean()):
            raise Unsupported("windows of a column that is not numbers")
        if dtype.to_pandas_dtype() != np.dtype("float64"):
            # what eager computes in
            expr = rows.as_column("number", expr.cast(np.dtype("float64")))
        options = {"ddof": ddof} if func in ("std", "var") else {}
        size, least = self.size, self.min_periods
        if isinstance(size, Timedelta):
            if func not in ("sum", "mean", "min", "max", "count"):
                raise Unsupported(f"{func} of windows by time")
            _, time = times_of(rows, {}, None)
            time = rows.as_column("time", time)
            named = {"function": func, "length": size, "min_periods": least}
            out = Expr(Call("rolling_time", (expr._ir, time._ir), named))
            return out.over(keys or [])
        out = getattr(expr, f"rolling_{func}")(size, min_periods=least, **options)
        return out if keys is None else out.over(keys)


def _length_of(window: Any) -> Timedelta:
    offset = to_offset(window)
    if not isinstance(offset, (Tick, Day)):
        raise Unsupported("windows of months or years")
    length = cast("Timedelta", Timedelta(offset))
    if length <= Timedelta(0) or length % Timedelta(microseconds=1):
        raise Unsupported("windows of this length")
    return length


def ddof_of(func: str, args: Any, kwargs: Any) -> int:
    """The ``ddof`` of ``std`` and ``var``; no other argument has a plan."""
    kwargs = dict(kwargs)
    ddof = 1
    if func in ("std", "var"):
        ddof = args[0] if args else kwargs.pop("ddof", 1)
        args = args[1:]
    if args or kwargs or type(ddof) is not int:
        raise Unsupported("arguments of a window")
    return ddof


@dataclass(frozen=True)
class CaptureRolling:
    """Stands in for a ``Rolling`` or a ``RollingGroupby``."""

    source: CaptureFrame | CaptureSeries | CaptureGroupBy
    window: Window
    selection: Any = None

    @property
    def _grouped(self) -> CaptureGroupBy | None:
        return self.source if isinstance(self.source, kinds.groupby) else None

    @property
    def _session(self) -> Capture:
        return self.source._session

    def _columns(self) -> tuple[Rows, dict[Hashable, Expr], bool]:
        """The rows, the values, and whether they are one column."""
        source = self.source
        if isinstance(source, kinds.series):
            rows, expr = source._plan()
            return rows, {source.name: expr}, True
        rows, columns = cast("CaptureFrame | CaptureGroupBy", source)._plan()
        grouped = self._grouped
        if grouped is None:
            names, one = [*columns], False
        else:
            names, one = grouped._values(), grouped._one_column()
        if self.selection is not None:
            one = not isinstance(self.selection, list)
            names = [self.selection] if one else self.selection
        if grouped is not None and any(name in grouped._keys for name in names):
            raise Unsupported("a window of a key")
        return rows, {name: columns[name] for name in names}, one

    def _labels(self) -> Any:
        """The columns of the frame that has the windows."""
        if isinstance(self.source, kinds.series):
            return ()
        frame = self.source if self._grouped is None else self._grouped._frame
        return cast("CaptureFrame", frame).columns

    def _is_picked(self) -> bool:
        """Whether some of the columns were taken already."""
        grouped = self._grouped
        return self.selection is not None or (
            grouped is not None and grouped._selection is not None
        )

    def __getitem__(self, key: Any) -> Any:
        if self._is_picked() or isinstance(self.source, kinds.series):
            raise IndexError("Column(s) already selected")
        for name in key if isinstance(key, list) else [key]:
            if name not in self._labels():
                raise KeyError(f"Column not found: {name}")
        return replace(self, selection=key)

    def _fallback(self, name: str, why: str, args: Any, kwargs: Any) -> Any:
        self._session._record("fallback", f"Rolling.{name}", why)
        with self._session._lines:
            grouped = self._grouped
            source: Any = (
                self.source.to_pandas() if grouped is None else grouped._eager_grouped()
            )
            window = self.window
            rolling = source.rolling(window.size, min_periods=window.min_periods)
            if self.selection is not None:
                rolling = rolling[self.selection]
            attr = getattr(rolling, name)
            if not callable(attr):
                return attr
            return call_eager(self._session, attr, args, kwargs)

    def _try(self, name: str, args: Any, kwargs: Any, plan: Callable[[], Any]) -> Any:
        with self._session._lines:
            try:
                return plan()
            except REFUSALS as err:
                why = reason(err)
            return self._fallback(name, why, args, kwargs)

    def _rolled(self, funcs: dict[Hashable, tuple[Hashable, str]], ddof: int) -> Any:
        """``funcs``: result column -> (value column, function)."""
        rows, columns, _ = self._columns()
        grouped = self._grouped
        if grouped is None:
            values = {
                label: self.window.over(rows, columns[name], func, None, ddof)
                for label, (name, func) in funcs.items()
            }
            return rows, values
        return _in_groups(grouped, self.window, columns, funcs, ddof)

    def _reduce(self, func: str, args: Any, kwargs: Any) -> Any:
        def plan() -> Any:
            ddof = ddof_of(func, args, kwargs)
            rows, columns, one = self._columns()
            home = rows
            out, values = self._rolled({name: (name, func) for name in columns}, ddof)
            if not one:
                return kinds.frame(self._session, out, values)
            ((name, value),) = values.items()
            series = kinds.series(self._session, name, out, value)
            grouped = self._grouped
            if grouped is not None:
                ((_, expr),) = columns.items()

                def beside_rows() -> Expr:
                    return grouped._rolled(self.window, home, expr, func, ddof)

                series._home = len(grouped._keys), home, beside_rows
            return series

        return self._try(func, args, kwargs, plan)

    def agg(self, func: Any = None, *args: Any, **kwargs: Any) -> Any:
        if isinstance(func, str) and not args and not kwargs:
            return getattr(self, func)()

        def plan() -> Any:
            _, columns, one = self._columns()
            funcs: dict[Hashable, tuple[Hashable, str]]
            if type(func) is list and one and len({*func}) == len(func):
                (name,) = columns
                funcs = {f: (name, f) for f in func}
            elif type(func) is dict and not one and func.keys() <= columns.keys():
                funcs = {name: (name, f) for name, f in func.items()}
            else:
                raise Unsupported("several functions of several columns")
            if args or kwargs or not funcs:
                raise Unsupported("arguments of a window")
            if not all(isinstance(f, str) and f in ROLLED for _, f in funcs.values()):
                raise Unsupported("a function that has no plan")
            out, values = self._rolled(funcs, 1)
            return kinds.frame(self._session, out, values)

        return self._try("agg", () if func is None else (func, *args), kwargs, plan)

    aggregate = agg

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        if name in ROLLED:
            return lambda *args, **kwargs: self._reduce(name, args, kwargs)
        if name in ("min_periods", "win_type", "center", "closed", "step", "method"):
            return self._fallback(name, "not captured", (), {})
        if name in self._labels() and not self._is_picked():
            return self[name]
        return lambda *args, **kwargs: self._fallback(
            name, "not captured", args, kwargs
        )

    def __iter__(self) -> Iterator[Any]:
        for part in self._fallback("__iter__", "not captured", (), {}):
            yield wrap(self._session, part)


def _in_groups(
    grouped: CaptureGroupBy,
    window: Window,
    columns: dict[Hashable, Expr],
    funcs: dict[Hashable, tuple[Hashable, str]],
    ddof: int,
) -> tuple[Rows, dict[Hashable, Expr]]:
    """The windows, group after group, under the key and the label of the row."""
    rows, _ = grouped._plan()
    over = grouped._window_keys(rows)
    return group_after_group(
        grouped,
        {
            label: window.over(rows, columns[name], func, over, ddof)
            for label, (name, func) in funcs.items()
        },
    )


def group_after_group(
    grouped: CaptureGroupBy,
    values: dict[Hashable, Expr],
    descending: bool | None = None,
) -> tuple[Rows, dict[Hashable, Expr]]:
    """``values`` of the rows, under the key and the label of the row.

    ``descending``: how to sort by the first of them within a group.
    """
    rows, _ = grouped._plan()
    keys = [*grouped._keys.values()]
    if not (grouped._as_index and grouped._sort) or grouped._planned is not None:
        raise Unsupported("keys that are not columns, or options of the group-by")
    if any(
        isinstance(dtype_of(rows, key).to_pandas_dtype(), CategoricalDtype)
        for key in keys
    ):
        raise Unsupported("a categorical")
    if not grouped._keys.keys().isdisjoint(rows.index.names):
        raise Unsupported("a key named like the index")
    read: dict[Hashable, Expr] = {
        f"value{i}": value for i, value in enumerate(values.values())
    }
    before = rows._labels_index()
    index = RowIndex.of([*grouped._keys, *before.names], rows.plain.columns)
    read |= dict(zip(index.columns[: len(keys)], keys, strict=True))
    by = [*index.columns[: len(keys)]]
    downwards = [False] * len(keys)
    if descending is not None:
        by.append("value0")
        downwards.append(descending)
    order = [rows.as_column("order", read[name])._ir.name for name in by]  # type: ignore[attr-defined]
    tests = grouped._key_tests(rows)
    if tests:
        # after the windows, which keep the rows of missing keys apart
        for i, (name, expr) in enumerate(read.items()):
            read[name] = rows.as_column(f"rolled{i}", expr)
        rows, read = rows.filter(read, functools.reduce(operator.and_, tests))
        order = [read[name]._ir.name for name in by]  # type: ignore[attr-defined]
    rows, read = rows.sort(read, order, downwards)
    ldf, before = rows.with_labels()
    names = [f"value{i}" for i in range(len(values))]
    ldf = ldf.select(
        *(read[c].alias(c) for c in index.columns[: len(keys)]),
        *(
            col(old).alias(new)
            for old, new in zip(before.columns, index.columns[len(keys) :], strict=True)
        ),
        *(read[name].alias(name) for name in names),
    )
    return Rows(ldf, ldf, index), {
        label: col(name) for label, name in zip(values, names, strict=True)
    }
