"""Rolling windows of a fixed number of rows, of all rows or within groups."""

from __future__ import annotations

from dataclasses import (
    dataclass,
    replace,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from pandas import CategoricalDtype

from pandas.lazy.capture.rows import (
    RowIndex,
    Rows,
    Unsupported,
)
from pandas.lazy.expr import (
    Expr,
    col,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Hashable,
        Iterator,
    )

    from pandas.lazy.capture.proxies import (
        CaptureFrame,
        CaptureGroupBy,
        CaptureSeries,
    )
    from pandas.lazy.capture.session import Capture

ROLLED = frozenset({"sum", "mean", "min", "max", "std", "var", "median", "count"})


@dataclass(frozen=True)
class Window:
    """The arguments of ``rolling`` that have a plan."""

    size: int
    min_periods: int | None

    @classmethod
    def of(cls, window: Any, min_periods: Any = None, **options: Any) -> Window:
        if options.pop("center", False) is not False or any(
            value is not None for value in options.values()
        ):
            raise Unsupported("windows that are centered, weighted or closed otherwise")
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
        from pandas.lazy.capture.proxies import _dtype

        dtype = _dtype(rows, expr)
        if not (dtype.is_numeric() or dtype.is_boolean()):
            raise Unsupported("windows of a column that is not numbers")
        if dtype.to_pandas_dtype() != np.dtype("float64"):
            # what eager computes in
            expr = rows.as_column("number", expr.cast(np.dtype("float64")))
        options = {"ddof": ddof} if func in ("std", "var") else {}
        size, least = self.size, self.min_periods
        out = getattr(expr, f"rolling_{func}")(size, min_periods=least, **options)
        return out if keys is None else out.over(keys)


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
        from pandas.lazy.capture.proxies import CaptureGroupBy

        return self.source if isinstance(self.source, CaptureGroupBy) else None

    @property
    def _session(self) -> Capture:
        return self.source._session

    def _columns(self) -> tuple[Rows, dict[Hashable, Expr], bool]:
        """The rows, the values, and whether they are one column."""
        from pandas.lazy.capture.proxies import CaptureSeries

        source = self.source
        if isinstance(source, CaptureSeries):
            rows, expr = source._plan()
            return rows, {source.name: expr}, True
        rows, columns = source._plan()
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

    def __getitem__(self, key: Any) -> Any:
        from pandas.lazy.capture.proxies import CaptureSeries

        source = self.source
        taken = self.selection is not None or isinstance(source, CaptureSeries)
        if taken or (self._grouped is not None and self._grouped._selection):
            raise IndexError("Column(s) already selected")
        for name in key if isinstance(key, list) else [key]:
            if name not in getattr(source, "_frame", source).columns:
                raise KeyError(f"Column not found: {name}")
        return replace(self, selection=key)

    def _fallback(self, name: str, why: str, args: Any, kwargs: Any) -> Any:
        from pandas.lazy.capture.proxies import call_eager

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
            except Exception as err:
                why = str(err) if isinstance(err, Unsupported) else type(err).__name__
            return self._fallback(name, why, args, kwargs)

    def _rolled(self, funcs: dict[Hashable, tuple[Hashable, str]], ddof: int) -> Any:
        """``funcs``: result column -> (value column, function)."""
        rows, columns, one = self._columns()
        grouped = self._grouped
        labels = [*funcs]
        if grouped is None:
            values = {
                label: self.window.over(rows, columns[name], func, None, ddof)
                for label, (name, func) in funcs.items()
            }
            return rows, values
        return _in_groups(grouped, self.window, columns, funcs, labels, ddof)

    def _reduce(self, func: str, args: Any, kwargs: Any) -> Any:
        from pandas.lazy.capture.proxies import (
            CaptureFrame,
            CaptureSeries,
        )

        def plan() -> Any:
            ddof = ddof_of(func, args, kwargs)
            rows, columns, one = self._columns()
            home = rows
            out, values = self._rolled({name: (name, func) for name in columns}, ddof)
            if not one:
                return CaptureFrame(self._session, out, values)
            ((name, value),) = values.items()
            series = CaptureSeries(self._session, name, out, value)
            grouped = self._grouped
            if grouped is not None:
                ((_, expr),) = columns.items()

                def beside_rows() -> Expr:
                    return grouped._rolled(self.window, home, expr, func, ddof)

                series._home = len(grouped._keys), home, beside_rows
            return series

        return self._try(func, args, kwargs, plan)

    def agg(self, func: Any = None, *args: Any, **kwargs: Any) -> Any:
        from pandas.lazy.capture.proxies import CaptureFrame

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
            return CaptureFrame(self._session, out, values)

        return self._try("agg", () if func is None else (func, *args), kwargs, plan)

    aggregate = agg

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        if name in ROLLED:
            return lambda *args, **kwargs: self._reduce(name, args, kwargs)
        if name in ("min_periods", "win_type", "center", "closed", "step", "method"):
            return self._fallback(name, "not captured", (), {})
        columns = getattr(self.source, "columns", ())
        if self.selection is None and self._grouped is None and name in columns:
            return self[name]
        return lambda *args, **kwargs: self._fallback(
            name, "not captured", args, kwargs
        )

    def __iter__(self) -> Iterator[Any]:
        from pandas.lazy.capture.proxies import wrap

        for part in self._fallback("__iter__", "not captured", (), {}):
            yield wrap(self._session, part)


def _in_groups(
    grouped: CaptureGroupBy,
    window: Window,
    columns: dict[Hashable, Expr],
    funcs: dict[Hashable, tuple[Hashable, str]],
    labels: list[Hashable],
    ddof: int,
) -> tuple[Rows, dict[Hashable, Expr]]:
    """The windows, group after group, under the key and the label of the row."""
    from pandas.lazy.capture.proxies import (
        _dtype,
        _may_miss,
    )

    rows, _ = grouped._plan()
    keys = [*grouped._keys.values()]
    if not (grouped._as_index and grouped._sort) or grouped._planned is not None:
        raise Unsupported("keys that are not columns, or options of the group-by")
    if any(
        isinstance(_dtype(rows, key).to_pandas_dtype(), CategoricalDtype)
        for key in keys
    ):
        raise Unsupported("a categorical")
    if not grouped._keys.keys().isdisjoint(rows.index.names):
        raise Unsupported("a key named like the index")
    over = grouped._window_keys(rows)
    read: dict[Hashable, Expr] = {
        f"value{i}": window.over(rows, columns[name], func, over, ddof)
        for i, (name, func) in enumerate(funcs.values())
    }
    before = rows._labels_index()
    index = RowIndex.of([*grouped._keys, *before.names], rows.plain.columns)
    read |= dict(zip(index.columns[: len(keys)], keys, strict=True))
    order = [rows.as_column(f"key{i}", key)._ir.name for i, key in enumerate(keys)]  # type: ignore[attr-defined]
    dropped = [key.is_not_null() for key in keys if _may_miss(_dtype(rows, key))]
    if grouped._dropna and dropped:
        # after the windows, which keep the rows of missing keys apart
        for i, (name, expr) in enumerate(read.items()):
            read[name] = rows.as_column(f"rolled{i}", expr)
        test = dropped[0]
        for other in dropped[1:]:
            test = test & other
        rows, read = rows.filter(read, test)
        order = [read[name]._ir.name for name in index.columns[: len(keys)]]  # type: ignore[attr-defined]
    rows, read = rows.sort(read, order, [False] * len(order))
    ldf, before = rows.with_labels()
    names = [f"value{i}" for i in range(len(funcs))]
    ldf = ldf.select(
        *(read[c].alias(c) for c in index.columns[: len(keys)]),
        *(
            col(old).alias(new)
            for old, new in zip(before.columns, index.columns[len(keys) :], strict=True)
        ),
        *(read[name].alias(name) for name in names),
    )
    return Rows(ldf, ldf, index), {
        label: col(name) for label, name in zip(labels, names, strict=True)
    }
