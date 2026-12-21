"""
Research prototype: run unchanged eager pandas code and build a lazy plan.

Not part of pandas. It answers one question: can eager pandas code be
compiled into the logical plan that ``pandas.lazy`` builds, with the same
answer as eager pandas? See ``lazy_dev/docs/EAGER_CAPTURE.md``.

Mechanism: proxy objects (``CFrame``, ``CSeries``, ``CGroupBy``) stand in for
``DataFrame`` / ``Series`` / ``DataFrameGroupBy``. A supported method appends
to a ``LazyDataFrame``; anything else materializes (``collect`` with the
index preserved), runs real pandas, and wraps the result as a new source.
Every materialization and fallback is recorded in ``Capture.events``.

Rules the proxies rely on:

- Copy-on-Write (pandas 3 default) means no captured object can be changed
  behind the proxy's back through a view, so a ``__setitem__`` on a proxy
  only has to rebind that proxy's plan.
- Two ``CSeries`` combine into one expression only when they come from the
  same plan (same rows, same index). Anything else needs index alignment and
  falls back.
- Eager pandas' row order is kept: ``groupby`` sorts its keys and moves them
  to the index, ``merge`` returns a fresh RangeIndex.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import (
    dataclass,
    field,
)
from typing import Any, TYPE_CHECKING

import numpy as np

import pandas as pd
from pandas.lazy import (
    col,
    lit,
)

if TYPE_CHECKING:
    from pandas.lazy.expr import Expr

_AGG_NAMES = {
    "sum": "sum",
    "mean": "mean",
    "min": "min",
    "max": "max",
    "count": "count",
    "std": "std",
    "var": "var",
    "median": "median",
    "nunique": "n_unique",
    "first": "first",
    "last": "last",
}

# Series methods with the same meaning under another name in the Expr API.
_SERIES_METHODS = {
    "isna": "is_null",
    "isnull": "is_null",
    "notna": "is_not_null",
    "notnull": "is_not_null",
    "fillna": "fill_null",
    "abs": "__abs__",
    "isin": "isin",
    "between": "between",
    "clip": "clip",
    "shift": "shift",
    "diff": "diff",
    "cumsum": "cum_sum",
    "cummax": "cum_max",
    "cummin": "cum_min",
    "astype": "cast",
}

_STR_METHODS = {
    "lower", "upper", "len", "strip", "contains", "startswith", "endswith",
    "replace", "slice", "zfill",
}  # fmt: skip
_DT_METHODS = {"year", "month", "day", "hour", "weekday", "dayofweek", "quarter"}


@dataclass
class Capture:
    """What happened while capturing: one entry per plan break."""

    events: list[tuple[str, str]] = field(default_factory=list)
    use_physical_planner: bool = True

    def record(self, kind: str, what: str) -> None:
        self.events.append((kind, what))

    def report(self) -> str:
        counts = Counter(self.events)
        lines = [f"{n:4d}  {kind:12s} {what}" for (kind, what), n in counts.items()]
        return "\n".join(lines) or "(no materializations)"

    def frame(self, df: pd.DataFrame) -> CFrame:
        return CFrame(self, df.lazy())


class CFrame:
    """Stands in for a DataFrame; holds a LazyDataFrame."""

    def __init__(self, cap: Capture, ldf: Any, index: list[str] | None = None) -> None:
        self._cap = cap
        self._ldf = ldf
        # Columns that stand for eager's index (``None``: the source's own
        # index, carried by the plan). They stay ordinary columns in the plan
        # and become the index only when the frame is materialized.
        self._index = index
        # Set when the frame is the untouched result of a fallback: handing
        # it back as is keeps what a lazy source cannot hold (columns.names,
        # MultiIndex columns, attrs).
        self._eager: pd.DataFrame | None = None

    # -- plan building ------------------------------------------------------
    def _rebind(self, ldf: Any) -> CFrame:
        return CFrame(self._cap, ldf, self._index)

    @property
    def columns(self) -> pd.Index:
        return pd.Index([c for c in self._ldf.columns if c not in (self._index or [])])

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, str):
            return CSeries(self, col(key), key)
        if isinstance(key, list) and all(isinstance(k, str) for k in key):
            return self._rebind(self._ldf.select(*(self._index or []), *key))
        if isinstance(key, CSeries) and key._frame._ldf is self._ldf:
            return self._rebind(self._ldf.filter(key._expr))
        return self._fallback("__getitem__", key)

    def __setitem__(self, key: str, value: Any) -> None:
        expr = self._as_expr(value)
        if expr is None:
            # A value from another plan needs alignment on the index.
            self._cap.record("fallback", "__setitem__ (other plan)")
            df = self._materialize("__setitem__")
            df[key] = value.to_pandas() if isinstance(value, CSeries) else value
            self._ldf = df.lazy()
            return
        self._ldf = self._ldf.with_columns(expr.alias(key))

    def _as_expr(self, value: Any) -> Expr | None:
        if isinstance(value, CSeries):
            return value._expr if value._frame._ldf is self._ldf else None
        if np.isscalar(value):
            return lit(value)
        return None

    def assign(self, **kwargs: Any) -> CFrame:
        out = self._rebind(self._ldf)
        for name, value in kwargs.items():
            if callable(value):
                value = value(out)
            out[name] = value
        return out

    def drop(self, columns: Any = None) -> CFrame:
        columns = [columns] if isinstance(columns, str) else list(columns)
        return self._rebind(self._ldf.drop(*columns))

    def rename(self, columns: dict[str, str]) -> CFrame:
        return self._rebind(self._ldf.rename(columns))

    def sort_values(self, by: Any, ascending: Any = True) -> CFrame:
        by = [by] if isinstance(by, str) else list(by)
        descending = (
            not ascending if isinstance(ascending, bool) else [not a for a in ascending]
        )
        return self._rebind(self._ldf.sort(*by, descending=descending))

    def head(self, n: int = 5) -> CFrame:
        return self._rebind(self._ldf.head(n))

    def merge(self, right: CFrame, on: Any = None, how: str = "inner") -> CFrame:
        if not isinstance(right, CFrame):
            right = self._cap.frame(right)
        # merge returns a fresh RangeIndex: drop the inputs' index first.
        left_l = _drop_index(self)
        right_l = _drop_index(right)
        return CFrame(self._cap, left_l.join(right_l, on=on, how=how), [])

    def groupby(self, by: Any, sort: bool = True, as_index: bool = True) -> CGroupBy:
        by = [by] if isinstance(by, str) else list(by)
        return CGroupBy(self, by, None, sort=sort, as_index=as_index)

    def drop_duplicates(self, subset: Any = None) -> CFrame:
        subset = (
            [] if subset is None else ([subset] if isinstance(subset, str) else subset)
        )
        return self._rebind(self._ldf.distinct(*subset))

    # -- materialization ----------------------------------------------------
    def _materialize(self, reason: str) -> pd.DataFrame:
        if self._eager is not None:
            return self._eager
        self._cap.record("materialize", reason)
        return _collect(self._cap, self._ldf, self._index)

    def to_pandas(self) -> pd.DataFrame:
        return self._materialize("to_pandas")

    def __len__(self) -> int:
        return len(self._materialize("__len__"))

    def __repr__(self) -> str:
        return repr(self._materialize("__repr__"))

    def _fallback(self, name: str, *args: Any, **kwargs: Any) -> Any:
        self._cap.record("fallback", f"DataFrame.{name}")
        df = _collect(self._cap, self._ldf, self._index)
        result = getattr(df, name)(*args, **kwargs)
        return _wrap(self._cap, result)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)

        def call(*args: Any, **kwargs: Any) -> Any:
            return self._fallback(name, *args, **kwargs)

        return call


class CSeries:
    """A column expression evaluated over one CFrame's rows."""

    def __init__(self, frame: CFrame, expr: Expr, name: str | None) -> None:
        self._frame = frame
        self._expr = expr
        self.name = name

    def _same(self, other: Any) -> Expr | None:
        if isinstance(other, CSeries):
            return other._expr if other._frame._ldf is self._frame._ldf else None
        if np.isscalar(other) or other is None:
            return other
        return None

    def _binary(self, op: str, other: Any) -> Any:
        rhs = self._same(other)
        if rhs is None and other is not None:
            return self._fallback(
                op, other.to_pandas() if isinstance(other, CSeries) else other
            )
        return CSeries(self._frame, getattr(self._expr, op)(rhs), self.name)

    def to_pandas(self) -> pd.Series:
        self._frame._cap.record("materialize", "Series.to_pandas")
        name = self.name or "_value"
        frame = self._frame
        index = frame._index or []
        out = _collect(
            frame._cap, frame._ldf.select(*index, self._expr.alias(name)), frame._index
        )
        return out[name].rename(self.name)

    def _fallback(self, name: str, *args: Any, **kwargs: Any) -> Any:
        self._frame._cap.record("fallback", f"Series.{name}")
        return _wrap(self._frame._cap, getattr(self.to_pandas(), name)(*args, **kwargs))

    def _reduce(self, func: str) -> Any:
        self._frame._cap.record("materialize", f"Series.{func} (scalar)")
        out = self._frame._ldf.agg(getattr(self._expr, func)().alias("_r")).collect(
            use_physical_planner=self._frame._cap.use_physical_planner
        )
        return out["_r"].iloc[0]

    def sum(self) -> Any:
        return self._reduce("sum")

    def mean(self) -> Any:
        return self._reduce("mean")

    def max(self) -> Any:
        return self._reduce("max")

    def min(self) -> Any:
        return self._reduce("min")

    def __len__(self) -> int:
        return len(self.to_pandas())

    def __repr__(self) -> str:
        return repr(self.to_pandas())

    def __bool__(self) -> bool:
        raise ValueError("The truth value of a Series is ambiguous.")

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        if name in _SERIES_METHODS:
            method = getattr(self._expr, _SERIES_METHODS[name])

            def call(*args: Any, **kwargs: Any) -> Any:
                return CSeries(self._frame, method(*args, **kwargs), self.name)

            return call
        if name == "str":
            return _Namespace(self, "str", _STR_METHODS)
        if name == "dt":
            return _Namespace(self, "dt", _DT_METHODS)

        def call(*args: Any, **kwargs: Any) -> Any:
            return self._fallback(name, *args, **kwargs)

        return call


def _binop(op: str) -> Any:
    def method(self: CSeries, other: Any) -> Any:
        return self._binary(op, other)

    return method


for _op in (
    "__add__ __radd__ __sub__ __rsub__ __mul__ __rmul__ __truediv__ "
    "__rtruediv__ __floordiv__ __mod__ __pow__ __eq__ __ne__ __lt__ __le__ "
    "__gt__ __ge__ __and__ __rand__ __or__ __ror__"
).split():
    setattr(CSeries, _op, _binop(_op))
CSeries.__invert__ = lambda self: CSeries(self._frame, ~self._expr, self.name)  # type: ignore[method-assign]
CSeries.__neg__ = lambda self: CSeries(self._frame, -self._expr, self.name)  # type: ignore[method-assign]


class _Namespace:
    def __init__(self, series: CSeries, kind: str, supported: set[str]) -> None:
        self._series = series
        self._kind = kind
        self._supported = supported

    def __getattr__(self, name: str) -> Any:
        s = self._series
        if name not in self._supported:
            s._frame._cap.record("fallback", f"Series.{self._kind}.{name}")
            return getattr(getattr(s.to_pandas(), self._kind), name)
        target = getattr(getattr(s._expr, self._kind), name)
        if self._kind == "dt":
            return CSeries(s._frame, target(), s.name)

        def call(*args: Any, **kwargs: Any) -> Any:
            return CSeries(s._frame, target(*args, **kwargs), s.name)

        return call


class CGroupBy:
    def __init__(
        self,
        frame: CFrame,
        by: list[str],
        selection: Any,
        *,
        sort: bool,
        as_index: bool,
    ) -> None:
        self._frame = frame
        self._by = by
        self._selection = selection
        self._sort = sort
        self._as_index = as_index

    def __getitem__(self, key: Any) -> CGroupBy:
        return CGroupBy(
            self._frame, self._by, key, sort=self._sort, as_index=self._as_index
        )

    def _value_columns(self) -> list[str]:
        if self._selection is None:
            return [c for c in self._frame._ldf.columns if c not in self._by]
        if isinstance(self._selection, str):
            return [self._selection]
        return list(self._selection)

    def agg(self, spec: Any) -> Any:
        if isinstance(spec, str):
            spec = dict.fromkeys(self._value_columns(), spec)
        exprs = []
        for name, func in spec.items():
            if func not in _AGG_NAMES:
                return self._fallback("agg", spec)
            exprs.append(getattr(col(name), _AGG_NAMES[func])().alias(name))
        # eager drops missing keys (dropna=True) before grouping
        ldf = self._frame._ldf
        for key in self._by:
            ldf = ldf.filter(col(key).is_not_null())
        out = ldf.group_by(*self._by).agg(*exprs)
        if self._sort:
            out = out.sort(*self._by)
        out = out.reset_index(drop=True)
        result = CFrame(self._frame._cap, out, self._by if self._as_index else [])
        if isinstance(self._selection, str):
            return (
                result[self._selection]
                if not self._as_index
                else _GroupedSeries(result, self._selection)
            )
        return result

    def _fallback(self, name: str, *args: Any) -> Any:
        cap = self._frame._cap
        cap.record("fallback", f"GroupBy.{name}")
        df = self._frame._materialize(f"GroupBy.{name}")
        gb = df.groupby(self._by, sort=self._sort, as_index=self._as_index)
        if self._selection is not None:
            gb = gb[self._selection]
        return _wrap(cap, getattr(gb, name)(*args))

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        if name in _AGG_NAMES:
            return lambda: self.agg(name)

        def call(*args: Any, **kwargs: Any) -> Any:
            return self._fallback(name, *args, **kwargs)

        return call


class _GroupedSeries(CSeries):
    """``df.groupby(k)["v"].sum()``: one column of a frame indexed by k."""

    def __init__(self, frame: CFrame, name: str) -> None:
        super().__init__(frame, col(name), name)

    def reset_index(self) -> CFrame:
        return CFrame(self._frame._cap, self._frame._ldf, [])


def _wrap(cap: Capture, value: Any) -> Any:
    if isinstance(value, pd.DataFrame):
        frame = CFrame(cap, value.lazy())
        frame._eager = value
        return frame
    if isinstance(value, pd.Series):
        name = value.name if value.name is not None else "_value"
        frame = CFrame(cap, value.to_frame(name).lazy())
        return CSeries(frame, col(name), value.name)
    return value


def materialize(value: Any) -> Any:
    """Turn a captured result into the eager object it stands for."""
    if isinstance(value, (CFrame, CSeries)):
        return value.to_pandas()
    return value


def _collect(cap: Capture, ldf: Any, index: list[str] | None) -> pd.DataFrame:
    if index is None:
        return ldf.collect(
            use_physical_planner=cap.use_physical_planner, preserve_index=True
        )
    out = ldf.collect(use_physical_planner=cap.use_physical_planner)
    return out.set_index(index) if index else out


def _drop_index(frame: CFrame) -> Any:
    """The frame's plan with eager's index dropped (``merge`` discards it)."""
    if frame._index is None:
        return frame._ldf.reset_index(drop=True)
    return frame._ldf.drop(*frame._index) if frame._index else frame._ldf
