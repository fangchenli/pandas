"""
Functions given to a group-by, traced once instead of called for each group.

``groupby(k)["v"].agg(lambda s: s.max() - s.min())`` calls the function with a
stand-in for "the rows of one group". Every reduction it makes becomes an
aggregate of the plan, and arithmetic on the results is computed after it::

    max(v) as out0, min(v) as out1  per group;  out0 - out1

Python cannot be asked what the function did not do, so anything that would
read a value (a branch, ``len``, ``isinstance``, an array) and any method not
listed here marks the trace as failed. The mark stays even if the function
catches the error, and the real function then runs in eager pandas.
"""

from __future__ import annotations

import functools
import sys
from typing import (
    TYPE_CHECKING,
    Any,
    NoReturn,
)

import numpy as np

from pandas import (
    DataFrame,
    Series,
)
from pandas.lazy.capture.rows import (
    REFUSALS,
    Unsupported,
    reason,
)
from pandas.lazy.capture.windows import (
    ROLLED,
    Window,
    ddof_of,
)
from pandas.lazy.expr import col

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Hashable,
        Mapping,
    )

    from pandas.lazy.capture.series import CaptureSeries
    from pandas.lazy.expr import Expr

# methods of a group's column that give one value
_REDUCED = frozenset(
    {
        *("sum", "mean", "min", "max", "count", "std", "var", "median"),
        *("nunique", "any", "all", "prod"),
    }
)
# methods that give a value for every row, reading only that row
_BY_ROW = frozenset({"abs", "isna", "notna", "fillna", "between", "astype", "isin"})
# methods that read the other rows of the group, for ``transform`` alone
_WITHIN = frozenset(
    {
        *("cumsum", "cumprod", "cummin", "cummax", "shift", "diff", "rank"),
        *("ffill", "bfill"),
    }
)
# what eager's groupby takes for a function of a Series
_CALLED: dict[object, str] = {
    np.sum: "sum",
    np.mean: "mean",
    np.max: "max",
    np.min: "min",
    **{getattr(Series, name): name for name in _REDUCED},
}


class Trace:
    """The aggregates that one call of a group-by needs."""

    def __init__(
        self,
        reduce: Callable[[CaptureSeries, str], object],
        over: Callable[[CaptureSeries, str], CaptureSeries],
        within: Callable[..., CaptureSeries],
    ) -> None:
        self._check = reduce  # raises Unsupported if the engine cannot
        self.over = over
        self.within = within
        self.aggregates: list[tuple[CaptureSeries, str]] = []
        self.failed: str | None = None

    def fail(self, why: str) -> NoReturn:
        self.failed = why
        raise Unsupported(why)

    def reduce(self, column: CaptureSeries, func: str) -> Value:
        try:
            self._check(column, func)
        except Unsupported as err:
            self.fail(str(err))
        for i, (other, name) in enumerate(self.aggregates):
            if name == func and other._expr is column._expr:
                break
        else:
            i = len(self.aggregates)
            self.aggregates.append((column, func))
        return Value(self, col(f"out{i}"), lambda: self.over(column, func))

    def run(self, func: Callable[..., object], group: object) -> object:
        """What ``func`` returns for the stand-in ``group``."""
        name = _CALLED.get(func) if _is_hashable(func) else None
        if name is not None and isinstance(group, _Stand):
            return getattr(group, name)()
        try:
            out = func(group)
        except Exception as err:  # code of the caller, which may raise anything
            raise Unsupported(self.failed or reason(err)) from err
        if self.failed is not None:
            raise Unsupported(self.failed)
        return out


def _is_hashable(value: object) -> bool:
    try:
        hash(value)
    except TypeError:
        return False
    return True


class _Stand:
    """What a value, a column and the rows of a group have in common."""

    _trace: Trace
    _like: type | None = None  # what ``isinstance`` takes it for

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        # ``isinstance`` in user code must not take another branch; pandas
        # asks too when a Series is made of values
        caller = sys._getframe(1).f_globals.get("__name__", "")
        if self._like is not None:
            return self._like
        if not caller.startswith("pandas.") or caller.startswith("pandas.tests"):
            self._trace.fail("the type of a value of a group")
        return type(self)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        self._trace.fail(f"{name} in a function of a group")

    def _refuse(self, *args: object, **kwargs: object) -> NoReturn:
        self._trace.fail("a function that reads the values of a group")

    __bool__ = __len__ = __iter__ = __contains__ = _refuse
    __float__ = __int__ = __index__ = __complex__ = __array__ = _refuse
    __getitem__ = __setitem__ = __delitem__ = _refuse
    __round__ = __repr__ = __str__ = __format__ = __invert__ = _refuse
    __eq__ = __ne__ = __lt__ = __le__ = __gt__ = __ge__ = _refuse
    __and__ = __or__ = __xor__ = __rand__ = __ror__ = __rxor__ = _refuse
    __hash__ = object.__hash__


def _number(trace: Trace, value: object) -> int | float:
    if type(value) not in (int, float):
        trace.fail("arithmetic with something that is not a plain number")
    return value  # type: ignore[return-value]


class Value(_Stand):
    """One value per group: arithmetic over the trace's aggregates."""

    def __init__(
        self, trace: Trace, expr: Expr, wide: Callable[[], CaptureSeries]
    ) -> None:
        self._trace = trace
        self._expr = expr
        self._wide = wide

    def beside_rows(self) -> CaptureSeries:
        """The value on every row of its group."""
        try:
            return self._wide()
        except Unsupported as err:
            self._trace.fail(reason(err))

    def _with(self, name: str, other: object) -> Any:
        trace = self._trace
        if type(other) is Column:
            if name == "__pow__":
                trace.fail("a power of a column")
            return other._apply(_REFLECTED[name], self)
        if type(other) is Value:
            if name == "__pow__":
                trace.fail("a power that is not a number")
            expr = getattr(self._expr, name)(other._expr)
            return Value(
                trace,
                expr,
                lambda: _call(trace, self._wide(), name, other._wide()),
            )
        number = _number(trace, other)
        if name == "__pow__" and isinstance(number, int) and number < 0:
            trace.fail("a negative power of an integer")
        return Value(
            trace,
            getattr(self._expr, name)(number),
            lambda: _call(trace, self._wide(), name, number),
        )

    def __neg__(self) -> Value:
        return self._with("__mul__", -1)

    def __array_ufunc__(self, ufunc: Any, method: str, *args: Any, **kw: Any) -> Any:
        if ufunc is np.sqrt and method == "__call__" and not kw:
            return self._with("__pow__", 0.5)
        self._trace.fail("a NumPy function of a value of a group")


def _call(trace: Trace, series: CaptureSeries, name: str, *args: Any, **kw: Any) -> Any:
    """A method of a captured column, or a failed trace: never eager pandas."""
    method = getattr(type(series), name)
    try:
        return method.__wrapped__(series, *args, **kw)
    except REFUSALS as err:
        trace.fail(reason(err))


class Column(_Stand):
    """A column of a group: the captured column of all rows."""

    _like: type | None = Series

    def __init__(
        self,
        trace: Trace,
        series: CaptureSeries,
        *,
        window: bool,
        of_frame: bool = False,
    ) -> None:
        self._trace = trace
        self._series = series
        self._window = window  # whether the rows are the result (``transform``)
        self._of_frame = of_frame
        if of_frame:  # eager tries the whole frame first, then each column
            self._like = None

    def _new(self, series: CaptureSeries) -> Column:
        return Column(self._trace, series, window=self._window, of_frame=self._of_frame)

    def _apply(self, name: str, other: object) -> Column:
        if type(other) is Column:
            rhs: object = other._series
        elif type(other) is Value:
            rhs = other.beside_rows()
        else:
            rhs = _number(self._trace, other)
        return self._new(_call(self._trace, self._series, name, rhs))

    def __neg__(self) -> Column:
        return self._new(_call(self._trace, self._series, "__neg__"))

    def __invert__(self) -> Column:  # type: ignore[override]
        return self._new(_call(self._trace, self._series, "__invert__"))

    def __array_ufunc__(self, ufunc: Any, method: str, *args: Any, **kw: Any) -> Any:
        self._trace.fail("a NumPy function of a column of a group")

    def __getattr__(self, name: str) -> Any:
        if name in _REDUCED:

            def reduce(*args: object, **kwargs: object) -> Value:
                # NumPy's functions pass their own defaults on
                if args or any(value is not None for value in kwargs.values()):
                    self._trace.fail("arguments of an aggregate of a group")
                return self._trace.reduce(self._series, name)

            return reduce
        if name in _BY_ROW or (name in _WITHIN and self._window):

            def by_row(*args: object, **kwargs: object) -> Column:
                given = [
                    arg.beside_rows()
                    if type(arg) is Value and name == "fillna"
                    else arg
                    for arg in args
                ]
                if any(isinstance(arg, _Stand) for arg in (*given, *kwargs.values())):
                    self._trace.fail("rows of a group as an argument")
                if name in _BY_ROW:
                    out = _call(self._trace, self._series, name, *given, **kwargs)
                else:
                    try:
                        out = self._trace.within(self._series, name, *given, **kwargs)
                    except REFUSALS as err:
                        self._trace.fail(reason(err))
                return self._new(out)

            return by_row
        if name == "rolling" and self._window:
            return functools.partial(Rolling, self)
        return super().__getattr__(name)


class Rolling(_Stand):
    """``rolling`` of a column of a group."""

    def __init__(self, column: Column, *args: object, **kwargs: object) -> None:
        self._trace = column._trace
        self._column = column
        try:
            self._window = Window.of(*args, **kwargs)
        except REFUSALS as err:
            self._trace.fail(reason(err))

    def __getattr__(self, name: str) -> Any:
        if name not in ROLLED:
            return super().__getattr__(name)

        def rolled(*args: object, **kwargs: object) -> Column:
            column = self._column
            try:
                ddof = ddof_of(name, args, kwargs)
                out = self._trace.within(
                    column._series, "rolling", self._window, name, ddof
                )
            except REFUSALS as err:
                self._trace.fail(reason(err))
            return column._new(out)

        return rolled


class Rows(_Stand):
    """The rows of a group, as ``DataFrameGroupBy.apply`` hands them over."""

    _like: type | None = DataFrame

    def __init__(self, trace: Trace, columns: Mapping[Hashable, Column]) -> None:
        self._trace = trace
        self._columns = columns

    def __getitem__(self, name: Any) -> Column:  # type: ignore[override]
        if not isinstance(name, (str, int)) or name not in self._columns:
            self._trace.fail("some of the columns of a group")
        return self._columns[name]

    def __getattr__(self, name: str) -> Any:
        if not name.startswith("_") and name in self._columns:
            if not hasattr(DataFrame, name):
                return self._columns[name]
        return super().__getattr__(name)


_REFLECTED = {
    "__add__": "__radd__",
    "__sub__": "__rsub__",
    "__mul__": "__rmul__",
    "__truediv__": "__rtruediv__",
}
_REFLECTED |= {other: name for name, other in _REFLECTED.items()}
_BOTH = [*_REFLECTED, "__pow__"]
_COLUMNS_ONLY = [
    *("__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__"),
    *("__and__", "__or__"),
]


def _operator(name: str, apply: str) -> Any:
    def method(self: Any, other: object) -> Any:
        return getattr(self, apply)(name, other)

    method.__name__ = name
    return method


for _name in _BOTH:
    setattr(Value, _name, _operator(_name, "_with"))
for _name in [*_BOTH, *_COLUMNS_ONLY]:
    setattr(Column, _name, _operator(_name, "_apply"))
