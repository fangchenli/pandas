"""The columns and the rows of a group, for functions that a group-by is given.

See ``udf``, which calls the function with one of these.
"""

from __future__ import annotations

import functools
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from pandas import (
    DataFrame,
    Series,
    Timedelta,
    Timestamp,
)
from pandas.lazy.capture.unrun import (
    UNRUN,
)
from pandas.lazy.capture.group_values import (
    ARITHMETIC,
    BINARY,
    FLOAT64,
    INT64,
    LOGICAL,
    MIRRORED,
    Stand,
    Value,
    kind_of,
    operator_by,
    reduced_kind,
)
from pandas.lazy.capture.rows import (
    REFUSALS,
    reason,
)
from pandas.lazy.capture.values import (
    dtype_of,
    may_miss,
)
from pandas.lazy.capture.ways import beyond
from pandas.lazy.capture.windows import (
    ROLLED,
    Window,
    ddof_of,
)
from pandas.lazy.expr import (
    Expr,
    lit,
    when,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Hashable,
        Mapping,
    )

    from pandas.lazy.capture.reductions import Reduction
    from pandas.lazy.capture.rows import Rows as PlanRows
    from pandas.lazy.capture.series import CaptureSeries
    from pandas.lazy.capture.udf import Trace


# methods of a group's column that give one value
REDUCED = frozenset(
    {
        *("sum", "mean", "min", "max", "count", "std", "var", "median"),
        *("nunique", "any", "all", "prod"),
    }
)
# methods that give a value for every row, reading only that row
_BY_ROW = frozenset(
    {
        *("abs", "isna", "notna", "fillna", "between", "astype", "isin", "clip"),
        *("where", "mask"),
    }
)
# methods that read the other rows of the group, for ``transform`` alone
_WITHIN = frozenset(
    {
        *("cumsum", "cumprod", "cummin", "cummax", "shift", "diff", "rank"),
        *("ffill", "bfill", "interpolate"),
    }
)
# NumPy's functions of a column that go by its method
_BY_METHOD: dict[object, str] = {
    getattr(np, name): name
    for name in ("sum", "mean", "max", "min", "std", "var", "prod", "any", "all")
}
# what a row that is left out counts as, to leave the aggregate as it is
_NEUTRAL = {"sum": 0, "prod": 1, "any": 0, "all": 1}
_LARGEST = {"min": np.iinfo("int64").max, "max": np.iinfo("int64").min}


def kept_where(where: Expr, expr: Expr, rows: PlanRows) -> Expr:
    """``expr``, missing for the other rows; integers as floats."""
    dtype = dtype_of(rows, expr).to_pandas_dtype()
    if getattr(dtype, "kind", "") in ("i", "f", "b"):
        value = expr.cast(FLOAT64)
        return when(where).then(value).otherwise(lit(np.nan))
    return when(where).then(expr).otherwise(lit(None)).cast(dtype)


def _call(trace: Trace, series: CaptureSeries, name: str, *args: Any, **kw: Any) -> Any:
    """A method of a captured column, or a failed trace: never eager pandas."""
    method = getattr(type(series), name)
    try:
        return method.__wrapped__(series, *args, **kw)
    except REFUSALS as err:
        trace.fail(reason(err))


class Column(Stand):
    """A column of a group: the captured column of all rows.

    ``where``: which of them it still has. ``order``: a column that they were
    sorted by, and whether from the smallest.
    """

    _like: type | None = Series
    _of_rows = True

    def __init__(
        self,
        trace: Trace,
        series: CaptureSeries,
        *,
        of_frame: bool = False,
        where: Expr | None = None,
        order: tuple[Expr, bool] | None = None,
    ) -> None:
        self._trace = trace
        self._series = series
        self._of_frame = of_frame
        self._where = where
        self._order = order
        if of_frame:  # eager tries the whole frame first, then each column
            self._like = None

    @property
    def _expr(self) -> Expr:
        return self._series._plan()[1]

    @property
    def _kind(self) -> str:
        return kind_of(self._series._dtype().to_pandas_dtype())

    def _new(self, series: CaptureSeries) -> Column:
        return Column(
            self._trace,
            series,
            of_frame=self._of_frame,
            where=self._where,
            order=self._order,
        )

    def _of(self, test: Expr) -> Column:
        """Those rows for which ``test`` holds too."""
        out = self._new(self._series)
        out._where = test if self._where is None else self._where & test
        return out

    # --- by row ---

    def _beside(self, other: Column) -> CaptureSeries:
        """Another column, which has to be of the same rows."""
        if other._where is not self._where or other._order is not self._order:
            self._trace.fail("columns of different rows of a group")
        return other._series

    def _given(self, value: object) -> object:
        """An argument, as a captured column takes it."""
        if type(value) is Column:
            return self._beside(value)
        if type(value) is Value:
            return self._series._with(value.beside_rows(), None)
        if isinstance(value, Stand):
            self._trace.fail("rows of a group as an argument")
        return value

    def _apply(self, name: str, other: object) -> Column:
        if not isinstance(other, Stand):
            if type(other) in (str, Timestamp, Timedelta, bool):
                if type(other) is bool and name not in LOGICAL:
                    self._trace.fail("arithmetic with true or false")
            elif isinstance(other, (np.int64, np.float64)):
                other = other.item()
            elif type(other) not in (int, float):
                self._trace.fail("arithmetic with something that is not a plain number")
        elif type(other) is Value and self._kind == "x":
            self._trace.fail("booleans of a storage with rules of its own")
        given = self._given(other)
        return self._new(_call(self._trace, self._series, name, given))

    def __neg__(self) -> Column:
        return self._new(_call(self._trace, self._series, "__neg__"))

    def __invert__(self) -> Column:  # type: ignore[override]
        return self._new(_call(self._trace, self._series, "__invert__"))

    def _test(self) -> Expr:
        """This column of tests as a condition; a missing answer is a no."""
        if not self._series._dtype().is_boolean():
            self._trace.fail("rows chosen by something else than a test")
        expr = self._expr
        return expr.fill_null(False) if self._series._dtype().nullable else expr

    def __getitem__(self, key: object) -> Any:  # type: ignore[override]
        if type(key) is Column:
            self._beside(key)
            return self._of(key._test())
        if type(key) is Place:
            return key.of(self)
        self._trace.fail("a function that reads the values of a group")

    @property
    def loc(self) -> Column:
        return self

    @property
    def iloc(self) -> Places:
        return Places(self)

    def dropna(self) -> Column:
        return self._of(self._expr.is_not_null()) if self._may_miss() else self

    def _may_miss(self) -> bool:
        return may_miss(self._series._dtype())

    # --- one value ---

    def _length(self) -> Value:
        return self._trace.size(self._where)

    @property
    def size(self) -> Value:
        return self._length()

    @property
    def shape(self) -> tuple[Value]:
        return (self._length(),)

    @property
    def empty(self) -> Value:
        return self._length() == 0

    def _reduce(self, func: Reduction) -> Value:
        """An aggregate of the rows that are left."""
        trace, expr, kind = self._trace, self._expr, self._kind
        name = func[0] if isinstance(func, tuple) else func
        where = self._where
        if where is None:
            return trace.reduce(expr, func, reduced_kind(kind, func))
        if kind in "?x":
            trace.fail("some of the rows of a column of this type")
        out = reduced_kind(kind, func)
        if name == "count":
            there = where & expr.is_not_null() if self._may_miss() else where
            return trace.reduce(there, "sum", "i")
        if name in _NEUTRAL and kind in "ifb":
            other = lit(_NEUTRAL[str(name)])
            dtype = self._series._dtype().to_pandas_dtype()
            expr = when(where).then(expr).otherwise(other.cast(dtype)).cast(dtype)
            return trace.reduce(expr, func, out)
        if name in _LARGEST and kind == "i":
            kept = when(where).then(expr.cast(INT64))
            found = trace.reduce(
                kept.otherwise(lit(_LARGEST[str(name)])).cast(INT64), func, "i"
            )
            some = trace.size(where)._expr > lit(0)
            # eager gives floats once a group has no such row
            trace.last_digits(some & beyond(found._expr.cast(FLOAT64), 2.0**53))
            number = when(some).then(found._expr.cast(FLOAT64))
            return Value(trace, number.otherwise(lit(np.nan)), "f")
        if name in _LARGEST and kind == "b":
            trace.fail("the largest of true and false")
        if name == "nunique" and kind == "i":
            large = beyond(expr.cast(FLOAT64), 2.0**53)
            trace.last_digits(trace.reduce(large, "any", "b")._expr)
        return trace.reduce(kept_where(where, expr, trace.rows), func, out)

    def _picked(self, here: Expr, some: Value | None = None) -> Value:
        """The value of the row for which ``here`` holds; ``some``: how many
        rows there are to choose from, as eager raises an error for none."""
        trace, kind = self._trace, self._kind
        some = self._length() if some is None else some
        trace.trouble(some._expr == lit(0))
        column = self._of(here)
        column._where = here
        if kind == "b":
            return column._reduce("any")
        if kind == "i":
            kept = when(here).then(self._expr.cast(INT64))
            others = lit(_LARGEST["min"])
            return trace.reduce(kept.otherwise(others).cast(INT64), "min", "i")
        return column._reduce("min")

    def quantile(self, q: Any = 0.5, interpolation: str = "linear") -> Value:
        if (
            type(q) not in (int, float)
            or not 0 <= q <= 1
            or interpolation != "linear"
            or self._kind not in "if"
        ):
            self._trace.fail("several quantiles, or not between two values")
        return self._reduce(float(q))

    def corr(self, other: object) -> Value:
        """Pearson's, from sums of the distances to the means."""
        trace = self._trace
        if type(other) is not Column or {self._kind, other._kind} - {"i", "f"}:
            trace.fail("the correlation with something else than numbers")
        self._beside(other)
        exprs = [side._expr.cast(FLOAT64) for side in (self, other)]
        there = exprs[0].is_not_null() & exprs[1].is_not_null()
        there = there if self._where is None else self._where & there
        sides = []
        same = lit(False)
        for expr in exprs:
            kept = trace.rows.as_column(
                "kept", when(there).then(expr).otherwise(lit(np.nan))
            )
            sides.append(kept - kept.mean().over(trace._keys))
            least, most = (trace.reduce(kept, f, "f")._expr for f in ("min", "max"))
            same = same | (least == most)
        x, y = sides
        product, xx, yy = (
            trace.reduce(expr, "sum", "f")._expr for expr in (x * y, x * x, y * y)
        )
        out = product / (xx * yy) ** lit(0.5)
        out = when(out > lit(1.0)).then(lit(1.0)).otherwise(out)
        out = when(out < lit(-1.0)).then(lit(-1.0)).otherwise(out)
        some = trace.size(there)._expr > lit(0)
        out = when(some & ~same).then(out).otherwise(lit(np.nan))
        return Value(trace, out.cast(FLOAT64), "f")

    # --- a place ---

    def _extreme(self, func: str) -> Place:
        if self._kind not in "ifMm" or not self._trace.rows.has_unique_labels:
            self._trace.fail("the place of a value of this type")
        largest = self._trace.largest(self._expr, self._where, func)
        return Place(self, self._trace.place(largest, 0), self._reduce("count"))

    def idxmax(self) -> Place:
        return self._extreme("max")

    def idxmin(self) -> Place:
        return self._extreme("min")

    def mode(self) -> Commonest:
        return Commonest(self, counts=False)

    def value_counts(self) -> Commonest:
        return Commonest(self, counts=True)

    # --- everything else ---

    def __array_ufunc__(self, ufunc: Any, method: str, *args: Any, **kw: Any) -> Any:
        if method == "__call__" and not kw and self._kind not in "?x":
            if ufunc in BINARY and args[1] is self:
                return getattr(self, BINARY[ufunc])(args[0])
            if ufunc is np.absolute:
                return self.abs()
            if ufunc is np.isnan and self._kind == "f":
                return self.isna()
        self._trace.fail("a NumPy function of a column of a group")

    def __array_function__(self, func: Any, types: Any, args: Any, kw: Any) -> Any:
        trace = self._trace
        if len(args) == 1 and args[0] is self and func in _BY_METHOD:
            name = _BY_METHOD[func]
            if name in ("std", "var") and kw.keys() <= {"ddof"}:
                return getattr(self, name)(ddof=kw.get("ddof", 0))
            if not kw:
                return getattr(self, name)()
        if self._kind in "if" and args and args[0] is self:
            if func is np.median and len(args) == 1 and not kw:
                return self._of_array(self._reduce("median"))
            if func in (np.quantile, np.percentile) and len(args) == 2 and not kw:
                q = args[1] if func is np.quantile else args[1] / 100
                return self._of_array(self.quantile(q))
            if func is np.average and len(args) == 1 and kw.keys() <= {"weights"}:
                return self._average(kw.get("weights"))
        trace.fail("a NumPy function of a column of a group")

    def _of_array(self, value: Value) -> Value:
        """``value``, but NaN if one of the rows is: NumPy leaves none out."""
        if not self._may_miss():
            return value
        full = self._reduce("count")._expr == self._length()._expr
        expr = when(full).then(value._expr.cast(FLOAT64)).otherwise(lit(np.nan))
        return Value(self._trace, expr, "f")

    def _average(self, weights: object) -> Value:
        if weights is None:
            return self._of_array(self._reduce("mean"))
        if type(weights) is not Column or weights._kind not in "if":
            self._trace.fail("weights that are not a column of numbers")
        total = weights._of_array(weights._reduce("sum"))
        self._trace.trouble(total._expr == lit(0))  # ZeroDivisionError
        product = self * weights  # type: ignore[operator]
        return product._of_array(product._reduce("sum")) / total

    def __getattr__(self, name: str) -> Any:
        if name in REDUCED:
            return functools.partial(self._method, name)
        if name in _BY_ROW:
            return functools.partial(self._by_row, name)
        if name in _WITHIN and self._trace.window:
            return functools.partial(self._within, name)
        if name == "rolling" and self._trace.window:
            return functools.partial(Rolling, self)
        return super().__getattr__(name)

    def _method(self, name: str, *args: object, **kwargs: object) -> Value:
        # NumPy's functions pass their own defaults on
        given = {key: value for key, value in kwargs.items() if value is not None}
        ddof = given.pop("ddof", 1) if name in ("std", "var") else 1
        if args or given or type(ddof) is not int:
            self._trace.fail("arguments of an aggregate of a group")
        return self._reduce(name if ddof == 1 else (name, ddof))

    def _by_row(self, name: str, *args: object, **kwargs: object) -> Column:
        given = [self._given(arg) for arg in args]
        named = {key: self._given(arg) for key, arg in kwargs.items()}
        if type(args[0] if args else None) is Value and name != "fillna":
            self._trace.fail("rows of a group as an argument")
        return self._new(_call(self._trace, self._series, name, *given, **named))

    def _within(self, name: str, *args: object, **kwargs: object) -> Column:
        if any(isinstance(arg, Stand) for arg in (*args, *kwargs.values())):
            self._trace.fail("rows of a group as an argument")
        if self._where is not None or self._order is not None:
            self._trace.fail(f"{name} of some of the rows of a group")
        try:
            return self._new(self._trace.within(self._series, name, *args, **kwargs))
        except REFUSALS as err:
            self._trace.fail(reason(err))


class Places(Stand):
    """``iloc`` of a column of a group."""

    def __init__(self, column: Column) -> None:
        self._trace = column._trace
        self._column = column

    def __getitem__(self, at: object) -> Value:  # type: ignore[override]
        trace, column = self._trace, self._column
        if type(at) is not int:
            trace.fail("some of the rows of a group by their places")
        size = column._length()
        if column._order is None:
            if at not in (0, -1):
                least = at + 1 if at >= 0 else -at
                trace.trouble(size._expr < lit(least))
            return column._picked(trace.place(column._where, at), size)
        by, ascending = column._order
        if at not in (0, -1):
            trace.fail("a place among sorted rows that is not an end")
        # missing values are sorted to the end, and equal ones stay in order
        there = by.is_not_null() if column._where is None else column._where
        missing = trace.reduce(by, "count", "i")._expr
        if column._where is not None:
            missing = trace.reduce(there & by.is_not_null(), "sum", "i")._expr
        if UNRUN.get():
            trace.fail("an end of sorted rows, which may be a missing value")
        trace.trouble(missing != size._expr)
        first = at == 0
        largest = trace.largest(
            by, column._where, "min" if first == ascending else "max"
        )
        return column._picked(trace.place(largest, at), size)


class Place(Stand):
    """The label of a row: what ``idxmax`` gives."""

    def __init__(self, column: Column, here: Expr, some: Value) -> None:
        self._trace = column._trace
        self._where = column._where
        self._here = here
        self._some = some

    def of(self, column: Column) -> Value:
        if column._where is not self._where:
            self._trace.fail("a row of other rows of a group")
        return column._picked(self._here, self._some)


class Commonest(Stand):
    """``mode`` or ``value_counts`` of a column, for the first of them."""

    def __init__(self, column: Column, *, counts: bool) -> None:
        self._trace = column._trace
        self._column = column
        self._counts = counts
        if column._kind not in "ifsM":
            self._trace.fail("counts of values of this type")

    def _first(self) -> Value:
        """The value that is there most often."""
        trace, column = self._trace, self._column
        _, here = trace.commonest(column._expr, column._where)
        if self._counts:  # equal counts stay in order of appearance
            here = trace.place(here, 0)
        return column._picked(here, column._reduce("count"))

    def idxmax(self) -> Value:
        if not self._counts:
            self._trace.fail("the place of the most common value")
        return self._first()

    @property
    def index(self) -> First:
        if not self._counts:
            self._trace.fail("the place of the most common value")
        return First(self._trace, self._first)

    @property
    def iloc(self) -> First:
        if self._counts:
            return First(self._trace, self.max)
        return First(self._trace, self._first)

    def max(self) -> Value:
        if not self._counts:
            self._trace.fail("the largest of the most common values")
        column = self._column
        self._trace.trouble(column._reduce("count")._expr == lit(0))
        count, _ = self._trace.commonest(column._expr, column._where)
        return self._trace.reduce(count, "max", "i")

    def __getitem__(self, at: object) -> Value:  # type: ignore[override]
        if self._counts or type(at) is not int or at != 0:
            self._trace.fail("other values than the most common one")
        return self._first()


class First(Stand):
    """Something that has a plan for its first item alone."""

    def __init__(self, trace: Trace, make: Callable[[], Value]) -> None:
        self._trace = trace
        self._make = make

    def __getitem__(self, at: object) -> Value:  # type: ignore[override]
        if type(at) is not int or at != 0:
            self._trace.fail("other values than the most common one")
        return self._make()


class Rolling(Stand):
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
            if column._where is not None or column._order is not None:
                self._trace.fail("windows of some of the rows of a group")
            try:
                ddof = ddof_of(name, args, kwargs)
                out = self._trace.within(
                    column._series, "rolling", self._window, name, ddof
                )
            except REFUSALS as err:
                self._trace.fail(reason(err))
            return column._new(out)

        return rolled


class Frame(Stand):
    """The rows of a group, as ``DataFrameGroupBy.apply`` hands them over."""

    _like: type | None = DataFrame

    def __init__(self, trace: Trace, columns: Mapping[Hashable, Column]) -> None:
        self._trace = trace
        self._columns = columns

    def _of(self, change: Callable[[Column], Column]) -> Frame:
        return Frame(self._trace, {k: change(c) for k, c in self._columns.items()})

    def _length(self) -> Value:
        for column in self._columns.values():
            return column._length()
        return self._trace.size()

    def __getitem__(self, key: Any) -> Any:  # type: ignore[override]
        if type(key) is Column:
            for column in self._columns.values():
                column._beside(key)
            test = key._test()
            where = test if key._where is None else key._where & test

            def kept(column: Column) -> Column:
                out = column._new(column._series)
                out._where = where  # one for all, which tells them apart
                return out

            return self._of(kept)
        if type(key) is list and all(
            isinstance(name, (str, int)) and name in self._columns for name in key
        ):
            return Frame(self._trace, {name: self._columns[name] for name in key})
        if not isinstance(key, (str, int)) or key not in self._columns:
            self._trace.fail("some of the columns of a group")
        return self._columns[key]

    @property
    def loc(self) -> Located:
        return Located(self)

    @property
    def shape(self) -> tuple[Value, int]:
        return self._length(), len(self._columns)

    @property
    def empty(self) -> Value:
        if not self._columns:
            self._trace.fail("whether a group without columns is empty")
        return self._length() == 0

    def sort_values(self, by: Any, *, ascending: Any = True) -> Frame:
        by = by[0] if type(by) is list and len(by) == 1 else by
        if not isinstance(by, (str, int)) or by not in self._columns:
            self._trace.fail("rows sorted by several columns")
        column = self._columns[by]
        if column._kind not in "ifMm" or type(ascending) is not bool:
            self._trace.fail("rows sorted by a column of this type")
        order = column._expr, ascending

        def ordered(column: Column) -> Column:
            out = column._new(column._series)
            out._order = order
            return out

        return self._of(ordered)

    def __getattr__(self, name: str) -> Any:
        if not name.startswith("_") and name in self._columns:
            if not hasattr(DataFrame, name):
                return self._columns[name]
        return super().__getattr__(name)


class Located(Stand):
    """``loc`` of the rows of a group."""

    def __init__(self, rows: Frame) -> None:
        self._trace = rows._trace
        self._rows = rows

    def __getitem__(self, key: Any) -> Any:  # type: ignore[override]
        if type(key) is Column:
            return self._rows[key]
        if type(key) is tuple and len(key) == 2:
            which, name = key
            if type(which) is slice and which == slice(None):
                return self._rows[name]
            if type(which) is Column:
                return self._rows[which][name]
            if type(which) is Place and type(name) in (str, int):
                return which.of(self._rows[name])
        self._trace.fail("rows of a group by their labels")


for _name in ARITHMETIC:
    setattr(Column, _name, operator_by(_name, "_apply"))
for _name in [*MIRRORED, *LOGICAL]:
    setattr(Column, _name, operator_by(_name, "_apply"))
