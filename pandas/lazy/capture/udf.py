"""
Functions given to a group-by, traced instead of called for each group.

``groupby(k)["v"].agg(lambda s: s.max() - s.min())`` calls the function with a
stand-in for "the rows of one group". Every reduction it makes becomes an
aggregate of the plan, and arithmetic on the results is computed after it::

    max(v) as out0, min(v) as out1  per group;  out0 - out1

A part of the rows (``g[g["w"] > 0]["v"]``) becomes a value that is missing, or
changes nothing, for the other rows. A branch on a value of the group is taken
both ways (see ``ways``).

Python cannot be asked what else the function did, so its code is read first
(see ``user_code``), and anything that would read the rows themselves
(iterating, an array) or that is not listed here marks the trace as failed. The
mark stays even if the function catches the error, and the real function then
runs in eager pandas. It also does where a group turns out to be one that the
plan has another answer for (``Trace.troubles``).
"""

from __future__ import annotations

import builtins
import functools
import operator
import sys
from typing import (
    TYPE_CHECKING,
    Any,
    NoReturn,
)

import numpy as np

from pandas import (
    DataFrame,
    NaT,
    Series,
    StringDtype,
    Timedelta,
    Timestamp,
)
from pandas.api.types import is_bool_dtype
from pandas.core import nanops
from pandas.lazy.capture.reductions import (
    has_window,
    reduce_by,
)
from pandas.lazy.capture.rows import (
    REFUSALS,
    Unsupported,
    key_of,
    reason,
)
from pandas.lazy.capture.user_code import usable
from pandas.lazy.capture.values import (
    dtype_of,
    is_whole,
    may_miss,
)
from pandas.lazy.capture.ways import (
    Branch,
    Ways,
    beyond,
    leaves,
    nearest,
)
from pandas.lazy.capture.windows import (
    ROLLED,
    Window,
    ddof_of,
)
from pandas.lazy.expr import (
    Expr,
    col,
    lit,
    when,
)
from pandas.lazy.expr_props import with_child_nodes
from pandas.lazy.ir import FieldRef

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Hashable,
        Mapping,
    )

    from pandas.lazy.capture.reductions import Reduction
    from pandas.lazy.capture.rows import Rows as PlanRows
    from pandas.lazy.capture.series import CaptureSeries
    from pandas.lazy.ir import IRNode

# methods of a group's column that give one value
_REDUCED = frozenset(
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
        *("ffill", "bfill"),
    }
)
# what eager's groupby takes for a function of a Series
CALLED: dict[object, str] = {
    np.sum: "sum",
    np.mean: "mean",
    np.max: "max",
    np.min: "min",
    **{getattr(Series, name): name for name in _REDUCED},
}
# NumPy's functions of a column that go by its method
_BY_METHOD: dict[object, str] = {
    np.sum: "sum",
    np.mean: "mean",
    np.max: "max",
    np.min: "min",
    np.std: "std",
    np.var: "var",
    np.prod: "prod",
    np.any: "any",
    np.all: "all",
}
_BINARY = {
    np.add: "__radd__",
    np.subtract: "__rsub__",
    np.multiply: "__rmul__",
    np.true_divide: "__rtruediv__",
}
# what a row that is left out counts as, to leave the aggregate as it is
_NEUTRAL = {"sum": 0, "prod": 1, "any": 0, "all": 1}
_TIME_PARTS = frozenset(
    {"year", "month", "day", "hour", "minute", "second", "quarter", "dayofweek"}
)
# aggregates that give a boolean for booleans
_KEEP_BOOLEANS = {"min", "max", "first", "last", "any", "all"}
_INT64 = np.dtype("int64")
_FLOAT64 = np.dtype("float64")
_TEXT = StringDtype(na_value=np.nan)
_LARGEST = {"min": np.iinfo("int64").max, "max": np.iinfo("int64").min}


def _kind_of(dtype: Any) -> str:
    """``i``, ``f``, ``b``, ``M``, ``m`` or ``s``; ``?`` for numbers of a storage
    with rules of its own, and ``x`` for its booleans, to do nothing with."""
    if dtype == _TEXT:
        return "s"
    if not isinstance(dtype, np.dtype) and is_bool_dtype(dtype):
        return "x"
    if not isinstance(dtype, np.dtype) or dtype == np.dtype("float32"):
        return "?"
    return dtype.kind if dtype.kind in "ifbMm" else "?"


class Trace(Ways):
    """The aggregates that one call of a group-by needs."""

    def __init__(
        self,
        rows: PlanRows,
        keys: list[str | Expr],
        within: Callable[..., CaptureSeries],
        tests: list[Expr],
        *,
        window: bool = False,
    ) -> None:
        super().__init__()
        self.rows = rows
        self.window = window  # whether the rows are the result (``transform``)
        self.within = within
        self.aggregates: list[tuple[Expr, Reduction]] = []
        self._keys = keys
        self._tests = tests  # what holds for a row that is in a group

    # --- what the aggregates are ---

    def reduce(self, expr: Expr, func: Reduction, kind: str) -> Value:
        try:
            reduce_by(self.rows, expr, func)  # raises if the engine cannot
        except REFUSALS as err:
            self.fail(reason(err))
        key = key_of(expr._ir)
        for i, (other, name) in enumerate(self.aggregates):
            if name == func and (
                other is expr or (key is not None and key_of(other._ir) == key)
            ):
                break
        else:
            i = len(self.aggregates)
            self.aggregates.append((expr, func))
        return Value(self, col(f"out{i}"), kind, python=func == "nunique")

    def size(self, where: Expr | None = None) -> Value:
        """How many rows a group has, of those for which ``where`` holds."""
        if where is None:
            out = self.reduce(lit(1), "count", "i")
        else:
            out = self.reduce(where, "sum", "i")
        out._python = True
        return out

    def by_name(self, column: CaptureSeries, func: str) -> Value:
        """The aggregate that eager calls ``func``."""
        if func == "size":
            return self.size()
        expr = column._plan()[1]
        kind = _kind_of(dtype_of(self.rows, expr).to_pandas_dtype())
        return self.reduce(expr, func, _reduced_kind(kind, func))

    def _over(self, expr: Expr, func: Reduction) -> Expr:
        if not has_window(func):
            self.fail("a function without a window form")
        out = reduce_by(self.rows, self._a_column(expr), func).over(self._keys)
        dtype = dtype_of(self.rows, out)
        if self._tests and is_whole(dtype):
            # integers all the same, though rows without a group have none
            out = out.fill_null(0).cast(dtype.to_pandas_dtype())
        return out

    def _a_column(self, expr: Expr) -> Expr:
        """``expr``; a constant as one for each row, as windows need columns."""
        if any(_field_names(expr._ir)):
            return expr
        key = self._keys[0]
        key = key if isinstance(key, Expr) else col(key)
        return key.is_null().cast(_INT64)

    def beside_rows(self, expr: Expr) -> Expr:
        """An expression over the aggregates, for every row of the groups."""

        def visit(node: IRNode) -> IRNode:
            if isinstance(node, FieldRef):
                at = int(node.name.removeprefix("out"))
                return self._over(*self.aggregates[at])._ir
            return with_child_nodes(node, visit)

        return Expr(visit(expr._ir))

    # --- places among the rows of a group ---

    def place(self, where: Expr | None, at: int) -> Expr:
        """Whether a row is number ``at`` of its group, from the end if negative,
        counting those for which ``where`` holds."""
        keys = self._keys
        if where is not None:
            keys = [*keys, self.rows.as_column("where", where)]
        one = self._a_column(lit(1))
        number = one.row_number().over(keys)
        if at < 0:
            here = number == one.count().over(keys) + lit(at + 1)
        else:
            here = number == lit(at + 1)
        return here if where is None else where & here

    def largest(self, value: Expr, where: Expr | None, func: str) -> Expr:
        """Whether a row has the largest or the smallest ``value``."""
        value = self.rows.as_column("ordered", value)
        kept = value if where is None else _missing_unless(where, value, self.rows)
        same = value == getattr(kept, func)().over(self._keys)
        return same if where is None else where & same

    def commonest(self, value: Expr, where: Expr | None) -> tuple[Expr, Expr]:
        """How often the value of a row occurs in its group, and whether no
        other one does more often."""
        value = self.rows.as_column("counted", value)
        there = value.is_not_null()
        where = there if where is None else where & there
        where = functools.reduce(operator.and_, self._tests, where)
        keys = [*self._keys, self.rows.as_column("where", where), value]
        times = when(where).then(self._a_column(lit(1)).count().over(keys))
        count = self.rows.as_column("times", times.otherwise(lit(0)).cast(_INT64))
        return count, where & (count == count.max().over(self._keys))

    # --- calling the function ---

    def run(self, func: Callable[..., object], group: _Stand) -> object:
        """What ``func`` returns for the stand-in ``group``: what it gives, or
        a ``Branch``."""
        name = CALLED.get(func) if _is_hashable(func) else None
        if name is not None:
            return self.grow(lambda: getattr(group, name)(), [])
        copied = usable(
            func,
            {
                "len": self._len,
                "float": self._float,
                "int": self._int,
                "isinstance": self._isinstance,
            },
        )
        return self.grow(lambda: copied(group), [])

    def _len(self, value: Any) -> Any:
        return value._length() if type(value) in _SIZED else len(value)

    def _float(self, value: Any = 0.0) -> Any:
        return value._as_float() if type(value) is Value else float(value)

    def _int(self, value: Any = 0) -> Any:
        return value._as_int() if type(value) is Value else int(value)

    def _isinstance(self, value: Any, kinds: Any) -> bool:
        def real(kind: Any) -> Any:
            if type(kind) is tuple:
                return tuple(map(real, kind))
            if getattr(kind, "__self__", None) is self:
                return getattr(builtins, kind.__name__.removeprefix("_"))
            return kind

        if issubclass(type(value), _Stand) and value._like is None:
            self.fail("the type of a value of a group")
        return isinstance(value, real(kinds))

    # --- what it gave ---

    def joined(self, tree: object) -> Expr:
        """The ways through a function as one expression over the aggregates."""
        given = leaves(tree)
        if not isinstance(tree, (Value, Branch)) or any(
            type(leaf) is Column for leaf in given
        ):
            raise Unsupported("a function that does not give a value per group")
        return self._join(tree, given, lambda expr: expr)

    def joined_beside_rows(self, tree: object) -> Expr:
        """The same for every row, where it may also be a column."""
        given = leaves(tree)
        if any(type(leaf) is Column and leaf._where is not None for leaf in given):
            raise Unsupported("some of the rows of a group, for every row")
        if not isinstance(tree, (Value, Column, Branch)):
            raise Unsupported("a function that does not give a value per row")
        return self._join(tree, given, self.beside_rows)

    def _join(
        self, tree: object, given: list[object], of_value: Callable[[Expr], Expr]
    ) -> Expr:
        def stored(leaf: Any) -> Expr:
            if type(leaf) is Value:
                return of_value(leaf._expr)
            if type(leaf) is Column:
                return leaf._expr
            raise Unsupported("a function that gives something else than a value")

        if len(given) == 1:
            return stored(tree)
        kinds = {
            "missing" if _is_missing(leaf) else Value.of(self, leaf)._kind
            for leaf in given
            if type(leaf) is not Column
        }
        for leaf in given:
            if type(leaf) is Column:
                dtype = dtype_of(self.rows, stored(leaf)).to_pandas_dtype()
                kinds.add(_kind_of(dtype))
        target: Any
        if kinds == {"b"}:
            target = np.dtype("bool")
        elif kinds == {"i"}:
            target = _INT64
        elif kinds <= {"i", "f", "missing"} and kinds != {"missing"}:
            target = _FLOAT64
        elif kinds <= {"s", "missing"} and "s" in kinds:
            target = _TEXT
        else:
            raise Unsupported("a function that gives values of two types")

        def build(tree: object) -> Expr:
            if isinstance(tree, Branch):
                chosen = when(of_value(tree.test)).then(build(tree.first))
                return chosen.otherwise(build(tree.second)).cast(target)
            if _is_missing(tree):
                return lit(np.nan) if target == _FLOAT64 else lit(None).cast(target)
            if type(tree) in (Value, Column):
                return stored(tree).cast(target)
            return Value.of(self, tree)._expr.cast(target)

        return build(tree)


def _field_names(node: IRNode) -> list[str]:
    names: list[str] = []

    def visit(node: IRNode) -> IRNode:
        if isinstance(node, FieldRef):
            names.append(node.name)
        return with_child_nodes(node, visit)

    visit(node)
    return names


def _is_missing(value: object) -> bool:
    return value is None or value is NaT or (type(value) is float and value != value)


def _missing_unless(where: Expr, expr: Expr, rows: PlanRows) -> Expr:
    """``expr``, missing for the other rows; integers as floats."""
    dtype = dtype_of(rows, expr).to_pandas_dtype()
    if getattr(dtype, "kind", "") in ("i", "f", "b"):
        value = expr.cast(_FLOAT64)
        return when(where).then(value).otherwise(lit(np.nan))
    return when(where).then(expr).otherwise(lit(None)).cast(dtype)


def _reduced_kind(kind: str, func: Reduction) -> str:
    """The kind of an aggregate of a column of ``kind``."""
    if func in ("count", "nunique"):
        return "i"
    if kind == "?" or (kind == "x" and func in _KEEP_BOOLEANS):
        return kind
    if kind == "x":
        return "?"
    if func in ("min", "max", "first", "last"):
        return kind
    if func in ("any", "all"):
        return "b"
    if func in ("sum", "prod"):
        return "i" if kind == "b" else kind
    return "f"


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


def _call(trace: Trace, series: CaptureSeries, name: str, *args: Any, **kw: Any) -> Any:
    """A method of a captured column, or a failed trace: never eager pandas."""
    method = getattr(type(series), name)
    try:
        return method.__wrapped__(series, *args, **kw)
    except REFUSALS as err:
        trace.fail(reason(err))


class Value(_Stand):
    """One value per group: an expression over the trace's aggregates.

    ``python``: whether it is Python's own int or float, which divides by zero
    in another way than NumPy's.
    """

    def __init__(
        self, trace: Trace, expr: Expr, kind: str, python: bool = False
    ) -> None:
        self._trace = trace
        self._expr = expr
        self._kind = kind
        self._python = python

    @classmethod
    def of(cls, trace: Trace, value: object) -> Value:
        """The other side of an operator."""
        if type(value) is Value:
            return value
        if isinstance(value, (np.datetime64, np.timedelta64)):
            value = (Timestamp if value.dtype.kind == "M" else Timedelta)(value)  # type: ignore[arg-type]
        python = not isinstance(value, np.generic)
        if isinstance(value, np.generic):
            value = value.item()
        if type(value) is int and abs(value) >= 2**63:
            trace.fail("an integer beyond 64 bits")
        if type(value) is Timestamp and value.tz is not None:
            trace.fail("a time zone")
        kinds = {int: "i", float: "f", bool: "b", str: "s"}
        kinds |= {Timestamp: "M", Timedelta: "m"}
        kind = kinds.get(type(value), "")
        if not kind or value is NaT:
            trace.fail("arithmetic with something that is not a plain number")
        return cls(trace, lit(value), kind, python)

    def _new(self, expr: Expr, kind: str, python: bool | None = None) -> Value:
        return Value(
            self._trace, expr, kind, self._python if python is None else python
        )

    def _numbers(self, kinds: str = "if") -> None:
        if self._kind not in kinds:
            self._trace.fail("a function of a value that is not a number")

    def beside_rows(self) -> Expr:
        """The value on every row of its group."""
        return self._trace.beside_rows(self._expr)

    # --- operators ---

    def _with(self, name: str, other: object) -> Any:
        trace = self._trace
        if type(other) is Column:
            if name not in _REFLECTED:
                trace.fail("a power of a column")
            return other._apply(_REFLECTED[name], self)
        if name == "__pow__":
            if type(other) not in (int, float) or (type(other) is int and other < 0):
                trace.fail("a power that is not a positive number")
            self._numbers("if?")
            kind = "f" if type(other) is float and self._kind == "i" else self._kind
            return self._new(self._expr ** lit(other), kind)
        value = Value.of(trace, other)
        if name in _SWAPPED:
            return value._with(_SWAPPED[name], self)
        kinds = self._kind + value._kind
        python = self._python and value._python
        kind = _result_kind(name, kinds)
        if not kind:
            trace.fail("arithmetic of values that are not numbers")
        if name in ("__truediv__", "__floordiv__", "__mod__") and value._kind in "if":
            zero = value._expr == lit(0)
            if python or name != "__truediv__":
                trace.trouble(zero)
            elif nanops._USE_BOTTLENECK:
                trace.trouble(zero)  # its aggregates are Python's own numbers
            elif value._python and self._kind == "f":
                # what an aggregate of nothing gives is Python's own NaN
                trace.trouble(zero & self._expr.is_null())
        left, right = (
            side._expr.cast(_INT64) if side._kind == "b" else side._expr
            for side in (self, value)
        )
        return self._new(getattr(left, name)(right), kind, python)

    def _compare(self, name: str, other: object) -> Any:
        if type(other) is Column:
            return other._apply(_MIRRORED[name], self)
        value = Value.of(self._trace, other)
        kinds = {self._kind, value._kind}
        if not kinds <= {"i", "f"} and (len(kinds) > 1 or not kinds <= {"M", "m"}):
            self._trace.fail("values of other types compared")
        out = getattr(self._expr, name)(value._expr)
        return self._new(out, "b", self._python and value._python)

    def _logical(self, name: str, other: object) -> Value:
        value = Value.of(self._trace, other)
        if self._kind != "b" or value._kind != "b":
            self._trace.fail("a logical operator of numbers")
        out = getattr(self._expr, name)(value._expr)
        return self._new(out, "b", self._python and value._python)

    def __bool__(self) -> bool:  # type: ignore[override]
        if self._kind == "b":
            return self._trace.decide(self._expr)
        self._numbers()
        return self._trace.decide(self._expr != lit(0))

    def __invert__(self) -> Value:  # type: ignore[override]
        if self._kind != "b" or self._python:
            self._trace.fail("~ of a number")
        return self._new(~self._expr, "b")

    def __neg__(self) -> Value:
        self._numbers("if?")
        return self._new(self._expr * lit(-1), self._kind)

    def __pos__(self) -> Value:
        self._numbers()
        return self

    def __abs__(self) -> Value:
        self._numbers()
        less = self._expr < lit(0)
        return self._new(when(less).then(-self._expr).otherwise(self._expr), self._kind)

    # --- functions ---

    def __round__(self, digits: Any = None) -> Value:  # type: ignore[override]
        self._numbers()
        if self._kind == "i" and (digits is None or type(digits) is int):
            if digits is not None and digits < 0:
                self._trace.fail("round to tens")
            return self
        if digits is None:
            return self._new(nearest(self._expr), "f")._as_int()
        if type(digits) is not int or not 0 <= digits <= 15 or self._python:
            self._trace.fail("round to that many digits")
        scaled = self._expr * lit(10.0**digits)
        self._trace.trouble(beyond(scaled, 2.0**50))
        # next to a half, the last bit of a sum decides, which is not the same
        half = abs(scaled - scaled // lit(1.0) - lit(0.5))
        self._trace.trouble(half <= abs(scaled) * lit(1e-14))
        return self._new(nearest(scaled) / lit(10.0**digits), "f")

    def round(self, decimals: int = 0) -> Value:
        return self.__round__(decimals)

    def _as_float(self) -> Value:
        self._numbers()
        return self._new(self._expr.cast(_FLOAT64), "f", python=True)

    def _as_int(self) -> Value:
        self._numbers("ifb")
        if self._kind != "f":
            return self._new(self._expr.cast(_INT64), "i", python=True)
        fits = (self._expr > lit(-(2.0**62))) & (self._expr < lit(2.0**62))
        self._trace.trouble(~fits)
        whole = when(fits).then(self._expr).otherwise(lit(0.0))
        return self._new(whole.cast(_INT64), "i", python=True)

    def item(self) -> Value:
        self._numbers("ifb")
        return self._new(self._expr, self._kind, python=True)

    def total_seconds(self) -> Value:
        self._numbers("m")
        seconds = self._expr / lit(Timedelta("1s"))
        self._trace.trouble(self._expr.is_null())
        return self._new(seconds, "f", python=True)

    def __getattr__(self, name: str) -> Any:
        if name == "days" and self._kind == "m":
            self._trace.trouble(self._expr.is_null())  # NaN, not a number of days
            days = self._expr // lit(Timedelta("1D"))
            return self._new(days.fill_null(0).cast(_INT64), "i", python=True)
        if name in _TIME_PARTS and self._kind == "M":
            self._trace.trouble(self._expr.is_null())
            part = getattr(self._expr.dt, name).fill_null(0).cast(_INT64)
            return self._new(part, "i", python=True)
        return super().__getattr__(name)

    def __array_ufunc__(self, ufunc: Any, method: str, *args: Any, **kw: Any) -> Any:
        if method == "__call__" and not kw:
            if ufunc in _BINARY and args[1] is self:
                return getattr(self, _BINARY[ufunc])(args[0])
            if ufunc is np.sqrt:
                self._numbers("if?")
                kind = "?" if self._kind == "?" else "f"
                return self._new(self._expr ** lit(0.5), kind, python=False)
            if ufunc is np.absolute:
                return abs(self)
            if ufunc is np.isnan and self._kind == "f":
                return self._new(self._expr.is_null(), "b", python=False)
        self._trace.fail("a NumPy function of a value of a group")

    def __array_function__(self, func: Any, types: Any, args: Any, kw: Any) -> Any:
        if func is np.round and args[0] is self and not kw:
            return self.__round__(*(args[1:] or (0,)))
        self._trace.fail("a NumPy function of a value of a group")


def _result_kind(name: str, kinds: str) -> str:
    """What arithmetic of two values gives; nothing if it has no plan."""
    if set(kinds) <= set("ifb?"):
        if kinds == "bb":
            return ""
        if "?" in kinds:
            return "?" if name in _PLAIN else ""
        return "f" if name == "__truediv__" or "f" in kinds else "i"
    return {
        ("__sub__", "MM"): "m",
        ("__sub__", "Mm"): "M",
        ("__add__", "Mm"): "M",
        ("__add__", "mM"): "M",
        ("__add__", "mm"): "m",
        ("__sub__", "mm"): "m",
        ("__truediv__", "mm"): "f",
    }.get((name, kinds), "")


class Column(_Stand):
    """A column of a group: the captured column of all rows.

    ``where``: which of them it still has. ``order``: a column that they were
    sorted by, and whether from the smallest.
    """

    _like: type | None = Series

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
        return _kind_of(self._series._dtype().to_pandas_dtype())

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
        if isinstance(value, _Stand):
            self._trace.fail("rows of a group as an argument")
        return value

    def _apply(self, name: str, other: object) -> Column:
        if not isinstance(other, _Stand):
            if type(other) in (str, Timestamp, Timedelta, bool):
                if type(other) is bool and name not in _LOGICAL:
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
            return trace.reduce(expr, func, _reduced_kind(kind, func))
        if kind in "?x":
            trace.fail("some of the rows of a column of this type")
        out = _reduced_kind(kind, func)
        if name == "count":
            there = where & expr.is_not_null() if self._may_miss() else where
            return trace.reduce(there, "sum", "i")
        if name in _NEUTRAL and kind in "ifb":
            other = lit(_NEUTRAL[str(name)])
            dtype = self._series._dtype().to_pandas_dtype()
            expr = when(where).then(expr).otherwise(other.cast(dtype)).cast(dtype)
            return trace.reduce(expr, func, out)
        if name in _LARGEST and kind == "i":
            kept = when(where).then(expr.cast(_INT64))
            found = trace.reduce(
                kept.otherwise(lit(_LARGEST[str(name)])).cast(_INT64), func, "i"
            )
            some = trace.size(where)._expr > lit(0)
            # eager gives floats once a group has no such row
            trace.trouble(some & beyond(found._expr.cast(_FLOAT64), 2.0**53))
            number = when(some).then(found._expr.cast(_FLOAT64))
            return Value(trace, number.otherwise(lit(np.nan)), "f")
        if name in _LARGEST and kind == "b":
            trace.fail("the largest of true and false")
        if name == "nunique" and kind == "i":
            large = beyond(expr.cast(_FLOAT64), 2.0**53)
            trace.trouble(trace.reduce(large, "any", "b")._expr)
        return trace.reduce(_missing_unless(where, expr, trace.rows), func, out)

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
            kept = when(here).then(self._expr.cast(_INT64))
            others = lit(_LARGEST["min"])
            return trace.reduce(kept.otherwise(others).cast(_INT64), "min", "i")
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
        exprs = [side._expr.cast(_FLOAT64) for side in (self, other)]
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
        return Value(trace, out.cast(_FLOAT64), "f")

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
            if ufunc in _BINARY and args[1] is self:
                return getattr(self, _BINARY[ufunc])(args[0])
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
        expr = when(full).then(value._expr.cast(_FLOAT64)).otherwise(lit(np.nan))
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
        if name in _REDUCED:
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
        if any(isinstance(arg, _Stand) for arg in (*args, *kwargs.values())):
            self._trace.fail("rows of a group as an argument")
        if self._where is not None or self._order is not None:
            self._trace.fail(f"{name} of some of the rows of a group")
        try:
            return self._new(self._trace.within(self._series, name, *args, **kwargs))
        except REFUSALS as err:
            self._trace.fail(reason(err))


class Places(_Stand):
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
        trace.trouble(missing != size._expr)
        first = at == 0
        largest = trace.largest(
            by, column._where, "min" if first == ascending else "max"
        )
        return column._picked(trace.place(largest, at), size)


class Place(_Stand):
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


class Commonest(_Stand):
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


class First(_Stand):
    """Something that has a plan for its first item alone."""

    def __init__(self, trace: Trace, make: Callable[[], Value]) -> None:
        self._trace = trace
        self._make = make

    def __getitem__(self, at: object) -> Value:  # type: ignore[override]
        if type(at) is not int or at != 0:
            self._trace.fail("other values than the most common one")
        return self._make()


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


class Rows(_Stand):
    """The rows of a group, as ``DataFrameGroupBy.apply`` hands them over."""

    _like: type | None = DataFrame

    def __init__(self, trace: Trace, columns: Mapping[Hashable, Column]) -> None:
        self._trace = trace
        self._columns = columns

    def _of(self, change: Callable[[Column], Column]) -> Rows:
        return Rows(self._trace, {k: change(c) for k, c in self._columns.items()})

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
            return Rows(self._trace, {name: self._columns[name] for name in key})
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

    def sort_values(self, by: Any, *, ascending: Any = True) -> Rows:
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


class Located(_Stand):
    """``loc`` of the rows of a group."""

    def __init__(self, rows: Rows) -> None:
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


_SIZED = (Column, Rows)
_REFLECTED = {
    "__add__": "__radd__",
    "__sub__": "__rsub__",
    "__mul__": "__rmul__",
    "__truediv__": "__rtruediv__",
}
_SWAPPED = {other: name for name, other in _REFLECTED.items()}
_PLAIN = {*_REFLECTED}
_REFLECTED |= _SWAPPED
_WHOLE = ["__floordiv__", "__mod__"]
_MIRRORED = {
    "__eq__": "__eq__",
    "__ne__": "__ne__",
    "__lt__": "__gt__",
    "__gt__": "__lt__",
    "__le__": "__ge__",
    "__ge__": "__le__",
}
_LOGICAL = ["__and__", "__or__"]


def _operator(name: str, apply: str) -> Any:
    def method(self: Any, other: object) -> Any:
        return getattr(self, apply)(name, other)

    method.__name__ = name
    return method


for _name in [*_REFLECTED, *_WHOLE, "__pow__"]:
    setattr(Value, _name, _operator(_name, "_with"))
for _name in _MIRRORED:
    setattr(Value, _name, _operator(_name, "_compare"))
for _name in _LOGICAL:
    setattr(Value, _name, _operator(_name, "_logical"))
for _name in [*_REFLECTED, "__pow__", *_MIRRORED, *_LOGICAL]:
    setattr(Column, _name, _operator(_name, "_apply"))
