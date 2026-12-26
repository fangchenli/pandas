"""One value of a group, for functions that a group-by is given (see ``udf``)."""

from __future__ import annotations

import sys
from typing import (
    TYPE_CHECKING,
    Any,
    NoReturn,
)

import numpy as np

from pandas import (
    NaT,
    StringDtype,
    Timedelta,
    Timestamp,
)
from pandas.api.types import is_bool_dtype
from pandas.core import nanops
from pandas.lazy.capture.unrun import (
    UNRUN,
    Unknown,
)
from pandas.lazy.capture.ways import (
    beyond,
    nearest,
)
from pandas.lazy.expr import (
    Expr,
    lit,
    when,
)

if TYPE_CHECKING:
    from pandas.lazy.capture.reductions import Reduction
    from pandas.lazy.capture.udf import Trace


BINARY = {
    np.add: "__radd__",
    np.subtract: "__rsub__",
    np.multiply: "__rmul__",
    np.true_divide: "__rtruediv__",
}
_TIME_PARTS = frozenset(
    {"year", "month", "day", "hour", "minute", "second", "quarter", "dayofweek"}
)
# aggregates that give a boolean for booleans
_KEEP_BOOLEANS = {"min", "max", "first", "last", "any", "all"}
INT64 = np.dtype("int64")
FLOAT64 = np.dtype("float64")
TEXT = StringDtype(na_value=np.nan)

REFLECTED = {
    "__add__": "__radd__",
    "__sub__": "__rsub__",
    "__mul__": "__rmul__",
    "__truediv__": "__rtruediv__",
}
_SWAPPED = {other: name for name, other in REFLECTED.items()}
ARITHMETIC = [*REFLECTED, *_SWAPPED, "__pow__"]
MIRRORED = {
    "__eq__": "__eq__",
    "__ne__": "__ne__",
    "__lt__": "__gt__",
    "__gt__": "__lt__",
    "__le__": "__ge__",
    "__ge__": "__le__",
}
LOGICAL = ["__and__", "__or__"]


def kind_of(dtype: Any) -> str:
    """``i``, ``f``, ``b``, ``M``, ``m`` or ``s``; ``?`` for numbers of a storage
    with rules of its own, and ``x`` for its booleans, to do nothing with."""
    if dtype == TEXT:
        return "s"
    if not isinstance(dtype, np.dtype) and is_bool_dtype(dtype):
        return "x"
    if not isinstance(dtype, np.dtype) or dtype == np.dtype("float32"):
        return "?"
    return dtype.kind if dtype.kind in "ifbMm" else "?"


def is_missing_value(value: object) -> bool:
    return value is None or value is NaT or (type(value) is float and value != value)


def reduced_kind(kind: str, func: Reduction) -> str:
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


class Stand:
    """What a value, a column and the rows of a group have in common."""

    _trace: Trace
    _like: type | None = None  # what ``isinstance`` takes it for
    _of_rows = False  # whether it has a value for each row
    takes_totals = True  # whether its operators take an ``Unknown``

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


def _result_kind(name: str, kinds: str) -> str:
    """What arithmetic of two values gives; nothing if it has no plan."""
    if set(kinds) <= set("ifb?"):
        if kinds == "bb":
            return ""
        if "?" in kinds:
            return "?" if name in REFLECTED else ""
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


class Value(Stand):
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
        if isinstance(value, Unknown):
            kind = kind_of(value.dtype.to_pandas_dtype())
            # (a time is pandas' own object, any other total one of NumPy)
            return cls(trace, value.expr, kind, kind in "Mm")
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
        if isinstance(other, Stand) and other._of_rows:
            swapped = {**REFLECTED, **_SWAPPED}
            if name not in swapped:
                trace.fail("a power of a column")
            return other._apply(swapped[name], self)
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
            side._expr.cast(INT64) if side._kind == "b" else side._expr
            for side in (self, value)
        )
        return self._new(getattr(left, name)(right), kind, python)

    def _compare(self, name: str, other: object) -> Any:
        if isinstance(other, Stand) and other._of_rows:
            return other._apply(MIRRORED[name], self)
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
        self._trace.last_digits(beyond(scaled, 2.0**50))
        # next to a half, the last bit of a sum decides, which is not the same
        half = abs(scaled - scaled // lit(1.0) - lit(0.5))
        self._trace.last_digits(half <= abs(scaled) * lit(1e-14))
        return self._new(nearest(scaled) / lit(10.0**digits), "f")

    def round(self, decimals: int = 0) -> Value:
        return self.__round__(decimals)

    def _as_float(self) -> Value:
        self._numbers()
        return self._new(self._expr.cast(FLOAT64), "f", python=True)

    def _as_int(self) -> Value:
        self._numbers("ifb")
        if self._kind != "f":
            return self._new(self._expr.cast(INT64), "i", python=True)
        fits = (self._expr > lit(-(2.0**62))) & (self._expr < lit(2.0**62))
        self._trace.trouble(~fits)
        whole = when(fits).then(self._expr).otherwise(lit(0.0))
        return self._new(whole.cast(INT64), "i", python=True)

    def item(self) -> Value:
        self._numbers("ifb")
        return self._new(self._expr, self._kind, python=True)

    def total_seconds(self) -> Value:
        self._numbers("m")
        seconds = self._expr / lit(Timedelta("1s"))
        if not UNRUN.get():
            self._trace.trouble(self._expr.is_null())
        return self._new(seconds, "f", python=True)

    def _whole(self, part: Expr) -> Value:
        """A number of days, months and so on; of a missing time it is NaN."""
        if not UNRUN.get():
            self._trace.trouble(self._expr.is_null())
            part = part.fill_null(0)
        return self._new(part.cast(INT64), "i", python=True)

    def __getattr__(self, name: str) -> Any:
        if name == "days" and self._kind == "m":
            return self._whole(self._expr // lit(Timedelta("1D")))
        if name in _TIME_PARTS and self._kind == "M":
            return self._whole(getattr(self._expr.dt, name))
        return super().__getattr__(name)

    def __array_ufunc__(self, ufunc: Any, method: str, *args: Any, **kw: Any) -> Any:
        if method == "__call__" and not kw:
            if ufunc in BINARY and args[1] is self:
                return getattr(self, BINARY[ufunc])(args[0])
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


def operator_by(name: str, apply: str) -> Any:
    """An operator that calls the method ``apply`` with its name."""

    def method(self: Any, other: object) -> Any:
        return getattr(self, apply)(name, other)

    method.__name__ = name
    return method


for _name in [*ARITHMETIC, "__floordiv__", "__mod__"]:
    setattr(Value, _name, operator_by(_name, "_with"))
for _name in MIRRORED:
    setattr(Value, _name, operator_by(_name, "_compare"))
for _name in LOGICAL:
    setattr(Value, _name, operator_by(_name, "_logical"))
