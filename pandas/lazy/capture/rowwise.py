"""
Functions given to ``Series.map`` or ``DataFrame.apply(axis=1)``, as one column.

Eager pandas calls such a function once for each row. Here it is called with
stand-ins for the values of a row, once for each way through its branches::

    def grade(x):
        if x > 90:
            return "a"
        return "b" if x > 50 else "c"

    x > 90 -> "a";   not x > 90, x > 50 -> "b";   neither -> "c"
    when(x > 90).then("a").otherwise(when(x > 50).then("b").otherwise("c"))

Two things keep this honest. The code of the function is read first: it may
only use names, methods and values known to be free of side effects and of
state, since it does not run once per row any more. And an error is a branch
too: a division raises ZeroDivisionError on the way where the divisor is zero,
which the function may catch. The rows on a way that ends in an error, and the
ones a column has another value for (an integer beyond 64 bits), are looked for
at once, and if there is one the real function runs in eager pandas.
"""

from __future__ import annotations

import builtins
import dis
import functools
import math
import operator
import types
from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
    NoReturn,
)

import numpy as np

import pandas as pd
from pandas import (
    Series,
    StringDtype,
    Timedelta,
    Timestamp,
)
from pandas.lazy.capture.rows import (
    Unsupported,
    key_of,
)
from pandas.lazy.expr import (
    lit,
    when,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Hashable,
        Mapping,
    )

    from pandas.lazy.expr import Expr

_ERROR = object()  # what a way through a function gives that raises
_MAX_WAYS = 64
# entries of a dict or a set outside of the function that are compared one by one
_MAX_LISTED = 32
_INT64 = np.dtype("int64")
_FLOAT64 = np.dtype("float64")
_TEXT = StringDtype(na_value=np.nan)

# text for which Python and Arrow agree on letters and spaces
_OTHER_TEXT = r"[^\x20-\x7E\t\n\r]"

_BUILTINS = {
    *("abs", "all", "any", "bool", "dict", "enumerate", "float", "int"),
    *("isinstance", "len", "list", "max", "min", "range", "reversed", "round"),
    *("set", "sorted", "str", "sum", "tuple", "zip"),
    *("Exception", "ValueError", "TypeError", "KeyError", "ZeroDivisionError"),
    *("AttributeError", "IndexError"),
}
_TEXT_METHODS = {
    *("lower", "upper", "strip", "lstrip", "rstrip", "title", "capitalize"),
    *("startswith", "endswith", "replace"),
}
_TIME_PARTS = {
    *("year", "month", "day", "hour", "minute", "second", "quarter"),
    *("dayofweek", "day_of_week", "dayofyear", "day_of_year"),
}
_TIME_NAMES = {"day_of_week": "dayofweek", "day_of_year": "dayofyear"}
_MODULE_NAMES = {
    *("isna", "isnull", "notna", "notnull", "isnan", "sqrt", "abs"),
    *("nan", "inf", "pi", "e", "Timestamp", "Timedelta"),
}
_ATTRIBUTES = {
    *_TEXT_METHODS,
    *_TIME_PARTS,
    *_MODULE_NAMES,
    *("weekday", "get", "items", "keys", "values"),
}
_REFUSED = {
    *("STORE_GLOBAL", "STORE_ATTR", "STORE_SUBSCR", "STORE_SLICE", "STORE_NAME"),
    *("DELETE_GLOBAL", "DELETE_ATTR", "DELETE_SUBSCR", "DELETE_NAME"),
    *("IMPORT_NAME", "IMPORT_FROM", "LOAD_BUILD_CLASS", "GET_AWAITABLE"),
    # another object stands for the value, so only ``is None`` has an answer
    "IS_OP",
}


def _is_constant(value: object) -> bool:
    if value is None or isinstance(
        value, (bool, int, float, str, np.number, np.bool_, Timestamp, Timedelta)
    ):
        return True
    if type(value) in (tuple, list, set, frozenset):
        return all(_is_constant(item) for item in value)  # type: ignore[attr-defined]
    if type(value) is dict:
        return all(map(_is_constant, value)) and all(map(_is_constant, value.values()))
    return False


class _Branch(NamedTuple):
    """What a function gives where ``test`` holds, and where not.

    Each side is a value for the rows, or another branch.
    """

    test: Expr
    first: object
    second: object


class _Module:
    """What a function may use of pandas, NumPy or ``math``."""

    def __init__(self, trace: _Trace, name: str) -> None:
        self._trace = trace
        self._name = name

    def __getattr__(self, name: str) -> Any:
        trace = self._trace
        if name in ("nan", "inf", "pi", "e") and self._name != "pandas":
            return getattr(math, name)
        if self._name == "pandas":
            if name in ("isna", "isnull"):
                return trace.is_missing
            if name in ("notna", "notnull"):
                return trace.is_there
            if name in ("Timestamp", "Timedelta"):
                return functools.partial(trace.constant, getattr(pd, name))
        elif name == "isnan":
            return trace.is_nan
        elif name == "sqrt":
            return functools.partial(trace.root, checked=self._name == "math")
        elif name == "abs" and self._name == "numpy":
            return abs
        return trace.fail(f"{self._name}.{name} in a function of a row")


def _module_name(value: object) -> str | None:
    """Of pandas, NumPy or ``math``, or of the captured pandas."""
    module = value
    if not isinstance(module, types.ModuleType):
        module = getattr(value, "_module", None)
    name = module.__name__ if isinstance(module, types.ModuleType) else None
    return name if name in ("pandas", "numpy", "math") else None


class _Trace:
    """One way through a function at a time, and the ways not yet taken."""

    def __init__(self, columns: Mapping[Hashable, Cell]) -> None:
        self._columns = columns
        self.failed: str | None = None
        self._runs = 0
        self._ahead: list[bool] = []  # the way to take, as far as it is known
        self._taken: list[tuple[Expr, bool]] = []
        self.troubles: list[Expr] = []  # true for a row the plan cannot answer for

    def fail(self, why: str) -> NoReturn:
        self.failed = self.failed or why
        raise Unsupported(why)

    # --- what the function may call ---

    def constant(self, make: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        if not _is_constant(args) or not _is_constant(kwargs):
            self.fail(f"{make.__name__} of a value of a row")
        return make(*args, **kwargs)

    def is_missing(self, value: Any) -> Any:
        if type(value) is not Cell:
            return self.constant(pd.isna, value)
        return value.new(value.expr.is_null(), "b")

    def is_there(self, value: Any) -> Any:
        if type(value) is not Cell:
            return self.constant(pd.notna, value)
        return value.new(value.expr.is_not_null(), "b")

    def is_nan(self, value: Any) -> Any:
        if type(value) is not Cell:
            return self.constant(np.isnan, value)
        if value.kind not in "if":
            self.fail("isnan of a value that is not a number")
        return self.is_missing(value)

    def root(self, value: Any, *, checked: bool) -> Any:
        if type(value) is not Cell:
            return self.constant(math.sqrt if checked else np.sqrt, value)
        if value.kind not in "if":
            self.fail("the root of a value that is not a number")
        number = value.expr.cast(_FLOAT64)
        if checked:
            self.error_if(number < lit(0.0), ValueError)
        return value.new(number ** lit(0.5), "f", python=value.python and checked)

    def _len(self, value: Any) -> Any:
        if type(value) is not Cell:
            return len(value)
        length = value.text(TypeError).expr.str.len()
        return value.new(length.fill_null(0).cast(_INT64), "i", python=True)

    def _float(self, value: Any = 0.0) -> Any:
        if type(value) is not Cell:
            return self.constant(float, value)
        if value.kind not in "ifb":
            self.fail("float of a value that is not a number")
        return value.new(value.expr.cast(_FLOAT64), "f", python=True)

    def _int(self, value: Any = 0) -> Any:
        if type(value) is not Cell:
            return self.constant(int, value)
        if value.kind not in "ifb":
            self.fail("int of a value that is not a number")
        if value.kind == "f":
            self.error_if(value.expr.is_null(), ValueError)
            fits = (value.expr > lit(-(2.0**62))) & (value.expr < lit(2.0**62))
            self.trouble(~fits)
            whole = when(fits).then(value.expr).otherwise(lit(0.0))
            return value.new(whole.cast(_INT64), "i", python=True)
        return value.new(value.expr.cast(_INT64), "i", python=True)

    def _str(self, value: Any = "") -> Any:
        if type(value) is not Cell:
            return self.constant(str, value)
        if value.kind != "s":
            self.fail("str of a value that is not text")
        return "nan" if self.decide(value.expr.is_null()) else value

    def _isinstance(self, value: Any, kinds: Any) -> bool:
        given = {
            name: getattr(builtins, name.removeprefix("_"))
            for name in ("_float", "_int", "_str")
        }

        def real(kind: Any) -> Any:
            if type(kind) is tuple:
                return tuple(map(real, kind))
            if isinstance(kind, types.MethodType) and kind.__self__ is self:
                return given.get(kind.__name__, kind)
            return kind

        if type(value) is Row:
            self.fail("the type of a row")
        if type(value) is not Cell:
            return isinstance(value, real(kinds))
        if value.kind == "M" or (value.kind == "s" and self.decide(value.missing())):
            if value.kind == "M":
                self.fail("the type of a time")
            return isinstance(math.nan, real(kinds))
        like = {"i": np.int64(0), "f": np.float64(0), "b": np.bool_(0), "s": ""}
        example: Any = like[value.kind]
        if value.python and value.kind != "s":
            example = example.item()
        return isinstance(example, real(kinds))

    def _round(self, value: Any, digits: Any = None) -> Any:
        if type(value) is not Cell:
            return self.constant(round, value, digits)
        if value.kind == "i" and digits is None:
            return value
        if value.kind != "f" or not (digits is None or type(digits) is int):
            self.fail("round of a value that is not a number")
        if digits is None:
            return self._int(value.new(_nearest(value.expr), "f"))
        if not 0 <= digits <= 15:
            self.fail("round to that many digits")
        scale = lit(10.0**digits)
        scaled = value.expr * scale
        self.trouble(_beyond(scaled, 2.0**50))
        if value.python and digits:
            # NumPy rounds the product, Python the number itself: they differ
            # only for a product next to a half
            past = scaled - scaled // lit(1.0) - lit(0.5)
            error = when(scaled < lit(0.0)).then(-scaled).otherwise(scaled)
            error = error * lit(1e-15)
            self.trouble((past <= error) & (past >= -error))
        return value.new(_nearest(scaled) / scale, "f")

    # --- reading the code ---

    def usable(self, func: Any) -> Any:
        """``func`` with the names it uses replaced by ones for stand-ins."""
        if isinstance(func, (types.FunctionType, types.MethodType)):
            return self._rebuilt(func, set())
        for name in ("len", "float", "int", "str", "abs", "bool", "round"):
            if func is getattr(builtins, name):
                return getattr(self, f"_{name}", func)
        for name in _TEXT_METHODS:
            if func is getattr(str, name):

                def call(value: Any, name: str = name) -> Any:
                    if type(value) is not Cell or value.kind != "s":
                        self.fail("a method of text of another value")
                    return getattr(value, name)()

                return call
        raise Unsupported("a function that is not written in Python")

    def _rebuilt(self, func: Any, inside: set[Any]) -> Any:
        if not isinstance(func, types.FunctionType) or func in inside:
            raise Unsupported("a function that calls itself, or a method")
        cells = func.__closure__ or ()
        names: dict[str, Any] = {}
        code = _listed_sets(func.__code__)
        self._read(code, func.__globals__, names, {*inside, func})
        given = (*(func.__defaults__ or ()), *(func.__kwdefaults__ or {}).values())
        if not all(_is_constant(value) for value in given):
            raise Unsupported("a function with a default that may change")
        closure = []
        for cell in cells:
            try:
                value = cell.cell_contents
            except ValueError as err:
                raise Unsupported("a function that uses a name set later") from err
            closure.append(types.CellType(self._allowed(value, {*inside, func})))
        out = types.FunctionType(
            code, names, func.__name__, func.__defaults__, tuple(closure)
        )
        out.__kwdefaults__ = func.__kwdefaults__
        return out

    def _allowed(self, value: Any, inside: set[Any]) -> Any:
        """A value from outside of the function, as the function may use it."""
        if type(value) in (dict, set, frozenset) and _is_constant(value):
            return _Table(self, value)
        if _is_constant(value):
            return value
        name = _module_name(value)
        if name is not None:
            return _Module(self, name)
        return self._rebuilt(value, inside)

    def _read(
        self,
        code: types.CodeType,
        outside: dict[str, Any],
        names: dict[str, Any],
        inside: set[Any],
    ) -> None:
        names.setdefault("__builtins__", {})
        for step in dis.get_instructions(code):
            name = step.argval
            if step.opname in _REFUSED or (
                step.opname in ("STORE_DEREF", "DELETE_DEREF")
                and name in code.co_freevars
            ):
                raise Unsupported("a function that may change something")
            if step.opname in ("LOAD_ATTR", "LOAD_METHOD"):
                if name not in _ATTRIBUTES and name not in self._columns:
                    raise Unsupported(f"{name} in a function of a row")
            elif step.opname in ("LOAD_GLOBAL", "LOAD_NAME") and name not in names:
                if name in outside:
                    names[name] = self._allowed(outside[name], inside)
                elif name in _BUILTINS:
                    names[name] = getattr(self, f"_{name}", getattr(builtins, name))
                else:
                    raise Unsupported(f"{name} in a function of a row")
        for part in code.co_consts:
            if isinstance(part, types.CodeType):
                self._read(part, outside, names, inside)

    # --- the ways through ---

    def decide(self, test: Expr) -> bool:
        key = key_of(test._ir)
        for other, answer in self._taken:
            if other is test or (key is not None and key_of(other._ir) == key):
                return answer
        at = len(self._taken)
        if at >= _MAX_WAYS:
            self.fail("a function with too many branches")
        answer = self._ahead[at] if at < len(self._ahead) else True
        self._taken.append((test, answer))
        return answer

    def error_if(self, test: Expr, error: type[Exception]) -> None:
        """What Python does with a row for which ``test`` holds."""
        if self.decide(test):
            raise error("a value of a row")

    def trouble(self, test: Expr | None = None) -> None:
        """Rows on this way for which ``test`` holds are for eager pandas."""
        if test is not None and len(self._taken) < len(self._ahead):
            return  # noted when this way was taken before
        for other, answer in reversed(self._taken):
            step = other if answer else ~other
            test = step if test is None else step & test
        if test is None:
            raise Unsupported("a function that raises an error")
        self.troubles.append(test)

    def grow(self, call: Callable[[], object], ahead: list[bool]) -> object:
        self._runs += 1
        if self._runs > _MAX_WAYS:
            raise Unsupported("a function with too many branches")
        self._ahead, self._taken = ahead, []
        try:
            out = call()
        except Exception:  # code of the caller, which may raise anything
            out = _ERROR
            if self.failed is None:
                self.trouble()
        if self.failed is not None:
            raise Unsupported(self.failed)
        taken = self._taken
        if len(taken) < len(ahead):
            raise Unsupported("a function that is not the same each time")
        for at in range(len(taken) - 1, len(ahead) - 1, -1):
            way = [answer for _, answer in taken[:at]]
            other = self.grow(call, [*way, False])
            if out is _ERROR or other is _ERROR:
                out = other if out is _ERROR else out
            else:
                out = _Branch(taken[at][0], out, other)
        return out


class _Table:
    """A dict or a set from outside of the function."""

    def __init__(self, trace: _Trace, given: Any) -> None:
        self._trace = trace
        self._given = given

    def _is_key(self, value: Any) -> bool:
        trace, given = self._trace, self._given
        if type(value) is not Cell:
            return trace.constant(given.__contains__, value)
        types = (str,) if value.kind == "s" else (int, float)
        if value.kind not in "sif" or not 0 < len(given) <= _MAX_LISTED:
            trace.fail("a value looked up in a large table")
        if not all(type(key) in types and key == key for key in given):
            trace.fail("a value looked up among ones of another type")
        same = [value.expr == lit(key) for key in given]
        return trace.decide(functools.reduce(operator.or_, same))

    __contains__ = _is_key

    def get(self, value: Any, default: Any = None) -> Any:
        return self[value] if self._is_key(value) else default

    def __getitem__(self, value: Any) -> Any:
        if not self._is_key(value):
            raise KeyError("a value of a row")
        if type(value) is not Cell:
            return self._given[value]
        items = [value._other(item) for item in self._given.values()]
        kind = items[0].kind
        if any(item.kind != kind or not item.python for item in items):
            self._trace.fail("a table of values of two types")
        chosen: Any = items[-1].expr
        for key, item in list(zip(self._given, items, strict=True))[-2::-1]:
            chosen = when(value.expr == lit(key)).then(item.expr).otherwise(chosen)
        dtype = {"b": np.dtype("bool"), "i": _INT64, "f": _FLOAT64, "s": _TEXT}
        if kind not in dtype:
            self._trace.fail("a table of times")
        return value.new(chosen.cast(dtype[kind]), kind, python=True)

    def _refused(self, *args: object) -> NoReturn:
        self._trace.fail("a dict or a set used in another way")

    __iter__ = __len__ = __bool__ = __eq__ = __hash__ = _refused
    __or__ = __and__ = __sub__ = __ror__ = __rand__ = __rsub__ = _refused
    items = keys = values = _refused


def _listed_sets(code: types.CodeType) -> types.CodeType:
    """``code`` with ``x in {1, 2}`` as ``x in (1, 2)``, which compares."""
    consts = tuple(
        tuple(part)
        if isinstance(part, frozenset)
        else _listed_sets(part)
        if isinstance(part, types.CodeType)
        else part
        for part in code.co_consts
    )
    return code.replace(co_consts=consts)


def _nearest(value: Expr) -> Expr:
    """The nearest whole number, the even one of two."""
    below = value // lit(1.0)
    past = value - below
    up = (past > lit(0.5)) | ((past == lit(0.5)) & (below % lit(2.0) == lit(1.0)))
    return when(up).then(below + lit(1.0)).otherwise(below)


def _refuse(self: Any, *args: object, **kwargs: object) -> NoReturn:
    trace: _Trace = self._trace
    trace.fail("a function that needs the values of a row themselves")


class _Stand:
    _trace: _Trace

    __iter__ = __float__ = __int__ = __index__ = __complex__ = _refuse
    __array__ = __array_ufunc__ = __setitem__ = __delitem__ = _refuse
    __repr__ = __str__ = __format__ = __round__ = __hash__ = _refuse
    __trunc__ = __floor__ = __ceil__ = __divmod__ = __rdivmod__ = _refuse
    __len__ = __contains__ = __getitem__ = _refuse


class Cell(_Stand):
    """One value of each row.

    ``python``: whether it is Python's own int or float, not NumPy's.
    """

    def __init__(self, trace: _Trace, expr: Expr, kind: str, python: bool) -> None:
        self._trace = trace
        self.expr = expr
        self.kind = kind
        self.python = python

    def new(self, expr: Expr, kind: str, python: bool | None = None) -> Cell:
        return Cell(self._trace, expr, kind, self.python if python is None else python)

    def missing(self) -> Expr:
        return self.expr.is_null()

    def text(
        self, error: type[Exception] = AttributeError, *, plain: bool = False
    ) -> Cell:
        """This, which must be text; a missing one is a float to Python."""
        if self.kind != "s":
            self._trace.fail("a method of text of another value")
        self._trace.error_if(self.missing(), error)
        if plain:
            self._trace.trouble(self.expr.str.contains(_OTHER_TEXT, regex=True))
        return self

    def __bool__(self) -> bool:
        if self.kind == "b":
            return self._trace.decide(self.expr)
        if self.kind in "if":
            return self._trace.decide(self.expr != lit(0))
        if self.kind == "s":
            return self._trace.decide(self.expr != lit(""))
        self._trace.fail("the truth of a time")

    def __contains__(self, part: object) -> bool:  # type: ignore[override]
        if type(part) is not str:
            self._trace.fail("whether text contains something else")
        found = self.text(TypeError).expr.str.contains(part, regex=False)
        return self._trace.decide(found)

    def __getitem__(self, key: object) -> Cell:  # type: ignore[override]
        text = self.text(TypeError).expr.str
        if type(key) is int:
            at = key if key >= 0 else -key - 1
            self._trace.error_if(text.len().fill_null(0) <= lit(at), IndexError)
            return self.new(text.slice(key, key + 1 if key != -1 else None), "s")
        if type(key) is not slice or key.step is not None:
            self._trace.fail("a part of a value")
        if not all(
            bound is None or type(bound) is int for bound in (key.start, key.stop)
        ):
            self._trace.fail("a part of text up to a value of the row")
        return self.new(text.slice(key.start, key.stop), "s")

    def __getattr__(self, name: str) -> Any:
        if name in _TEXT_METHODS and self.kind == "s":
            return functools.partial(self._text_method, name)
        if self.kind == "M" and name in {*_TIME_PARTS, "weekday"}:
            self._trace.trouble(self.expr.is_null())  # NaN, not a number of days
            part = getattr(self.expr.dt, _TIME_NAMES.get(name, name))
            out = self.new(part.fill_null(0).cast(_INT64), "i", python=True)
            return (lambda: out) if name == "weekday" else out
        if name.startswith("__"):
            raise AttributeError(name)
        self._trace.fail(f"{name} of a value of a row")

    def _text_method(self, name: str, *args: Any) -> Cell:
        if not all(type(arg) is str and arg for arg in args) or len(args) != (
            2 if name == "replace" else 1 if name in ("startswith", "endswith") else 0
        ):
            self._trace.fail(f"arguments of {name}")
        text = self.text(plain=not args).expr.str
        if name == "replace":
            return self.new(text.replace(*args, regex=False), "s")
        return self.new(getattr(text, name)(*args), "b" if args else "s")

    # --- operators ---

    def _other(self, other: object) -> Cell:
        """The other side of an operator."""
        if type(other) is Cell:
            return other
        trace = self._trace
        if type(other) in (bool, np.bool_):
            return Cell(trace, lit(other), "b", type(other) is bool)
        if isinstance(other, (int, np.integer)) and abs(int(other)) < 2**53:
            return Cell(trace, lit(int(other)), "i", type(other) is int)
        if isinstance(other, (float, np.float64)) and other == other:
            return Cell(trace, lit(float(other)), "f", type(other) is float)
        if type(other) is str:
            return Cell(trace, lit(other), "s", True)
        if type(other) is Timestamp and other.tz is None:
            return Cell(trace, lit(other), "M", True)
        trace.fail("an operator with something else than a number or text")

    def _compare(self, name: str, other: object) -> Cell:
        value = self._other(other)
        kinds = {self.kind, value.kind}
        if len(kinds) > 1 and kinds != {"i", "f"}:
            self._trace.fail("values of two types compared")
        if name not in ("__eq__", "__ne__"):
            if self.kind == "b":
                self._trace.fail("the order of true and false")
            if self.kind == "s":
                self.text(TypeError)
                value.text(TypeError)
        out = getattr(operator, name)(self.expr, value.expr)
        return self.new(out, "b", self.python and value.python)

    def _logical(self, name: str, other: object) -> Cell:
        value = self._other(other)
        if self.kind != "b" or value.kind != "b":
            self._trace.fail("a logical operator of numbers")
        out = getattr(operator, name)(self.expr, value.expr)
        return self.new(out, "b", self.python and value.python)

    def __invert__(self) -> Cell:
        if self.kind != "b" or self.python:
            self._trace.fail("~ of a number")
        return self.new(~self.expr, "b")

    def __neg__(self) -> Cell:
        if self.kind not in "if":
            self._trace.fail("- of a value that is not a number")
        return self.new(-self.expr, self.kind)

    def __pos__(self) -> Cell:
        if self.kind not in "if":
            self._trace.fail("+ of a value that is not a number")
        return self

    def __abs__(self) -> Cell:
        if self.kind not in "if":
            self._trace.fail("abs of a value that is not a number")
        negative = self.expr < lit(0)
        return self.new(when(negative).then(-self.expr).otherwise(self.expr), self.kind)

    def _arithmetic(self, name: str, other: object, *, swapped: bool = False) -> Cell:
        value = self._other(other)
        first, second = (value, self) if swapped else (self, value)
        trace = self._trace
        if name == "__add__" and first.kind == second.kind == "s":
            first.text(TypeError)
            second.text(TypeError)
            return self.new(first.expr + second.expr, "s")
        if first.kind not in "if" or second.kind not in "if":
            trace.fail("arithmetic of values that are not numbers")
        python = first.python and second.python
        kind = "f" if "f" in (first.kind, second.kind) else "i"
        op = getattr(operator, name)
        a, b = first.expr, second.expr
        if name == "__pow__":
            if type(other) is not int or other != 2 or swapped:
                trace.fail("a power other than the square")
            if kind == "f":  # Python raises an error for a result too large
                trace.trouble((a > lit(1e154)) | (a < lit(-1e154)))
            return self._checked(a * a, a, a, "__mul__", kind, python)
        if name in ("__truediv__", "__floordiv__", "__mod__"):
            if type(other) is not Cell and not swapped:
                if other == 0:
                    trace.fail("a division by zero")
            elif python:
                trace.error_if(b == lit(0), ZeroDivisionError)
            elif name != "__truediv__":
                trace.trouble(b == lit(0))
            if name != "__truediv__":
                # integers would become floats for rows on other ways
                one = lit(1.0 if second.kind == "f" else 1)
                b = when(b == lit(0)).then(one).otherwise(b)
            if name == "__truediv__" and kind == "i" and python:
                for side in (first, second):
                    trace.trouble(_beyond(side.expr.cast(_FLOAT64), 2.0**53))
            if name == "__truediv__":
                kind = "f"
            return self.new(op(a, b), kind, python)
        return self._checked(op(a, b), a, b, name, kind, python)

    def _checked(
        self, out: Expr, a: Expr, b: Expr, name: str, kind: str, python: bool
    ) -> Cell:
        """``out``, with integers that need more than 64 bits as trouble."""
        if kind == "i":
            size = getattr(operator, name)(a.cast(_FLOAT64), b.cast(_FLOAT64))
            self._trace.trouble(_beyond(size, 2.0**62))
        return self.new(out, kind, python)


def _beyond(value: Expr, bound: float) -> Expr:
    return (value >= lit(bound)) | (value <= lit(-bound))


def _operator(name: str, kind: str, **how: bool) -> Any:
    def method(self: Any, other: object) -> Any:
        return getattr(self, kind)(name, other, **how)

    return method


for _name in ("add", "sub", "mul", "truediv", "floordiv", "mod", "pow"):
    setattr(Cell, f"__{_name}__", _operator(f"__{_name}__", "_arithmetic"))
    _swapped = _operator(f"__{_name}__", "_arithmetic", swapped=True)
    setattr(Cell, f"__r{_name}__", _swapped)
for _name in ("eq", "ne", "lt", "le", "gt", "ge"):
    setattr(Cell, f"__{_name}__", _operator(f"__{_name}__", "_compare"))
for _name in ("and", "or"):
    setattr(Cell, f"__{_name}__", _operator(f"__{_name}__", "_logical"))
    setattr(Cell, f"__r{_name}__", _operator(f"__{_name}__", "_logical"))
Cell.__hash__ = _refuse  # type: ignore[assignment]


class Row(_Stand):
    """A row, as ``DataFrame.apply`` hands it over."""

    def __init__(self, trace: _Trace, columns: Mapping[Hashable, Cell]) -> None:
        self._trace = trace
        self._columns = columns

    def __getitem__(self, name: Any) -> Cell:  # type: ignore[override]
        if type(name) not in (str, int) or name not in self._columns:
            self._trace.fail("something else than a column of a row")
        if type(name) is int and not all(type(key) is int for key in self._columns):
            self._trace.fail("a column by its position")
        return self._columns[name]

    def __getattr__(self, name: str) -> Any:
        if name in self._columns and not hasattr(Series, name):
            return self._columns[name]
        if name.startswith("__"):
            raise AttributeError(name)
        self._trace.fail(f"{name} of a row")

    __bool__ = _refuse


def _cell(trace: _Trace, expr: Expr, dtype: Any, python: bool) -> Cell | None:
    """A column's value; None for a type whose values have no stand-in."""
    if dtype == _TEXT:
        return Cell(trace, expr, "s", True)
    if not isinstance(dtype, np.dtype) or dtype == np.dtype("uint64"):
        return None
    if dtype.kind == "M":
        return Cell(trace, expr, "M", True)
    if dtype.kind == "b":
        return Cell(trace, expr, "b", python)
    if dtype.kind in "iuf" and dtype.itemsize <= 8:
        kind, wide = ("f", _FLOAT64) if dtype.kind == "f" else ("i", _INT64)
        return Cell(trace, expr if dtype == wide else expr.cast(wide), kind, python)
    return None


def _leaves(tree: object) -> list[Any]:
    if isinstance(tree, _Branch):
        return [*_leaves(tree.first), *_leaves(tree.second)]
    return [tree]


def _joined(trace: _Trace, tree: object) -> Expr:
    """The ways through a function as one expression."""
    kinds: set[str] = set()
    for leaf in _leaves(tree):
        if type(leaf) is Cell:
            kinds.add(leaf.kind)
        elif leaf is None or (isinstance(leaf, float) and leaf != leaf):
            kinds.add("missing")
        elif type(leaf) in (bool, int, float, str, np.bool_, np.int64, np.float64):
            kinds.add(Cell._other(Cell(trace, lit(0), "i", True), leaf).kind)
        else:
            raise Unsupported("a function that gives something else than a value")
    dtype: Any
    if kinds == {"b"}:
        dtype = np.dtype("bool")
    elif kinds == {"i"}:
        dtype = _INT64
    elif kinds <= {"i", "f", "missing"} and kinds != {"missing"}:
        dtype = _FLOAT64
    elif kinds <= {"s", "missing"} and "s" in kinds:
        dtype = _TEXT
    elif kinds == {"M"} and type(tree) is Cell:
        return tree.expr
    else:
        raise Unsupported("a function that gives values of two types")

    def build(tree: object) -> Expr:
        if isinstance(tree, _Branch):
            first, second = build(tree.first), build(tree.second)
            chosen = when(tree.test).then(first).otherwise(second)
            return chosen.cast(dtype)
        if type(tree) is Cell:
            return tree.expr.cast(dtype)
        if tree is None or tree != tree:
            return lit(np.nan) if dtype == _FLOAT64 else lit(None).cast(dtype)
        return lit(float(tree)) if dtype == _FLOAT64 else lit(tree)  # type: ignore[arg-type]

    return build(tree)


def _run(
    trace: _Trace,
    func: Any,
    value: object,
    args: Any,
    kwargs: Any,
    *,
    skip: bool = False,
) -> tuple[Expr, Expr | None]:
    if not _is_constant(args) or not _is_constant(kwargs):
        raise Unsupported("arguments that may change")
    usable = trace.usable(func)
    if skip:
        usable = functools.partial(_unless_missing, trace, usable)
    tree = trace.grow(lambda: usable(value, *args, **kwargs), [])
    out = _joined(trace, tree)
    if not trace.troubles:
        return out, None
    return out, functools.reduce(operator.or_, trace.troubles)


def of_values(
    func: Any, expr: Expr, dtype: Any, *args: Any, skip: bool = False, **kwargs: Any
) -> tuple[Expr, Expr | None]:
    """
    ``func`` of each value of a column, and which rows it cannot be given for.

    ``skip``: missing values stay missing, and ``func`` does not see them.
    """
    trace = _Trace({})
    value = _cell(trace, expr, dtype, True)
    if value is None:
        raise Unsupported("a function of values of this type")
    return _run(trace, func, value, args, kwargs, skip=skip)


def _unless_missing(
    trace: _Trace, func: Any, value: Cell, *args: Any, **kwargs: Any
) -> object:
    return math.nan if trace.is_missing(value) else func(value, *args, **kwargs)


def of_rows(
    func: Any, columns: Mapping[Hashable, tuple[Expr, Any]], *args: Any, **kwargs: Any
) -> tuple[Expr, Expr | None]:
    """``func`` of each row, and which rows it cannot be given for."""
    cells: dict[Hashable, Cell] = {}
    trace = _Trace(cells)
    dtypes = [dtype for _, dtype in columns.values()]
    numbers = [isinstance(dtype, np.dtype) and dtype.kind in "iuf" for dtype in dtypes]
    common: Any = None
    if all(numbers):
        # a row is a Series of one type, so integers beside floats are floats
        common = np.result_type(*dtypes)
        if common not in (_INT64, _FLOAT64):
            raise Unsupported("rows of narrow numbers")
    elif not (len(set(dtypes)) > 1 or dtypes[0] in (_TEXT, np.dtype("bool"))):
        raise Unsupported("rows of values of this type")
    elif not all(isinstance(dtype, np.dtype) or dtype == _TEXT for dtype in dtypes) or (
        len(set(dtypes)) > 1 and all(getattr(d, "kind", "") == "M" for d in dtypes)
    ):
        raise Unsupported("rows with a column of another type")
    python = common is None and len(set(dtypes)) > 1
    for name, (expr, dtype) in columns.items():
        if common is not None and dtype != common:
            expr, dtype = expr.cast(common), common
        cell = _cell(trace, expr, dtype, python)
        if cell is not None:
            cells[name] = cell
    return _run(trace, func, Row(trace, cells), args, kwargs)
