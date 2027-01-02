"""The functions of NumPy that choose values, for code that is not run.

NumPy calls them with arrays only, so the code gets this module in the place of
``numpy``. The others are NumPy's own: those of each value reach the stand-ins as
universal functions.
"""

from __future__ import annotations

import operator
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from pandas.lazy.capture import kinds
from pandas.lazy.capture.rows import (
    REFUSALS,
    Unsupported,
    reason,
)
from pandas.lazy.capture.unrun import (
    OF_NUMBERS,
    UFUNC_OPERATORS,
    ByPosition,
    NeedsRows,
    RowOfTotals,
    Unknown,
)
from pandas.lazy.capture.values import (
    dtype_of,
    holds_numbers,
    is_missing,
    is_scalar,
    literal,
    may_miss,
)
from pandas.lazy.expr import (
    lit,
    when,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pandas.lazy.capture.rows import Rows
    from pandas.lazy.expr import Expr


class UnrunNumpy:
    def __getattr__(self, name: str) -> Any:
        return getattr(np, name)

    def where(self, condition: Any, *choices: Any) -> Any:
        if not _is_captured([condition, *choices]):
            return np.where(condition, *choices)
        if len(choices) != 2:
            raise NeedsRows("the positions that numpy.where gives")
        return _choose("where", [condition], [choices[0]], choices[1])

    def select(self, condlist: Any, choicelist: Any, default: Any = 0) -> Any:
        if not _is_captured([*condlist, *choicelist, default]):
            return np.select(condlist, choicelist, default)
        if len(condlist) != len(choicelist) or len(condlist) == 0:
            raise ValueError("as many conditions as choices are needed")
        return _choose("select", condlist, choicelist, default)

    def round(self, a: Any, decimals: int = 0) -> Any:
        if _is_captured([a]) or isinstance(a, (Unknown, RowOfTotals)):
            return a.round(decimals)
        return np.round(a, decimals)

    def sum(self, a: Any, *args: Any, **kwargs: Any) -> Any:
        return self._total("sum", a, args, kwargs)

    def mean(self, a: Any, *args: Any, **kwargs: Any) -> Any:
        return self._total("mean", a, args, kwargs)

    def max(self, a: Any, *args: Any, **kwargs: Any) -> Any:
        return self._total("max", a, args, kwargs)

    def min(self, a: Any, *args: Any, **kwargs: Any) -> Any:
        return self._total("min", a, args, kwargs)

    @staticmethod
    def _total(name: str, a: Any, args: Any, kwargs: Any) -> Any:
        if args or kwargs or not isinstance(a, kinds.series):
            return getattr(np, name)(a, *args, **kwargs)
        return getattr(a, name)()  # as NumPy calls it


def planned_ufunc(
    ufunc: np.ufunc, method: str, inputs: Sequence[Any], kwargs: dict[str, Any]
) -> Any:
    """A universal function of columns."""
    name = ufunc.__name__
    what = f"numpy.{name} has no plan"
    if method != "__call__" or kwargs:
        raise NeedsRows(what)
    if name.startswith("logical") and not all(
        isinstance(v, kinds.series) and v._dtype().is_boolean() for v in inputs
    ):
        raise NeedsRows(f"{what}: of something that is not true or false")
    if name in UFUNC_OPERATORS and len(inputs) == 2:
        return getattr(operator, UFUNC_OPERATORS[name])(
            *(
                value.item() if isinstance(value, np.generic) else value
                for value in inputs
            )
        )
    if not all(isinstance(v, kinds.series) or is_scalar(v) for v in inputs):
        raise NeedsRows(f"{what}: of something that is not a column")
    first: Any = next(value for value in inputs if isinstance(value, kinds.series))
    if name in ("isnan", "absolute", "negative", "logical_not", "invert"):
        return _SIMPLE[name](first)
    try:
        rows, expr = first._plan()
        for value in inputs:
            dtype = dtype_of(rows, _operand(rows, value))
            if not holds_numbers(dtype):
                raise Unsupported("values that are not numbers")
        if name in OF_NUMBERS and len(inputs) == 1:
            return first._with(getattr(expr, name)(), first.name)
        if name in ("maximum", "minimum"):
            a, b = (_operand(rows, value) for value in inputs)
            larger = when(a >= b if name == "maximum" else a <= b).then(a).otherwise(b)
            # (NumPy hands a missing one on)
            either = a.is_null() | b.is_null()
            return first._with(when(either).then(lit(None)).otherwise(larger), None)
        if name == "sign":
            sign = when(expr > 0).then(1).when(expr < 0).then(-1).when(expr == 0)
            return first._with(sign.then(0).otherwise(lit(None)), first.name)
        if name == "square":
            return first * first
        if name == "rint":
            return first.round()
        raise Unsupported("no plan is known for it")
    except REFUSALS as err:
        raise NeedsRows(f"{what}: {reason(err)}") from None


def _operand(rows: Rows, value: Any) -> Expr:
    if not isinstance(value, kinds.series):
        return literal(value)
    if value._rows is not rows:
        raise Unsupported("a column of other rows")
    return value._plan()[1]


_SIMPLE: dict[str, Any] = {
    "isnan": lambda s: s.isna(),
    "absolute": lambda s: s.abs(),
    "negative": operator.neg,
    "logical_not": operator.invert,
    "invert": operator.invert,
}


def _is_captured(values: Sequence[Any]) -> bool:
    return any(isinstance(v, (kinds.series, kinds.frame, ByPosition)) for v in values)


def _choose(
    name: str, tests: Sequence[Any], choices: Sequence[Any], default: Any
) -> ByPosition:
    try:
        first = tests[0]
        if not isinstance(first, kinds.series):
            raise Unsupported("a condition that is not a column")
        rows = first._plan()[0]
        kinds_found: set[str] = set()
        out: Any = None
        for test, choice in zip(tests, choices, strict=True):
            chosen = _column(rows, choice, kinds_found)
            out = (when if out is None else out.when)(_test(rows, test)).then(chosen)
        expr = out.otherwise(_column(rows, default, kinds_found))
        if len(kinds_found) != 1:
            # (to text, NumPy writes numbers as text)
            raise Unsupported("choices of several types, or only missing ones")
        if kinds_found == {"number"} and any(map(is_missing, (*choices, default))):
            stored = dtype_of(rows, expr).to_pandas_dtype()
            if stored not in (np.float32, np.float64):
                expr = expr.cast("float64")  # as NumPy's integers beside NaN
        return ByPosition(first._with(expr, None))
    except REFUSALS as err:
        raise NeedsRows(f"numpy.{name} has no plan: {reason(err)}") from None


def _test(rows: Rows, test: Any) -> Expr:
    if not isinstance(test, kinds.series) or test._rows is not rows:
        raise Unsupported("a condition of other rows")
    dtype = test._dtype()
    if not dtype.is_boolean() or may_miss(dtype):
        raise Unsupported("a condition that is not true or false")
    return test._plan()[1]


def _column(rows: Rows, value: Any, found: set[str]) -> Expr:
    """A choice as a column; its type is added to ``found``."""
    if isinstance(value, ByPosition):
        value = value.beside(rows)
    if isinstance(value, kinds.series):
        if value._rows is not rows:
            raise Unsupported("a choice of other rows")
        expr = value._plan()[1]
    elif is_missing(value):
        return lit(None)
    else:
        expr = literal(value)
    dtype = dtype_of(rows, expr)
    if dtype.is_boolean():
        found.add("true or false")
    elif dtype.is_numeric():
        found.add("number")
    elif dtype.is_string():
        found.add("text")
    elif isinstance(value, kinds.series):
        found.add(str(dtype.to_pandas_dtype()))
    else:
        raise Unsupported("a constant that is not a number or text")
    return expr
