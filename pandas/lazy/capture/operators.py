"""The operators and totals of the stand-ins, which are all of one pattern."""

from __future__ import annotations

import operator
from typing import TYPE_CHECKING

import numpy as np

from pandas import (
    CategoricalDtype,
    Series,
)
from pandas.api.types import is_number
from pandas.lazy.capture import kinds
from pandas.lazy.capture.base import (
    captured,
    unwrap,
)
from pandas.lazy.capture.file_objects import check_operator
from pandas.lazy.capture.frame import CaptureFrame
from pandas.lazy.capture.numbered import (
    holds_numbers,
    is_numbered,
)
from pandas.lazy.capture.reductions import REDUCTIONS
from pandas.lazy.capture.rows import (
    Unsupported,
    planned_dtype,
)
from pandas.lazy.capture.series import CaptureSeries
from pandas.lazy.capture.unrun import RowOfTotals
from pandas.lazy.capture.values import (
    dtype_of,
    is_object_boolean,
    is_scalar,
    literal,
    numbers_of,
)
from pandas.lazy.expr import lit

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

    from pandas.lazy.capture.base import Proxy
    from pandas.lazy.capture.rows import Rows
    from pandas.lazy.expr import Expr
    from pandas.lazy.types import LazyDtype


def _frame_operator(name: str) -> Callable[..., Any]:
    def method(self: CaptureFrame, other: Any) -> Any:
        rows, columns = self._plan()
        if isinstance(other, CaptureFrame):
            if other._rows is not rows or list(other._columns) != list(columns):
                raise Unsupported("a frame of other rows or columns")
            others = list(other._columns.values())
        elif isinstance(other, (CaptureSeries, Series)):
            values = unwrap(other)
            if values.dtype != np.float64 or list(values.index) != list(columns):
                raise Unsupported("a Series that has not a number for each column")
            # the mean of no rows is not a number, which is a value here
            others = [lit(value) for value in values.tolist()]
            columns = numbers_of(rows, columns)
        elif isinstance(other, RowOfTotals):
            if other.index != list(columns):
                raise Unsupported("totals of other columns")
            others = [literal(value) for value in other]
            columns = numbers_of(rows, columns)
        else:
            dtypes = [dtype_of(rows, expr) for expr in columns.values()]
            # int columns take any number: they give floats where eager does
            if not all(
                holds_numbers(dtype) and is_scalar(other) and is_number(other)
                for dtype in dtypes
            ):
                raise Unsupported("columns or a value that are not numbers")
            others = [literal(other)] * len(columns)
        out = {}
        for (label, expr), rhs in zip(columns.items(), others, strict=True):
            left = CaptureSeries(self._session, label, rows, expr)
            right = CaptureSeries(self._session, label, rows, rhs)
            out[label] = _apply(name, left, right)
        return CaptureFrame(self._session, rows, out)

    method.__name__ = name
    return captured(method)


def _apply(name: str, left: CaptureSeries, right: CaptureSeries) -> Expr:
    result = getattr(CaptureSeries, name).__wrapped__(left, right)
    return result._plan()[1]


def _refuse_categories(name: str, left: LazyDtype, right: LazyDtype) -> None:
    """Raise for what eager does not do, or by other rules, with categoricals."""
    stored = [dtype.to_pandas_dtype() for dtype in (left, right)]
    categorical = [dtype for dtype in stored if isinstance(dtype, CategoricalDtype)]
    if categorical and name not in _COMPARISONS:
        raise Unsupported("arithmetic with a categorical")
    if len(categorical) == 2:
        first, second = categorical
        if first.ordered != second.ordered or not first.categories.identical(
            second.categories
        ):
            raise Unsupported("categoricals of different categories")
    elif any(is_numbered(dtype) for dtype in categorical):
        raise Unsupported("a value beside categories of another type")


def _binary(name: str) -> Callable[..., Any]:
    op = getattr(operator, name.replace("__r", "__") if name in _REFLECTED else name)

    def method(self: CaptureSeries, other: Any) -> Any:
        if kinds.is_real_series(other):
            other = CaptureSeries(self._session, other.name, eager=other)
        if isinstance(other, CaptureSeries) and other._plan()[0] is not self._plan()[0]:
            self, other = self._beside(other)
        rhs, label = self._operand(other)
        lhs = self._plan()[1]
        rows = self._plan()[0]
        if is_object_boolean(rows, lhs) or is_object_boolean(rows, rhs):
            return self._with(_of_object_booleans(name, rows, lhs, rhs), label)
        if name in _LOGICAL and not (
            self._dtype().is_boolean() and dtype_of(self._plan()[0], rhs).is_boolean()
        ):
            raise Unsupported("a logical operator on values that are not boolean")
        given = self._dtype(), dtype_of(self._plan()[0], rhs)
        if name in _NOT_OF_BOOLEANS and all(kind.is_boolean() for kind in given):
            raise Unsupported("a division or power of booleans, an error in eager")
        _refuse_categories(name, *given)
        check_operator(name, *given)
        expr = op(rhs, lhs) if name in _REFLECTED else op(lhs, rhs)
        return self._with(expr, label)

    method.__name__ = name
    return captured(method)


def _of_object_booleans(name: str, rows: Rows, lhs: Expr, rhs: Expr) -> Expr:
    """An operator on True, False and NaN in a column of objects and booleans, as
    eager has it: a missing value equals nothing, and is False beside ``&`` or
    ``|``."""
    if name not in _OF_OBJECT_BOOLEANS:
        raise Unsupported(f"{name} of True, False and NaN in a column of objects")
    for expr in (lhs, rhs):
        dtype = planned_dtype(rows, expr)
        if not (dtype.object_in_eager or dtype.to_pandas_dtype() == bool):
            raise Unsupported("True, False and NaN beside values of another type")
    if name == "__eq__":
        return (lhs == rhs).fill_null(False).cast(bool)
    if name == "__ne__":
        return (lhs != rhs).fill_null(True).cast(bool)
    lhs, rhs = (
        expr.fill_null(False).cast(bool)
        if planned_dtype(rows, expr).object_in_eager
        else expr
        for expr in (lhs, rhs)
    )
    return lhs & rhs if "and" in name else lhs | rhs


_OF_OBJECT_BOOLEANS = ("__eq__", "__ne__", "__and__", "__or__", "__rand__", "__ror__")


_REFLECTED = {
    f"__r{name}__"
    for name in ("add", "sub", "mul", "truediv", "floordiv", "mod", "pow", "and", "or")
}


_LOGICAL = {"__and__", "__or__", "__rand__", "__ror__"}


_NOT_OF_BOOLEANS = {
    f"__{reflected}{name}__"
    for name in ("truediv", "floordiv", "pow")
    for reflected in ("", "r")
}


_ARITHMETIC = (
    *("__add__", "__sub__", "__mul__", "__truediv__", "__floordiv__"),
    *("__mod__", "__pow__"),
)


_COMPARISONS = ("__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__")


for _name in [
    *_ARITHMETIC,
    *_COMPARISONS,
    *("__and__", "__or__"),
    *sorted(_REFLECTED),
]:
    setattr(CaptureSeries, _name, _binary(_name))


CaptureSeries.__hash__ = None  # type: ignore[assignment]


for _name in [*_ARITHMETIC, *_COMPARISONS, *_LOGICAL, *_REFLECTED]:
    setattr(CaptureFrame, _name, _frame_operator(_name))


CaptureFrame.__hash__ = None  # type: ignore[assignment]


def _named_operator(name: str, operator_name: str) -> Callable[..., Any]:
    """``df.div(totals, axis=0)``: each column with the value of its row."""

    def method(self: CaptureFrame, other: Any, axis: Any = "columns") -> Any:
        rows, columns = self._plan()
        if not isinstance(other, CaptureSeries) or axis in (1, "columns"):
            if not isinstance(other, CaptureSeries) and not is_scalar(other):
                raise Unsupported("something other than a Series or a value")
            return getattr(CaptureFrame, operator_name).__wrapped__(self, other)
        if axis not in (0, "index") or other._plan()[0] is not rows:
            raise Unsupported("a Series of other rows")
        out = {}
        for label, expr in columns.items():
            column = CaptureSeries(self._session, label, rows, expr)
            if not (holds_numbers(column._dtype()) and holds_numbers(other._dtype())):
                raise Unsupported("columns or a value that are not numbers")
            out[label] = _apply(operator_name, column, other)
        return CaptureFrame(self._session, rows, out)

    method.__name__ = name
    return captured(method)


_NAMED = {
    "div": "truediv",
    **{name: name for name in ("add", "sub", "mul", "truediv", "floordiv", "mod")},
    **{name: name for name in ("eq", "ne", "lt", "le", "gt", "ge")},
}


for _name, _operator in _NAMED.items():
    setattr(CaptureFrame, _name, _named_operator(_name, f"__{_operator}__"))


def _unplanned(name: str) -> Callable[..., Any]:
    def method(self: Proxy, *args: Any, **kwargs: Any) -> Any:
        return self._fallback(name, "not captured", args, kwargs)

    method.__name__ = name
    return method


def _in_place(name: str) -> Callable[..., Any]:
    """``a += b`` changes the object, which other names may stand for too."""

    def method(self: Any, other: Any) -> Any:
        out = getattr(self, name.replace("__i", "__"))(other)
        if type(out) is not type(self):
            return out
        self._rows, self._eager = out._rows, out._eager
        if isinstance(self, CaptureFrame):
            self._columns = out._columns
        else:
            self._expr = out._expr
        return self

    method.__name__ = name
    return method


for _cls in (CaptureFrame, CaptureSeries):
    for _name in (
        *("__xor__", "__rxor__", "__divmod__", "__rdivmod__", "__matmul__"),
        *("__rmatmul__", "__pos__", "__round__", "__delitem__"),
    ):
        if _name not in vars(_cls):
            setattr(_cls, _name, _unplanned(_name))
    for _name in (*_ARITHMETIC, "__and__", "__or__", "__xor__"):
        _name = _name.replace("__", "__i", 1)
        setattr(_cls, _name, _in_place(_name))


# what is the same of True, False and NaN in a column of objects as of masked booleans
_OF_MASKED = ("sum", "mean", "any", "all", "count", "nunique")


def _reduction(name: str) -> Callable[..., Any]:
    def method(self: CaptureSeries) -> Any:
        if name in _OF_MASKED:
            self = self._as_masked()
        return self._value(name)

    method.__name__ = name
    return captured(method)


def _frame_total(name: str) -> Callable[..., Any]:
    def method(self: CaptureFrame, *, axis: Any = 0, numeric_only: bool = False) -> Any:
        return self._total(name, axis, numeric_only)

    method.__name__ = name
    return captured(method)


for _name in REDUCTIONS:
    setattr(CaptureSeries, _name, _reduction(_name))
    setattr(CaptureFrame, _name, _frame_total(_name))
