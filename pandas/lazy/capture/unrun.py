"""
Captured code that is not run, but written as SQL (see ``writing``).

Nothing in it may look at the rows: what it saw would end up in the text as a
constant, or decide which text it is, and be wrong for other rows. So whatever
needs rows raises ``NeedsRows`` here, and a total is an ``Unknown``.
"""

from __future__ import annotations

from contextvars import ContextVar
import numbers
import operator
from typing import (
    TYPE_CHECKING,
    Any,
    NoReturn,
)

import numpy as np

from pandas.lazy.capture import kinds
from pandas.lazy.expr import (
    Expr,
    lit,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from pandas.lazy.capture.rows import Rows
    from pandas.lazy.ir import IRNode
    from pandas.lazy.types import LazyDtype

UNRUN: ContextVar[bool] = ContextVar("unrun", default=False)


class NeedsRows(BaseException):
    """The code needs rows, or something without a plan was asked of them.

    Not an ``Exception``: neither capture nor the code itself is to go on from it
    by another way.
    """


def check_may_run(what: str) -> None:
    if UNRUN.get():
        raise NeedsRows(f"{what} needs the rows")


class Unknown:
    """A number, time or text that a query gives: the total of a column, or what
    was computed from such totals.

    Arithmetic, and comparisons with columns, add to its expression. Python cannot
    have the value itself, so ``if``, ``float``, ``round`` and ``print`` raise.
    """

    # takes part in operators with NumPy's numbers, see ``__array_ufunc__``
    __array_priority__ = 10_000

    def __init__(self, ir: IRNode, dtype: LazyDtype) -> None:
        self.ir = ir
        self.dtype = dtype

    @property
    def expr(self) -> Expr:
        return Expr(self.ir)

    def _with(self, op: Callable[..., Expr], other: object, swapped: bool) -> object:
        if isinstance(other, (kinds.frame, kinds.series)):
            return NotImplemented  # which knows what to do with a value
        if isinstance(other, Unknown):
            right = other.expr
        elif np.ndim(other) == 0:  # type: ignore[arg-type]
            right = lit(other)
        else:
            return NotImplemented
        expr = op(right, self.expr) if swapped else op(self.expr, right)
        return Unknown(expr._ir, _dtype_of(expr))

    def __neg__(self) -> object:
        return Unknown((-self.expr)._ir, self.dtype)

    def __pos__(self) -> object:
        return self

    def __abs__(self) -> object:
        return Unknown(abs(self.expr)._ir, self.dtype)

    def item(self) -> object:
        return self

    def __array_ufunc__(
        self, ufunc: np.ufunc, method: str, *inputs: object, **kwargs: object
    ) -> object:
        name = _UFUNCS.get(ufunc.__name__)
        if method != "__call__" or kwargs or name is None or len(inputs) != 2:
            _refuse(f"numpy.{ufunc.__name__}")
        left, right = inputs
        op = getattr(operator, name)
        if isinstance(left, Unknown):
            return op(left, right)
        assert isinstance(right, Unknown)
        return right._with(op, left, True)

    def __getattr__(self, name: str) -> object:
        if name.startswith("_"):
            raise AttributeError(name)
        _refuse(f"``.{name}``")

    def __repr__(self) -> str:
        return "<a value that only the database knows>"

    __hash__ = object.__hash__


class RowOfTotals:
    """``pd.DataFrame({"total": [x]})`` of values that only the database knows.

    It can be returned, and nothing else can be done with it.
    """

    def __init__(self, values: dict[str, object]) -> None:
        self.values_by_name = values

    @classmethod
    def of(cls, data: object) -> RowOfTotals | None:
        """None if ``data`` has no such value."""
        if type(data) is not dict:
            return None
        lists = [v if type(v) in (list, tuple) else [v] for v in data.values()]
        if not any(isinstance(item, Unknown) for items in lists for item in items):
            return None
        if any(len(items) != 1 for items in lists):
            raise NeedsRows("a table of several rows of totals is not written as SQL")
        names = map(str, data)
        return cls({name: items[0] for name, items in zip(names, lists, strict=True)})

    def __getattr__(self, name: str) -> object:
        if name.startswith("__"):
            raise AttributeError(name)
        raise NeedsRows(f"``.{name}`` of a table of totals is not written as SQL")


class ListOfUnknowns:
    """``series.unique()`` or ``series.tolist()``: ``isin`` can take it."""

    def __init__(self, series: object) -> None:
        self.series = series

    def tolist(self) -> ListOfUnknowns:
        return self


class ByPosition:
    """What ``np.where`` or ``np.select`` gives: a column without labels.

    It can be written to the rows that it was made of. To others, NumPy's values
    would go by position.
    """

    def __init__(self, series: Any) -> None:
        self._series = series

    def beside(self, rows: Rows) -> Any:
        if self._series._rows is not rows:
            raise NeedsRows("an array for other rows, by position, is no SQL")
        return self._series

    def __getattr__(self, name: str) -> object:
        if name.startswith("__"):
            raise AttributeError(name)
        raise NeedsRows(f"``.{name}`` of an array is not written as SQL")


def _refuse(what: str) -> NoReturn:
    raise NeedsRows(f"{what} needs a value that only the database knows")


def _dtype_of(expr: Expr) -> LazyDtype:
    from pandas.lazy.type_inference import infer_expr_dtype
    from pandas.lazy.types import Schema

    return infer_expr_dtype(expr._ir, Schema({}))


_UFUNCS = {
    "add": "add",
    "subtract": "sub",
    "multiply": "mul",
    "divide": "truediv",
    "floor_divide": "floordiv",
    "remainder": "mod",
    "less": "lt",
    "less_equal": "le",
    "greater": "gt",
    "greater_equal": "ge",
    "equal": "eq",
    "not_equal": "ne",
}


def _operator(name: str, swapped: bool) -> Callable[[Unknown, object], object]:
    op = getattr(operator, name)

    def method(self: Unknown, other: object) -> object:
        return self._with(op, other, swapped)

    return method


def _refusal(name: str) -> Callable[..., object]:
    def method(self: object, *args: object) -> object:
        _refuse(f"``{name.strip('_')}``")

    return method


for _name in ("add", "sub", "mul", "truediv", "floordiv", "mod", "pow"):
    setattr(Unknown, f"__{_name}__", _operator(_name, False))
    setattr(Unknown, f"__r{_name}__", _operator(_name, True))
for _name in ("lt", "le", "gt", "ge", "eq", "ne"):
    setattr(Unknown, f"__{_name}__", _operator(_name, False))
for _name in (
    *("__bool__", "__float__", "__int__", "__index__", "__complex__", "__round__"),
    *("__floor__", "__ceil__", "__trunc__", "__str__", "__format__", "__array__"),
    *("__len__", "__iter__", "__divmod__", "__rdivmod__", "__contains__"),
):
    setattr(Unknown, _name, _refusal(_name))

# pandas asks so whether a value is a number
numbers.Number.register(Unknown)
for _name in ("bool", "len", "iter", "getitem", "contains", "array", "eq", "ne"):
    setattr(ListOfUnknowns, f"__{_name}__", _refusal(f"__{_name}__"))
    setattr(ByPosition, f"__{_name}__", _refusal(f"__{_name}__"))
for _name in ("add", "sub", "mul", "truediv", "and", "or", "lt", "le", "gt", "ge"):
    setattr(ByPosition, f"__{_name}__", _refusal(f"__{_name}__"))
    setattr(ByPosition, f"__r{_name}__", _refusal(f"__{_name}__"))
setattr(ByPosition, "__invert__", _refusal("__invert__"))
