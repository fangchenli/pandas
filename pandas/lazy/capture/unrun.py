"""
Values and tables in captured code that is not run (see ``one_plan``).

Nothing in it may look at the rows: what it saw would end up in the text as a
constant, or decide which text it is, and be wrong for other rows. So whatever
needs rows raises ``NeedsRows`` here, and a total is an ``Unknown``.
"""

from __future__ import annotations

import contextlib
from contextvars import ContextVar
import functools
import numbers
import operator
from typing import (
    TYPE_CHECKING,
    Any,
    NoReturn,
)

import numpy as np

from pandas import Timedelta
from pandas.lazy.capture import kinds
from pandas.lazy.expr import (
    Expr,
    lit,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Hashable,
        ItemsView,
        Iterator,
    )

    from pandas.lazy.capture.rows import Rows
    from pandas.lazy.ir import IRNode
    from pandas.lazy.types import LazyDtype

UNRUN: ContextVar[bool] = ContextVar("unrun", default=False)
# what was refused of the code that is traced
_REFUSED: ContextVar[list[NeedsRows] | None] = ContextVar("refused", default=None)


class NeedsRows(BaseException):
    """The code needs rows, or something without a plan was asked of them.

    Not an ``Exception``: neither capture nor the code itself is to go on from it
    by another way. (After a bare ``except:`` the code does, see ``noted_refusals``.)
    """

    line: tuple[str, int] | None = None  # if it is not where this was raised

    def __init__(self, what: str) -> None:
        super().__init__(what)
        refused = _REFUSED.get()
        if refused is not None:
            refused.append(self)


@contextlib.contextmanager
def noted_refusals() -> Iterator[None]:
    """Raise at the end what the code within caught and should not have."""
    refused: list[NeedsRows] = []
    token = _REFUSED.set(refused)
    try:
        yield
    finally:
        _REFUSED.reset(token)
    if refused:
        raise refused[0]


def check_may_run(what: str) -> None:
    if UNRUN.get():
        raise NeedsRows(f"{what} needs the rows")


def _check_objects(op: Callable[..., Expr], left: LazyDtype, right: LazyDtype) -> None:
    """Refuse what pandas does not do with Decimal and date objects."""
    from pandas.lazy.capture.file_objects import check_operator
    from pandas.lazy.capture.rows import Unsupported

    try:
        check_operator(f"__{op.__name__}__", left, right)
    except Unsupported as err:
        raise NeedsRows(str(err)) from None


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
        if isinstance(other, (kinds.frame, kinds.series, RowOfTotals)):
            return NotImplemented  # which knows what to do with a value
        if isinstance(other, Unknown):
            right = other.expr
        elif np.ndim(other) == 0:  # type: ignore[arg-type]
            right = lit(other)
        else:
            _refuse("arithmetic with an array")
        beside = _dtype_of(right)
        if self.dtype.objects or beside.objects:
            _check_objects(op, self.dtype, beside)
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

    @property
    def days(self) -> object:
        """Of a length of time."""
        if self.dtype.numpy_dtype is None or self.dtype.numpy_dtype.kind != "m":
            _refuse("``days``")
        return self // Timedelta(days=1)  # type: ignore[operator]

    def __round__(self, decimals: int | None = None) -> object:
        if decimals is None:  # which gives an integer
            _refuse("``round``")
        return Unknown(self.expr.round(decimals)._ir, self.dtype)

    round = __round__

    def __array_ufunc__(
        self, ufunc: np.ufunc, method: str, *inputs: object, **kwargs: object
    ) -> object:
        if ufunc.__name__ in OF_NUMBERS and method == "__call__" and not kwargs:
            expr = getattr(self.expr, ufunc.__name__)()
            return Unknown(expr._ir, _dtype_of(expr))
        name = UFUNC_OPERATORS.get(ufunc.__name__)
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
        return "<a value that only the rows can tell>"

    __hash__ = object.__hash__


class RowOfTotals:
    """Several values that only the rows can tell, by their labels.

    A Series, such as the total of each column, or ``agg`` with several names. Or a
    DataFrame of one row, ``pd.DataFrame({"total": [x]})``. The code can take a value
    out, and compute with all of them.
    """

    def __init__(
        self,
        values: dict[Hashable, object],
        name: Hashable = None,
        is_frame: bool = False,
        index_name: Hashable = None,
    ) -> None:
        self.by_label = values
        self.name = name
        self.is_frame = is_frame  # a DataFrame of one row, else a Series
        self.index_name = index_name

    @classmethod
    def of(cls, data: object) -> RowOfTotals | None:
        """None if ``data`` has no such value."""
        if type(data) is not dict:
            return None
        lists = [v if type(v) in (list, tuple) else [v] for v in data.values()]
        if not any(isinstance(item, Unknown) for items in lists for item in items):
            return None
        if any(len(items) != 1 for items in lists):
            raise NeedsRows("a table of several rows of totals has no plan")
        values = {name: items[0] for name, items in zip(data, lists, strict=True)}
        return cls(values, is_frame=True)

    @classmethod
    def of_series(cls, data: object, labels: object) -> RowOfTotals | None:
        """``pd.Series(data, labels)``, None if no value is a total."""
        if type(data) in (list, tuple) and type(labels) in (list, tuple):
            data = dict(zip(labels, data, strict=True))  # type: ignore[call-overload]
        if type(data) is not dict:
            return None
        return cls(data) if any(isinstance(v, Unknown) for v in data.values()) else None

    def reindex(self, labels: list[Hashable]) -> RowOfTotals:
        """A label that is not there gets a missing value."""
        if type(labels) not in (list, tuple):
            raise NeedsRows("reindex of totals by something other than a list")
        return self._like({k: self.by_label.get(k, np.nan) for k in labels})

    def __getitem__(self, label: Hashable) -> object:
        if isinstance(label, list):
            return self._like({k: self.by_label[k] for k in label})
        if isinstance(label, slice):
            raise NeedsRows("part of several totals has no plan")
        return self.by_label[label]

    @property
    def loc(self) -> RowOfTotals:
        return self

    @property
    def iloc(self) -> list[object]:
        return [*self.by_label.values()]

    @property
    def index(self) -> list[Hashable]:
        return [*self.by_label]

    def __iter__(self) -> Iterator[object]:
        return iter(self.by_label.values())

    def __len__(self) -> int:
        return len(self.by_label)

    def items(self) -> ItemsView[Hashable, object]:
        return self.by_label.items()

    def round(self, decimals: int = 0) -> RowOfTotals:
        return self._each(lambda value: round(value, decimals))

    def sum(self) -> object:
        parts = [
            Unknown(value.expr.fill_null(0)._ir, value.dtype)
            if isinstance(value, Unknown)
            else value
            for value in self.by_label.values()
        ]
        return functools.reduce(operator.add, parts)

    def to_frame(self, name: Hashable = None) -> TableOfTotals:
        name = self.name if name is None else name
        column = {0 if name is None else name: [*self.by_label.values()]}
        return TableOfTotals(self.index, column, index_name=self.index_name)

    def sort_values(
        self, *, ascending: bool = True, kind: str = "quicksort"
    ) -> TableOfTotals:
        """As a column, since a row of columns has no such order."""
        out = self.to_frame("value" if self.name is None else self.name)
        return out.sort_values(*out.columns, ascending=ascending)

    def _each(self, func: Callable[[Any], object]) -> RowOfTotals:
        return self._like({label: func(v) for label, v in self.by_label.items()})

    def _like(self, values: dict[Hashable, object]) -> RowOfTotals:
        return RowOfTotals(values, self.name, self.is_frame, self.index_name)

    def _with(self, op: Callable[..., object], other: Any, swapped: bool) -> object:
        others = dict.fromkeys(self.by_label, other)
        if isinstance(other, RowOfTotals):
            others = other.by_label
            if others.keys() != self.by_label.keys():
                raise NeedsRows("totals of other columns side by side have no plan")
        elif not isinstance(other, Unknown) and np.ndim(other) != 0:
            raise NeedsRows("totals beside something that is not a single value")
        return self._like(
            {
                label: op(others[label], value) if swapped else op(value, others[label])
                for label, value in self.by_label.items()
            }
        )

    def __getattr__(self, name: str) -> object:
        if name.startswith("__"):
            raise AttributeError(name)
        if name in self.by_label:
            return self.by_label[name]
        raise NeedsRows(f"``.{name}`` of totals has no plan")


class NotWritten:
    """In the place of a value that has no plan. Reading it raises."""

    def __init__(self, what: str) -> None:
        self.what = what


class TableOfTotals:
    """Totals in several rows, each with a label: ``describe``, ``corr``, or a frame
    made of the totals of its columns.

    The code can take columns and rows out, round, turn and sort it.
    """

    def __init__(
        self,
        labels: list[Hashable],
        columns: dict[Hashable, list[object]],
        sort: tuple[Hashable, bool] | None = None,
        index_name: Hashable = None,
    ) -> None:
        self.labels = labels
        self.columns = columns
        self.sort = sort  # a column, and whether it goes down
        self.index_name = index_name

    @classmethod
    def of(cls, data: object) -> TableOfTotals | None:
        """A frame made of a dict, if it has the totals of columns side by side."""
        if type(data) is not dict or not any(
            isinstance(value, RowOfTotals) for value in data.values()
        ):
            return None
        labels: list[Hashable] | None = None
        index_name: Hashable = None
        columns: dict[Hashable, list[object]] = {}
        for name, value in data.items():
            if isinstance(value, RowOfTotals):
                if labels not in (None, value.index):
                    raise NeedsRows("totals of other columns side by side have no plan")
                labels, index_name = value.index, value.index_name
                columns[name] = [*value]
            elif np.ndim(value) != 0:
                raise NeedsRows("totals beside something that is not a single value")
        assert labels is not None
        for name, value in data.items():
            columns.setdefault(name, [value] * len(labels))
        columns = {name: columns[name] for name in data}
        return cls(labels, columns, index_name=index_name)

    def __getitem__(self, key: Hashable | list[Hashable]) -> object:
        if isinstance(key, list):
            return TableOfTotals(
                self.labels,
                {k: self.columns[k] for k in key},
                index_name=self.index_name,
            )
        return RowOfTotals(
            dict(zip(self.labels, self.columns[key], strict=True)),
            name=key,
            index_name=self.index_name,
        )

    @property
    def loc(self) -> RowsOfTotals:
        return RowsOfTotals(self)

    @property
    def index(self) -> list[Hashable]:
        return [*self.labels]

    @property
    def T(self) -> TableOfTotals:
        rows = zip(*self.columns.values(), strict=True)
        return TableOfTotals(
            [*self.columns],
            {label: [*row] for label, row in zip(self.labels, rows, strict=True)},
        )

    transpose = T

    def round(self, decimals: int = 0) -> TableOfTotals:
        return TableOfTotals(
            self.labels,
            {
                name: [
                    v if isinstance(v, NotWritten) else round(v, decimals)  # type: ignore[call-overload]
                    for v in values
                ]
                for name, values in self.columns.items()
            },
            self.sort,
            self.index_name,
        )

    def sort_values(
        self, by: Hashable, *, ascending: bool = True, kind: str = "quicksort"
    ) -> TableOfTotals:
        """Rows that tie keep their order, whatever ``kind`` says."""
        if type(ascending) is not bool or by not in self.columns:
            raise NeedsRows("totals sorted by several columns have no plan")
        return TableOfTotals(
            self.labels, self.columns, (by, not ascending), self.index_name
        )

    def __getattr__(self, name: str) -> object:
        if name.startswith("__"):
            raise AttributeError(name)
        if name in self.columns:
            return self[name]
        raise NeedsRows(f"``.{name}`` of a table of totals has no plan")


class RowsOfTotals:
    """``.loc`` of a table of totals."""

    def __init__(self, table: TableOfTotals) -> None:
        self._table = table

    def __getitem__(self, key: object) -> object:
        rows = self._table.T
        if isinstance(key, tuple) and len(key) == 2:
            row, column = key
            picked = self[row]
            if not isinstance(picked, (RowOfTotals, TableOfTotals)):
                raise TypeError
            return picked if column == slice(None) else picked[column]
        if isinstance(key, slice):
            if key != slice(None):
                raise NeedsRows("part of several totals has no plan")
            return self._table
        out = rows[key]
        return out.T if isinstance(out, TableOfTotals) else out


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
            raise NeedsRows("an array for other rows, by position, has no plan")
        return self._series

    def __getattr__(self, name: str) -> object:
        if name.startswith("__"):
            raise AttributeError(name)
        raise NeedsRows(f"``.{name}`` of an array has no plan")


def _refuse(what: str) -> NoReturn:
    raise NeedsRows(f"{what} needs a value that only the rows can tell")


def _dtype_of(expr: Expr) -> LazyDtype:
    from pandas.lazy.type_inference import infer_expr_dtype
    from pandas.lazy.types import Schema

    return infer_expr_dtype(expr._ir, Schema({}))


# functions of NumPy that expressions have by the same name
OF_NUMBERS = ("sqrt", "exp", "log", "log2", "log10", "log1p", "floor", "ceil")
UFUNC_OPERATORS = {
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
    "power": "pow",
    "logical_and": "and_",
    "logical_or": "or_",
    "bitwise_and": "and_",
    "bitwise_or": "or_",
}


def _operator(name: str, swapped: bool) -> Callable[[Any, object], object]:
    op = getattr(operator, name)

    def method(self: Unknown | RowOfTotals, other: object) -> object:
        if getattr(type(other), "takes_totals", False):
            return NotImplemented  # a value of a row or a group, which does it
        return self._with(op, other, swapped)

    return method


def length(value: Any) -> Any:
    """``len`` in code that is not run."""
    if isinstance(value, (kinds.frame, kinds.series)):
        return value._plan()[0].unknown_count()
    return value.length() if isinstance(value, kinds.labels) else len(value)


def _refusal(name: str) -> Callable[..., object]:
    def method(self: object, *args: object, **kwargs: object) -> object:
        _refuse(f"``{name.strip('_')}``")

    return method


for _name in ("add", "sub", "mul", "truediv", "floordiv", "mod", "pow"):
    setattr(Unknown, f"__{_name}__", _operator(_name, False))
    setattr(Unknown, f"__r{_name}__", _operator(_name, True))
    if _name != "pow":
        setattr(RowOfTotals, f"__{_name}__", _operator(_name, False))
        setattr(RowOfTotals, f"__r{_name}__", _operator(_name, True))
for _name in ("lt", "le", "gt", "ge", "eq", "ne"):
    setattr(Unknown, f"__{_name}__", _operator(_name, False))
for _name in (
    *("__bool__", "__float__", "__int__", "__index__", "__complex__"),
    *("__floor__", "__ceil__", "__trunc__", "__str__", "__format__", "__array__"),
    *("__len__", "__iter__", "__divmod__", "__rdivmod__", "__contains__"),
):
    setattr(Unknown, _name, _refusal(_name))

for _name in ("bool", "array", "float", "str", "contains"):
    setattr(RowOfTotals, f"__{_name}__", _refusal(f"__{_name}__"))
    setattr(TableOfTotals, f"__{_name}__", _refusal(f"__{_name}__"))
for _name in ("len", "iter", "add", "sub", "mul", "truediv", "radd", "rmul", "rsub"):
    setattr(TableOfTotals, f"__{_name}__", _refusal(f"__{_name}__"))
for _name in ("lt", "le", "gt", "ge", "eq", "ne", "setitem"):
    setattr(RowOfTotals, f"__{_name}__", _refusal(f"__{_name}__"))
    setattr(TableOfTotals, f"__{_name}__", _refusal(f"__{_name}__"))

# pandas asks so whether a value is a number
numbers.Number.register(Unknown)
for _name in ("bool", "len", "iter", "getitem", "contains", "array", "eq", "ne"):
    setattr(ListOfUnknowns, f"__{_name}__", _refusal(f"__{_name}__"))
    setattr(ByPosition, f"__{_name}__", _refusal(f"__{_name}__"))
for _name in ("add", "sub", "mul", "truediv", "and", "or", "lt", "le", "gt", "ge"):
    setattr(ByPosition, f"__{_name}__", _refusal(f"__{_name}__"))
    setattr(ByPosition, f"__r{_name}__", _refusal(f"__{_name}__"))
setattr(ByPosition, "__invert__", _refusal("__invert__"))
