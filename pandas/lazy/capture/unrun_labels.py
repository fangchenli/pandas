"""Row labels, for code that is not run: a column of the rows.

A default index is the number of the row, so it needs rows that have an order.
"""

from __future__ import annotations

import operator
from typing import (
    TYPE_CHECKING,
    Any,
)

from pandas.api.types import is_list_like
from pandas.lazy.capture import kinds
from pandas.lazy.capture.columns import col
from pandas.lazy.capture.rows import (
    REFUSALS,
    RowIndex,
    Rows,
    as_output,
    reason,
    stored_names,
)
from pandas.lazy.capture.unique import is_unique
from pandas.lazy.capture.unrun import (
    ListOfUnknowns,
    NeedsRows,
    Unknown,
)
from pandas.lazy.capture.values import dtype_of

if TYPE_CHECKING:
    from pandas.lazy.capture.base import Proxy
    from pandas.lazy.capture.frame import CaptureFrame
    from pandas.lazy.capture.series import CaptureSeries
    from pandas.lazy.expr import Expr


# parts of times that an index has itself and a column has under ``dt``
_OF_TIMES = frozenset(
    {
        *("year", "quarter", "month", "day", "hour", "minute", "second"),
        *("dayofweek", "day_of_week", "weekday", "dayofyear", "day_of_year"),
        *("floor", "normalize", "strftime", "to_period", "day_name", "month_name"),
    }
)


class Labels:
    """``df.index``: to pick or drop rows by, or to look for values in."""

    def __init__(self, owner: Proxy) -> None:
        self._owner = owner

    @property
    def series(self) -> CaptureSeries:
        rows, _ = _plan_of(self._owner)
        label = _label_of(rows)
        return kinds.series(self._owner._session, self.name, rows, label)

    @property
    def name(self) -> Any:
        rows, _ = _plan_of(self._owner)
        return rows.index.names[0] if rows.index.names else None

    def tolist(self) -> ListOfUnknowns:
        return ListOfUnknowns(self.series)

    to_list = unique = tolist

    def isin(self, values: Any) -> CaptureSeries:
        return self.series.isin(values)

    def length(self) -> Unknown:
        return _plan_of(self._owner)[0].unknown_count()

    def __getattr__(self, name: str) -> object:
        if name.startswith("__"):
            raise AttributeError(name)
        if name in _OF_TIMES:
            return getattr(self.series.dt, name)
        raise NeedsRows(f"``.{name}`` of row labels is not written as SQL")


def _refusal(name: str) -> Any:
    def method(self: Labels, *args: object) -> object:
        raise NeedsRows(f"``{name}`` of row labels needs the rows")

    return method


def _comparison(name: str) -> Any:
    def method(self: Labels, other: Any) -> object:
        return getattr(operator, name)(self.series, other)

    return method


for _name in ("bool", "len", "iter", "getitem", "contains", "array"):
    setattr(Labels, f"__{_name}__", _refusal(_name))
for _name in ("add", "sub", "mul", "mod", "and", "or"):
    setattr(Labels, f"__{_name}__", _refusal(_name))
for _name in ("eq", "ne", "lt", "le", "gt", "ge"):
    setattr(Labels, f"__{_name}__", _comparison(_name))


def _plan_of(owner: Any) -> tuple[Rows, Any]:
    try:
        return owner._plan()
    except REFUSALS as err:
        raise NeedsRows(f"the index is not written as SQL: {reason(err)}") from None


def _label_of(rows: Rows) -> Expr:
    if rows.n_levels != 1:
        raise NeedsRows("labels of several levels are not written as SQL")
    return rows.label_column()


def _check_unique(rows: Rows, label: Expr, what: str) -> None:
    names = {label._ir.name}  # type: ignore[attr-defined]
    if not rows.has_unique_labels and not is_unique(rows.plain._plan, names):
        raise NeedsRows(f"{what}: two rows may have the same label")


def _check_types(rows: Rows, label: Expr, others: Rows, other: Expr) -> None:
    a = dtype_of(rows, label).to_pandas_dtype()
    b = dtype_of(others, other).to_pandas_dtype()
    if a != b:
        raise NeedsRows(f"labels of type {a} looked up in labels of type {b}")


def beside(rows: Rows, value: CaptureSeries) -> Expr:
    """``value``, a column of other rows, by the label of each row."""
    source, expr = _plan_of(value)
    label, other = _label_of(rows), _label_of(source)
    _check_types(rows, label, source, other)
    _check_unique(source, other, "a column of other rows")
    table = source.reading([other, expr])
    table = table.select(as_output(other, "key"), as_output(expr, "value"))
    return rows.found_in(label, table)


def without(frame: CaptureFrame, labels: Any) -> CaptureFrame:
    """``df.drop(labels)``. A label that no row has is no error."""
    rows, _ = _plan_of(frame)
    label = _label_of(rows)
    if isinstance(labels, (Labels, ListOfUnknowns)):
        labels = labels.series
    if isinstance(labels, kinds.series):
        source, value = _plan_of(labels)
        _check_types(rows, label, source, value)
        plan = source.reading([value]).select(as_output(value, "label"))
        return frame._filtered(~rows.member(label, plan))
    given = [*labels] if is_list_like(labels) else [labels]
    if any(isinstance(item, Unknown) for item in given):
        raise NeedsRows("drop of a label that only the database knows")
    return frame._filtered(~label.isin(given))


def picked(owner: Any, labels: CaptureSeries) -> Any:
    """``df.loc[labels]``: the rows in the order of the labels."""
    of_frame = isinstance(owner, kinds.frame)
    frame = owner if of_frame else owner._as_frame("value")
    rows, columns = _plan_of(frame)
    label = _label_of(rows)
    source, wanted = _plan_of(labels)
    _check_types(rows, label, source, wanted)
    _check_unique(rows, label, "rows picked by labels")
    names = stored_names(columns)
    exprs = [as_output(expr, names[name]) for name, expr in columns.items()]
    index = RowIndex.of(rows.index.names or [None], names.values())
    (stored,) = index.columns
    taken = {*names.values(), stored}
    place, key = (_free(name, taken) for name in ("place", "wanted"))
    table = rows.reading([label, *exprs]).select(label.alias(stored), *exprs)
    order = source.reading([wanted]).select(as_output(wanted, key))
    out = order.with_row_index(place).join(table, left_on=key, right_on=stored)
    out = out.sort(place).select(col(key).alias(stored), *map(col, names.values()))
    made = Rows(out, out, index)
    new = {name: col(name_in_plan) for name, name_in_plan in names.items()}
    if of_frame:
        return kinds.frame(owner._session, made, new)
    return kinds.series(owner._session, owner.name, made, new["value"])


def _free(name: str, taken: set[str]) -> str:
    while name in taken:
        name += "_"
    return name


kinds.labels = Labels
