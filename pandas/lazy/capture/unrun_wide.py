"""Steps that make a column for each value of another one, for code that is not run.

Which values there are, only the rows know, so the caller names them
(``to_query(..., column_values=)``). Each of them becomes a column, also if no row
has it.
"""

from __future__ import annotations

from contextvars import ContextVar
from typing import (
    TYPE_CHECKING,
    Any,
    cast,
)

import pandas as pd
from pandas.lazy.capture import kinds
from pandas.lazy.capture.base import planned_method
from pandas.lazy.capture.rows import Unsupported
from pandas.lazy.capture.unique import (
    is_a_count_or_sum,
    is_unique,
)
from pandas.lazy.capture.unrun import (
    NeedsRows,
)
from pandas.lazy.capture.values import (
    dtype_of,
    is_label,
    is_missing,
    level_number,
    literal,
)
from pandas.lazy.expr import (
    lit,
    when,
)
from pandas.lazy.ir import FieldRef

if TYPE_CHECKING:
    from collections.abc import Hashable

    from pandas.lazy.capture.frame import CaptureFrame
    from pandas.lazy.capture.rows import Rows
    from pandas.lazy.capture.series import CaptureSeries
    from pandas.lazy.expr import Expr

# aggregates of a cell that are given wherever there is a row
_ALWAYS_GIVEN = ("sum", "count", "nunique", "size", "prod")


class ColumnValues(dict[Any, list[Any]]):
    """``column_values=`` of ``to_query``, and which of them were needed."""

    def __init__(self, given: Any) -> None:
        super().__init__()
        self.used: set[Hashable] = set()
        # a frame has been made whose columns have a name, which steps forget here
        self.names_columns = False
        for name, values in ({} if given is None else dict(given)).items():
            if isinstance(values, str) or not pd.api.types.is_list_like(values):
                raise TypeError(f"column_values of {name!r} need a list")
            # (as Python's numbers and texts, not NumPy's)
            plain = [v.item() if hasattr(v, "item") else v for v in values]
            if not plain or any(is_missing(value) for value in plain):
                raise ValueError(f"column_values of {name!r}: none, or a missing one")
            if len(set(plain)) < len(plain):
                raise ValueError(f"column_values of {name!r}: one is there twice")
            self[name] = plain

    def check_used(self) -> None:
        unused = [name for name in self if name not in self.used]
        if unused:
            raise ValueError(
                f"column_values of {unused[0]!r}: the code makes no columns of it"
            )


COLUMN_VALUES: ContextVar[ColumnValues] = ContextVar("column_values")


def values_of(name: Hashable, rows: Rows, expr: Expr) -> list[Any]:
    """The values of a column that the caller named, in pandas' order of columns."""
    given = COLUMN_VALUES.get()
    if name not in given:
        raise NeedsRows(
            f"the values of {name!r} become columns here, and only the rows tell "
            f"which there are: name them with column_values={{{name!r}: [...]}}"
        )
    given.used.add(name)
    values = given[name]
    dtype = dtype_of(rows, expr)
    if dtype.categorical is not None:
        order = dtype.categorical.categories.tolist()
        if not {*values} <= {*order}:
            raise NeedsRows(f"column_values of {name!r} are not all categories of it")
        return sorted(values, key=order.index)
    kind: type | tuple[type, ...]
    if dtype.is_string():
        kind = str
    elif dtype.is_boolean():
        kind = bool
    elif dtype.is_numeric():
        kind = (int, float)
    else:
        raise Unsupported("columns for values that are not text, numbers or booleans")
    if not all(
        isinstance(v, kind) and (kind is bool or not isinstance(v, bool))
        for v in values
    ):
        raise NeedsRows(f"column_values of {name!r} are not of the type of the column")
    return sorted(values)


def spread(
    cells: CaptureFrame,
    index: list[Hashable],
    across: Hashable,
    value: Hashable,
    fill_value: Any,
    *,
    always_given: bool,
) -> CaptureFrame:
    """``cells``, one row for each value of ``index`` and ``across``, as a table.

    ``fill_value`` is for the cells that are not there.
    """
    rows, columns = cells._plan()
    names = values_of(across, rows, columns[across])
    key, cell = columns[across], columns[value]
    parts: dict[Hashable, Expr] = {name: columns[name] for name in index}
    filled = fill_value is not None and not is_missing(fill_value)
    for i, name in enumerate(names):
        chosen = when(key == literal(name))
        parts[f"cell {i}"] = chosen.then(cell).otherwise(lit(None))
        if filled and not always_given:
            parts[f"there {i}"] = chosen.then(lit(1)).otherwise(lit(None))
    if len(parts) < len(index) + len(names):
        raise Unsupported("a key with the name of a cell")
    each = kinds.frame(cells._session, rows, parts)
    grouped = planned_method(type(each), "groupby")(each, index)
    wide = grouped[[name for name in parts if name not in index]]._run("max", "max")
    rows, made = wide._plan()
    out: dict[Hashable, Expr] = {}
    for i, name in enumerate(names):
        expr = made[f"cell {i}"]
        if filled and always_given:
            expr = expr.fill_null(fill_value)
        elif filled:
            missing = made[f"there {i}"].is_null()
            expr = when(missing).then(lit(fill_value)).otherwise(expr)
        out[name] = expr
    return _wide(cells, rows, out, across)


def _wide(
    like: CaptureFrame, rows: Rows, columns: dict[Hashable, Expr], name: Hashable
) -> CaptureFrame:
    out = kinds.frame(like._session, rows, columns)
    out._columns_name = name
    COLUMN_VALUES.get().names_columns = True
    return out


def unstack(
    self: CaptureSeries, level: Any, fill_value: Any, sort: bool
) -> CaptureFrame:
    rows = self._plan()[0]
    names = [*rows.index.names]
    if sort is not True or rows.index.kind != "columns" or len(names) < 2:
        raise Unsupported("unstack of labels of one level, or without a sort")
    if not all(map(is_label, names)) or len({*names, "__cell"}) <= len(names):
        raise Unsupported("levels without names of their own")
    across = names[level_number(names, level)]
    labelled, index = rows.with_labels()
    if not is_unique(labelled._plan, {*index.columns}):
        raise Unsupported("labels that may be there twice")
    cells = planned_method(kinds.frame, "reset_index")(self._as_frame("__cell"))
    rows, columns = cells._plan()
    ir = columns["__cell"]._ir
    given = isinstance(ir, FieldRef) and is_a_count_or_sum(labelled._plan, ir.name)
    return spread(
        cells,
        [name for name in names if name != across],
        across,
        "__cell",
        fill_value,
        always_given=given,
    )


def pivoted(
    cells: CaptureFrame,
    index: list[Hashable],
    columns: list[Hashable],
    value: Hashable,
    func: str,
    fill_value: Any,
) -> CaptureFrame:
    """``pivot_table`` from its cells: one row for each group."""
    if len(columns) != 1 or not index:
        raise Unsupported("a table without rows, or with columns of several levels")
    given = func in _ALWAYS_GIVEN
    if not given:
        # eager leaves out a cell without a value, and so a row without any
        rows, mine = cells._plan()
        cells = kinds.frame(
            cells._session, *rows.filter(mine, mine[value].is_not_null())
        )
    out = spread(cells, index, columns[0], value, None, always_given=given)
    if fill_value is None or is_missing(fill_value):
        return out
    # (which here also takes the place of a missing value)
    rows, made = out._plan()
    filled = {name: expr.fill_null(fill_value) for name, expr in made.items()}
    return _wide(out, rows, filled, columns[0])


def normalized(table: CaptureFrame, how: Any) -> CaptureFrame:
    """``crosstab(normalize=)``: the share of each cell."""
    if how in (True, "all"):
        out = table / table.sum().sum()
    elif how in ("columns", 1):
        out = table / table.sum()
    elif how in ("index", 0):
        out = table.div(table.sum(axis=1), axis=0)
    else:
        raise ValueError("Not a valid normalize argument")
    out = out.fillna(0)
    out._columns_name = table._columns_name
    return out


def dummies(
    data: CaptureFrame | CaptureSeries,
    columns: list[Hashable] | None,
    how: dict[str, Any],
) -> CaptureFrame:
    """``pd.get_dummies``: the first of the other columns, then one for each value."""
    if how["dummy_na"]:
        raise Unsupported("dummy_na")
    mine: dict[Hashable, Expr]
    if isinstance(data, kinds.series):
        rows, value = data._plan()
        mine = {data.name: value}
        coded = [data.name]
    else:
        rows, mine = cast("CaptureFrame", data)._plan()
        coded = columns or []
    values = {name: values_of(name, rows, mine[name]) for name in coded}
    # eager pandas names and types them, from categoricals without a row
    none = {n: pd.Categorical([], categories=pd.Index(v)) for n, v in values.items()}
    like: pd.DataFrame
    if isinstance(data, kinds.series):
        like = pd.get_dummies(pd.Series(none[data.name], name=data.name), **how)
    else:
        like = pd.get_dummies(pd.DataFrame(none), columns=coded, **how)
    out = {name: expr for name, expr in mine.items() if name not in coded}
    first = int(bool(how["drop_first"]))
    tests = [mine[name] == literal(v) for name in coded for v in values[name][first:]]
    for label, test, dtype in zip(like.columns, tests, like.dtypes, strict=True):
        if label in out:
            raise Unsupported("a column named like another one")
        flag = test.fill_null(False)
        out[label] = flag if dtype == bool else flag.cast(dtype)
    return kinds.frame(data._session, rows, out)
