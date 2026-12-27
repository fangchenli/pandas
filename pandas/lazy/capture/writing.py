"""Eager pandas code as SQL: the code is traced, and nothing runs."""

from __future__ import annotations

import inspect
import itertools
import linecache
from pathlib import Path
import types
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
)

import numpy as np

import pandas as pd
from pandas.lazy.capture.base import planned_method
from pandas.lazy.capture.columns import col
from pandas.lazy.capture.frame import CaptureFrame
from pandas.lazy.capture.lines import in_pandas
from pandas.lazy.capture.rows import (
    REFUSALS,
    Rows,
    Unsupported,
    as_output,
    reason,
    row_numbers,
)
from pandas.lazy.capture.series import CaptureSeries
from pandas.lazy.capture.session import Capture
from pandas.lazy.capture.unrun import (
    UNRUN,
    NeedsRows,
    NotWritten,
    RowOfTotals,
    TableOfTotals,
    Unknown,
    length,
)
from pandas.lazy.capture.unrun_numpy import UnrunNumpy
from pandas.lazy.capture.unrun_wide import (
    COLUMN_VALUES,
    ColumnValues,
)
from pandas.lazy.capture.values import (
    check_stored,
    is_scalar,
    literal,
)
from pandas.lazy.frame import LazyDataFrame
from pandas.lazy.sql_writer.api import writer_for
from pandas.lazy.sql_writer.errors import (
    SQLWriteError,
    UnnamedTable,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
        Mapping,
    )

    from pandas.lazy.ir import IRNode
    from pandas.lazy.sql_writer.plans import PlanWriter

Table = pd.DataFrame | LazyDataFrame


def to_query(
    func: Callable[..., Any],
    /,
    *args: Any,
    dialect: str = "duckdb",
    not_null: Literal["data"] | Mapping[str, str | list[str]] | None = None,
    row_order: Mapping[str, str | list[str]] | None = None,
    column_values: Mapping[str, list[Any]] | None = None,
    **kwargs: Any,
) -> str | list[str] | dict[str, str]:
    """
    Write a function of eager pandas code as SQL.

    The function is called with stand-ins for its DataFrames, which note what is
    done to them. Nothing is run and no values are looked at, so frames without
    rows, but with the right columns and types, do as well.

    Parameters
    ----------
    func : callable
        A function that takes DataFrames and returns a DataFrame, a Series or a
        single value, such as a sum, or several of these.
    *args, **kwargs
        What to call it with. A DataFrame stands for the table that has the name of
        its parameter. A dict of DataFrames gives the names of several tables.
    dialect, not_null, row_order
        As for ``LazyDataFrame.to_query``.
    column_values : dict of str to list, optional
        The values of columns that become columns themselves, in steps such as
        ``pivot_table``. Each value gets a column, and all others are left out, so
        name all that the table may hold.

    Returns
    -------
    str, or a list or dict of str
        One ``SELECT`` statement. The keys of a group-by, and other labels with a
        meaning, are its first columns. Row numbers are left out. A function that
        returns a list, a tuple or a dict with tables in it gives a statement for
        each. (A dict of single values is one statement, of one row.)

    Raises
    ------
    pandas.lazy.SQLWriteError
        If a step has no SQL with the same meaning, or none yet, or if the code looks
        at values itself, such as in ``if df["x"].sum() > 0``. It names the line.

    See Also
    --------
    pandas.lazy.LazyDataFrame.to_query : The same for a lazy query.

    Examples
    --------
    >>> from pandas.lazy.capture import to_query
    >>> def above_average(orders):
    ...     large = orders[orders["price"] > orders["price"].mean()]
    ...     return large.groupby("city")["price"].sum()
    >>> orders = pd.DataFrame({"city": ["Rome", "Oslo"], "price": [3.0, 5.0]})
    >>> print(to_query(above_average, orders, not_null="data"))
    SELECT
      orders.city,
      SUM(orders.price) AS price
    FROM orders
    WHERE
      orders.price > (
        SELECT
          AVG(orders_2.price) AS value
        FROM orders AS orders_2
      )
    GROUP BY
      orders.city
    ORDER BY
      orders.city ASC
    """
    session = _Unrun()
    bound = inspect.signature(func).bind(*args, **kwargs)
    tables: dict[str, LazyDataFrame] = {}
    given = {
        name: _stand_in(session, name, value, tables)
        for name, value in _arguments(bound)
    }
    if not tables:
        raise TypeError("no argument is a DataFrame, or a dict of them")
    _put_back(bound, given)
    replacements = _Replacements(func, session)
    values = ColumnValues(column_values)
    token, values_token = UNRUN.set(True), COLUMN_VALUES.set(values)
    try:
        positional = map(replacements.of, bound.args)
        result = replacements.of(func)(*positional, **bound.kwargs)

        def text(result: Any) -> str:
            writer = writer_for(tables, dialect, not_null, row_order)
            return _written(result, writer).sql(dialect=dialect, pretty=True)

        query: str | list[str] | dict[str, str]
        if type(result) in (list, tuple):
            query = [text(part) for part in result]
        elif type(result) is dict and any(map(_is_table, result.values())):
            query = {str(name): text(part) for name, part in result.items()}
        else:
            query = text(result)
    except (NeedsRows, Unsupported) as err:
        raise SQLWriteError(_with_line(err)) from None
    except UnnamedTable:
        raise SQLWriteError(
            "a table that the code makes itself, or a row for each category also "
            "where it has no rows, is not written as SQL"
        ) from None
    finally:
        UNRUN.reset(token)
        COLUMN_VALUES.reset(values_token)
    values.check_used()
    return query


def _is_table(value: object) -> bool:
    return isinstance(value, (CaptureFrame, CaptureSeries, TableOfTotals, RowOfTotals))


def _written(result: Any, writer: PlanWriter) -> Any:
    table = _table_of(result)
    if table is not None:
        return writer.write_rows(*table)
    row = _row_of(result)
    if row is not None:
        return writer.write_row(row)
    return writer.write(_outputs(result)._plan)


class _Unrun(Capture):
    """A session in which whatever would run raises."""

    def _record(self, kind: str, what: str, why: str) -> None:
        raise NeedsRows(f"{what} is not written as SQL: {why}")


def _with_line(err: BaseException) -> str:
    """Its message, and the line of the code that led to it."""
    trace, line = err.__traceback__, ""
    while trace is not None:
        file, number = trace.tb_frame.f_code.co_filename, trace.tb_lineno
        code = " ".join(linecache.getline(file, number).split())
        if not in_pandas(file) and code:
            line = f"\n  {Path(file).name}:{number}  {code}"
        elif line:
            break  # what the code called
        trace = trace.tb_next
    return f"{err}{line}"


def _arguments(bound: inspect.BoundArguments) -> Iterator[tuple[str, Any]]:
    """The arguments by name, also those of ``*args`` and ``**kwargs``."""
    for name, value in bound.arguments.items():
        kind = bound.signature.parameters[name].kind
        if kind is inspect.Parameter.VAR_KEYWORD:
            yield from value.items()
        elif kind is not inspect.Parameter.VAR_POSITIONAL:
            yield name, value
        elif any(isinstance(item, Table) for item in value):
            raise TypeError(f"tables in *{name} have no names; give a dict of them")


def _put_back(bound: inspect.BoundArguments, given: dict[str, Any]) -> None:
    for name, value in bound.arguments.items():
        kind = bound.signature.parameters[name].kind
        if kind is inspect.Parameter.VAR_KEYWORD:
            bound.arguments[name] = {key: given[key] for key in value}
        elif kind is not inspect.Parameter.VAR_POSITIONAL:
            bound.arguments[name] = given[name]


def _stand_in(
    session: Capture, name: str, value: Any, tables: dict[str, LazyDataFrame]
) -> Any:
    if type(value) is dict and any(isinstance(item, Table) for item in value.values()):
        return {k: _stand_in(session, str(k), v, tables) for k, v in value.items()}
    if not isinstance(value, Table):
        if type(value) in (list, tuple) and any(isinstance(v, Table) for v in value):
            raise TypeError(f"tables in the list {name!r} have no names; give a dict")
        return value
    if name in tables:
        raise ValueError(f"two tables with the name {name!r}")
    if isinstance(value, pd.DataFrame):
        rows, columns = _rows_of(name, value)
    else:
        rows = Rows.unlabelled(value)
        columns = {label: col(label) for label in value.columns}
    tables[name] = rows.plain
    return CaptureFrame(session, rows, columns)


def _rows_of(name: str, df: pd.DataFrame) -> tuple[Rows, dict[Any, Any]]:
    if not row_numbers(df.index):
        raise ValueError(
            f"the row labels of {name!r} are no column of a table; "
            "make them one with reset_index()"
        )
    if not all(isinstance(c, str) and not c.startswith("__") for c in df.columns):
        raise ValueError(f"the columns of {name!r} need names that are texts")
    if not df.columns.is_unique or len(df.columns) == 0:
        raise ValueError(f"{name!r} has no columns, or two with one name")
    df = df.reset_index(drop=True)
    try:
        check_stored(df)
        return Rows.of_frame(df)
    except Unsupported as err:
        raise SQLWriteError(f"the table {name!r}: {reason(err)}") from None


def _table_of(result: Any) -> Any:
    """What ``write_rows`` takes for several rows of totals."""
    if not isinstance(result, TableOfTotals):
        return None
    for value in itertools.chain(*result.columns.values()):
        if isinstance(value, NotWritten):
            raise SQLWriteError(value.what)
    if not all(isinstance(label, str) for label in result.labels):
        raise SQLWriteError("totals with labels that are not texts")
    if "index" in result.columns or not result.labels:
        raise SQLWriteError("totals with a column 'index', or without a row")
    columns = {
        str(name): [literal(value)._ir for value in values]
        for name, values in result.columns.items()
    }
    if len(columns) < len(result.columns):
        raise SQLWriteError("the result has two columns with one name")
    sort = None if result.sort is None else (str(result.sort[0]), result.sort[1])
    return "index", result.labels, columns, sort


def _row_of(result: Any) -> dict[str, IRNode] | None:
    """The values of one row, if the code returned totals, or a dict of some."""
    if isinstance(result, Unknown):
        return {"value": result.ir}
    if not isinstance(result, RowOfTotals):
        result = RowOfTotals.of(result)
    if result is None:
        return None
    values = {str(label): value for label, value in result.items()}
    if len(values) < len(result):
        raise SQLWriteError("the result has two columns with one name")
    if not all(is_scalar(value) for value in values.values()):
        raise SQLWriteError("totals beside something that is not a single value")
    return {name: literal(value)._ir for name, value in values.items()}


def _outputs(result: Any) -> LazyDataFrame:
    """The query for what the code returned, with its labels as columns."""
    if type(result) not in (CaptureFrame, CaptureSeries):
        raise SQLWriteError(
            f"the function returns a {type(result).__name__} that no table gave"
        )
    try:
        if isinstance(result, CaptureSeries):
            name = "value" if result.name is None else result.name
            result = result._as_frame(name)
        rows, columns = result._plan()
        frame = CaptureFrame(result._session, rows.renumbered(), columns)
        if frame._plan()[0].index.kind == "columns":
            frame = planned_method(CaptureFrame, "reset_index")(frame)
        rows, columns = frame._plan()
    except REFUSALS as err:
        raise SQLWriteError(f"the result: {reason(err)}") from None
    names = [str(label) for label in columns]
    if len(set(names)) < len(names):
        raise SQLWriteError("the result has two columns with one name")
    exprs = [as_output(e, n) for n, e in zip(names, columns.values(), strict=True)]
    return rows.reading(exprs).select(*exprs)


class _Replacements:
    """Copies of the functions of one module, in which ``pd`` and ``np`` are others.

    Functions that these may call get the same: those of the module, also in its
    lists and dicts, and those that a function has from the one it was made in.
    """

    def __init__(self, func: Callable[..., Any], session: Capture) -> None:
        self._names: dict[str, Any] = getattr(func, "__globals__", {})
        self._changed: dict[str, Any] = {"len": length, **self._names}
        # by the id of what they replace
        self._known: dict[int, Any] = {
            id(pd): session.pandas,
            id(np): UnrunNumpy(),
            id(self._names): self._changed,
        }
        for name, value in self._names.items():
            self._changed[name] = self.of(value)

    def of(self, value: Any) -> Any:
        """What takes the place of ``value``, or itself."""
        if id(value) in self._known:
            return self._known[id(value)]
        if isinstance(value, types.FunctionType):
            return self._copied(value) if value.__globals__ is self._names else value
        if type(value) not in (list, tuple, dict):
            return value
        self._known[id(value)] = value  # (it may be in itself)
        new: Any
        if type(value) is dict:
            new = {key: self.of(item) for key, item in value.items()}
            same = all(new[key] is value[key] for key in value)
        else:
            new = type(value)(self.of(item) for item in value)
            same = all(a is b for a, b in zip(new, value, strict=True))
        self._known[id(value)] = value if same else new
        return self._known[id(value)]

    def _copied(self, func: types.FunctionType) -> types.FunctionType:
        cells = [
            types.CellType() if _may_hold_functions(cell) else cell
            for cell in func.__closure__ or ()
        ]
        out = types.FunctionType(
            func.__code__,
            self._changed,
            func.__name__,
            func.__defaults__,
            tuple(cells) or None,
        )
        out.__kwdefaults__ = func.__kwdefaults__
        self._known[id(func)] = out  # before its variables: it may call itself
        for new, old in zip(cells, func.__closure__ or (), strict=True):
            if new is not old:
                new.cell_contents = self.of(old.cell_contents)
        return out


def _may_hold_functions(cell: types.CellType) -> bool:
    try:
        value = cell.cell_contents
    except ValueError:  # not filled in
        return False
    kinds = (types.ModuleType, types.FunctionType, list, tuple, dict)
    return isinstance(value, kinds)
