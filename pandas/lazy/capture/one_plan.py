"""``capture(function, tables)``: eager pandas code as one plan. Nothing is run."""

from __future__ import annotations

import inspect
import linecache
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
)

import pandas as pd
from pandas.lazy.capture.base import planned_method
from pandas.lazy.capture.columns import col
from pandas.lazy.capture.frame import CaptureFrame
from pandas.lazy.capture.lines import in_pandas
from pandas.lazy.capture.replacing import Replacements
from pandas.lazy.capture.rows import (
    REFUSALS,
    Rows,
    Unsupported,
    as_output,
    reason,
    row_numbers,
)
from pandas.lazy.capture.series import CaptureSeries
from pandas.lazy.capture.session import Session
from pandas.lazy.capture.unrun import (
    UNRUN,
    NeedsRows,
    NotWritten,
    RowOfTotals,
    TableOfTotals,
    Unknown,
)
from pandas.lazy.capture.unrun_wide import (
    COLUMN_VALUES,
    ColumnValues,
)
from pandas.lazy.capture.values import (
    check_stored,
    dtype_of,
    is_scalar,
    literal,
)
from pandas.lazy.frame import (
    LazyDataFrame,
    concat,
)
from pandas.lazy.plan import (
    Project,
    one_row_source,
    with_table_name,
)
from pandas.lazy.type_inference import TEXT_AS_CATEGORIES

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Mapping,
    )

    from pandas.lazy.expr import Expr

Table = pd.DataFrame | LazyDataFrame


class CaptureError(NotImplementedError):
    """Code that ``capture`` cannot make one plan of."""


def capture(
    func: Callable[..., Any],
    /,
    *args: Any,
    column_values: Mapping[str, list[Any]] | None = None,
    **kwargs: Any,
) -> Any:
    """
    Make a lazy query from a function that is written for eager pandas.

    The function is called once, with stand-ins for its tables, which note what is
    done to them. Nothing is run and no rows are looked at. What comes out is the
    query that handwritten lazy code would give. The function itself, and the
    DataFrames given to it, stay as they are.

    Parameters
    ----------
    func : callable
        A function that takes tables and returns a DataFrame, a Series or a total,
        such as a sum, or several of these.
    *args, **kwargs
        What to call it with. Each DataFrame and ``LazyDataFrame`` (such as
        ``scan(path)``), also in a dict, list or tuple, is a table. Everything else
        is a fixed value: the function sees it as it is, and it is part of the query.
    column_values : dict of str to list, optional
        The values of columns that become columns themselves, in steps such as
        ``pivot_table``. Each value gets a column, and all others are left out, so
        name all that the table may hold.

    Returns
    -------
    LazyDataFrame, or a tuple, list or dict of them
        For a DataFrame, a query with the same columns. Group keys, and other labels
        with a meaning, come first. Row numbers are left out.

        For a Series, its labels as columns, and a column of its values with its
        name, or ``"value"``. For a total, one row with a column ``"value"``. For a
        dict of totals, one row with a column for each.

        For a tuple, a list, or a dict with tables in it, the same with a query for
        each item.

    Raises
    ------
    pandas.lazy.capture.CaptureError
        If the function needs rows, as in ``if df["x"].sum() > 0``, has a step
        without a plan, or returns something else. It names the line.

    See Also
    --------
    pandas.lazy.capture.Session.run : Run the function step by step instead. It can
        do all that pandas does, and returns what pandas would.

    Examples
    --------
    >>> from pandas.lazy.capture import capture
    >>> def above_average(orders, least=0):
    ...     orders = orders[orders["price"] > least]
    ...     large = orders[orders["price"] > orders["price"].mean()]
    ...     return large.groupby("city")["price"].sum()
    >>> orders = pd.DataFrame(
    ...     {"city": ["Rome", "Oslo", "Rome"], "price": [3.0, 5.0, 7.0]}
    ... )
    >>> query = capture(above_average, orders, least=1)
    >>> query.collect()
       city  price
    0  Rome    7.0

    It is a ``LazyDataFrame`` like any other. In SQL, its tables have the names of
    the parameters:

    >>> print(capture(lambda orders: orders[["city"]], orders).to_query())
    SELECT
      orders.city
    FROM orders
    """
    session = _Unrun()
    bound = inspect.signature(func).bind(*args, **kwargs)
    given = _Given(session)
    for name, value in bound.arguments.items():
        bound.arguments[name] = given.stand_in(bound.signature.parameters[name], value)
    values = ColumnValues(column_values)
    token, values_token = UNRUN.set(True), COLUMN_VALUES.set(values)
    try:
        replacements = Replacements(session)
        positional = map(replacements.of, bound.args)
        out = _queries_of(replacements.of(func)(*positional, **bound.kwargs))
    except (NeedsRows, Unsupported) as err:
        raise CaptureError(_with_line(err)) from None
    finally:
        UNRUN.reset(token)
        COLUMN_VALUES.reset(values_token)
    values.check_used()
    return out


def _queries_of(result: Any) -> Any:
    """What ``capture`` gives for what the function returned."""
    if type(result) in (list, tuple) and result:
        return type(result)(_query_of(part) for part in result)
    if type(result) is dict and any(map(_is_table, result.values())):
        return {name: _query_of(part) for name, part in result.items()}
    return _query_of(result)


def _is_table(value: object) -> bool:
    return isinstance(value, (CaptureFrame, CaptureSeries, TableOfTotals, RowOfTotals))


def _query_of(result: Any) -> LazyDataFrame:
    if isinstance(result, TableOfTotals):
        return _rows_of_totals(result)
    if isinstance(result, RowOfTotals) and not result.is_frame:
        name = "value" if result.name is None else result.name
        return _rows_of_totals(result.to_frame(name))
    if isinstance(result, Unknown):
        return _one_row({"value": result.expr})
    if type(result) is dict:
        row = RowOfTotals.of(result)
        result = result if row is None else row
    if isinstance(result, RowOfTotals):
        return _one_row(_by_text(result.by_label))
    return _outputs(result)


class _Unrun(Session):
    """A session in which whatever would run raises."""

    def _record(self, kind: str, what: str, why: str) -> None:
        raise NeedsRows(f"{what} has no plan: {why}")


def _with_line(err: BaseException) -> str:
    """Its message, and the line of the code that led to it."""
    if isinstance(err, NeedsRows) and err.line is not None:
        return f"{err}{_shown(*err.line)}"
    trace, line = err.__traceback__, ""
    while trace is not None:
        file, number = trace.tb_frame.f_code.co_filename, trace.tb_lineno
        shown = _shown(file, number)
        if not in_pandas(file) and shown:
            line = shown
        elif line:
            break  # what the code called
        trace = trace.tb_next
    return f"{err}{line}"


def _shown(file: str, number: int) -> str:
    code = " ".join(linecache.getline(file, number).split())
    return f"\n  {Path(file).name}:{number}  {code}" if code else ""


class _Given:
    """The arguments, with stand-ins for the tables in them."""

    def __init__(self, session: Session) -> None:
        self._session = session
        self._names: set[str] = set()

    def stand_in(self, parameter: inspect.Parameter, value: Any) -> Any:
        if parameter.kind is inspect.Parameter.VAR_KEYWORD:
            return {name: self._of(name, item) for name, item in value.items()}
        return self._of(parameter.name, value)

    def _of(self, name: str, value: Any) -> Any:
        if isinstance(value, Table):
            return self._table(name, value)
        if type(value) is dict:
            return {key: self._of(str(key), item) for key, item in value.items()}
        if type(value) in (list, tuple):
            return type(value)(
                self._of(f"{name}_{i}", item) for i, item in enumerate(value, 1)
            )
        return value

    def _table(self, name: str, value: pd.DataFrame | LazyDataFrame) -> CaptureFrame:
        while name in self._names:  # as in {"a": {"x": ...}, "b": {"x": ...}}
            name += "_"
        self._names.add(name)
        if isinstance(value, pd.DataFrame):
            rows, columns = _rows_of(name, value)
            source = rows.plain._plan
            assert isinstance(source, Project)
            source.input.table = name  # type: ignore[attr-defined]
        else:
            plan = with_table_name(value._plan, name)
            rows = Rows.unlabelled(LazyDataFrame(plan, value.schema))
            columns = {label: col(label) for label in value.columns}
        return CaptureFrame(self._session, rows, columns)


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
        raise CaptureError(f"the table {name!r}: {reason(err)}") from None


def _one_row(values: dict[str, Expr]) -> LazyDataFrame:
    plan = Project(one_row_source(), tuple(e.alias(n) for n, e in values.items()))
    return LazyDataFrame(plan, plan.resolve_schema())


def _by_text(values: dict[Any, Any]) -> dict[str, Expr]:
    """Values of one row, by the names that their columns get."""
    out = {str(label): _expr_of(value) for label, value in values.items()}
    if len(out) < len(values):
        raise NeedsRows("the result has two columns with one name")
    return out


def _expr_of(value: Any) -> Expr:
    if isinstance(value, NotWritten):
        raise NeedsRows(value.what)
    if not is_scalar(value):
        raise NeedsRows("totals beside something that is not a single value")
    return literal(value)


def _rows_of_totals(result: TableOfTotals) -> LazyDataFrame:
    """A row for each label: all totals in one row first, then below each other."""
    if not result.labels:
        raise NeedsRows("totals of no columns")
    columns = {str(name): values for name, values in result.columns.items()}
    if len(columns) < len(result.columns):
        raise NeedsRows("the result has two columns with one name")
    totals = _one_row(
        {
            f"{name}_{i}": _expr_of(value)
            for name, values in columns.items()
            for i, value in enumerate(values)
        }
    )
    label = "level_0" if "index" in columns else "index"
    if result.index_name is not None:
        label = str(result.index_name)
        if label in columns:
            raise NeedsRows("the result has two columns with one name")
    place = "row_number"
    while place in (label, *columns):
        place += "_"
    try:
        rows = concat(
            [
                totals.select(
                    literal(text).alias(label),
                    *[col(f"{name}_{i}").alias(name) for name in columns],
                    literal(i).alias(place),
                )
                for i, text in enumerate(result.labels)
            ]
        )
    except (TypeError, ValueError, NotImplementedError) as err:
        raise NeedsRows(f"totals of several types in one column: {err}") from None
    by, down = [place], [False]
    if result.sort is not None:
        by, down = [str(result.sort[0]), place], [result.sort[1], False]
    return rows.sort(*by, descending=down).select(label, *columns)


def _as_text(rows: Rows, expr: Expr) -> Expr:
    """Text that the code made categories is text in the result: what categories
    there are, only the rows can tell."""
    made = dtype_of(rows, expr) == TEXT_AS_CATEGORIES
    return expr.cast("str") if made else expr


def _outputs(result: Any) -> LazyDataFrame:
    """The query for what the code returned, with its labels as columns."""
    if type(result) not in (CaptureFrame, CaptureSeries):
        kind = type(result).__name__
        raise NeedsRows(
            f"the function returns something of type {kind}: it has to return a DataFrame, a Series, "
            "a total of a table, or several of these"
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
        raise NeedsRows(f"the result: {reason(err)}") from None
    names = [str(label) for label in columns]
    if len(set(names)) < len(names):
        raise NeedsRows("the result has two columns with one name")
    exprs = [
        as_output(_as_text(rows, expr), name)
        for name, expr in zip(names, columns.values(), strict=True)
    ]
    return rows.reading(exprs).select(*exprs)
