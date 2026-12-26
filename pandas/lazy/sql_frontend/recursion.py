"""``WITH RECURSIVE``: a query that reads its own rows, until it gives no new ones.

The rest of the statement sees a source of rows. They are computed when the
statement runs, by running the recursive part again and again.
"""

from __future__ import annotations

from dataclasses import (
    dataclass,
    replace,
)
from typing import TYPE_CHECKING

import numpy as np
from sqlglot import exp

from pandas.core.dtypes.common import pandas_dtype

from pandas import (
    DataFrame,
    Series,
    concat,
)
from pandas.lazy.expr import (
    Expr,
    col,
)
from pandas.lazy.frame import LazyDataFrame
from pandas.lazy.plan import DataFrameSource
from pandas.lazy.sql_frontend.binder import parts_of
from pandas.lazy.sql_frontend.errors import (
    SQLError,
    only,
    unsupported,
)
from pandas.lazy.sql_frontend.kinds import (
    Val,
    masked_name,
    null_like,
)
from pandas.lazy.sql_frontend.names import (
    Output,
    Relation,
)
from pandas.lazy.sql_frontend.values import (
    Values,
)
from pandas.lazy.sql_frontend.zones import zone_of

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Mapping,
    )

    from pandas._typing import DtypeObj

    from pandas.lazy.optimize.cardinality import ColumnStats
    from pandas.lazy.schema import Schema
    from pandas.lazy.sql_frontend.binder import Statement
    from pandas.lazy.sql_frontend.names import Names
    from pandas.lazy.types import LazyDtype

    RunQuery = Callable[[Statement, exp.Expr, Mapping[str, Output]], Output]


class RowsWhenRun:
    """Rows that are computed when they are read, once in each run of a plan."""

    name: str
    _rows: DataFrame | None = None

    def rows(self) -> DataFrame:
        if self._rows is None:
            self._rows = self._run()
        return self._rows

    @property
    def has_run(self) -> bool:
        return self._rows is not None

    def forget(self) -> None:
        self._rows = None

    def _run(self) -> DataFrame:
        raise NotImplementedError


@dataclass
class Recursion(RowsWhenRun):
    """What gives the rows of a recursive query."""

    name: str
    first: LazyDataFrame
    # reads the rows of ``last``, those that the step before added
    step: LazyDataFrame
    last: DataFrameSource
    # UNION: only rows that are not there yet count
    distinct: bool

    def _run(self) -> DataFrame:
        empty = self.last.df
        try:
            new = collected(self.first)
            if self.distinct:
                new = new.drop_duplicates(ignore_index=True)
            parts = [new]
            while len(new):
                self.last.df = new
                self.last._stats_cache.clear()
                new = collected(self.step)
                if self.distinct and len(new):
                    if len(parts) > 1:
                        parts = [concat(parts, ignore_index=True)]
                    known = len(parts[0])
                    both = concat([parts[0], new], ignore_index=True)
                    is_new = ~both.duplicated().to_numpy()[known:]
                    new = new[is_new].reset_index(drop=True)
                parts.append(new)
        finally:
            self.last.df = empty
            self.last._stats_cache.clear()
        return concat(parts, ignore_index=True)


def collected(frame: LazyDataFrame) -> DataFrame:
    # (a plan of its own each time: an optimized one holds for the rows it read)
    rows = LazyDataFrame(frame._plan, frame.schema).collect()
    assert isinstance(rows, DataFrame)
    return rows


class SourceWhenRun(DataFrameSource):
    """Rows that are computed when a plan that reads them runs, such as those of a
    recursive query."""

    def __init__(self, computed: RowsWhenRun, schema: Schema) -> None:
        self.computed = computed
        # (named, so that no pass looks at the rows for them)
        self.columns = tuple(schema.names)
        self._cached_schema = None
        self._stats_cache = {}
        self._frame_schema = [schema]
        self._read_from = schema

    @property
    def df(self) -> DataFrame:  # type: ignore[override]
        return self.computed.rows()

    def frame(self) -> DataFrame:
        rows = super().frame()
        # (the first rows of a table are read without an optimization before)
        self.computed.forget()
        return rows

    def refresh_schema_cache(self, seen: dict[int, bool] | None = None) -> bool:
        # before each optimization: the tables it reads may have changed since
        self.computed.forget()
        self._stats_cache.clear()
        return False

    def invalidate_schema_cache(self) -> None:
        self.refresh_schema_cache()

    def _estimate_row_count_impl(self) -> int | None:
        return len(self.df) if self.computed.has_run else None

    def column_statistics(self, name: str) -> ColumnStats | None:
        return super().column_statistics(name) if self.computed.has_run else None

    def __repr__(self) -> str:
        columns = list(self.columns or ())
        return f"SourceWhenRun({self.computed.name!r}, columns={columns})"


@dataclass
class _Column:
    label: str
    # None for a column that is only NULL so far
    dtype: LazyDtype | None
    kind: str
    missing: bool
    is_date: bool


def reads_itself(node: exp.Expr, name: str) -> bool:
    return any(
        isinstance(part, exp.Table) and part.name.lower() == name.lower()
        for part in parts_of(node)
    )


def recursive_query(
    statement: Statement,
    cte: exp.CTE,
    labels: list[str],
    ctes: Mapping[str, Output],
    run_query: RunQuery,
) -> Output:
    """The result of ``name AS (first UNION [ALL] step)``, where ``step`` reads
    ``name``."""
    name, query = cte.alias, cte.this
    if not isinstance(query, exp.Union) or reads_itself(query.this, name):
        raise unsupported(cte, "a recursive query other than one part UNION another")
    only(query, "this", "expression", "distinct")
    names = statement.names
    first = run_query(statement, query.this, ctes)
    if len(labels) > len(first.columns):
        raise SQLError(f"{name!r} has {len(first.columns)} columns")
    labels = labels + [label for label, _ in first.columns[len(labels) :]]
    columns = [
        _column(statement, first, label, physical)
        for label, (_, physical) in zip(labels, first.columns, strict=True)
    ]
    while True:
        last, own = _source(columns, names)
        frame = LazyDataFrame(last, last.resolve_schema())
        # (made again with what is known of the columns: a part of it that gives
        # NULL makes them NULL in the rows it reads)
        step = run_query(
            statement, query.expression.copy(), {**ctes, name: Output(frame, own)}
        )
        if len(step.columns) != len(columns):
            raise SQLError(
                f"the parts of {name!r} have {len(columns)} and "
                f"{len(step.columns)} columns"
            )
        known = [
            _with_step(column, _column(statement, step, column.label, physical))
            for column, (_, physical) in zip(columns, step.columns, strict=True)
        ]
        if known == columns:
            break
        columns = known
    physical = [new for _, new in own]
    recursion = Recursion(
        name,
        _as_columns(statement, name, first, columns, physical),
        _as_columns(statement, name, step, columns, physical),
        last,
        bool(query.args.get("distinct")),
    )
    source = SourceWhenRun(recursion, last.resolve_schema())
    return Output(LazyDataFrame(source, source.resolve_schema()), own)


def _column(statement: Statement, output: Output, label: str, physical: str) -> _Column:
    names = statement.names
    if physical in output.untyped:
        return _Column(label, None, "null", True, False)
    values = Values(Relation(output.frame, []), names, {})
    is_date = physical in names.dates or names.held.get(physical) == "date"
    missing = names.may_miss(physical)
    value = Val(col(physical), missing)
    kind = values.kind(value)
    if kind not in ("int", "float", "bool", "text", "object", "time", "date"):
        raise unsupported(
            exp.column(label), f"a column of kind {kind} in a recursive query"
        )
    expr = _plain(values, value)
    kind = {"object": "text", "date": "time"}.get(kind, kind)
    if zone_of(values, value) is not None:
        kind = "time with a zone"
    return _Column(label, values.dtype(expr), kind, missing, is_date)


def _plain(values: Values, value: Val) -> Expr:
    """``value`` in the type that the column has in all steps."""
    kind, expr = values.kind(value), value.expr
    if kind == "date":
        expr = values.moment(value)
    elif kind == "object" or (
        kind == "text" and values.dtype(expr).categorical is not None
    ):
        expr = expr.cast("str")
    elif kind == "int":
        expr = values._wide(value, exp.null())
    return values.with_room(expr) if value.missing else expr


def _with_step(column: _Column, step: _Column) -> _Column:
    if column.dtype is None and step.dtype is not None:
        return replace(step, missing=True)
    return replace(column, missing=column.missing or step.missing)


def _source(
    columns: list[_Column], names: Names
) -> tuple[DataFrameSource, list[tuple[str, str]]]:
    """A table of such columns without a row, and their names."""
    own, empty = [], {}
    for column in columns:
        name = names.fresh(column.label, column.missing)
        if column.is_date:
            names.dates.add(name)
        own.append((column.label, name))
        empty[name] = Series([], dtype=_dtype(column))
    return DataFrameSource(DataFrame(empty)), own


def _dtype(column: _Column) -> DtypeObj:
    if column.dtype is None:
        return pandas_dtype("Int64")
    dtype = column.dtype.to_pandas_dtype()
    if column.missing and isinstance(dtype, np.dtype) and dtype.kind in "iub":
        return pandas_dtype(masked_name(dtype))
    return dtype


def _as_columns(
    statement: Statement,
    name: str,
    output: Output,
    columns: list[_Column],
    physical: list[str],
) -> LazyDataFrame:
    """The columns of ``output`` in the types and names of ``columns``."""
    values = Values(Relation(output.frame, []), statement.names, {})
    exprs = []
    for column, (_, old), new in zip(columns, output.columns, physical, strict=True):
        dtype = _dtype(column)
        given = _column(statement, output, column.label, old)
        if given.dtype is None:
            exprs.append(null_like(column.dtype).cast(dtype).alias(new))
            continue
        if given.kind != column.kind and (given.kind, column.kind) != ("int", "float"):
            raise SQLError(
                f"column {column.label!r} of {name!r} is of kind {column.kind} in the "
                f"first part and {given.kind} in the other: CAST one of them"
            )
        expr = _plain(values, Val(col(old), given.missing))
        if column.is_date and not given.is_date:
            expr = expr.dt.floor("D")
        if values.dtype(expr).to_pandas_dtype() != dtype:
            expr = expr.cast(dtype)
        exprs.append(expr.alias(new))
    return output.frame.select(*exprs)
