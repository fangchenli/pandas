"""The tables of the database that the sources of a plan stand for."""

from __future__ import annotations

import os
from typing import (
    TYPE_CHECKING,
    Literal,
)

from sqlglot import (
    Dialect,
    exp,
)

from pandas import DataFrame
from pandas.lazy.ir import FieldRef
from pandas.lazy.plan import (
    CSVSource,
    DataFrameSource,
    LogicalPlan,
    ParquetSource,
    Project,
)
from pandas.lazy.sql_frontend.tables import may_miss
from pandas.lazy.sql_writer.errors import UnnamedTable

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pandas.lazy.frame import LazyDataFrame

Source = DataFrameSource | ParquetSource | CSVSource


def _plan_of(name: str, table: object) -> LogicalPlan | DataFrame:
    from pandas.lazy.frame import LazyDataFrame

    if isinstance(table, DataFrame):
        return table
    if isinstance(table, LazyDataFrame):
        plan = table._plan
        # (``df.lazy()`` picks every column)
        while isinstance(plan, Project) and all(
            isinstance(e._ir, FieldRef) for e in plan.exprs
        ):
            plan = plan.input
        if isinstance(plan, Source):
            return plan
    raise TypeError(
        f"table {name!r} must be a DataFrame, or a lazy frame of one or of a file "
        f"without other steps, got {type(table).__name__}"
    )


def _is_source(node: Source, table: LogicalPlan | DataFrame) -> bool:
    if isinstance(node, DataFrameSource):
        return node.df is (table.df if isinstance(table, DataFrameSource) else table)
    return type(node) is type(table) and node.path == table.path


def _columns(
    given: Mapping[str, str | list[str]] | None, names: set[str] | None, what: str
) -> dict[str, list[str]]:
    given = given or {}
    unknown = set() if names is None else set(given) - names
    if unknown:
        raise ValueError(f"{what} names unknown tables: {sorted(unknown)}")
    return {k: [v] if isinstance(v, str) else list(v) for k, v in given.items()}


def _named_sources(query: LogicalPlan) -> dict[str, Source]:
    """The tables that ``capture`` named, also those that only a value reads."""
    from pandas.lazy.sql_writer.plans import plans_read_by

    found: dict[str, Source] = {}
    for node in plans_read_by(query):
        if isinstance(node, Source) and node.table is not None:
            found.setdefault(node.table, node)
    return found


class Tables:
    """Names of tables, and what is known of their columns."""

    def __init__(
        self,
        query: LogicalPlan,
        given: Mapping[str, DataFrame | LazyDataFrame],
        dialect: str,
        not_null: Literal["data"] | Mapping[str, str | list[str]] | None,
        row_order: Mapping[str, str | list[str]] | None,
    ) -> None:
        self.dialect = dialect
        self.keywords = set(Dialect.get_or_raise(dialect).tokenizer_class.KEYWORDS)
        self.plans = {name: _plan_of(name, table) for name, table in given.items()}
        # those that ``capture`` named, which the caller may name in another way
        self.named = _named_sources(query)
        # (``self`` is the one table without a name, as in ``LazyDataFrame.sql``)
        # (the arguments of a captured function that only other results read have
        # names too, which are not known here)
        names = None if self.named else {*given, "self"}
        if isinstance(not_null, str) and not_null != "data":
            raise ValueError(f"not_null must be 'data' or a mapping, got {not_null!r}")
        self.look = not_null == "data"
        self.not_null = _columns(
            None if isinstance(not_null, str) else not_null, names, "not_null"
        )
        self.row_order = _columns(row_order, names, "row_order")

    def name_of(self, node: Source) -> tuple[str, exp.Expr | None]:
        """The name of a source, and the function that reads it if it is a file."""
        for name, table in self.plans.items():
            if _is_source(node, table):
                return name, None
        if node.table is not None:
            if not _is_source(node, self.named[node.table]):
                raise UnnamedTable(
                    f"the query reads two tables that are both called {node.table!r}: "
                    "name each one, as in to_query(orders=orders, customers=customers)"
                )
            return node.table, None
        if isinstance(node, ParquetSource) and self.dialect == "duckdb":
            path = os.fspath(node.path)
            if not os.path.isdir(path):
                name = os.path.basename(path).split(".")[0].replace("*", "") or "file"
                call = exp.Anonymous(
                    this="read_parquet", expressions=[exp.Literal.string(path)]
                )
                return name, call
        if isinstance(node, DataFrameSource) and not self.plans and not self.named:
            self.plans["self"] = node.df
            return "self", None
        columns = ", ".join(node.resolve_schema().names[:4])
        raise UnnamedTable(
            "the query reads a table that has no name, or that the code made itself "
            f"(columns {columns}, ...). Name each one: to_query(orders=orders, "
            "customers=customers)"
        )

    def may_miss(self, node: Source, table: str, column: str) -> bool:
        if column in self.not_null.get(table, ()):
            return False
        return not self.look or may_miss(node, column, {})
