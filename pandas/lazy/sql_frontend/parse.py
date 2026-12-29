"""Reads the text of a query with ``sqlglot`` and starts its translation."""

from __future__ import annotations

import re
from typing import (
    TYPE_CHECKING,
)

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from pandas.lazy.sql_frontend.binder import Statement
from pandas.lazy.sql_frontend.errors import (
    SQLError,
    unsupported,
)
from pandas.lazy.sql_frontend.names import Names
from pandas.lazy.sql_frontend.select import (
    labelled,
    run_query,
)
from pandas.lazy.sql_frontend.tables import check_table

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pandas import DataFrame
    from pandas.lazy.frame import LazyDataFrame


def translate(
    query: str, tables: Mapping[str, DataFrame | LazyDataFrame], dialect: str
) -> LazyDataFrame:
    for name, table in tables.items():
        check_table(table, name)
    if not isinstance(query, str):
        raise TypeError(f"the query must be a str, got {type(query).__name__}")
    try:
        statements = [s for s in sqlglot.parse(query, read=dialect) if s is not None]
        # (a comment after the last semicolon)
        statements = [s for s in statements if not isinstance(s, exp.Semicolon)]
    except SqlglotError as err:
        # (the message underlines the place for a terminal)
        message = re.sub(r"\x1b\[\d*m", "", str(err))
        raise SQLError(f"cannot read the query: {message}") from err
    except ValueError as err:
        # (an unknown dialect)
        raise SQLError(str(err)) from err
    if len(statements) != 1:
        raise SQLError(f"expected one statement, got {len(statements)}")
    (node,) = statements
    if not isinstance(node, (exp.Query, exp.Values)):
        raise unsupported(node, "only queries (SELECT) can be run")
    for part in node.find_all(exp.Placeholder, exp.Parameter):
        raise unsupported(part, "a query takes no parameters; write the value")
    return labelled(run_query(Statement(tables, Names(), node), node, {}))
