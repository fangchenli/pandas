"""What ``pandas.lazy.sql`` raises for a query it cannot run."""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
)

if TYPE_CHECKING:
    from sqlglot import exp


class SQLError(ValueError):
    """A query that is not valid SQL, or names a table or column that is not there."""


class UnsupportedSQLError(SQLError, NotImplementedError):
    """Valid SQL that lazy pandas does not run (yet)."""


def text_of(node: exp.Expr, limit: int = 80) -> str:
    """``node`` as SQL, for a message."""
    text = node.sql(dialect="duckdb")
    return text if len(text) <= limit else text[: limit - 3] + "..."


def unsupported(node: exp.Expr, why: str = "") -> UnsupportedSQLError:
    detail = f": {why}" if why else ""
    return UnsupportedSQLError(f"not supported in SQL: {text_of(node)}{detail}")


def only(node: exp.Expr, *known: str) -> None:
    """Raise if ``node`` has a part other than those the caller reads.

    A part of a query that the translation passes over would silently change
    its meaning, so each node is read through this.
    """
    for name, value in node.args.items():
        if name not in known and _is_given(value):
            raise unsupported(node, f"{name.strip('_').replace('_', ' ')}")


def _is_given(value: Any) -> bool:
    return value is not None and value is not False and value != []
