"""``LazyDataFrame.to_query``."""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Literal,
)

from pandas.compat._optional import import_optional_dependency

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pandas import DataFrame
    from pandas.lazy.frame import LazyDataFrame


def to_query(
    query: LazyDataFrame,
    tables: Mapping[str, DataFrame | LazyDataFrame],
    dialect: str,
    not_null: Literal["data"] | Mapping[str, str | list[str]] | None,
    row_order: Mapping[str, str | list[str]] | None,
) -> str:
    """The text of ``query``; see ``LazyDataFrame.to_query``."""
    import_optional_dependency(
        "sqlglot", extra="to_query needs it to write SQL.", min_version="30.41.0"
    )
    from pandas.lazy.sql_writer.plans import PlanWriter
    from pandas.lazy.sql_writer.tables import Tables

    writer = PlanWriter(Tables(query._plan, tables, dialect, not_null, row_order))
    return writer.write(query._plan).sql(dialect=dialect, pretty=True)
