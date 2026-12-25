"""SQL queries on the lazy engine."""

from pandas.lazy.sql_frontend.api import sql
from pandas.lazy.sql_frontend.errors import (
    SQLError,
    UnsupportedSQLError,
)

__all__ = ["SQLError", "UnsupportedSQLError", "sql"]
