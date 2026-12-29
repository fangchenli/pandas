"""``pandas.lazy.sql``."""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
)

from pandas.compat._optional import import_optional_dependency

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pandas import DataFrame
    from pandas.lazy.frame import LazyDataFrame


def sql(
    query: str,
    tables: Mapping[str, DataFrame | LazyDataFrame] | None = None,
    /,
    *,
    dialect: str = "duckdb",
    **frames: DataFrame | LazyDataFrame,
) -> LazyDataFrame:
    """
    Make a lazy query from SQL.

    The query runs in the lazy engine, on the frames and files themselves: no
    database is involved, and nothing is read before ``collect()``.

    Parameters
    ----------
    query : str
        One ``SELECT`` statement (``WITH`` and ``UNION`` included).
    tables : mapping of str to DataFrame or LazyDataFrame, optional
        The tables of the query by name.
    dialect : str, default "duckdb"
        The dialect the query is written in, as ``sqlglot`` names it
        (``"postgres"``, ``"snowflake"``, ...). It decides how the text is read,
        for example whether ``7 / 2`` is ``3`` and where ``ORDER BY`` puts NULL.
    **frames : DataFrame or LazyDataFrame
        More tables, by keyword.

    Returns
    -------
    LazyDataFrame
        The query, which other lazy operations can go on with.

    Raises
    ------
    pandas.lazy.SQLError
        If the query is not valid, or names a table or column that is not there.
    pandas.lazy.UnsupportedSQLError
        If the query is valid and has a part that is not supported. Nothing is
        passed over silently.

    See Also
    --------
    pandas.lazy.SQLContext : Tables by name, for any number of queries.

    Notes
    -----
    Needs the ``sqlglot`` package, which reads the query.

    A missing value (``NaN``, ``NaT``, ``None``, ``pd.NA``) is NULL, with SQL's
    rules: a comparison with it is unknown, it matches nothing in a join, it is a
    group of its own in ``GROUP BY``, and the sum of no values is NULL.

    A table can also be a file, by its path in quotes: ``FROM 'data.parquet'``.

    Examples
    --------
    >>> import pandas as pd
    >>> from pandas.lazy import sql
    >>> df = pd.DataFrame({"city": ["Rome", "Oslo", "Rome"], "sales": [3, 5, 4]})
    >>> sql("SELECT city, sum(sales) AS total FROM t GROUP BY city", t=df).collect()
       city  total
    0  Rome      7
    1  Oslo      5
    """
    import_optional_dependency(
        "sqlglot",
        extra="pandas.lazy.sql needs it to read a query.",
        min_version="30.41.0",
    )
    from pandas.lazy.sql_frontend.parse import translate

    given: dict[str, Any] = {**(tables or {}), **frames}
    return translate(query, given, dialect)
