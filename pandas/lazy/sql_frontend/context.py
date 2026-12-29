"""``pandas.lazy.SQLContext``."""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
)

from pandas.lazy.sql_frontend.api import sql
from pandas.lazy.sql_frontend.errors import SQLError
from pandas.lazy.sql_frontend.tables import check_table

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pandas import DataFrame
    from pandas.lazy.frame import LazyDataFrame


class SQLContext:
    """
    Tables by name, for any number of SQL queries.

    A context keeps the frames it is given and does not copy or read them. A
    lazy frame is a view: it runs again in each query that reads it.

    Parameters
    ----------
    tables : mapping of str to DataFrame or LazyDataFrame, optional
        The first tables by name.
    dialect : str, default "duckdb"
        The dialect that all queries are written in; see ``pandas.lazy.sql``.
    **frames : DataFrame or LazyDataFrame
        More tables, by keyword.

    See Also
    --------
    pandas.lazy.sql : One query, with its tables, and the rules for all queries.

    Notes
    -----
    A query takes the tables as they are when ``sql`` is called. To replace or
    remove a table later changes neither that query nor a table made from it.

    Examples
    --------
    >>> import pandas as pd
    >>> from pandas.lazy import SQLContext
    >>> df = pd.DataFrame({"city": ["Rome", "Oslo", "Rome"], "sales": [3, 5, 4]})
    >>> ctx = SQLContext(orders=df)
    >>> ctx.register("large", ctx.sql("SELECT * FROM orders WHERE sales > 3"))
    >>> ctx.tables()
    ['large', 'orders']
    >>> ctx.sql("SELECT count(*) AS n FROM large").collect()
       n
    0  2
    """

    def __init__(
        self,
        tables: Mapping[str, DataFrame | LazyDataFrame] | None = None,
        /,
        *,
        dialect: str = "duckdb",
        **frames: DataFrame | LazyDataFrame,
    ) -> None:
        self._dialect = dialect
        self._tables: dict[str, DataFrame | LazyDataFrame] = {}
        for name, table in {**(tables or {}), **frames}.items():
            self.register(name, table)

    def __repr__(self) -> str:
        return f"SQLContext(tables={self.tables()}, dialect={self._dialect!r})"

    def sql(self, query: str) -> LazyDataFrame:
        """
        Make a lazy query from SQL, on the tables of this context.

        Nothing is read before ``collect()``.

        Parameters
        ----------
        query : str
            One ``SELECT`` statement (``WITH`` and ``UNION`` included).

        Returns
        -------
        LazyDataFrame
            The query, which can also be registered as a table.

        Raises
        ------
        pandas.lazy.SQLError
            If the query is not valid, or names a table or column that is not
            there.
        pandas.lazy.UnsupportedSQLError
            If the query is valid and has a part that is not supported.

        See Also
        --------
        pandas.lazy.sql : The rules for queries.
        """
        return sql(query, self._tables, dialect=self._dialect)

    def register(self, name: str, table: DataFrame | LazyDataFrame) -> None:
        """
        Add a table, in place of the one that has this name.

        Parameters
        ----------
        name : str
            The name of the table in queries. Upper and lower case are the same
            in a query unless the name is in quotes there.
        table : DataFrame or LazyDataFrame
            A frame, a file by ``scan()``, or a query.
        """
        if not isinstance(name, str):
            raise TypeError(
                f"the name of a table must be a str, got {type(name).__name__}"
            )
        check_table(table, name)
        self._tables[name] = table

    def unregister(self, name: str) -> None:
        """
        Remove a table. Its data is left alone.

        Parameters
        ----------
        name : str
            The name as it was registered.

        Raises
        ------
        pandas.lazy.SQLError
            If there is no such table.
        """
        if name not in self._tables:
            known = ", ".join(map(repr, self.tables())) or "none"
            raise SQLError(f"no table {name!r}; the tables registered are: {known}")
        del self._tables[name]

    def tables(self) -> list[str]:
        """
        Give the names of the tables.

        Returns
        -------
        list of str
            The names, sorted.
        """
        return sorted(self._tables)
