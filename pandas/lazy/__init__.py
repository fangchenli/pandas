"""
Lazy pandas - opt-in lazy query mode for pandas DataFrames.

This module provides a lazy evaluation mode for pandas, allowing users
to build query plans that are optimized before execution. It needs ``pyarrow``.

Entry Points
------------
**From DataFrame**: Use DataFrame.lazy() to enter lazy mode:

    >>> import pandas as pd
    >>> from pandas.lazy import col, lit
    >>> df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
    >>> ldf = df.lazy()  # All columns
    >>> ldf = df.lazy("a", "b")  # Specific columns
    >>> ldf = df.lazy(col("a"), col("b"))  # Using expressions

**From Files**: Use scan() to lazily read files:

    >>> from pandas.lazy import scan, col
    >>> ldf = scan("data.parquet")
    >>> ldf = scan("data/*.parquet")  # Glob patterns
    >>> ldf = scan("s3://bucket/data.parquet")  # URLs

**From SQL**: Use sql() to query frames and files (needs ``sqlglot``):

    >>> from pandas.lazy import sql
    >>> ldf = sql("SELECT a, sum(b) AS b FROM t GROUP BY a", t=df)

    SQLContext() keeps the tables for any number of queries:

    >>> from pandas.lazy import SQLContext
    >>> ctx = SQLContext(t=df)
    >>> ldf = ctx.sql("SELECT max(b) AS b FROM t")

Expression Building
-------------------
col(name)
    Reference a column by name.
lit(value)
    Create a literal value.

Query Execution
---------------
collect()
    Execute the query and return a DataFrame.
explain()
    Show the query plan without executing.

Examples
--------
>>> import pandas as pd
>>> from pandas.lazy import col, lit
>>> df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})

# Simple column selection
>>> result = df.lazy("a", "b").collect()

# Column with alias
>>> result = df.lazy(col("a").alias("new_a")).collect()

# View the query plan
>>> print(df.lazy("a", "b").explain())

# Lazy file scanning with predicate pushdown
>>> from pandas.lazy import scan, col
>>> ldf = scan("data.parquet")
>>> result = ldf.filter(col("value") > 100).collect()
"""

from pandas.compat._optional import import_optional_dependency

import_optional_dependency("pyarrow")

from pandas.lazy.expr import (
    coalesce,
    col,
    lit,
    when,
)
from pandas.lazy.frame import (
    LazyDataFrame,
    concat,
)
from pandas.lazy.scan import scan
from pandas.lazy.sql_frontend.api import sql
from pandas.lazy.sql_frontend.context import SQLContext
from pandas.lazy.sql_frontend.errors import (
    SQLError,
    UnsupportedSQLError,
)
from pandas.lazy.sql_writer.errors import SQLWriteError

__all__ = [
    "LazyDataFrame",
    "SQLContext",
    "SQLError",
    "SQLWriteError",
    "UnsupportedSQLError",
    "coalesce",
    "col",
    "concat",
    "lit",
    "scan",
    "sql",
    "when",
]
