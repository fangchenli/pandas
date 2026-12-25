# SQL on the lazy engine

`pandas.lazy.sql` turns a SQL query into a lazy plan. The optimizer and the
engine then run it like any other lazy query, on the frames and files
themselves. No database is involved, and nothing is read before `collect()`.

```python
from pandas.lazy import col, sql

totals = sql(
    """
    SELECT c.region, sum(o.price) AS total
    FROM orders o
    JOIN 'customers.parquet' c ON o.customer = c.id
    WHERE o.day >= DATE '2026-01-01'
    GROUP BY c.region
    ORDER BY total DESC
    """,
    orders=orders,  # a DataFrame or a LazyDataFrame
)
totals.filter(col("total") > 100).collect()  # the result is a lazy frame

orders.lazy().sql("SELECT count(*) AS n FROM self")
```

`sqlglot` (30.41.0 or newer) parses the text. It is an optional dependency, and
it is imported on the first call. Older versions give some functions another
meaning without an error, so they are refused.

## What is supported

- `SELECT` with `WHERE`, `GROUP BY` (also `ROLLUP`, `CUBE`, `GROUPING SETS`,
  `ALL`), `HAVING`, `QUALIFY`, `DISTINCT`, `ORDER BY`, `LIMIT` / `OFFSET`;
  `WITH`; `VALUES`; `UNION [ALL]`, `INTERSECT`, `EXCEPT`.
- Inner, left, right, full, cross, semi, anti and natural joins, with `ON`
  conditions that are not only equalities, `USING`, and tables after commas.
- Subqueries as tables, as values, in `IN`, `EXISTS` and `= ANY`, also
  correlated ones. They become joins and group-bys: none runs once per row.
- Aggregates with `FILTER`, `count(DISTINCT x)`, quantiles, `corr`.
- Window functions: rankings, `lag` / `lead`, `first_value` / `last_value`,
  `ntile`, aggregates over a partition, running and moving aggregates.
- `CASE`, `CAST`, `LIKE` / `ILIKE` with `ESCAPE`, regular expressions, and the
  common functions of numbers, texts and times.
- Tables are the frames that the caller names, or files by their path in quotes
  (Parquet, CSV, a directory).

`dialect=` names the dialect the text is written in (DuckDB's by default). It
decides how the text is read: whether `7 / 2` is `3`, or where NULL sorts.

A query with a part that is not supported raises `UnsupportedSQLError`; the
translation never passes over a part. Not supported today: recursive `WITH`,
`INTERSECT ALL` / `EXCEPT ALL`, `UNION BY NAME`, `FULL JOIN ... USING`, a full
or right join after comma tables, `sum(DISTINCT x)`, the length of a text in
bytes (`strlen`), and a subquery used as a value that is not certain to give at
most one row.

## Missing values are NULL

`NaN`, `NaT`, `None` and `pd.NA` are all NULL, and the rules are those of SQL,
not of pandas, whatever the storage of the column:

| | pandas | SQL |
|---|---|---|
| `x <> 1` where x is missing | True in a NumPy column | unknown: the row is left out |
| `NOT (x > 1)` where x is missing | True in a NumPy column | unknown: the row is left out |
| missing keys in a join | match each other | match nothing |
| missing keys in a group-by | left out | a group of their own |
| the sum of no values | 0 | NULL |
| `x NOT IN (...)` with a NULL in the list | | true for no row |

A comparison is translated for the answer that is wanted (`Values.holds`): the
rows where it is true, or the rows where it is false. An unknown row is in
neither. Where a column cannot hold a missing value (a look at the frame, or the
footer of the file), the shorter plan without these checks is made.

## Differences from DuckDB

- A date minus a date is an interval, also for columns without a time of day,
  where DuckDB gives a number of days.
- `//` cuts the fraction off for fractions too. DuckDB divides them plainly.
- Decimals are computed as float64.

## How it works

The package is `pandas/lazy/sql_frontend/`:

| Module | Contents |
|---|---|
| `api.py`, `parse.py` | the function, and the call of `sqlglot` |
| `tables.py` | frames and files as tables; which columns may hold a missing value |
| `names.py`, `binder.py` | one name in the plan for each column; which column a name means |
| `values.py`, `functions.py` | expressions and conditions |
| `sources.py`, `matching.py` | `FROM`: the order of the joins, where conditions go |
| `subqueries.py` | subqueries as joins |
| `select.py`, `aggregates.py`, `windows.py` | the clauses of a `SELECT` |

It only builds plans from the public lazy operations. The engine has no
knowledge of SQL.

## Checks

- `pandas/tests/lazy/test_sql.py`: arguments, errors, results written out.
- `pandas/tests/lazy/test_sql_duckdb.py`: written and random queries against
  DuckDB, over NumPy, masked, Arrow and Parquet tables.
  `LAZY_SQL_SEEDS=6000` runs more random ones.
- `lazy_dev/benchmarks/bench_sql.py`: the 22 TPC-H queries from their SQL text,
  against DuckDB's answers and the hand-written lazy queries.
