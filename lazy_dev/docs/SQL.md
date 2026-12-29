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

`SQLContext` keeps the tables for any number of queries:

```python
from pandas.lazy import SQLContext, scan

ctx = SQLContext(orders=scan("orders.parquet"), customers=customers)
ctx.sql("SELECT count(*) AS n FROM orders").collect()

ctx.register("large", ctx.sql("SELECT * FROM orders WHERE price > 100"))
ctx.tables()  # ['customers', 'large', 'orders']
ctx.unregister("customers")
```

It keeps references to the frames and files, not data. A query registered as a
table is a view: it runs again in each query that reads it. A query takes the
tables as they are when `ctx.sql()` is called, so `large` still reads the old file if
`orders` is replaced later. `SQLContext(dialect="postgres")` sets the dialect of
all its queries. There is no `CREATE TABLE` or `CREATE VIEW`.

`sqlglot` (30.41.0 or newer) parses the text. It is an optional dependency, and
it is imported on the first call. Older versions give some functions another
meaning without an error, so they are refused. `pip install "sqlglot[c]"` gives
the compiled parser, about four times as fast.

## What is supported

- `SELECT` with `WHERE`, `GROUP BY` (also `ROLLUP`, `CUBE`, `GROUPING SETS`,
  `ALL`, with `GROUPING()`), `HAVING`, `QUALIFY`, `DISTINCT [ON]`, `ORDER BY`,
  `LIMIT` / `OFFSET`; `WITH [RECURSIVE]`; `VALUES`; `UNION`, `INTERSECT` and `EXCEPT`, with
  `ALL` and `BY NAME`; the tables `range()` and `generate_series()`, and
  `SELECT UNNEST(generate_series(a, b, step))`, whose ends can be columns.
- Inner, left, right, full, cross, semi, anti and natural joins, with `ON`
  conditions that are not only equalities, `USING`, tables after commas, and
  joins in parentheses.
- `ASOF [LEFT] JOIN`: the nearest row by a number or a time (`>=`, `>`, `<=` or
  `<`), with any number of equalities beside it. Of several right rows that are
  equally near, SQL does not say which one is taken.
- Subqueries as tables, as values, in `IN`, `EXISTS` and `= ANY`, also
  correlated ones. They become joins and group-bys: none runs once per row. A
  value from more than one row is an error when the query runs.
- Aggregates with `FILTER` and `DISTINCT`, quantiles, `corr`, and `first`, `last`
  and `any_value` with an `ORDER BY` of their own.
- Window functions: rankings, `lag` / `lead`, `first_value` / `last_value`
  (with `IGNORE NULLS` for the nearest value that is there),
  `ntile`, aggregates over a partition (also `DISTINCT` ones), running and moving
  aggregates, by rows (`ROWS 6 PRECEDING`) or by value (`RANGE INTERVAL 3 MONTH
  PRECEDING`), also ones that look ahead (`FOLLOWING`).
- Times plus and minus intervals, also ones whose length comes from a column:
  `d + INTERVAL (n) DAY`, `d - n * INTERVAL 1 MONTH`, `to_years(n)`. A month ends
  where the shorter month does: January 31 plus a month is the last of February.
  `INTERVAL (x) DAY` counts the whole days of a fraction, `x * INTERVAL 1 DAY` the
  fraction too, as in DuckDB.
- Object columns are read by what they hold: as text, also if there are numbers
  among the texts, as numbers, booleans or dates. The result has that type.
- Times with a time zone: `AT TIME ZONE`, `TIMESTAMPTZ`, and all that is done with
  other times. See below.
- `CASE`, `CAST`, `TRY_CAST`, `LIKE` / `ILIKE` with `ESCAPE`, regular expressions, and the
  common functions of numbers, texts and times.
- Tables are the frames that the caller names, or files by their path in quotes
  (Parquet, CSV, a directory).

`dialect=` names the dialect the text is written in (DuckDB's by default). It
decides how the text is read: whether `7 / 2` is `3`, or where NULL sorts.

A query with a part that is not supported raises `UnsupportedSQLError`; the
translation never passes over a part. Not supported today: a full or
right join after comma tables, `UNNEST` of anything but a series, `ASOF RIGHT` and `ASOF FULL`, `DISTINCT` in a window whose first row moves or that
looks ahead, windows by a number of groups, a column of text as `TIMESTAMPTZ`, and columns of lists, structs or maps other than to select them.
An interval of months that differs by row can only be added to a time, not selected or
compared.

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

## Times with a time zone

A column keeps the zone it has. Its hours, days and text are those of the clocks
there, and a day later is the same time on the next day, also when that day has 23 or
25 hours. `INTERVAL 24 HOUR` is always 24 hours.

DuckDB shows all of these times in one zone, that of its session. There is no session
here, so a time that names no zone gets one from what it meets: in `z > '2021-06-01'`
or `coalesce(z, n)` it is a time in the zone of `z`. `CAST(n AS TIMESTAMPTZ)` and
`TIMESTAMPTZ '2021-06-01'` mean UTC; `n AT TIME ZONE 'Europe/Berlin'` says another
zone. `now()` has the zone of this machine.

Where the clocks are set back, a time that they show twice is the second one. Where
they are set forward, 2:30 is half an hour after the change. Both are as in DuckDB,
but these differ:

- `date_trunc('hour', z)` is never after `z`. DuckDB gives the second one o'clock for
  both hours.
- `z - y` is the time that passed. DuckDB counts days by the calendar.
- An interval of days that was made in a subquery counts 24 hours for each day.

## Differences from DuckDB

- `//` cuts the fraction off for fractions too. DuckDB divides them plainly.
- Decimals are computed as float64, and integers of more than 64 bits too. A sum
  of 64-bit integers that does not fit in one wraps around.
- `NaN` is NULL, so it is not equal to itself and sorts with the NULLs.
- Text sorts and compares by its characters; collations are not known.
- `CASE` computes every branch for every row. A `CAST` in a branch sees NULL in the
  rows that do not take the branch, so it does not fail for them. In a `WHERE` with
  `AND`, a `CAST` reads every row: put the condition and the `CAST` in a `CASE`.
- `TRY_CAST` finds the texts that can be converted with regular expressions. It gives
  NULL for some forms that DuckDB reads: hexadecimal numbers, years that do not have
  four digits, `epoch` and `infinity` as times. The time `24:00` is an error.
- `ROUND` and a cast to `DECIMAL` round halves away from zero, by the value times 10, 100,
  ... as DuckDB does for a `DOUBLE`: `Expr.round(digits, "half_away_from_zero")`.
- The parts of a recursive query must give columns of one kind. DuckDB rounds the
  fractions of the second part where the first one gives whole numbers.
- A recursive query runs to its end before the rest of the statement: one that
  never ends does not end with a `LIMIT` around it either.
- A window by value needs whole numbers or times to order by. Whole numbers in a
  column of floats are fine; a fraction there is an error when the query runs.
- Moving sums, means and extremes by value, and moving extremes by rows, are
  computed as float64.

## How it works

A plan starts with only those columns of each table whose names are anywhere in the
query (`Statement.mentioned`), so that no later step carries the rest. A SELECT with `*`,
a table whose columns get new names (`t AS t (a, b)`) and a query with a NATURAL JOIN
take all.

The package is `pandas/lazy/sql_frontend/`:

| Module | Contents |
|---|---|
| `api.py`, `parse.py` | the function, and the call of `sqlglot` |
| `context.py` | `SQLContext` |
| `tables.py` | frames and files as tables; which columns may hold a missing value |
| `names.py`, `binder.py` | one name in the plan for each column; which column a name means |
| `values.py`, `functions.py`, `try_cast.py` | expressions and conditions |
| `kinds.py` | constants, columns and the kinds of values |
| `zones.py` | times with a time zone |
| `intervals.py` | intervals, and dates a number of months later |
| `sources.py`, `matching.py` | `FROM`: which tables a condition ties together, where conditions go |
| `asof.py` | `ASOF JOIN` |
| `subqueries.py` | subqueries as joins |
| `select.py`, `aggregates.py`, `rollup.py` | the clauses of a `SELECT` |
| `windows.py`, `frames.py` | window functions, and which rows they read |
| `recursion.py` | `WITH RECURSIVE` |

Rows have no order in SQL, so the inner joins are marked as free in order
(`Join.any_order`), and the optimizer puts them in the order that costs least
([OPTIMIZER.md](OPTIMIZER.md), "Join Order"). Nor is there one for rows that tie in an
`ORDER BY` (`Sort.any_ties`). A sort of a lazy frame keeps the order of its input for
them: a join or group-by below that gave it up runs again when the sort finds ties. That
doubled the time of TPC-DS q34, q49 and q71. Tables that no equality ties together are
joined last. The coarser sets of a `ROLLUP` are made from the groups of the finer ones where the aggregates
allow it (sums, counts, means, smallest and largest values).

A recursive query is a source of rows in the plan. When the plan runs, the source
runs the first part, and then the second part on the rows of the last step until it
gives none (for `UNION`: no new ones).

It only builds plans from the public lazy operations. The engine has no
knowledge of SQL.

## Checks

- `pandas/tests/lazy/test_sql.py`: arguments, errors, results written out.
- `pandas/tests/lazy/test_sql_duckdb.py`: written and random queries against
  DuckDB, over NumPy, masked, Arrow and Parquet tables.
  `LAZY_SQL_SEEDS=6000` runs more random ones.
- `pandas/tests/lazy/test_sql_time_zones.py`: times with a zone against DuckDB, around
  the hours when clocks change.
- `lazy_dev/benchmarks/bench_sql.py`: the 22 TPC-H queries from their SQL text,
  against DuckDB's answers and the hand-written lazy queries.
- `lazy_dev/benchmarks/bench_tpcds.py`: the 99 TPC-DS queries, against DuckDB.
  All give its answer. Times are in [THREE_ENGINES.md](../benchmarks/THREE_ENGINES.md).
- `lazy_dev/benchmarks/sql_suites.py`: public SQL test suites (SQLite's, DuckDB's
  and DataFusion's), each query against DuckDB on the same tables. Its text says
  where to get them; they are not part of the repository.
