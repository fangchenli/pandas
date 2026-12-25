# Lazy queries as SQL

`LazyDataFrame.to_query` writes a lazy query as one `SELECT`, for a database that
holds the same tables. It is the way back from [`pandas.lazy.sql`](SQL.md).
Nothing is run.

```python
from pandas.lazy import col

query = (
    orders.lazy()
    .join(customers, on="customer")
    .filter(col("price") > 10)
    .group_by("region")
    .agg(col("price").sum().alias("total"))
    .sort("total", descending=True)
)
print(query.to_query(orders=orders, customers=customers, dialect="postgres"))
```

The frames are given by the name of their table in the database. `sqlglot` writes
the text of each dialect. DuckDB and PostgreSQL are tested; other dialects are
written by the same rules and not run.

## What the text promises

- The rows and values of `collect()`, with a missing value as NULL.
- The order of the last `sort`. Rows that tie come in any order.
- Or an error: a step without SQL of the same meaning raises `SQLWriteError`. A
  column that cannot be written raises only if something reads it.

It is written from the query as it was put together, not from the optimized plan:
the database has its own optimizer, and the text reads like the code.

## Missing values

pandas and SQL answer differently for missing values, so the text says what pandas
does. Each of these is left out where it cannot matter:

| pandas | in the text |
|---|---|
| the sum of no values is 0 | `COALESCE(SUM(x), 0)` |
| rows with a missing key are in no group | `WHERE NOT key IS NULL` |
| missing keys match each other in a join | `a IS NOT DISTINCT FROM b` |
| `x != 1` is True for a missing NumPy value | `COALESCE(x <> 1, TRUE)` |
| missing values sort last | `NULLS LAST` |

By default every column may hold a missing value, since the table in the database
may hold rows that the frame does not. `not_null={"orders": ["id", "price"]}` names
columns that never do. `not_null="data"` looks at the frames instead: a shorter
text, right only for tables that miss no other values.

## The order of rows

A table in a database has no row order. `head`, `tail`, `shift`, `cum_sum`,
`first`, `distinct(subset)` and the like need a `sort` before them, or
`row_order={"orders": "id"}`, which names the columns that order the rows of a
table. Without either they raise. These columns, or those of the sort, should tell
all rows apart: where they tie, the database picks a first row by its own choice,
and may pick differently in two windows.

## Differences from `collect()`

- A division by zero gives NULL, where pandas gives infinity.
- Sums of integers are 64 bits wide. A database raises where pandas wraps around.
- Text sorts by the collation of the database.
- A database may keep values that a frame does not: decimals, or longer texts.

## Not written

Row labels (`set_index`, `reset_index()`), `join_asof`, windows by time, medians of
moving windows, quantiles other than linear, times with a zone or nanoseconds, and
the less common functions of texts and times. Regular expressions are written for
DuckDB and PostgreSQL only, without look-around, `\b` or back references.
PostgreSQL has no `ffill`, `bfill`, or `//` and `%` of fractions here.

## How it works

The package is `pandas/lazy/sql_writer/`:

| Module | Contents |
|---|---|
| `api.py`, `errors.py` | the function behind the method, and its error |
| `tables.py` | the names of the tables, their missing values and row order |
| `block.py` | one `SELECT` that is being put together |
| `plans.py` | the steps of a plan |
| `values.py` | expressions, aggregates and windows |
| `pieces.py` | small parts of SQL |

Each step adds its clause to the `SELECT` so far. SQL applies the clauses in one
order, so a step that comes too late for its clause closes the `SELECT` as a CTE
and starts another one that reads it. A step that is read twice becomes one CTE.

The order of rows is carried along, in hidden columns (`__order_1`) where the
output does not hold it. A step with windows passes its row numbers on
(`__place_1`), so that the windows of a later step see ties in the same order.
Hidden columns that nothing reads are left out at the end.

## Checks

- `pandas/tests/lazy/test_to_query.py`: texts, options, errors.
- `pandas/tests/lazy/test_to_query_duckdb.py`: random plans, their row order, and
  the queries of the SQL tests written back as SQL, all against DuckDB.
  `LAZY_SQL_SEEDS=2500` runs more.
- `lazy_dev/sql_export/`: TPC-H, TPC-DS, ClickBench, and PostgreSQL.
