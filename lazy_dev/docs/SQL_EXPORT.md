# Lazy queries and eager code as SQL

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

Eager pandas code can be written too, see [Eager code](#eager-code).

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
- A DECIMAL column beside a float column, or beside a mean, is compared as a float. pandas
  compares a `Decimal` with a float exactly, so a tie can come out the other way. A float
  constant that is not exact, as in `rate >= 0.05`, is refused: `Decimal("0.05")` is right.

## Not written

Row labels (`set_index`, `reset_index()`) of lazy frames, `join_asof` with a tolerance or to the
nearest row, windows by time, medians of moving windows, quantiles other than linear,
times with a zone or nanoseconds, and the less common functions of texts and times.
Regular expressions are written for
DuckDB and PostgreSQL only, without look-around, `\b` or back references.
PostgreSQL has no `//` and `%` of fractions here. Infinity as a constant is not written,
so neither is `replace([np.inf, -np.inf], np.nan)`.

## Eager code

`capture(function, tables)` makes one lazy query of eager pandas code (see
[EAGER_CAPTURE.md](EAGER_CAPTURE.md#one-plan-capturefunction-tables)), and `to_query`
writes it like any other:

```python
from pandas.lazy.capture import capture

def above_average(orders):
    large = orders[orders["price"] > orders["price"].mean()]
    return large.groupby("city")["price"].sum()

print(capture(above_average, orders).to_query(not_null="data"))
```

A table has the name of its parameter, or its key in a dict. `tables_1`, `tables_2` are
those of a list `tables`. The query may be used in other lazy queries first. All that is
said above holds.

**Nothing is run, and no value is looked at.** Frames without rows, but with the
right columns and types, give the same text. What a look at the rows had decided
would be wrong for other rows, so the code cannot depend on it:

- The total of a column, `shape[0]`, `quantile` and `iloc[0]` of a column are
  subqueries. Arithmetic with them, and comparing columns to them, adds to the text.
- `describe()`, `corr()`, `agg(["min", "max"])` and `pd.DataFrame({"missing":
  df.isna().sum(), ...})` are tables of totals, a row for each label. Columns and rows
  can be taken out of them, and they can be rounded, turned (`.T`) and sorted. As a
  result their labels are a first column `index`.
- `df.agg({...})`, `df.isna().sum()` and `quantile([0.25, 0.75])` give one total for
  each label. They can be read by label, added up, or unpacked. Totals of the same
  rows are written as one query.
- `len` of a frame or a column is a subquery too.
- A True/False column from the side of a left join that may find no partner: `==`,
  `!=`, `&` and `|` are written with eager's rule (`COALESCE(flag <> TRUE, TRUE)`).
  `~flag` and `df[flag]` are NULL for the rows without a partner, which are then
  left out; eager pandas raises an error if there is one.
- `if`, `int`, `float` and `print` of such a value raise
  `CaptureError`, as does all that a session would leave to eager pandas. The error
  names the line of the code. `except` in the code does not catch it.

**The result** may be a frame, a Series or a single value (a column `value`), or
several totals in a dict or in a frame of one row. Group keys and other labels with
a meaning become the first columns. Row numbers are left out.

A function that returns several results in a tuple, a list or a dict gives as many
queries, in the same.

**Row labels** are data once `set_index` or a group-by made them. Labels that are the
number of the row need an order of the rows, as `shift` does. They can be used to drop
or pick rows (`df.drop(other.index)`, `df.loc[groups.idxmax()]`), in `isin` and
comparisons, and to put a column of some of the rows beside all of them.

**Values that become columns.** `pivot_table`, `unstack`, `crosstab` and
`get_dummies` make a column for each value of another one. Which there are, only the
rows know, so the caller names them:

```python
capture(report, orders, column_values={"status": ["open", "paid", "void"]})
```

Each named value gets a column, in the order that pandas gives them, also if no row
has it (pandas then leaves it out). A value that is not named gets none, and nothing
says so: name all that the table may hold. If a name is missing, the error tells for
which column of the code. Tables with `margins`, or with columns of several levels
(`values` as a list), are not written.

**The order of rows** is what it is for a lazy query: `head`, `cumsum`, `shift` or
`drop_duplicates(subset)` need a sort before them, or `row_order=`. Eager code often
counts on the order of the file, and the error then asks for it.

Differences from running the code, beside those above:

- Text becomes a time by the rules of the database, and only if it is in ISO form.
  A text that is no time or number is an error of the database.
- `astype` of a missing value to an integer gives NULL, where pandas raises.
- `qcut` with quantiles that are equal gives the lower of the bins, where pandas
  raises. A correlation with a column of one value is NULL.
- `merge_asof` with several rows of one time in the right table: the database picks.
- `df[["a", "b"]] = df["x"].str.split(..., expand=True)` takes as many parts as there
  are names, whatever the texts hold.
- `iloc[0]` and `item()` of a column without rows give NULL, where pandas raises.
- A function of a row (`apply(axis=1)`) or a group that would raise for one of them,
  such as `None + 1`, gives NULL there.
- `df.drop(labels)` and `df.loc[labels]` pass over a label that no row has, where
  pandas raises.
- A logarithm of 0 or less, and a root of less than 0, give NULL, where NumPy gives
  minus infinity or NaN.
- A period (`dt.to_period("M")`) is its text, `2024-01`, and a bin of `cut` is its
  label. Both sort and group as in pandas.
- `map` with a Series raises for keys that are there twice, as pandas does. If the
  plan shows that the keys are unique (a group-by, `drop_duplicates`) it is a left
  join, else a subquery, which the database lets fail for a second row.

`np.where` and `np.select` are written if all choices are of one kind. Their result
can only go to the frame that it was made of. The function gets another `pd` and
`np` for this, and so do the functions of the same module that it calls. Functions
of other modules do not.

The functions of NumPy for each value are written where SQL has them: `log`, `sqrt`,
`exp`, `floor`, `sign`, `maximum`, `isnan`, the operators and a few more.

Months are written as `dt.to_period(...)`, or as `Grouper(freq="MS")` beside another
key. `resample`, and a `Grouper` that is the only key, also give a row for each bin
without rows. The text makes them with `GENERATE_SERIES`, from the first to the last
bin (of each group), so for DuckDB and PostgreSQL only. The bins can be parts of a
day, days, weeks, months (`MS`, `ME`), quarters and years (`QS`, `YS`), with the usual
`closed`, `label` and `origin`.

`rolling("2h")` has `sum`, `mean`, `min`, `max` and `count`, for rows sorted by the
time that is their index. SQL's window by `RANGE` also has the later rows of the same
time, which pandas leaves out, so the text joins two windows: the times before, and
the rows of this time so far.

`interpolate()` without arguments is written, for a column or in a function of a group.

`astype("category")` of text has categories that only the rows know. Grouping, sorting
and comparing do not need them; `.cat`, `value_counts` and `observed=False` do, and
raise.

For DuckDB only: `str.title` and a quantile of times. `str.extract` takes patterns
whose groups always match, without names and choices.

Not written, beside what capture itself does not plan: bins that are named by edges
that depend on the rows (`cut` with a number, `qcut` without `labels`), a row for each
category that has none (`observed=False`), `std` of windows by time, bins of several
days or weeks, and arithmetic with row labels. The 32 typical scripts of
`lazy_dev/capture` and the 22 TPC-H queries can all be written.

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
| `totals.py` | a value that a plan of its own gives, in an expression |

Each step adds its clause to the `SELECT` so far. SQL applies the clauses in one
order, so a step that comes too late for its clause closes the `SELECT` as a CTE
and starts another one that reads it. A step that is read twice becomes one CTE.

The order of rows is carried along, in hidden columns (`__order_1`) where the
output does not hold it. A step with windows passes its row numbers on
(`__place_1`), so that the windows of a later step see ties in the same order.
Hidden columns that nothing reads are left out at the end.

For eager code, `capture/one_plan.py` calls the function and hands over the plan.
`capture/unrun.py` has the switch that keeps capture from running anything, and the
stand-in for a total, whose expression holds the plan of the total.

## Checks

- `pandas/tests/lazy/test_to_query.py`: texts, options, errors.
- `pandas/tests/lazy/test_to_query_duckdb.py`: random plans, their row order, and
  the queries of the SQL tests written back as SQL, all against DuckDB.
  `LAZY_SQL_SEEDS=2500` runs more. `pandas.lazy.sql` reads each text of a random
  plan or program too, and has to give the same rows.
- `test_capture_to_query.py` and `test_capture_to_query_duckdb.py`: the same for
  eager code, with random programs. `CAPTURE_SEEDS=2500` runs more.
- `lazy_dev/sql_export/`: TPC-H, TPC-DS, ClickBench, and PostgreSQL.
