# What is missing

As of December 29, 2026. What was tried and did not pay is in the documents of each part;
the plans and standings of 2026 are in the history of this file
(`git show cc5ef4b4e3:lazy_dev/docs/ROADMAP.md`).

## Operations

| Missing | Note |
|---|---|
| `pivot` | its columns depend on the data, so a plan cannot know them |
| `explode`, `unnest` | columns of lists and structs are only passed through |
| `interpolate`, `update`, `merge_sorted`, `gather` by row numbers | |
| `map_batches` and Python functions in an expression | `pipe` works on the query; capture runs user code eagerly |
| windows of calendar months in `group_by_dynamic` | fixed lengths only |
| `scan` of JSON | raises `NotImplementedError` |
| frames with two columns of one name | raise a clear error |
| column labels that are not text, or in two levels | raise with what to write (`df.rename(columns=str).lazy()`) |
| an array or list as the constant of an expression | refused: its values would not follow the rows through a filter or a sort; put them into a column first. `isin` takes a list |
| a parameter in SQL (`?`, `$1`) | refused: write the value |
| CSV text that is not UTF-8 | raises `UnicodeDecodeError`, as `read_csv` without an `encoding`; `scan` takes none |

SQL: [SQL.md](SQL.md) lists what is refused.

## Engine

- **Python objects** (mixed columns, decimals made in Python or divided) go through
  pandas, on one thread. Decimal columns of Parquet files stay Arrow for most uses
  ([OPTIMIZER.md](OPTIMIZER.md)); a division, a power and a running sum do not yet.
- **Decimals held in Arrow beside objects.** A rank of a decimal column of a file, times
  a column of `Decimal` objects, gives numbers where eager raises `TypeError` (a float
  times a `Decimal`); a missing rank compared with a `Decimal` gives False where eager
  raises `InvalidOperation`.
- **Arrow decimals, `dtype_backend="pyarrow"`.** The planned type is Arrow's for `+`, `-`,
  `*` and a grouped sum. It is still not what runs for `p / 2` (planned `double`, a
  decimal runs), `p ** 2` (planned `int64`, a `double` runs) and a grouped mean (planned
  `double`, a decimal runs); the digits of an aggregate over a whole frame depend on
  the values.
- **TPC-H q21, the scans of the two group-bys by `l_orderkey`** read every row. The keys
  of the orders that the join keeps could go to them as a filter.
- **An engine kernel** for as-of joins and windows by time, which use pandas' own.
- **Partitioned folders** (`year=2026/`): the columns in the path are not read.
- **Files of one folder** take the columns and types of the first file. A later file that
  lacks a column gives missing values, its extra columns are dropped, and a column held as
  another kind of type (a number in one file, text in the next) is refused with the two
  file names. Another width of the same kind is read, but a result made of the rows of
  one file can come back in that file's width.
- **A time beside a date.** An Arrow column of times compared with a column of dates
  compares them as times. A NumPy column of times follows eager pandas there: never
  equal, and an order raises.
- **Whole numbers past 2**53 joined to floats.** NumPy keys compare as floats in every
  join, as in `pd.merge`, so whole numbers that share a float all match. With a nullable
  or an Arrow key on one side a semi or an anti join compares them exactly, while an
  inner join compares as floats or raises `ArrowInvalid`, as eager pandas does.
- **Parquet files whose texts are views** (`string_view`, as `tpchgen-cli` writes them).
  Arrow cannot filter them while it reads, so the scan filters after it has read, and a
  group-by numbers each row's text instead of reading codes. TPC-H q1 over 7.5M such rows
  takes about 210 ns of CPU a row, against 90 ns for the same files with plain strings.
- **Totals of a query inside it** (`totals.py`: `x > x.mean()`, the edges of
  `pd.qcut` in captured code) run before the query, each set as a query of its own,
  so the rows that they share with the query are computed once for each: a notebook
  with a date total and two `qcut` runs its filters four times. The values could come
  from one run that keeps the shared rows, where they fit in memory.
- **`str.count` of a pattern with `^` or `\b`** counts the place again after each
  match ("77" has two `^\d`), as eager pandas does: both ask Arrow's
  `count_substring_regex`, which searches on as if the text began there. Python's
  `re` finds one.
- **Small frames.** A query costs about half a millisecond to plan and start. A single
  filter is faster than eager pandas only from some hundred thousand rows on; a group-by
  or a join is about level at 1,000 rows.
- **More than 8 threads** help little in memory: short steps on one thread lie between the
  long ones. Decoding files takes all of them.
- **What is still read whole**, see [LARGER_THAN_MEMORY.md](LARGER_THAN_MEMORY.md).
- **Several machines** ([DISTRIBUTED.md](DISTRIBUTED.md)): run in one process and in
  containers on one host, not yet on a cluster.

## Waiting for others

Gaps in Arrow, pandas and other libraries, with what each would give:
[ARROW_GAPS.md](ARROW_GAPS.md) and the tracker in `upstream/`. The largest is Arrow's
decoding of Parquet: 55 to 85% of the processor time of a query on files.

## Before it could be more than a prototype

- Names: `pandas.lazy`, `col`, `collect` and the options are placeholders.
- The type rules in [EAGER_DIFFERENCES.md](EAGER_DIFFERENCES.md) need a decision by the
  maintainers, as does the default order of rows.
- The size of the code: see [PROPOSAL.md](PROPOSAL.md).
