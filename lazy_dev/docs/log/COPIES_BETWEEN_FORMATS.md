# What crosses between NumPy and Arrow, measured

Dec 30 2026, lazy-pandas 7933a2cb31, 4-core cloud container, tables in memory, one
thread, each query once under `conversion_ledger()`. Times of the queries are the better
of two runs without a ledger. Script and raw numbers: `lazy-pandas-tools/copy-ledger` in
the project files.

NumPy tables come from `pd.read_parquet(path)`, so their text columns are Arrow data.
Arrow tables come from `pd.read_parquet(path, dtype_backend="pyarrow")`, so their columns
are in several chunks.

| benchmark | tables | queries, s | copied, MB | read in place, MB | time in all crossings, ms | share of the time |
|---|---|---|---|---|---|---|
| TPC-H scale 1 | NumPy | 0.99 | 3 | 4 | 4 | 0.4% |
| TPC-H scale 1 | Arrow | 1.52 | 573 | 2,280 | 92 | 6.0% |
| ClickBench, 2M rows | NumPy | 2.58 | 65 | 122 | 20 | 0.8% |
| ClickBench, 2M rows | Arrow | 2.87 | 369 | 459 | 67 | 2.3% |
| TPC-DS scale 1 | NumPy | 5.60 | 25 | 61 | 32 | 0.6% |
| TPC-DS scale 1 | Arrow | 5.91 | 508 | 8,496 | 186 | 3.2% |

The tables themselves hold 1.4 to 1.8 GB. "Read in place" is what an operator read of an
Arrow column without a copy, and NumPy numbers that Arrow wrapped. "Time in all
crossings" is the time inside the counted calls, copies and reads in place together; on
several threads it would be thread time against wall time.

## Where the copied bytes come from, Arrow tables

| benchmark | place | MB | ms |
|---|---|---|---|
| TPC-H | a group-by joins the chunks of a number column (`groupby/reduce.py`, `_arrow_number_as_numpy`) | 336 | 49 |
| TPC-H | join keys in several chunks, copied into one array (`join_keys.int_values`) | 227 | 35 |
| TPC-H | masks of Arrow conditions, as NumPy booleans | 10 | 3 |
| ClickBench | the same joining of chunks in a group-by | 288 | 44 |
| ClickBench | masks of Arrow conditions | 80 | 14 |
| TPC-DS | join keys in several chunks or with missing values | 395 | 72 |
| TPC-DS | sums of values with missing rows (`arrow/gaps.floats_with_nan`) | 77 | 20 |
| TPC-DS | masks of Arrow conditions | 29 | 26 |

In TPC-H, 288 of the 336 MB of the group-by are q1 (42 of its 333 ms). Both large
places copy because the column is in several chunks, as every column of a table read
with `dtype_backend="pyarrow"` is; a column in one chunk without missing values is read
in place.

On NumPy tables what is copied is masks and row positions for the text columns, 32 MB of
one ClickBench group-by, and 14 MB of join keys in TPC-DS.

Not in these numbers: views of an Arrow column's buffers that no operator reports, steps
handed to eager pandas (none in TPC-H, one in ClickBench on Arrow tables, 36 and 37 in
TPC-DS), and the result's columns (at most 18,356 rows a benchmark).
