# What crosses between NumPy and Arrow, measured

Dec 30 2026, lazy-pandas d61bb055ae with every place counted, 4-core cloud container,
tables in memory, one thread, each query once under `conversion_ledger()`. Times of the
queries are the better of two runs without a ledger. Script and raw numbers:
`lazy-pandas-tools/copy-ledger` in the project files.

NumPy tables come from `pd.read_parquet(path)`, so their text columns are Arrow data.
Arrow tables come from `pd.read_parquet(path, dtype_backend="pyarrow")`, so their columns
are in several chunks.

| benchmark | tables | queries, s | copied, MB | read in place, MB | time in all crossings, ms | share of the time |
|---|---|---|---|---|---|---|
| TPC-H scale 1 | NumPy | 0.93 | 3 | 4 | 3 | 0.4% |
| TPC-H scale 1 | Arrow | 1.47 | 346 | 2,663 | 59 | 4.0% |
| ClickBench, 2M rows | NumPy | 2.72 | 65 | 122 | 20 | 0.8% |
| ClickBench, 2M rows | Arrow | 2.78 | 369 | 460 | 65 | 2.3% |
| TPC-DS scale 1 | NumPy | 5.45 | 10 | 75 | 31 | 0.6% |
| TPC-DS scale 1 | Arrow | 6.01 | 121 | 8,959 | 139 | 2.3% |

The tables themselves hold 1.4 to 1.8 GB. "Read in place" is what an operator read of an
Arrow column without a copy, and NumPy numbers that Arrow wrapped. "Time in all
crossings" is the time inside the counted calls, copies and reads in place together; on
several threads it would be thread time against wall time.

## Where the copied bytes come from

| benchmark, Arrow tables | place | MB | ms |
|---|---|---|---|
| TPC-H | a group-by joins the chunks of a number column (`groupby/reduce.py`, `_arrow_number_as_numpy`) | 336 | 47 |
| TPC-H | masks of Arrow conditions, as NumPy booleans | 10 | 3 |
| ClickBench | the same joining of chunks | 288 | 42 |
| ClickBench | masks of Arrow conditions | 80 | 14 |
| TPC-DS | sums of values with missing rows (`groupby/coded.py`) | 64 | 20 |
| TPC-DS | masks of Arrow conditions | 38 | 34 |
| TPC-DS | windows over groups (`numpy/grouped_window.py`) | 11 | 5 |

In TPC-H, 288 of the 336 MB are q1 (about 40 of its 334 ms) and 48 MB are q18. On NumPy
tables what is copied is masks and row positions for the text columns, and 32 MB of one
ClickBench group-by.

Not in these numbers: views of an Arrow column's buffers other than through
`arrow_values` and `number_view`, steps handed to eager pandas (none in TPC-H, one in
ClickBench on Arrow tables, 36 and 37 in TPC-DS), and the result's columns (at most
18,356 rows a benchmark).
