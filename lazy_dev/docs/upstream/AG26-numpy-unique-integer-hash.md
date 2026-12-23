# AG26: NumPy `np.unique` of integers is slow since it hashes them

**Status (2026-12-22): already reported upstream, nothing to file.** numpy
issue #31969 (open, "PERF: `np.unique` has massive performance regression for
large numeric arrays due to `_unique_hash`"); #32096 (closed, "Replace
byte-wise fnv-1a with word-sized 64-bit mixer ...") and #32873 (open) work on
it. Found from GitHub search only; the PR pages were not read.

## What we measured (NumPy 2.5.3, Python 3.13, this container)

`np.unique(a)` with no `return_*` arguments goes to `_unique_hash` for
integers, then sorts the result. Random int64 in `[0, 10**6)`:

| rows    | int64 hash | same values as float64 (sort) |
|---------|-----------:|------------------------------:|
| 10,000  | 1.2 ms     | 0.09 ms |
| 65,536  | 14.6 ms    | 0.56 ms |
| 262,144 | 85 ms      | 2.8 ms  |

Superlinear; few distinct values (`[0, 100)`) is fast. `return_index` /
`return_inverse` take the sort path and are faster (5 and 2.4 ms at 65,536).

## What lazy pandas does

`pandas/lazy/backends/numpy/distinct.py` (`sorted_distinct`,
`distinct_count`) sorts integers and compares neighbours; the planner's
column statistics (sample positions: 12 ms a column at 1M rows) and the
group-by cardinality gates use it.
