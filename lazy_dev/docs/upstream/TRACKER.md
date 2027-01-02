# Upstream issues: where each one stands

Last check: 2026-12-26 (pyarrow 27.0.0, NumPy 2.5.5, pandas 3.1.2, datafusion 56.0.0,
sqlglot 30.41.0). Every problem we found in a dependency has one line here; the notes
named in the first column have the details. `check_tracker.py` looks up the numbers and
prints what changed since the last check: run it, correct this page, set the date.

Rule: nothing is posted, filed or opened upstream without the user's word.

## Our open pull requests

| Note | Problem | Where | Next step |
|---|---|---|---|
| AG10 | DataFusion: distinct counts through the DataFrame API miss a rewrite (3.9x slower) | datafusion #27080 (draft), issue datafusion #23401 (open) | user: mark it ready and reply; the fix for the review is pushed |
| AG9-next | Arrow: `string_view` in the text predicates | arrow #50479 (open), issue arrow #50478 (open) | user: reply to the review; the fix for `main` is pushed |
| AG18 | Arrow: Substrait `LIMIT` returns no rows, group keys dropped | arrow #50635 (open), issue arrow #50634 (open) | user: reply to the review |
| P2, P3 | pandas: cumulative functions, `std`, `median` of `bool[pyarrow]` raise | pandas #71106 (open) | review |

## Fixed by us, not submitted

| Note | Problem | Already reported | Our fix |
|---|---|---|---|
| AG29 | Arrow: a take of a few rows joins all chunks first (20 ms where 0.7 is enough), and fails if the chunks have more than 2 GB of text together | arrow #25822 (open, "needs champion"); arrow #39565 (closed); an earlier try, arrow #41700 (closed), was given up | fork branch `perf-take-few-from-chunks`; on hold (user, 2026-12-26) until arrow #56281 (open) merges |
| AG29 | Arrow: booleans go to NumPy bit by bit (10.6 ms where 1.3 is enough) | no | fork branch `perf-bool-to-numpy` |
| AG32 | Arrow: a Parquet column read as a dictionary (`read_dictionary`) hashes every text of it (562 ms, 185 with the fix), and gets **wrong values** or an error if a file's dictionary holds a value twice | no; arrow #47151 (open) is about the function behind it | fork branch `perf-parquet-read-dictionary` |
| SG1 | sqlglot: a percentile inside the order key of another is written to DuckDB as `QUANTILE_CONT(a, a ORDER BY a)` | no | `SG1-sqlglot-nested-percentile.md` |
| P52 | pandas, **new on `main`, not in 3.1.2**: `var`, `std` and `sem` of a group, or of rows (`axis=1`), with `inf` are `inf` or `NaN` by the order of the values (since pandas #66302 (merged), for 3.2) | no | fork branch `fix-groupby-var-inf`; submit it before 3.2 |

## Reported by others

| Note | Problem | Where |
|---|---|---|
| AG1 | Arrow: `take` crashes on more than 2 GB of text | arrow #25822 (open) |
| AG30 | Arrow: `take` and `filter` give wrong rows for a slice of a fixed-size list of fixed-size lists | arrow #56338 (open) |
| AG31 | Arrow: the Parquet reader decodes all rows of a row group, no matter how few are wanted (TPC-DS q17 lost 370 of 560 ms so, until the joins came in another order); skipping would save half of that at best | arrow #38865 (open), arrow #56296 (open), arrow #50453 (open) |
| DK1 | DuckDB (2.0.1; also the 2.0.2 build of 2026-12-24): with `PARQUET_VERSION V2`, 32-bit integer columns whose neighbours differ by more than 2**31 are written with 33-bit deltas, which the Parquet format forbids; Arrow refuses the file (`InitBlock EOF`), Polars reads it. ClickBench: `ClientIP`, `RemoteIP` | duckdb #27454 (closed), fixed by duckdb #30106 (merged); right in the 2.1.0 build of 2026-12-21 |
| AG9 | Arrow: `string_view` kernels, the umbrella; selection | arrow #44336 (open), arrow #50164 (open) |
| AG20 | DataFusion: Substrait aggregates have no phase | datafusion #25100 (open) |
| AG26 | NumPy: `np.unique` of integers is slow | numpy #31969 (open), numpy #32873 (open) |
| P53 | Arrow, and through it pandas: `is_in` (`isin`) tells `-0.0` from `0.0`, `equal` does not | arrow #46183 (open); a fix, arrow #54915 (closed), was not merged |
| - | Arrow: `pa.array([Timestamp])` and `pa.scalar` take microseconds and drop the nanoseconds without an error; right with a type given | arrow #36035 (open); arrow #26492 (closed), "not planned" |
| P5 | pandas: types of `diff` for small integers | pandas #45562 (open) |
| P11 | pandas: rolling statistics lose the Arrow type | pandas #61144 (open) |
| P15 to P19 | pandas: regular expressions, RE2 against Python | pandas #63683 (open) |
| P21 | pandas: errors of unsupported aggregates | pandas #59580 (open) |
| P22 | pandas: `diff` of unsigned and very large integers wraps; still so on `main` | pandas #68100 (closed), a pull request that was not merged |
| P28 | pandas: `%` of Arrow numbers | pandas #72998 (open) |
| P36 | pandas: `str.split(...).str.get` (the open issue is about Arrow text raising; ours is the object type) | pandas #61431 (open) |
| P49 | pandas: `merge` and `merge_asof` by text without rows | pandas #72160 (open) |
| P47 | pandas: outer merge on categoricals raises `AssertionError` | pandas #72013 (open) |

## Found, not reported by anyone

Searched on 2026-12-26 or on the date in the note. Wrong values and crashes first.

| Note | Problem | Kind |
|---|---|---|
| A21 | Arrow: a grouped aggregate given another function's options returns only nulls | wrong values |
| AG35 | Arrow (16.0.0 to 27.0.0), and through it `str.count` and `str.replace(n=2)` of pandas on all Arrow texts, and `str.split` on `ArrowDtype`: after a match the rest is searched as if the text began there, so `^` and `\b` hold again. `"aaab"` has three matches of `^a`, and two replacements give `--ab`; Python, and pandas on object columns, find one. The code: `RE2::FindAndConsume` in `scalar_string_ascii.cc`; `RE2::Match` with a start position keeps the text before it. arrow #56398 (open) changes the same loop for another error (arrow #56396 (open)). Reproducers: `upstream-fixes/arrow-count-regex-anchor` (searched 2027-01-02) | wrong values |
| AG24 | Arrow: products of decimals do not fit their type and wrap (the half of arrow #35166 (closed) that was left) | wrong values |
| A24 | Arrow: `make_fragment(row_groups=...)` loses the order | wrong order |
| P25 | pandas: two groups for `0.0` and `-0.0` of an Arrow key | wrong values |
| P37 | pandas: `groupby(level=[...])` takes a position for a name | wrong values |
| P38 | pandas: `groupby().resample(on=)` takes labels for positions | wrong values or error |
| P40 | pandas: `int64[pyarrow]` with a missing value to `Int64` rounds above 2**53 | wrong values |
| P48 | pandas: `isin` of `timestamp[ns][pyarrow]` drops the nanoseconds of a `Timestamp` (durations are right), as `pa.array` does (arrow #36035 (open)) | wrong values |
| P56 | pandas: an Arrow time or duration in ns against a constant beyond the range of ns: **wrong answer** with NumPy before 2.5, `OverflowError` since | wrong values or error |
| P54 | pandas (3.1.2 and `main`): an outer merge puts a missing time or duration (`NaT`) first; missing floats, `Int64`, text and Arrow times go last | wrong order |
| P61 | pandas: `Series.floordiv`, `mod`, `rfloordiv` and `rmod` of NumPy integers by a column give 0 for a division by zero, where `//`, `%` and the `DataFrame` methods give `inf` or `NaN` | wrong values |
| P59 | pandas: `isin` and `==` disagree on 32-bit floats: `[0.1]` is in `Float32` and `float32` by `==` only, in `float32[pyarrow]` by `isin` only | wrong values |
| P24 | pandas: `fillna` of `timestamp[s][pyarrow]` drops the fraction | wrong values |
| P45 | Arrow, through pandas: no clock changes after 2037 | wrong values |
| AG2 | Arrow: a group-by with more than 2 GB of text keys aborts the process (no small reproducer yet) | crash |
| AG28 | Arrow: a group-by with float keys of few digits takes time by the square of the rows (50,000 rows: 1.5 s, as integers 3 ms) | speed |
| AG4 | Arrow: group-bys, distinct counts and joins of `large_string` (the text type of pandas) are 3 to 4x slower than of `string`, because the fast hash table refuses it; a cast to `string` first takes 0.2 ms. The old draft blamed all text and must not be sent | speed |
| AG33 | Arrow (27.0.0 and `main` of 2026-12-28): `read_dictionary` raises "Not yet implemented" for text in `DELTA_LENGTH_BYTE_ARRAY` or `DELTA_BYTE_ARRAY` pages, which DuckDB writes in V2 files; without it they read, and the engine does that since 5f72687fab (searched 2026-12-28) | missing |
| AG34 | Arrow (16.0.0 to 27.0.0, `main` of 2027-01-01), and `astype("double[pyarrow]")` of pandas: a decimal cast to double is often not the nearest double: 838.31 gives 838.3100000000001, 14 to 34% of random values by the scale. Cause: `ToRealPositiveNoSplit` (`util/decimal.cc`) multiplies by `10**-scale`, which is rounded itself; dividing by `10**scale` is right for whole numbers up to 2**53 and a scale up to 22. Arrow's comment promises one unit in the last place only, since arrow #35942 (closed), arrow #36667 (merged), so it may be taken as intended. Reproducer: `upstream-fixes/arrow-decimal-to-double` (searched 2027-01-02) | precision |
| A23 | Arrow: a regex replace costs twice as much with `max_replacements=1` | speed |
| AG5' | Arrow: distinct counts and group-bys with many groups gain almost nothing from threads, as the tables of the threads are merged on one (2M rows: 56 ms, Polars 18); of `large_string` see AG4 | speed |
| AG12, A22, AG19 | Arrow: rounding in `cast` of times; cumulative functions of booleans and times; `substring` in Substrait | missing |
| AG15 | NumPy: `StringDType` has no rule for missing values | inconsistency |
| P1, P23, P29, P41, P42, P43, P46, P55, P57, P58 | pandas: errors where another type or order works | errors |
| P4, P6 to P10, P12, P13, P30, P35, P39, P44, P60 | pandas: types that depend on the storage or the data | inconsistency |
| P14, P50, P31 to P33, P51 | pandas: float32 sums; float sums and means of sorted groups are less exact (since pandas #65103 (merged)); speed of `corr`, text to dates, `strftime`, `str` columns from NumPy text | precision, speed |
| FT1 | CPython without the GIL: `utcoffset` of a `ZoneInfo` and shared `re.Pattern` objects get slower with threads (0.4x and 0.5x with 4) | speed |

P20 is by design. P34 no longer shows on pandas 3.1.2 with the example in the note.

## Done

| Note | Problem | How |
|---|---|---|
| AG11 | DataFusion: metadata of a cross join | ours, datafusion #27081 (merged) |
| AG9 | Arrow: `string_view` group keys | ours, arrow #50224 (merged) |
| - | Arrow: a row group with a missing value in the compared column is read whatever the filter | in pyarrow 27.0.0 (26.0.1 has it); `row_groups.py` does the test until 27 is the least version |
| E | pandas: sorted joins hold the GIL | ours, pandas #66578 (merged); the parallel join is not submitted |
| AG13 | datafusion-python: an empty table panics | ours, in 54.1.0 |
| AG16 | NumPy: `nansum` of durations | numpy #33212 (merged), in 2.6 |
| AG27 | NumPy: a cast of dates that overflows crashes | 2.5.3 and 2.5.4 crash, 2.5.5 raises; most likely numpy #33224 (merged), "acquire the GIL in nditer and ufunc error paths" |
| - | Arrow up to 25: `replace_with_mask` reads a sliced boolean replacement from the start of its buffer: wrong values | arrow #51223 (closed), arrow #51240 (merged), right in 26.0.1 |
| - | Arrow up to 25, and `cummax`, `cummin` of pandas on Arrow floats: a column of only `-inf` (`inf` for the minimum) gives the smallest normal (largest) number | arrow #51194 (closed), arrow #51203 (merged), right in 26.0.1; pandas #66257 (closed) |
| - | NumPy 2.0 to 2.3.2: a missing duration cast to another unit becomes a number, as in `pd.Series(None, index=range(3), dtype="m8[us]")` | numpy #29556 (merged), right in 2.3.3 |
| - | NumPy before 2.5: comparing `datetime64` or `timedelta64` of two units wraps if a value does not fit the finer unit, which gives a wrong answer | numpy #31085 (merged): raises `OverflowError` since 2.5 |
| - | Arrow up to 23: `if_else(mask, null, texts)` with a slice of texts takes wrong texts (only with a missing scalar in one place; two columns, or a text as the scalar, are right) | arrow #49410 (closed), arrow #49443 (merged), right in 24.0.0; seen in pandas as pandas #64320 (closed) |
| - | Arrow up to 21: a filter (dataset, `Table.filter` with an expression, and so `pd.read_parquet(filters=...)`) that compares decimals of two scales compares the unscaled numbers: `p > Decimal("2.5")` keeps 1.00 in a column of scale 2, `p > Decimal("2.501")` finds nothing | arrow #41011 (closed), arrow #47459 (merged), right in 22.0.0; `case_when` (arrow #47479 (merged)) and division (arrow #47445 (merged)) in expressions had related errors |
| - | Arrow up to 19: `pa.array` of a NumPy text array as `large_string` or `string_view` is not implemented | arrow #35289 (closed), right in 20.0.0 |
| - | pandas with bottleneck installed: `max` and `min` of whole numbers are a Python `int`, `sum` and all of them without bottleneck an `np.int64` | pandas #55566 (closed), still so in 3.1.2 |
| - | pandas with pyarrow up to 25: grouped `max` and `min` of Arrow times with a zone give a `Pandas4Warning` about `Series.values`. Python hides it by default; `-W error` and pytest do not | pandas #68426 (closed), arrow #51302 (closed), gone with 26 |
| AG17, AG19, AG12 | DataFusion and Arrow: Substrait types and functions, rounding of durations | by others, see `README.md` |
| - | chronon-profiler (0.17.1, 0.18.0) on Python 3.13: a function can get the name of one that was freed before it at the same address (200 functions made and freed in turn: all 200 have the name of the first) | a known limit, in its `docs/internals/profiling-fast.md`: only 3.14 counts freed code objects. All 200 are right on 3.14.6; `--no-cache` does not help. Checked 2026-12-28 |
| - | NumExpr (2.14.2): with more than one thread of its own, one expression at a time in a process, so parallel callers wait | by design; the engine's own threads use NumPy |
| AG3, AG6, AG7, AG8, AG14, AG25 | not a defect, or not worth a report | see `README.md` and `../ARROW_GAPS.md` |
