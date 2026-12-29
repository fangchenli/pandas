# Lazy Pandas Kernel Reference

## Overview

This document describes which operations use which backend (Arrow, NumPy, or pandas Cython fallback) in the lazy pandas physical planner.

## Physical Plan Operators

| Operator | Primary Backend | Fallback | Notes |
|----------|----------------|----------|-------|
| `PhysicalScan` | Direct extraction | N/A | Extracts arrays from DataFrame |
| `PhysicalParquetScan` | PyArrow Parquet | N/A | Lazy Parquet with pushdown |
| `PhysicalFilter` | Arrow/NumPy kernel | pandas DataFrame | Uses `filter` kernel |
| `PhysicalProject` | Arrow/NumPy kernel | pandas Evaluator | Expression evaluation |
| `PhysicalHashAggregate` | Cython group-by kernels / Arrow `group_by` | pandas groupby | See `physical/groupby/aggregate.py` and the other modules of `physical/groupby/`; the Arrow path uses the `group_by` kernel |
| `PhysicalSort` | Cython radix argsort / radix lexsort | `np.lexsort` | Numeric keys via `pandas._libs.lazy_radix` (single-key parallel radix, multi-key + factorized-string lexsort); Arrow/`np.lexsort` fallback |
| `PhysicalTopK` | Arrow/NumPy kernel | Full sort | Uses `select_k_unstable` kernel |
| `PhysicalLimit` | Direct slicing | N/A | No kernel needed |
| `PhysicalDistinct` | `lazy_rows` hash table over all key columns, on all threads | columns that are not held as 64-bit integers are given equality codes first | Split by key on disk when the rows do not fit the budget |
| `PhysicalGroupByHead` | pandas `groupby().head(n)` | — | Group-wise head; with a preceding sort gives top-k rows per group |
| `PhysicalHashJoin` | Cython indexers (integer or text keys) | `pd.merge` (other keys), Grace (size-triggered) | All in `pd.merge`'s row order where it is seen |
| `PhysicalConvert` | Direct conversion | N/A | Backend conversion |

## Kernel Categories

### Arithmetic Operations

| Kernel | NumPy | Arrow | Performance Notes |
|--------|-------|-------|-------------------|
| `add` | `np.add` | `pc.add` | Equivalent |
| `subtract` | `np.subtract` | `pc.subtract` | Equivalent |
| `multiply` | `np.multiply` | `pc.multiply` | Equivalent |
| `divide` | `np.divide` | `pc.divide` | Equivalent |
| `floor_divide` | `np.floor_divide` | `pc.divide` + `pc.floor` | NumPy faster |
| `modulo` | `np.mod` | `pc.call_function` | NumPy faster |
| `power` | `np.power` | `pc.power` | Equivalent |
| `negate` | `np.negative` | `pc.negate` | Equivalent |
| `abs` | `np.abs` | `pc.abs` | Equivalent |

### Comparison Operations

| Kernel | NumPy | Arrow | Performance Notes |
|--------|-------|-------|-------------------|
| `equal` | `np.equal` | `pc.equal` | Equivalent |
| `not_equal` | `np.not_equal` | `pc.not_equal` | Equivalent |
| `less` | `np.less` | `pc.less` | Equivalent |
| `less_equal` | `np.less_equal` | `pc.less_equal` | Equivalent |
| `greater` | `np.greater` | `pc.greater` | Equivalent |
| `greater_equal` | `np.greater_equal` | `pc.greater_equal` | Equivalent |

### Logical Operations

| Kernel | NumPy | Arrow | Performance Notes |
|--------|-------|-------|-------------------|
| `and_` | `np.logical_and` | `pc.and_` | Equivalent |
| `or_` | `np.logical_or` | `pc.or_` | Equivalent |
| `invert` | `np.logical_not` | `pc.invert` | Equivalent |

### String Operations

| Kernel | NumPy | Arrow | Performance Notes |
|--------|-------|-------|-------------------|
| `str_lower` | pandas StringMethods | `pc.utf8_lower` | **Arrow 2-10x faster** |
| `str_upper` | pandas StringMethods | `pc.utf8_upper` | **Arrow 2-10x faster** |
| `str_len` | pandas StringMethods | `pc.utf8_length` | **Arrow 2-10x faster** |
| `str_len_bytes` | pandas `encode` and `len` | `pc.binary_length` | **Arrow only reads the offsets** |
| `str_strip` | pandas StringMethods | `pc.utf8_trim_whitespace` | **Arrow 2-10x faster** |
| `str_contains` | pandas StringMethods | `pc.match_substring_regex` | **Arrow only** |
| `str_startswith` | pandas StringMethods | `pc.starts_with` | **Arrow only** |
| `str_endswith` | pandas StringMethods | `pc.ends_with` | **Arrow only** |
| `str_replace` | pandas StringMethods | `pc.replace_substring_regex` | **Arrow only** |
| `str_slice` | pandas StringMethods | `pc.utf8_slice_codeunits` | **Arrow only** |
| `str_lstrip` | pandas StringMethods | `pc.utf8_ltrim_whitespace` | **Arrow only** |
| `str_rstrip` | pandas StringMethods | `pc.utf8_rtrim_whitespace` | **Arrow only** |

### Null Handling

| Kernel | NumPy | Arrow | Performance Notes |
|--------|-------|-------|-------------------|
| `is_null` | `np.isnan` | `pc.is_null` | Arrow handles all nullables |
| `is_not_null` | `~np.isnan` | `pc.is_valid` | Arrow handles all nullables |
| `fill_null` | `np.where` | `pc.fill_null` | Equivalent |
| `coalesce` | N/A | `pc.coalesce` | **Arrow only** |

### Aggregation Operations

| Kernel | NumPy | Arrow | Performance Notes |
|--------|-------|-------|-------------------|
| `sum` | `np.nansum` | `pc.sum` | Equivalent |
| `mean` | `np.nanmean` | `pc.mean` | Equivalent |
| `min` | `np.nanmin` | `pc.min` | Equivalent |
| `max` | `np.nanmax` | `pc.max` | Equivalent |
| `count` | `np.count_nonzero` | `pc.count` | Equivalent |
| `std` | `np.nanstd` | `pc.stddev` | Equivalent |
| `var` | `np.nanvar` | `pc.variance` | Equivalent |
| `first` | `arr[0]` | `pc.first` | Equivalent |
| `last` | `arr[-1]` | `pc.last` | Equivalent |
| `n_unique` | `len(np.unique)` | `pc.count_distinct` | Equivalent |

### GroupBy Aggregations

Grouped aggregation has no per-function kernels: `PhysicalHashAggregate`
(`physical/groupby/aggregate.py`, with key coding in `groupby/keys.py`, reductions in
`groupby/reduce.py`, sorted keys in `groupby/sorted_keys.py` and the coded group-by
in `groupby/coded.py`) picks a coded, direct-address, sorted-key or fused
Cython path, or the Arrow `group_by` kernel. The `groupby_*` and
`hash_aggregate` kernels of earlier versions were unreachable and are gone.

### Rolling Window Operations

| Kernel | NumPy (fallback) | Bottleneck (fast path) | Performance Notes |
|--------|------------------|------------------------|-------------------|
| `rolling_sum` | O(n) cumsum | `bn.move_sum` | **Bottleneck ~100% of pandas** |
| `rolling_mean` | O(n) cumsum | `bn.move_mean` | **Bottleneck ~100% of pandas** |
| `rolling_min` | sliding_window_view | `bn.move_min` | **Bottleneck ~100% of pandas** |
| `rolling_max` | sliding_window_view | `bn.move_max` | **Bottleneck ~100% of pandas** |
| `rolling_std` | O(n) cumsum variance | `bn.move_std` | **Bottleneck ~100% of pandas** |
| `rolling_var` | O(n) cumsum variance | `bn.move_var` | **Bottleneck ~100% of pandas** |
| `rolling_median` | sliding_window_view + nanmedian | `bn.move_median` | **Bottleneck only efficient** |
| `rolling_argmin` | sliding_window_view | `bn.move_argmin` | Index of min in window |
| `rolling_argmax` | sliding_window_view | `bn.move_argmax` | Index of max in window |
| `rolling_rank` | N/A | `bn.move_rank` | **Bottleneck required** |

**Note:** When Bottleneck is installed and `pd.set_option("compute.use_bottleneck", True)`, rolling operations use the C-optimized Bottleneck functions for ~100% of pandas Cython performance. Without Bottleneck, the pure NumPy fallback achieves 54-96% of pandas performance.

### Cumulative Operations

| Kernel | NumPy | Arrow | Performance Notes |
|--------|-------|-------|-------------------|
| `cumulative_sum` | `np.nancumsum` | `pc.cumulative_sum` | NumPy slightly faster |
| `cumulative_min` | `np.minimum.accumulate` | `pc.cumulative_min` | Equivalent |
| `cumulative_max` | `np.maximum.accumulate` | `pc.cumulative_max` | Equivalent |
| `cumulative_prod` | `np.nancumprod` | `pc.cumulative_prod` | NumPy slightly faster |

### Fill Operations

| Kernel | NumPy (fallback) | Bottleneck (fast path) | Arrow | Performance Notes |
|--------|------------------|------------------------|-------|-------------------|
| `ffill` | `np.maximum.accumulate` trick | `bn.push` | `pc.fill_null_forward` | **Bottleneck faster** |
| `bfill` | reverse + accumulate | `bn.push` (reversed) | `pc.fill_null_backward` | **Bottleneck faster** |
| `interpolate_linear` | `np.interp` | N/A | N/A | NumPy only |

**Note:** With Bottleneck, ffill/bfill operations are significantly faster than the pure NumPy fallback.

### Join Operations

| Kernel | NumPy | Arrow | Performance Notes |
|--------|-------|-------|-------------------|
| `semi_join` | `hashtable.ismember` | `pa.Table.join` | Which left rows have a match; for keys that are neither integers nor text. An anti join negates it |

The other joins are not kernels: see `physical/join/`.

### Datetime Operations

| Kernel | NumPy | Arrow | Performance Notes |
|--------|-------|-------|-------------------|
| `dt_year` | View cast | `pc.year` | Arrow slightly faster |
| `dt_month` | View cast | `pc.month` | Arrow slightly faster |
| `dt_day` | View cast | `pc.day` | Arrow slightly faster |
| `dt_hour` | View cast | `pc.hour` | Arrow slightly faster |
| `dt_minute` | View cast | `pc.minute` | Arrow slightly faster |
| `dt_second` | View cast | `pc.second` | Arrow slightly faster |
| `dt_day_of_week` | View cast | `pc.day_of_week` | Equivalent |
| `dt_day_of_year` | Calculation | `pc.day_of_year` | Equivalent |
| `dt_strftime` | `strftime` loop | `pc.strftime` | **Arrow faster** |

### Sort/Selection Operations

| Kernel | NumPy | Arrow | Performance Notes |
|--------|-------|-------|-------------------|
| `sort_indices` | Cython LSD radix argsort (`lazy_radix`), thread-parallel ≥1M; k-way merge / `np.argsort` fallback | `pc.sort_indices` | Radix ~130 ms/10M float64, faster than Polars `arg_sort` |
| `take` | `arr[indices]` | `pc.take` | Equivalent |
| `select_k_unstable` | `np.argpartition` | `pc.select_k_unstable` | NumPy slightly faster |
| `unique` | sortedness-aware first-occurrence kernel (diff-based when sorted, hash-based `duplicated()` otherwise — no argsort) | `pc.unique` | Equivalent |
| `unique_indices` | sortedness-aware first-occurrence kernel (diff-based when sorted, hash-based `duplicated()` otherwise — no argsort) with return_index | N/A | **NumPy only** |

## Backend Routing

**Storage decides** (see [STORAGE_DECIDES.md](STORAGE_DECIDES.md)). Each
operation runs on the kernels of the format its inputs are stored in. No column
is converted to reach a kernel, and there are no Arrow-preferred operations.
The router (`backends/router.py`) returns:

- `arrow` when every array input is Arrow;
- `numpy` when every input is NumPy, or every input is a scalar;
- `eager` when inputs mix the two formats. Eager pandas then runs the
  operation on the columns as stored, as a recorded `LazyFallbackWarning`.

A kernel that cannot serve an input raises `KernelUnavailable` and the call
goes to eager. Examples: Arrow `ffill`/`bfill` with `limit`, and `str_find`
needing character offsets. Arrow `diff`, `pct_change` and
`interpolate_linear` were removed, because they ran through `.to_numpy()`;
on Arrow input they now run in eager.

### Backend routing for group-by
The path is decided by the storage of the group keys and aggregated values
only:

- **All Arrow:** sums, counts, means, minima and maxima by a place for each
  combination of the keys (`places.py`) where there are few, or on numbered keys
  where a sample shows a group for every second row or more; both read the buffers
  of the columns and give Arrow columns (2.5M rows, against acero: 20,000 groups 16
  and 104 ms, 2.1M groups 157 and 464 ms). Else acero, the hybrid nunique path, and the parallel string-hash
  path.
- **All NumPy:** the direct-address `np.bincount` kernel for a dense
  single-int key.
- **NumPy values, keys in either format:** the coded group-by. Each key is
  factorized in its own storage into first-appearance codes; sum/count/mean
  are taken with `np.bincount`, and nunique from (group, value-code) pairs.
- **All Arrow with nunique:** the same group codes, computed in Arrow, with the
  other aggregations in acero keyed by the group id.
- **Anything else:** pandas' groupby on a zero-copy frame, a recorded
  `LazyFallbackWarning` (e.g. min/max/median on NumPy values).

### Bottleneck-Accelerated Operations
When Bottleneck is installed (`pip install bottleneck`) and enabled:
- Rolling window operations: `rolling_sum`, `rolling_mean`, `rolling_min`, `rolling_max`, `rolling_std`, `rolling_var`, `rolling_median`, `rolling_argmin`, `rolling_argmax`, `rolling_rank`
- Fill operations: `ffill`, `bfill`

## Performance Summary

Standings below are vs **Polars** on the H2O db-benchmark
(`benchmarks/H2O_BENCHMARK.md`) unless noted vs pandas.

### Where Lazy Pandas Wins (vs Polars)
1. **Sort (numeric)**: radix argsort, faster than Polars `arg_sort`
2. **Group-by**: 6 of 10 H2O queries beat Polars (string-key sums up to ~7x,
   `corr` ~3x, agg-arithmetic ~2x)
3. **String operations on Arrow data**: faster than pandas
4. **Filter pushdown / projection pruning**: reduces work before expensive ops
5. **TopK optimization**: O(n log k) vs O(n log n) for small k. Of several keys the first
   one leaves few rows to sort; where most rows have its first value, as SQL's `is null`
   before a key, the next one does (`physical/sort/order.py`, `_candidates`)

### Where Lazy Pandas is Competitive
1. **Joins**: route to `pd.merge` (≈ pandas merge speed by construction);
   vs Polars 0.14–1.30x on H2O depending on shape (Polars' parallel hash join
   wins on string-key/left joins)
2. **Rolling operations (with Bottleneck)**: ~100% of pandas Cython
3. **Arithmetic/comparison**: equivalent to pandas
4. **Fill operations (with Bottleneck)**: ~100% of pandas

### Where Lazy Pandas is Slower (NumPy fallback only)
Without Bottleneck installed:
1. **ffill/bfill**: ~25% of pandas (Cython vs pure NumPy)
2. **Rolling sum/mean**: 65-77% of pandas
3. **Rolling std**: 54-64% of pandas

**Recommendation**: Install Bottleneck for optimal performance: `pip install bottleneck`

## Fallback Behavior

When a kernel is unavailable:
1. **Strict mode** (`strict=True`): Raises `NotImplementedError`
2. **Normal mode**: Falls back to pandas DataFrame operations with warning

## Parallelism

The physical planner supports parallel execution at multiple levels:

### Parallel Expression Evaluation

When a projection has many expressions (≥8 by default), expressions are evaluated
in parallel using `ThreadPoolExecutor`. Each thread gets its own `ArrayEvaluator`
to avoid contention.

**Configuration**: `ExecutionContext.parallel_threshold` (default: 8)

### Parallel Join Sides

Left and right sides of a hash join are executed in parallel, allowing independent
subplans to overlap. This is particularly beneficial for complex joins where both
sides involve significant computation.

### Iterative Query Optimization

The optimizer runs passes iteratively (up to 3 iterations by default) until a
fixpoint is reached. This allows compound optimizations where one pass creates
opportunities for another.

### Scaling Behavior

| Dataset Size | Physical Planner Improvement |
|-------------|------------------------------|
| ~3M rows | ~1.0x (overhead dominates) |
| ~10M rows | ~1.4x |
| ~20M rows | ~1.7x |

**Note**: Parallelism benefits scale with data size. For small datasets (<3M rows),
the overhead may exceed the benefit.

## Lazy File Scanning

The `scan()` function enables lazy reading of files with optimization pushdown.

### Supported Formats

| Format | Status | Pushdown Support |
|--------|--------|------------------|
| Parquet | ✅ Implemented | Predicate (incl. row-group statistics) + Projection |
| CSV | ✅ Implemented | Projection, limit |
| JSON | 🚧 Planned | Projection only |

### Path Types

| Path Type | Example | Notes |
|-----------|---------|-------|
| Local file | `scan("data.parquet")` | Single file |
| Glob pattern | `scan("data/*.parquet")` | Multiple files |
| S3 URL | `scan("s3://bucket/data.parquet")` | Requires fsspec |
| GCS URL | `scan("gs://bucket/data.parquet")` | Requires gcsfs |
| HTTPS URL | `scan("https://example.com/data.parquet")` | Direct download |

### Predicate Pushdown

Filters are converted to PyArrow compute expressions and pushed to the Parquet reader:

```python
from pandas.lazy import scan, col

# Filter is pushed to Parquet reader
ldf = scan("data.parquet").filter(col("value") > 100)
result = ldf.collect(use_physical_planner=True)
```

Supported predicates:
- Comparison: `>`, `>=`, `<`, `<=`, `==`, `!=`
- Logical: `&` (and), `|` (or), `~` (not)

### Projection Pushdown

Only columns actually used in the query are read from the file:

```python
# Only reads columns "a" and "b" from Parquet
ldf = scan("data.parquet").select("a", "b")
result = ldf.collect(use_physical_planner=True)
```

## Files Reference

| File | Description |
|------|-------------|
| `pandas/lazy/scan.py` | `scan()` function and format detection |
| `pandas/lazy/physical/` | Physical operators (scan, groupby, join, sort, distinct, fused, ...) |
| `pandas/lazy/backends/__init__.py` | Kernel registry and dispatch |
| `pandas/lazy/backends/_bottleneck.py` | Bottleneck integration and configuration |
| `pandas/lazy/backends/router.py` | Backend routing logic |
| `pandas/lazy/backends/array_eval.py` | Expression evaluation |
| `pandas/lazy/backends/numpy/core.py` | NumPy arithmetic/comparison kernels |
| `pandas/lazy/backends/numpy/datetime.py` | NumPy datetime kernels |
| `pandas/lazy/backends/numpy/join.py` | Matching rows of integer keys, semi join |
| `pandas/lazy/backends/{numpy,arrow}/window.py` | Rolling and cumulative kernels |
| `pandas/lazy/backends/{numpy,arrow}/neighbors.py` | Shifts and fills |
| `pandas/lazy/backends/{numpy,arrow}/sort.py` | Sorts, ranks, top-k |
| `pandas/lazy/backends/{numpy,arrow}/reductions.py` | Totals of a column |
| `pandas/lazy/backends/arrow/core.py` | Arrow arithmetic/comparison kernels |
| `pandas/lazy/backends/arrow/string.py` | Arrow string kernels |
| `pandas/lazy/backends/arrow/datetime.py` | Arrow datetime kernels |
| `pandas/lazy/backends/arrow/groupby.py` | Arrow groupby kernels |
| `pandas/lazy/backends/arrow/join.py` | Arrow semi join |

## Cython kernels (`pandas/_libs/`)

| kernel | file | role |
|---|---|---|
| single-pass hash join | `lazy_join.pyx` | CSR-grouped open-addressing build + nogil thread-parallel count/fill probe; selective int-key inner joins (single key, or two int keys packed into one int64); feeds `PhysicalHashJoin._try_cython_join` and `PhysicalJoinChain` steps |
| text join keys, and integers too far apart to pack, as small integers | `lazy_text_join.pyx` | one open-addressing table entered by all threads (compare-and-swap), 32 hash bits and a row per slot, texts compared exactly, prefetched in blocks; `TextKeys` (`backends/arrow/text_keys.py`) feeds every integer join path |
| first of equal rows, and rank within groups | `lazy_rows.pyx` | rows hashed over all key columns; an exact open-addressing table a thread, each for its share of the hashes, kept in huge pages; ranks by a counting sort on the group, then insertion, merge or radix sort in each group (`backends/numpy/distinct.py`, `backends/numpy/grouped_rank.py`) |
| rows that may be among the first `k` of their group | `lazy_rows.pyx` | `first_of_groups`: a heap of the `k` smallest values of each group in one pass, then a comparison with its largest; ties stay (`backends/numpy/first_of_groups.py`) |
| smallest and largest of each group | `lazy_rows.pyx` | `add_at_keys` on all threads: a range of the groups for each from 131,072 groups on, else some of the rows; 5M rows with 200,000 groups 50 to 8.5 ms, with 4M groups 127 to 15 (`groupby/reduce._min_max_on_threads`; uint64 goes through pandas' kernel) |
| columns of `datetime.date` objects | `lazy_rows.pyx` | `numbers_of_dates`: year, month and day as one int32 in the order of the dates, for comparisons, join keys and group keys (`backends/numpy/objects.py`); a filter on 73,049 dates 2.6 to 0.25 ms, TPC-DS q77 150 to 126, q32 40 to 30. Other objects, `datetime` and NaT among them, go the eager way |
| six or more keys of whole numbers | `lazy_words.pyx` | one 64-bit word for all of them, then one table (`groupby/keys._one_word`), instead of two hashes over all keys: SQL has two for each column that may have missing values. 1.9M rows with nine keys: the group-by 112 to 56 ms (TPC-DS q75). Not for very many groups, and no gain with fewer keys |
| integer keys of very many groups | `lazy_groupby.pyx` | `scatter_small_keys`, `factorize_small_keys`: keys travel with their row in one 64-bit number to buckets of about 16,000 rows, whose tables fit the cache; the range has to fit 32 bits and those that tell the buckets apart (41 from 4M rows on: 5M rows with as many groups 264 to 104 ms); taken from 700,000 rows on if 98% of a sample of rows have a key of their own; 2.2M rows with 2.1M groups 121 to 57 ms, 8M with 7M 459 to 206; without a number for each row (`count` alone) a third less (`groupby/keys._factorize_small`) |
| object keys whose rows share few objects | `lazy_rows.pyx` | `object_addresses`: a column gathered by a join points to the few objects of the small table; rows are told apart by address and one of each object is hashed; 2.2M Python dates 79 to 22 ms (`groupby/keys._codes_of_repeated_objects`) |
| 128-bit hashes of several keys | `lazy_groupby.pyx` | `hash_int_col`, `hash_string_col`: groups are told apart by the hash alone, so each integer is mixed (`_splitmix`) before the columns are summed; without that, rows of several float keys of few digits beside a text key shared hashes and their groups were merged (fixed December 26, 2026) |
| aggregates of keys with few values | `lazy_rows.pyx` | `aggregate_at_places`: a place for each combination of whole-number, bool or date keys, also whole numbers in a float64 column (NaN is a missing key; `smallest_and_largest` sees on all threads whether they are whole), columns read as they are stored and in the pieces that they come in, NumPy's and Arrow's (with its bits for missing values), no hashing; 3.4 to 6 ns a row for a count, a sum and the first row; standard deviations and variances by eager pandas' own steps (Welford), those of several threads put together by Chan's: 5M rows in 10 to 1,000 groups 80 to 117 → 13 to 18 ms; Kahan's sums of two or four float columns side by side, as each addition waits for the one before it: a batch of TPC-H q1 14.3 → 6.6 ms, same bits (`physical/groupby/places.py`) |
| aggregates of several keys with many values | `lazy_rows.pyx` | `places_of_rows`, `rows_by_places`, `aggregate_rows_at_places`, `take_groups`: the same places, up to four for each row. The rows are brought together by ranges of 2**16 places, which fit a core's cache, and each range is added up by one thread, with the values read by row number. From a million rows, below which hashing is as fast; 1.2 to 2 times as fast there, 5.4M rows in 2.3M groups 240 → 120 ms (`physical/groupby/place_ranges.py`) |
| local times of a zone, and back | `lazy_zones.pyx` | the zone's periods of one offset from pandas' own table, found by one lookup in places of equal width (pandas: a bisection per row); 2M rows in 2 to 3 ms on four threads (`backends/zones.py`) |
| rows and join keys of Arrow columns in several pieces | `lazy_pieces.pyx` | `read_parquet` gives a piece for each group of rows (96 for TPC-DS inventory); one loop looks up the piece of each row, and keys are copied by equal shares of the column instead of piece by piece (`backends/arrow/chunks.py`, `join_keys.int_values`); 12M rows: keys 8 ms, a tenth of the rows 4 ms (Arrow 9 ms in one piece); the 99 TPC-DS queries on Arrow columns 24.8 → 15.9 s |
| texts at rows of an Arrow column | `lazy_pieces.pyx` | `Pieces.find_texts`, `copy_texts`: where each text lies and ends, then the bytes, on all threads and without joining the pieces first. 1M rows of 5M in 40 pieces took 132 ms and take 26 on four threads, 20,000 rows 2.6 and 0.5. On one piece and one thread Arrow is as fast, and used |
| what several threads found for the same places | `lazy_rows.pyx` | `merge_places`: sums (with what rounding lost), counts, smallest, largest and first rows, 16,384 places at a time on all threads; TPC-DS q59, 370,000 places: 19 to 5 ms on four threads |
| join keys in the memory of their column | `lazy_morsel.pyx` | `StoredKeys`: the pieces of a float64, int64 or int32 column with their bitmaps, loaded as int64 numbers for the rows of a morsel; one number stands for a missing key and one for a key that the other table cannot have (a fraction). `mark` and `marked` set and read a table with a byte for each number; `mark` writes only where nothing is marked yet, as memory that several threads write moves between their caches (2.9M rows: 16 to 2 ms) |
| rows of a range in an Arrow column | `lazy_fused_agg.pyx` | `range_rows_*` and `range_mask_*` read each piece of an int64 or double column where it lies, on several threads; `valid_rows` then drops the rows without a bit (`physical/range_mask.py`). No boolean columns in between, which Arrow hands to NumPy one row at a time (TPC-DS q9 in Arrow 200 to 145 ms) |
| texts of a column with up to 255 values | `lazy_string.pyx` | `codes_of_texts`: a byte for each row, by a table of the values that a sample has (their first eight bytes and length, then the rest), on all threads; values that the sample missed are added and the rows gone through again (`backends/arrow/codes.py`). 1.9M rows: 10 to 2 or 3 ms, about one test of the column, so a column is coded when it is first tested |
| filters of several tests joined by AND and OR | `lazy_filter.pyx` | `ColumnTest` compares int64, int32 and float64 values (dates and times as their numbers) with one literal, or looks up the result of a text's one-byte code, in the pieces of the column; `run_tests` joins the results 2,048 rows at a time without the GIL (`physical/filter_tests.py`). Tests of other kinds are evaluated first and read as codes. The same loop in NumPy was slower on four threads than on one, because each short call hands the GIL over. All filters of the 99 TPC-DS queries: 398 to 169 ms in Arrow, 380 to 258 in NumPy columns |
| grouped sums of floats | `lazy_sums.pxd` | `add_exactly`: Kahan's sum, as in eager pandas (0.5 to 1 ns a row more), in `grouped_float_sum`, `runs_sum_f8`, `aggregate_at_places` and, below a million rows, `fused_filter_group_aggs`; the totals of threads are added with what each lost (`physical/groupby/exact_sums.py`). Of 2,000 totals of tenths 1,942 are the round number, as in eager and Polars; plain sums, as in Arrow and DuckDB, give about 800 |
| `when` of values of eight bytes | `lazy_filter.pyx` | `choose`: a column or a constant on either side, 1.7 → 0.4 ns a row against `np.where`; partial sums of a morsel (`lazy_morsel.slot_sums`) take whole numbers too and all columns in one call: TPC-DS q99 at SF-10 165 → 143 ms |
| sum and count of a float column | `lazy_fused_agg.pyx` | `float_total`: one pass, NaN and missing values left out |
| `isin` with up to 64 whole numbers | `lazy_join.pyx` | `hashed_member_chunk`: a multiplier is looked for that gives each member a slot of its own among 4,096, so a row takes one multiplication and one comparison, on all threads (`backends/numpy/core._hashed_isin`, from 65,536 rows); 10M rows and 10 members: `np.isin` 60 ms, 7 here |
| fused filter+aggregate | `lazy_fused_agg.pyx` | chunk-vectorized single pass: range predicates into an L1-resident 4096-row mask, accumulators consume the masked chunk (sum / sum-of-product / count / min / max, plus grouped variants with `sum(a*(1-b))` forms); ungrouped fusion is ON via `PhysicalFusedFilterAgg` (q6 0.29x controlled, beats Polars); grouped fusion is translation-gated OFF (measured losses — scatter cannot auto-vectorize, fetch copies beat selective baselines) |
