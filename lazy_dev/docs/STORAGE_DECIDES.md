# Storage decides: no NumPy↔Arrow casting inside the engine

Status: implemented on `lazy-pandas` (2026-11-28). Supersedes the engine-
selection design (`EngineSelection` / `ConversionElimination` passes, `Convert`
plan nodes, `ARROW_PREFERRED_OPS` routing, planned per-operator backends).

## The rule

Every column runs on the kernels of the format it is **stored** in. NumPy
stays NumPy, Arrow stays Arrow, and a frame may mix the two. The engine never
converts a column to the other format to reach a kernel. The router follows
storage and has no preferences (`backends/router.py`):

| inputs of an operation | runs on |
|---|---|
| all Arrow | Arrow kernel |
| all NumPy (or only scalars) | NumPy kernel |
| NumPy and Arrow mixed | eager pandas, on the columns as stored |
| a format with no kernel for the op | eager pandas, on the columns as stored |

An eager evaluation is a **recorded fallback**: it goes in every open
`conversion_ledger`, raises `StrictModeError` under `collect(strict=True)`,
and emits `LazyFallbackWarning` (a `PerformanceWarning`) only when the option
`compute.lazy.fallback_warnings` is on (off by default since 2026-12-22: the
answer is the same, so `collect()` stays quiet; the lazy tests turn it on).
Its arrays are wrapped
zero-copy (`convert.array_to_pandas`), so pandas' own semantics pick the
result format, as they would in eager code. A kernel that cannot serve an
input raises `KernelUnavailable`; the evaluator then hands the call to eager
pandas instead of converting. For example, Arrow `ffill(limit=)`, and
`str_find` with non-ASCII text or regex.

## Where data enters and leaves

- **File scans produce eager's dtypes.** `scan()` yields what `read_parquet` /
  `read_csv` would: NumPy numerics, Arrow-backed `str`, and Arrow throughout
  with `dtype_backend="pyarrow"`. The scan uses the same converter as
  `read_*` (`pandas.io._util.arrow_table_to_pandas`), so collect needs no
  conversion. The schema comes from the same function, run on the empty table
  (`plan._eager_scan_schema`). With `dtype_backend="numpy_nullable"` a
  masked column is kept as the scanned Arrow column (its storage; no masked
  round trip) and declared masked, so it collects as `Int64`/`Float64`/...
- **In-memory frames** keep each column's storage (`extract_array`).
- **Collect** applies the output dtype contract (`arrays_to_dataframe`).

## The conversion ledger

`convert.conversion_ledger()` records every format crossing that goes through
the helpers, classified by kind:

| kind | meaning | allowed |
|---|---|---|
| `data` | a column converted to the other format | **never**: a defect |
| `selection` | masks, take indices, group codes, hash-input views of null-free keys | yes, they are not columns |
| `source` | a file scan converted to eager dtypes | yes, once at the scan |
| `output` | the collect-boundary dtype contract for derived columns | yes |
| `spill` | a NumPy column written to a spill file and restored to NumPy on reload | yes, storage is unchanged |

The lazy test suite runs **every test** under a ledger
(`tests/lazy/conftest.py`). A test fails if any `data` conversion happens.
Tests of the conversion helpers themselves opt out with
`@pytest.mark.allow_conversion`. Fallback warnings are ignored in tests and
tallied in the terminal summary of a non-xdist run.

The ledger covers the helpers (`to_arrow`, `to_numpy`, `selection_*`,
`eager_source_*`, spill). A direct `.to_numpy()` / `pa.array()` call bypasses
it, so the remaining direct calls were audited by hand (see below).

## Per-operator behaviour

- **Filter.** The mask is evaluated once. Arrow columns are filtered with
  `pa.Table.filter`, NumPy columns with `take(flatnonzero(mask))`. The mask
  is converted as selection data.
- **Project.** The evaluator follows storage. Boolean mask combinators
  (`and_`/`or_`/`xor`) over mixed inputs are selection data, so they stay
  native. Type inference now carries `arrow_type` through arithmetic,
  comparison and logic on `ArrowDtype` operands. For example,
  `int64[pyarrow] + 1` gives `int64[pyarrow]`, as eager does. An
  ArrowDtype timestamp compared with a NumPy datetime is `bool[pyarrow]`.
  `fill_null`/`coalesce` from an ArrowDtype column take the common Arrow type,
  and `case_when` promotes numeric branches. `str_find`, `str_rfind` and
  `str_count` are now typed as integers; they were mis-typed as string. Their
  dtype follows the column's (float64 or int64 on `str`, `Int64` on
  `string`, `int64[pyarrow]` on ArrowDtype).
- **Group-by.** Storage is computed over the keys and aggregated values only.
  - All Arrow: our kernels on the buffers of the columns for the common aggregates
    of few or very many groups (KERNELS.md), acero and the dictionary key cache. With a count-distinct
    aggregation, the group codes below are computed in Arrow; `nunique` comes
    from (group, value-code) pairs and the other aggregations run in acero
    keyed by the group id.
  - All Arrow, where every key and value is a column of integers, floats or times in
    one chunk with no missing value: the kernels for NumPy columns read its memory
    (`backends/arrow/views.py`, `physical/groupby/in_place.py`). No column is copied or
    changes format, and the result is handed back in the Arrow types that acero gives.
    Float keys and columns with a missing value or several chunks go the ways above.
  - acero gets `large_string` keys as `string` (new offsets, the same text), which its
    fast way to find groups needs, and gives them back as `large_string`.
  - All NumPy: the direct-address kernel for a dense single-int key.
  - NumPy values, with keys in either format: the **coded group-by** for
    sum/count/mean/nunique.
    1. Each key is factorized in its own storage into first-appearance codes.
       Arrow keys use `pc.dictionary_encode`, or the data buffer itself when
       every value is one byte. NumPy keys are direct-addressed when they are
       bounded ints, and use `pd.factorize` otherwise. The codes are
       selection data.
    2. Multiple keys combine through a direct-addressed first-row table, or
       `pd.factorize` for a large key space. The keys combined so far are
       compressed when the space would overflow int64.
    3. Values are aggregated with `np.bincount` (in parallel over row chunks
       for large inputs), skipping NaN. `nunique` deduplicates
       (group, value-code) pairs with a radix sort.
    4. Key values are gathered at each group's first row, in their own
       storage. Results keep eager's dtypes: an int32 sum is int32, a bool
       sum is int64.

    This gives eager `groupby(keys, sort=False)` semantics: null keys are
    dropped and groups come in first-appearance order.
  - Anything else: `df.groupby(keys, sort=False).agg(**named)` on a zero-copy
    frame, a recorded fallback (`"groupby"`). This covers Arrow values under
    NumPy or mixed keys, min/max/median and other aggregations on NumPy
    values, dictionary or Arrow float keys, and int sums that float
    accumulation cannot hold exactly.

  Streaming and pre-aggregation require all-Arrow input.
- **Sort / top-k.**
  - All-Arrow keys: Arrow's multi-threaded table `sort_indices`.
  - Large all-NumPy keys: the radix lexsort.
  - Mixed keys: each key becomes order codes in its own storage (NumPy
    `_lexsort_key`, Arrow dense `pc.rank`), then the codes are lexsorted.
  The permutation is applied with storage-preserving takes.
- **Distinct.** Each column gets equality codes in its own storage
  (`pd.factorize` or `pc.dictionary_encode`), and the first occurrence of
  each code row is kept.
- **Join.**
  - `pd.merge` / Cython fast paths gather each column in its storage.
  - acero runs only when every data column on both sides is Arrow.
  - Semi/anti joins compute keep-positions from the keys only (Arrow kernel,
    NumPy kernel, or eager `isin` for mixed keys), then gather.
  - Sort-merge and cross joins use zero-copy frames.
- **Concat / materialize / morsel merge.** These go through
  `convert.concat_parts`. All-Arrow parts become one `ChunkedArray`, all-NumPy
  parts are concatenated with `np.concatenate`, and mixed parts go through
  eager `pd.concat`, a recorded fallback.
- **Fused filter+aggregate kernels** read NumPy columns, and Arrow ones in place under
  the same rule as the group-by. An Arrow column with a missing value or several chunks
  goes to the regular path instead of being copied.
- **Spill** writes NumPy columns into IPC/Parquet with their dtypes in the
  file metadata, and restores them to NumPy on reload. Grace-join partition
  ids come from `pd.util.hash_pandas_object` over the key in its own storage.

## Removed

- The `Convert` node and `PhysicalConvert`.
- The `EngineSelection` and `ConversionElimination` passes, and
  `BackendRequirements`.
- `ensure_backend` in operators, `should_use_arrow`, and
  `ARROW_PREFERRED_OPS`.
- `planned_backend` on filter and group-by. Explain still shows
  `sink: groupby[arrow|numpy|mixed]`.
- The Arrow kernels that ran through `.to_numpy()` and back: `diff`,
  `pct_change` and `interpolate_linear`. These now run in eager.

## Audit (2026-11-28)

An audit of this change found 21 regressions (15 wrong answers, 6 crashes)
plus dtype mismatches. None was covered by a test, because the suite used
almost only int64/float64/bool columns. All of them are fixed:

- grace join partitions now hash a canonical key, so equal keys of different
  dtype or storage land together;
- grace partitions keep their storage, and the sort-merge fallback is eager
  `pd.merge`;
- mixed masks with nulls keep Kleene logic;
- temporal arithmetic, `isin`, `count`, `mean` and `nunique` are typed as eager
  types them;
- the coded group-by checks every 1-byte value and no longer aliases its
  output buffers or overflows;
- dictionary keys sort in category order and distinct over chunked
  dictionaries is correct;
- NumPy sort and top-k put NaN/NaT/None last in both directions;
- `is_null` treats NaT as missing;
- the unnamed-index parquet scan works.

A second pass fixed the remaining P2 items:

- Parquet scans type int/bool columns from the footer's null counts, so
  `head()` gives `read_parquet`'s float64/object for a column with later
  nulls;
- masked int64 columns are Arrow in every batch, with no per-row-group
  storage flip;
- CSV scans use pandas' NA strings, and all-null columns become float64;
- ArrowDtype dictionaries stay ArrowDtype;
- Arrow semi/anti joins take different key names;
- the Arrow join records its row-index columns as selection data;
- NumPy `coalesce` has a kernel.

A third pass fixed pre-existing items:

- `lag`/`lead` crashed (the kernels take `periods=`, the expression passes
  `n=`). They are now a recorded eager fallback, typed as eager types them,
  and a window no longer evaluates its inner expression over the whole
  column before going to eager;
- arithmetic is typed with NumPy's promotion for NumPy/masked operands (a
  Python scalar does not widen `Int8`), object operands stay object, Arrow
  `int // int` keeps the left type, and a bool scalar with an Arrow operand
  no longer crashes;
- `collect(strict=True)` raises `StrictModeError` at the first eager fallback
  or data conversion.

A fourth pass fixed more pre-existing items:

- `scan().tail()` returned the first rows (the streaming limit had no tail
  branch), and an empty file-scan result had no columns;
- Arrow int `/` truncated; it now divides in float64, and a NaN result of
  Arrow float arithmetic is null, as eager makes it;
- the algebraic identities (`x / 1 -> x`, `x + 0 -> x`, ...) apply only when
  they keep the dtype;
- `concat` types a column with `find_common_type`, as `pd.concat` does, and
  Arrow parts with no common Arrow type go to eager instead of raising.

A fifth pass fixed more pre-existing items:

- a pushed-down parquet filter keeps eager's NaN semantics (`NaN != 1` and
  `~(NaN > 2)` are True), translated by polarity so plain comparisons still
  prune row groups;
- single-key top-k is stable, as sort + head;
- `rank`/`dense_rank` rank as eager (missing stays missing; typed by storage);
- Arrow `&`/`|` are Kleene, and the cached Arrow call is an allowlist, so an
  IR name no longer reaches a same-named `pc` function with other semantics;
- a `str` or categorical comparison or predicate is a NumPy bool with a
  missing value False (`!=` True), as eager; ArrowDtype `string` stays
  Kleene. A `large_string` column was taken to be `str`, so `string[pyarrow]`
  stayed a gap until the sixth pass (below);
- ordered categoricals keep `ordered`, and compare and reduce in eager;
  object and categorical `.str` methods run in eager;
- object columns stay object on output, and an ArrowDtype `string` column
  stays ArrowDtype;
- a projection of aggregates broadcasts to the filtered rows whether or not
  the fused kernel serves it.

`tests/lazy/test_storage_matrix.py` now runs filter, sort, top-k, distinct,
group-by and join over 19 key dtypes (NumPy, masked-like, object, `str`,
categorical, ArrowDtype) against eager pandas. `TestAuditRegressions` in
`test_storage_decides.py` pins the rest.

A sixth pass made the type model carry each column's missing-value
semantics, which the storage alone does not tell (`str`, `string[pyarrow]`
and `ArrowDtype(large_string)` all store `large_string`; masked columns are
stored in Arrow like ArrowDtype ones). `LazyDtype.na_semantics` is one of:

| `na_semantics` | dtypes | comparisons, predicates | results |
|---|---|---|---|
| `"nan"` | NumPy, `str`, `Categorical` | NumPy bool; missing compares False (`!=` True) | NumPy |
| `"na"` | `Int*`/`UInt*`/`Float*`/`boolean`, `string` | Kleene (`pd.NA`) | masked |
| `"arrow"` | `ArrowDtype` | Kleene (null) | `ArrowDtype` |

It is set from the eager dtype at the source (`from_pandas_dtype`), derived
for computed columns by type inference, and read by:

- the evaluator, which infers each call's operand dtypes from the input
  schema and passes `two_valued=` to the Arrow comparison and string
  predicate kernels (a `string[pyarrow]` `!=` filter now drops the missing
  rows, as eager does);
- the output contract and `array_to_pandas`, which wrap a column as its
  declared dtype (`string[pyarrow]`, `ArrowDtype(string)`, `Float64`, ...);
- the pushed-down parquet filter (NaN polarity only for `"nan"` columns).

Masked columns are now stored in Arrow (`pa.array(masked)`), never as NumPy
float with NaN, so a masked `Float64` keeps NaN and NA apart and
`dtype_backend="numpy_nullable"` scans are supported. Aggregates are typed by
context: a grouped aggregate keeps the masked dtype (`Int64` count, `Float32`
mean of `Float32`), a whole-column one is eager's NumPy scalar broadcast in
its own dtype (`int8` min, `float32` sum). Also fixed: the fused count fast
path counted every row of a column it could not check for missing values,
and the NumPy `count` kernel counted NaT and `pd.NA`; masked `x ** 0` and
`1 ** x` are 1 for a missing `x`; `float32 / 2` stays float32; a categorical's
`.str` transforms are object; a `string[python]` `isin` runs in eager.
`TestNASemantics` in `test_storage_decides.py` pins it.

## Known gaps (none of them is a conversion)

- **A categorical join key comes back `Categorical`;** eager's merge gives
  `str`. This predates the change.
- **The `Categorical` ↔ Arrow dictionary mapping happens at the source.**
  `extract_array` turns the codes into Arrow indices. `array_to_pandas`
  restores the `Categorical` (codes plus the small dictionary) when such a
  column reaches eager pandas.
- **One residual `extract_array` conversion:** an in-memory masked array
  is copied into Arrow (its values plus the mask as a validity bitmap). The
  choice is by dtype, so a column has one storage in every batch, and the
  output contract restores the masked dtype. It is not ledger-tracked. A
  scanned masked column is not copied.
- **`optimize/cardinality.py` samples columns for join sizing.** This happens
  at planning time, on a sample only; it is not on the data path.
- **Times with a zone are held in Arrow** (`extract_array`, a timestamp type that
  names the zone), as masked columns are; the values are the UTC times that pandas
  stores, `NaT` is null, and the output contract makes the pandas dtype again. As
  Python objects every operation took 20 us per row. Joins, sorts and group-bys run in
  the engine. Functions of the local time (parts, rounding, `strftime`,
  `tz_localize`) run on the local times as on a column without a zone
  (`backends/zones.py`); pandas computes the rows whose local time comes twice or
  never, or raises for them. Other functions run in pandas on arrays of its dtype. A zone that Arrow
  has no name for (an offset with seconds, a zone of `dateutil`) still means objects
  (`types.arrow_zone_type`).
- **Eager's `Series.median()` and `groupby().median()` disagree on
  `float64[pyarrow]` NaN.** The lazy engine follows the group-by.
- **The dead routing config is gone.** `filter_arrow_threshold`, the
  `should_use_arrow_*` methods on `ThresholdConfig`, and the adaptive
  filter/group-by thresholds drove no decision after this change and
  were removed in a later cleanup.

## Performance

Setup:
- TPC-H SF-1 (DuckDB `dbgen`), in-memory pandas tables: NumPy numerics,
  `str` strings, `datetime64[us]`.
- `use_physical_planner=True`; best of 3 interleaved runs per query, each
  after 1 warm-up.
- Engines: `HEAD` vs storage-decides, the same build and process setup. Only
  `pandas/lazy` differs; the `HEAD` copy is loaded via an import hook.
- Taken after the audit fixes (2026-11-28), with the load average at 3–6.
- All 22 queries validate against DuckDB's `PRAGMA tpch(n)`, with zero `data`
  conversions.
- Eager fallbacks: q2 (`min`) and q15 (`max`) group-bys run in eager pandas,
  as recorded fallbacks. An earlier version of this section claimed zero
  fallbacks because the group-by path did not record them (audit SA-32).

| query | HEAD ms | storage-decides ms | ratio |
|---|---:|---:|---:|
| q1 | 162 | 213 | 1.31 |
| q2 | 62 | 60 | 0.97 |
| q3 | 71 | 71 | 1.00 |
| q4 | 104 | 102 | 0.98 |
| q5 | 80 | 81 | 1.01 |
| q6 | 8 | 9 | 1.04 |
| q7 | 131 | 128 | 0.98 |
| q8 | 60 | 60 | 1.00 |
| q9 | 139 | 130 | 0.94 |
| q10 | 124 | 121 | 0.97 |
| q11 | 21 | 20 | 0.96 |
| q12 | 126 | 115 | 0.91 |
| q13 | 101 | 104 | 1.03 |
| q14 | 32 | 33 | 1.01 |
| q15 | 43 | 43 | 1.01 |
| q16 | 52 | 45 | 0.87 |
| q17 | 87 | 83 | 0.95 |
| q18 | 138 | 106 | 0.77 |
| q19 | 157 | 155 | 0.99 |
| q20 | 140 | 161 | 1.15 |
| q21 | 518 | 685 | 1.32 |
| q22 | 37 | 36 | 0.98 |
| **sum** | **2391** | **2558** | **1.07** |

After this table was taken, three group-by changes cut the q1/q21 costs:
- multi-key codes skip null bookkeeping for null-free keys;
- the bincounts of one group-by share a single pool dispatch;
- sorted int keys take run codes and run-start first rows instead of a
  scatter/argsort remap.

With these, q1 is 184 vs 172 ms (1.07x) in interleaved runs. q21's
`nunique` group-by drops from 174 to 146 ms, against 116 ms for `HEAD`'s
kernel. The full table has not been re-taken on a quiet machine.

Where the residual cost is:

- **NumPy-valued group-bys no longer reach acero.** `HEAD` cast NumPy numerics
  to Arrow (zero-copy) to use acero's multi-threaded hash aggregate.
- **Without the coded group-by** these queries ran pandas' single-threaded
  Cython groupby, and the suite was 1.38x. The coded group-by brings that
  back to about 1.07x by:
  - reading 1-byte string keys from their data buffer;
  - direct-addressing bounded int keys, with run codes for sorted ones;
  - running `bincount` in parallel over row chunks;
  - computing `nunique` with a radix-dedup.
- **q21's remaining gap is first-appearance order.** `HEAD`'s single-key
  `nunique` kernel returned groups in sorted-key order. That is not eager's
  `groupby(sort=False)` order, and q21 hid it only because it sorts
  afterwards. The coded path pays for correct key codes and first rows.
- **Closing the rest** needs a NumPy-native parallel multi-column grouped
  reduction: one pass over all value columns.
