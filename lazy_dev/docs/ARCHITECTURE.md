# Lazy Pandas Architecture

This document describes the lazy pandas execution architecture as implemented.
For plan construction and the physical planner in depth, see
[PLANNING.md](PLANNING.md); for the optimizer, [OPTIMIZER.md](OPTIMIZER.md);
for per-operation backend choices, [KERNELS.md](KERNELS.md).

## Execution Pipeline

```
User Query (Expr API)
    │
    ▼
Logical Plan (plan.py)            built incrementally by LazyDataFrame methods
    │
    ▼
Optimizer (optimize/)             12 rule-based passes, cached per LazyDataFrame
    │
    ▼
Physical Planner (planning/)      logical → physical operators, operator fusion
    │                             (unless use_physical_planner=False)
    ▼
Execution                         array-based (ArrayDict) or pandas fallback
    │
    ▼
pd.DataFrame                      constructed once, at collect()
```

Two execution paths exist:

1. **Physical engine** — operates on raw arrays via backend kernels. The
   default of `collect()` since 2026-12-22. Supports streaming, spilling, and
   parallel execution. `planning/` finds repeated parts
   (`repeated_subplans`, `totals_in_one`, `shared_right_sides`, `one_read`), makes the physical plan
   (`planner`), fuses operators (`fusion`), marks what join chains and sorts leave for later
   (`join_chains`, `kept_rows`, `group_filters`) and runs it (`run`); the
   operators are in `physical/`: `base`, `project_filter`, `fused`, `reshape`,
   `limit` and the packages `scan`, `groupby`, `join`, `sort`, `distinct`.
2. **Pandas evaluator** (`eval.py`, `eval_plan.py`) — operates on
   DataFrames/Series with eager pandas calls. `collect(use_physical_planner=False)`;
   the reference the engine is tested against.

## Layers and imports

Imports go downwards only (`pandas/tests/lazy/test_layering.py` fails on an
upward one, also inside a function body):

| Layer | Package | Knows about |
|---|---|---|
| Frame and planner | `frame.py`, `eval_plan.py`, `planning/` | everything below |
| Pipeline engine | `engine/` | operators, kernels |
| Physical operators | `physical/` | kernels |
| Kernels | `backends/` | types and expressions |
| Core | `ir.py`, `expr.py`, `types.py`, `plan.py`, `optimize/`, `cost.py`, `threads.py` | itself |

Three operations go upwards at run time, through `engine_entry.py`, which the
engine fills in when it is imported: a cached subplan runs its inner plan
through the pipelines (`execute_plan`), a join chain runs as morsel pipelines
(`run_chain`), and a large join build side is hashed on the engine's threads
(`hash_build`).

What operators and the engine both need lives in `physical/base.py`:
`PrecomputedInput` (a node whose result is known), `Projected` /
`take_finished` (a projection finished by the operator below), and
`PhysicalPlan.projection_levels()`.

A size gate or an entry point that tests
patch is read through its module (`parallel.MIN_PARALLEL_ROWS`), never
imported by name, which would freeze a copy.

The engine's modules, from the bottom: `graph` (pipelines, sinks and their
compiler), `batch_ops`, `group_batches` and `batches` (which pipelines take or
hand on batches), `decisions`, `parallel`, `run` (one pipeline) and `pipeline`
(all of them). Under `engine/morsel/`: `scheduler`, `row_tests`, `key_lookup`,
`project`, `table_pipeline`, `row_order` and `jointree` (a join chain).

## Annotations

Signatures name what they take: `IRNode` (or the one node class a function
is written for), `LogicalPlan`, `PhysicalPlan`, `Schema`, `LazyDtype`, and
the aliases of `backends/types.py`: `ArrayLike` (a NumPy or Arrow column),
`PyArrowArray`, `ArrayDict` (name to column; `LateColumns` and
`SelectedArrays` are dicts too; ask `backends.types.n_rows` for the number of rows,
since `arrays.values()` gathers every late column) and `AggSpec` (output name, input column,
function). `plan.JoinHow` is the join kinds; `physical.base.ProjectionLevels`
is the projections stacked above a node, each as (expressions, backend). A bare `Any` is left for a
value of any scalar type (a literal, a fill value, the other operand of an
operator) and for a result that is a scalar or a column depending on the
call. Inside a container, `Any` is left for the evaluated arguments of a
call (`args: list[Any]`: columns and scalars together), keyword dicts and
`Callable[..., Any]`. `pandas/tests/lazy/test_typing.py` holds a ceiling on
both kinds; `mypy
pandas/lazy` is clean. Imports needed only for annotations go under
`TYPE_CHECKING`, where the layering rule does not apply.

## Expression IR (`ir.py`)

User expressions built via the `Expr` API (`expr.py`) lower to a small IR:

| Node | Meaning |
|------|---------|
| `FieldRef` | Column reference |
| `Literal` | Constant value |
| `Alias` | Named expression |
| `Call` | Function call (carries `is_aggregate` flag) |
| `Cast` | Type conversion |

`Call.function` names (e.g. `add`, `str_lower`, `dt_year`, `groupby_sum`) are
the keys into the backend kernel registry.

## Logical Plan (`plan.py`)

| Node | Meaning |
|------|---------|
| `DataFrameSource` | Leaf wrapping an in-memory DataFrame |
| `ParquetSource` / CSV source | Leaf for lazy file scans (carries pushed-down predicate + projection) |
| `Concat` | Multi-file / multi-input concatenation |
| `Project` | Column selection/computation |
| `Filter` | Row filtering by predicate |
| `Aggregate` | Grouping and aggregation |
| `Sort`, `Limit`, `TopK` | Ordering and row limiting (`TopK` produced by the optimizer from Sort+Limit) |
| `Distinct` | Deduplication |
| `Join` | Two-input join |
| `Convert` | Explicit backend conversion boundary (inserted by the optimizer) |

## Type System (`types.py`)

`Schema` maps column names to `LazyDtype`, which tracks **both**
`numpy_dtype` and `arrow_type` plus a category ("numeric", "string",
"datetime", "boolean", "object"). This dual tracking is what enables
backend-aware planning: storage backend (where data lives) is distinguished
from execution backend (which kernel runs), and data can be converted when
profitable.

Null values use nullable dtypes with `pd.NA` semantics.

A categorical column is an Arrow dictionary in the engine. Its
`CategoricalDtype` travels in `LazyDtype.categorical` for as long as an
operation hands the column on as it is (a filter, a sort, a join, a group key,
`first` / `last` / `min` / `max`, `shift`, a `when` whose branches share it);
the output contract (`convert.as_planned_categorical`) gives the result those
categories in that order, whatever dictionary a kernel built. An operation on
the values (a string function, a comparison) plans the value type.

## Physical Execution

### ArrayDict Convention

Physical operators pass `dict[str, ArrayLike]` (NumPy `ndarray`, `pa.Array`,
or `pa.ChunkedArray`) between nodes instead of DataFrames:

```
PhysicalScan → {"__index__": ..., "col_a": ..., "col_b": ...}
    → PhysicalFilter → PhysicalProject → ... → arrays_to_dataframe()
```

Design decisions:

| Decision | Choice |
|----------|--------|
| Backend granularity | Per-node, with per-expression overrides for high-value ops (string/null ops force Arrow) |
| Mixed formats | Allowed — some columns Arrow, some NumPy in the same ArrayDict |
| Index handling | Stored as `__index__` column (`__index_0__`, `__index_1__`, ... for MultiIndex); names kept in `ExecutionContext` |
| DataFrame construction | Once, at the end of `collect()` |
| Output dtypes | A schema-driven contract (`convert.arrays_to_dataframe`) returns the dtypes the eager path would, regardless of which kernels ran: numeric/bool → NumPy, strings → default `str` (zero-copy Arrow-buffer reinterpret), genuine `pd.ArrowDtype` and Categorical preserved. Pipeline-breaker outputs assemble `copy=False` (no consolidation copy); projections keep the copy that isolates passthrough views |

### Columns Gathered Late

A text costs about 30 times as much to gather as a number, so a join and a
group-by leave texts where they are: a `LateColumn` (`physical/late.py`) is
the source column and a row number for each row. It is gathered when
something reads it.

After a group-by of texts the column is a `NumberedText`
(`physical/numbered_texts.py`): a number for each row into the distinct
texts. The next group-by takes the numbers as its keys, an expression of the
column is computed once for each text and a filter tests each text once, a
window is partitioned by the numbers, a sort takes the ranks of the texts,
and an inner or outer join and a union number the texts of their inputs alike. TPC-DS
q67, nine group-bys of the same texts one above the other, takes 1.8 s for 3.2
at scale 10. Python objects of one kind, such as the dates that
`pd.read_parquet` makes, are held in the same way if each is there for many
rows (q51).

### Several Keys in One Number

Keys of whole numbers, and texts that are numbers by then, go into one 64-bit
number if their ranges fit (`backends/numpy/words.py`): a sort, a distinct and
a join on many columns then works on one. `first_of_words` finds the first row
of each: it puts the rows in parts by hash, each of which needs a table that
fits the processor's cache (TPC-DS q97: 5.5 million rows, three columns, 73 ms
for 105). The same parts for the join itself were no faster.

### ChunkedArray Strategy

pandas Arrow-backed columns are `pa.ChunkedArray`. Most `pyarrow.compute`
functions accept chunked input directly, so kernels keep chunks as-is and only
call `combine_chunks()` when an operation requires contiguous memory.
Misaligned chunk boundaries between two inputs are handled by PyArrow
internally.

### Kernel Registry and Routing

`backends/__init__.py` keeps a registry keyed by `(function_name, backend)`,
populated via `@register_kernel("add", "numpy")`-style decorators in
`backends/numpy/*` and `backends/arrow/*`. The router
(`backends/router.py`) decides the backend per operation:

- **Arrow-preferred ops** (string ops, null handling) always route to Arrow.
- **Neutral ops** (arithmetic, comparison, aggregation) follow the input's
  storage (see [STORAGE_DECIDES.md](STORAGE_DECIDES.md)).
- **Bottleneck** accelerates rolling-window and ffill/bfill kernels when
  installed and `compute.use_bottleneck` is enabled
  (`backends/_bottleneck.py`).

When no kernel exists: strict mode raises `NotImplementedError`; normal mode
falls back to the pandas evaluator with a warning.

### Expression Evaluation

`backends/array_eval.py:ArrayEvaluator` evaluates IR trees against an
ArrayDict, dispatching each `Call` to the chosen backend kernel and converting
operands when needed. It integrates:

- **NumExpr fusion** (`backends/numexpr_fusion.py`) — arithmetic/comparison
  subtrees over large NumPy arrays (≥100K elements) are compiled into a single
  multi-threaded NumExpr evaluation, avoiding intermediate allocations
  (2–10x for complex expressions). Not on the engine's own threads: with more than
  one thread of its own, NumExpr runs one expression at a time in a process, and the
  others wait (four callers took as long as one). NumPy does those morsels.

## Operations pandas computes

Three operations have no engine kernel yet and run on pandas' own under both
evaluators, each through one function so the two cannot drift: the as-of join
(`backends/asof.py`, `AsofSpec`, `asof_join_in_pandas`), the rolling time
window (`backends/rolling_time.py`, `TimeRollingSpec`, `rolling_in_pandas`)
and a group-by with a quantile or a non-default `ddof`
(`backends/grouped.py`, `grouped_in_pandas`). Each takes the planned type of
every output and returns the columns in it, so the result type never depends
on the data.

`AsofJoin` and `TimeRolling` are logical nodes of their own. The optimizer
optimizes their inputs and moves nothing through them (a filter above stays
above). Their physical nodes (`PhysicalAsofJoin`, `PhysicalTimeRolling` in
`physical/reshape.py`) are childless, as a cached subplan is: each input runs
through the pipeline engine as a query of its own (`engine_entry.execute_plan`).

The row operations (`slice`, `reverse`, `gather_every`, `top_k`, `bottom_k`)
and `group_by_dynamic` are not nodes: they are composed in `frame.py` from
sort, head, tail, a temporary row index and `dt.floor` / `dt.ceil`, so every
evaluator and every optimizer pass already knows them.

## Joins

`PhysicalHashJoin` chooses a strategy after materializing both sides:

- **`pd.merge` (primary, in-memory equi-joins)** — the default path
  (`_execute_pandas_merge`). `pd.merge` *is* the eager-pandas join semantics
  this engine promises to match, so it is row-order- and null-correct by
  construction, and it is the fastest path measured (it beats both the custom
  indexer hash join and Arrow/acero — see `benchmarks/H2O_BENCHMARK.md`). A
  left table's index that is kept rides along as one of its columns.
- **The engine's own kernels** — joins on integer or text keys run
  on Cython indexers in `pd.merge`'s row order: inner, left and outer ones in
  memory, and all but cross joins batch by batch
  (see LARGER_THAN_MEMORY.md). A right join is planned as a left join with its
  tables swapped (`as_left_join`), unless the row index is kept, which comes
  from the left table. Keys that are floats, such as the integers of a NumPy
  column with missing values, are made integers first (`join_keys.comparable`):
  whole numbers as they are, others by their bits. Integers beside floats that
  are not all whole numbers go to `pd.merge`. Semi and anti joins on other keys
  use pandas' `hashtable.ismember` or Arrow's semi join, whichever has the
  keys' storage (the `semi_join` kernels).
- **Times are integers to a join or a group-by.** The keys of times, dates and
  durations, in NumPy or Arrow, are compared by their ticks (`join_keys.as_ticks`,
  `groupby/keys.numbers_of_key`), in the finer unit if two sides differ. The columns
  themselves stay as they are. Joins of files on them stream and split as those on
  integers do.
- **Grace hash join (size-triggered, out-of-core)** — used *only* when
  spilling is enabled **and** the materialized inputs exceed the operator
  budget; small joins with spill enabled still take the fast `pd.merge` path.
  Both sides are hash-partitioned and spilled, partition pairs joined in
  memory (each pair itself via `pd.merge`), and both tables are
  merged whole on pathological skew (`physical/join/grace.py`).
- **Parallel side execution** — left and right subplans execute concurrently.

### What a Chain of Joins Skips

A chain reads its largest table in morsels and looks each row up in the smaller
ones (`engine/morsel/table_pipeline.py`, `_libs/lazy_morsel.pyx`):

- **Runs of rows outside a join's keys.** The build side knows its least and greatest
  key. If the first, middle or last key of a morsel is outside, the morsel is cut to the
  rows inside before any lookup. Fact tables are stored about in the order of time, so a
  month of dates skips most of the table (TPC-DS q82, q37).
- **The most selective step first.** Tests and lookups run in the order of the share of
  rows each keeps, for what it costs, as measured on the morsels before.
- **Rows without a partner further up.** Where a table joins one at least 4 times
  longer (`_KEYS_ABOVE_TIMES`), the longer one is first cut to the keys that the shorter
  one has after its filters and its joins with shorter tables (`KeysAbove`). A sample of
  2,000 keys decides whether that pays.
- **Copies of keys.** Several number keys, also floats with missing values, are read in
  their columns and made one number for the rows of a morsel (`StoredWords`). So such a
  join is a step of the chain, and no filtered table is copied before it (TPC-DS q25 at
  scale 10: 183 to 90 ms). Not where files are read: there the joins below come first,
  and a large file is then read at the keys that they leave (`engine/key_filters.py`).
- **Chains in two.** A join whose keys come from several earlier tables cannot be looked
  up from the largest table alone. The joins before it run as a chain of their own, and
  the rest starts from their result (`physical/join/chain.py`, q72). Where the largest
  table comes in batches, they run once for all of them (`physical/join/stream.py`).
- **Tests in Python** (texts, `CASE`) wait until 65,536 rows have come together from several
  morsels, so that threads do not take turns in many short steps.

### Which Rows Have a Match

A semi or anti join of large tables (`physical/join/members.py`) reads several number keys
as one number per row, like a chain. Each key of the shorter table first sets three bits
in a small table (16 bits per key), which leaves about one in a hundred of the rows
without a match, and only the rest is looked up in a hash table. On all cores, from
100,000 rows: 5.5 million rows against 4.3 million keys took 210 ms before and 80 after,
where few match.

An inner or left join on several numbers, whose left table is much the shorter one, reads
the keys of the long one in the same way (`rows_for_few`): only the rows that may have a
match, about one in a hundred more than do, are kept and joined. 5,000 returns to 7.2
million sales: 72 to 27 ms with 4 threads, 315 to 72 with one.

### Windows and Distinct Out of Core

Over a Parquet scan too large for the memory budget, windows and rankings run
on parts of their input split by partition key, distincts on parts split by the
compared columns, and running statistics of a whole column batch by batch, with
the end of the previous batch in front. The operator that runs in memory runs
on each part (see LARGER_THAN_MEMORY.md).

### Join Column Disambiguation

Overlapping non-key columns are suffixed in the join output schema (pandas
convention: `a` → `a_x`/`a_y`); join keys appear once. Expressions after a
join must use the suffixed names — ambiguous references raise with a message
naming both candidates. The optimizer tracks provenance (output name → source
side and original name) to push predicates and prune columns through joins
correctly. Nested joins compound suffixes; self-joins suffix every non-key
column.

## Streaming Execution

`collect(streaming=True, batch_size=...)` yields results batch-by-batch:

- **Pipeline operators** (Filter, Project, Limit) process one batch at a time.
- **Pipeline breakers** (Sort, Aggregate, Join build side) materialize their
  input before producing output. `explain(physical=True)` marks these
  boundaries with `[BREAKER]`.
- **Early termination** — `head(N)`/`limit(N)` stops scanning once N rows are
  produced (2–2.5x on large scans; up to ~10x on multi-file globs).
- Default batch size 65,536 rows is L3-cache friendly.

Streaming aggregation accumulates per-batch partial states using Arrow
kernels and merges at the end.

## Spilling (`backends/spill.py`)

Out-of-core execution is opt-in via `collect(spill_config=SpillConfig(...))`:

- `SpillManager` + `MemoryTracker` spill the largest tracked buffers when the
  memory threshold is exceeded; per-operator budgets are configurable.
- Spill files use Arrow IPC format, reloaded zero-copy via memory mapping.
- `ExternalSorter` (sorted-run merge) and `GraceHashJoiner` build on the same
  infrastructure.
- Files are session-scoped and cleaned up on manager close.

## Parallelism

All thread-pool parallelism relies on NumPy and Arrow kernels releasing the
GIL; pools are sized by `compute.lazy.threads` (default `min(8, cpu_count)`)
and gated by row thresholds so small data never pays pool overhead.
"Many Cores" below says how work is shared between more than a few threads.

- **Parallel expression evaluation** — projections with ≥8 expressions
  (configurable) evaluate in a `ThreadPoolExecutor`, one `ArrayEvaluator` per
  thread.
- **Parallel join sides** — independent subplans of a join run concurrently.
- **Sort** — large numeric single-key sorts use a Cython **thread-parallel
  LSD radix argsort** (`pandas/_libs/lazy_radix.pyx`; keys built vectorized in
  NumPy, ~130 ms at 10M float64, faster than Polars' `arg_sort`). Multi-key
  sorts use a **radix lexsort** (stable per-key radix composed
  least-significant-first); string keys are factorized into order-preserving
  codes first, so they ride the same path. Non-numeric/unsupported keys fall
  back to Arrow's table `sort_indices`, then `np.lexsort`. The NumPy k-way
  merge (`_parallel_argsort`) remains the fallback when the radix kernel is
  unavailable.
  **Lazy sorts are stable by contract** (ties keep their original relative
  order): it is the only tie order the eager evaluator, NumPy engine, and
  Arrow engine (whose sorts are inherently stable) can all agree on, and
  the equivalence suite asserts it.
- **Parallel gather** (`physical/gather.py:take_all_columns`) — applying sort
  indices to result columns fans out per column (~2.5x for 4 columns at
  10M rows); used by single- and multi-key sort paths.
- **Parallel concat inputs** — `PhysicalConcat.execute()` runs independent
  input subtrees (typically per-file scans) concurrently, preserving input
  order in the output.
- Arrow's internal threading is enabled where available: `Table.group_by`
  (except order-dependent first/last), `Table.join`, Parquet reads.

Measured effect at 10M rows × 5 columns: single-key sort 1.37x *faster*
than eager pandas (previously ~2x slower); multi-key sort 1.73x faster than
eager.

### Many Cores

More threads made some queries slower until December 2026. What keeps that
from happening:

- **Parts by rows, not by threads** (`threads.threads_for`). A step over few rows
  is cut into fewer parts than there are threads.
- **Workers join as there is work** (`engine/morsel/scheduler.py`). A pipeline of
  three morsels wakes three threads, not sixteen.
- **One thread for each core** for steps over whole columns
  (`threads.usable_cores`): they wait for memory, and a core's second hardware
  thread only adds to the wait. Morsels fit in the cache and use every thread.
- **Long morsels in parts.** A date filter may keep all rows of a few morsels and
  none of the others, which left the work to a few threads. A long morsel runs its
  first rows, and if many are kept the rest goes back in smaller parts. This
  depends on rows and never on time, so a sum of floats is the same on every run.
- **Memory of freed columns is used again** (`_libs/lazy_memory.pyx`,
  `backends/kept_memory.py`). While a query runs, NumPy's large blocks are kept
  when freed. Fresh ones come from the system page by page, and the threads of a
  process wait for each other there. Everything goes back when the last query ends.
- **Steps that ran on one thread** are cut into slices
  (`backends/numpy/slices.py`): row numbers, gathers, checks for missing values,
  the order in which groups first appear, anti joins by a hash table, variances
  (each thread has a range of the groups), and totals found by several threads.
- **No more running threads than the option allows** (`threads.core_turn`). The inputs
  of a join run side by side and each hands work to the pools, so four threads were
  often eight. Then the one that holds the interpreter lock is often not on a core, and
  all others wait for it. A task of a pool and a morsel first take one of as many turns
  as there are threads; after 50 ms they go ahead without one, so nothing can hang.
- **The caller works too** (`LazyPool.map`). It takes tasks like the pool's threads, and
  no more of these are woken than there are tasks.
- **Turns instead of equal parts.** The threads of a group-by by place take the next
  65,536 rows when they are done with theirs, as some cores are slower than others
  (not for variances, whose last digits depend on which rows are added together).

To find what leaves cores idle, profile a query in a loop with chronon and read the
profile with `lazy_dev/benchmarks/idle_cores.py`: it tells for how long so many threads
were on a core, and what ran while there were fewer. On 16 threads TPC-DS at scale 10
had one thread running for 4.3 of 11.5 s (28 Dec 2026): 1.2 s of this read SQL and
planned, and the rest are hundreds of steps of a few milliseconds each.

Tried on 8 and 16 threads and not kept: several steps that share a key (group-by, join,
window) run in parts by the hash of the key, one part a thread. Cutting the rows by key
cost more than the steps on one thread did: q97 took 243 instead of 169 ms, and q51 532
instead of 439.

TPC-DS at scale 10 in memory on 4 cores took 28.2 s in December 2026, DuckDB 22.2 s. The
processor time was less than DuckDB's (74 s against 79 s): 2.6 cores were busy on
average, DuckDB's 3.6. What is left is short steps on one thread between the long ones.

Milliseconds in total, all queries, tables in memory (16 vCPU Threadripper
7960X, 8 cores):

| | 4 threads before | 16 before | 4 threads now | 16 now |
|---|---:|---:|---:|---:|
| TPC-DS scale 10 | 35,739 | 31,294 | 19,800 | 17,763 |
| TPC-DS scale 1 | 4,589 | 5,460 | 4,700 | 4,841 |
| TPC-H scale 10 | | | 1,993 | 1,471 |

In that run no TPC-H query was slower on 16 threads than on 4. Of TPC-DS at scale 10,
q14 was (321 to 378 ms), and seven others by 10 to 26 ms. On a busy EPYC host a few more
were (`lazy_dev/benchmarks/THREE_ENGINES.md`). TPC-DS at scale 1 is still 3 to 5% slower
on 16 threads. Using more than 4 threads only from more rows on (500,000, 1 million, or
4 times the present least rows) did not help.

Hashing long texts is the exception to one thread a core: it computes more than it
waits, and gains from the second hardware thread (`groupby/keys.py::_combined_key_hash`).

Arrow's own allocator (mimalloc) also gives memory back quickly. Starting Python
with `MIMALLOC_PURGE_DELAY=-1` took TPC-DS q67 at scale 10 from 1,775 to 1,556 ms
and q4 from 1,139 to 1,009. pandas cannot set it: it is read when Arrow is loaded.

## Lazy File Scanning (`scan.py`)

| Format | Status | Pushdown |
|--------|--------|----------|
| Parquet | Implemented | Predicate (incl. row-group statistics skipping) + projection |
| CSV | Implemented | Projection, limit; read in batches by eager's parser (`backends/csv_reader.py`) |
| JSON | Not yet implemented | — |

Paths may be local files, glob patterns (`data/*.parquet`), or fsspec URLs
(`s3://`, `gs://`, `https://`). Multi-file scans plan as `Concat` of
per-file sources, so pushdown applies to every file.

## Index Preservation

By default results get a fresh `RangeIndex` (materialized as int64).
`collect(preserve_index=True)` carries the original index through the plan as
`__index__` column(s), including through joins and groupby
(`with_row_index`/`set_index`/`reset_index` are also available on
`LazyDataFrame`). Group keys become the index for grouped results, matching
eager pandas.

## Invariants

Every optimization and execution path targets **value equivalence** with
eager pandas under nullable-dtype semantics:

- same values and column order (dtypes may differ: nullable/Arrow-backed
  output is documented behavior)
- same NA presence and NaN-as-missing semantics: aggregation kernels mask
  float NaN to null (Arrow) or drop it (NumPy), and rows with missing
  group keys are dropped, matching pandas `skipna`/`dropna` defaults
- `collect(optimize=False)` and `collect(use_physical_planner=False)` are
  always available as reference paths; equivalence is enforced by
  `tests/lazy/test_optimizer_equivalence.py`

Note that *index, groupby shape, and null-representation defaults
deliberately differ* from eager pandas (Polars-style positional results);
see PROPOSAL.md for the full kept-vs-deviates breakdown.
