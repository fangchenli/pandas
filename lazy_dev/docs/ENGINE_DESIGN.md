# The engine

How a physical plan runs: on pipelines, in morsels of rows, on all cores
(`pandas/lazy/engine/`). What comes before is in [PLANNING.md](PLANNING.md), what goes to
disk in [LARGER_THAN_MEMORY.md](LARGER_THAN_MEMORY.md).

## Principles

- **Loops in C, plans in Python.** Python hands out pieces of tens of thousands of rows.
  Every loop over rows is a kernel of Arrow, NumPy or our Cython, without the interpreter
  lock, so threads are enough and processes are not needed.
- **Columns keep their storage.** A column comes out as NumPy, nullable or Arrow as it came
  in, and the plan chooses no backend. Inside one step, values may be read or copied in the
  other format where that kernel is faster ([STORAGE_DECIDES.md](STORAGE_DECIDES.md)).
- **pandas defines the answer.** Joins, group keys, ties of a sort and missing values follow
  pandas, or pandas' own kernel is used.
- **Rows are copied late.** Row numbers move through a plan, and a column is gathered when
  something reads it.
- **Measured, or not in.** Each size limit in the code names the measurement that set it.

## Pipelines

`engine/graph.py` cuts the tree of operators into pipelines. A pipeline has a source (a
scan, or the result of another pipeline), operators that take rows as they come (filters,
expressions, limits, lookups in a join's table) and a sink that needs all rows: a sort, a
group-by, a distinct, or the build side of a join.

```
Sort                         pipeline 2:  result of 1 -> sort
└─ Filter                    pipeline 1:  scan -> filter, project -> group-by
    └─ Aggregate
        └─ Project
            └─ Filter
                └─ Scan
```

`explain(physical=True)` prints them. `engine/pipeline.py` runs them, two that do not need
each other side by side.

Rows go through a pipeline in one of three ways:

| | When |
|---|---|
| whole columns | tables in memory whose steps are fast on columns and use all threads by themselves |
| morsels | join chains, filters with aggregates, texts: 128,000 rows at a time (`compute.lazy.morsel_size`), taken by the threads as they become free |
| batches | files, and anything that would not fit the memory budget |

**The scheduler has no thread of its own** (`engine/morsel/scheduler.py`). The threads of
one pool take the next morsel from the pipeline themselves. The one that finishes the last
morsel completes the sink and starts the pipelines that waited for it.

## Join chains and filters in morsels

- **A morsel is a selection, not a slice of copied columns.** The columns
  stay in place; a morsel is a row range plus a selection vector of the
  rows still alive. Filters and join probes refine the selection, and a
  probe adds one build-row vector per joined table. Nothing is gathered
  until an expression or the output needs a value. (Copying
  every column for each morsel was 1.8x slower than whole columns.)
- **A join chain is a tree of pipelines.** The largest table is the root;
  every other table is a pipeline whose sink is a lookup (a position
  array, an uncleared position array validated against the build key, or
  a hash table) that its parent probes. Probes that only filter are
  ordered by their measured pass rate; fan-out probes keep plan order.
  A filter that no kernel runs (an `OR` of conditions, say) is evaluated in
  Python: it comes after the probes that keep at most half of the rows, and
  a morsel then has twice the rows (TPC-DS q48: 170 to 125 ms).
- **Scheduler.** One pool; a pipeline exposes a claim cursor and workers
  take morsels themselves; the worker that finishes a pipeline's last
  morsel finalizes it and activates the parent; `fork` lets a finalize
  step hand independent work (merges, lookup builds) to idle workers.
  Nested runs execute inline.
- **Sinks are incremental.** The projection above the chain is evaluated
  inside the root pipeline (on batches of at least 32K rows, since an
  evaluation has a fixed cost), and a sums-only aggregate above it
  receives one row per group and morsel. The decision to reduce a morsel
  depends only on that morsel's rows, so a query adds the same numbers
  in the same order on every run.
- **Group keys of one table.** When an aggregate groups by several columns of
  one joined table, or by values computed from them, the chain computes them
  on the table and gives the rows with the same keys one number, counted from 0
  (962 brands of 102,000 items have few enough for a place each: TPC-DS q57's
  group-by 76 to 50 ms, q47's 140 to 60 at scale 10). The aggregate groups by that one integer and takes the keys from
  the table (`physical/join/table_keys.py`). This needs a table of at most
  half the joined rows. TPC-DS q11 (14 keys of 100K customers, 2.7M sales):
  1.18 to 0.47 s, q22 0.67 to 0.12 s; the 99 queries 17.6 to 14.8 s.
  One key is enough if it holds Python dates, which are slow to compare (sales
  by day: 208 to 77 ms). A condition on the aggregates right above (`HAVING`)
  runs before the keys are taken, so only the kept groups gather theirs, and
  counting a key counts the numbers. If one of the keys is different in each row
  of the table (found once for an Arrow column) and none is missing, the row itself is
  the number: no key is compared, and those that are computed (SQL makes
  `fill_null(k, ""), is_null(k)` of a key) are computed when something reads them, for
  the rows that are left (`late.ComputedColumn`). TPC-DS q4 (December 26, 2026, with
  the filter below its nested union and without gathers that nobody reads): 456 to
  240 ms, q11 226 to 156 ms, q74 173 to 134 ms; DuckDB takes 164, 116 and 67.
- **Join keys read in place.** The keys of the largest table are often no int64
  column: floats with NaN for missing ones, int32, or Arrow columns with a bitmap and
  in pieces. `StoredKeys` turns them into numbers 1,024 rows at a time inside the
  morsel, where a converted copy was made of the whole column before. This holds
  for one key or a pair of the root's keys, also for Arrow integers in several pieces
  (TPC-DS q88 in Arrow 225 to 140 ms, q21 66 to 37). A semi or anti
  join on one number key marks the shorter side in a table over its range and reads the
  other in place (`join_keys.has_match`).
- **Joins of two tables.** One inner join is a chain of one step when its keys are
  numbers of which some are floats or in Arrow (`join.memory.reads_keys_in_place`), and
  its morsels run when the smaller table has at most a 16th of the rows of the larger
  (`jointree._reads_keys_in_place`). Whole NumPy tables on integer keys are gathered faster
  as columns (TPC-H q19: 29 against 34 ms). Such a chain keeps its row order for a sort
  that may see ties, as this costs little and to run the query again everything (TPC-DS
  q49 ran twice: 240 against 140 ms).
- **Totals without keys** (`physical/groupby/totals.py`) are added up in the morsels, and
  no joined row is gathered.
- **Only where order is unobservable.** A chain takes this path when the
  decision layer has marked its output order free; everything else runs
  as before. `compute.lazy.morsel_pipelines` turns it off.

## Vector kernels

pandas already vendors xsimd for
its moments kernels, compiled for one fixed baseline (SSE2 on x86-64,
NEON on arm64). The lazy engine adds two things in `pandas/_libs/simd/`:

- `lazy_select.cpp` + one file per architecture: range tests and
  column-to-column comparisons that write kept row numbers (compare to a
  bit mask, `xsimd::compress` the row numbers; a gather variant for rows
  listed by a selection vector). xsimd supports AVX-512 in full; what
  differs by architecture here is packing the kept rows. On AVX-512F
  `xsimd::compress` is one instruction. On AVX2 xsimd's generic `compress`
  (a swizzle through a mask computed per call) is slower than a plain
  loop, so `store_kept` looks the mask up in a table of the sixteen
  permutations and does one `permutevar8x32`. One source file per
  architecture (`lazy_select_avx512.cpp`, `lazy_select_avx2.cpp`, both
  including `lazy_select_arch.h`) is compiled with that architecture
  enabled, and the baseline file asks `xsimd::available_architectures()`
  once: AVX-512F, else AVX2, else the Cython loops. The kernel over rows
  listed by a selection vector stays a loop on AVX2, whose gather is no
  faster. `lazy_fused_agg.simd_level(most)` limits the level for tests
  and A/B runs. 6M rows, one thread, loops / AVX2 / AVX-512 in ms: range
  of ints 4.5 / 3.0 / 2.4, with a code table 10.1 / 4.8 / 3.6, range of
  floats 20.1 / 2.8 / 2.1, compare count 6.4 / 4.4 / 3.8, compare rows
  10.9 / 6.9 / 6.3; the 22 queries at SF-1 430 / 404 / 398 ms.
  On AArch64 `lazy_select_neon.cpp` builds the same templates for NEON,
  which every such CPU has (no flag, no check at run time; level 1). A
  NEON vector holds two rows, and on an Apple M-series core the plain
  loop is already as fast as a step of two, while xsimd's generic
  `compress` is three to twelve times slower than the loop. So the NEON
  step is eight rows (`step_of`): four tests narrowed to one byte of
  bits (`step_bits`), then the kept rows' offsets from a 256-entry table,
  widened and added to the step's first row (`store_step`). Measured in
  a Linux VM on an Apple M-series Mac, gcc 11, 6M rows, loop / NEON in
  ms: range of ints 3.8 / 2.1, with a code table 3.6 / 3.1, range of
  floats 3.8 / 2.1. Comparing two columns gains nothing there (count
  2.3 / 2.3, rows 2.6 / 3.8), so `pandas_lazy_select_compares()` is 0 on
  NEON and those callers keep their loops, as does the kernel over
  listed rows. The NEON kernels were checked on that machine against
  plain loops (137 thousand random cases). A native macOS build (Apple
  M1, Apple clang 21, release) confirms it: the lazy suite passes, and
  the kernels inside pandas run, loops / NEON in ms, range of ints
  2.8 / 1.9, with a code table 5.4 / 2.8, range of floats 3.8 / 1.9,
  floats with a code table 5.4 / 2.8. The 22 queries at SF-1 do not
  move (NEON 277 ms, loops 274 ms, interleaved medians): on that core
  the scans are too small a share of each query. Elsewhere the Cython loops run. The templates sit in an anonymous namespace so the linker
  cannot pick an AVX-512 instance of an inline function for baseline
  code.
- `lazy_strfind.cpp`: the literal search behind `str.contains`, over a
  string column's bytes as one run (first-and-last-byte filter, sixteen
  positions per step). Baseline only: it is bound by memory, not by
  vector width.

Each has a switch for A/B runs and tests (`lazy_fused_agg.use_simd`,
`lazy_string.use_simd`), and `tests/lazy/test_simd_select.py` runs every
kernel both ways against NumPy.

## Threads

Parallel steps ask `pandas.lazy.threads.thread_count()`: the `compute.lazy.threads`
option, else the CPUs the process may run on (its affinity mask), capped
at 8. The shared pools are rebuilt when the count changes
(`shared_pool`). Arrow keeps its own pool; `arrow_use_threads()` lets an
Arrow group-by or join use it only from the calling thread, never from
inside one of the engine's `lazy-*` workers, so the two pools do not
multiply. The engine's pools are separate objects of the same size. When
several inputs of a join run side by side (threads `lazy-inputs-*`), each hands
its work to these pools, and `threads.core_turn` lets no more tasks compute at
once than the engine may use threads: with more, the thread that holds
Python's lock is often not running (TPC-DS q4, q14, q23).

A process forked after a query (`multiprocessing` on Linux) has none of these
threads, so it starts with new pools.

## Row order and query scope

The tests are
`pandas/tests/lazy/test_correctness_review.py` (one section per finding)
and `test_semantic_matrix.py` (every execution mode against plain eager
pandas, nothing sorted before the comparison).

- **When a join's row order is hidden** (`decisions.py`,
  `output_order_unobservable`). A join may run order-free only if nothing
  downstream can see its order. A subset `distinct` sees it (it keeps the
  first row per value). A sort or top-k sees it too unless its keys cannot
  tie, because the sorts are stable: the walk carries the columns known to
  identify a row (an aggregate's group keys, every column after a
  whole-row distinct, followed through renames) and a sort hides the
  order only when its keys cover them. `order="relaxed"` also lets a sort
  that ends the query place tied rows freely. A sort whose keys may tie is
  tried without the order first, and the query runs again only if two rows
  tie and differ in some column (`physical/sort/ties.check_tied`). A top-k looks at
  all rows that tie at its cut for that. The logical join reordering
  uses the same rule and additionally refuses aggregates and expressions
  that read row order (`first`, `shift`).
- **A join whose order is seen can still run in the join engine**
  (`PhysicalJoinChain.restore_order`, `engine/morsel/row_order.py`). The engine numbers every result row by its place in
  the order of the joins as written (the bases' row indices as one
  mixed-radix int64) and sorts the result's index columns by it before
  the columns are gathered; rows reduced per morsel for a sums-only
  aggregate carry their group's smallest number. Gates, both measured:
  not when the written order already starts at the largest table and its
  first join is to a filtered table, and not when a sampled estimate
  says the result is long (over 250K rows and over a sixteenth of the
  scanned table).
- **Group order in the fused aggregate.** The kernel records the first
  kept row of every group; chunks merge by minimum and the groups are
  emitted in that order, whatever the key's storage.
- **Predicate lowering** lives in `physical/bounds.py`:
  `closed_range(dtype, op, literal)` returns the closed range that selects
  exactly eager's rows, or None, and the planner then does not fuse. No
  sentinel stands for "unbounded" (INT64 min is a value; NaT is excluded
  by the range of a datetime column), a datetime literal is converted to
  the column's unit as an exact fraction at plan time, a float literal
  follows NumPy's rule for the column's dtype, and comparisons NumPy
  itself answers inexactly (int64 against a float of 2**53 or more) are
  declined. A fused plan runs only on columns whose runtime dtype is the
  planned one.
- **`count(expr)`** fuses only for a bare column (or a literal); any
  computed argument takes the ordinary path, which counts its non-missing
  values.
- **Helper columns** get their names from `pandas.lazy.naming.fresh_name`
  against the columns in play, so a user column called `__first_row__`
  is data like any other. `__lazy_selection__` and the `__index` prefix
  stay reserved and are refused when the frame goes lazy.
- **Query scope.** The conversion and strict-mode ledgers are a context
  variable, not a process-wide list: a query records to the ledgers open
  in its own thread. Every pool of the engine is a
  `pandas.lazy.threads.LazyPool`, which runs each task in a copy of the
  submitting thread's context (hand-started threads use `in_context`), so
  a worker reports to the query it works for. A test fails if a bare
  `ThreadPoolExecutor` appears in `pandas/lazy`.
