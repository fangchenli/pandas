# Physical Engine Design: Morsel-Driven Pipelines

**Status**: approved direction (June 2026). This is the comprehensive
design for the physical engine — the answer to "what would it take to
actually compete with Polars" — replacing the grown-not-designed current
execution layer described in [PLANNING.md](PLANNING.md). Migration is
**evolutionary**: every milestone keeps the full test suite, equivalence
suite, and benchmark gates green.

## Why a designed engine, not more fixes

The June fix cycle moved every benchmark category by 2–14x (joins
0.06x→0.31x of Polars, aggregation 0.07x→0.53x, strings 0.27x→1.1x,
filter+select 0.03x→0.39x). Every one of those fixes removed the same
class of defect: **data movement or routing decisions made nowhere in
particular** — a conversion at output assembly, an `np.asarray` at join
input, a backend chosen from the first input column, a mask applied
before a projection. These defects existed *because* the engine has no
designed execution model:

- backend decisions are split across the logical optimizer
  (`EngineSelection`, since removed), runtime thresholds, and per-operator ad-hoc checks
- conversions happen as side effects, not as planned operations
- fusion is a post-pass optimization instead of the execution model
- parallelism is five unrelated thread pools (expressions, join sides,
  sort chunks, gathers, concat inputs)
- operators own their memory behavior individually; spill integration is
  bolted onto each breaker

Reactive fixing took the engine from embarrassing to competitive. It
cannot take it to parity: the remaining gap is not in any one operator
but in the *structure* — per-operator materialization, unplanned
conversions, and parallelism that exists only inside individual kernels.

## Design principles (each backed by a measured result)

- **P1 — Thick kernels, thin orchestration.** Python orchestrates
  morsel-sized units; every tight loop lives in C++ (Arrow) or Cython
  (pandas internals). *Evidence*: the join rewrite reusing pandas' own
  `get_join_indexers` beat our pure-NumPy join 6x while inheriting eager
  semantics for free.
- **P2 — Conversions are plan operations, never side effects.** A column
  changes backend only where the plan says so, costed and visible in
  `explain()`. *Evidence*: all six June fixes were unplanned conversions.
- **P3 — One decision layer.** Physical planning owns every backend,
  algorithm, and parallelism choice; runtime adapts only within planned
  bounds (the join skew→sort-merge fallback is the model). *Evidence*:
  the groupby routing bug lived in the gap between three decision sites.
- **P4 — The pipeline is the unit of execution and parallelism.** Not
  the operator. Today's `FusedPipeline` becomes the execution model
  itself, not an optimization that sometimes applies.
- **P5 — Semantics by construction.** Where pandas defines the
  semantics (joins, groupby key handling, stable sorts, NaN-as-missing),
  reuse pandas' machinery or mirror it exactly; the equivalence suite is
  the contract.
- **P6 — Measured evolution.** Each milestone lands with the 1,530-test
  suite green, equivalence holding, and a stated benchmark target
  checked against the baseline workflow.

## Architecture

### Plan compilation: logical plan → pipeline graph

The physical planner stops producing an operator tree that executes
itself and starts producing a **pipeline graph**:

```
Logical (optimized)              Pipeline graph
-------------------              -----------------------------------
Sort                             P2: source=P1.sink → [ ] → SortSink
 └─ Filter                       P1: source=Scan  → [Filter, Project]
     └─ Project                       → feeds SortSink
         └─ Scan
```

- A **Pipeline** is: a *source* (morsel iterator), an ordered list of
  **streaming operators** (stateless batch transforms: filter masks,
  projections/expressions, limits), and a **sink**.
- **Breakers** (sort, aggregate, distinct, join build) become **sinks**:
  thread-safe accumulators with `consume(morsel)` and `finalize()`.
  A sink's `finalize()` output becomes the source of the next pipeline.
- The graph is explicit and explainable: `explain(physical=True)` shows
  pipelines, their operator chains, sink types, and planned conversions.

This generalizes what already exists: `FusedPipeline` is the prototype of
the streaming-operator chain; the streaming aggregation's partial-state
accumulation and the external sorter's run-merge are prototypes of
parallel sinks. The design promotes these from special cases to the
only execution path.

### The data unit: morsels

A **Morsel** is a contiguous row-slice of an ArrayDict plus metadata:
`(arrays, offset, length, seq)` where `seq` is a sequence number for
order-preserving merges. Default morsel size ~128K rows — in the
canonical range (Leis et al. recommend ~100K; DuckDB uses ~100K rows
and a 122,880-row ROW_GROUP_SIZE; the literature shows performance is
flat above ~10K, so the exact value is not load-bearing) — but
**exposed as a tunable** (`compute.lazy.morsel_size`), not hardcoded,
since the optimum is hardware-dependent and our per-morsel Python
overhead is higher than a native engine's (see GIL analysis).

**Column representation is declared per pipeline at plan time** (P2/P3):
each column carries its backend (`arrow` | `numpy`) as a physical plan
property. The planner inserts explicit `Convert` operators only where a
kernel requires the other backend, costed against the alternative of
running a less-preferred kernel. The June lesson is enforced
structurally: a column that no operator touches is *provably* never
converted, because conversion only exists as an operator.

### Execution: the scheduler

One process-wide worker pool (`min(cores, 8+)` threads — kernels release
the GIL, so threads suffice; see GIL analysis). *Status (Dec 2026): not
built. `run_morsel_parallel` starts fresh threads per call, and the
group-by, join and Arrow pools are separate; a shared pool with one
thread budget is phase 5 of the parallel-engine plan.*

**The scheduler is a passive data structure, not a dispatcher thread.**
This follows HyPer's explicit rejection of a dedicated dispatcher
("would need a core to run on or might preempt query evaluation threads
and could become a source of contention. Therefore, the dispatcher is
implemented as a lock-free data structure only; the dispatcher's code is
executed by the work-requesting query evaluation thread itself"). The
research flagged a central Python dispatcher as this design's single
biggest risk — per-morsel dispatch through one coordinator is exactly
the contention pattern the canonical engine avoided, and Python
magnifies it. Concretely:

1. Plan state is shared: per-pipeline morsel cursors (an atomic claim
   index over the input range) plus the dependency graph.
2. **Workers self-dispatch**: each worker claims the next morsel range
   directly from the pipeline's cursor (a single atomic/locked
   increment), runs the *entire* operator chain on it
   (filter→project→…), and pushes the result into the sink. No thread
   hands work to another thread.
3. Sinks accumulate thread-locally where possible (partial aggregates,
   sort runs, hash partitions) and merge in `finalize()`.
4. Ordered outputs (limits, stable requirements) merge by `seq`;
   unordered sinks (aggregation) skip the ordering cost.
5. Early termination: a satisfied limit flips the pipeline's cursor to
   exhausted; workers simply find no more morsels (generalizes today's
   streaming `head()` behavior).
6. **Backpressure**: in-flight morsels per pipeline are bounded by a
   semaphore so a fast source cannot queue unbounded sink input —
   Polars' new engine pairs morsel-driven scheduling with exactly such
   a flow-control layer rather than a textbook scheduler.

This replaces the five ad-hoc thread pools with one worker pool over a
passive claim structure, and makes parallelism a property of *every*
pipeline rather than of individual operators that happen to implement
it. **M3 must measure the per-claim cost explicitly** (target: claim +
result handoff < 10% of per-morsel kernel time at the default morsel
size).

### Breakers as parallel algorithms

Each sink is specified with its parallel form. **Two of these were superseded
by what actually shipped (see "Post-milestone work" below):** the Sort sink is
now a Cython thread-parallel LSD radix argsort/lexsort (not the k-way merge),
and the Join sink is `pd.merge` for in-memory equi-joins (the partitioned-build
/ `get_join_indexers` design was measured *slower* in M5). The table is the
original spec; the live forms are noted in the right column.

| Sink | Spec'd parallel form | Actual shipped form |
|---|---|---|
| Aggregate | per-worker partial aggregation (Arrow `group_by` per morsel or pandas Cython), **radix over-partitioned** → parallel per-partition merge | acero hash aggregate (`PhysicalHashAggregate._can_use_arrow_groupby` routes numeric/arrow-string keys); streaming partials for mergeable aggs |
| Sort | per-worker stable sorted runs → **k-way merge** | **Cython radix argsort/lexsort** (`lazy_radix`); k-way merge is the fallback |
| Join build | partition-by-hash into per-worker hash tables; stream-probe | **`pd.merge`** (in-memory equi-joins); Grace (size-triggered) out-of-core |
| Distinct | per-worker seen-sets on hashed keys → merge | unique-indices kernel |

Research-driven specifications for the two hardest sinks:

- **Aggregate — over-partition** (DuckDB's production guidance): each
  worker keeps one internally radix-partitioned table with *more
  partitions than threads* (e.g. 32), so the phase-2 merge parallelizes
  per partition with zero synchronization (identical hashes land in one
  partition) and partitions spill independently under memory pressure.
  Documented weakness of thread-local partials (Xue & Marcus 2025):
  inverse scaling past ~32 threads at high cardinality, with
  O(threads × distinct keys) memory. Our pool is ≤16 threads so the
  scaling cliff is distant, but the memory term is real — the sink
  monitors partial-table cardinality and at high cardinality switches
  to merging more eagerly per partition (and, as a possible later
  refinement, a shared atomic-update table, which the 2025 results show
  matches or beats partitioning for high-cardinality/low-skew loads).
- **Sort — k-way Merge Path, not cascading two-way merges** (DuckDB's
  2025 sort redesign): generate thread-local sorted runs in the sink,
  then compute where the k runs intersect for evenly-sized output
  chunks (searchsorted gives the intersections — our existing
  segment merge in `_parallel_argsort` generalizes) so threads merge disjoint output
  ranges with no synchronization. DuckDB measured ~6.5x at 8 threads
  for k-way vs ~3.5x for the cascading pairwise merge that
  `_parallel_argsort` currently uses — upgrading the merge shape is
  worth roughly as much as parallelizing in the first place.

Memory and spill attach at the sink level (P3): each sink gets a budget
from the spill manager; exceeding it spills partials/runs/partitions
using the existing Arrow IPC infrastructure. Runtime adaptation
(skew→sort-merge) stays, scoped inside the join sink.

### The decision layer

> Superseded for backend choice (2026-11-28): storage decides. Operators no
> longer carry a planned backend, and the decision layer only annotates the
> group-by sink's storage (`groupby[arrow|numpy|mixed]`) for explain. See
> [STORAGE_DECIDES.md](STORAGE_DECIDES.md).

A single **physical optimization pass** replaces the current scatter
(the former logical `EngineSelection` pass + `compute.lazy.*` thresholds + per-operator
checks):

- **Inputs**: per-column storage backends (from `Schema`), row estimates
  (`estimate_row_count`, extended with a default-selectivity model for
  filters — the ROADMAP cardinality item is a prerequisite here), kernel
  preference tables (from `backends/router.py`).
- **Outputs**, stamped on the pipeline graph: per-column backend per
  pipeline, explicit Convert operators, sink algorithm choices,
  parallelism degree per pipeline (`max(1, est_rows / morsel_size)`
  capped at pool size), morsel size.
- The existing threshold catalog becomes the **cost model's constants**
  (and the calibration script tunes the cost model rather than scattered
  if-statements). `pd.set_option("compute.lazy.*")` keys keep working.

### What we deliberately do not build

- **Codegen/JIT** — we do not build our own; but see "Future backends"
  below: an XLA-backed kernel backend (JAX) would supply fused codegen
  without us writing a compiler.
- **Our own SIMD kernels** — commoditized; Arrow's are fine (P1).
- **Async I/O scheduling** — Parquet row-group reads are already
  parallel inside pyarrow; revisit only if scan profiles demand it.

### Future backends: the JAX door (kept open, not committed)

The architecture admits an XLA-backed numeric kernel backend with no
structural changes, and several design choices make it unusually cheap:

- The kernel registry is backend-pluggable (`register_kernel(op,
  "jax")`); the router already arbitrates backends per operation.
- **Per-column backends** (M2) contain JAX's hardest limitation — no
  string dtype — by routing numeric columns to JAX while strings stay
  Arrow, a decision the layer already makes per column.
- **Fixed-size morsels neutralize XLA's static-shape requirement**: one
  compilation serves every morsel of a pipeline (pad the tail morsel).
- **Pipelines are the lowering unit**: a streaming-operator chain of
  element-wise ops can compile into a single `jax.jit` kernel — fused
  codegen in one memory pass, which is exactly the lever against the
  measured memory-bandwidth ceiling (~3x) that per-op NumPy/Arrow
  kernels cannot beat.
- **Conversions-as-plan-ops** (P2) price the dlpack/device transfer at
  the boundary, so JAX is chosen only when a pipeline is compute-dense
  enough to pay it.

Scope if pursued: element-wise expression pipelines, reductions,
segment-based aggregations, windows — a kernel backend, never the
engine. Constraints to design around: no nullable types (NaN for
floats, explicit masks for nullable ints), float32 defaults and
accumulation-order differences (equivalence suite needs tolerance
policies for JAX-routed paths), strictly optional dependency. GPU
morsel offload is the speculative extension once the CPU backend
proves itself.

## GIL analysis — MEASURED (June 2026 spike)

The design's viability rested on one claim: **Python orchestration per
morsel·operator is small relative to kernel time, and kernels release
the GIL.** This was validated empirically *before* M3 with a spike
(`../benchmarks/spike_morsel_scaling.py`) that simulates the execution
model faithfully — workers self-dispatching morsel claims from a shared
counter, full filter→project→gather pipelines per 128K morsel — run on
both stock CPython 3.11 (GIL) and free-threaded 3.13t, on Apple Silicon
(4 performance + 4 efficiency cores):

| Workload | GIL 3.11 | Free-threaded 3.13t |
|---|---|---|
| Bandwidth-bound pipeline (filter→project→gather, 16M rows) | 2.85x @ 4t | 3.06x @ 4t |
| Compute-dense (argsort per morsel) | **5.47x @ 8t** | **5.55x @ 8t** |
| Orchestration overhead per morsel | 1µs | 1µs |

Three conclusions, each stronger than the design's original hedge:

1. **The GIL is not a limiting factor.** GIL-threaded scaling matches
   free-threaded scaling *exactly* in both regimes — NumPy/Arrow kernels
   release the GIL completely enough that the 1µs/morsel of serialized
   Python is invisible. The original 30–100µs orchestration budget was
   30–100x too pessimistic.
2. **The real ceilings are physics**: memory bandwidth caps streaming
   pipelines near ~3x on this machine, and core asymmetry caps compute
   near ~5.5x on 4P+4E — the same walls native engines hit. M3/M4
   targets are set against these measured ceilings, not against
   idealized linear scaling.
3. **Free-threaded Python is a compatibility hedge, not a dependency.**
   The architecture needs nothing from it today (and pyarrow's
   free-threaded support is still pending — the `py313-freethreading`
   env carries NumPy only). When the ecosystem lands, the same code
   benefits on Python-heavy edge paths with zero redesign; nothing in
   the design bets against the GIL existing.

M3 remains the integration gate — the spike validates the model with
synthetic pipelines; M3 validates it with the real engine, including the
per-claim overhead measurement (<10% of per-morsel kernel time).

## Research validation (June 2026)

A deep research pass (26 sources, 25 adversarially-verified claims; full
trail in the session record) checked every load-bearing choice against
the literature and the engines we benchmark:

| Design choice | Verdict | Source of truth |
|---|---|---|
| ~128K morsels | **Confirmed** — canonical range (Leis et al. ~100K, DuckDB ~100K/122,880); perf flat above ~10K; made tunable | Leis et al. 2014; DuckDB external aggregation |
| Pipelines-between-breakers, workers run whole chains per morsel | **Confirmed verbatim** against the founding paper | Leis et al. 2014 |
| Central scheduler | **Challenged — amended.** HyPer explicitly rejected a dispatcher thread (contention); dispatcher is a passive lock-free structure, workers self-dispatch. Design updated accordingly; M3 measures per-claim cost | Leis et al. 2014 §dispatcher |
| Thread-local partial-agg sinks | **Confirmed as mainstream** (HyPer/DuckDB/DataFusion all partition); amended with radix over-partitioning and a documented high-cardinality weakness + fallback | DuckDB aggregate-hashtable posts; Xue & Marcus 2025 |
| Sorted-run + k-way merge sort sink | **Confirmed**, sharpened: k-way Merge Path beats cascading pairwise ~6.5x vs ~3.5x at 8 threads | DuckDB 2025 sort redesign; Green et al. Merge Path |
| Morsel-driven for a *dataframe* engine | **Confirmed by the competitor**: Polars' new streaming engine is explicitly morsel-driven (citing the same paper), hybridized with async state machines and flow control — hence the backpressure semaphore added to the scheduler section | Polars engineering posts |

The research found no documented failure of the GIL-threads-over-native-
kernels model at our scale, but also no positive proof — M3 remains the
empirical gate, now with an explicit per-dispatch overhead measurement.

## Migration: evolutionary milestones

Every milestone: full suite green, equivalence suite green, benchmark
gates pass (`--update-baseline` after verified intentional improvements),
explain() output stays truthful.

| # | Milestone | Contents | Target (vs Polars, mixed data) |
|---|---|---|---|
| M1 ✅ | Pipeline compiler (**landed June 2026**) | `pandas/lazy/engine/`: Morsel/Pipeline/Sink/PipelineCompiler/PipelineExecutor; every `collect(use_physical_planner=True)` compiles to and executes through an explicit pipeline graph; nodes run their own `execute()` via the `PrecomputedInput` input adapter, so behavior is byte-identical; multi-input metadata isolation mirrors join/concat's per-side context clones; `explain(physical=True)` renders the graph | gates: 1,540 tests green, all 4 benchmark baselines pass unchanged |
| M2 ✅ | Decision layer (**complete June 2026**) | `engine/decisions.py` annotates the compiled graph: per-column backends per pipeline, explicit conversion points, sink decisions — all visible in `explain(physical=True)`. First migrated decision: groupby backend planned from the input schema (the June routing-bug site), runtime rule kept as fallback; A/B-verified identical. Parts 2-3: filter backend + join build-side migrated; acero join routing with order-freeness propagation; **thresholds absorbed into the cost model** (`pandas/lazy/cost.py` owns every engine decision constant with measured provenance; `compute.lazy.morsel_size` registered; option-backed catalog now in `pandas/lazy/cost.py`) | gates: 1,544 tests green, baselines unchanged; explain shows decisions |
| M3 ⏳ | Morsel parallelism (**part 1 landed June 2026; gate result mixed — honest read below**) | `engine/parallel.py`: in-memory sources partition into 128K morsels; workers self-dispatch via claim cursor; whole chains per morsel in cloned contexts; seq-ordered backend-normalizing merge; safety classifier (limits, aggregates, window/cumulative excluded). **Measured at 10M rows**: compute-dense chains (string + arithmetic) 1.35x; bare filter+select **0.89x** — per-morsel Python operator plumbing (expression re-evaluation, node rebinding) plus the output merge consume the bandwidth-bound gain that the synthetic spike (2.85x) didn't pay. Response per the gate contract: a compute-score gate applies parallelism only where it measurably wins (string/multi-op chains), simple chains stay on the unchanged sequential path. **Part 2 (compiled chain applier) landed — hypothesis disproven**: binding the nodes' arrays-level cores once per pipeline (instead of per-morsel rebinding) changed nothing (1.36x vs 1.35x; 0.87x vs 0.89x), and decomposition shows morselization (~0 ms), result concat (~0 ms), and rebinding were all innocent. **Part 3 (quiet-machine measurement) resolved both open questions**: numeric elementwise chains lose at EVERY scale (~0.5x, 2M-8M — a single thread saturates memory bandwidth, which also fully explains the bare-filter 0.87x residual), while string chains win at every scale (1.32-1.43x — compute-bound per byte). The earlier 'compute-dense 1.35x' was carried entirely by its string op, and the op-count score gate let a 1M numeric chain regress +99% before the kernel-class gate replaced it: parallelism now requires at least one compute-bound kernel (str_*, extensible as new classes are measured). The benchmark gate caught the regression — on its own baselines, as designed | suite 1,552 green; filter+select unchanged (41 ms); compute-dense 228→175 ms |
| M4 ⏳ | Parallel sinks (**sort part landed June 2026**) | k-way segment merge replaces the cascading pairwise merge in `_parallel_argsort`: pivot splits with stability-preserving tie handling (all pivot-equal values left of the boundary; run-order gathering makes local stable argsort honor global (run, position) tie order), parallel per-segment merge. 10M argsort 1449→399 ms (3.63x vs cascade era 1.8x); end-to-end sort @10M 1631→856 ms — inside Polars' own range; gates recorded -33% to -57% on every sort shape (multikey 10M 5208→2230 ms). Stability pinned on dup-heavy/NaN/all-equal/sorted/reversed inputs. **Aggregate part resolved by measurement, not machinery**: acero's hash aggregation is already internally multi-threaded — a Python partial-agg sink would fight it, not help it, so the canonical thread-local-partials design (written for engines that own their hash tables) deliberately does NOT apply here. The measured lever was **key representation**: acero aggregates dictionary keys at 13 ms vs 67 ms for raw large_string @10M (faster than Polars' 18 ms) — but Categorical columns were falling through to per-query object materialization (313 ms!). Fixed end-to-end: extract_array wraps Categorical zero-copy as pa.DictionaryArray, the schema maps CategoricalDtype to arrow storage so the decision layer routes groupby[arrow], output converts back to category dtype. **10M category-key groupby: 313 → 21 ms (15x)** — parity with Polars grouping string keys (18 ms); Polars on its own Categorical dtype runs ~9 ms, so the honest ratio against like-for-like is ~0.43x. Remaining known gap: acero's raw-string hashing (67 vs 18 ms) is a kernel-quality gap; cached dictionary encoding per source is the noted future lever | sort target ≥0.5x: **hit**; category-key aggregation: 15x recovered, ~0.43x vs Polars-categorical |
| M5 ✅ | Parallel join (**landed June 2026 — measurement rewrote the design**) | The spec'd partitioned-build/parallel-probe does NOT work in this engine: pandas' Cython hash join holds the GIL (threaded partition-pairs measured 461→535 ms going 2→8 threads vs 430 serial — first milestone that would genuinely need free-threading). The measured lever: **acero's internally-parallel hash join runs the same 10M×1M join in 160 ms vs 684 ms** — but with nondeterministic output order, while our join contract matches eager pd.merge order. Resolution: the decision layer routes to acero **only when the join feeds an order-insensitive sink** (groupby/sort/topk/distinct) with acero-safe keys (int/string, non-nullable — pandas matches NaN==NaN/None==None, acero doesn't) and no index observation; order-observable joins keep the indexer path. join→groupby @10M×1M: 1319→925 ms (1.43x), 0.42x→**0.60x of Polars** | join ≥0.6x: **hit** on order-free pipelines; direct-materialize joins keep eager-order semantics at 0.31x — a documented semantics price, not a gap |
| M6 ✅ | Scan-native morsels (**landed June 2026, as a regression fix**) | File-scan-sourced pipelines execute through the nodes' native `execute_batches` protocol — scan batches ARE the morsels, embedded limits terminate reads early. This restored streaming that M1's executor had silently broken (it materialized scans via `execute()` before applying limits: glob `head(1000)` read all 4 files — 2,788 ms vs 137 ms pre-M1; invisible to the small-file suite, caught by re-measuring the report queries). Now pinned by a monkeypatch regression test asserting `execute()` is never called for limit queries. glob head: 203 ms; filter.head: 58 ms. **Known remaining gap**: full-scan `select(3).filter` at ~104 ms vs Polars 7.7 — decode-speed/laziness difference, not over-reading; tracked, not hidden | streaming restored + pinned; full-scan decode gap documented |
| M6b ✅ | Whole-file Parquet read (December 2026) | A Parquet scan with no limit above it is read in one piece by Arrow's scanner on all cores and converted once (`PhysicalParquetScan.reads_whole` / `_read_whole`), then runs as a pipeline over an in-memory source does. Batches are kept where they pay: a limit drawing from the scan (`ExecutionContext.stop_early`, set by `PhysicalLimit`), a pushed limit, streaming `collect`, and files whose columns would decode to more than a quarter of the machine's memory (`_whole_read_budget`, estimated from the footers). Pinned by `test_scan_whole.py`: 160 query cases give the same frame both ways | ClickBench from Parquet 11,502 -> 7,129 ms |
| M6c ✅ | Aggregates from Parquet footers (December 2026) | A global `count`, or `min` / `max` of a signed integer or date column, directly over a Parquet scan with no predicate, limit or `dtype_backend` is planned as `PhysicalFooterAggregate` (`physical/scan/footer_agg.py`): row counts and row-group statistics come from the footers and the per-group extremes go through the ordinary global aggregate, so types and null rules are the engine's own. Missing statistics, or anything else in the query, run the plan as before. Pinned by `test_footer_aggregate.py` | ClickBench from Parquet q1 19 -> 3 ms, q7 119 -> 2 ms |

M1–M2 are structural (1–2 sessions each at this codebase's pace);
M3 is the go/no-go gate; M4–M6 are independent once M3 holds.

### Post-milestone work (continued June 2026)

The six milestones above are the historical engine build-out. Work continued
past them — see ROADMAP.md "Recently Landed" for the current list. The
headline additions, each measured and tested:

- **Sort kernels.** A Cython thread-parallel LSD radix argsort
  (`pandas/_libs/lazy_radix.pyx`) replaced the M4 k-way merge for numeric
  single-key sorts (~130 ms/10M float64, faster than Polars' `arg_sort`); a
  radix lexsort extends it to multi-key sorts, and factorized order-preserving
  codes bring string keys onto the same path (`sort(group[str], value1)`
  0.46→0.88x of Polars).
- **`collect(order="relaxed")`.** Opts out of eager row order so the M5 acero
  routing widens to terminal inner/left joins (10M×1M inner 298→142 ms, 2.1x;
  0.42→0.89x of Polars), with order-dependent intermediate ops still blocked.
- **Output dtype contract.** Schema-driven, returns eager-matching dtypes
  (no more `double[pyarrow]` leaking from acero); breaker outputs assemble
  copy-free.
- **Cardinality estimation** (`optimize/cardinality.py`). Predicate-aware
  selectivity from sampled NDV/min-max, Parquet footer metadata, and
  equi-depth histograms — flips join build sides correctly.
- **Free-threading validated.** On a 3.14t build the engine keeps the GIL
  off; the partitioned join scales 2.67x (but acero is still faster — the M5
  pivot stands). See `benchmarks/spike_freethreaded_join.py`.

### The morsel engine for join chains (December 2026)

The scheduler described under "Execution: the scheduler" now exists as
`pandas/lazy/engine/morsel/scheduler.py`, and join chains are the first
operator built on it (`jointree.py`, `project.py`,
`pandas/_libs/lazy_morsel.pyx`). What was built, and how it differs from
the sketch above:

- **A morsel is a selection, not a slice of copied columns.** The columns
  stay in place; a morsel is a row range plus a selection vector of the
  rows still alive. Filters and join probes refine the selection, and a
  probe adds one build-row vector per joined table. Nothing is gathered
  until an expression or the output needs a value. (The earlier
  morsel-parallel path gathered and concatenated every column per morsel
  and was 1.8x slower than whole-column execution.)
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

Measured on TPC-H SF-1 (4 cores): 3.6-3.9 threads busy inside a root
pipeline; JoinChain operators 1.9 -> 2.3 cores and 445 -> ~260 ms over the
22 queries; whole queries still a median of 1.9 cores, because query
building and planning, the inputs before a chain, lookup builds and the
operators after it are serial or run on their own pools. Next on this
scheduler: an ordered mode (root = left-most table) for chains whose order
is observed, filter-aggregate pipelines without joins, the remaining
aggregates as partial/final pairs, and one thread budget shared with the
Arrow and group-by pools. History and numbers:
`benchmarks/TPCH_ENGINES_SF1.md`.

### Vector kernels and one thread count (December 2026)

**Vector kernels.** Once the scans kept every thread busy, what a scan
does per row was the remaining lever. pandas already vendors xsimd for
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

**One thread count.** Parallel stages used to size themselves with
`min(8, os.cpu_count())` at some thirty sites and five pools. They now
ask `pandas.lazy.threads.thread_count()`: the `compute.lazy.threads`
option, else the CPUs the process may run on (its affinity mask), capped
at 8. The shared pools are rebuilt when the count changes
(`shared_pool`). Arrow keeps its own pool; `arrow_use_threads()` lets an
Arrow group-by or join use it only from the calling thread, never from
inside one of the engine's `lazy-*` workers, so the two pools do not
multiply. What is still not shared: the engine's pools are separate
objects of the same size, so two stages running at once (concurrent
input pipelines) can together exceed the count. A thread that runs one of
several inputs (`lazy-inputs`) works alone while the others run too, and
hands work to the pools while they are done or wait for a shared subplan
(`threads.runs_pipeline`): TPC-DS q23 475 to 399 ms.

Types: [TYPE_SYSTEM.md](TYPE_SYSTEM.md).

## Row order and query scope (correctness review, December 2026)

Rules the review of d4d784e turned into code; the tests are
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

## Relationship to existing documents

- [PLANNING.md](PLANNING.md) describes the **current** planner; it gains
  a banner pointing here and is updated as milestones land.
- [ARCHITECTURE.md](ARCHITECTURE.md) sections on parallelism, streaming,
  and spilling describe mechanisms this design absorbs into the
  scheduler/sink model.
- [ROADMAP.md](ROADMAP.md) items 3–6 (planning fast paths, sort, join,
  cardinality estimation) are subsumed by milestones M2–M5.
- [PROPOSAL.md](PROPOSAL.md) position (b): this document is the concrete
  engineering answer to "what would competing actually take."
