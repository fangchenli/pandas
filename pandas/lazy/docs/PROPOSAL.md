# Lazy Execution for pandas — Design Proposal

| | |
|---|---|
| **Status** | Experimental prototype, seeking maintainer feedback |
| **Branch** | [`fangchenli/pandas@lazy-pandas`](https://github.com/fangchenli/pandas/tree/lazy-pandas) |
| **Author** | Fangchen Li |
| **Discussion** | (not yet opened — this document is the starting point) |

## Abstract

This branch prototypes an opt-in lazy execution mode for pandas: queries are
built as logical plans, optimized (predicate pushdown, projection pruning,
filter fusion, TopK, …), and executed through either pandas itself or an
array-native physical engine with Arrow/NumPy kernels, streaming, and
spill-to-disk. It is a pure addition — no existing pandas behavior changes —
with a single integration point (`DataFrame.lazy()`) and everything else
isolated under a new `pandas.lazy` module.

The prototype is complete enough to evaluate the design: ~30k lines of
implementation, ~1,650 tests (including an eager↔physical equivalence
suite), and an honest benchmark story — 2–10x wins over eager pandas on
pipelines, ahead of Polars in three categories (string transforms 2.1×,
aggregation 1.2×, glob scans 1.6×) and within 0.2–0.9x elsewhere, with
the remaining gaps measured and attributed
(see [Status](#status-and-performance)).

pandas 3.0 already introduced deferred column expressions (`pd.col`,
returning `pandas.api.typing.Expression`); this project supplies the
optimizing, out-of-core **execution layer** those expressions imply —
continuing pandas's own trajectory rather than competing beside it.

**This document is a request for direction, not a merge request.** See
[Positioning and open questions](#positioning-and-open-questions) — in
particular the positioning question, which the author considers the real
one, and the [relationship to `pd.col`](#3-relationship-to-pdcol-pandas-30).

## Motivation

A growing share of the "pandas is slow / pandas can't handle my data" exodus
to Polars and DuckDB is not about per-operation speed — pandas' Cython and
Arrow paths are competitive — but about what eager evaluation structurally
cannot do:

1. **No query optimization.** `df[df.a > 0][["a"]]` materializes the full
   filtered frame before dropping columns. Users hand-optimize operation
   order; a planner should do it.
2. **No multi-step fusion.** Each operation allocates an intermediate result.
   Chained filters, filter→compute→filter pipelines, and `sort().head(n)`
   all do redundant work.
3. **No deferred I/O.** `read_parquet` reads everything before the first
   filter runs. Predicate/projection pushdown into file scans requires
   knowing the query before reading.
4. **No out-of-core story.** Larger-than-memory workloads leave the library
   entirely (Dask, DuckDB, Polars streaming).

pandas already has the substrate these engines are built on — Arrow-backed
columns, nullable dtypes, Copy-on-Write, a mature type system. What is
missing is the layer between the API and execution: a logical plan. This
prototype builds that layer to answer, with working code and measured
numbers, whether it belongs in pandas.

### Why not "just use Polars"?

Users with existing pandas codebases, the pandas API muscle memory, and the
pandas ecosystem (sklearn, statsmodels, matplotlib, …) pay a real migration
cost. An opt-in lazy mode lets them keep pandas interoperability and adopt
deferred execution only where it pays — one pipeline at a time, with
`collect()` returning an ordinary `DataFrame`.

A caveat this document should not gloss over: the prototype keeps pandas
*values and interoperability*, not full pandas semantics — several defaults
deliberately follow Polars/Arrow conventions instead (see
[Semantics](#semantics-what-is-kept-and-what-deviates)). How far "pandas
semantics" should be a hard requirement is part of the positioning question.

## Goals and non-goals

**Goals**

- Opt-in, zero impact on eager pandas (additive API only)
- Value-compatible results with eager pandas (including NaN-as-missing
  semantics), enforced by an equivalence test suite — see
  [Semantics](#semantics-what-is-kept-and-what-deviates)
- Real optimizer wins: pushdown, pruning, fusion, TopK, early termination
- Out-of-core capability: streaming batches + disk spill
- Lazy file scans (Parquet, CSV) with predicate/projection pushdown

**Non-goals (for this prototype)**

- Distributed execution
- Replacing eager pandas or changing any default
- API stability — naming and shape are exactly what this review is for

## Proposed API

Two entry points produce a `LazyDataFrame`:

```python
import pandas as pd
from pandas.lazy import col, lit, when, scan

ldf = df.lazy()                  # from an in-memory DataFrame
ldf = scan("events/*.parquet")     # from files, reads nothing yet
```

Queries chain Polars-style verbs over an expression API:

```python
result = (
    scan("events/*.parquet")
    .filter((col("status") == "ok") & (col("value") > 100))
    .with_columns((col("value") * 0.01).alias("value_pct"))
    .group_by("region")
    .agg(col("value_pct").sum().alias("total"), col("value").count().alias("n"))
    .sort("total", descending=True)
    .head(10)
    .collect()                     # returns an ordinary pd.DataFrame
)
```

Public surface: `LazyDataFrame`, `col`, `lit`, `when`, `coalesce`, `scan`,
`concat`; verbs `select / filter / with_columns / group_by / agg / join /
sort / head / tail / limit / distinct / set_index / reset_index /
with_row_index`; plus `explain()` and `collect()`.

`collect()` exposes the execution knobs:

```python
ldf.collect()                                  # eager pandas evaluation
ldf.collect(use_physical_planner=True)         # array-native engine
ldf.collect(streaming=True, batch_size=65536)  # iterator of batches
ldf.collect(spill_config=SpillConfig(...))     # out-of-core
ldf.collect(preserve_index=True)               # keep source index labels
ldf.collect(optimize=False)                    # debugging reference path
```

`explain()` shows the plan before paying for it:

```python
print(ldf.explain())                # optimized logical plan (text|tree|json)
print(ldf.explain(physical=True))   # physical plan, marks [BREAKER] nodes
```

## Design overview

```
Expr API → Logical Plan → Optimizer (11 passes) → Physical Planner → Execution
                                                        │
                                  ┌─────────────────────┤
                                  ▼                     ▼
                          pandas evaluator      array-native engine
                          (default, fallback)   (ArrayDict, Arrow/NumPy
                                                 kernels, streaming, spill)
```

Two execution paths share one plan: a pandas-based evaluator (always
available, used as the fallback when a kernel is missing) and a physical
engine that operates on raw arrays with per-operation backend routing
(string/null ops → Arrow; numeric ops follow data; thresholds decide
crossovers). The two engines are held to identical results by an
equivalence suite, including NaN-as-missing aggregation semantics.

The deeper documents, in reading order for a design review:

1. [ARCHITECTURE.md](ARCHITECTURE.md) — plan/IR/type system, array
   execution, joins (grace hash + sort-merge fallback), streaming, spilling
2. [PLANNING.md](PLANNING.md) — logical plan construction and the physical
   planner: node mapping, materialization boundaries, operator fusion,
   plan-time vs run-time decisions
3. [OPTIMIZER.md](OPTIMIZER.md) — the 11 passes, ordering rationale, and the
   safety rules (lineage tracking, dependency DAGs, required-columns)
4. [KERNELS.md](KERNELS.md) — which op runs on which backend, with
   performance notes
5. [THRESHOLDS.md](THRESHOLDS.md) — the cost-model knobs
   (`pd.set_option("compute.lazy.*")`), calibration, adaptive tuning
6. [ROADMAP.md](ROADMAP.md) — known gaps and what we'd build next

A runnable tour lives in [`examples.py`](examples.py) (stdlib + pandas +
pyarrow only):

```bash
python pandas/lazy/docs/examples.py
```

## Compatibility and dependencies

- **No behavior changes** to eager pandas. The only touch outside
  `pandas/lazy/` is the added `DataFrame.lazy()` method, pandas option
  registration (`compute.lazy.*`), and build config.
- **pyarrow is not required to import** `pandas.lazy` — all pyarrow imports
  are deferred. The NumPy backend covers arithmetic, comparisons, groupby,
  joins, rolling/fill (Bottleneck-accelerated when present). Arrow is
  required for Parquet scans and is strongly preferred for string/null ops.
- Nullable dtypes with `pd.NA` semantics throughout; physical-engine output
  prefers Arrow-backed dtypes (near zero-copy). Making output dtypes fully
  consistent across operators is a known gap (see
  [Semantics](#semantics-what-is-kept-and-what-deviates)).

## Status and performance

What works today (each backed by tests):

| Area | State |
|---|---|
| Logical plan + optimizer | 11 passes, iterated to fixpoint, plan caching, `explain()` in 3 formats |
| Physical engine | Filter/Project/Aggregate/Sort/TopK/Distinct/Join/Limit/Concat, operator fusion, parallel expressions & join sides |
| Joins | Hash join w/ build-side selection, semi/anti, grace hash (spill), sort-merge fallback on pathological skew |
| Streaming | Batch iterator, early termination for `head()`, pipeline-breaker marking |
| Out-of-core | `SpillConfig` — Arrow IPC spill files, external sort, grace hash join |
| File scans | Parquet (predicate incl. row-group stats + projection pushdown), CSV; glob + fsspec URLs |
| Index contract | Default RangeIndex / `preserve_index=True`, identical between engines |
| Tests | ~1,650 in `pandas/tests/lazy`, incl. eager↔physical equivalence suite (12 query shapes × index modes) and NaN-semantics regression coverage |

Honest numbers (Apple Silicon; details in
[`../benchmarks/`](../benchmarks/README.md)):

- **vs eager pandas**: chained filters 1.5–2×, filter+`head(N)` 2–10×
  (10×+ on multi-file globs), Arrow string pipelines 2–10×, parallel sorts
  1.2–2× on numeric data, plus streaming/spill enabling workloads eager
  pandas cannot run. `head()` on in-memory data is ~200 µs at any size
  (trivial-plan fast path). Small single operations still favor eager
  (planning overhead) — lazy is for pipelines.
- **vs Polars** (June 2026, physical engine, mixed-dtype data; measured
  after a methodology fix — pre-June reports had measured the eager path):
  **wins three categories**: strings (2.07× avg — `str.lower` 4.38×,
  `contains` 1.71×), aggregation (1.17× avg — multi-agg 3.47×,
  string-key groupby-sum 1.02× at 10M via the dictionary-encoding
  cache, warm from the second query), and glob `head()` (1.55×).
  Parquet scans average 0.86×; elsewhere 0.2–0.6×: join→groupby
  composite 0.58×, sort 0.39–0.47×, joins (order-preserving — the
  documented price of eager `pd.merge` row-order semantics) 0.22×,
  filter+project 0.23×. In-memory `head()` remains Polars' best case
  (µs vs our ~300 µs of plan construction).
  - **Update (the figures above are the older custom microbenchmark; the
    authoritative cross-engine standing is now the H2O db-benchmark,
    `../benchmarks/H2O_BENCHMARK.md`):** all 10 H2O group-by and all 5 join
    queries run; lazy pandas beats Polars on **6 of 10 group-by** queries
    (string-key sums up to ~7×, `corr` ~3×, agg-arithmetic ~2×). The
    "joins 0.22×" figure is superseded — joins now route to `pd.merge` and
    int-key joins are ~parity; string-key/left joins remain the genuine loss.

These numbers are the product of two distinct development phases, both
fully documented:

1. **The conversion fix cycle** (joins 0.06×→0.31×, aggregation
   0.07×→0.53×, strings 0.27×→1.1×): the kernels were never the
   bottleneck — the data movement between them was. Every gain came
   from eliminating conversions or routing mistakes on columns no
   operation touched.
2. **The designed engine** ([ENGINE_DESIGN.md](ENGINE_DESIGN.md), six
   milestones, each gated on the full suite and benchmark baselines):
   plans compile to explicit pipeline graphs; a decision layer owns
   backend/algorithm routing visible in `explain()`; parallelism is
   measurement-gated — morsel threads only where kernels are
   compute-bound (string ops: hence the `contains` flip to a win),
   k-way merge sorts (3.6× on the kernel), and order-free joins routed
   to acero's parallel hash join when the plan proves row order
   unobservable. Three of six milestones were *rewritten by
   measurement before code* — the design doc records the disproven
   hypotheses alongside the wins.

The strategy that emerged, stated plainly for reviewers:
**route work to internally-parallel C++ kernels (Arrow, pandas' own
Cython) via plan-time decisions; reserve Python-side threading for
compute-bound kernels where it measurably wins**. pandas-as-substrate
is a performance strategy, not just a compatibility one.

The prototype's claim is not "faster than Polars across the board" — it is
that the architecture is sound, results are value-compatible with eager
pandas, the optimizer wins are real, and the remaining gaps are measured
with named causes rather than open-ended.

## Semantics: what is kept and what deviates

"Keeps pandas semantics" would overstate the current prototype. The honest
breakdown, verified empirically:

**Kept**: values (including NaN-as-missing skipna/dropna semantics in
aggregations), NA presence, column order and naming (including pandas'
`_x`/`_y` join suffixes), `collect()` returning an ordinary `DataFrame`
that the whole ecosystem accepts.

**Deliberately Polars/Arrow-style instead of pandas-style:**

| Behavior | Eager pandas | Lazy default |
|---|---|---|
| Index after ops | label-preserving | positional `RangeIndex` (`preserve_index=True` opts back in) |
| GroupBy result | keys as sorted index | keys as columns, first-appearance order |
| Nulls from `lag`/window ops | `NaN` + float64 upcast | `pd.NA` + nullable dtype (no upcast) |
| Output dtypes (physical engine) | NumPy dtypes | may be Arrow-backed |

**Known gaps / divergences (bugs, not choices):**

- Physical-engine output dtypes are not stable across operators and data
  sizes (NumPy-backed for some paths, Arrow-backed for others).
- Duplicate column labels are unsupported and fail with an unhelpful error.
- The optimizer can change observable results for position-dependent
  expressions (`with_row_index` before a pushed-down filter).
- No UDFs (`apply`/`map`) — only the implemented expression vocabulary.

Whether the deliberate deviations are features (modern defaults) or bugs
(breaking the "no migration" promise of position (a)) is part of the
positioning question — if "pandas semantics" is the differentiator, the
defaults above arguably have it backwards.

## Code size and maintenance

| Component | Lines |
|---|---|
| `pandas/lazy/` implementation | ~30k |
| `pandas/tests/lazy/` | ~19k |
| `pandas/lazy/benchmarks/` (not shipped) | ~13k |

All isolated under `pandas/lazy/`; benchmarks and these docs are excluded
from wheels. Note that the layers (IR, logical plan, optimizer, physical
engine) were designed as one system and do not split into independently
useful PRs — how something this size could land is itself one of the open
questions below.

## How to try it

```bash
git clone https://github.com/fangchenli/pandas.git --branch lazy-pandas
cd pandas
# standard pandas dev setup:
mamba env create --file environment.yml && mamba activate pandas-dev
python -m pip install -ve . --no-build-isolation -Ceditable-verbose=true

python pandas/lazy/docs/examples.py        # runnable tour
python -m pytest pandas/tests/lazy -q      # ~1,500 tests, ~2s
```

## Positioning and open questions

### 1. What is lazy pandas *for*? — the real question

An honest self-assessment first: judged as a Polars competitor, the current
prototype is "Polars, but worse" — a similar API over a slower engine (see
[Status](#status-and-performance)). That framing would not justify the
maintenance cost, so the positioning question has to be answered before any
technical one. The candidate positions, with very different bars:

- **(a) A native optimization layer for pandas users.** The comparison
  target is *eager pandas*, not Polars: existing pandas users get pushdown,
  fusion, streaming, and out-of-core for their pipelines while keeping
  pandas values, objects, and the ecosystem, with no migration. The
  prototype clears the performance bar in several categories, but note
  that this position makes *pandas semantics* the differentiator — and the
  current defaults deviate from them (see
  [Semantics](#semantics-what-is-kept-and-what-deviates)); committing to
  (a) likely means flipping those defaults back toward pandas.
- **(b) A genuine competitor to Polars/DuckDB for data pipelines.** This
  requires a real breakthrough, not parity-chasing — something engines that
  require a rewrite structurally cannot offer. A research pass over prior
  art ([COMPETITIVE_RESEARCH.md](COMPETITIVE_RESEARCH.md)) identifies the
  core candidate: **transparent lazy capture of existing eager pandas
  code** (validated piecewise by cudf.pandas, LaFP, Dias, Modin) — the
  incumbent-API moat Polars/DuckDB structurally cannot take. How the
  execution gap underneath gets closed is contested: the research favors
  pluggable engine backends via IR (engine kernels are commoditizing per
  the composable-data-systems thesis), but delegating execution to
  competing projects is itself a strategic question — see
  [ADOPTION.md](ADOPTION.md). Absent committing to capture, (b) is not
  worth pursuing.
- **(c) Incubation outside the main tree** (a `pandas-lazy` package or
  long-lived experimental branch) until (a)-vs-(b) is settled by usage.

The author's current read: (a) is defensible today; (b) should be treated
as a research question to answer deliberately — not an assumption; the
in-tree vs (c) choice is process, not design. Maintainer views on this
framing are the most valuable feedback this document can get.

### 2. Entry point and API shape

The entry point was originally `df.select()`, which drew significant
pushback (it reads as relational "select columns" while actually switching
evaluation modes and return type) and later collided outright with the
eager `DataFrame.select` that pandas added (GH#66785). It is now
`df.lazy()` (2026-12-18). Alternatives that were weighed:

- `df.lazy()` — Polars precedent, unambiguous about what it does (chosen)
- top-level constructors only — `pd.lazy.from_dataframe(df)`,
  `pd.lazy.scan(...)`
- `scan()` as the *only* entry point — arguably honest, since lazy
  execution pays off on I/O-rooted pipelines

The expression API itself (`col`/`lit`/`when` + chained verbs) has been
less controversial — and pandas 3.0 has since settled part of it: see the
next section.

### 3. Relationship to `pd.col` (pandas 3.0)

pandas 3.0 introduced **deferred column expressions** into core: `pd.col`
returns a `pandas.api.typing.Expression`, usable anywhere a
`lambda df: df[...]` is accepted (`assign`, `loc`, `mask`). This matters
for two reasons.

**It validates the direction.** The largest open risk over this prototype
was whether pandas would accept deferred execution at all; core has now
shipped the user-facing primitive and exposed it as public API. This work
is no longer proposing a new concept — it supplies the **optimizing,
out-of-core execution layer** that the deferred-expression primitive
implies but core deliberately left out.

**The representations differ, and that is the design conversation.** Core's
`Expression` is *closure-based*: each operation wraps a
`Callable[[DataFrame], Any]`, evaluated by running it against one
DataFrame. It is intentionally opaque — there is no plan to optimize, no
cross-operation view, no laziness or spill. Lazy pandas' `Expr` is
*structured IR* that the optimizer rewrites and the planner compiles. The
surface syntax is nearly identical (`col("x") > 5`); the substance is a
lambda you can only run vs. an AST you can analyze.

Convergence — not two parallel `col`s — is the goal. Options span core
growing an inspectable expression form, the lazy layer recognizing and
translating core `Expression`s, or a shared IR underneath both. This is a
collaboration surface with maintainers, and it reframes the entry-point
question above: the natural framing is *the engine behind pandas's own
expression API*, which is more pandas-native (and less "Polars in pandas")
than any bespoke entry point. Whether the lazy layer should ship its own
`col` at all, given `pd.col` exists, is itself an open question for the
PDEP.

### 4. Namespace and process — positions, not questions

- **Namespace**: `pandas.lazy`, not `pandas.api.lazy`.
- **Process**: if this moves forward in any form, it will be a PDEP. This
  document is the pre-PDEP draft, circulated with the working prototype
  because concrete code makes a better discussion anchor than an abstract
  proposal.

### 5. How could something this size land?

Merging piece-by-piece is not realistic: the IR, logical plan, optimizer,
and physical engine were designed together, and the early pieces are not
independently useful (a plan/IR layer with no engine helps nobody).
Realistic options:

- one large, explicitly **experimental** merge — module marked unstable,
  API exempt from the deprecation policy until graduation
- incubate out-of-tree (`pandas-lazy`) with pandas reserving the namespace,
  absorbing it only after the positioning question is settled
- keep it a fork/branch as a design probe, harvesting individual ideas
  (e.g. kernel dispatch, threshold calibration) into pandas piecemeal

Feedback is welcome directly to the author; a discussion thread will be
linked from the header once opened.
