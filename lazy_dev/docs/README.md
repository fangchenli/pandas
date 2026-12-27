# Lazy Pandas Documentation

Lazy pandas adds deferred, optimized query execution to pandas. Instead of
executing each operation eagerly, it builds a logical query plan that is
optimized and executed only when results are requested.

## Quick Start

```python
import pandas as pd
from pandas.lazy import col, scan

# From an existing DataFrame
df = pd.DataFrame({"a": [1, 2, 3], "s": ["x", "y", "z"]})
result = (
    df.lazy()  # enter lazy mode
    .filter(col("a") > 1)
    .select((col("a") * 2).alias("a2"), col("s").str.upper().alias("S"))
    .collect()  # execute, returns DataFrame
)

# From files (Parquet/CSV, with predicate + projection pushdown)
ldf = scan("data/*.parquet").filter(col("value") > 100).select("id", "value")
result = ldf.collect()

# From SQL (needs sqlglot)
from pandas.lazy import sql

result = sql("SELECT s, sum(a) AS total FROM t GROUP BY s", t=df).collect()

# As SQL, for a database that holds the same table
print(df.lazy().filter(col("a") > 1).to_query(t=df, dialect="postgres"))

# Inspect what will run
print(ldf.explain())  # logical plan (text | tree | json)
print(ldf.explain(physical=True))  # physical plan with pipeline boundaries
```

## Capabilities

Beyond `select`/`filter`/`with_columns`/`sort`/`limit`/`join`/`collect`, the
lazy frame supports: **manipulation verbs** `rename`, `drop`, `drop_nulls`,
`fill_null`, `cast`, `pipe`, `unpivot`/`melt`, and frame-level aggregations
(`sum`/`mean`/`min`/`max`/`std`/`var`/`median`/`count`); **group-by** via
`group_by().agg(...)` including arithmetic *over* aggregates
(`max(a) - min(b)`), composed `corr`, and grouped top-k via
`sort(...).group_by(...).head(k)`. Collection options include
`collect(order="relaxed")` and `collect(spill_config=...)` for out-of-core.

## Document Map

| Document | Contents |
|----------|----------|
| [PROPOSAL.md](PROPOSAL.md) | **Start here for a design review** — motivation, API tour, status, open questions for maintainers |
| [examples.py](examples.py) | Runnable end-to-end tour (`python lazy_dev/docs/examples.py`) |
| [ARCHITECTURE.md](ARCHITECTURE.md) | System design: expression IR, logical/physical plans, array-based execution, backends, joins, streaming, spilling |
| [PLANNING.md](PLANNING.md) | Logical plan construction and the physical planner: node mapping, materialization boundaries, operator fusion, plan-time vs run-time decisions |
| [ENGINE_DESIGN.md](ENGINE_DESIGN.md) | **The engine** (all milestones landed/gated, June 2026): morsel-driven pipeline architecture — principles, decision layer, parallel sinks, measured gates and the disproven-hypothesis trail |
| [STORAGE_DECIDES.md](STORAGE_DECIDES.md) | **Execution rule**: each column runs on the kernels of its storage, no NumPy↔Arrow casting; conversion ledger, eager fallbacks, per-operator behaviour |
| [EAGER_DIFFERENCES.md](EAGER_DIFFERENCES.md) | **Type rules**: every place lazy deliberately gives another type or error than eager pandas, and the eager quirks it still copies |
| [PHYSICAL_DEFAULT.md](PHYSICAL_DEFAULT.md) | What `collect()` runs by default (the physical engine) and what it still hands to eager pandas |
| [EAGER_CAPTURE.md](EAGER_CAPTURE.md) | Running ordinary eager pandas code through the lazy engine by tracing it |
| [SQL.md](SQL.md) | SQL queries on the lazy engine: what is supported, the rules for missing values, how it is translated |
| [SQL_EXPORT.md](SQL_EXPORT.md) | Writing a lazy query, or eager pandas code, as SQL for a database: `to_query`, missing values, row order, what is refused |
| [OPTIMIZER.md](OPTIMIZER.md) | Query optimizer: passes, ordering rationale, safety rules |
| [KERNELS.md](KERNELS.md) | Kernel reference: which operations run on which backend (Arrow/NumPy/Bottleneck) and how they perform |
| [ROADMAP.md](ROADMAP.md) | Known gaps, open questions, and future work |
| [DISTRIBUTED.md](DISTRIBUTED.md) | Cutting a query into stages for several workers and running them in one process |
| [COMPETITIVE_RESEARCH.md](COMPETITIVE_RESEARCH.md) | Researched answer to "can this compete with Polars/DuckDB?" — prior-art post-mortems, ranked directions |
| [ADOPTION.md](ADOPTION.md) | How the competitive directions map onto the prototype: pluggable engine backends, then transparent capture — phased plan |
| [../benchmarks/README.md](../benchmarks/README.md) | Benchmark suite: how to run, methodology, key findings |

## Module Layout

```
pandas/lazy/
├── __init__.py       # Public API: col, lit, scan, LazyDataFrame
├── expr.py           # Expr API (user-facing expression builder)
├── ir.py             # Expression IR nodes (FieldRef, Literal, Call, ...)
├── plan.py           # Logical plan nodes (Project, Filter, Join, ...)
├── types.py          # LazyDtype / Schema (dual NumPy+Arrow dtype tracking)
├── frame.py          # LazyDataFrame: collect(), explain(), plan caching
├── eval.py           # Pandas-based evaluator (the reference the engine
│                     # is tested against: collect(use_physical_planner=False))
├── scan.py           # Lazy file scanning (Parquet, CSV)
├── planning/         # Physical planner: a plan's operators, their fusion, the run
├── physical/         # Physical operators (base, project_filter, reshape, fused, ...)
│   ├── scan/         # Reading frames, Parquet and CSV files
│   ├── groupby/      # Group-bys: the operator and its ways, one per module
│   ├── join/         # Joins of two tables and chains of joins, likewise
│   ├── sort/         # Sorts and top-k
│   └── distinct/     # Distinct rows
├── cost.py           # Engine cost model: decision constants + provenance
├── engine/           # Pipeline engine: graph compiler, runner,
│                     # decision layer, morsel parallelism (ENGINE_DESIGN.md)
├── optimize/         # Query optimizer (passes, engine selection, config)
├── backends/         # Kernel registry, router, Arrow/NumPy kernels,
│                     # memory pools, NumExpr fusion, spilling
├── benchmarks/       # Standalone benchmark suite
└── docs/             # This documentation
```

## Removed notes

Notes of finished experiments, memos and earlier strategy rounds were removed
on 2026-12-22. Other documents may still name them; read one with
`git show 56a44beb36:lazy_dev/docs/<NAME>.md`:
STRATEGY_ROADMAP_2026-10, REVISIT_2026-10, ENGINE_GONOGO_MEMO,
PERF_CAMPAIGN_SUMMARY, GPU_DEVICE_RESIDENT_PROBE, JAX_CUSTOM_KERNEL_PROBE,
JOIN_GAP_INVESTIGATION_LOG, JOIN_KERNEL_PROFILE, JOIN_LEVERS_SCOPE,
FUSION_GAP_DESIGN_SEED, STRING_STORAGE_SCOPING.
