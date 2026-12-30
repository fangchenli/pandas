# Documents

New here? Read [PROPOSAL.md](PROPOSAL.md) for what lazy pandas is and could become, run
`python lazy_dev/docs/examples.py`, then read [ARCHITECTURE.md](ARCHITECTURE.md) beside the
code.

## Use

| Document | |
|---|---|
| [PROPOSAL.md](PROPOSAL.md) | why, what works, how fast, what differs from eager pandas |
| [examples.py](examples.py) | a tour that runs |
| [EAGER_DIFFERENCES.md](EAGER_DIFFERENCES.md) | every type, value or error that differs from eager pandas on purpose |
| [SQL.md](SQL.md) | queries in SQL: what is supported and how it is translated |
| [SQL_EXPORT.md](SQL_EXPORT.md) | a lazy query, or eager code, written as SQL for a database |
| [EAGER_CAPTURE.md](EAGER_CAPTURE.md) | ordinary pandas code run by the engine, unchanged |
| [ROADMAP.md](ROADMAP.md) | what is missing |

## How it works

| Document | |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | the parts and how a query goes through them |
| [PLANNING.md](PLANNING.md) | logical and physical plans |
| [OPTIMIZER.md](OPTIMIZER.md) | every pass, their order, and when a rewrite is not safe |
| [ENGINE_DESIGN.md](ENGINE_DESIGN.md) | pipelines, morsels, threads, vector kernels, row order |
| [LARGER_THAN_MEMORY.md](LARGER_THAN_MEMORY.md) | files, the memory budget, spilling |
| [STORAGE_DECIDES.md](STORAGE_DECIDES.md) | why a column keeps its storage, and where values cross between NumPy and Arrow |
| [KERNELS.md](KERNELS.md) | which kernel does what, and how fast |
| [TYPE_SYSTEM.md](TYPE_SYSTEM.md) | how a plan knows the types of its result |
| [PHYSICAL_DEFAULT.md](PHYSICAL_DEFAULT.md) | what the engine hands to eager pandas |
| [DISTRIBUTED.md](DISTRIBUTED.md) | one query on several workers |

## Measurements and background

| Document | |
|---|---|
| [../benchmarks/README.md](../benchmarks/README.md) | the benchmarks and their results |
| [log/LARGER_THAN_MEMORY.md](log/LARGER_THAN_MEMORY.md) | what each change to reading and spilling measured |
| [COMPETITIVE_RESEARCH.md](COMPETITIVE_RESEARCH.md) | earlier attempts at a faster pandas, and what became of them (June 2026) |
| [ARROW_GAPS.md](ARROW_GAPS.md), [upstream/](upstream/README.md) | problems found in Arrow, pandas and other libraries, with reproducers |

## The code

```
pandas/lazy/
    frame.py, expr.py, scan.py    what a user calls: LazyDataFrame, col, scan
    plan.py, ir.py, types.py      logical plans, expressions, types
    optimize/                     rewrites of the plan
    planning/                     from the plan to operators
    engine/                       pipelines; morsel/ has the join chains
    physical/                     operators: scan/, groupby/, join/, sort/, distinct/
    backends/                     kernels: numpy/, arrow/
    eval_plan.py, eval.py         the reference: eager pandas, step by step
    sql_frontend/, sql_writer/    SQL in, SQL out
    capture/                      eager code as lazy plans
    distributed/                  stages for several workers
pandas/_libs/lazy_*.pyx, simd/    kernels in Cython and C++
pandas/tests/lazy/                tests
```

## Removed notes

Notes of finished experiments were removed on December 22 and 29, 2026. Other documents may
still name them.

`git show cc5ef4b4e3:lazy_dev/docs/<NAME>.md` shows ADOPTION, BENCHMARK_SUITES,
BUFFER_JOIN_AGG_PROBE, DIFFERENTIAL_PROBE, ENGINE_DIFFERENTIATION, ENGINE_GAP_REFRAMING,
EXECUTION_RESEARCH_SURVEY, JOIN_KERNEL_REBUILD_PROBE, MATERIALIZATION_EXPERIMENT,
PARALLEL_GROUPBY_SCOPE, PERF_CEILING, PREDICATE_TRANSFER_PROBE, PROBE_CHARTER, Q18_DECOMP,
QGAP_DECOMP, STRING_HASH_AGGREGATE_KERNEL and SUBSTRAIT_ROUNDTRIP. The scripts that went
with them were in `lazy_dev/benchmarks` of the same commit.

`git show 56a44beb36:lazy_dev/docs/<NAME>.md` shows STRATEGY_ROADMAP_2026-10,
REVISIT_2026-10, ENGINE_GONOGO_MEMO, PERF_CAMPAIGN_SUMMARY, GPU_DEVICE_RESIDENT_PROBE,
JAX_CUSTOM_KERNEL_PROBE, JOIN_GAP_INVESTIGATION_LOG, JOIN_KERNEL_PROFILE,
JOIN_LEVERS_SCOPE, FUSION_GAP_DESIGN_SEED and STRING_STORAGE_SCOPING.
