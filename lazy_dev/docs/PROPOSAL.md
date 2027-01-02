# Lazy execution for pandas: a design proposal

| | |
|---|---|
| **Status** | Working prototype, looking for feedback on the direction |
| **Branch** | [`fangchenli/pandas@lazy-pandas`](https://github.com/fangchenli/pandas/tree/lazy-pandas) |
| **Author** | Fangchen Li |

## In short

`df.lazy()` and `scan(path)` start a query that does not run until `collect()`. By then
the whole query is known, so it can be made cheaper before it runs: columns that nobody
reads are not loaded, filters move into the Parquet reader, several steps run in one pass
over the rows, on all cores, and data larger than memory goes through in batches.

```python
from pandas.lazy import col, scan

result = (
    scan("events/*.parquet")
    .filter((col("status") == "ok") & (col("value") > 100))
    .group_by("region")
    .agg(col("value").sum().alias("total"))
    .sort("total", descending=True)
    .collect()  # an ordinary DataFrame
)
```

The same engine runs three other ways of writing a query:

- **SQL:** `sql("SELECT region, sum(value) FROM events GROUP BY region", events=df)`.
- **Eager pandas code as it is.** `capture(function, tables)` calls an ordinary function with
  stand-ins for its tables and gives one lazy query. `Session` runs such code step by step,
  and leaves to eager pandas what has no plan ([EAGER_CAPTURE.md](EAGER_CAPTURE.md)).
- **On several workers,** which each take a part of the rows
  ([DISTRIBUTED.md](DISTRIBUTED.md)).

A query can also leave: `to_query()` writes it as SQL for a database
([SQL_EXPORT.md](SQL_EXPORT.md)).

Nothing changes for eager pandas. Outside `pandas/lazy` and its Cython kernels
(`pandas/_libs/lazy_*`) the branch adds one method (`DataFrame.lazy`), the options under
`compute.lazy` and build files.

**This is a request for direction, not for a merge.** The question is at the end:
[what it could become](#what-it-could-become).

## Why

Eager pandas runs each line as it is written. That has a price which no faster kernel
removes:

1. **Work nobody needs.** `df[df.a > 0][["a"]]` filters every column and then drops all
   but one.
2. **A copy after each step.** A filter, a computed column and a group-by could be one
   pass over the rows.
3. **Files read whole.** `read_parquet` cannot know which rows the next line keeps.
4. **Memory as the limit.** Data that does not fit goes to another library.

pandas already has what an engine stands on: Arrow and NumPy columns, a type system,
fast Cython code. What is missing is a plan between the call and the execution.

pandas 3.0 took the first step with `pd.col`, an expression that is evaluated later. It is
a function to call on one frame, so there is nothing in it to optimize. Here `col` builds
a tree that a planner can read and rewrite. One of the two should become the other.

## What works

| | |
|---|---|
| Verbs | select, filter, with_columns, group_by, join (all kinds, as-of), sort, distinct, top_k, windows, rolling and dynamic time windows, unpivot, concat |
| Files | Parquet and CSV, globs and URLs; `sink_parquet` writes in batches |
| SQL | all 22 queries of TPC-H, 43 of ClickBench and 99 of TPC-DS |
| Larger than memory | one `memory_budget` for a query; group-bys, joins, sorts, distincts and windows write to disk when it is used up |
| Streaming | `collect(streaming=True)` gives the result in batches |
| Types | NumPy, nullable and Arrow columns, categoricals, times in zones; each comes back in its own type |

Not there: `pivot`, `explode`, `interpolate`, functions of the user inside an expression,
JSON files, windows of calendar months, duplicate column labels. See
[ROADMAP.md](ROADMAP.md).

## How it works

```
 expressions   SQL   eager code          pandas/lazy: expr, sql_frontend, capture
       └────────┼────────┘
          logical plan                   plan.py, ir.py, types.py
                │  rewritten by rules, joins put in order
                ▼
           optimizer                     optimize/
                │  operators chosen, fused, joined to pipelines
                ▼
            planner                      planning/, physical/
                │  morsels of rows on all cores, batches of files, spill to disk
                ▼
            engine                       engine/, backends/, _libs/lazy_*
```

Two rules shape most of it:

- **The storage decides.** A column comes out as NumPy, nullable or Arrow as it came in,
  so the type of a result never depends on the kernel that ran, and the plan chooses no
  backend. Inside one step the engine may read or copy the values in the other format
  where that kernel is faster ([STORAGE_DECIDES.md](STORAGE_DECIDES.md) lists where).
- **There is a second way to every answer.** `collect(use_physical_planner=False)` runs a
  plan with ordinary eager calls. The tests hold the engine against it, against DuckDB,
  and against the same query with other plans.

[ARCHITECTURE.md](ARCHITECTURE.md) goes on from here.

## How fast

All on one day on one machine: 4 cores in a cloud container, 29 December 2026, commit
`ee7721be89`, Polars 2.2.0, DuckDB 2.0.1, least of 2 to 5 runs, total of all queries.

Parquet files, in seconds:

| | lazy pandas | Polars | DuckDB |
|---|---:|---:|---:|
| TPC-H, scale 10 | 19.9 | 19.1 | **14.8** |
| TPC-DS, scale 10 | 51.1 | 50.8 | **43.5** |
| ClickBench, 10 million rows | 13.2 | **10.1** | 11.9 |

Tables in memory, in milliseconds:

| | eager pandas | lazy pandas | Polars | DuckDB |
|---|---:|---:|---:|---:|
| TPC-H, scale 1 | 11,497 | **523** | 1,062 | 826 |
| ClickBench, 2 million rows | 12,334 | **1,004** | 1,104 | 1,343 |
| TPC-DS, scale 1 | | 6,137 | 5,365 | **3,527** |

- From files most of the time is Arrow's Parquet reader, which stays the only one.
- TPC-DS has 99 queries of many small steps, and the steps that run on one thread add up.
- The eager times are of hand-written pandas code. The same code, unchanged but captured,
  took 794 ms on TPC-H and 1,808 ms on ClickBench.

Quixote, a new engine, is faster than all three on TPC-H and ClickBench. All tables are in
[THREE_ENGINES.md](../benchmarks/THREE_ENGINES.md).

## What differs from eager pandas

Values, missing values, column names and types are those of eager pandas. These are
different on purpose:

| | Eager | Lazy |
|---|---|---|
| Index | kept through each step | a new `RangeIndex`; `preserve_index=True` keeps it |
| Group-by | keys in the index, sorted | keys as columns, in the order they first appear |
| Order of an outer join | sorted by key | sorted by key, all missing keys last |

Where eager pandas is not consistent, the engine does the consistent thing. Each such case
is in [EAGER_DIFFERENCES.md](EAGER_DIFFERENCES.md) with its reason.

## How it is tested

About 49,000 tests in `pandas/tests/lazy`, run on Linux, macOS and Windows, with the newest
and the oldest supported versions of Python, NumPy and pyarrow, and without pyarrow. Four
kinds matter most:

- **Differential tests:** random queries on random data, the engine against the reference,
  with all size limits lowered so that small tables take the paths of large ones.
- **SQL against DuckDB,** also with random queries.
- **Both evaluators, every operation, every storage:** a matrix of functions by types.
- **Known answers:** TPC-H, TPC-DS and ClickBench.

The Cython kernels were also run with checks of every address and index
(AddressSanitizer), without an error.

## Size

| | Lines |
|---|---:|
| `pandas/lazy`: Python | 126,000 |
| `pandas/_libs/lazy_*`: Cython and C++ | 16,000 |
| `pandas/tests/lazy` | 86,000 |

By part: operators 34,000, capture of eager code 19,000, kernels 17,000, optimizer 12,000,
SQL in and out 12,000, pipelines 7,000, workers 5,000, planner 4,000.

This is far too much to review as one change, and it was written with much help from AI.
Both belong in any discussion of what to do with it.

## Try it

```bash
git clone https://github.com/fangchenli/pandas.git --branch lazy-pandas
cd pandas
mamba env create --file environment.yml && mamba activate pandas-dev
python -m pip install -ve . --no-build-isolation -Ceditable-verbose=true

python lazy_dev/docs/examples.py       # a tour, a few seconds
python -m pytest pandas/tests/lazy -n 4  # all tests, about 10 minutes
```

## What it could become

1. **A faster way to run pandas.** Users keep their code, `capture` or an option runs it
   lazily where that pays. Then eager semantics are the measure, and the defaults in the
   table above should follow eager pandas.
2. **An API of its own inside pandas,** `df.lazy()`, for pipelines and files. Then it needs
   one expression type together with `pd.col`, and a promise about what is stable.
3. **A package beside pandas.** It can move faster and be judged by its use. It needs a few
   hooks in pandas and a build of its own.
4. **A place to take parts from.** Several kernels are faster than the ones pandas has and
   are useful alone: joins on several keys, distinct counts, radix sorts.

None excludes the last one. Opinions on which of the first three is worth a PDEP are what
this document asks for.
