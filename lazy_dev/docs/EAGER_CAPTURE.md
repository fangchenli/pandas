# Compiling eager pandas into lazy plans

Question (2026-12-21): can existing eager pandas code be compiled, effectively,
into the logical plan that `pandas.lazy` builds?

**Short answer: yes for the common shape of pandas code (method chains and
straight-line scripts over a few frames), with three conditions.** The plan
layer already has what capture needs (index carried as columns, a "stable"
order contract, schema resolved at every step, a physical engine that beats
eager 1.5-4.7x on the captured programs below). What decides whether it is *effective* is
not the plan: it is (1) which answer capture promises when lazy and eager
disagree, (2) eager's index, and (3) how often user code forces a result.
A working prototype is in `lazy_dev/capture/` (about 460 lines of proxies,
no engine changes).

This revisits "Direction 1" of [ADOPTION.md](ADOPTION.md) with the engine as
it is now and a running prototype; the design there still holds, the findings
below sharpen it.

## 1. Prototype result

`lazy_dev/capture/capture.py`: `CFrame` / `CSeries` / `CGroupBy` proxies.
A supported call appends to a `LazyDataFrame`; anything else materializes
(physical engine, index preserved), runs real pandas, and wraps the result.
Every break is recorded. `run_capture.py` runs six unchanged eager functions
on plain DataFrames and on proxies (4 cores, 5M-row orders, 250k customers):

| Program | Eager | Captured | Same answer | Plan breaks |
|---|---:|---:|---|---|
| filter, new column, `groupby()[col].sum()` | 366 ms | 246 ms | yes | 1 (result) |
| merge, `str.contains`, two-key `groupby().agg(dict)` | 863 ms | 182 ms | yes | 1 |
| `assign(lambda)`, `&` filter, column list, `sort_values().head()` | 227 ms | 66 ms | values yes, **tie order no** | 1 |
| scalar `mean()`, `if len(df) > ...` branch | 278 ms | 288 ms | yes | 4 |
| filter then `pivot_table` (not captured) | 451 ms | 332 ms | yes | 1 fallback |
| `groupby(as_index=False)`, filter, left merge | 291 ms | 137 ms | yes | 1 |

At 1,000 rows capture is slower (first program 3 ms eager, 25 ms captured):
planning and proxy costs are fixed per call.

What it shows:

- The mapping is shallow. Every captured call became one or two existing
  plan nodes; nothing needed a new node.
- Eager's index can live as ordinary columns in the plan and become the index
  only at materialization. `groupby` keys, `as_index=False`, `merge`'s fresh
  RangeIndex and the source's own index (`preserve_index=True`) all round-trip.
- Data-dependent Python (the scalar/`len` branch) costs nothing in
  correctness, but each forced result re-runs its plan from the sources, so
  that program gains nothing.
- A partial fallback still wins: filtering lazily then handing a smaller frame
  to `pivot_table` beat eager by 27%.

## 2. The approaches

| Approach | How | Fit here |
|---|---|---|
| **A. Deferred proxies** (FireDucks, Bodo DataFrames, pandas on Snowflake, LaFP's runtime half, Dask) | Objects with the pandas API that record instead of run; execution at observation | **Core.** Works on any code, notebooks included; the prototype is this. |
| **B. Tracing** (`jax.jit`, `torch.fx`) | Run a function once with symbolic inputs, keep the graph, re-run with guards | Little gain. Its graph breaks are A's materialization points; its extra value (reusing a traced graph across calls) matters for hot loops, which pandas scripts rarely are. |
| **C. Static analysis of source or bytecode** (LaFP's `pd.analyze()`, FireDucks' liveness, Dias) | Read the program before running it: which variables and columns are used later | **Useful add-on for scripts**, not notebooks (future cells are unknown). Gives three things A cannot: dead intermediates need no materialization or cache, live-column sets push projections into `read_parquet`/`read_csv`, and `print` can be deferred (LaFP's "lazy print"). |
| **D. Deferral inside pandas** (lazy BlockManager) | Make `DataFrame` itself lazy | No. Touches every code path, and every internal call that inspects values becomes a materialization. |

Recommendation: **A, scoped (`with pd.lazy.capture():` or an explicit
`df.lazy_eager()` entry), plus a narrow C later** for whole-script runs.
Import interception (cudf.pandas style) only after scoped capture proves out.

## 3. What decides "effective"

### 3.1 Which answer capture promises

Capture is only useful if users can trust that it returns eager's answer.
Lazy now differs from eager on purpose in 13 places
([EAGER_DIFFERENCES.md](EAGER_DIFFERENCES.md)) and the prototype found a
fourteenth kind:

- **Unstable sort ties.** `sort_values` defaults to `kind="quicksort"`
  (not stable). Lazy sorts stably. On 5M rows the top 10 by a rounded price
  had two tied rows in the other order. Eager's order there is an accident of
  NumPy's introsort; copying it is neither possible in a parallel sort nor
  desirable.
- **Value-dependent types.** A left merge in eager keeps `int64` when every
  row matched and gives `float64` when one did not; an object column's group
  keys are typed from the values. A plan's types are fixed before it runs, so
  these can only be copied by resolving the type after execution.

Three possible contracts:

1. *Eager's exact answer*: every difference gets an eager-compat switch, and
   value-dependent types are fixed up after execution. Most faithful; drags
   eager's gaps back into lazy, against the 2026-12-21 rule.
2. *Same values, lazy's types and tie order* (recommended): values, row
   order and index match eager wherever eager defines them; types follow lazy's
   rules, listed in one table; ties follow a stable sort. The table of
   differences becomes the capture contract and the existing differential
   tests check it.
3. *Lazy semantics*: whatever lazy returns. Simple, but then capture is a
   new API in disguise, not compilation of existing code.

### 3.2 The index

Same-lineage operations (a column of `df` with a mask built from `df`) need no
alignment and map directly, which covers most real code. The hard cases:

- **Cross-frame Series arithmetic or assignment** (`df["x"] = other["y"]`)
  aligns on labels: an outer join on `__index__` with eager's union ordering,
  and a cartesian blow-up on duplicate labels. Expressible as a plan, but
  it is the first thing to leave on fallback.
- **Label lookups** (`loc` with labels, `at`, `reindex`, `stack`/`unstack`,
  MultiIndex columns) have no plan node. Fallback.
- **Metadata the source cannot hold**: wrapping a fallback's result as a lazy
  source lost `columns.names`. The prototype keeps the eager object while it
  is untouched; anything carried onward needs the plan to keep column-axis
  metadata or stay on fallback.

### 3.3 How often code forces a result

Every `len`, scalar reduction, `if`, `print`, loop over rows, `apply` with a
Python function, plotting call or `to_numpy` is a materialization. In
notebooks `repr` after every cell is one too. Three mechanisms keep this cheap:

- **Result reuse across collects** (missing today). The engine shares a
  subplan within one query (`CachedSubplan`), but each collect starts from the
  sources. A per-session cache keyed by plan node, kept for nodes a live proxy
  still refers to, turns the scalar/`len` program from "same as eager" into a
  win. FireDucks and LaFP both do this, driven by liveness.
- **Cheap observations**: `repr` through `head`/`tail` early termination,
  `len` from row counts, `shape`/`columns`/`dtypes` from the schema without
  running anything (already resolved at each step).
- **Size gate**: below some row count run eager (pandas on Snowflake's
  hybrid mode uses about 100k rows). Small frames are slower captured.

## 4. Things in our favour

- **Copy-on-Write (pandas 3 default)** removes the hardest problem the older
  projects had: no view can change a captured object behind the proxy. A
  `__setitem__` or `inplace=True` call only rebinds that proxy's plan.
- **Errors at the right line.** `LazyDataFrame` resolves the schema on every
  call, so a missing column raises a `KeyError` where the user wrote it, not
  at collect (FireDucks documents the opposite as a trap for `try`/`except`).
  The prototype does not check `df["col"]` yet; the real thing should.
- **Explain and fallback reporting** exist; capture adds a per-session
  report of every break and its cause.

## 5. Engine bugs the prototype hit (not fixed here)

1. Default evaluator: `group_by().agg().set_index(key)` raises
   `KeyError: None of ['g'] are in the columns` (physical engine works).
2. Physical engine: `group_by().agg().sort(key).set_index(key).select(...)`
   raises `KeyError: 'g'`; the sort key is pruned below `SetIndex`.

Repro:

```python
df = pd.DataFrame({"g": ["b", "a", "b"], "v": [1, 2, 3]})
a = df.lazy().group_by("g").agg(col("v").sum().alias("v"))
a.set_index("g").collect()                                       # 1
a.sort("g").set_index("g").select("v").collect(use_physical_planner=True)  # 2
```

The prototype avoids both by keeping index keys as columns until the end.

## 6. Suggested next steps, if pursued

1. `pandas/lazy/capture.py` built from the prototype: scoped entry, schema
   checks at call time, per-session report, contract 2.
2. Result reuse across collects plus `len`/`shape`/`repr` fast paths.
3. A captured-vs-eager differential test over the existing query corpus and
   pandas' own groupby/merge/indexing tests run through proxies (counts the
   fallback rate honestly).
4. Then the narrow static pass (liveness, live columns into scans).

## Sources

- FireDucks execution model and liveness analysis:
  https://fireducks-dev.github.io/docs/user-guide/02-exec-model,
  https://fireducks-dev.github.io/posts/20241217_liveness_analysis
- LaFP (Lazy Fat Pandas): https://arxiv.org/abs/2501.08207
- Bodo DataFrames (lazy plan, DuckDB optimizer, fallback to pandas):
  https://www.bodo.ai/blog/rethinking-dataframes-easy-as-pandas-fast-as-a-data-warehouse
- pandas on Snowflake (lazy query graph, hybrid execution):
  https://docs.snowflake.com/developer-guide/snowpark/python/pandas-on-snowflake
- Dask query optimizer: https://docs.dask.org/en/latest/dataframe-optimizer.html
- Modin (eager, compact algebra): https://arxiv.org/abs/2001.00888
- Dias: https://arxiv.org/abs/2303.16146
- TorchDynamo graph breaks and guards:
  https://docs.pytorch.org/docs/main/user_guide/torch_compiler/compile/programming_model.dynamo_core_concepts.html
