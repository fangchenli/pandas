# Architecture

The parts of lazy pandas and how a query goes through them. Start here to read the code.

```
df.lazy(), scan(), sql(), capture     frame.py, scan.py, sql_frontend/, capture/
        │
        ▼
logical plan                          plan.py: what is asked for, with expressions (ir.py)
        │
        ▼
optimizer                             optimize/: some 30 rewrites of the plan
        │
        ▼
physical plan                         planning/: operators, put together where that pays
        │
        ▼
pipelines                             engine/: run on all cores, in memory or in batches
        │                             physical/: the operators; backends/: the kernels
        ▼
pd.DataFrame
```

| Part | More in |
|---|---|
| plans and operators | [PLANNING.md](PLANNING.md) |
| the optimizer's passes | [OPTIMIZER.md](OPTIMIZER.md) |
| pipelines, morsels, threads, row order | [ENGINE_DESIGN.md](ENGINE_DESIGN.md) |
| which kernel runs | [STORAGE_DECIDES.md](STORAGE_DECIDES.md), [KERNELS.md](KERNELS.md) |
| files, memory budget, spilling | [LARGER_THAN_MEMORY.md](LARGER_THAN_MEMORY.md) |
| types | [TYPE_SYSTEM.md](TYPE_SYSTEM.md), [EAGER_DIFFERENCES.md](EAGER_DIFFERENCES.md) |
| SQL | [SQL.md](SQL.md), [SQL_EXPORT.md](SQL_EXPORT.md) |
| eager code as lazy plans | [EAGER_CAPTURE.md](EAGER_CAPTURE.md) |
| several workers | [DISTRIBUTED.md](DISTRIBUTED.md) |

There are two evaluators. `collect()` runs the engine. `collect(use_physical_planner=False)`
runs `eval_plan.py` and `eval.py`, one call of eager pandas for each step: slow, simple, and
what the engine is tested against.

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

A size limit that tests lower is read through its module
(`group_batches._TABLE_MIN_ROWS`), never imported by name, which would freeze a copy.

The engine's modules, from the bottom: `graph` (pipelines, sinks and their
compiler), `batch_ops`, `group_batches` and `batches` (which pipelines take or
hand on batches), `decisions`, `run` (one pipeline) and `pipeline`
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
| `DataFrameSource` | a frame in memory |
| `ParquetSource`, `CSVSource` | a file, with the columns and the filter that were moved into it |
| `Project`, `Filter`, `Limit`, `Distinct`, `Sort` | |
| `Aggregate`, `GroupByHead` | a group-by; the first rows of each group |
| `Join`, `AsofJoin`, `TimeRolling` | |
| `Concat` | several inputs, also the files of a pattern |
| `SetIndex`, `ResetIndex` | |
| `TopK` | made by the optimizer from a sort and a limit |

## Type System (`types.py`)

`Schema` maps column names to `LazyDtype`: the kind of value, the NumPy and the Arrow type,
and the storage the column has. The storage decides which path a step takes. A result has the
type and the storage that eager pandas gives, but for the cases in
[EAGER_DIFFERENCES.md](EAGER_DIFFERENCES.md).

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

- A column is a NumPy or an Arrow array, as the frame or the file stores it, and both can
  be in one `ArrayDict`.
- The index travels as columns named `__index__` or `__index_0__`, `__index_1__`, if it is
  kept; its names are in the `ExecutionContext`.
- The frame is made once, at the end (`convert.arrays_to_dataframe`), with the planned type
  of each column. Columns that only pass through are copied, so that the result shares no
  memory with the source.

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
filled by decorators such as `@register_kernel("add", "numpy")` in
`backends/numpy/` and `backends/arrow/`:

one kernel per operation and storage. `backends/array_eval.py` (`ArrayEvaluator`) walks an
expression and calls, for each step, the kernel of the storage its columns have
([STORAGE_DECIDES.md](STORAGE_DECIDES.md)). Without one, eager pandas does the step and
the call is recorded ([PHYSICAL_DEFAULT.md](PHYSICAL_DEFAULT.md)).

If they are installed, two libraries help with NumPy columns: NumExpr evaluates arithmetic
over long columns in one pass (`backends/numexpr_fusion.py`; not on the engine's own
threads, since it runs one expression at a time in a process), and Bottleneck does rolling
statistics and fills (`backends/_bottleneck.py`).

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

- **A chain of inner joins** (`physical/join/chain.py`) runs in morsels, as the next
  section tells.
- **A join of two tables** (`physical/join/hash_join.py`) on numbers, times or texts uses
  our own indexers, which give the rows in the order of `pd.merge`. Other keys (Python
  objects, integers beside fractions) go to `pd.merge` itself.
- **A right join** is planned as a left join with its tables swapped, unless the index is
  kept, which comes from the left table.
- **Keys are compared as integers.** Floats that are whole numbers, as NumPy has for
  integers with missing values, become integers, others are compared by their bits
  (`backends/join_keys.py`). Times, dates and durations are compared by their ticks, in the
  finer unit if two sides differ. Texts get a number each.
- **Semi and anti joins** test which rows have a match (`physical/join/members.py`).
- **Tables that do not fit the budget** are read in batches or split by the key, see
  [LARGER_THAN_MEMORY.md](LARGER_THAN_MEMORY.md).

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

### Join Column Disambiguation

Overlapping non-key columns are suffixed in the join output schema (pandas
convention: `a` → `a_x`/`a_y`); join keys appear once. Expressions after a
join must use the suffixed names — ambiguous references raise with a message
naming both candidates. The optimizer tracks provenance (output name → source
side and original name) to push predicates and prune columns through joins
correctly. Nested joins compound suffixes; self-joins suffix every non-key
column.

## Parallelism

NumPy's, Arrow's and our own kernels release the interpreter lock, so the engine uses
threads: `compute.lazy.threads`, by default as many as the process may use, at most 8. What
runs side by side:

- the morsels of a join chain, and the inputs of a join or a concat;
- parts of a column, for filters, gathers, group-bys, sorts and joins
  (`threads.py`, `backends/numpy/slices.py`);
- the row groups of a file;
- the expressions of a projection, if there are many.

Small inputs stay on one thread. Sorts are stable: rows with equal keys keep their order,
as the answer must not depend on the number of threads.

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
- **As many threads as there are CPUs**, at most 32 (`cost.MAX_WORKERS`), and no more than
  a container's limit of processor time is worth (`threads.usable_cpus`).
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

## Files

`scan` takes Parquet and CSV files, patterns (`data/*.parquet`) and URLs that fsspec knows
(`s3://`, `https://`). Several files are a `Concat` of one source each, so a filter reaches
every one. Reading is described in [LARGER_THAN_MEMORY.md](LARGER_THAN_MEMORY.md).

## Index Preservation

By default results get a fresh `RangeIndex` (materialized as int64).
`collect(preserve_index=True)` carries the original index through the plan as
`__index__` column(s), including through joins and groupby
(`with_row_index`/`set_index`/`reset_index` are also available on
`LazyDataFrame`). Group keys become the index for grouped results, matching
eager pandas.

## What always holds

- **The values are those of eager pandas**, and so are the types, but for the list in
  [EAGER_DIFFERENCES.md](EAGER_DIFFERENCES.md). NaN counts as missing, and rows with a
  missing group key are left out, as eager does by default.
- **The order of the rows is fixed**: that of eager pandas, but groups come in the order in
  which they first appear (eager's `sort=False`). Only `collect(order="relaxed")` gives it
  up.
- **The answer does not depend** on the optimizer, the number of threads, the memory budget
  or the batches. `tests/lazy/test_differential.py` runs the same queries under each.
