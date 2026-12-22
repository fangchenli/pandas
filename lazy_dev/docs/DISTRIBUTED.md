# Lazy pandas on several workers

Status, December 2026: **planning, a simulator in one process, a runtime on
several processes of one machine, and one on a Ray cluster**.
`ldf.explain(distributed=True)` shows how a query would be cut into stages.
`distributed.simulate.simulate` runs those stages one partition after another
to check the results, `distributed.local.LocalWorkers` runs them on worker
processes, and `distributed.on_ray.RayWorkers` on the machines of a Ray cluster.
Ray has only been tried with several of its nodes on one machine, not over a
real network. `collect(workers=...)` runs a query on either of the last two.

## Running a query

```python
from pandas.lazy import col, scan
from pandas.lazy.distributed import LocalWorkers, RayWorkers

query = scan("data/*.parquet").group_by("k").agg(col("x").sum().alias("s"))

with LocalWorkers(4) as workers:  # processes of this machine
    query.collect(workers=workers)

ray.init()  # or the address of a cluster
query.collect(workers=RayWorkers(threads=4))
```

- The workers are an object because starting processes takes seconds; it runs
  any number of queries. It also has the number of partitions: more of them need
  less memory at a time.
- Only the reading of Parquet and CSV files is divided. A query over DataFrames in
  memory alone runs in the calling process.
- A query that cannot be distributed runs in the calling process too
  (recorded; a `LazyFallbackWarning` under `compute.lazy.fallback_warnings`),
  or raises `StrictModeError` with `strict=True`. That
  can happen after some stages have run. A query with a lambda in it is one,
  because it cannot be pickled.
- `strict` also applies in the workers. All 22 TPC-H queries pass with it at SF-1.
- With `order="relaxed"` no row carries positions for the order of the result.
- `engine`, `streaming`, `preserve_index` and `spill_config` are refused.

## Code written for eager pandas

`pandas.lazy.capture` turns eager pandas calls into lazy queries (see
EAGER_CAPTURE.md), and with workers it runs those on them:

```python
from pandas.lazy.capture import Capture
from pandas.lazy.distributed import LocalWorkers

with LocalWorkers(4) as workers:
    session = Capture(workers=workers)
    pd = session.pandas  # instead of ``import pandas as pd``
    orders = pd.read_parquet("orders")  # a file or a directory
    print(orders[orders["price"] > 10].groupby("customer")["price"].sum())
print(session.report())
```

- `read_parquet` plans a scan when that gives what eager gives: a local path, at
  most `columns=`, a default index, no categorical columns. Anything else is
  loaded by eager pandas and reported, and is then not divided. So is
  `read_csv`, because the engine's CSV scan infers other types than eager's.
- The file is read when a result is needed. If it has changed by then, that is a
  `RuntimeError`.
- Results that may be rounded otherwise a second time are computed once. A sum of
  floats depends in its last digits on how the rows were divided, and captured
  code compares results: TPC-H q15 takes the totals that equal their maximum. So
  float sums, means, running totals and the like stay on the workers when they
  are first needed (`workers.keep`, `distributed/kept.py`), in files or in Ray's
  store, and later queries read them there (`KeptSource`). They are freed with
  the last captured object that uses them. A query that the workers refuse
  fetches them instead of computing them again. If only some columns were kept
  and others are needed later, all of them come to the calling process.
- Other rows are not kept, as they are without workers: they come out the same
  each time, and keeping them would bring them to the calling process. A result
  that is there already is reused.
- A call without a plan needs its input in the calling process, like in eager.
  So does looking up single rows (`df.loc[label]`, `df.iloc[n]`) a second time
  in the same frame, which brings the whole frame there.
- `report()` lists queries that the workers could not run as `local`.
- A session divides all its queries into the same number of parts, also when a
  Ray machine is lost or joins, because kept rows are in that many parts.

The eager versions of all 22 TPC-H queries (SF-1) and all 43 ClickBench queries
(2M rows) in `lazy_dev/capture/` give eager's answers on four workers, up to
the choice among ties, and no query over a file ran in the calling process.
They also do on four Ray nodes of one CPU each, all on one machine (TPC-H 24.8 s,
ClickBench 32.0 s; eager 18.6 s and 21.5 s without reading the files), and when
one of four nodes is lost after the first stage of each script.

## Shape

Partitions are distributed, not morsels. A morsel relies on memory all threads
share (join lookups, output buffers), so it stays inside one worker. The query
is cut where rows have to move, and each worker runs the ordinary engine on its
own rows between those points.

`pandas/lazy/distributed/` sits above the engine, and only `explain` imports it
(pinned by `test_distributed_plan.py`):

| Module | What it decides |
|---|---|
| `properties.py` | What an expression needs: nothing, neighbouring rows, all rows of a key, a whole-column aggregate, or every row. Where row order is seen downstream. Unknown functions need every row. |
| `planner.py` | The strategy of each logical node, from where its input's rows are. |
| `plan.py` | Steps, exchanges, the cut into stages, the text and JSON output. |
| `sizes.py` | How many rows a node returns, from estimates and from what finished stages returned. |
| `split.py` | A node as two ordinary logical plans: a first half per partition and a second half that merges. |
| `positions.py` | A step over one partition's rows, with the columns that keep row order across partitions. |
| `summary.py` | A step whose functions read other rows: what each partition returns, how the summaries are combined, and what each partition gets back. |
| `exchange.py` | Which worker each row goes to, and putting received rows together. |
| `tasks.py` | Everything a worker does for a stage or an exchange. Both runtimes use it. |
| `run.py` | The order of the stages, and planning again when one has finished. Both runtimes use it. |
| `simulate.py` | Runs the tasks in one process. Not used by `explain`. |
| `local.py` | Runs them on worker processes of this machine. |
| `on_ray.py` | Runs them as tasks of a Ray cluster. |

Exchanges are `hash`, `range`, `broadcast`, `gather`, and `summary` (rows stay;
a few values per partition go to the coordinator and back, for running totals,
shifts and whole-column aggregates). A node without a strategy runs on one
worker with every row, and `explain` says so.

Rules an executor has to keep:

- All hash exchanges of a query make the same number of partitions, and hash a
  canonical value, so that keys that compare equal across dtypes meet. The
  spilling join has such a hash (`backends/spill.py`).
- An exchange marked "with row positions" has to restore the engine's row
  order. See the next section.
- An input whose unmatched rows are in the result is never broadcast.

## Row order

The engine returns rows in a defined order (a join's left rows in order, a
group where its first row is), and `first`, `head` and ties in a sort depend on
it. Hashing rows to workers loses it. A step has position columns when all of
these hold: something downstream sees its row order, its rows are on several
workers, and the partitions are not runs of consecutive rows.

- Positions are int64 columns compared one after the other. A scan's row gets
  one, partition number and row number, the first time it is hashed.
- A join's row has the left row's positions and then the right row's; a group
  has its first row's; a concat puts the input's number in front.
- Rows inside a partition are always in the order of their positions, so no
  operator of the engine changed: they are extra columns in ordinary plans.
  Rows are sorted by them only where an exchange brings partitions together.
- A sort ends them: its output is in runs again.
- **Cost:** 8 bytes a row for each input of a chain of joins, for as long as the
  order is seen. How much that costs on a real network is not measured. A query
  that ends in a sort without ties would not need them; the planner does not
  use that yet.

## Parts of a file

`ParquetSource.pieces` (`pandas/lazy/parquet_pieces.py`) names the files and
row groups a scan reads. It is the only change the engine needed: a stage is a
normal plan whose scans are restricted to a partition's row groups. The pieces
carry the whole source's schema, because the type of an integer column depends
on whether any file has a null in it.

## Parts of a CSV file

`CSVSource.pieces` (`pandas/lazy/csv_pieces.py`) does the same with ranges of
bytes that end at a line break. A CSV file does not say what a reader needs to
know when it starts in the middle:

- **Types.** The coordinator infers them once from the first 64 MB of a file,
  and every part is read with those types. The engine infers them from the whole
  file, so a later value that does not fit (a 1.5 among integers) is refused.
- **Missing values.** One missing value makes a whole integer or bool column
  another type. The first 64 MB show most of them. When a later part finds one
  in a column that had none, the query starts again with the right type, up to
  five times.
- **Quoted line breaks.** A cut may be inside a quoted value. Each reader
  checks that no quote is open at the end of its part. If that holds for all of
  them, no cut was. Otherwise, and for a quote in the middle of a value, the
  query is refused.

Compressed files and files under 1 MB are not cut, but several files are still
shared out. A scan with `n_rows` runs on one worker. All workers need to see the
files under the same path.

A 551 MB file (3 million rows of `lineitem`), engine on 4 cores and 4 local
workers with one thread each, best of 3 in seconds:

| Query | Engine | Workers |
|---|---|---|
| Filter and group by two text columns | 0.45 | 0.76 |
| Group by an integer column | 0.33 | 0.68 |
| Sort by a computed key | 0.43 | 0.92 |

## ClickBench

The 43 queries over 2M rows in 20 row groups (`bench_clickbench.py`'s lazy
pandas versions), December 2026, four one-thread workers against the engine on
the same four cores, best of 3: all results equal, 10.6 s against 5.1 s in
total (14.5 s before the two changes below).

- Text keys are hashed by the engine's kernel over the Arrow buffers, not
  through Python strings: 693,000 URLs in 0.2 s, was 2.4 s (q34, q35, q40).
- Row groups in which nothing passes the filter, by their statistics, are left
  out before the rest is divided. The file is sorted by `CounterID`, so a filter
  on it had put nearly all rows on one or two workers (q37: 0.82 to 0.29 s).
- All 43 run on the workers and pass with `strict=True`, since the engine sums
  narrow integers in 64 bits (q10) and Arrow numbers beside NumPy columns (q28,
  q29).
- A group-by expected to have few groups is planned to merge on one worker. When
  it has many, its rows are written twice. Tried: planning for many groups from
  the start. q34, q35 and q40 stayed within their run-to-run noise (0.6 to
  0.8 s), so the plan is left as it is.

## Aggregates in two halves

- `sum`, `count`, `min`, `max`, `first`, `last`, `any`, `all`, `product` merge
  by themselves (a count by `sum`); `mean` from a float64 sum and a count;
  `std` and `var` from each partition's count, mean and `var(ddof=0)`, moved to
  the overall mean, which does not lose digits when the mean is large.
- Not split, so whole groups move: `median`, `quantile`, `n_unique`, sums of
  text, and `sum`/`mean`/`std` of dates and durations. Sums of integers under 64
  bits are split since the engine returns them in 64 bits whatever their values.
- Float sums are added in another order than on one machine, so their last
  digits can differ.

## Functions that read other rows

Running totals, shifts, fills, rolling windows and `x - x.mean()` keep the rows
where they are. Every partition returns a small summary, one worker combines
them, and every partition gets back what it is missing:

- a whole-column aggregate comes back as one value, computed in two halves like
  a grouped one;
- `shift`, `diff`, `lag`, `lead`, `pct_change` and row-count windows get the few
  rows before or after their own, as many as they reach. Those can come from
  several partitions when partitions are small;
- a function of all rows before gets one value in their place: the largest so
  far for `cum_max`, the last known value for `ffill`, the total so far for a
  running total.

The engine then runs an ordinary plan over the partition's rows plus the rows
it got, and those are dropped afterwards. When the partitions are not runs of
consecutive rows, a range exchange on the row positions comes first.

Not summed up, so every row goes to one worker: `rank`, `median`, `quantile`
and `n_unique` of a whole column, running totals of text, and means of dates.

A running total of floats is added in another order than on one machine, so its
last digits can differ.

## What the simulator covers

Every result is either equal to the single-node engine's or refused with
`NotImplementedError`. Refused so far:

- `set_index` / `reset_index`, CSV files that cannot be cut safely, and an
  in-memory frame concatenated with a file;
- the row order of an outer join (sorted by key) or of a time window over
  hashed rows;
- partitions whose types disagree: the type of a running total over missing
  keys depends on the values, and a partition may have none.

TPC-H at SF-0.1 in 24 row groups, on 1, 3 and 8 partitions, floats compared to
1e-9:

| Sizes | Equal |
|---|---|
| The planner's thresholds | 22 of 22 |
| Nothing small enough to broadcast or to merge on one worker | 22 of 22 |

`test_distributed_random.py` does the same for random queries of up to five
steps over small files.

## Worker processes

- The coordinator writes the plan once. A task is then a stage or exchange
  number and a partition number, and a stage starts when the ones it reads are
  done.
- Rows go through files that the reader maps into its memory: a pickle with its
  arrays beside it, so every type comes back exactly. The coordinator sees only
  samples, summaries and the result.
- A range exchange cuts at ends chosen from up to 1,024 sampled rows of each
  partition, so no worker needs all keys.
- Workers are forked from a server that has only imported pandas (spawned where
  there is none), and end when the calling process does, however it ends.

## Ray

`RayWorkers(threads).run(plan)` uses the cluster that `ray.init` connected to.
Ray is an optional dependency that only this module imports. Every machine has
to reach the scanned files by the same path.

- A task of `tasks.py` is a Ray task, and what it stores are values it returns.
  Ray can run a task again when a machine with its values is lost. It cannot do
  that for values that a task puts in the store itself, or by default for those
  of an actor. Losing the calling process or its machine ends the query.
- What a task will read is known before it starts (`Tasks.reads`), so Ray brings
  it there first and the task does not wait while it holds its CPUs.
- A partition goes to the same machine in every stage where possible, so rows
  that stay are read in place.
- `test_distributed_ray.py` runs two nodes, and removes a third one after the
  first stage. The result is right and tasks ran twice; with retries turned off
  the same query fails, so rows were really lost.

Two nodes with 2 CPUs each in the container below, 1 thread for each task,
data in the page cache:

| | Engine | 4 local workers | Ray |
|---|---|---|---|
| SF-1, 22 queries | 3.7 s | 5.2 s | 7.1 s |
| SF-10, 22 queries, 8 partitions, best of 2 | 30.9 s | 42.7 s (one run) | 49.0 s |

Every result was equal to the engine's. Ray adds a roughly fixed cost for each
stage, which is why it is further behind at SF-1.

## Planning again while a query runs

An estimate decides nothing that a finished stage can decide (`run.py`):

- How rows move is decided when the stage that reads them starts. Until then
  they are stored as they are, with the exception below.
- After every stage the rest of the query is planned again, with the real
  number of rows. Stages that have started are kept.
- When a join would move both inputs, the one expected to be smaller runs first.
  If it is small, the other input does not move and is not stored. The same
  holds when the smaller one is already where the larger one would move to, as a
  filter over groups (q18).
- An input is broadcast when it has up to `cost.BROADCAST_MAX_ROWS` rows. It is
  also broadcast up to ten times that many, when a copy for every partition is
  no more rows than the other input has. The second rule needs the number of
  partitions, so `explain` does not use it.

Hashed rows are written once. A stage whose rows are expected to be hashed stores
them apart for each receiver at once, with one byte a row that puts them back in
their order if a later plan moves them otherwise. It does not do so when the
other input of a join is unfinished and could still be broadcast, because then
its own rows are likely to stay (q10).

Equal file scans in a query are one step, so rows that several exchanges move
are read and stored once (q21). A stage that uses such a scan in place still
reads the file itself and does not wait. Equal steps above a scan are not
recognized.

`sizes.py` estimates the rows of what has not run. An inner join has the rows of
its larger input times the share its smaller one kept. The engine takes the
smaller input's rows, which is right for choosing a build side and far too low
for this. Every other node uses its own formula over these sizes.

## Measurements

TPC-H in one container with 4 cores and 15 GB, 4 workers with 1 thread each
against the engine with 4 threads. Best of 3 at SF-1; one run at SF-10, each
query in processes of its own. Every result was equal to the engine's.

| | Engine | 4 workers |
|---|---|---|
| SF-1, 22 queries, 4 partitions | 3.4 to 3.6 s | 5.2 to 5.4 s (1.5x) |
| SF-10, 22 queries, 8 partitions | 30.9 s | 42.7 s (1.38x) |
| the same without q5 and q21 | 26.7 s | 33.2 s (1.24x) |

The workers share the cores that the engine has to itself, so the difference is
overhead.

Seconds at SF-10. "Planned once" is before planning again and the better
estimates; the last step is hashed rows written once and equal scans run once:

| | Planned once | Planned again | Now | Engine |
|---|---|---|---|---|
| q5 | 4.8 | 3.5 | 3.0 | 1.3 |
| q9 | out of memory | 4.0 | 3.8 | 2.0 |
| q18 | 3.6 | 3.2 | 3.1 | 1.7 |
| q21 | 10.1 | 11.1 | 6.5 | 2.8 |

- The last step cut the bytes written over all queries from 18.5 to 10.8 GB, and
  for q21 from 8.3 to 2.5 GB.
- Planning again costs about 0.3 s over the 22 queries at SF-1, measured before
  the last step. Stages wait for each other, and no wrong guess is expensive.
- q21 is still the slowest. It hashes 98 million rows of `lineitem`, which the
  engine does not have to move at all.
- A worker reads its whole part of a file at once, so more partitions need less
  memory. Each partition builds its own lookup for a broadcast table, so more
  partitions cost more there.

## The 22 TPC-H queries

`lazy_dev/benchmarks/count_exchanges.py`, planned for SF-100. Row counts were
measured by running every plan node on one machine at SF-0.1 and SF-1 and
extrapolating the growth; the first column of numbers uses the planner's SF-1
estimates (`sizes.py`) with the same growth instead.

| Over all queries | Estimated rows | Measured rows |
|---|---|---|
| Nodes that could not be split | 0 | 0 |
| Hash exchanges | 58 | 59 |
| Range exchanges | 4 | 1 |
| Broadcasts | 31 | 30 |
| Gathers | 26 | 26 |
| Queries with a hash or range exchange | 19 | 19 |
| Queries where some rows carry positions | 12 | 11 |

- q1, q6 and q19 need no hash or range exchange.
- The thresholds (`cost.BROADCAST_MAX_ROWS`, `cost.MERGE_ON_ONE_MAX_ROWS`) are
  not measured, and the counts depend on them.
- These are plans made before anything has run. The estimates are now close
  enough that both columns nearly agree. What is still far off is mostly a
  filter that compares with an aggregate (q15, q18, q22), which only a finished
  stage can tell.
- q14 and q17 carry positions only because the benchmark groups by a constant
  column to get one total.

## Not decided here

- When a query is too small to distribute.
- Index values (`preserve_index=True`).
- Skewed keys.
