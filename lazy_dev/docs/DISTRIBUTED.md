# Lazy pandas on several workers

Status, December 2026: **planning, a simulator in one process, a runtime on
several processes of one machine, and one on a Ray cluster**.
`ldf.explain(distributed=True)` shows how a query would be cut into stages.
`distributed.simulate.simulate` runs those stages one partition after another
to check the results, `distributed.local.LocalWorkers` runs them on worker
processes, and `distributed.on_ray.RayWorkers` on the machines of a Ray cluster.
Ray has been tried with several of its nodes on one machine, and on three machines on
Azure with TPC-H at scale 1, where every result was right. `collect(workers=...)` runs a query on either of the last two, and
`sink_parquet(workers=...)` writes its result from the workers. `lazy_dev/etl/`
has a pipeline for a Ray cluster on Azure.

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
  less memory at a time. `RayWorkers` takes one for each task that can run at a time,
  and a multiple of that when more than about 2 GB of rows would move to each
  (`parts.py`). In a CSV file nothing says how many rows a filter drops, so none are
  taken to be. Small data does not get more: the 8 TPC-H queries tried at SF-10 were
  20% slower with 16 partitions than with 4, on 4 workers.
- Only the reading of Parquet and CSV files is divided. A query over DataFrames in
  memory alone runs in the calling process.
- A query that cannot be distributed runs in the calling process too
  (recorded; a `LazyFallbackWarning` under `compute.lazy.fallback_warnings`),
  or raises `StrictModeError` with `strict=True`. That
  can happen after some stages have run. A query with a lambda in it is one,
  because it cannot be pickled.
- `strict` also applies in the workers. All 22 TPC-H queries pass with it at SF-1.
- With `order="relaxed"` no row carries positions for the order of the result.
- `streaming`, `preserve_index` and `memory_budget` are refused.
- The tasks of a machine share one memory budget, each an equal part
  (`backends/budget.py`). `memory_budget=` of the workers sets it for a machine.

## Files in Blob storage

`scan` takes URLs that Arrow has a filesystem for, such as
`abfss://raw@ACCOUNT.dfs.core.windows.net/orders`: a file, a pattern with `*`, or a
folder with `format=`. `pandas/lazy/files.py` is the only module that knows about
them.

- Every process connects by itself, with the credentials of its machine. Azure's
  come from its default chain, which has the identity of a Kubernetes pod in it.
  `AZURE_STORAGE_KEY` gives an account key instead.
- Requests are few and large, because each waits for the store: the needed columns
  of a row group are fetched together, and a CSV file in ranges of 16 MB.
- Requests run ahead of the decoding, on threads of their own, up to 32 MB for each
  thread of the engine (`pandas/lazy/fetch.py`). With a store that answers after 30 ms
  and sends 30 MB/s a request, q1 at SF-10 takes 1.7 s instead of 7.9 on 4 threads.
- A query asks for the sizes, footers and first rows of its files once, for many files at
  the same time, also when it is planned again.
- A listing is used for two seconds. Files that change in between are not seen.
- A query on one machine keeps the parts that it downloaded for the next ones
  (`pandas/lazy/file_cache.py`, "Files at URLs" in `LARGER_THAN_MEMORY.md`). Workers keep
  nothing: the next query may send the same part to another worker.

## Writing from the workers

`ldf.sink_parquet(folder, workers=workers)` writes a Parquet file for each
partition of the last stage (`output.py`). An order across partitions is that of the
file names.

- The files are written to `_temporary-<run>/` in the folder. When all are complete
  they are moved into it, then `_SUCCESS` is written. A query that fails leaves the
  folder as it was. Blob storage renames a file at once only in accounts with
  hierarchical namespace; elsewhere it is copied.
- The moves are not one step: a reader that lists the folder during them sees some of
  the files. Readers that must not wait for `_SUCCESS`.
- A folder with files in it is refused, unless `overwrite=True` replaces them.
- A task that runs twice writes another file, and only the one that was reported is
  moved.

## Code written for eager pandas

`pandas.lazy.capture` turns eager pandas calls into lazy queries (see
EAGER_CAPTURE.md), and with workers it runs those on them:

```python
from pandas.lazy.capture import Session
from pandas.lazy.distributed import LocalWorkers

with LocalWorkers(4) as workers:
    session = Session(workers=workers)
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

The eager versions of all 22 TPC-H and 43 ClickBench queries in
`lazy_dev/capture/` give eager's answers, up to the choice among ties, on four
local workers, on four Ray nodes, and when a node is lost partway.

## Shape

Partitions are distributed, not morsels. A morsel relies on memory all threads
share (join lookups, output buffers), so it stays inside one worker. The query
is cut where rows have to move, and each worker runs the ordinary engine on its
own rows between those points.

`pandas/lazy/distributed/` sits above the engine. Only `frame.py` (`explain`,
`collect(workers=...)`) and captured code import it (pinned by
`test_distributed_plan.py`):

| Module | What it decides |
|---|---|
| `properties.py` | What an expression needs: nothing, neighbouring rows, all rows of a key, a whole-column aggregate, or every row. Where row order is seen downstream. Unknown functions need every row. |
| `placement.py` | Where the rows of a step are, and which rows share a worker. |
| `planner.py` | The strategy of each logical node, from where its input's rows are. |
| `plan.py` | Steps, exchanges, the cut into stages, the text and JSON output. |
| `sizes.py` | How many rows a node returns, from estimates and from what finished stages returned. |
| `split.py` | A node as two ordinary logical plans: a first half per partition and a second half that merges. |
| `positions.py` | A step over one partition's rows, with the columns that keep row order across partitions. |
| `summary.py` | A step whose functions read other rows: what each partition returns, how the summaries are combined, and what each partition gets back. |
| `kept.py` | Results whose rows stay on the workers for later queries. |
| `file_parts.py` | Which row groups of a file each partition reads, and whether a key is whole on one. |
| `keys_first.py` | Which joins send their keys to a scan of a large file before its rows move. |
| `output.py` | The files of a table that the workers write, and making them visible at the end. |
| `csv_files.py` | The types of CSV files, and reading again with others. |
| `exchange.py` | Which worker each row goes to, and putting received rows together. |
| `stored.py` | The rows that tasks leave for each other. |
| `packed.py` | Rows in fewer bytes, for the way to other workers. |
| `parts.py` | Into how many parts the rows of a query are divided. |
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
  canonical value, so that keys that compare equal across dtypes meet. `key_hashes`
  in `physical/partitions.py` is such a hash.
- An exchange marked "with row positions" has to restore the engine's row
  order. See the next section.
- An input whose unmatched rows are in the result is never broadcast.

## Keys before rows

The engine filters the scan of a large table by the keys of the small inputs it is
joined to, because all of them are in one process. On workers the join can be stages
away from the scan, and all rows of the scan would move to find out that few match.
`keys_first.py` adds a semi join above such a scan, with the filtered smaller input,
whose keys are broadcast. It does so only when that input is expected to keep at most
35% of the rows. TPC-H q9 at SF-10 stores 1.3 GB instead of 3.9 and takes 2.9 s
instead of 7.0.

Groups of another file that pass a filter on their aggregates (q18) are not estimated.
Their semi join is optional: the scan waits until they are known, and the planner leaves
the join out when they are more than `KEYS_KEPT_MOST` of its rows or too many to
broadcast. In q18 they are 624 of 15 million orders, and the other orders do not move.

## Rows without a match stay

The keys of a larger input cannot go to every worker as a table. When both inputs of a
join move, the smaller one is known before the larger one starts (`run.py`). The workers
then get half of the hash of each of its keys (4 bytes), make a Bloom filter of them, and
send only those rows of the larger input that pass (`KeyFilter` in `exchange.py`, `keys`
and `_with_keys` in `tasks.py`). Only rows that the join drops anyway may be left out, so
not the left rows of a left join, and not rows that something else reads too. It is done
when at most half of the rows are expected to match (`MATCHES_MOST`) and the copies of the
keys are not too many (`KEYS_SENT_MOST`). `explain` does not show it, as it is decided
while the query runs. Stored for exchanges at SF-10 with the broadcast limits that SF-100
has: q5 0.4 GB instead of 1.7, q3 0.05 instead of 0.8, q9 0.35 instead of 0.8.

## Cutting rows on all threads

Hashing the keys, sorting rows by worker, copying and packing them, and putting received
rows together ran on one thread, and took up to 90% of the time of a query that moves large
tables. They now work on slices of 131,072 rows on all threads of the task (`in_slices`
in `exchange.py`). The four queries that suffered most took 2 to 3 times as long before,
at SF-10 with 4 partitions after each other on 4 threads, in seconds:

| | before | now | with rows left out |
|---|---|---|---|
| q3 | 5.1 | 2.6 | 2.1 |
| q5 | 9.5 | 4.1 | 3.4 |
| q18 | 4.9 | 2.8 | 2.8 |
| q21 | 9.0 | 3.3 | 3.3 |

## Fewer bytes to move

- A text column with few distinct values moves as their numbers, whole numbers as the
  distance to the smallest one in the smallest type, dates as days (`packed.py`). The
  receiver writes them as they were while it puts the rows of all senders together.
- Groups with several keys are made by those keys that a join right above reads them by,
  when that join would move them again. Their other input has to be too large to be sent
  to every worker.

With both, the main step of `lazy_dev/etl/pipeline.py` stores 0.9 GB instead of 2.7 at
SF-1, with the broadcast limits that SF-100 has.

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

Each partition reads about as many rows (`file_parts.py`). When the statistics of the row
groups say that a whole number or date column never goes down and is never missing, the
file is cut where one value of it ends. `Placement.apart` says so: group-bys, distincts
and windows by that column need no exchange, and two scans cut at the same values are
joined where they are. This needs row groups that end together with a value, which with
four lines an order is one in four, and no partition with more than 1.25 times the average
rows. With too few row groups for that the file is cut by rows alone: `lineitem` at SF-10
has 70, enough for 4 partitions and not for 12. CSV files have no statistics.

At SF-10 with 4 partitions q18 stores 48 MB for exchanges instead of 592, and q21, which
joins `lineitem` to its own groups by order, nothing instead of 891. On Ray with 4 cores
they take 1.6 s instead of 3.6, and 2.8 s instead of 4.1.

## Parts of a CSV file

`CSVSource.pieces` (`pandas/lazy/csv_pieces.py`) does the same with ranges of
bytes that end at a line break. A CSV file does not say what a reader needs to
know when it starts in the middle:

- **Types.** The coordinator infers them once from the first 64 MB of a file,
  and every part is read with those types, by the engine's own parser where it can.
  A later part may find a value that does not fit: a missing one in an integer
  column, or a 1.5. Then the query starts again with the type that holds both, up to
  five times. `WithTypes` keeps what was found.
- **Quoted line breaks.** A cut may be inside a quoted value. The engine's parser
  counts the quotes before each cut in the ranges it reads. Arrow's, used for what
  the first does not read, checks that no quote is open at the end of its part, and
  the query is refused if one is.

Compressed files and files under 1 MB are not cut, but several files are still
shared out. A scan with `n_rows` runs on one worker. All workers need to see the
files under the same path.

## Aggregates in two halves

- `sum`, `count`, `min`, `max`, `first`, `last`, `any`, `all`, `product` merge
  by themselves (a count by `sum`); `mean` from a float64 sum and a count;
  `std` and `var` from each partition's count, mean and `var(ddof=0)`, moved to
  the overall mean, which does not lose digits when the mean is large.
- Not split, so whole groups move: `median`, `quantile`, `n_unique`, sums of
  text, and `sum`/`mean`/`std` of dates and durations.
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

Two cases run on one worker. A window with keys whose argument reads other rows itself
(`(x - x.max()).sum().over("k")`, `x.shift(1).sum().over("k")`), because a worker has only
the rows of its groups. And a function of a constant (`lit(1).sum()`), because the workers'
results do not add up to that of one row.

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

The tests set the planner's size limits to 0 as well, so that nothing is small
enough to broadcast or to merge on one worker. `test_distributed_random.py`
compares random queries of up to five steps over small files.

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
- Rows are freed as soon as no later stage reads them. In a store of 0.8 GB a query of
  SF-1 takes 6 s and did not end before.
- `RAY_oom_grace_period_s=0` has to be set where Ray starts (`lazy_dev/etl/job.yaml`).
  With Ray's default of 2 s a task waits that long each time before it may write to disk
  when the store is full.
- A partition goes to the same machine in every stage where possible, so rows
  that stay are read in place.
- `test_distributed_ray.py` runs two nodes, and removes a third one after the
  first stage. The result is right and tasks ran twice; with retries turned off
  the same query fails, so rows were really lost.
- The same with a table being written: the pipeline of `lazy_dev/etl/` went on when one
  of two nodes was killed in the middle, and its checks passed.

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

December 2026, one container with 4 cores and 15 GB. The workers share the cores
that the engine has to itself, so the difference is overhead. Every result was
equal to the engine's. `lazy_dev/etl/README.md`
has the numbers of a cluster on Azure.

| Seconds in total | Engine, 4 threads | 4 local workers | Ray, 2 nodes of 2 CPUs |
|---|---|---|---|
| TPC-H SF-1, 4 partitions | 3.7 | 5.2 | 7.1 |
| TPC-H SF-10, 8 partitions | 30.9 | 42.7 | 49.0 |
| ClickBench, 2M rows | 5.1 | 10.6 | |

- Ray adds a roughly fixed cost for each stage.
- A worker reads its whole part of a file at once, so more partitions need less
  memory. Each partition builds its own lookup for a broadcast table, so more
  partitions cost more there.
- `lazy_dev/benchmarks/count_exchanges.py` counts the exchanges planned for each
  TPC-H query at SF-100. Every node can be split; q1, q6 and q19 need no hash or
  range exchange. `cost.BROADCAST_MAX_ROWS` and `cost.MERGE_ON_ONE_MAX_ROWS` are
  guesses, and the counts depend on them.

## Not decided here

- When a query is too small to distribute.
- Index values (`preserve_index=True`).
- Skewed keys.
