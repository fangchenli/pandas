# Lazy pandas on several workers

Status, December 2026: **planning, a simulator in one process, and a runtime
on several processes of one machine**.
`ldf.explain(distributed=True)` shows how a query would be cut into stages.
`distributed.simulate.simulate` runs those stages one partition after another
to check the results, and `distributed.local.LocalWorkers` runs them on worker
processes. Nothing runs on several machines, and there is no public way to
collect a query with either.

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
| `split.py` | A node as two ordinary logical plans: a first half per partition and a second half that merges. |
| `positions.py` | A step over one partition's rows, with the columns that keep row order across partitions. |
| `summary.py` | A step whose functions read other rows: what each partition returns, how the summaries are combined, and what each partition gets back. |
| `exchange.py` | Which worker each row goes to, and putting received rows together. |
| `tasks.py` | Everything a worker does for a stage or an exchange. Both runtimes use it. |
| `simulate.py` | Runs the tasks in one process. Not used by `explain`. |
| `local.py` | Runs them on worker processes of this machine. |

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
  that ends in a sort without ties, or that is collected with
  `order="relaxed"`, would not need them; the planner does not use either yet.

## Parts of a file

`ParquetSource.pieces` (`pandas/lazy/parquet_pieces.py`) names the files and
row groups a scan reads. It is the only change the engine needed: a stage is a
normal plan whose scans are restricted to a partition's row groups. The pieces
carry the whole source's schema, because the type of an integer column depends
on whether any file has a null in it.

## Aggregates in two halves

- `sum`, `count`, `min`, `max`, `first`, `last`, `any`, `all`, `product` merge
  by themselves (a count by `sum`); `mean` from a float64 sum and a count;
  `std` and `var` from each partition's count, mean and `var(ddof=0)`, moved to
  the overall mean, which does not lose digits when the mean is large.
- Not split, so whole groups move: `median`, `quantile`, `n_unique`, sums of
  text, `sum`/`mean`/`std` of dates and durations, and **grouped `sum` and
  `product` of integers under 64 bits**. Eager returns those in the column's
  width when every group fits and in 64 bits when not, which the partitions
  cannot know. Always returning 64 bits would allow the split.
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

- CSV sources, `set_index` / `reset_index`, a range of a computed key, and an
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

TPC-H in one container with 4 cores and 15 GB, best of 2 at SF-1 and one run at
SF-10, 4 workers with 1 thread each against the engine with 4 threads. Every
result was equal to the engine's.

| | Engine | 4 workers |
|---|---|---|
| SF-1, 22 queries, 4 partitions | 3.8 s | 5.2 s (1.35x) |
| SF-10, 20 queries, 8 partitions (q3: 16) | 25.5 s | 44.4 s (1.74x) |
| the same without q5 and q21 | 21.4 s | 29.4 s (1.37x) |

The workers share the cores that the engine has to itself, so the difference is
overhead.

- **q9 at SF-10 did not finish** (out of memory). The planner expects 25 rows
  of a join that returns about as many as `lineitem`, 60 million, and
  broadcasts them. q5 and q21 move the most rows (3.2 and 4.7 GB).
- q1 at SF-10 ran out of memory beside the engine's own run, which the table's
  numbers were taken with. In a process of its own it took 2.4 s, the engine
  4.0 s. A worker reads its whole part of a file at once, so more partitions
  need less memory.
- Each partition builds its own lookup for a broadcast table, so more
  partitions cost more there: q3 took 2.0 s with 4 and 2.5 s with 16.

## The 22 TPC-H queries

`lazy_dev/benchmarks/count_exchanges.py`, planned for SF-100. Row counts were
measured by running every plan node on one machine at SF-0.1 and SF-1 and
extrapolating the growth; the first column of numbers uses the planner's SF-1
estimates with the same growth instead.

| Over all queries | Estimated rows | Measured rows |
|---|---|---|
| Nodes that could not be split | 0 | 0 |
| Hash exchanges | 45 | 59 |
| Range exchanges | 2 | 1 |
| Broadcasts | 35 | 30 |
| Gathers | 28 | 26 |
| Queries with a hash or range exchange | 15 | 19 |
| Queries where some rows carry positions | 11 | 11 |

- q1, q6 and q19 need no hash or range exchange.
- The thresholds (`cost.BROADCAST_MAX_ROWS`, `cost.MERGE_ON_ONE_MAX_ROWS`) are
  not measured, and the counts depend on them.
- **Join estimates are too low for this.** An inner join is estimated as the
  smaller input, so a join to `nation` can count as one row: q8 estimates 1 row
  where there are 365,091 at SF-1. The planner would then broadcast large
  inputs. An executor has to choose from the sizes a finished stage reports, or
  the estimates have to improve first.
- q14 and q17 carry positions only because the benchmark groups by a constant
  column to get one total.

## Not decided here

- When a query is too small to distribute.
- Index values (`preserve_index=True`).
- Skewed keys.
