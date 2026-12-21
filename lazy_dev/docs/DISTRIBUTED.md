# Lazy pandas on several workers

Status, December 2026: **planning only**. `ldf.explain(distributed=True)` shows
how a query would be cut into stages; nothing runs distributed.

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

Exchanges are `hash`, `range`, `broadcast`, `gather`, and `summary` (rows stay;
a few values per partition go to the coordinator and back, for running totals,
shifts and whole-column aggregates). A node without a strategy runs on one
worker with every row, and `explain` says so.

Rules an executor has to keep:

- All hash exchanges of a query make the same number of partitions, and hash a
  canonical value, so that keys that compare equal across dtypes meet. The
  spilling join has such a hash (`backends/spill.py`).
- An exchange marked "with row positions" has to restore eager's row order.
  (partition number, position in the partition) is enough.
- An input whose unmatched rows are in the result is never broadcast.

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
