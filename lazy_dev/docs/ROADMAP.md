# What is missing

As of December 29, 2026. What was tried and did not pay is in the documents of each part;
the plans and standings of 2026 are in the history of this file
(`git show cc5ef4b4e3:lazy_dev/docs/ROADMAP.md`).

## Operations

| Missing | Note |
|---|---|
| `pivot` | its columns depend on the data, so a plan cannot know them |
| `explode`, `unnest` | columns of lists and structs are only passed through |
| `interpolate`, `update`, `merge_sorted`, `gather` by row numbers | |
| `map_batches` and Python functions in an expression | `pipe` works on the query; capture runs user code eagerly |
| windows of calendar months in `group_by_dynamic` | fixed lengths only |
| `scan` of JSON | raises `NotImplementedError` |
| frames with two columns of one name | raise a clear error |

SQL: [SQL.md](SQL.md) lists what is refused.

## Engine

- **Python objects** (decimals, mixed columns) go through pandas, on one thread.
- **An engine kernel** for as-of joins and windows by time, which use pandas' own.
- **Partitioned folders** (`year=2026/`): the columns in the path are not read.
- **Small frames.** A query costs about half a millisecond to plan and start. A single
  filter is faster than eager pandas only from some hundred thousand rows on; a group-by
  or a join is about level at 1,000 rows.
- **More than 8 threads** help little: short steps on one thread lie between the long ones.
- **What is still read whole**, see [LARGER_THAN_MEMORY.md](LARGER_THAN_MEMORY.md).
- **Several machines** ([DISTRIBUTED.md](DISTRIBUTED.md)): run in one process and in
  containers on one host, not yet on a cluster.

## Waiting for others

Gaps in Arrow, pandas and other libraries, with what each would give:
[ARROW_GAPS.md](ARROW_GAPS.md) and the tracker in `upstream/`. The largest is Arrow's
decoding of Parquet: 55 to 85% of the processor time of a query on files.

## Before it could be more than a prototype

- Names: `pandas.lazy`, `col`, `collect` and the options are placeholders.
- The type rules in [EAGER_DIFFERENCES.md](EAGER_DIFFERENCES.md) need a decision by the
  maintainers, as does the default order of rows.
- The size of the code: see [PROPOSAL.md](PROPOSAL.md).
