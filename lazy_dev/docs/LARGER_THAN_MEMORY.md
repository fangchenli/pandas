# Larger than memory

The plan is in the Claude Doc "Lazy pandas: larger-than-memory plan". This
note records what is built, how it works, and what it measured.

## Phase 1: one budget per query, a group-by that streams and spills

**Budget** (`pandas/lazy/backends/budget.py`). `collect(memory_budget=...)`
or the option `compute.lazy.memory_budget` take bytes or a size such as
`"2GB"`. The default is 60% of the memory free when the query starts
(`MemAvailable`). The budget lives on `ExecutionContext.memory_budget`.
Operators that keep state reserve bytes from it (`reserve` / `release`) and
spill when it says no. It owns the query's spill folder, which is removed
when the query ends, also on errors. Arrays are counted by their buffers.

**Streaming a scan into a group-by** (`engine/pipeline.py`,
`physical/groupby_stream.py`). A pipeline that starts at a Parquet or CSV
scan and ends at a group-by whose aggregates are plain `Call(FieldRef)` no
longer joins the scan's batches into whole columns. The trailing
`Materialize` is skipped. The group-by gets a `StreamedBatches` input, a
one-pass iterator made on its own thread (`read_ahead`, two batches
ahead), so the scan and the operators above it run while the group-by
works on the batch before.

**Reading row groups** (`PhysicalParquetScan._row_group_batches`). Such a
scan (`stream_rows` set) is read as tasks of whole row groups of about
`stream_rows` rows. Up to a thread per core read side by side, each with
`ParquetFile.read_row_groups(use_threads=False)`, and each converts its
rows to engine arrays and applies the predicate there. Row groups the
predicate rules out by their statistics are skipped. The Arrow dataset
scanner reads ahead as fast as it decodes, and held 4.1 GB on q1 at SF-10;
this way holds about the batches in flight. `stream_rows` is 1M rows,
or fewer when ten batches would pass a quarter of the budget.

**Two routes.**

- Every aggregate merges from a small state (sum, count, min, max, first,
  last, any, all, product, and the mean of NumPy numbers): each batch is
  aggregated alone by the in-memory group-by, and the partial tables are
  merged by the same group-by with the merge functions. The result types
  are those of the in-memory group-by, since each merge function keeps
  its input's type. A mean is a partial sum and count.
- Otherwise (median, quantile, n_unique, std and var, or a first batch
  whose partial table is more than half its rows) the rows of the columns
  read are kept.

**Spilling.** Past half the budget, partial tables are first merged into
one. If that still does not fit in a quarter, the state is split by a
64-bit hash of the group keys (`key_hashes`: -0.0 and 0.0, every NaN and
every missing value hash alike, whatever the batch) into 64 Arrow IPC
stream files, and later batches are appended to them. Each part holds
whole groups and is finished alone by the in-memory group-by. A part still
over the cap is split again by the next 6 bits of the hash. Each group
carries the first input row it was seen at, so the result keeps the
first-appearance group order of the in-memory paths.

**Found on the way.** `numexpr_fusion.can_fuse_expression` used a closure
that called itself. Such a closure is a reference cycle, and it held each
batch's arrays until the cyclic garbage collector ran: 2.5 GB on a
streamed SF-10 scan. It is now a module function. The morsel scheduler's
`build` had the same shape and is now a loop.

## Measured (TPC-H SF-10 from Parquet, 4 cores, 16 GB, fresh process per query)

| | before | `memory_budget="2GB"` | Polars |
| --- | --- | --- | --- |
| q1 time / peak | 5.4 s / 9.9 GB | 3.5 s / 1.2 GB | 2.5 s / 0.6 GB |
| q6 time / peak | 0.9 s / 1.0 GB | 1.1 s / 0.8 GB | 0.3 s / 0.2 GB |
| q13 peak | 4.1 GB | 1.6 GB | 0.9 GB |
| q18 peak | 5.3 GB | 4.0 GB | 1.9 GB |
| sum of the 22 peaks | 79.4 GB | 62.1 GB | 18.5 GB |

All 22 answers match DuckDB's. What is left above 2 GB is joins: their
build and probe sides are still whole (phase 2).

## Tests

`pandas/tests/lazy/test_memory_budget.py` runs group-bys of a Parquet file
at budgets of 64 KB to 1 GB (every key type, both routes, filters, sorts,
the index kept, a filter on the result, top-k, global aggregates, no rows,
Arrow storage) against the same query over the frame in memory, and
checks that spilling happened where it must and that the spill files are
gone after.
