# Larger than memory: the log

How it works now is in [../LARGER_THAN_MEMORY.md](../LARGER_THAN_MEMORY.md). This file keeps
what each change measured and what was tried, by topic; a later section may replace what an
earlier one says.

The plan is in the Claude Doc "Lazy pandas: larger-than-memory plan". This
note records what is built, how it works, and what it measured.

## Phase 1: one budget per query, a group-by that streams and spills

**Budget** (`pandas/lazy/backends/budget.py`). `collect(memory_budget=...)`
or the option `compute.lazy.memory_budget` take bytes or a size such as
`"2GB"`. The default is 60% of the memory free when the query starts
(`MemAvailable`; in a container with a limit what that leaves, where all cached
files count as free: until December 29 those read more than once did not, and a
repeated query had half the budget, TPC-H q21 at SF-10 2,150 ms and not 1,300). The
budget lives on `ExecutionContext.memory_budget`.
Operators that keep state reserve bytes from it (`reserve` / `release`) and
spill when it says no. It owns the query's spill folder, which is removed
when the query ends, also on errors. Arrays are counted by their buffers.

**Streaming a scan into a group-by** (`engine/batches.py`,
`physical/groupby/stream.py`). A pipeline that starts at a Parquet or CSV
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

## Phase 2 (first part): the largest table streams through a join chain

**Which table** (`physical/join/stream.py`). A join chain whose output
order is not needed (`order_free`) and whose largest base is a Parquet
scan decoding to more than a quarter of the budget reads that base in
batches (`stream_slot`; the choice is made once per node and kept on the
budget). Every other base is built once into its lookup and kept
(`KeptTables`, reached through `engine_entry.kept_tables`); each batch runs
the chain with that base forced as the root and the kept lookups as its
children. The inner-join result is the union of the per-batch results.
Text columns the chain codes are coded with one dictionary for all
batches (`_shared_codes`), and columns of the streamed base are not coded.

**Where the batches go.** If a group-by follows, it takes the chain's
result batch by batch (`StreamedBatches` from `NodeSink.finalize`, the
same input a streamed scan gives). Otherwise the parts are joined.

**Order seen only through a sort.** A chain was kept in order when a
sort above it could have equal keys, since the order of tied rows is
then the join's. Now such a chain runs order-free, and the sort or top-k
checks its output for two adjacent equal keys (`check_ties`). If it finds
any it raises `TiesSeen`, and `execute_as_pipelines` runs the query again
with every chain keeping its order. Top-k checks row k+1 too. TPC-H never
reruns.

**Group-bys with many groups.** The streamed group-by's 64 parts now live
in memory as arrays, partitioned by the key hash with `groupsort_indexer`.
Past the budget each part is first aggregated into a partial table
(`_compact`, in parallel); only when that saves too little do the parts go
to disk. When nothing above sees the group order (`order_free`, set by the
decision layer: a sort on unique keys, another aggregate, a constant
group key), no first-row column is kept. The key hash moved to Cython
(`splitmix_i8`, `splitmix_inplace`).

TPC-H SF-10 at `memory_budget="2GB"`, all 22 answers match DuckDB's:

| | phase 1 | phase 2 so far |
| --- | --- | --- |
| sum of the 22 peaks | 62.1 GB | 35.7 GB |
| total time | 46.6 s | 42.2 s |
| q9 / q10 / q17 peak | 4.9 / 4.4 / 5.5 GB | 2.4 / 1.9 / 1.9 GB |
| q21 time / peak | 5.1 s / 4.6 GB | 6.2 s / 2.6 GB |

Then, for the three still above 2.5 GB:

- **Distinct of a large scan** (q4): a distinct whose Parquet scan decodes
  to more than a quarter of the budget takes its batches, holds them to a
  quarter of the budget, makes them distinct and goes on
  (`PhysicalDistinct._execute_streamed`). Keeping the first row of each
  is decomposable, so the rows and their order are the same. Under a
  larger budget it reads whole as before (streaming gains memory, not
  time).
- **Group order checked by ties** (q18): a group-by whose group order shows
  only through a sort that could tie runs `order_free`, as a join chain
  does, and the sort checks for ties.
- **The streamed group-bys share one cap**: half the budget for all of
  them together (q21 runs two side by side).
- **Finished inputs are let go**: a sink's result is handed to the one
  pipeline that reads it and not kept (`NodeSink.take`), and its inputs
  are dropped once it has run.
- **The C heap is trimmed**: under a budget the user set, `malloc_trim`
  runs after each pipeline and after each streamed chain batch
  (`budget.trim_heap`). glibc kept about 1 GB of freed arrays in its
  arenas at the start of q21's last pipeline.
- **No row numbers for nothing**: a Parquet or CSV scan read whole no
  longer builds its row index when nothing reads it
  (`ExecutionContext.source_index_read`), as the in-memory scan already
  did (184 MB in q9's chain inputs).

| `memory_budget="2GB"` | phase 1 | phase 2 |
| --- | --- | --- |
| sum of the 22 peaks | 62.1 GB | 31.8 GB |
| largest peak | 9.9 GB (q1) | 2.25 GB (q9) |
| q4 / q18 / q21 peak | 3.3 / 4.0 / 4.6 GB | 1.5 / 2.1 / 2.1 GB |

Every query is now within the budget plus 25%. The build sides of joins
are still whole; a join whose built tables pass the budget is next.

## Phase 3: sink_parquet and the external sort

**`LazyFrame.sink_parquet(path, memory_budget=..., row_group_size=...)`**
runs the plan with a `BatchSink` in place of the collect sink
(`engine/pipeline.write_as_pipelines`, `planning/run.write_physical_plan`).
The last pipeline hands it batches where it can: a file scan through
row-wise operators (Parquet read in row-group tasks), a join chain whose
largest table streams, a sort that merges spilled runs. Anything else
gives its result whole, written in row groups. Batches become frames
(`arrays_to_dataframe`, as collect makes them), then Arrow tables, which
are encoded on other threads while the query makes the next (see "Writing
Parquet on all threads"). No sort checks for ties in this mode: rows already
written cannot be taken back, so join chains keep their order where a
sort could see it. The row index is not written.

**External sort** (`physical/sort/stream.py`). A sort read batch by batch
(the last pipeline of a sink) holds batches to 15% of the budget, sorts
them stably and writes them as an IPC file of blocks: a run. (Most sorts now
split the rows by ranges instead: "Sorts by ranges of the key".) One run is the
result. More are merged (see "Sorts of wide tables" for how). Run files are
removed as the sort ends.

`trim_heap` also asks Arrow's allocator to give back unused memory
(`release_unused`): q2 at 2 GB went from 1.26 to 0.93 GB at the same
time.

## Phase 4: TPC-H SF-50 on a 16 GB machine

SF-50 from Parquet (17 GB of files, about 50 GB as frames; lineitem 300M
rows), the default budget (60% of the free memory, about 9 GB), each
query in a fresh process, answers checked against DuckDB's:

| | lazy | Polars |
| --- | --- | --- |
| right answers | 22 of 22 | 22 of 22 |
| total time | 266 s | 139 s |
| sum of the 22 peaks | 104 GB | 58 GB |
| largest peak | 12.5 GB (q9) | 11.8 GB (q21) |

Two fixes made every query finish:

- q21 was killed for lack of memory. The heap is now trimmed under the
  default budget too, whenever the process holds more than half the
  budget (`MemoryBudget.trim`; reading the resident size costs 7 us), not
  only under a budget the user set. q21: 33 s, 10.9 GB.
- A streamed chain batch is sized to 15% of the budget (was 25%): the
  joins of each batch make several copies of it. q9 at SF-50 13.6 ->
  12.5 GB; at SF-10 under 2 GB, 2.05 -> 1.75 GB for about 5% more time.

Where lazy is far behind Polars in time is the scan-heavy queries (q6,
q12, q14, q15, q19: 3 to 7 times): under the default budget they read
lineitem whole, which is what they did before this work.

## Phase 4: ClickBench from Parquet

The first 20 ClickBench files (20M rows, 2.4 GB as one normalized
Parquet file; about 15 GB as a pandas frame), each query in a fresh
process at the default budget, against DuckDB's answers. Two wrong
results from phase 1 were found and fixed:

- the mean of a 64-bit integer column (q4, UserID) was a partial sum per
  batch, which wrapped; such means now keep their rows (`_plan`);
- a `date32` column compared with a `Timestamp` (q37 to q43) failed when
  the predicate was tested on the converted batch (eager refuses that
  comparison); such a batch is now filtered by Arrow, as the dataset
  scanner did (`_kept_rows`).

| | lazy | Polars |
| --- | --- | --- |
| right answers | 43 of 43 | 43 of 43 |
| total time | 51.6 s | 17.7 s |
| geomean, lazy / Polars | 3.2 | |
| largest peak | 4.9 GB (q29) | 2.8 GB |

Every query stays well within memory, but from Parquet lazy is 3.2 times
Polars (in memory it is about 1.3 times): reading and converting the
columns is the gap, not memory.

### Read speed round

What the time went to, and what changed:

- **Whole queries ran twice.** The tie check of phase 2b made every
  group-by under a sort `order_free`, and the sort raised `TiesSeen` on
  ties, rerunning the query, even where the group-by ran in memory and
  kept its order (q33 6.5 s, q40, q32). The sort now checks only when a
  group-by below did drop its order as it ran
  (`PhysicalSort.tie_sources`, `PhysicalHashAggregate.order_dropped`,
  one flag shared by the node's copies).
- **Pieces or whole.** A group-by over a scan that fits in a quarter of
  the budget takes batches only when its groups are few: at most 1% of
  the rows of a sample of the file's first row group
  (`PhysicalParquetScan.group_sample`, `_few_groups`), or some more, if other
  row groups have the same ("Group-bys with few groups"). Few groups shrink
  each batch to a small partial table and reading and grouping overlap
  (TPC-H q1: 2.6 s against 4.7 read whole); many groups barely shrink, and
  the in-memory group-by over the whole input is faster (ClickBench q33,
  q19, q22: about twice), but for many rows by keys that one table takes
  ("Many groups in no order"). A distinct chooses in the same way ("Distinct
  rows that repeat").
- **Substring filters.** Arrow's `match_substring` is about 25 times
  slower than the engine's kernel (3.5 s against 0.14 for 20M URLs). A
  whole read whose predicate looks for a substring reads and tests each
  row group as its own task (`searches_text`); the late read for a top-k
  tests it on converted columns too.
- **Joining chunks.** `ChunkedArray.combine_chunks` copies on one thread:
  1.6 s for the titles and URLs. `backends/arrow/chunks.one_chunk` copies
  each chunk's values, offsets and validity into place on all cores
  (0.45 s).
- **No row numbers nobody reads**: a whole read no longer makes the 20M
  row index only to drop it (60 ms).
- **Top k of nearly tied values**: `np.partition` took 1.2 s on 20M
  counts of 1 with a few 2s; a heap of k takes 0.09 s
  (`numpy_select_k`).

Found on the way, a wrong result: a Parquet scan whose filter was pushed
into it numbered the kept rows 0, 1, 2... where eager (read, then filter)
keeps their place in the file, seen after `reset_index`. With the index
read, row groups are now read and tested with each row numbered from its
row group's first (`_numbered_batches`).

| | before | after | Polars |
| --- | --- | --- | --- |
| total time | 51.6 s | 33.3 s | 17.7 s |
| geomean, lazy / Polars | 3.24 | 2.45 | |
| within 2x of Polars | 7 of 43 | 12 of 43 | |
| sum of peaks | 57.9 GB | 59.8 GB | 28.5 GB |

TPC-H SF-10 at the default budget: 37.1 s (was 38.3), at a 2 GB budget
all 22 right, sum of peaks 28.5 GB (was 30.2).

Then: the scan opens its dataset once a query (`opened`, ~5 ms a time,
3 or 4 times a query), the group sample reads the first 64K rows only
(`iter_batches`), and a whole read that tests its own predicate gives
each task about 512K rows of row groups (`_TASK_ROWS`; TPC-H orders has
122 groups of 123K rows). ClickBench from Parquet: 29.9 s, geomean 2.13x
Polars, 17 of 43 within 2x.

What is left is mostly not the read. Running each query on its columns
already in memory: lazy's compute at 20M rows is the larger part of the
gap on the text queries (q23 in memory 2.5 s against Polars 0.44; q34
1.75 s against 1.27), and Arrow decodes text columns more slowly than
Polars' reader (Title 1.1 s). In this dev build each fresh process also
compiles the engine modules it imports first (~20 ms a query).

### Numbers read in place

Where the time of a whole read went (December 25, 2026): not to decoding. Arrow takes
2 to 14 ns of CPU a number, within about 1.3 times Polars (prices 21 against 11).
What came after it cost as much again or more: the chunks Arrow makes were joined
into one array, which was copied once more, on one thread, for the result. And each
query opened the file several times, 15 to 40 ms.

- **Read in place.** Each thread decodes about 256K rows of row groups and
  writes them to their place in one array (`PhysicalParquetScan._read_numbers`):
  number and naive timestamp columns of files read whole, from 1M rows. Peak memory
  of such a read halves.
- **Results that are ours are not copied.** What a plan over files returns is
  copied only where columns share memory, cannot be written to or are a small part
  of a larger block (`convert._alone_in_memory`), and then on all threads.
- **File facts are kept** between queries (`backends/parquet_files.kept`): footer,
  schema, statistics, dataset. They are read again if the file's inode, size or times
  change, and not kept for files changed in the last 2 seconds, directories or remote
  paths.
- **Unread columns.** Below a `reset_index`, `set_index` or grouped `head`, a scan
  read all columns of the file even if a `select` in between took a few
  (`ProjectionPruning`).

Reads of whole columns, 20M ClickBench rows and TPC-H SF-10, ms:

| | before | after | Arrow alone | Polars |
| --- | --- | --- | --- | --- |
| region, resolution width | 153 | 65 | 55 | 27 |
| user ID | 154 | 53 | 49 | 28 |
| ship date, quantity (60M) | 705 | 148 | 116 | 94 |
| extended price (60M) | 561 | 243 | 254 | 168 |
| customer key, total price (15M) | 252 | 132 | 113 | 83 |
| URL | 757 | 657 | 536 | 334 |
| ship mode (60M) | 578 | 446 | 317 | 70 |

The smallest query over the line items (scan, five rows) 37 to 3 ms from the second
on. Benchmarks, new code off and on in turn: TPC-H SF-10 33.5 to 28.1 s (q18 1.92 to
1.18, q9 3.27 to 2.44, q17 2.73 to 1.96), ClickBench 26.7 to 25.3 s; no query slower.

Tried, no gain: another memory allocator.

### Texts of few values read as codes

For text Arrow's decoding is the gap: it appends one value after the other to a
builder, 1.3 s of CPU for 60M ship modes whose codes it reads in 0.1 s. A text column
read whole whose file has dictionaries of at most about a byte a row is now read as
codes (`PhysicalParquetScan._read_few_texts`), and `coded_text.texts_of` adds up the
sizes of the texts and writes them on all threads, straight to their place. Sorts and
filters that carry codes write their texts with it too (`text_codes.py`).

Columns read whole, old and new in turn, ms (December 25, 2026):

| | before | after | Polars |
| --- | --- | --- | --- |
| ship mode (60M) | 552 | 221 | 75 |
| return flag, line status (60M) | 799 | 392 | 150 |
| order priority (15M) | 151 | 71 | 21 |
| phone model (20M) | 110 | 79 | 29 |
| clerk (15M, 10,000 values) | 204 | 189 | 35 |

ClickBench and TPC-H take the same time as before: their group-bys and filters
already read such columns as codes. Polars keeps 16 bytes a row that point to the
texts of the dictionary; pandas' strings hold every text, which has to be written.

Tried and dropped:

- **An own decoder for text pages** (page headers, runs and packed codes, plain
  texts; Arrow only unpacked the pages). Right on eight benchmark columns, but
  long texts gained little: URLs 657 to about 500-550 ms, comments 440 to 380-430.
  Not worth 870 lines that read a file format. Arrow stays the only Parquet reader.
- **Long texts from small tasks**, written in place as numbers are: the same time as
  now.

Not where a row group of the file has the text in a delta encoding (Parquet version 2;
DuckDB and Java writers use them where a dictionary does not pay): Arrow raises when
asked for codes of such pages, so the column is read as plain texts in all row groups
(`parquet_files.reads_as_codes`, `test_parquet_v2.py`).

### The filter's columns first

A filtered scan was read by Arrow's dataset scanner, which decodes every
column and then filters them all. `physical/scan/parquet_filter.py` reads each task
of row groups in two steps: the columns the predicate tests, then, at the rows
it keeps, the others. Row groups without such a row skip the second step.

- **Text as codes.** A narrow dictionary-coded text column (under 3 bytes a
  row in the footer) is read as Arrow dictionary codes. A condition on it alone
  is tested once per value and looked up by code (`codes_mask`). Decoding
  `l_shipinstruct` as text took 380 ms at SF-10, as codes 42 ms.
- **The engine's kernels.** The other conditions run through the same ordered
  conjuncts as an in-memory filter (`fused.kept_rows`), on one thread per
  task. Conditions on a `date32` column stay with Arrow's filter.
- **Few row groups.** With fewer tasks than cores a row group is a task, its
  columns are decoded side by side and the kernels may use the other cores.
- **What is left is decoding.** Snappy pages of `l_partkey` and
  `l_extendedprice` take 0.22 s each on four cores (Polars: 0.15 s).

| | before | now |
| --- | --- | --- |
| TPC-H SF-10, 22 queries, default budget | 35.7 s, peaks 62.3 GB | 31.1 s, 55.2 GB |
| the same at 500 MB | 62.0 s | 49.4 s |
| q6 / q12 / q14 / q19 | 0.92 / 1.59 / 1.07 / 2.27 s | 0.67 / 1.17 / 0.85 / 1.23 s |
| ClickBench, 20M rows, 43 queries | 27.8 s, 61.5 GB | 26.8 s, 58.8 GB |

ClickBench q37 to q43 read two row groups and are 10 to 30 ms slower.

Two wrong results older than this were found by random filters: a categorical
column scanned from Parquet came back as all missing (the plan took the empty
schema's categories for the column's), and a NaN in a `Float64` column
compared as a value.

### Rows kept by the keys of a join

Most joins keep few rows of a large file. Reading a fact table of TPC-DS whole took 60 ms
where Arrow decodes it in 34: the rest went into writing rows to memory that the join
then dropped (December 27, 2026).

- **Read last.** The inputs of a join that are Parquet scans of 200K rows or more, read
  whole or in batches, run after the others (`engine/key_filters.py`), the smaller ones first. Each
  gets the keys that the inputs next to it have (`physical/scan/key_filter.py`), without
  those of rows that have no match behind them: the items of a brand, the days of a
  month. Inner joins and semi joins, and the right table of a left or anti join.
- **A table of bytes** between the least and the greatest key says which are there. The
  threads that read the file look the keys up as they decode them, before the filter of
  the scan and the other columns. Missing keys match, as in every join.
- **When.** The share of the rows kept is guessed as the number of keys over the range
  of the column in the statistics. A key counts if that is at most 0.7, and all together
  must be at most 0.25: above that, reading the columns whole is as fast.
- **Row groups** without a key between their least and greatest value are not read. So
  are those that a comparison in the filter rules out, where the column has missing
  values too (`physical/scan/row_groups.py`): Arrow before 27 reads all of these.
- **Keys for row groups only** (`group_filters`, December 28). A file in the order of its
  days is cut by its row groups, and its days need not be looked up as well. A key that
  leaves out a tenth of the rows this way is always compared with the statistics; only
  what is left of its share counts for the rule above.
- **Keys behind keys** (December 28). The keys of a table are first cut to its rows with a
  match in the tables joined to it, by numbers or by texts: the customers of q54 by the
  counties of the stores, 390 to 270 ms.
- **A file named twice** is read once for both (`physical/scan/shared_reads.py`), but not
  by a join with a file at most a tenth as long whose keys leave less of the row groups
  than its part of that read: TPC-DS q32 at scale 10 needs 90 of 1,800 days in both, 155
  to 50 ms.
- **A table without rows** (December 29). The small files next to a shared one run first.
  If one has no rows left, nothing of the large file is read: q61 545 to 70 ms.
- **A file read whole after all** (December 29). Whether a file is too big to read whole is
  decided by all its rows. Where the keys of the other tables leave so few row groups
  that these fit, the join takes it whole (`read_whole_after_all`): TPC-DS q22 740 to
  575 ms, q39 290 to 160.
- **Columns that only the filter reads** (December 29) are not cut to the rows kept
  (`planner._without_tested`, `ParquetInfo.tested`). And a condition on texts of few
  values is tested once for all threads, not once by each that comes at the same time.
- **A table that is read in batches** is cut too, unless another table is split by key.
  And the joins between the tables before it run once, not for every batch, where the
  morsels would not take them with it (`chain_batches`).

TPC-DS at scale 10 from files (4 cores, ms, before and after, DuckDB on the same files):
q72 8,500 / 690 / 410, q39 980 / 350 / 190, q82 820 / 240 / 190, q37 780 / 160 / 140,
q21 840 / 140 / 70, q22 1,130 / 530 / 540. All 99: 62.5 to 48.0 s, DuckDB 44.5. A part of
that comes from the number of different texts (OPTIMIZER.md, "Estimates").

Not done: Arrow cannot skip rows within a row group, so all rows of a column are decoded
if one is kept (`upstream/AG31-arrow-parquet-row-ranges.md`: skipping would save half of
that at best, and nothing at 2 rows in 100). What DuckDB leaves out is mostly row groups,
as we do; `dg.py` in the project folder shows both. For q17 and q25 it was the order of the joins
(`FewKeysFirst` in OPTIMIZER.md). A read shared by two tables, or rows with their labels,
are read as before.

The same day, for all scans: numbers with missing values, texts and booleans go to the
engine's arrays without a DataFrame in between. A filter that keeps nearly all rows
does not copy the texts. Conditions on several text columns of few values are tested
once for each combination. The types of a file's columns are kept between queries. The
size of a key's dictionary in the file tells that a group-by has many groups, without a
sample.

All queries from files, in ms (4 cores, least of several runs, old and new in turn,
equal results):

| | before | after |
|---|---|---|
| TPC-DS, scale 1 (99 queries) | 16,629 | 12,753 |
| ClickBench, 2M rows (43 queries) | 3,401 | 3,078 |
| TPC-H, scale 1 (22 queries) | 2,793 | 2,500 |
| TPC-DS q9, q28 (one read) | 1,047, 561 | 186, 107 |
| TPC-DS q21, q39, q48 (keys) | 137, 154, 260 | 35, 56, 136 |

The same suites on tables in memory did not change. TPC-H q9 and q21 are about 8%
slower. In q9 the filtered lineitem has fewer rows than orders, so the chain of joins
starts from orders. Starting from the table with the most joins instead saves 25 ms there,
but makes TPC-H q3, q10 and q18 in memory 3 to 4 times as slow.

### First rows, few rows and samples

ClickBench from files, 10M rows on four threads, was 1.6 times Polars' time (December 28,
2026). Decoding takes Arrow about as long as Polars; the rest of the gap had other causes.

- **First rows of a sort** (`physical/scan/first_rows.py`). The ten earliest rows need only
  the row groups that start early enough. The scan below a top-k reads the sort key of the
  row groups whose statistics begin first (a quarter of the rows at most), takes the tenth
  value, and leaves out every row group that begins after it. Ties stay, so the rows and
  their order are those of the whole read. Numbers, dates and times; not where the row
  numbers of the file are read.
- **Few rows** (`ParquetRows._read_few`). The other columns of up to 1,000 rows are read
  batch by batch, a few columns a task, and only as far as the last row wanted. Arrow
  cannot skip to a row (AG31 in `upstream/`).
- **Samples.** What decides between batches and a whole read (`few_groups`, `many_rows`)
  read its row groups one after the other, up to 150 ms a query. They are read on threads,
  and not at all where the statistics leave less than a quarter of the file.
- **Texts without the empty ones** (`parquet_filter._without_empty`). After `URL != ""` the
  texts kept lie one after the other in memory: only their ends are written, no text is
  copied.

| ms, old and new in turns, best of 15 | before | now |
| --- | --- | --- |
| 43 queries, one run | 10,564 | 9,915 |
| typical query (geometric mean) | 105 | 95 |
| q25 / q27 | 129 / 135 | 67 / 66 |
| q37 / q38 / q39 / q40 | 190 / 122 / 164 / 230 | 112 / 68 / 85 / 167 |
| q28 / q29 | 432 / 1,241 | 371 / 1,149 |

TPC-H from files takes as long as before. Largest gaps left: q34 and q35, which group by
URL (1.6 times Polars). 18 of the 20 row groups hold it as plain texts, and a quarter of the
time goes to the hash table by which Arrow makes codes of them. Reading them as texts takes
as long: then our own table takes every row. A count that reads the
cheapest column instead of `WatchID` gains 1 to 4%, so it was left.

**TPC-DS q13 and q27** (December 29) had the largest gaps to DuckDB. Four fifths of their
CPU time is Arrow's decoding of 28.8M rows: in q27 that alone takes more CPU than all that
DuckDB does. Of the rest, a part was saved: the two points above on filter columns and on
conditions, the first rows by a text with missing values (KERNELS.md) and the filling of
missing values by words of 64 bits. At scale 10, before and after: q13 715 to 660 ms, q27
525 to 470, q7 485 to 450, q26 110 to 95; ClickBench q43 26 to 19. All 99 queries take
about as long as before.

### Join lookups at SF-50

q9 at SF-50 peaked at 12.5 GB at the default budget (9.8 GB here): the
streamed chain keeps the other tables' lookups, and orders' (75M keys)
was a 4.3 GB hash table, partsupp's (40M two-part keys) 2.1 GB. A lookup
now addresses its keys directly while the int32 positions take less memory
than the hash table would (`_dense_limit`: orders 1.2 GB), and a hash
table of 16M keys or more takes one and a half slots a key instead of two
(`_LEAN_HASH_MIN_KEYS`: partsupp 1.1 GB). q9: 7.2 GB (Polars 6.9), 19.7 s
to 13.0 s.

| TPC-H SF-50, default budget | before | after | Polars |
| --- | --- | --- | --- |
| right answers | 22 | 22 | 22 |
| total time | 266 s | 206 s | 139 s |
| sum of peaks | 104 GB | 98 GB | 58 GB |
| largest peak | 12.5 GB (q9) | 8.2 GB (q21) | 11.8 GB (q21) |

Every query now stays under the budget. The kept lookups are still held
whole: a budget smaller than them (q9 keeps about 4.4 GB) is exceeded,
which would take partitioning the chain by key (a grace join).

### Tables that do not fit: joined part by part

What a streamed chain keeps, every table but the streamed one and their
lookups, had no way to disk. Now the large ones are split by key
(`physical/join/memory.py` decides, `physical/join/split.py` runs it).

**When.** Before any data is read the size of each kept table and its
lookup is worked out from the Parquet footers: row count, column widths
(`PhysicalParquetScan.held_size`), and the keys' min and max for the lookup
(`key_range`, `jointree.lookup_bytes`). A filtered table counts as if it
kept every row. If the sum may pass half the budget (`KEPT_SHARE`), the
large ones that the streamed table probes itself, by integer keys, are
handed over batch by batch (`split_tables`). They stay in memory until they
are really seen not to fit, so a query whose filters leave little pays about
nothing.

**How.**

1. Each such table goes to 64 temporary files by its key: by equal ranges
   of the key when the keys fill their range (a part's lookup then still
   addresses its range directly), else by a hash.
2. The tables' sizes are now known. Each is cut into 1, 2, 4, ... 64 groups
   of files, the largest first, until one group of each fits 30% of the
   budget. One that needs no cut is kept like the others.
3. The streamed table is written to one file for each combination of groups
   (at most 128). Rows that the kept tables, or a filtered split table, have
   no match for are dropped first (q9: 300M rows, 16M written).
4. The chain runs once for each combination, unchanged: those groups are its
   tables, that file its batches. The other tables' lookups stay
   (`KeptTables.renew` replaces one table's).

Measured (all answers right):

| | not split | split |
| --- | --- | --- |
| q9, SF-50, `memory_budget="4GB"` | 22 s / 5.9 GB | 22 s / 2.8 GB |
| q9, SF-50, `memory_budget="2GB"` | | 32 s / 1.5 GB |
| q9, SF-50, default budget (not cut) | 12 s / 6.9 GB | 13 s / 6.8 GB |
| q9, SF-10, `memory_budget="1GB"` | 3.6 s / 1.5 GB | 5.5 s / 0.8 GB |

TPC-H SF-10 at a 500 MB budget: all 22 right, the largest peak 1.5 GB
(q18).

**Joins of two tables.** An inner join on integer keys with a file scan too
big to read whole (`join.memory.fits_whole`) is planned as a chain of one
step, so it streams and splits in the same way. A table streams from a quarter of the budget by
its decoded size, or half by the size its columns take in memory (dictionary
coding can hide most of that).

| | before | now |
| --- | --- | --- |
| q12 / q14 / q19 peak, SF-10, 500 MB budget | 1.20 / 1.25 / 1.33 GB | 0.41 / 0.51 / 0.48 GB |
| q14, SF-50, default budget | 10.7 s / 4.8 GB | 5.8 s / 2.2 GB |
| q19, SF-50, default budget | 17.5 s / 5.5 GB | 12.0 s / 2.7 GB |
| q12, SF-50, 2 GB budget | | 12.0 s / 1.4 GB |

**Not split:** a join whose row order is seen, tables below another table
in the join tree, and tables in memory. Some of these still stream, and all but
inner joins split in their own way (next sections).

**Next to Polars 2.2** (its streaming engine, the default since 2.0; TPC-H
SF-10 from Parquet, 4 cores, fresh process a query, all answers right; its
budget set with `POLARS_OOC_MEMORY_BUDGET_MB`):

| | lazy pandas | Polars 2.2 |
| --- | --- | --- |
| default budget: total time / largest peak | 31.1 s / 7.6 GB | 20.1 s / 3.7 GB |
| 500 MB budget: total time / largest peak | 49.4 s / 1.4 GB | 37.0 s / 1.3 GB |

### Left, semi and anti joins, and joins whose order is seen

These give their rows in the left table's order, so the result is that of
the left table's batches one after the other (`physical/join/side.py`,
`join.memory.streamed_sides`).

- **The left table streams** when it is a Parquet scan too big to read whole,
  or the result of a join that streams. The right table is held with one
  lookup of its keys, built once and probed by every batch
  (`HeldSide`, `jointree.KeyLookup`). A semi or anti join on one key keeps a
  byte per value of the key's range instead (`KeyMembers`).
- **A large right table of a semi or anti join** is not held at all. Its
  batches are marked in a byte table over the range the footers give, when
  that takes at most a fifth of the budget.
- **An inner join or chain whose row order is seen** streams its first table,
  if that is the one too big to read whole. Each batch's rows are put in the
  order of the joins as written (`restore` in `run_chain`).
- A projection that only leaves out or reorders columns no longer keeps the
  scan below it from streaming.
- A filter above a streamed join runs on each batch before they are joined.

`lineitem` on the left, `part`, or the urgent `orders`, on the right; for
the last but one, `orders` on the left and late `lineitem` rows on the right:

| SF-10, 500 MB budget | before | now |
| --- | --- | --- |
| left join into a group-by on text | 4.7 s / 4.9 GB | 6.3 s / 0.5 GB |
| semi join into a group-by | 1.1 s / 3.1 GB | 1.3 s / 0.3 GB |
| anti join into a group-by | 1.4 s / 3.1 GB | 2.2 s / 0.4 GB |
| left join, few rows kept in order | 2.1 s / 3.6 GB | 2.5 s / 0.3 GB |
| semi join with the large table right | 1.6 s / 2.7 GB | 1.6 s / 0.5 GB |
| inner join, rows kept in order | 0.9 s / 2.7 GB | 1.1 s / 0.3 GB |

At SF-50 (`lineitem` 300M rows) and the default budget the semi and anti
joins take 4.5 and 5.2 s and 1.8 and 2.5 GB, the left joins 10 and 26 s and
1.8 and 4.8 GB. The anti join was killed for lack of memory before.

**A large right table of any of the three** that cannot be marked is not
held either:

- With a left table that is held, the right one's batches go through a lookup
  of the left's keys (`_through_left`). A semi or anti join notes which keys
  were seen. A left join gives the matches as they come, and last the left
  rows without one. It also does so when only its result, about every right
  row again, would be too big to hold.
- When both stream, the right table is read into memory first. If it does not
  fit, both are split by key into files and joined group by group
  (`_part_by_part`, `join.split.split_runs`), as join chains are.
- Both put a left join's rows in another order, so it needs a consumer that
  does not see it: a group-by, or a sort that checks for ties
  (`PhysicalHashJoin.order_free`). A sort that finds ties runs the query again
  with the order kept.

`orders` on the right, `customer` or `lineitem` on the left, below a group-by:

| | before | now |
| --- | --- | --- |
| `customer`, SF-10, 500 MB budget | 1.8 s / 2.0 GB | 1.8 s / 0.5 GB |
| `customer`, SF-50, default budget | 11 s / 11.1 GB | 5.9 s / 2.6 GB |
| `lineitem`, SF-10, 500 MB budget | 3.2 s / 1.0 GB | 5.0 s / 0.6 GB |
| `lineitem`, SF-50, 2 GB budget | not run | 24 s / 1.3 GB |

**Still whole:** the right table of a left join whose row order is seen.

### Right and outer joins

These went through `pd.merge` with both tables in memory.

- **A right join is a left join with its tables swapped**
  (`PhysicalHashJoin.as_left_join`, planned that way): the same rows in the
  same order, the columns in the order of the join as written. All of the last
  section applies. When the row index is kept it stays a right join in memory,
  since the index comes from the left table.
- **An outer join** is the left join followed by the right rows that nothing
  matched. Where its row order is not seen, it streams and splits like a left
  join: the held side notes which of its rows were matched, and gives the
  others at the end.
- `pd.merge` sorts an outer join by its keys. When that order is seen, the
  pairs are put in it in memory (`_outer_join`; texts are ranked first,
  `text_keys.ranked_codes`), so both tables are held.

SF-10 below a group-by; `O#`, `P#` and `C#` stand for text keys. "Before" ran
at the 500 MB budget, which these joins could not keep:

| | before | now | now, 500 MB | Polars, 500 MB |
| --- | --- | --- | --- | --- |
| `orders` right join `customer` | 3.0 s / 1.4 GB | 2.0 / 2.4 | 1.9 / 0.5 | |
| `customer` outer join `orders` | 2.7 s / 1.4 GB | 2.0 / 2.1 | 2.1 / 0.5 | |
| `orders` right join `lineitem` | 3.7 s / 4.1 GB | 3.2 / 4.5 | 5.4 / 0.6 | |
| `lineitem` outer join `orders` | 4.3 s / 4.6 GB | 3.1 / 6.3 | 5.7 / 0.6 | |
| right join `customer`, `C#` | 7.3 s / 2.4 GB | 2.2 / 2.5 | 1.8 / 0.9 | 1.3 / 0.7 |
| right join `lineitem`, `O#` | 13.7 s / 9.3 GB | 5.1 / 6.0 | 12.1 / 0.9 | 9.0 / 0.9 |
| outer join `customer`, `C#` | 5.7 s / 1.8 GB | 2.1 / 2.6 | 1.9 / 0.8 | 1.1 / 0.7 |
| outer join `part`, `P#` | 26.8 s / 5.4 GB | 5.1 / 5.6 | 5.7 / 1.3 | 3.5 / 0.8 |
| outer join `orders`, `O#` | killed, over 13 GB | 4.9 / 6.5 | 11.9 / 0.9 | 10.2 / 0.9 |

Found on the way: a group-by over a streamed join without any rows raised
`KeyError`; the buffers for a join's rows were cut for every row matching a
key that repeats very often (now for 16 matches a row at most, and again when
that is too short); and with the index kept, a right join gave its key as
floats and an outer join came in the left table's order.

### Joins on text keys

A join on text used to leave the engine's own paths: `pd.merge` in memory,
and no streaming. Now its keys are turned into integers and everything above
applies (`backends/arrow/text_keys.py`, `pandas/_libs/lazy_text_join.pyx`).

- `TextKeys` enters one side's texts in a hash table, all threads into the
  same one, and gives each distinct text a number: the row of one of its
  occurrences. `find` gives the numbers of any other column, -1 for a text
  that is not there. Texts are compared byte by byte, so this is exact. 15M
  keys are entered in 0.2 s and 60M looked up in 0.7 s, on 4 cores.
- Keys that are each integers on both sides or text on both go to the integer
  kernels: joins in memory (`PhysicalHashJoin._join_key_arrays_i64`), semi and
  anti joins, streamed sides, and join chains, where the numbers are kept from
  batch to batch (`jointree.NumberedLinks`).
- A table split by key is split by the hash of its text. Its size counts the
  table of texts.
- Missing keys match each other in every kind of join, as in `pd.merge`
  (semi and anti joins since the review below).

SF-10 with order, part and customer keys as text (`O#000000001`), below a
group-by; Polars 2.2 for scale, its budget 500 MB too in the last column:

| | before | now | now, 500 MB | Polars | Polars, 500 MB |
| --- | --- | --- | --- | --- | --- |
| `lineitem` join `part` | 21.8 s / 5.9 GB | 4.2 / 5.5 | 5.3 / 1.3 | 2.9 / 0.8 | 2.9 / 0.7 |
| `lineitem` semi join `orders` | 9.0 s / 5.0 GB | 2.2 / 5.0 | 2.2 / 0.9 | 1.0 / 0.8 | 1.0 / 0.9 |
| `lineitem` anti join `orders` | 9.4 s / 6.0 GB | 2.8 / 5.8 | 2.9 / 0.9 | 1.2 / 0.9 | |
| `lineitem` join `orders` | killed, over 14 GB | 4.6 / 6.0 | 11.7 / 0.9 | 3.6 / 2.5 | 8.9 / 0.9 |
| `lineitem` left join `orders` | 19.2 s / 13.5 GB | 4.6 / 6.0 | 12.4 / 0.9 | 3.2 / 2.4 | 8.6 / 0.9 |
| `customer` left join `orders` | 5.0 s / 1.8 GB | 2.1 / 2.5 | 1.8 / 0.9 | 0.7 / 0.6 | |
| `lineitem` join `orders` join `part` | killed, over 14 GB | 5.7 / 7.3 | 21.3 / 0.9 | 5.6 / 2.6 | 20.2 / 1.1 |

Files are written and read faster too, for text: a batch's chunks are joined
once before its rows are hashed and put in order (`in_one_piece`), and so are
the columns of a table that every batch gathers from.

Two wrong results older than this were found on the way. A window over
partitions above a chain that streams was computed batch by batch when a
group-by followed. And a new column over a join of a file that stores an
unnamed index raised `KeyError`: that index is no longer a column of the scan.

### Joins on nullable integers and on many keys

Two kinds of keys still went through `pd.merge` or Arrow's join, whole:
integers held in Arrow (pandas' `Int64` and the like, and Arrow integer
types), and three or more keys at once. `backends/join_keys.py` now makes the
one or two integer columns the kernels take out of any mix of integer and text
keys (`JoinKeys`), in memory, batch by batch and in chains.

- A nullable integer stands for itself. A missing one gets a number next to
  the others that no row has, so it matches the missing ones of the other
  side. A column in one chunk without
  missing values is read where it is.
- More than two keys are packed into one number, each in the range of the held
  table's values. When the ranges are too wide for an int64 (three 64-bit
  identifiers, say), a key's distinct values are numbered first, as texts are
  (`NumberTable` in `lazy_text_join.pyx`).
- The two sides may be of different widths, or one nullable and the other not.
  When such a key has one name on both sides (`on=`), a join other than a semi
  or anti join still goes through `pd.merge`, which widens the column.

SF-10 with `Int64` keys, a thousandth of `lineitem`'s missing, and with the
order key as three integer columns, below a group-by:

| | before | now | now, 500 MB | Polars |
| --- | --- | --- | --- | --- |
| `lineitem` join `part` | 13.9 s / 6.2 GB | 1.6 / 5.0 | 4.6 / 1.2 | 1.2 / 0.6 |
| `lineitem` join `orders` | 10.7 s / 8.7 GB | 2.1 / 5.4 | 6.2 / 1.3 | 1.6 / 1.9 |
| `lineitem` left join `orders` | 10.0 s / 7.2 GB | 4.7 / 6.2 | 6.6 / 1.2 | 1.6 / 1.9 |
| `lineitem` outer join `orders` | 12.8 s / 6.7 GB | 6.8 / 6.2 | 6.8 / 1.2 | 2.0 / 2.2 |
| `lineitem` semi join `orders` | 2.1 s / 3.4 GB | 1.2 / 3.7 | 1.2 / 0.6 | 0.6 / 0.6 |
| `lineitem` anti join `orders` | 3.2 s / 4.6 GB | 1.7 / 4.0 | 1.9 / 0.6 | 0.7 / 0.6 |
| `lineitem` join `orders` join `part` | 19.2 s / 8.3 GB | 3.6 / 7.5 | 7.3 / 1.4 | 2.4 / 2.2 |
| three keys, join | 10.1 s / 7.0 GB | 3.9 / 7.0 | 13.8 / 0.9 | 1.6 / 2.2 |
| three keys, outer join | 16.6 s / 7.3 GB | 4.1 / 7.1 | 10.9 / 0.9 | 2.0 / 2.9 |
| three keys, semi join | 7.3 s / 9.6 GB | 1.4 / 5.5 | 1.7 / 0.8 | 0.6 / 1.0 |

Three failures older than this were found on the way: a semi or anti join of
`Int64` to `Int32` keys raised, so did a nullable integer key joined to floats
when a value of one did not fit the other's type, and an outer join's empty
side had its nullable columns in the wrong storage.

### Windows, rankings, running statistics and distinct

These read their input whole. When a Parquet scan is too large for that
(`too_big_to_read_whole`), they now run in parts or batch by batch.

**Windows over partitions** (`physical/window_stream.py`, rankings included).
The input's batches are split by a hash of the partition columns into 64 parts
(`KeyParts` in `physical/by_parts.py`), in memory up to half the budget, then
in files. Each part holds whole partitions, so the same operator that runs in
memory runs on it, several parts at once while they fit. A part that is still
too large is split by the next bits of the hash, unless it is under 2 MB or
nearly all one key.

- Windows over different partition columns are split by a column they share
  (`over("a", "b")` and `over("a", "c")` by `a`). Without one they run in
  stages, one after the other.
- Window calls inside an expression, or in a filter, are computed as columns
  of their own, in the same stage.
- Rows carry their input row number. Results are written to files by range of
  it, and each range is read back and put in order (`InputOrder`). When nothing
  sees the order of the rows, as below a group-by, this is left out.
- A row with a missing partition key makes integer results floats. So that all
  parts agree on the type, a part without such a row borrows one while it is
  worked on.

**Running statistics of a whole column** (`physical/running_stream.py`):
`cum_sum`, `cum_min`, `cum_max`, `cum_prod`, `ffill`, `shift`, `diff`,
`pct_change`, the `rolling_*` functions and row numbers need only the rows
before. Each batch gets the last result, or the last few rows, of the one
before it in front.

**Distinct** (`physical/distinct/stream.py`). Few distinct rows are gathered
batch by batch, as before. When over half of a sample of two million rows is
new, or the distinct rows pass 15% of the budget, rows are split by a hash of
the compared columns, and each part keeps its first rows.

Two kernels in `lazy_rows.pyx` replace serial ones, in memory as well: the
first of equal rows with one exact hash table a thread, and a ranking that
sorts by group with a counting sort, then each group by insertion, merge or
radix sort according to its size.

SF-10 `lineitem` at a 500 MB budget:

| | before | now | Polars |
| --- | --- | --- | --- |
| rank over partitions, then a filter | 25 s / 11.0 GB | 4.9 s / 0.7 GB | 4.7 s / 3.1 GB |
| sum over partitions, then a filter | 3.7 s / 4.8 GB | 3.5 s / 0.7 GB | 2.6 s / 2.3 GB |
| join, then a sum over partitions | 7.1 s / 2.7 GB | 8.1 s / 0.8 GB | 3.1 s / 2.3 GB |
| running sum, to a file | 8.4 s / 4.3 GB | 6.6 s / 0.6 GB | 2.0 s / 0.6 GB |
| distinct rows of three columns, to a file | 58 s / 8.5 GB | 14.2 s / 1.0 GB | 4.7 s / 3.6 GB |

In memory, at the default budget, the ranking went from 23.3 s and 11.0 GB to
4.6 s and 6.2 GB, and the distinct from 28.3 s and 9.5 GB to 9.8 s and 4.4 GB.
(The distinct and the running sum write files, which got faster since: see
the next section.)

Two failures older than this were found on the way. Arithmetic on the result of
a call that gives its input back (`ffill` of integers, `shift(0)`) reused that
array as its buffer and overwrote the source column, in the caller's own frame
too. And a lag over partitions gave a masked array, which a sort or filter
after it refused.

### Writing Parquet on all threads

pyarrow encodes the columns of a row group one after the other. With one
thread doing that, a join written to a file took 28 s, of which the encoding
was 25. `ParquetSink` (`parquet_sink.py`) encodes each column of a row group
alone, as a Parquet file in memory with one column, on all threads. One thread
appends the column chunks to the output as they are, in order, and moves their
footer entries: only the offsets in them change. The footer is read and written
by a small codec for Thrift's compact protocol; all encoding is pyarrow's.

- Tables and encoded columns that wait take at most 15% of the budget; the
  query stops until there is room.
- Batches of few rows are gathered into row groups of at least 256K rows,
  unless they take over half of that share.
- pyarrow tries a dictionary for every column and gives it up at 1 MB, which
  is half of the encoding time of a column with many distinct values and makes
  its chunk larger. A sample of 16,384 rows now tells when not to try.
- When the query or the writing fails, the file is left without a footer, so
  that no reader takes it for the whole result. Before, it was closed as a
  valid file with the rows so far. The process of such a query could also hang
  as it exited, waiting for the thread that reads ahead.

SF-10 `lineitem`, five columns (two for the outer join and the running sum,
three for the distinct), at a 500 MB budget:

| | before | now | Polars |
| --- | --- | --- | --- |
| inner join with `orders` | 28 s / 1.2 GB | 10.8 s / 1.2 GB | 7.5 s / 1.9 GB |
| left join with `orders` | 27 s / 1.2 GB | 10.0 s / 1.2 GB | 9.0 s / 1.9 GB |
| outer join with `orders` | 13 s / 5.4 GB | 7.2 s / 5.4 GB | 5.2 s / 1.5 GB |
| running sum | 6.6 s / 0.6 GB | 2.2 s / 0.6 GB | 2.7 s / 1.1 GB |
| distinct rows | 14.2 s / 1.0 GB | 11.2 s / 1.0 GB | 5.9 s / 3.4 GB |
| sort | 16.1 s / 0.8 GB | 13.2 s / 0.7 GB | 8.4 s / 4.9 GB |
| group-by with 15M groups | 4.0 s / 1.7 GB | 3.4 s / 1.7 GB | 1.4 s / 1.2 GB |

The file of the inner join went from 1,631 to 1,317 MB (Polars writes 1,062
with zstd, its default).

### Sorts of wide tables

A sort of all 16 columns of SF-10 `lineitem` to a file took 55 s at a 2 GB
budget: 19 s to make the runs, 10 GB on disk, and 32 s to merge them, most of
it on one thread. At 500 MB it took 5.2 GB, as the merge held a block of 64K
rows of each of about 100 runs.

- **Planned merge** (`sort_stream._merge`). The keys of the first and last row
  of every block are kept and sorted together once. From their places, each step
  reads the blocks that start before its last row, as many as fit its share of
  the budget (12.5%), sorts them stably in run order and gives the rows up to
  that one. Tied rows stay in input order, since the blocks are sorted in that
  order. Before, each step sorted a block of every run to give one; on input
  that is nearly in order it gave few rows a step and hardly ended.
- **Blocks sized by the budget**, so that the merge holds about 256 at a time,
  of 1K to 64K rows.
- **Text as codes** (`physical/text_codes.py`). A text column that the file
  stores as a dictionary, and that nothing between the scan and the sort's keys
  reads, is read as codes and carried as integers of 1, 2 or 4 bytes. The
  Parquet writer gets it as an Arrow dictionary and need not encode it again.
  It must have a dictionary in every file, and all its dictionaries together may
  take 0.5% of the budget. A filter in the scan may test the column.
- **Categoricals** are carried so too. Their batches can have different
  categories; before, a sort in runs failed on them or lost some.
- Arrow columns are gathered in slices, and runs read, side by side.

| SF-10 `lineitem` to Parquet | before | now | Polars |
| --- | --- | --- | --- |
| all 16 columns by `l_partkey`, 2 GB | 55 s / 2.4 GB | 32 s / 1.9 GB | 34 s / 10.9 GB |
| the same, 500 MB | 85 s / 5.2 GB | 45 s / 0.8 GB | |
| all by `l_shipdate`, 500 MB | 79 s / 5.4 GB | 38 s / 0.8 GB | |
| all by `l_orderkey` (in order already), 500 MB | stopped after 280 s | 30 s / 0.9 GB | |
| five columns by `l_partkey`, 500 MB | 13.2 s / 0.7 GB | 12.0 s / 1.0 GB | 8.4 s / 4.9 GB |

A sort is split into runs only when its keys are row-wise and no key is a
categorical (`physical/sort/sort.sorts_in_parts`). Before, each run had running sums and
shifts of its own, and a sort by one gave a wrong order.

### Sorts by ranges of the key

Sorted runs write, read and sort every row twice over: once for its run, on one
thread at a time, and again in the merge. Now the rows are put in parts by ranges
of the first sort key as they are read, and each range is sorted once
(`physical/sort/ranges.py`, December 24, 2026):

- **Ranges.** The batches held first (15% of the budget) give a sample of the
  key, whose quantiles make 256 ranges (`Cuts`). Numbers, times and booleans are
  compared as integers in their order, text as text; a descending key turns the
  order round, and missing values go to the last range. Rows with the same first
  key are in one range and keep the order of the input, so the sort is stable
  and the later keys only matter within a range.
- **Parts.** `RangeParts`, which outer joins use too, splits several batches side
  by side, holds the parts while they fit half of the budget and writes them to
  one file after. Ranges next to each other are sorted together up to 32 MB,
  several at a time, and handed on in order.
- **What it does not fit.** A range too large to sort in memory is sorted by
  itself, by ranges again or, when one key has nearly all of its rows, by runs.
  Input about in the order of the key (most of the second half of the sample is
  outside the middle of the first) goes to sorted runs, which hardly overlap
  then. So do binary and decimal keys and columns that a part cannot hold.
- **Reading parts** takes one call without the GIL for all pieces of a column
  (`lazy_rows.read_pieces`): 207,000 reads of 7 KB took 57 microseconds each when
  every one gave up and took back the GIL.
- **Sorting numbers** (`lazy_radix`) looks only at the bits in which the keys
  differ, and moves key and row number as one word where they fit in 64 bits.
  From 4,000 rows on it is used in place of NumPy's stable sort: 340,000 whole
  numbers up to 2 million take 17 ns a row in place of 100, and decimals 59 in
  place of 113. This serves every sort of the engine.

SF-10 `lineitem` to Parquet, 500 MB:

| | before | now | Polars |
| --- | --- | --- | --- |
| five columns by `l_partkey` | 12.3 s / 1.0 GB | 7.9 s / 0.9 GB | 8.9 s / 5.0 GB |
| five by `l_shipdate`, `l_orderkey` | 15.7 s / 1.0 GB | 8.4 s / 0.8 GB | 14.5 s / 6.2 GB |
| five by price descending, `l_partkey` | 18.4 s / 1.0 GB | 9.0 s / 0.9 GB | 16.1 s / 5.5 GB |
| four by `l_quantity` (50 values) | 11.3 s / 1.0 GB | 6.2 s / 0.8 GB | 5.3 s / 4.8 GB |
| three by `l_comment` | 57.7 s / 1.0 GB | 19.2 s / 0.8 GB | 27.0 s / 4.7 GB |
| all 16 by `l_partkey` | 40.3 s / 0.9 GB | 32.3 s / 0.8 GB | 35.6 s / 10.9 GB |
| five by `l_orderkey` (in order already) | 10.5 s / 0.9 GB | 9.6 s / 0.8 GB | 6.4 s / 3.3 GB |
| running sum by order over a sort | 13.5 s / 1.3 GB | 4.9 s / 1.0 GB | 16.4 s / 4.5 GB |

What is left: input in order already is still written to disk and read back.

### Concats of files, and outer joins in order

**Concats.** `PhysicalConcat.execute_batches` gives the batches of its inputs
one input after the other. The executor notes before it runs which concats have
a consumer that takes batches (`engine/batches.note_batches`): a group-by, distinct,
window or sort to a file, a file, a left join's left side, the table that
streams through a join chain, another concat. The scans below then stream when
they are together too big to read whole. Each batch has to be given the types
of the whole result by itself (`fits_in_batches`): NumPy numbers of different
widths are cast to the planned type; categoricals and object columns are read
whole.

**Outer joins** give their rows in the order of the keys. When that is seen and
the consumer takes batches, both tables are cut by ranges of their first key
(`physical/join/ranges.py`): `PhysicalParquetScan.sample` reads the key of up
to 64 row groups, `key_bounds` picks bounds with about the same number of bytes
between them, and each range is joined by itself, up to a few side by side.
The results one after the other are in the join's order, so nothing is sorted
again. The ranges stay in memory while they fit half the budget. Rows with one
first key are never cut.

| SF-10, 500 MB | before | now |
| --- | --- | --- |
| group-by over two scans of `lineitem` | 3.2 s / 4.9 GB | 3.8 s / 1.6 GB |
| inner join of the two with `orders`, group-by | 9.9 s / 10.8 GB | 10.6 s / 1.4 GB |
| outer join of `lineitem` and `orders`, to a file | 5.0 s / 5.4 GB | 6.0 s / 0.9 GB |

### Rows split on all threads

Group-bys, windows, distincts and joins that are split by key put the rows of
each batch in the order of their parts and append them to 4 to 256 files. All
of that ran on the thread that took the batches. Now (`physical/partitions.py`,
which holds `Partitions`, `key_hashes` and `bounded_map` for all of them):

- **Batches are put in order side by side.** `Partitions.placed` needs nothing
  but the batch, so `InTurn` runs it for several at once, up to 20% to 30% of
  the budget, and `append` adds the pieces in the order of the batches.
- **Files are written by several threads** (since then one file: see the next
  section), and the batches of a split join are read back ahead of their use.
- **An `int64` column whose values fit is held as `int32`** (`_narrowed`): keys
  and row numbers mostly do. When a later batch has larger values, what is
  written from then on has the wider type; reading gives `int64` either way.
  The distinct rows of two scans now stay in memory, where they went to disk.
- `lazy_rows.range_parts` finds the part of a key by its range in one pass.

The Parquet sink took a sample of every column of every row group to see if a
dictionary pays, a third of the encoding time of small groups; it now looks at
every eighth.

| SF-10, 500 MB, the same hour | before | now | Polars |
| --- | --- | --- | --- |
| distinct of two scans, to a file | 14.8 s / 0.9 GB | 7.0 s / 1.1 GB | 4.5 s / 1.9 GB |
| distinct rows of three columns, to a file | 12.8 s / 1.0 GB | 8.5 s / 1.1 GB | 6.0 s / 3.5 GB |
| inner join of two scans with `orders`, group-by | 12.8 s / 1.4 GB | 8.4 s / 1.4 GB | 3.9 s / 1.8 GB |
| inner join with `orders`, to a file | 10.7 s / 1.2 GB | 9.0 s / 1.2 GB | 9.3 s / 1.9 GB |

### Group-bys with many groups

A group-by whose groups do not fit its share of the budget took two to three
times as long as Polars, and held all groups at once to put them in order.

- **One hash table for all keys of a part** (`lazy_rows.number_keys`, used by
  `groupby.coded.part_aggregates`). A part has a 64th of the keys but the range
  of all of them, so the in-memory group-by made a table for each key and one
  more for their pairs. The kernel numbers the rows through one, and finds each
  group's first row and size on the way.
- **One file for all parts** (`backends/raw_file.py`). A batch was written as up
  to 64 pieces of Arrow IPC for each column, each a small write under the GIL.
  Now each column of a batch, its rows in the order of the parts, is one write,
  and memory keeps where each part's rows are. Arrow columns are written as
  record batches into the same file. The file goes once its last part was read,
  not part by part.
- `float64` columns whose values are all exact in `float32` are held as that, as
  `int64` ones are held as `int32`.
- **Batches are split on all threads**, as those of distincts and joins are.
- **No split for an input in the order of its first key** (`groupby/sorted_run.py`), as
  TPC-H's line items are by order. The groups of a batch then end with it, except
  those of its last key. The rows are cut there into pieces of whole groups that
  are already in order; they are finished alone, and written one after the other
  past the budget. Nothing says beforehand that a file is in order: each batch is
  checked, and when one is not, what is held goes the usual way.
- **The groups are handed on in pieces** (`PhysicalHashAggregate.execute_batches`)
  to a file, a filter, a sort or another group-by. Those of the parts go through
  `InputOrder` where their order is seen. Its ranges are now cut by the rows
  held so far, a sample of all: most groups are first seen early in the input,
  so ranges of the same width left most of them nearly empty.

| SF-10 `lineitem`, 500 MB, the same hour | before | now | Polars |
| --- | --- | --- | --- |
| sum by order (15M groups), to a file | 3.1 s / 1.9 GB | 1.7 s / 0.6 GB | 1.8 s / 1.2 GB |
| sum and mean by part (2M), to a file | 4.1 s / 0.9 GB | 2.7 s / 1.1 GB | 1.9 s / 1.4 GB |
| sum by part and supplier (8M), to a file | 6.4 s / 1.3 GB | 4.5 s / 1.2 GB | 3.1 s / 1.7 GB |
| sum by order and part (nearly every row), then a maximum | 7.2 s / 3.6 GB | 3.0 s / 1.1 GB | 5.1 s / 4.4 GB |
| median by part | 3.0 s / 0.7 GB | 2.4 s / 0.8 GB | 4.6 s / 2.2 GB |
| sum by key of two scans put together | 4.4 s / 1.6 GB | 3.1 s / 1.6 GB | 2.9 s / 1.7 GB |

The random queries found an older error in the in-memory group-by: over a
filter and a sorted key, `first` gave the value of the row that the key's run
starts with, also when the filter had left that row out
(`groupby.reduce._reorder_selected_in_order`).

### Group-bys above a join

More than half the time of an inner join split by key with a group-by above it
was the group-by: a million customers, of which each batch of the join has most,
so each batch became a table of nearly its own size, to be merged with the
others.

- **A place for each value of the key** (`groupby/dense.py`), for a single
  whole-number key whose values lie close together and sums, counts, means,
  minima and maxima of numbers. Every batch is added to the places of its keys
  (`lazy_rows.add_at_keys`) on all threads, each with a range of the places that
  fits its cache; there is nothing to merge or to split. It is used once there
  are at most four places for each row seen, and while the places fit the
  group-by's share of the budget. When a later key lies too far off, the groups
  so far become a partial table, and the usual way takes over.
- `lazy_rows.halved` tests and converts a column that may be held in half the
  space in one pass, and stops at the first block that does not fit.

| SF-10, 500 MB, the same hour | before | now | Polars |
| --- | --- | --- | --- |
| inner join of two scans with `orders`, group-by | 8.0 s / 1.3 GB | 4.7 s / 0.6 GB | 3.8 s / 1.7 GB |
| join with a group-by of the same table | 4.8 s / 1.0 GB | 4.1 s / 0.6 GB | 3.9 s / 1.4 GB |
| sum and mean by part (2M), to a file | 2.9 s / 1.1 GB | 2.0 s / 0.9 GB | 1.9 s / 1.4 GB |

What is left of the split inner join: `orders` is built four times, once per
group of parts, about a second in all.

### Many groups in no order

A key that comes a few times in the whole input hardly comes twice in a batch.
The rows were split by key into 64 parts, for the most part on disk, and each part
was grouped twice. Now every batch is added to one table of all groups
(`groupby/table.py`, December 24, 2026).

- **One record per group**: its key, packed into one or two 64-bit words as in
  "Distinct rows that repeat", and its sums, counts, minima, maxima and first row,
  20 bytes for one sum. A byte for each record with 7 bits of the key's hash leads to
  the right one of eight at once (`lazy_rows.add_to_groups`).
- **Threads share nothing and do not wait.** The table has 64 regions by the hash,
  and a thread takes the rows of its regions, one batch after the other, whether or
  not the others are done with them.
- **Sized by the first batch**: how many of its rows repeat tells how many groups
  there are, if keys come at random (`estimated_groups`). A region that fills up
  moves to a larger one.
- **When the budget is full**, a region lets no new group in. Rows of the groups it
  has are added, the others are held and split as before; a group is never in both.
- **When it is used**: sums, counts, means, minima and maxima of NumPy numbers, by
  keys that pack, from 1,024 groups in the first batch on, if a quarter of the
  groups may fit. A single key of close whole numbers has its place without a table
  ("Group-bys above a join"), and an input in the order of its key needs none.

SF-10 `lineitem`, 500 MB, to a file, old and new in turn:

| | before | now | Polars |
| --- | --- | --- | --- |
| sum by part and supplier (8M groups) | 4.5 s / 1.3 GB | 3.7 s / 0.9 GB | 3.0 s / 1.7 GB |
| sum and maximum by supplier and quantity (5M) | 5.6 s / 1.2 GB | 3.7 s / 0.9 GB | 3.4 s / 2.0 GB |
| sum and mean by supplier and a text (700K) | 13.4 s / 1.0 GB | 3.6 s / 0.6 GB | 2.6 s / 2.8 GB |

**With memory for the whole input** a group-by takes the batches of a scan too
where that is faster (`many_rows` in engine/group_batches.py): by two keys or
more, over at least 16M rows that the table takes. Up to 64K rows, from the row
groups that can match the predicate, go through the query's filters and computed
columns, and tell how many rows will reach the group-by, whether the keys pack and
whether text keys have few values. This takes 20 to 50 ms, or 6 to 30 where one row
group is enough to say no. Reading whole is still faster for fewer rows (6M: 0.8 s
against 1.1) and for one whole-number key.

Where the key takes two words, batches are faster only if the keys come back through
the whole file, not if the rows of a group lie close together (the visits of one user
in ClickBench). Two samples from different row groups tell: they share keys only in
the first case (`batches_per_key`, from 1.5 on). 30M rows, a random 64-bit number
beside a text of 5 values, or beside a digit; read whole, in batches, and Polars:

| | default budget | 500 MB, to a file |
| --- | --- | --- |
| 1.5M groups, by the text | 2.35 s / 3.3 GB, 1.7 / 1.3, 1.6 / 1.7 | 1.5 s / 1.1 GB, Polars 2.7 / 0.9 |
| 3M groups, by the digit | 2.35 s / 3.3 GB, 1.6 / 1.7, 1.25 / 1.2 | 1.6 s / 1.0 GB, Polars 2.0 / 1.0 |

ClickBench by user and URL stays whole: 3.0 s against 4.3 in batches.

SF-10 `lineitem` (60M rows), default budget:

| | read whole | in batches |
| --- | --- | --- |
| sum by part and supplier (8M groups) | 5.1 s / 6.4 GB | 3.2 s / 1.6 GB |
| the same with five aggregates | 9.6 s / 5.4 GB | 4.4 s / 2.5 GB |
| the 10 largest sums | 5.4 s / 6.4 GB | 3.9 s / 1.5 GB |
| the 10 largest counts | 4.3 s / 6.4 GB | 3.2 s / 1.6 GB |
| sum by date and quantity (126K groups) | 2.8 s / 5.8 GB | 1.6 s / 0.9 GB |
| sum by date and a text (18K groups) | 3.8 s / 5.2 GB | 2.2 s / 1.1 GB |

A group-by that takes batches for speed keeps the order of its groups when a sort
above would check for ties: counts nearly always tie, and the query then ran again
in order (the 10 largest counts would take 5.8 s).

### Group-bys by text

Text keys had no number either, so with many values they were read whole, or their
rows were split by key. Now (`groupby/numbered.py`, December 24, 2026) each text gets
one from `TextIds`, as in "Distinct rows that repeat", on the threads that take the
batches:

- **The groups are made by the numbers**, in any of the ways there are for whole
  numbers: one text key has its place without a table, more keys go to the table of
  groups or are split. The texts are put back at the end, for a top 10 those of its
  rows only.
- **Read as codes** where the file stores a dictionary: a value is numbered once per
  batch, however many rows have it.
- **With few groups** the thread that numbers a batch makes its partial table too.
- **Texts come before groups.** When there is no memory for more texts, the table of
  groups and the rows held go to disk first (December 25, 2026; 20M rows by user and
  search phrase at 500 MB: 4.1 s to 2.8).
- **When the texts have used up their share of the budget** (0.6 of the group-by's),
  no new text gets a number. A row with one is grouped with the others of its batch
  by the codes, and goes on with its texts, split by key as before. A text has its
  number in all batches or in none, so no group is in both.
- **When it is used**: in every group-by that takes batches, unless an aggregate
  other than count reads the key or over 90% of the first rows have a text of
  their own. With memory for the whole input, batches are taken from 8M rows on by
  text alone, else from 16M; at 5M rows reading whole is a little faster.

Seconds and peak memory in GB, before, now and in Polars 2.2; 20M rows of ClickBench
`hits`, then SF-10 TPC-H. The runs at 500 MB write to a file.

| | default budget | 500 MB |
| --- | --- | --- |
| search phrases | 1.1 / 1.9, 0.85 / 0.9, 0.36 / 0.6 | 1.55 / 1.4, 1.45 / 1.0, 0.6 / 0.6 |
| URLs | 2.4 / 5.0, 2.5 / 2.9, 1.5 / 2.7 | 5.1 / 3.1, 4.7 / 1.8, 6.9 / 1.2 |
| titles | 2.7 / 5.9, 2.3 / 2.4, 1.5 / 2.7 | 6.0 / 3.9, 4.7 / 1.9, 8.7 / 1.2 |
| user and search phrase | 1.45 / 2.2, 1.45 / 2.2, 0.75 / 1.1 | 1.95 / 1.5, 1.95 / 1.5, 1.35 / 0.8 |
| clerks (15M orders) | 1.05, 0.4, 0.24 | 1.1, 0.5, 0.4 |
| ship mode and part (60M rows) | 8.7 / 6.1, 3.7 / 2.3, 5.0 / 3.9 | 12.1, 7.1, 17.4 |
| ship mode (60M rows) | 1.8, 0.8 | |

A number and a text as keys take from 0.85 to 1.15 of the time of reading whole, with
half to all of its memory. ClickBench q35, by a constant and the URL, was slower than
q34, by the URL alone: the constant is no key now (`ConstantKeyRemoval`), and both take
2.1 s, with 2.8 GB.

Partial tables made side by side waited for each other: their sums went to one
pool, and `np.bincount` holds the GIL for part of the time. They stay on their thread
now, and floats are added by `lazy_groupby.grouped_float_sum` (TPC-H q1 at SF-10: 2.5
to 2.3 s).

### Group-bys where equal keys lie together

The visits of one user in ClickBench lie next to each other: 20M rows by user and
search phrase are only 5.4M runs of equal keys. Three things use that (December 25,
2026):

- **Each run is hashed once** when columns are grouped whole (`_key_runs` in
  `groupby/keys.py`), and its rows get the group of the run. A sample must find at
  most 0.6 runs for each row (`_RUNS_PAY`).
- **A file whose sampled keys come in runs is read whole** where there is memory for
  it (`coded_by_runs`). That is faster than batches there, but holds more.
- **At a small budget each batch is grouped alone**, on the thread that reads it, if
  the first batch shrinks to a quarter of its rows or less (`_LEAST_SHRUNK`). The
  small results are split by key, with no table of all groups, and for this query
  nothing goes to disk.

Seconds and peak memory in GB, before, now and in Polars 2.2, 20M rows; the runs at
500 MB write to a file:

| | before | now | Polars |
| --- | --- | --- | --- |
| user and search phrase | 1.65 / 2.5 | 1.0 / 2.1 | 0.75 / 1.25 |
| user and search phrase, 500 MB | 2.7 | 1.8 / 1.4 | 1.5 / 0.85 |
| user | 0.95 | 0.6 / 1.5 | 0.27 / 0.5 |
| search phrase | 0.9 / 1.3 | 0.8 / 1.9 | 0.32 / 0.7 |
| counter and search phrase | 1.3 / 1.3 | 0.9 / 1.9 | 0.46 / 0.7 |
| counter and IP address | 1.3 / 1.3 | 0.65 / 1.7 | 0.29 / 0.6 |

Other keys come in fewer runs or in none, and are read as before: region
and URL 2.8 s (Polars 1.6), part and supplier of SF-10 2.9 s (2.6).

### Group-bys with few groups

Batches used to be read on several threads, handed to one, converted there to
64-bit columns, and shared out again by ranges of the key. For a short key most of
the time went into that. Now (December 25, 2026):

- **A place for each combination of key values** (`groupby/places.py`,
  `lazy_rows.aggregate_at_places`), at most 2**18 and one for every four rows (eight
  where several threads could group in other ways, each of which gets two rows or
  more for a place).
  Nothing is hashed and no row gets a number first: columns are read as they are
  stored, and each thread adds its rows to places of its own, which are added up at
  the end. Whole numbers (also in a float column, as NumPy keeps integers with gaps)
  and dates, for sums, counts, minimum, maximum and mean.
  Dates count from day to day (the step is found from a sample).
- **The thread that reads a batch also groups it** (`_batch_groups` in
  `groupby/stream.py`), once the first batch shrinks to 1/16 of its rows or less.
  When a later one keeps over a quarter, the rest goes the usual way. Text keys do
  the same with their numbers.
- **More files are read in batches** (`few_groups` in `engine/group_batches.py`), from 8M
  rows: a whole-number key with at most 2**17 possible values, by the statistics of
  the file, and keys of which two other row groups show no new values.
- **Computed keys too** (`_few_computed_groups`), such as a date's year or `k % 5`, from
  2M rows of Parquet: when a sample of the first row group shows few groups.

- **Marked rows, and grouped where they are read** (December 29). A filter that keeps
  half of the rows or more no longer cuts out the others: the scan hands on all rows
  and a mask (`marks_rows`, as the fused filters do in memory), where the
  expressions above it may see them. The texts of a batch are numbered, and its
  partial table made, on the thread that read it (`OnEachBatch`): which row of the
  input it begins with is added later (`NumberedKeys.where_read`). With several sums
  added up side by side (KERNELS.md), TPC-H q1 at SF-10 fell from 1,380 to 790 ms
  (DuckDB 410). More than half of the rest is Arrow's decoding.

A partial table and a table of all groups must not take the rows of one group each:
no table is begun once batches come as partial tables.

Seconds and peak memory in GB, before, now and in Polars 2.2; 20M rows of
ClickBench, 60M line items and 15M orders of SF-10, a count and a sum:

| | before | now | Polars |
| --- | --- | --- | --- |
| region (6,088 groups) | 0.46 | 0.15 / 0.6 | 0.10 / 0.16 |
| region and search engine (24,887) | 0.51 | 0.28 / 0.9 | 0.13 / 0.2 |
| ship date (2,526) | 1.17 / 3.4 | 0.35 / 0.7 | 0.25 / 0.3 |
| ship mode (7 texts) | 0.80 | 0.56 / 0.5 | 0.27 / 0.2 |
| clerk (10,000 texts) | 0.46 | 0.27 / 0.6 | 0.26 / 0.3 |
| supplier (100,000) | 1.14 / 3.1 | 0.91 / 0.6 | 0.85 / 0.8 |

In memory: region 175 to 52 ms, ship date 680 to 140, supplier 1,000 to 330.

Keys with millions of values gain nothing from batches and are read whole as before:
user 0.6 s (Polars 0.26), IP address 0.65 (0.2). For
the shortest queries most of what is left is reading ("Numbers read in place").

### Sorts in the middle of a plan

Only a sort written to a file was done in parts; one with an operator above it
held the whole table, however small the budget. Two changes (December 24, 2026):

- A sort whose consumer takes batches gives them (`_note_batches` in
  engine/batches.py sets `NodeSink.stream_out`): group-bys, distincts, joins,
  windows, concats and files. Not a sort of a frame or of a scan small enough to
  read whole, by a key that is not row-wise, or one that checks for ties.
- A group-by or distinct right above a sort does not need the sort
  (`over_sorts`, physical/groupby/over_sort.py). It sees which row of a group is
  first or last, and perhaps the order of the groups. The sort leaves the plan
  and its keys come as columns (`sorted_by`). The rows are split by a hash of
  the group's keys and ranked in each part, ties in the order of the input, and
  a first or last is the value at the group's smallest or largest rank. Only the
  groups are sorted at the end, by the keys of their first rows, and only where
  their order is seen. A batch is cut down to the rows that may still count when
  that halves it; the partial sums of a group then sit on its first row.

At most one row-wise projection may sit between the two, and the sort must have
no other reader. A limit or a running sum in between keeps the sort.

SF-10 `lineitem`, 500 MB, sorted by two keys:

| | before | now | Polars |
| --- | --- | --- | --- |
| first of each order, summed | 8.3 s / 4.9 GB | 4.2 s / 0.8 GB | 12.2 s / 4.3 GB |
| first of each order, to a file | 7.6 s / 4.9 GB | 4.5 s / 0.9 GB | 18.8 s / 4.6 GB |
| first, last and sum of each supplier | 7.5 s / 5.4 GB | 6.6 s / 0.9 GB | 11.2 s / 4.9 GB |
| distinct orders, the first row kept | 6.9 s / 4.9 GB | 5.3 s / 1.0 GB | 11.5 s / 4.4 GB |
| running sum by order | 9.3 s / 4.9 GB | 4.9 s / 1.0 GB | 16.4 s / 4.5 GB |

Possible speedup: with one numeric key and only firsts or only lasts, the row of
the smallest key in each group can be found without ranking the part.

### Distinct rows that repeat

A distinct split by key put every row in its part, and compared the rows held
once more each time the parts outgrew their share: nine times for two scans of
60M rows with 8M distinct pairs. Now a table of the keys seen
(`physical/distinct/seen_keys.py`) leaves out the rows that repeat as a batch is read,
before they are put anywhere (December 24, 2026).

- **One number per key, or two.** The key columns of a row are packed into 64 bits, each
  value less the least one seen, with room on both sides for values to come.
  Floats are packed where they are whole numbers or amounts in cents, text while
  a column has at most 4,096 values. The table holds these numbers alone and
  tells keys apart exactly. A row that has no such number (out of the range, a new
  text) stays and is compared in its part, as before. One column too wide for this, such
  as a hash or a price in fractions of a cent, has a second word of its own, with the
  bits of its values (December 25, 2026).
- **Looked up on all threads, added in turn.** Keys are added when their batch
  is taken, in the order of the batches, so the table never holds the key of a
  later row, and the first row of each key is the one kept.
- **When it is used.** After the first 2M rows, if more than 3% of them were
  repeats and over 65,536 were not. It goes when under 10% of 4M rows were in
  it. The table is part of the state's share of the budget: the rows held go to
  disk before it stops growing.
- Not above a sort (`sorted_by`), where a later row may come first.

SF-10 `lineitem`, 500 MB, to a file:

| | before | now | Polars |
| --- | --- | --- | --- |
| distinct pairs of two scans (8M) | 5.8 s / 1.1 GB | 3.1 s / 0.9 GB | 4.9 s / 1.9 GB |
| distinct pairs of supplier and quantity (5M) | 2.7 s / 1.0 GB | 1.7 s / 0.9 GB | 2.3 s / 1.4 GB |
| first row of each part and supplier (8M) | 4.0 s / 1.0 GB | 2.6 s / 1.0 GB | 2.8 s / 2.8 GB |
| distinct pairs of a text and part (13M) | 6.1 s / 1.1 GB | 5.2 s / 1.1 GB | 3.3 s / 3.2 GB |
| distinct parts (2M) | 1.5 s / 0.9 GB | 1.0 s / 0.6 GB | 0.9 s / 0.9 GB |

**While what stays fits in memory** nothing is split by key at all
(`physical/distinct/one_table.py`). A batch is looked up on a thread, its new keys
are entered in the order of the batches, and the rows that were new are the
result, in the order of the input. When memory runs out, or a row has no key, the
rows found so far and the table go on to the split above. Where the first 4M rows
show that a row hardly comes again in a later batch (a file in the order of its
key), one table is used only if all are sure to fit. Distinct parts at 500 MB, to a
file: 0.9 s against 1.2.

**With memory for the whole input** a distinct now takes the batches of a scan
where that is faster (`few_groups` and `many_rows` in engine/group_batches.py): when a
sample has few distinct values, or when 16M rows or more reach it. It still reads
whole for one whole-number key, whose values serve as places, and where a text
comes along that is no key and that the file does not store as a dictionary (up to
1.8 times as slow in batches). When all keys are text, 2M rows are enough.

SF-10 `lineitem` (60M rows), default budget:

| | read whole | in batches |
| --- | --- | --- |
| part and supplier (8M) | 2.5 s / 4.4 GB | 1.7 s / 1.1 GB |
| supplier and quantity (5M) | 2.6 s / 4.7 GB | 1.3 s / 1.0 GB |
| a text and part (14M) | 4.6 s / 5.2 GB | 2.7 s / 1.8 GB |
| two dates (442K) | 1.6 s / 4.0 GB | 0.8 s / 0.8 GB |
| a text of 7 values | 3.1 s / 3.0 GB | 1.1 s / 0.7 GB |
| order and line (all distinct) | 2.4 s / 4.0 GB | 1.4 s / 1.9 GB |
| part and price (46M) | 3.3 s / 5.0 GB | 3.4 s / 2.1 GB |

**Texts of many values** had no number, so such a distinct was read whole, or every
row was split by its key. Now (December 24, 2026):

- **A number for each text.** `TextIds` (`_libs/lazy_text_join.pyx`) keeps one copy
  of every text seen and numbers it, on all threads: 64 tables by hash, each with
  its lock. The number goes into the 64-bit key like a whole number. Where two
  columns are too wide to pack, one gets the second word and the other is numbered.
- **Read as codes.** Where the Parquet file stores a text as a dictionary, it is read
  as one, of any size: each value is numbered once per batch, and only the rows kept
  are turned into text. Arrow falls back to plain text where a column chunk
  outgrew its dictionary.
- **At small budgets** the repeats within a batch are left out by these codes before
  its rows are split by key, while that leaves at most 80% of them.

Times in seconds, before, now and in Polars 2.2; 20M rows of ClickBench `hits`,
then SF-10 TPC-H. The runs at 500 MB write to a file.

| | default budget | 500 MB |
| --- | --- | --- |
| URLs | 4.3, 2.2, 1.2 | 7.0, 5.5, 4.7 |
| titles | 4.5, 1.85, 1.4 | 10.7, 6.1, 5.6 |
| search phrases | 1.5, 0.77, 0.29 | 2.1, 1.25, 0.57 |
| referers | 4.5, 2.3, 1.4 | 8.7, 7.9, 5.7 |
| user and search phrase | 1.77, 1.63, 0.64 | 2.9, 2.9, 1.3 |
| URL and two numbers | 4.5, 2.4, 1.5 | 8.5, 6.3, 2.8 |
| order comments (15M) | 4.9, 3.2, 1.75 | 6.7, 5.7, 5.1 |
| line comments (60M) | 24.2, 7.4, 6.5 | |

The line comments took 7.2 GB before and take 5.6 GB now, as Polars does.

**A number of 64 bits** beside other columns was numbered like a text until December 25,
2026. With a word of its own (20M rows of `hits`; before, now, Polars):

| | default budget | 500 MB, to a file |
| --- | --- | --- |
| user and IP | 1.2, 0.65, 0.25 | 1.6, 1.35, 0.35 |
| user and search phrase | 1.3, 1.2, 0.7 | 2.85, 2.6, 1.3 |
| user and URL | 2.75, 2.8, 2.2 | 9.9, 10.2, 8.3 |
| visit and search phrase, all distinct | 2.9, 1.9, 1.3 | 4.3, 4.1, 2.7 |

### Distinct rows that hardly repeat

Where nearly every row stays, a distinct split by key wrote the whole table to
disk by its key, and once more to have it in the order of the input, to find a few
rows that go. Now it reads its input twice and writes nothing but the result
(`physical/distinct/two_passes.py`, December 24, 2026).

- **The first pass** reads only the key columns, packed into one number or two as above,
  and sets three bits for each key in one word of a table of bits (6 to 16 bits a
  row, as memory allows). The threads set them at once, atomically, so of the rows
  of one key all but one find their bits set. Those keys, and a few that share
  bits by chance, may repeat; their bits go to a second, small table.
- **The second pass** lets every row through whose key is not in the second table.
  The others go through an exact table of keys, in the order of the batches, so
  the first row of each key is the one kept.
- **When it is used.** After the first 2M rows, if at most 3% of them were repeats
  and none was left out yet; if the input can be read again at little cost (scans
  of files, put together or not, with cheap filters and columns above them, but no
  text functions, limits, sorts or joins, no URLs, and not the file that is being
  written: `Again` in `physical/base.py`); and if every key packs.
- **When it gives up.** A key without a number, or more keys that may repeat than
  the state's share holds: the input is read again from the start and split by key
  as before. All of this comes before the first row is given out.
- Whole numbers that are multiples of something, such as days held in microseconds,
  are divided by it where the key would not fit in 64 bits otherwise.

SF-10 `lineitem`, 500 MB, to a file, old and new in turn:

| | before | now | Polars |
| --- | --- | --- | --- |
| three columns, nearly all distinct (57M) | 8.0 s / 1.2 GB | 4.9 s / 0.9 GB | 6.2 s / 3.5 GB |
| part and price, nearly all distinct | 5.9 s / 1.1 GB | 4.7 s / 1.0 GB | 4.7 s / 2.9 GB |

### What still takes more than its budget

Time and peak of single operations on SF-10 `lineitem` (60M rows) at a 500 MB
budget (December 24, 2026; Polars 2.2 with the same budget):

| | lazy pandas | Polars |
| --- | --- | --- |
| outer join, to a file | 6.0 s / 0.9 GB | 5.2 s / 1.5 GB |
| group-by over two scans put together (`concat`) | 3.1 s / 1.6 GB | 2.9 s / 1.7 GB |
| distinct of two such scans, to a file | 3.1 s / 0.9 GB | 4.9 s / 1.9 GB |
| distinct of three columns, nearly all rows stay, to a file | 4.9 s / 0.9 GB | 6.2 s / 3.5 GB |
| inner join of two such scans with `orders`, then a group-by | 4.7 s / 0.6 GB | 3.8 s / 1.7 GB |
| sort, then the first of each group | 4.2 s / 0.8 GB | 12.2 s / 4.3 GB |
| group-by with 15M groups in the order of the file, to a file | 1.7 s / 0.6 GB | 1.8 s / 1.2 GB |
| group-by with 8M groups in no order, to a file | 3.7 s / 0.9 GB | 3.0 s / 1.7 GB |
| inner join with `orders`, to a file | 9.0 s / 1.2 GB | 7.5 s / 1.9 GB |
| left join with `orders`, to a file | 10.0 s / 1.2 GB | 9.0 s / 1.9 GB |
| join with a group-by of the same table | 4.1 s / 0.6 GB | 3.9 s / 1.4 GB |
| sort, to a file | 7.9 s / 0.9 GB | 8.9 s / 5.0 GB |
| median, or distinct count, by group | 2.9 s / 0.7 GB | 3.8 s / 2.3 GB |

Read whole: the input of a sort by a categorical or by a key that is not
row-wise, a `concat` of categorical or object columns or one that is the right
table of a left join, both tables of an outer join in order whose keys are not
integers or text, and windows that need the whole column or the
rows after it: `x - x.mean()`, `.over()` without partition columns, negative
shifts, `bfill` and `cum_mean`. So are windows over computed partition keys and
over inputs with categorical or nested columns.

Decimals, dates, time zones and binary columns of a file that pandas did not
write are read as objects, as `read_parquet` does, and operators over objects
hold their input whole too.

### Review of December 24

Random plans of up to five steps over up to three files, at budgets of 2% to
30% of the data, were compared with the plan over the frames in memory, and
every third with the reference evaluator without the optimizer. What they, and
reading the code, found wrong:

- **Sort keys that depend on other rows.** The planner takes the order of a
  join's or group-by's rows as not seen below a sort without ties. A key such
  as `cum_sum()` or `shift()` sees it, and has other values when a filter is
  moved below the sort. `expr_props.is_order_transparent` and `is_row_wise` are
  now asked of sort keys too (`decisions.py`, `join_reorder.py`, the passes,
  `distributed/properties.py`), and `physical/sort/sort.sorts_in_parts` says when a
  sort or a top-k may take its input in parts.
- **Between a join's batches and a sort to a file**, a row limit or
  `x - x.mean()` was applied to each batch (`engine/batches.streamed_aggregate`).
- **Missing keys in semi and anti joins** matched or not, by the type of the
  key and how the join ran. They now match, as in the other joins.
- **Rows without columns.** After a filter, a projection that reads no column
  (a row number, a constant) gave no rows, in memory too, and so did a
  `concat` of which no column is read. One column, the narrowest, is now kept
  for its length.
- **Arrow dates and times of day as keys** could not be hashed, so a group-by,
  a window or a distinct on one failed once it was split.

The rule behind the first two: before an operator is given its input in parts,
in another order or with fewer rows, every expression between it and what sees
the rows has to be row-wise, or order-transparent where only the order changes.

### Review of the code that splits rows by key

The same day the group-by, sort and spill code of the sections above was read
again, and run on random queries with many small batches, with large tables,
and with an error put into its reads and writes. What was wrong:

- **Columns whose type depends on the batch.** NumPy's `int // int` and
  `int % int` give int64, or float64 where a divisor is zero, and which one is
  decided batch by batch. Rows held as int32 or int64 took the infinities of a
  later batch as whole numbers, or stopped with a `TypeError`; equal keys, whole
  in one batch and floats in another, were counted twice. `Partitions` now
  keeps the widest type seen of each NumPy column and reads all pieces in it,
  and a whole float has the hash of the integer (`lazy_rows.float_hashes`).
  `sink_parquet` starts the file over with the wider types (`WiderTypes`),
  which it cannot for a file object: there it raises.
- **Infinities of both signs.** The sum of a group with `inf` in one batch and
  `-inf` in the next came out right, but with both in one batch the partial
  sum is NaN (missing in Arrow), and merging skipped it as a missing value.
  `groupby.partials.merged` marks such groups (a partial sum of only missing
  values is 0, so nothing else gives a NaN) and sets them again;
  `add_at_keys` has a step that adds NaN. The distributed plans did this
  already. A running sum went on from the wrong value when the batch with the
  infinities also held a zero.
- **A budget shared by several queries** did not get back what a group-by,
  window or distinct held when it stopped with an error. `KeyParts` is now a
  context manager, and `_Streamed.let_go` runs on an error too.
- **Parts reduced side by side** changed the dict of column types while
  another thread read it.

Arrow variances of a group with an infinity are missing when the keys are
text, and `inf` or NaN otherwise; this is left.

### Review of the code of December 24 and 25

The code for text keys, two-word keys, runs of equal keys, short keys and Parquet
reads was read again, and run on random queries over files of 22 column types
(several files, empty ones, no statistics, all dtype backends) and over CSV files
whose missing values come late. What was wrong:

- **Missing values that a file does not tell of.** The type of a CSV column comes
  from the first block, that of a Parquet column from its statistics. An integer or
  bool column that turned out to have missing values was still taken for one
  without: `count(x)` counted rows, and `x - x` was 0. Under a small budget a
  distinct over such a Parquet file gave rows twice, for equal keys were integers in
  one batch and floats in the next. See `may_hide_missing` and `FindMissing` in
  [OPTIMIZER.md](../OPTIMIZER.md).
- **NaN beside missing values in an Arrow column.** In batches, the mean of a group
  of NaN was 0, and the first value of a group without one was NaN, not missing.
- **The sum of missing values only** was missing, not 0, when a distinct count came
  with it (Arrow keys, no batches).
- **Categorical columns** changed type from file to file (the smallest codes that hold
  the categories, and none for a file of missing values only), so that the result was
  text, or the query failed. All batches now have one type.
- **A batch without rows** as the last of a join or concat stopped a group-by of text.
- **A sample of a filtered file** failed when the file has a date column that the
  filter does not read.

Arrow leaves the codes of missing values unset in what its group-by returns, and
`unify_dictionaries` follows them: never join the dictionaries of such tables.

### CSV files

A CSV file was read by Arrow in one piece, and what followed did not use all
threads or see the budget. Now `backends/csv_reader.py` gives it in batches, with
the parser of eager `read_csv`: eager cuts a file at line ends and parses the parts
on several threads, and Arrow's reader takes about 1.4 times as long. Each part of 8
MB is parsed, filtered and projected on one thread.

448 MB, 8M rows (an integer, a float, a text and a date column), best of three
runs on 4 cores, seconds / peak memory:

| | before | now | eager | Polars |
|---|---|---|---|---|
| group by number | 0.46 / 1.3 GB | 0.31 / 0.3 | 0.38 / 0.9 | 0.20 / 0.6 |
| group by text | 1.15 / 1.5 | 0.36 / 0.4 | 0.45 / 1.0 | 0.26 / 0.6 |
| filter that keeps 1% | 0.44 / 1.3 | 0.26 / 0.3 | 0.24 / 1.0 | 0.20 / 0.6 |
| sum of a column | 0.38 / 1.2 | 0.23 / 0.3 | 0.21 / 0.8 | 0.16 / 0.6 |
| first ten rows | 2.91 / 0.9 | 0.02 / 0.2 | 0.001 / 0.1 | 0.02 / 0.5 |
| all rows, without the dates | 0.60 / 1.6 | 0.42 / 0.9 | 0.35 / 1.1 | 0.27 / 0.9 |
| all rows | 0.92 / 2.2 | 0.80 / 1.3 | 0.36 / 1.3 | 0.34 / 1.1 |

All rows took longer than in eager pandas mostly for the date column, which eager leaves
as text and the lazy engine makes dates. [Dates of files](#dates-of-files) made that
difference smaller.

- **Types.** They are planned from the first block (1 MB, Arrow's inference). A part
  with a value of another type raises `OtherTypes`, and the query starts again with
  a type that holds both (from the second time on all rows are looked at first).
  The types found are kept for the file while it does not change. A query that
  writes to a file object cannot start again and raises.
- **Quotes.** A part that ends inside of quotes is joined with the next ones.
- **Dates and times** are parsed as text and cast by Arrow: five to ten times faster
  than the parser's own conversion.
- **Arrow still reads** compressed and remote files, the parts of a distributed
  read, separators of several characters and headers of several lines.
- **The budget** now holds for group-bys, sorts, distincts, windows, concats and
  copies to Parquet. At 200 MB, seconds / peak: distinct on two columns 0.52 / 273
  MB, sort to Parquet 2.7 / 328 MB, copy 0.97 / 314 MB, window 0.61 / 202 MB.
- **Joins** take CSV files as they take Parquet files: the largest table streams and
  the others are split by key when they do not fit. What the footers of a Parquet file
  tell is estimated from the first block (`physical/join/csv_tables.py`): the rows
  and the bytes of a value. Nothing relies on these numbers but the choice of the way.
  The range of a key is not known, so a semi or anti join holds the keys rather than
  a byte for each, or splits both tables; an outer join in order takes a sample of
  the key from places spread over the files.

Joins of a file of 381 MB and 8M rows with itself at 200 MB,
seconds / peak:

| | before | now | same data in Parquet |
|---|---|---|---|
| with the 1% of rows a filter keeps | 0.79 / 377 | 0.78 / 140 | 0.32 / 210 |
| with all rows | 0.82 / 543 | 1.1 / 280 | 0.59 / 316 |

The first round of this work had a mistake that this one found: a filter below a chain
of three or more tables only marks its rows, and the marks were lost as the parts of a
CSV file were put together, so the join took all rows. `through_operators` now gives
the rows themselves.

Random queries over Parquet files, run for this change, found three older mistakes: a
distinct above `x - x.mean()` failed under a small budget (the texts were no codes
any more), nullable integers above 2**53 could be rounded (eager's cast from Arrow,
P40 in [the list of eager's gaps](../upstream/P-pandas-eager-gaps.md)), and groups on
disk could not be read when a count was a NumPy array in some batches and an Arrow
array in others.

Then all random checkers ran over CSV files, with the row thresholds of the engine
lowered by chance. Two mistakes were in the reading of CSV files:

- Times with an offset from UTC sent the file to Arrow, which read it whole and
  failed when a later file had another type. The parser's path takes them now.
- `sink_parquet` kept the types of the first attempt when the second one, which
  looks at all rows, found others.

Four were older and not about files: a filter with a global mean and other
aggregates gave its columns in the wrong order; a grouped `count(i // d)` counted
the rows in which `0 // 0` is missing; a group-by on an Arrow time of day failed from
300,000 rows on; and `n_unique` of an Arrow column without a type gave 1, not 0
(Arrow's grouped `count_distinct` counts the missing value of such a column).

### Dates of files

A date column of a file gives `datetime.date` objects, as in eager pandas. They were
made as the file was read. Casting the text of 8M dates takes 0.04 s on 4 cores, making
the objects 0.26 s, and each filter, group-by and sort then compares objects. Now the
engine holds the column as Arrow dates and makes the objects for the result only
(`optimize/held_in_arrow.py`, see [OPTIMIZER.md](../OPTIMIZER.md#dates-and-decimals-of-files)), or none
at all in `sink_parquet`.

The same 8M rows, best of three runs, old and new in turn, seconds:

| | CSV before | CSV now | Parquet before | Parquet now |
|---|---|---|---|---|
| all rows | 0.95 | 0.61 | 0.35 | 0.19 |
| filter on the date | 0.81 | 0.31 | 0.12 | 0.07 |
| latest date | 0.88 | 0.25 | (footer) | (footer) |
| group by date | 1.18 | 0.41 | 0.56 | 0.22 |
| latest date per number | 1.74 | 0.47 | 1.03 | 0.12 |
| distinct dates | 1.02 | 0.46 | 0.53 | 0.20 |
| sort by date and number | 2.15 | 1.09 | 1.61 | 0.74 |

Computed from the date, with objects and now:

| | CSV, objects | CSV now | Parquet, objects | Parquet now |
|---|---|---|---|---|
| filter with `!=` | 0.92 | 0.39 | 0.29 | 0.09 |
| a flag (`d > day`) | 0.85 | 0.36 | 0.49 | 0.10 |
| `d != d.shift(1)` | 1.15 | 0.35 | 0.76 | 0.13 |
| rows of the latest date per number | 2.95 | 0.45 | 1.99 | 0.20 |
| rank | 7.63 | 0.54 | 6.73 | 0.31 |
| sum by year (cast to a timestamp) | 1.09 | 0.44 | 0.72 | 0.25 |
| cast to text | 5.37 | 0.52 | 5.62 | 0.24 |

- **Objects for the result** come from a table with one object for each day between the
  first and the last (`convert.date_objects`), in half the time Arrow takes.
- **Sorts** by Arrow whole numbers, dates and times use the engine's radix sort of their
  integers, not Arrow's `sort_indices`. By a date and a number in Arrow columns: 8.1 to
  1.4 s.

**Parts of a date** (`.dt`) work on such columns too, without a cast. Seconds:

| | CSV | Parquet |
|---|---|---|
| sum by year | 0.45 | 0.10 (0.25 before) |
| sum by year and month | 0.49 | 0.13 (0.54 to 0.70 before) |
| sum by weekday | 0.37 | 0.11 |
| rows at the end of a month | 0.52 | 0.20 |
| `strftime` | 0.61 | 0.34 (3.4 before) |

Group-bys by a computed key now run in batches ("Group-bys with few groups"), and
`strftime` formats each day once when all times are at midnight (`texts_of_days`).
Three older mistakes came up: `r == r` was True for the year `r` of a missing time,
flags such as `is_month_end` of an Arrow time cast to a NumPy type were missing instead
of False, and a join that left no rows of a top-k over a filtered Parquet file raised.

Mistakes found on the way, all older:

- A filter above a distinct, as one side of a join under a budget, was ignored. The
  filter marks its rows (`SelectedArrays`) and `concat_batches` took all of them.
  `join/stream.materialized_batch` now takes the marked ones. **Rule:** whoever keeps or
  joins batches calls it first.
- `sink_parquet` lost the values of an object column written beside Arrow columns.
- The minimum of two Parquet columns, read from the footers, failed when only one of
  them has missing values.
- A function of a whole-column aggregate, such as `col("a").max().fill_null(0)`, raised,
  and `~(col("a").max() > 1)` gave -2 in the reference evaluator. Such a value now counts
  as a column of one row whose result goes to every row.
- A grouped count over many rows of an Arrow column with both `NaN` and missing values
  counted the `NaN`s.

### A warning when a join will not fit

`join.memory.warn_of_large_joins` raises a `MemoryBudgetWarning` before the
query reads anything, when the tables a join holds take more than the budget. Tables with a filter, the lookup of a table that a filtered one
below it reduces first, tables in memory and subqueries are left out: their
size is not known. The message then says "at least", not "about". A join
that does not stream holds all its tables; their sizes are counted, not its
lookups. TPC-H does not warn at the default budget. The check takes under
3 ms a query; opening the files, which the query needs anyway, is done
earlier.

## Tests

`pandas/tests/lazy/test_memory_budget.py` runs group-bys of a Parquet file
at budgets of 64 KB to 1 GB (every key type, both routes, filters, sorts,
the index kept, a filter on the result, top-k, global aggregates, no rows,
Arrow storage) against the same query over the frame in memory, and
checks that spilling happened where it must and that the spill files are
gone after.

`pandas/tests/lazy/test_join_stream.py` runs a star schema from Parquet at
a 4 MB budget: chains that stream into group-bys, computed columns, text
of the streamed table, filters that pass nothing, chains whose order is
seen; the tie check with and without ties (and at a top-k cut, and for a
group-by's order); constant group keys; part compaction in the group-by;
the distinct of a large scan; and scans that build no row index.

`pandas/tests/lazy/test_join_keys.py` checks the numbers given to nullable,
wide and many keys against Python's own comparisons, and joins on them in
memory, streamed and split; `test_text_join.py` does so for text.

`pandas/tests/lazy/test_join_side.py` does the same for all but inner
joins (repeated, sparse and two-part keys, empty sides, names both tables
have, windows and limits above the join) and for joins whose order is seen.

`pandas/tests/lazy/test_csv_joins.py` runs every kind of join over CSV files read in
small parts, with other types found on the way, and checks the estimates.

`pandas/tests/lazy/test_partitions.py` checks the parts themselves: values that
outgrow `int32` in a later batch, in memory and on disk, batches in turn, and
the kernel for ranges.

`pandas/tests/lazy/test_join_ranges.py` checks outer joins whose order is seen
(sorted, skewed, nullable and text keys, two keys, a held side, empty sides) and
the ranges; `test_concat_stream.py` runs concats of files with inputs of other
types, orders and kinds below every consumer.

`pandas/tests/lazy/test_window_stream.py` runs windows, rankings, running
statistics and distincts of a Parquet file at budgets of 100 KB to 3 MB
against the frame in memory (every key type, missing keys, partitions that
share columns or none, order seen and not), and checks the two kernels.

`pandas/tests/lazy/test_parquet_sink.py` compares the files, their footers and
their statistics with pyarrow's own for every column type, and checks failures.

`pandas/tests/lazy/test_sink_parquet.py` writes scans, sorts (ties, text
descending, NaN, computed keys, rows after the sort), group-bys and empty
results at budgets of 256 KB to 1 GB and reads them back against
`collect()`; checks run files are removed, row group sizes, in-memory
frames, write errors; and merges runs of 7-row blocks against a stable
argsort, counting the rows the merge sorts when the input is in order.

`pandas/tests/lazy/test_dependent_rows.py` puts sort keys, limits, filters and
columns that depend on other rows above joins, group-bys and distincts, in
memory and from files at a 60 KB budget, against the reference evaluator.

`pandas/tests/lazy/test_sorted_files.py` sorts files into a file with text and
categorical columns carried as codes, and checks which sorts are not split.

`pandas/tests/lazy/test_groupby_stream.py` runs group-bys of a file in the order
of its key, nearly so and shuffled at budgets of 50 KB to 1 GB against the frame
in memory, and checks the kernels that number keys and add to their places, the
cuts of a run and the file of the parts.

`pandas/tests/lazy/test_groupby_table.py` checks the table of groups, its kernels,
and group-bys whose groups do not all fit it.
`pandas/tests/lazy/test_groupby_numbered.py` does so for text keys, stored as codes
and plain, with budgets that all, some or hardly any of the texts fit.

`pandas/tests/lazy/test_parquet_first_rows.py` compares the first rows of sorts by every
kind of key with a read of the whole file.

`pandas/tests/lazy/test_seen_keys.py` checks the table of the keys seen, its
kernels and the distincts that use it.
`pandas/tests/lazy/test_distinct_two_passes.py` does so for the distincts that read
their files twice, with the cases that start over and errors in either pass.

`pandas/tests/lazy/test_groupby_over_sort.py` runs group-bys, distincts and other
operators above a sort of a file at 100 KB against the frame in memory, and
checks which plans lose the sort and which keep it.

`pandas/tests/lazy/test_sort_ranges.py` checks the ranges of every kind of key
against the order of the sort, and sorts files with many equal keys, one key and
keys about in order against pandas. `test_sorted_files.py` runs each sort by
ranges and by runs.
