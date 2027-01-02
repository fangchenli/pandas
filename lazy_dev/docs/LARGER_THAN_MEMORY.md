# Files, memory and spilling

How the engine reads files, and how a query stays within its memory budget. How each part
came to be, what it measured and what was tried in vain is in the
[log](log/LARGER_THAN_MEMORY.md); the section names below are those of the log.

## One budget per query

`collect(memory_budget="2GB")` or the option `compute.lazy.memory_budget`; by default 60%
of the memory that is free when the query starts (in a container, of what its limit
leaves). `backends/budget.py` counts it:

- An operator that holds rows or groups reserves their bytes. If the budget refuses, it
  writes parts of them to temporary files and goes on.
- The files are in `compute.lazy.spill_dir`, or the system's folder for temporary files.
  They go when the query ends, also after an error.
- Bytes are counted from the buffers of columns, so the process can peak somewhat higher.
- Before a query reads anything, `MemoryBudgetWarning` says if the tables that a join must
  hold will not fit.

`collect(streaming=True)` gives the result as frames, one batch at a time, and
`sink_parquet(path)` writes it to a file. Neither holds the result whole.

## What runs in batches

A scan is read whole if it takes little of the budget, as that is faster. Otherwise it
gives batches of whole row groups, and the operators above it take them:

| Operator | What it does with batches | Module |
|---|---|---|
| filter, columns, limit | each batch by itself | `engine/batches.py` |
| group-by | a partial table per batch, or one table of all groups; if it does not fit, 64 parts by a hash of the key | `physical/groupby/stream.py` |
| join | the largest table streams, the others are held; those that do not fit are split by the key, and the streamed one with them. The table that streams is a file, a concat of files, or the distinct rows of a file | `physical/join/memory.py`, `stream.py`, `side.py`, `split.py` |
| outer join in the order of its keys | both tables in ranges of the key | `physical/join/ranges.py` |
| sort | 256 ranges of the first key, each sorted alone; or sorted runs that are merged | `physical/sort/ranges.py`, `stream.py` |
| distinct | a table of the keys seen, or two passes over the file. `group_by(keys).head(1)` runs as a distinct by the keys | `physical/distinct/` |
| window over groups | parts by a hash of the partition columns | `physical/window_stream.py` |
| running statistics of a column | batch by batch, with the end of the batch before | `physical/running_stream.py` |
| concat | its inputs one after the other | `physical/reshape.py` |

Rules that all of them keep:

- **The answer does not depend on the budget**: neither values, types nor the order of the
  rows. Where the order matters, rows carry the number of their input row.
- **A key has one hash.** `0.0` and `-0.0`, all NaNs and all missing values hash alike, in
  every batch and in both storages.
- **A part is an ordinary table.** The operator that works in memory works on each part, so
  there is one implementation of a group-by or a join to trust.
- **A part that is still too large** is split again by the next bits of the hash.

## Reading Parquet

Arrow decodes; the engine decides what is decoded (`physical/scan/`).

- **Row groups are skipped** by their statistics, by the keys that a join leaves, and for the
  first rows of a sort.
- **The filter's columns first.** The others are read only in row groups with a row left,
  and at these rows.
- **Texts with few values are read as codes**, and a condition on them is tested once per
  value.
- **Numbers go to their place** in one array as each thread decodes them, without a copy.
- **A file that several parts of a query read** is read once (`shared_reads.py`).

## Reading CSV

`backends/csv_reader.py` runs the parser of `pd.read_csv` on pieces of the file, one per
thread. Types are planned from the first block. If a later value does not fit, the query
starts again with a type that holds both.

## Files at URLs

What a query downloads stays in memory for the next ones (`pandas/lazy/file_cache.py`).

- Kept are the bytes as the file has them, compressed: a column of a row group, or a
  range of a CSV file. So another query reads only the columns that are new.
- Each query asks the store for the time of change and the size of its files, as before.
  Parts of a file with another time or size are not used. Nothing is kept of a file that
  changed less than 2 seconds ago, or of a store that does not tell the time.
- The option `compute.lazy.file_cache` limits it: 30% of the memory that is free without
  it by default, 0 for off. Parts not used for the longest time go first. The default
  budget of a query counts this memory as free, and a query that needs it gets it.
- Columns read through Arrow's dataset (many texts) are fetched before any is decoded, and
  kept, up to half of the limit. More than that is read past these parts.
- Files on local disks are not kept: the operating system does that.

## What is still read whole

- A sort by a categorical, or by a key that depends on other rows.
- A concat with categorical or object columns, or as the right table of a left join.
- Both tables of an outer join in the order of its keys, if these are neither numbers,
  times nor text.
- Windows that need the whole column or the rows after: `x - x.mean()`, `bfill`, negative
  shifts, `cum_mean`; windows over computed partition keys.
- Columns that pandas holds as Python objects, such as decimals.
- `group_by(keys).head(n)` for `n` over 1, or by floats, categories, dates or times in a
  zone.
- A table of an inner join that is the result of a group-by, a sort or another join.
