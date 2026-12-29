# Lazy pandas, Polars, DuckDB and Quixote on three benchmarks

Two sets of runs: Parquet files on 4 threads (2026-12-29, with Quixote and fair
settings for DuckDB), then all threads and tables in memory (2026-12-27).

## Parquet files, 4 threads (2026-12-29)

After Wes McKinney's post on [Quixote 0.6.0](https://kenn.io/blog/quixote-0-6-0/),
which names two ways to time DuckDB unfairly. Our scripts had both.

- **Machine:** a 4-core cloud container; its speed drifts by up to 10% between runs.
- **Versions:** lazy pandas at `d76b62555e` (ClickBench V2 and the last pass on
  V1 files: `7d42dd7076`, which changes only V2 files),
  Polars 2.2.0, DuckDB 2.0.1, Quixote 0.6.0 (alpha, MIT), PyArrow 27.0.0, Python 3.13.
- **Files:** written by DuckDB, the same for all engines, in the page cache.
  V1 and V2 are its two sets of Parquet encodings; V2 stores numbers as
  differences (`DELTA_BINARY_PACKED`) and texts by their lengths.
- **Times:** least of all runs of a query, then added up.
- **Lazy pandas is faster now than in these tables.** They were taken before `f9639c4b09`.
  Until then, in a container with a memory limit, files read more than once counted as
  used memory, so a repeated query had about half its memory budget. That commit and the two
  before it also made queries faster. Measured apart from these tables, scale 10, V1
  files, 4 threads, least of 3, lazy pandas and DuckDB: TPC-H 13.8 and 10.1 s, TPC-DS
  38.0 and 32.8 s. Polars and Quixote were not run again.

Total (ms), lower is better:

| benchmark | files | lazy pandas | Polars | DuckDB | Quixote |
|---|---|---:|---:|---:|---:|
| TPC-H, scale 10 | V1 | 19,165 | 16,694 | 12,453 | **9,205** |
| TPC-H, scale 10 | V2 | 12,254 | 16,660 | 8,881 | **5,224** |
| ClickBench, 10M rows | V1 | 10,602 | 7,944 | 9,039 | **5,685** |
| ClickBench, 10M rows | V2 | 11,776 | 8,818 | 8,677 | **5,145** |
| TPC-DS, scale 1 | V1 * | 11,002 | 6,233 | **5,799** | 7,333 |
| TPC-DS, scale 1 | V2 | 10,141 | 5,968 | **5,345** | 6,646 |
| TPC-DS, scale 10 | V1 * | 54,364 | 46,666 | **37,724** | 61,433 |

The typical query (geometric mean, ms):

| benchmark | files | lazy pandas | Polars | DuckDB | Quixote |
|---|---|---:|---:|---:|---:|
| TPC-H, scale 10 | V1 | 681.1 | 541.3 | 467.3 | **327.2** |
| TPC-H, scale 10 | V2 | 447.2 | 519.5 | 326.0 | **164.4** |
| ClickBench, 10M rows | V1 | 104.4 | 66.8 | 77.6 | **43.3** |
| ClickBench, 10M rows | V2 | 110.6 | 73.5 | 73.5 | **41.3** |
| TPC-DS, scale 1 | V1 * | 93.1 | 46.0 | 47.0 | **37.9** |
| TPC-DS, scale 1 | V2 | 86.0 | 43.1 | 42.5 | **31.8** |
| TPC-DS, scale 10 | V1 * | 384.4 | 260.0 | **236.9** | 251.8 |

Queries on which each engine is the fastest:

| benchmark | files | lazy pandas | Polars | DuckDB | Quixote |
|---|---|---:|---:|---:|---:|
| TPC-H, scale 10 | V1 | 1 | 0 | 1 | **20** |
| TPC-H, scale 10 | V2 | 1 | 0 | 1 | **20** |
| ClickBench, 10M rows | V1 | 1 | 5 | 2 | **35** |
| ClickBench, 10M rows | V2 | 0 | 5 | 3 | **35** |
| TPC-DS, scale 1 | V1 * | 0 | 20 | 19 | **60** |
| TPC-DS, scale 1 | V2 | 0 | 16 | 19 | **64** |
| TPC-DS, scale 10 | V1 * | 1 | 32 | 23 | **43** |

A star marks a single pass.

- **Quixote is the fastest on TPC-H and ClickBench.** On TPC-DS its typical query is
  near the best, but a few queries are slow (scale 10: q22 6.7 s against 0.6 for
  DuckDB, q67 6.7 against 2.9, q23 5.2 against 2.7), and its total at scale 10 is the highest.
- **Lazy pandas is the slowest on the typical query everywhere but TPC-H from V2 files**,
  where Polars is. Arrow does its reading. Furthest behind DuckDB, which
  runs the same SQL text, on TPC-DS at scale 10: q61 685 against 102 ms (in a
  repeat; 1,579 in the pass above), q34 636 against 186, q71 1,003 against 309.
- **V2 files help on TPC-H**: lazy pandas 36% less in total, DuckDB 29%, Quixote
  43%, Polars none. On TPC-DS the gain is small, on ClickBench it is within the noise
  between runs.
- **Answers:** TPC-H 22 of 22 and ClickBench 43 of 43 agree on all engines. TPC-DS runs
  99 of 99, and differs only in q30 (Polars) and q78 (rounding), as explained under
  "Answers" below.

### What was unfair to DuckDB

- `con.sql(text).to_arrow_table()` plans every query twice. `con.execute(text)` plans once.
- With views on Parquet files each plan reads the files' footers again.
  `parquet_metadata_cache`, off by default, keeps them. Lazy pandas and Quixote keep theirs.

DuckDB alone, total and typical query (ms):

| benchmark | old call | planned once | and footers kept | same, V2 files |
|---|---:|---:|---:|---:|
| TPC-DS, scale 1, Parquet | 7,020 / 57.9 | 6,345 / 51.3 | 6,066 / 48.8 | 5,785 / 46.1 |
| ClickBench, 10M rows, Parquet | 9,813 / 99.7 | 9,498 / 88.6 | 9,409 / 80.4 | 9,240 / 76.7 |
| TPC-H, scale 10, Parquet | 14,093 / 536 | 13,611 / 515 | 13,470 / 507 | 9,411 / 348 |
| TPC-DS, scale 1, in memory | 3,559 / 25.9 | 3,399 / 24.2 | | |
| ClickBench, 10M rows, in memory | 5,344 / 33.8 | 5,361 / 32.7 | | |
| TPC-H, scale 10, in memory | 11,999 / 348 | 11,138 / 334 | | |

It matters most for short queries. Two totals from 2026-12-27 are close enough to turn
in DuckDB's favour: TPC-DS at scale 1 from Parquet (Polars 3,474, DuckDB 3,685) and
ClickBench with 10M rows in memory on 16 threads (Polars 1,424, DuckDB 1,500).

### Problems with V2 files

- DuckDB 2.0.1 writes 32-bit numbers that lie far apart in a way the format does not allow,
  and Arrow cannot read them (ClientIP and RemoteIP of ClickBench). DuckDB 2.1 fixes it
  (note DK1 in `docs/upstream`). The ClickBench V2 file was therefore written by
  the build 2.1.0.dev2612211253. The TPC files are not affected.
- Lazy pandas failed on texts stored by their lengths (note AG33); fixed in `5f72687fab`.

# In memory and on 16 threads (2026-12-27)

**DuckDB's times in this part are a little too high.** They were taken before the
correction described above, and have not been taken again, as that needs a rented
machine.

TPC-H, ClickBench and TPC-DS on one machine, on lazy-pandas at `6c385d9c4b`.
"Before" is `cbb089ed75`, without the work on many cores and small queries, run in
turns with the others.

- **Machine:** RunPod pod, 16 vCPU of an AMD EPYC 9575F (8 cores with two
  threads each), 128 GB. Other tenants kept the shared host busy (a load of 30 to 125
  on its 128 threads), so every engine was slower than in the comparison before this
  one (`3a60462739`, in the history of this file). Compare columns, not dates.
- **Versions:** Polars 2.2.0, DuckDB 2.0.1, NumPy 2.5.5, PyArrow 27.0.0,
  Python 3.13.
- **Times:** each query's best of nine runs (three passes, best of three after
  a warm-up run in each), then added up. Every engine reads its own
  in-memory tables unless the row says Parquet. Rows with a star are from
  one pass only.

## Totals (ms, lower is better)

| benchmark | threads | lazy pandas | Polars | DuckDB | lazy pandas before |
|---|---:|---:|---:|---:|---:|
| TPC-H, scale 10 | 16 | 1,466 | 3,399 | 1,624 | **1,432** |
| TPC-H, scale 10 | 4 | **1,734** | 5,663 | 3,746 | 2,037 |
| TPC-H, scale 1 * | 4 | **332** | 600 | 534 | 347 |
| ClickBench, 10M rows | 16 | 1,737 | **1,424** | 1,500 | 1,945 |
| ClickBench, 10M rows | 4 | **2,317** | 2,538 | 3,450 | 2,473 |
| ClickBench, 2M rows | 16 | 529 | **441** | 471 | 572 |
| ClickBench, 2M rows | 4 | **525** | 673 | 714 | 538 |
| ClickBench, 10M rows, Parquet * | 16 | 5,846 | **2,844** | 3,532 | |
| TPC-DS, scale 10 | 16 | 17,323 | 12,270 | **6,774** | 21,275 |
| TPC-DS, scale 10 | 4 | **19,814** | | | 23,355 |
| TPC-DS, scale 1 | 16 | 5,323 | 2,423 | **1,850** | 6,166 |
| TPC-DS, scale 1 | 4 | 4,626 | 2,740 | **1,981** | 4,894 |
| TPC-DS, scale 1, Arrow frames * | 16 | 5,608 | 2,518 | **1,981** | |
| TPC-DS, scale 1, Parquet * | 16 | 8,784 | **3,474** | 3,685 | |

## The typical query (geometric mean, ms)

| benchmark | threads | lazy pandas | Polars | DuckDB | lazy pandas before |
|---|---:|---:|---:|---:|---:|
| TPC-H, scale 10 | 16 | **56.5** | 95.4 | 59.2 | 57.9 |
| TPC-H, scale 10 | 4 | **66.1** | 159.4 | 127.1 | 77.4 |
| TPC-H, scale 1 * | 4 | **13.9** | 20.6 | 20.9 | 14.4 |
| ClickBench, 10M rows | 16 | 18.7 | 12.4 | **11.2** | 22.6 |
| ClickBench, 10M rows | 4 | 24.4 | **17.6** | 20.1 | 24.4 |
| ClickBench, 2M rows | 16 | 7.7 | **5.0** | 5.5 | 8.2 |
| ClickBench, 2M rows | 4 | 6.9 | **5.2** | 6.2 | 7.1 |
| ClickBench, 10M rows, Parquet * | 16 | 74.7 | **34.4** | 48.2 | |
| TPC-DS, scale 10 | 16 | 102.1 | 65.0 | **39.9** | 123.9 |
| TPC-DS, scale 10 | 4 | **113.4** | | | 124.3 |
| TPC-DS, scale 1 | 16 | 38.9 | 19.1 | **15.0** | 47.1 |
| TPC-DS, scale 1 | 4 | 34.0 | 19.9 | **14.9** | 36.7 |

At 16 threads lazy pandas is the fastest of the three on 9 of 22 TPC-H
queries (scale 10), 1 of 43 ClickBench queries (10M rows) and 2 of 99 TPC-DS
queries (scale 10).

## 4 threads against 16

Each query at 4 and at 16 threads in turn (least of the runs, in total, ms):

| benchmark | 4 threads | 16 threads | slower on 16 |
|---|---:|---:|---|
| TPC-DS, scale 10 | 18,751 | 17,216 | q16, q74, q14, q76, q75, q81, q18 and some small ones |
| TPC-DS, scale 1 | 4,146 | 4,345 | many, by a few ms each |
| TPC-H, scale 10 (median) | 1,737 | 1,524 | none for certain |
| ClickBench, 10M rows | 2,081 | 1,770 | |
| ClickBench, 2M rows | 585 | 528 | |

TPC-DS at scale 1 is 5% slower in turns (15% in the table above, where the two
were minutes apart). At scale 10, q16 (194 and 258 ms) and q76 (147 and 183 ms) were
measured again and stayed slower. Their steps on a single thread took more CPU time for
the same work (145 and 201 ms), as they then share a core with another thread; on a
machine this busy that cannot be told from the load of the other tenants.

TPC-H q9 and q13 look slower than before in the last table. In turns they were not (q9
221 and 251 ms, before 308 and 249; q13 126 and 147 ms, before 139 and 124).
ClickBench q34 and q35 had become about 8% slower. Since then long texts are hashed on
all threads again: in one pass q34 took 85 ms, 90 to 100 before and 104 to 111 without it.
A second pass was too disturbed to tell. The other tables are without this change.
## What to know when reading the tables

- **The engines do not all run the same form of a query.** On TPC-H and
  ClickBench, lazy pandas and Polars run hand-written queries and DuckDB runs
  SQL. On TPC-DS, lazy pandas and DuckDB run the same SQL text and Polars
  runs NVIDIA's hand-written translations. Some of those do work that the
  SQL engines have to find for themselves: q88 is one pass over the sales
  where the text has eight.
- **Parsing and planning count** for all engines, in every run.
- **The lazy engine has been tuned on all three benchmarks**, on TPC-H the most.
- **Polars' streaming engine** was no faster overall when last tried (`3a60462739`).
- `bench_tpcds.py` (DuckDB's own text of the queries, a single cold run each,
  4 CPUs) gave 5.0 s for lazy pandas and 2.8 s for DuckDB, 99 of 99 equal.

## Answers

TPC-H 22 of 22 and ClickBench 43 of 43 agree on all engines. TPC-DS runs 99
of 99 on all engines, and at scale 1 all answers agree with DuckDB's but these two:

- q30, Polars: the translation adds up a group of missing amounts to 0, where
  SQL gives NULL. With that sum in the SQL text the answers are equal.
- q78, Polars: a ratio rounded to two places comes out 0.01 apart, as it lies on
  the half.

At scale 10, lazy pandas and DuckDB agree on all but 2 rows of q78, for that reason.

## Where lazy pandas loses most

- **TPC-DS at scale 10** (ms, lazy pandas / better of the other two / lazy pandas
  before): q67 1,517 / 631 / 2,039, q51 1,199 / 414 / 1,485, q4 881 / 332 / 792,
  q11 758 / 231 / 690, q78 754 / 324 / 1,036, q74 576 / 186 / 885, q87 530 / 103 / 734,
  q72 530 / 130 / 592, q38 443 / 94 / 658, q65 376 / 64 / 400. These ten are 7.6 of
  the 17.3 s.
- **Parquet:** twice Polars' time on ClickBench (q34 677 / 148, q35 573 / 145,
  q29 554 / 281) and two and a half times on TPC-DS (q67 323 / 89, q23 264 / 63,
  q78 262 / 61, q80 220 / 40, q49 207 / 29).
- **ClickBench in memory:** q29 428 / 212, q19 151 / 55, q35 109 / 78, q17 64 / 36,
  q14 59 / 31, q38 29 / 9, q27 20 / 3.

## TPC-H, scale 10, 16 threads (ms)

| query | lazy pandas | Polars | DuckDB | lazy pandas before |
|---:|---:|---:|---:|---:|
| q1 | 67.4 | 118.7 | 124.0 | 56.1 |
| q2 | 14.2 | 83.2 | 17.3 | 19.1 |
| q3 | 70.1 | 79.5 | 62.5 | 74.3 |
| q4 | 80.2 | 49.1 | 54.6 | 79.4 |
| q5 | 64.5 | 116.0 | 63.2 | 77.4 |
| q6 | 26.4 | 19.8 | 24.5 | 18.9 |
| q7 | 48.2 | 265.5 | 65.6 | 60.0 |
| q8 | 36.8 | 51.3 | 56.0 | 45.4 |
| q9 | 162.5 | 252.2 | 170.9 | 119.0 |
| q10 | 76.4 | 135.7 | 144.0 | 93.5 |
| q11 | 16.6 | 28.8 | 9.9 | 22.8 |
| q12 | 54.8 | 64.7 | 62.5 | 54.1 |
| q13 | 126.2 | 149.2 | 125.7 | 97.2 |
| q14 | 50.8 | 31.5 | 50.4 | 49.7 |
| q15 | 39.8 | 33.3 | 31.0 | 40.3 |
| q16 | 53.5 | 40.1 | 51.9 | 62.1 |
| q17 | 49.2 | 318.8 | 52.8 | 51.5 |
| q18 | 102.3 | 264.4 | 154.6 | 98.1 |
| q19 | 79.5 | 64.3 | 71.9 | 73.2 |
| q20 | 63.5 | 209.5 | 52.7 | 56.4 |
| q21 | 145.5 | 955.9 | 142.9 | 132.8 |
| q22 | 37.2 | 67.5 | 34.9 | 51.2 |

## Running it again

    python lazy_dev/benchmarks/bench_tpch_engines.py --data DIR --threads 16
    python lazy_dev/benchmarks/bench_clickbench.py --data DIR --sql DIR --files 10 \
        --threads 16 --engines "lazy pandas,Polars,DuckDB"
    python lazy_dev/benchmarks/bench_tpcds_engines.py --data DIR --cudf DIR --threads 16

For files, with Quixote (`pip install quixote-engine`, not `quixote`), add
`--source parquet --parquet-version V1` or `V2` to each. ClickBench needs
`"lazy pandas,Polars,DuckDB,Quixote"` as its engines. `sql_engines.py` holds the
settings of DuckDB and Quixote.

The docstring of each script says where its data and queries come from.
