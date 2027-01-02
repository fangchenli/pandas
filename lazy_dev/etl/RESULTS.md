# TPC-H scale 100 on Azure

January 1, 2027. Lazy pandas on three machines, and its queries alone on one, at commit
f78ea1e55b. Its job on one machine, its runs with Ray on one machine and its CPU and memory
figures are from commits some hours older, and so are the other engines, on the same kind of cluster: workers
Standard_E16ads_v6 (16 vCPUs, 128 GB, of which a pod gets 108), files in Blob storage in
the same region. Daft 0.7.26, DuckDB 2.0.1, Polars 2.2.0 with its streaming engine.
`usage.py` measured the machines each second.

The other engines run as `other_engines.py` has them, with their own settings but for
Daft's recommended way to move more than 10 GB. Nobody who knows them well has tuned them.
The runs on one machine shared the storage account with up to two others at the same time.

## The daily job, 104.5 GB of raw files, one run each

| | Seconds | `order_lines` | `daily_revenue` | Check of the raw files | CPU used | Most memory on a machine |
|---|---|---|---|---|---|---|
| Lazy pandas, Ray, 3 machines | 132 | 96 | 12 | 19 | 60% | 75 GB |
| Lazy pandas alone, 1 machine | 446 | 363 | 20 | 59 | 38% | 103 GB |
| Lazy pandas, Ray, 1 machine | 453 | 361 | 17 | 69 | 49% | 115 GB |
| Daft, 3 machines | 560 | 459 | 28 | 65 | 41% | 7 GB |
| DuckDB, 1 machine | 562 | 498 | 9 | 50 | 37% | 108 GB |
| Daft, 1 machine | 1,628 | 1,351 | 78 | 181 | 40% | 8 GB |
| Polars, 1 machine | out of memory after a minute | | | | | |

Every run that ended counted 599,437,568 order lines. The revenue is 21,774,483,640,361.21;
Daft on one machine is 0.01 higher and DuckDB 0.93, probably from adding in another order.

Three machines are 3.4 times as fast as the engine alone on one.

## The 22 queries

Sums of the first and of the fastest runs of each query, of three runs (two with lazy pandas
and Ray on one machine).

| | First runs | Fastest runs | CPU used | Most memory on a machine |
|---|---|---|---|---|
| DuckDB, 1 machine | 109 | 52 | 83% | 31 GB |
| Lazy pandas, Ray, 3 machines | 104 | 96 | 57% | 41 GB |
| Lazy pandas alone, 1 machine | 212 | 171 | 59% | 38 GB |
| Polars, 1 machine | 176 | 161 | 68% | 33 GB |
| Lazy pandas, Ray, 1 machine | 236 | 231 | 72% | 89 GB |
| Daft, 3 machines | lost | 673 | 33% | 18 GB |
| Daft, 1 machine | 1,862 | one run only | 33% | 21 GB |

All answers equal those of lazy pandas alone. DuckDB reads almost nothing from storage
after its first run, and the others read the files each time.

The engine alone took 180 s (first runs) and 148 s (fastest) some hours earlier. It used the
same CPU time and read the same 159 GB then, but the data arrived faster. So three machines
are 1.5 to 1.8 times as fast as it. They send 26 GB to each other, of which q10 sends 6.4 and
q7 4.6. q18 takes 3.6 s against 6.4, and sends 0.04 GB instead of 10.6 since files in the
order of a key are cut where its values end (`DISTRIBUTED.md`, "Parts of a file"). q21 takes
8.8 s against 15.2, and sends 1.8 GB instead of 7.5.

## One machine with files kept in memory

The engine on one machine keeps the parts of files that it downloaded
(`pandas/lazy/file_cache.py`). Measured at commit 5f074c9944, all runs one after the other on
the same machine (16 hardware threads, 8 cores). Every query runs three times in a process
of its own. Two runs of the engine with each number of threads.

| | First runs | Fastest runs | CPU used | Most memory |
|---|---|---|---|---|
| DuckDB | 104 | 51 | 82% | 31 GB |
| Lazy pandas, 16 threads (default) | 184, 171 | 80, 80 | 66% | 48 GB |
| Lazy pandas, 8 threads | 173, 178 | 88, 88 | 42% | 49 GB |

All answers are equal. Without files kept, at commit 41bee3101c, with 8 threads and worse plans
for five queries, the fastest runs took 147 s, and 99 s with them kept. Lazy pandas is faster
than DuckDB in q2, q11 and q18.

## What is left

- **q2 and q16** take 1.8 and 1.6 s on three machines against 1.5 and 1.4 s alone.
- **Workers download files again for every query.** The engine on one machine keeps them.
- **DuckDB is 1.55 times as fast** with the files in memory. q6, which only reads, filters and
  adds up, takes 2.0 s against 0.9; q3, q5, q10, q12, q19 and q21 also take 1.7 to 2.3 times as
  long. Of q6's CPU time, Arrow's Parquet reader is 70% here (40% is Snappy), and that alone
  is more than DuckDB needs for the whole query. Files with LZ4 instead of Snappy have the same
  size (2% more): q6 then takes 32% less CPU time, and 22% less in DuckDB (one thread, two
  files of scale 10).
- **q10 downloaded 1.1 GB again** in each run above. Its customer texts were over a limit of
  256 MB. Now up to half of the file cache is kept; not measured on Azure.
- **Ray on one machine** takes 1.6 times as long as the engine alone for the queries
  (fastest runs), and holds more than twice the memory.
- **Losing a machine** was tried at commit 84eb0d4dd5: with a worker's pod deleted after
  66 s, the job took 299 s instead of 176, with the right totals. Ray ran 143 tasks again.
  A machine that dies at once has not been tried.

The cluster existed for 53 minutes for lazy pandas, about $2.50, and for about 2 hours 45
minutes with all engines, about $9. Each of the two runs with files kept took about an
hour with one worker machine, about $1.20 (estimates, not the bill).
