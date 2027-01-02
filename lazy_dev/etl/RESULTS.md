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

## Files kept in memory

The engine on one machine keeps the parts of files that it downloaded
(`pandas/lazy/file_cache.py`), measured at commit 41bee3101c, all runs one after the other
on the same machine. Every query runs three times in a process of its own.

| | First runs | Fastest runs | CPU used | Most memory | Read in the fastest runs |
|---|---|---|---|---|---|
| DuckDB | 103 | 52 | 83% | 30 GB | 1.3 GB |
| Lazy pandas | 196 | 99 | 42% | 47 GB | 1.4 GB |
| Lazy pandas once more | 180 | 99 | 42% | 47 GB | 1.6 GB |
| Lazy pandas, no files kept | 201 | 147 | 60% | 35 GB | 158 GB |

All answers are equal. The first runs download as much as before.

## What is left

- **q2 and q16** take 1.8 and 1.6 s on three machines against 1.5 and 1.4 s alone.
- **Workers download files again for every query.** The engine on one machine keeps them.
- **Two causes of the distance to DuckDB are fixed since** and not measured on Azure yet. The
  engine used at most 8 threads, and the machine has 16 hardware threads. And for files at
  URLs the planner left filters out when it estimated how large a table is, so q2, q4, q9,
  q17 and q20 got other plans than from local files (at scale 10 on 4 cores q17 takes 0.7 s
  instead of 1.4, q20 0.7 instead of 1.2). The processor time was about that of DuckDB before
  (660 and 690 core-seconds for the fastest runs).
- **Ray on one machine** takes 1.6 times as long as the engine alone for the queries
  (fastest runs), and holds more than twice the memory.
- **Losing a machine** was tried at commit 84eb0d4dd5: with a worker's pod deleted after
  66 s, the job took 299 s instead of 176, with the right totals. Ray ran 143 tasks again.
  A machine that dies at once has not been tried.

The cluster existed for 53 minutes for lazy pandas, about $2.50, and for about 2 hours 45
minutes with all engines, about $9. The runs with files kept took 59 minutes with one
worker machine, about $1.20 (estimates, not the bill).
