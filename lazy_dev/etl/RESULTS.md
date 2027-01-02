# TPC-H scale 100 on Azure

January 1, 2027, commit 7fd1c87724, workers Standard_E16ads_v6 (16 vCPUs, 128 GB, of which
a pod gets 108), files in Blob storage in the same region. Daft 0.7.26, DuckDB 2.0.1,
Polars 2.2.0 with its streaming engine. `usage.py` measured the machines each second.

The other engines run as `other_engines.py` has them, with their own settings but for
Daft's recommended way to move more than 10 GB. Nobody who knows them well has tuned them.
The runs on one machine shared the storage account with up to two others at the same time.

## The daily job, 104.5 GB of raw files, one run each

| | Seconds | `order_lines` | `daily_revenue` | Check of the raw files | CPU used | Most memory on a machine |
|---|---|---|---|---|---|---|
| Lazy pandas, Ray, 3 machines | 153 | 115 | 11 | 21 | 51% | 75 GB |
| Lazy pandas alone, 1 machine | 448 | 361 | 21 | 62 | 37% | 103 GB |
| Lazy pandas, Ray, 1 machine | 453 | 361 | 17 | 69 | 49% | 115 GB |
| Daft, 3 machines | 560 | 459 | 28 | 65 | 41% | 7 GB |
| DuckDB, 1 machine | 562 | 498 | 9 | 50 | 37% | 108 GB |
| Daft, 1 machine | 1,628 | 1,351 | 78 | 181 | 40% | 8 GB |
| Polars, 1 machine | out of memory after a minute | | | | | |

Every run that ended counted 599,437,568 order lines. The revenue is 21,774,483,640,361.21;
Daft on one machine is 0.01 higher and DuckDB 0.93, probably from adding in another order.

Three machines are 2.96 times as fast as one with Ray, and 2.9 times as fast as the
engine alone.

## The 22 queries

Sums of the first and of the fastest runs of each query, of three runs (two with lazy pandas
and Ray on one machine).

| | First runs | Fastest runs | CPU used | Most memory on a machine |
|---|---|---|---|---|
| DuckDB, 1 machine | 109 | 52 | 83% | 31 GB |
| Lazy pandas, Ray, 3 machines | 137 | 132 | 47% | 49 GB |
| Lazy pandas alone, 1 machine | 319 | 153 | 57% | 38 GB |
| Polars, 1 machine | 176 | 161 | 68% | 33 GB |
| Lazy pandas, Ray, 1 machine | 297 | 290 | 57% | 89 GB |
| Daft, 3 machines | lost | 673 | 33% | 18 GB |
| Daft, 1 machine | 1,862 | one run only | 33% | 21 GB |

All answers equal those of lazy pandas alone. DuckDB reads almost nothing from storage
after its first run, and the others read the files each time.

## What is left

- **Queries that lose on three machines** against the engine alone: q2, q3, q5, q7, q16, q18
  and q21. q18 takes 18.0 s against 6.0 s. Most of the time went into cutting rows for the
  other machines and putting them together, on one thread. Both use all threads since this
  run, and rows that the next join drops are not sent (`DISTRIBUTED.md`). Not measured on
  Azure yet. At SF-10 with Ray on 4 cores, 4 partitions after each other, in seconds: q3 6.6
  before and 2.7 now, q5 10.6 and 4.1, q7 2.7 and 2.0, q18 5.7 and 3.6, q21 10.1 and 4.1. q2
  and q16 (0.6 and 0.7) did not change.
- **Ray on one machine** takes 1.9 times as long as the engine alone for the queries
  (fastest runs), and holds more than twice the memory.
- **First runs of the engine alone** took twice as long as the next ones (q1: 19.5 and
  6.6 s): it opened every Parquet file one by one for its column types. Since this run it
  reads all footers side by side, once. Not measured on Azure yet. On a local Blob server
  with a delay of 30 ms, the first q6 over 70 files takes 1.5 s instead of 5.3.
- **Losing a machine** was tried at commit 84eb0d4dd5: with a worker's pod deleted after
  66 s, the job took 299 s instead of 176, with the right totals. Ray ran 143 tasks again.
  A machine that dies at once has not been tried.

The cluster existed for about 2 hours 45 minutes, for about $9 (an estimate, not the bill).
