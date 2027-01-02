# TPC-H scale 100 on Azure

January 1, 2027. Lazy pandas at commit 945e6b4ed6 (its job with Ray on one machine at
7fd1c87724), the other engines some hours earlier on the same kind of cluster: workers
Standard_E16ads_v6 (16 vCPUs, 128 GB, of which a pod gets 108), files in Blob storage in
the same region. Daft 0.7.26, DuckDB 2.0.1, Polars 2.2.0 with its streaming engine.
`usage.py` measured the machines each second.

The other engines run as `other_engines.py` has them, with their own settings but for
Daft's recommended way to move more than 10 GB. Nobody who knows them well has tuned them.
The runs on one machine shared the storage account with up to two others at the same time.

## The daily job, 104.5 GB of raw files, one run each

| | Seconds | `order_lines` | `daily_revenue` | Check of the raw files | CPU used | Most memory on a machine |
|---|---|---|---|---|---|---|
| Lazy pandas, Ray, 3 machines | 138 | 99 | 11 | 23 | 60% | 75 GB |
| Lazy pandas alone, 1 machine | 446 | 363 | 20 | 59 | 38% | 103 GB |
| Lazy pandas, Ray, 1 machine | 453 | 361 | 17 | 69 | 49% | 115 GB |
| Daft, 3 machines | 560 | 459 | 28 | 65 | 41% | 7 GB |
| DuckDB, 1 machine | 562 | 498 | 9 | 50 | 37% | 108 GB |
| Daft, 1 machine | 1,628 | 1,351 | 78 | 181 | 40% | 8 GB |
| Polars, 1 machine | out of memory after a minute | | | | | |

Every run that ended counted 599,437,568 order lines. The revenue is 21,774,483,640,361.21;
Daft on one machine is 0.01 higher and DuckDB 0.93, probably from adding in another order.

Three machines are 3.2 times as fast as the engine alone on one.

## The 22 queries

Sums of the first and of the fastest runs of each query, of three runs (two with lazy pandas
and Ray on one machine).

| | First runs | Fastest runs | CPU used | Most memory on a machine |
|---|---|---|---|---|
| DuckDB, 1 machine | 109 | 52 | 83% | 31 GB |
| Lazy pandas, Ray, 3 machines | 114 | 107 | 57% | 41 GB |
| Lazy pandas alone, 1 machine | 180 | 148 | 59% | 38 GB |
| Polars, 1 machine | 176 | 161 | 68% | 33 GB |
| Lazy pandas, Ray, 1 machine | 236 | 231 | 72% | 89 GB |
| Daft, 3 machines | lost | 673 | 33% | 18 GB |
| Daft, 1 machine | 1,862 | one run only | 33% | 21 GB |

All answers equal those of lazy pandas alone. DuckDB reads almost nothing from storage
after its first run, and the others read the files each time.

## What is left

- **q18 lost on three machines**: 15.4 s against 5.9 s for the engine alone. The machines
  sent 10.6 GB: groups by order that were whole already, as the files are in the order of
  that key, and all orders before the few large ones were known. Neither moves any more,
  but that has only been measured on one machine: at scale 10 with Ray, 1.6 s instead of
  3.6.
- **q2 and q16** take 1.8 and 1.5 s against 1.3 s each.
- **q21** moved `lineitem` twice: 12.2 s against 14.0 s. The same change lets it stay, also
  measured at scale 10 only: 2.8 s instead of 4.1.
- **Ray on one machine** takes 1.6 times as long as the engine alone for the queries
  (fastest runs), and holds more than twice the memory.
- **Losing a machine** was tried at commit 84eb0d4dd5: with a worker's pod deleted after
  66 s, the job took 299 s instead of 176, with the right totals. Ray ran 143 tasks again.
  A machine that dies at once has not been tried.

The cluster existed for 59 minutes for lazy pandas, about $3, and for about 2 hours 45
minutes with all engines, about $9 (estimates, not the bill).
