# TPC-H scale 100 on Azure

January 1, 2027, commit 8e02ff2192, workers Standard_E16ads_v6 (16 vCPUs, 128 GB), files
in Blob storage in the same region. One run of each job; queries three times, with Ray on
one machine twice. `usage.py` measured the machines each second.

## The daily job, 104.5 GB of raw files

| | Seconds | CPU used | Cost |
|---|---|---|---|
| Ray, 1 machine, 48 partitions | 1,458 | 22% | $0.61 |
| Ray, 3 machines, 48 partitions | 633 | 19% | $0.67 |
| Ray, 3 machines, 12 partitions (default) | 851 | 15% | $0.90 |
| Ray, 3 machines, 12 partitions, one worker deleted | 1,080 | | |
| Ray, 1 machine, default partitions | disk full after 31 minutes | | |
| Engine alone, 1 machine | out of memory at 108 GiB, also with a budget of 30 GB | | |

Every run that ended gave 599,437,568 order lines and revenue 21,774,483,640,361.21. With
48 partitions, three machines were 2.3 times as fast as one (77% efficiency).

## The 22 queries

| | First runs | Fastest runs | CPU used | Cost of the fastest |
|---|---|---|---|---|
| Engine alone, 1 machine | 522 | 485 | 14% | $0.157 |
| Ray, 1 machine | 888 | 869 | 21% | $0.364 |
| Ray, 3 machines | 317 | 305 | 22% | $0.325 |
| DuckDB, 1 machine | 110 | 52 | 82% | $0.017 |

Results on Ray equal the engine's. DuckDB keeps files in memory after its first run, the
engine does not. Three machines are 1.6 times as fast as the engine on one.

Fastest runs in seconds, and the share of the time that Ray's task slots were in use:

| Query | Engine | DuckDB | Ray, 1 | Ray, 3 | Slots, 1 | Slots, 3 |
|---|---|---|---|---|---|---|
| 1 | 16.25 | 2.40 | 20.57 | 14.30 | 91% | 82% |
| 2 | 2.91 | 1.22 | 4.15 | 2.40 | 71% | 54% |
| 3 | 27.67 | 2.50 | 33.78 | 23.00 | 83% | 72% |
| 4 | 20.02 | 1.43 | 19.78 | 14.33 | 90% | 84% |
| 5 | 31.50 | 2.60 | 94.90 | 19.72 | 36% | 72% |
| 6 | 16.81 | 0.89 | 14.53 | 11.50 | 88% | 84% |
| 7 | 32.29 | 2.82 | 38.97 | 19.92 | 66% | 71% |
| 8 | 37.24 | 2.98 | 17.41 | 9.72 | 89% | 81% |
| 9 | 40.41 | 5.24 | 52.16 | 12.70 | 42% | 77% |
| 10 | 28.44 | 3.35 | 63.80 | 23.13 | 47% | 74% |
| 11 | 1.98 | 1.01 | 1.84 | 1.07 | 73% | 56% |
| 12 | 20.41 | 1.45 | 19.04 | 14.30 | 77% | 71% |
| 13 | 13.25 | 3.99 | 19.17 | 4.43 | 41% | 83% |
| 14 | 23.72 | 1.61 | 33.98 | 13.44 | 44% | 74% |
| 15 | 19.32 | 1.49 | 24.22 | 13.93 | 65% | 71% |
| 16 | 2.01 | 0.79 | 20.63 | 2.51 | 15% | 62% |
| 17 | 27.32 | 2.07 | 41.18 | 13.41 | 56% | 83% |
| 18 | 20.90 | 4.21 | 139.49 | 21.95 | 30% | 78% |
| 19 | 25.17 | 1.61 | 22.88 | 16.42 | 78% | 65% |
| 20 | 29.62 | 2.31 | 43.10 | 17.50 | 49% | 74% |
| 21 | 42.11 | 5.35 | 116.78 | 32.96 | 37% | 67% |
| 22 | 5.67 | 0.90 | 26.57 | 2.75 | 20% | 68% |

## What held the machines back

All but the last two are worked on since (`lazy_dev/docs/DISTRIBUTED.md`), and measured on
one small machine with a slowed store only. The times above are from before.

- **Reading from Blob storage.** In q1 the engine reads 0.4 GB/s on one machine, DuckDB
  1.6 GB/s from the same files. A thread fetched a row group and then decoded it, so
  few requests were open at a time.
- **Too few partitions.** One for each task slot is too few for 100 GB. 48 for 12 slots were 26%
  faster, and the most memory on a machine fell from 108 to 64 GB.
- **Waiting.** In the first step with 12 partitions, no task ran for 165 of 728 s: 58 s before
  the first one, and the first read started again. Planning looked at the start of each of
  about 80 CSV files one after the other, again after every stage. The read started again
  because a part with no missing number came back as integers, not because of the sample.
- **Temporary files.** About 300 GB at 48 partitions and 381 GB at 12, for 104.5 GB of input.
- **Ray's store**: when it was full, tasks waited in steps of 2 s before they wrote to disk.
- **Ray on one machine** ran no task for most of the time in q16 and q22. Not looked at
  separately; the two causes above fit.
- **Memory of the engine alone** goes past its budget in this job.

Work was even: in the queries the busiest machine did at most 7% more than the average.

## Machines

Asked for to ready: 51 to 90 s. Idle ones were removed after 5 to 6 minutes. After a worker
pod was deleted in the middle, Ray ran 20 tasks again and KubeRay had a new pod ready in 29 s.
The pod had 30 s to stop; a machine that dies at once has not been tried.
