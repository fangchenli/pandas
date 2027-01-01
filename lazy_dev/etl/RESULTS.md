# TPC-H scale 100 on Azure

January 1, 2027, commit 84eb0d4dd5, workers Standard_E16ads_v6 (16 vCPUs, 128 GB), files
in Blob storage in the same region. One run of each job. The queries ran three times, with
Ray on one machine twice. `usage.py` measured the machines each second.

## The daily job, 104.5 GB of raw files

| | Seconds |
|---|---|
| Ray, 1 machine | 489 |
| Ray, 3 machines | 176 |
| Ray, 3 machines, one worker deleted after 66 s | 299 |

Every run gave 599,437,568 order lines and revenue 21,774,483,640,361.21. Three machines
are 2.8 times as fast as one (92% efficiency). The number of partitions is the default, 60
for 12 task slots.

The steps on three machines:

| | Seconds | CPU used | Slots used |
|---|---|---|---|
| `order_lines` | 138.0 | 44% | 82% |
| `daily_revenue` | 11.1 | 39% | 48% |
| check of the raw files | 21.5 | 72% | 92% |
| checks of the two tables | 1.4 | | |

The most memory on a machine was 71 GB. Ray wrote nothing to disk.

## The 22 queries

| | First runs | Fastest runs | CPU used |
|---|---|---|---|
| Engine alone, 1 machine | 328 | 270 | 35% |
| Ray, 1 machine | | 494 | |
| Ray, 3 machines | 306 | 293 | 22% |
| DuckDB, 1 machine | 104 | 52 | 83% |

Results on Ray equal the engine's. Three machines are slower than the engine on one.

## What held the machines back

**Reading Parquet files on the workers.** The 12 tasks that read in q1 took about 11.6 s
each, with the CPU 14% busy, and q6 took 11.9 s on three machines against 4.7 s with the
engine on one. Each worker read the footers of its files one after the other, again in
every query, and there are hundreds of files. That is fixed since (6ed5ef62fa): with a
slowed store on one small machine, q6 on workers went from 11.3 to 1.8 s and q1 from 7.5 to
2.7 s. It is the likely cause here too, but the fix has not been measured on Azure.

Not in this run either: group-bys over a worker's part in batches (61169be3c7), and the
engine's memory in `order_lines` (ea31aee7f4). The engine alone was not tried in the job.

## Machines

After a worker pod was deleted, its replacement was ready in about 53 s, 30 of them for the
old pod to stop, and Ray ran 143 tasks again. The job took 122 s longer. A machine that dies
at once has not been tried.

The cluster existed for 1 hour 35 minutes, for about $4 (an estimate, not the bill).
