# TPC-H at SF-10: lazy pandas vs Polars, DuckDB and GooseDB

Run with `lazy_dev/benchmarks/bench_tpch_engines.py` on 2026-12-20 at commit
`1a5791ebf7`: lineitem 59,986,052 rows, best of 3 after a warm-up run. Each
engine runs on its own in-memory input; results are validated against DuckDB
(22/22 valid on every engine).

Machine: rented cloud CPU instance, 16 vCPUs of an AMD Threadripper 7960X
(AVX-512), 128 GB. Data: `tpchgen-cli parquet -s 10`.

Versions: polars 2.2.0, duckdb 2.0.1, pygoose 0.1.0.

## Totals

| threads | engine | total (ms) | geomean (ms) | geomean vs lazy pandas |
|---:|---|---:|---:|---:|
| 8 | lazy pandas | 2388.2 | 86.3 | 1.00x |
| 8 | Polars | 4557.6 | 121.7 | 0.71x |
| 8 | DuckDB | 2290.2 | 80.9 | 1.07x |
| 8 | GooseDB | 4711.9 | 146.1 | 0.59x |
| 16 | lazy pandas | 2377.3 | 85.7 | 1.00x |
| 16 | Polars | 3733.1 | 101.5 | 0.84x |
| 16 | DuckDB | 1855.9 | 67.3 | 1.27x |
| 16 | GooseDB | 3900.7 | 128.9 | 0.66x |

## Per query, 8 threads

| query | lazy pandas (ms) | Polars (ms) | DuckDB (ms) | GooseDB (ms) |
|---:|---:|---:|---:|---:|
| q1 | 80.8 | 175.7 | 203.3 | 168.7 |
| q2 | 58.9 | 103.9 | 18.2 | 83.8 |
| q3 | 167.9 | 99.4 | 84.3 | 124.3 |
| q4 | 82.1 | 56.2 | 81.1 | 118.9 |
| q5 | 224.6 | 160.6 | 76.8 | 138.6 |
| q6 | 20.3 | 19.5 | 31.6 | 47.5 |
| q7 | 138.2 | 328.1 | 84.4 | 222.2 |
| q8 | 76.4 | 64.6 | 80.8 | 109.9 |
| q9 | 200.6 | 355.4 | 255.3 | 261.6 |
| q10 | 188.3 | 147.3 | 229.2 | 582.1 |
| q11 | 20.8 | 38.6 | 13.8 | 17.1 |
| q12 | 111.5 | 94.3 | 78.4 | 243.0 |
| q13 | 236.5 | 232.9 | 172.9 | 141.9 |
| q14 | 48.3 | 32.7 | 69.8 | 85.5 |
| q15 | 69.3 | 34.4 | 46.2 | 103.9 |
| q16 | 111.6 | 49.6 | 64.4 | 68.9 |
| q17 | 43.8 | 341.3 | 72.5 | 281.2 |
| q18 | 115.7 | 392.3 | 219.3 | 275.9 |
| q19 | 64.4 | 116.8 | 104.0 | 172.7 |
| q20 | 51.7 | 286.8 | 65.0 | 315.3 |
| q21 | 236.9 | 1353.7 | 190.5 | 1099.6 |
| q22 | 39.6 | 73.4 | 48.2 | 49.3 |

## Per query, 16 threads

| query | lazy pandas (ms) | Polars (ms) | DuckDB (ms) | GooseDB (ms) |
|---:|---:|---:|---:|---:|
| q1 | 67.4 | 122.4 | 147.2 | 130.7 |
| q2 | 59.0 | 79.9 | 21.6 | 91.4 |
| q3 | 160.9 | 88.7 | 71.7 | 125.9 |
| q4 | 84.3 | 44.3 | 72.4 | 121.9 |
| q5 | 233.7 | 134.0 | 75.1 | 115.4 |
| q6 | 16.4 | 17.8 | 23.7 | 34.4 |
| q7 | 133.1 | 261.3 | 67.8 | 239.0 |
| q8 | 92.7 | 58.8 | 60.4 | 94.0 |
| q9 | 213.8 | 286.8 | 205.8 | 208.8 |
| q10 | 179.6 | 145.7 | 163.4 | 528.5 |
| q11 | 22.8 | 33.8 | 13.6 | 21.0 |
| q12 | 106.0 | 69.5 | 64.1 | 204.7 |
| q13 | 247.0 | 178.7 | 146.9 | 116.1 |
| q14 | 53.2 | 29.8 | 55.0 | 66.9 |
| q15 | 61.3 | 30.6 | 34.6 | 90.8 |
| q16 | 109.6 | 39.5 | 56.0 | 57.8 |
| q17 | 39.8 | 329.9 | 52.8 | 296.8 |
| q18 | 100.1 | 300.0 | 201.9 | 278.0 |
| q19 | 64.1 | 76.5 | 71.9 | 130.6 |
| q20 | 56.7 | 241.1 | 57.8 | 281.8 |
| q21 | 226.7 | 1085.3 | 145.9 | 621.6 |
| q22 | 49.1 | 78.8 | 46.5 | 44.7 |

## SF-1 on the same machine

At commit `6ae808aee5`, best of 5, total / geomean in ms:

| threads | lazy pandas | Polars | DuckDB | GooseDB |
|---:|---:|---:|---:|---:|
| 4 | 335.1 / 13.6 | 654.4 / 20.6 | 459.5 / 17.3 | 603.2 / 21.7 |
| 16 | 352.1 / 14.2 | 467.4 / 14.8 | 329.2 / 13.1 | 490.6 / 17.9 |

## What SF-10 showed

- Fixed in `1a5791ebf7`: q14 took 139 ms. Its wide inner join (smaller side
  over 500K rows) was sent to `pd.merge` by a payload-width gate that only
  paid off at SF-1 sizes. Without the gate q14 takes 48 ms. The first SF-10
  run, before the fix, totalled 2388.1 / 87.7 ms at 8 threads and
  2463.6 / 89.8 ms at 16.
- Open: lazy pandas gains nothing from 8 to 16 threads (2388 to 2377 ms),
  and at SF-1 it is slower at 16 threads than at 4. DuckDB goes from 2290 to
  1856 ms and Polars from 4558 to 3733 ms. The pools are sized for 8 workers
  by default and much of the per-pipeline work around the kernels (finalize,
  gathers, aggregate merges) is serial.
- Open: join chains whose result is long. q5's chain takes 208-232 ms and
  q3's 133-135 ms of the query (DuckDB runs the whole of q5 in 77 ms and q3
  in 84 ms); q9's chain takes 190 ms.
- Open: large hash aggregates. q13's count per customer over 15M orders
  takes 125-144 ms; q16's aggregate 67 ms; q21's two aggregates 111 and
  89 ms.
- Smaller: q12 (fused pipeline 45 ms, hash join 29 ms), q4 (hash join
  36 ms), q15 (fused pipeline 30 ms, aggregate 23 ms).
