# Lazy pandas, Polars and DuckDB on three benchmarks (2026-12-27)

TPC-H, ClickBench and TPC-DS on one machine, on lazy-pandas at `3a60462739`.

- **Machine:** RunPod pod, 16 vCPU of an AMD EPYC 9575F (8 cores with two
  threads each), 128 GB. The host is shared; three passes over everything
  gave totals within about 15% of each other.
- **Versions:** Polars 2.2.0, DuckDB 2.0.1, NumPy 2.5.5, PyArrow 27.0.0,
  Python 3.13.
- **Times:** each query's best of nine runs (three passes, best of three after
  a warm-up run in each), then added up. Every engine reads its own
  in-memory tables unless the row says Parquet. Rows with a star are from
  one pass only.

## Totals (ms, lower is better)

| benchmark | threads | lazy pandas | Polars | DuckDB |
|---|---:|---:|---:|---:|
| TPC-H, scale 10 | 16 | **1,077** | 2,702 | 1,442 |
| TPC-H, scale 1 | 4 | **230** | 491 | 394 |
| ClickBench, 10M rows | 16 | 1,467 | **1,176** | 1,450 |
| ClickBench, 2M rows | 16 | 434 | **322** | 378 |
| ClickBench, 2M rows | 4 | **495** | 543 | 706 |
| ClickBench, 10M rows, Parquet * | 16 | 5,005 | **2,466** | 3,274 |
| TPC-DS, scale 10 | 16 | 18,761 | 10,410 | **5,912** |
| TPC-DS, scale 1 | 16 | 4,317 | 1,751 | **1,471** |
| TPC-DS, scale 1 | 4 | 3,647 | 2,186 | **1,797** |
| TPC-DS, scale 1, Arrow frames * | 16 | 4,484 | 1,828 | **1,511** |
| TPC-DS, scale 1, Parquet * | 16 | 9,181 | **2,407** | 2,792 |

## The typical query (geometric mean, ms)

| benchmark | threads | lazy pandas | Polars | DuckDB |
|---|---:|---:|---:|---:|
| TPC-H, scale 10 | 16 | **43.2** | 72.4 | 52.0 |
| TPC-H, scale 1 | 4 | **9.6** | 15.4 | 14.8 |
| ClickBench, 10M rows | 16 | 17.5 | 10.1 | **10.0** |
| ClickBench, 2M rows | 16 | 6.9 | **3.5** | 4.1 |
| ClickBench, 2M rows | 4 | 6.7 | **4.4** | 5.8 |
| ClickBench, 10M rows, Parquet * | 16 | 64.6 | **26.7** | 39.5 |
| TPC-DS, scale 10 | 16 | 94.8 | 55.9 | **34.1** |
| TPC-DS, scale 1 | 16 | 34.0 | 12.6 | **11.5** |
| TPC-DS, scale 1 | 4 | 28.5 | 14.6 | **12.9** |

At 16 threads lazy pandas is the fastest of the three on 13 of 22 TPC-H
queries (scale 10), 2 of 43 ClickBench queries (10M rows) and 4 of 99 TPC-DS
queries (scale 10).

## What to know when reading the tables

- **The engines do not all run the same form of a query.** On TPC-H and
  ClickBench, lazy pandas and Polars run hand-written queries and DuckDB runs
  SQL. On TPC-DS, lazy pandas and DuckDB run the same SQL text and Polars
  runs NVIDIA's hand-written translations. Some of those do work that the
  SQL engines have to find for themselves: q88 is one pass over the sales
  where the text has eight.
- **Parsing and planning count** for all engines, in every run.
- **The lazy engine has been tuned on all three benchmarks**, on TPC-H the most.
- **Polars' streaming engine** was no faster overall: TPC-H scale 10 3,214 *,
  ClickBench 10M rows 1,433 *, TPC-DS scale 10 11,076 *, scale 1 1,809 *.
- `bench_tpcds.py` (DuckDB's own text of the queries, a single cold run each,
  4 CPUs) gave 5.0 s for lazy pandas and 2.8 s for DuckDB, 99 of 99 equal.

## Answers

TPC-H 22 of 22 and ClickBench 43 of 43 agree on all engines. TPC-DS runs 99
of 99 on all engines, and all answers agree with DuckDB's but these two:

- q30, Polars: the translation adds up a group of missing amounts to 0, where
  SQL gives NULL. With that sum in the SQL text the answers are equal.
- q78, Polars, and lazy pandas in 2 rows at scale 10: a ratio rounded to two
  places comes out 0.01 apart (2.12 and 2.13), as it lies on the half.

## Where lazy pandas loses most

- **TPC-DS at scale 10** (ms, lazy pandas / better of the other two): q51
  2,135 / 340, q67 1,475 / 518, q59 890 / 90, q78 1,004 / 281, q87 644 / 90,
  q38 573 / 78, q11 693 / 214, q4 795 / 324, q80 453 / 35, q74 540 / 154.
  These ten are 9.2 of the 18.8 s.
- **q59 and q51 grew faster than the data** in this run: 50 to 890 ms and 175 to
  2,135 ms for ten times the rows. Since then, on 4 threads: q59 1,905 to 370 ms
  (DuckDB 280) and q51 3,630 to 2,400 ms (DuckDB 1,050).
- **16 threads are slower than 4 on TPC-DS at scale 1** (4,317 against 3,647
  ms); Polars and DuckDB get faster.
- **Parquet:** twice Polars' time on ClickBench (q34 and q35, group-bys by
  URL, 516 / 143 and 515 / 143 ms) and almost four times on TPC-DS (q9
  506 / 12, q28 324 / 28).
- **ClickBench in memory:** q29 315 / 206, q19 118 / 53, q10 75 / 21, q36 45 / 13.

## TPC-H, scale 10, 16 threads (ms)

| query | lazy pandas | Polars | DuckDB |
|---:|---:|---:|---:|
| q1 | 42.3 | 93.6 | 123.3 |
| q2 | 17.5 | 65.8 | 15.4 |
| q3 | 56.3 | 56.3 | 56.6 |
| q4 | 51.8 | 35.4 | 55.3 |
| q5 | 61.5 | 101.2 | 53.5 |
| q6 | 12.0 | 10.7 | 18.9 |
| q7 | 48.9 | 182.4 | 52.3 |
| q8 | 37.8 | 39.6 | 49.9 |
| q9 | 104.1 | 199.5 | 159.7 |
| q10 | 57.7 | 93.8 | 135.8 |
| q11 | 16.4 | 22.9 | 9.0 |
| q12 | 35.8 | 54.7 | 54.5 |
| q13 | 80.6 | 130.0 | 110.2 |
| q14 | 38.6 | 19.7 | 39.7 |
| q15 | 30.0 | 22.1 | 26.5 |
| q16 | 43.1 | 32.0 | 46.7 |
| q17 | 38.0 | 248.4 | 44.4 |
| q18 | 73.0 | 185.1 | 136.5 |
| q19 | 58.2 | 61.4 | 65.7 |
| q20 | 39.8 | 160.8 | 43.6 |
| q21 | 98.4 | 833.3 | 112.5 |
| q22 | 35.3 | 53.1 | 31.6 |

## Running it again

    python lazy_dev/benchmarks/bench_tpch_engines.py --data DIR --threads 16
    python lazy_dev/benchmarks/bench_clickbench.py --data DIR --sql DIR --files 10 \
        --threads 16 --engines "lazy pandas,Polars,DuckDB"
    python lazy_dev/benchmarks/bench_tpcds_engines.py --data DIR --cudf DIR --threads 16

The docstring of each script says where its data and queries come from.
