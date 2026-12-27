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
  1856 ms and Polars from 4558 to 3733 ms. Not yet measured where the
  extra threads are lost; the serial work around the kernels (finalize,
  gathers, aggregate merges) is the first suspect.
- Open: join chains whose result is long. q5's chain takes 208-232 ms and
  q3's 133-135 ms of the query (DuckDB runs the whole of q5 in 77 ms and q3
  in 84 ms); q9's chain takes 190 ms.
- Open: large hash aggregates. q13's count per customer over 15M orders
  takes 125-144 ms; q16's aggregate 67 ms; q21's two aggregates 111 and
  89 ms.
- Smaller: q12 (fused pipeline 45 ms, hash join 29 ms), q4 (hash join
  36 ms), q15 (fused pipeline 30 ms, aggregate 23 ms).

## Thread-scaling round (2026-12-20, after the tables above)

Measured with `profile_thread_scaling.py` (wall time and cores per query and
operator) and `profile_serial_sections.py` (where a query runs on one core)
on a second rented instance, not the machine of the tables above: 16 vCPUs
that are 8 cores of an AMD EPYC 9575F with two hardware threads each. From
8 to 16 threads an engine can therefore gain about what hyper-threading
gives, not 2x (the first machine's CPU was not checked for this).

### Result at commit `c5fe880e68`

Four engines, best of 3, 22/22 valid, total / geomean in ms:

| threads | lazy pandas | Polars | DuckDB | GooseDB |
|---:|---:|---:|---:|---:|
| 8 | 1840.1 / 69.5 | 3832.3 / 103.6 | 2071.0 / 72.2 | 4381.6 / 134.2 |
| 16 | 1618.5 / 62.6 | 2946.6 / 80.9 | 1476.1 / 53.4 | 3548.1 / 114.0 |

SF-1 on this machine, 8 threads, best of 5: lazy pandas 312.5 / 12.2,
Polars 424.8 / 14.6, DuckDB 366.8 / 15.1, GooseDB 546.6 / 19.7.

Per query (ms):

| query | lazy 8t | DuckDB 8t | Polars 8t | lazy 16t | DuckDB 16t | Polars 16t |
|---:|---:|---:|---:|---:|---:|---:|
| q1 | 77.3 | 210.2 | 133.4 | 44.4 | 117.6 | 108.0 |
| q2 | 47.4 | 16.6 | 82.6 | 44.2 | 15.9 | 71.1 |
| q3 | 114.4 | 78.0 | 91.4 | 118.5 | 54.6 | 66.8 |
| q4 | 97.0 | 66.5 | 55.3 | 83.5 | 50.0 | 40.8 |
| q5 | 132.6 | 79.3 | 139.9 | 123.3 | 56.6 | 100.9 |
| q6 | 20.8 | 29.8 | 21.9 | 16.8 | 20.5 | 16.7 |
| q7 | 59.3 | 72.1 | 264.7 | 63.9 | 54.4 | 208.6 |
| q8 | 37.6 | 63.2 | 51.3 | 49.3 | 51.5 | 40.9 |
| q9 | 131.9 | 232.7 | 269.0 | 114.4 | 165.2 | 226.3 |
| q10 | 121.1 | 181.2 | 137.3 | 105.9 | 138.7 | 100.7 |
| q11 | 17.5 | 11.0 | 24.7 | 22.6 | 10.1 | 21.2 |
| q12 | 109.8 | 76.1 | 84.0 | 93.2 | 53.7 | 57.8 |
| q13 | 186.6 | 159.5 | 165.2 | 125.7 | 114.7 | 129.1 |
| q14 | 45.9 | 58.4 | 28.1 | 49.8 | 44.6 | 25.1 |
| q15 | 45.4 | 39.3 | 30.3 | 59.3 | 27.2 | 26.0 |
| q16 | 53.2 | 54.1 | 44.9 | 52.2 | 46.5 | 34.8 |
| q17 | 47.4 | 66.0 | 372.1 | 39.5 | 44.1 | 270.5 |
| q18 | 109.8 | 195.7 | 292.2 | 83.7 | 143.0 | 224.2 |
| q19 | 60.8 | 105.0 | 101.4 | 52.4 | 70.8 | 63.3 |
| q20 | 70.2 | 57.7 | 240.3 | 46.4 | 45.2 | 190.7 |
| q21 | 209.2 | 177.1 | 1137.5 | 195.6 | 120.1 | 861.4 |
| q22 | 44.7 | 41.3 | 64.7 | 34.0 | 31.4 | 61.8 |

Lazy pandas alone on this machine, totals over the 22 queries (ms, best of
3, `profile_thread_scaling.py`):

| threads | before the round | after |
|---:|---:|---:|
| 4 | 2679 | 2080 |
| 8 | 2448 | 1736 |
| 16 | 2391 | 1539 |

Join chains went from 1146 / 1051 / 1272 ms at 4 / 8 / 16 threads to
904 / 700 / 582 ms.

### What was found and changed

- Join chains were half the time and did not scale, for three reasons.
- The row order after the joins was restored by one `np.lexsort` whenever
  the mixed-radix row number passed 62 bits, which SF-10's table sizes do
  (84-123 ms on one core in q5 and q10). The rows are now bucketed by the
  leading columns that fit and each bucket sorted by one number, a task per
  kernel call.
- A build side whose keys spread too widely for a position array (900K
  filtered orders over a span of 60M keys) went through the serial hash
  build, 40-90 ms per join. The table is now built across threads in
  cache-sized slot regions (about 4x on 4 cores for 7.3M keys).
- Per-morsel Python work queues for the interpreter lock, so with 131K-row
  morsels more threads made these queries slower. ms at 4 / 8 / 12 / 16
  threads, before the morsel change:

  | query | 131K rows | 524K rows | 2M rows |
  |---|---|---|---|
  | q5 | 154 / 167 / 160 / 194 | 175 / 152 / 140 / 142 | 210 / 192 / 148 / 144 |
  | q7 | 83 / 119 / 137 / 148 | 88 / 57 / 62 / 64 | 93 / 86 / 80 / 68 |
  | q8 | 58 / 46 / 76 / 69 | 41 / 38 / 40 / 47 | 45 / 44 / 46 / 41 |
  | q9 | 181 / 164 / 166 / 189 | 174 / 150 / 128 / 137 | 168 / 125 / 115 / 110 |
  | q10 | 135 / 119 / 111 / 111 | 140 / 114 / 89 / 103 | 137 / 125 / 123 / 106 |

  Join pipelines now take a default morsel of half the 131K default per
  thread past 4 threads (524K rows at 8, 1M at 16). Only join pipelines:
  with the size raised for every pipeline, q2, q4, q15, q19 and q20 lost
  20-60% at 4 and 8 threads.
- q13's count per customer over 15M rows left the one-pass kernel at 2M rows
  for four NumPy passes, much of them on one core; it now counts per row
  chunk across threads (q13 at 16 threads: 259 to 126 ms).

### Still open

- DuckDB leads at 16 threads (1476 vs 1618 ms), by q3, q5, q12, q21, q2,
  q4 and q15.
- q5 spends 170-700 ms of system time per run at SF-10 (64K page faults:
  its arrays pass the allocator's mmap threshold, so every run maps and
  faults them anew; not seen at SF-1). q9 and q21 show the same to a lesser
  degree.
- q3's top-k sort, key factorize and key-uniqueness check (35 ms on one
  core); q7's and q4's string coding (17-24 ms); q16 (84% of its time on
  one core); q12 and q15 fused pipelines at 3-4 cores of 8.
- The root cause behind the morsel-size finding stands: a morsel's kernels
  are called one by one from Python.

## Gaps round (2026-12-20, after the thread-scaling round)

Measured on a third rented machine: Threadripper 7960X, 16 vCPUs that are
8 cores with two hardware threads each, on a shared host under load (its
numbers run 5-15% above the EPYC machine of the round above, so compare
within this section only).

### Lazy pandas alone, before (`aa5856cae3`) and after (`51e2920c86`)

Best of 7 runs, ms; system time and page faults are of the best run.

| | 8 threads before | after | 16 threads before | after |
|---|---:|---:|---:|---:|
| total, 22 queries | 1723 | 1628 | 1741 | 1623 |
| q5 | 146 | 82 | 157 | 86 |
| q5 system time | 415 | 17 | 608 | 71 |
| q5 page faults | 60,135 | 2,852 | 68,790 | 19,936 |
| q3 | 124 | 104 | 120 | 99 |
| q4 | 73 | 66 | 76 | 63 |
| q9 | 137 | 128 | 137 | 126 |
| q7 | 61 | 63 | 70 | 62 |
| q12 | 92 | 101 | 88 | 95 |
| q21 | 208 | 217 | 230 | 228 |

q12 and q21 move by more than their change between two runs of the same
code on this host, so each change was also switched off and on in one
session (8 threads, best / median ms): q21 224 / 255 off, 200 / 207 on;
q12 110 / 116 off, 106 / 109 on; q4 81 / 85 off, 68 / 78 on.

### Four engines at `51e2920c86` (best of 3, 22/22 valid)

| engine | 8 threads total | geomean | 16 threads total | geomean |
|---|---:|---:|---:|---:|
| lazy pandas | 1880.0 | 73.2 | 1825.0 | 70.9 |
| Polars | 5179.5 | 134.2 | 3962.8 | 107.1 |
| DuckDB | 2296.6 | 81.9 | 1783.2 | 63.8 |
| GooseDB | 4593.3 | 142.9 | 3728.4 | 122.3 |

Per query at 16 threads, lazy pandas / DuckDB: q21 254 / 145, q16 105 / 63,
q12 99 / 69, q3 100 / 63, q5 90 / 66, q2 66 / 18, q22 58 / 37, q15 48 / 32,
q11 22 / 12; lazy pandas leads on q1, q8, q9, q10, q13, q17, q18, q19, q20.

### What changed

1. **q5's page faults** were one array: the 240 MB position array over the
   order keys, above the 64 MB limit of the join's buffer pool, so every
   join mapped and faulted it again. The pool now keeps arrays up to
   256 MB (512 MB together).
2. **q3**: the top-k over several keys sorts only the rows whose first key
   is no later than the k-th one (1.1M rows, k = 10: 65 to 2 ms alone);
   the key-uniqueness check runs by row chunk without a temporary.
3. **q4, q12**: `inner_join_indexers_i8` uses the morsel joins' parallel
   hash build from 100K build keys. **q7**: string columns are coded in
   parallel from 64K rows.
4. **q21**: the sorted-key aggregates read a filtered piece's keys and
   distinct-count values through the kept rows instead of gathering two
   300 MB arrays per run.

Numpy's huge-page advice is worth keeping (`NUMPY_MADVISE_HUGEPAGE=0`: q21
226 to 340 ms, five times the faults); glibc's mmap-threshold settings gave
no clear gain. The page-fault and serial-section samplers inflate q21 to
1.7 s, so its wall time under them means nothing.

### Still open

- q21 (254 vs DuckDB 145 at 16 threads): 300-500 ms of system time a run
  remains, from result arrays allocated per run (aggregate outputs, the
  range-mask rows, join gathers).
- q16 (105 vs 63): unchanged, mostly one core. q12: `_conjunctive_mask`
  10 ms on one core. q3: key factorize 11 ms. q2, q11, q15, q22: small
  queries where fixed costs dominate.
- One compiled call per morsel, as its own project.

## q21, q16, q12, q3 round (2026-12-20, after the gaps round)

Measured on a fourth rented machine of the same type (Threadripper 7960X,
16 vCPUs = 8 cores with two hardware threads each). Compare within this
section only.

**This host needed `NUMPY_MADVISE_HUGEPAGE=0`.** Its memory was fragmented
(`compact_stall` in `/proc/vmstat` near 2 million), so NumPy's huge-page
advice made the kernel compact memory inside the page fault: q21 took
16-18 s of system time and 2.5 s of wall time per run with the advice on,
280 ms with it off. Every number below was taken with it off, for all
engines. On a healthy host the advice is still worth keeping (see the gaps
round). Page faults stay costly here even so: a query's time moves with
whether its buffers come back from the allocator already mapped (q16
54 or 97 ms in one session, by the queries run before it), so before and
after were run in the same query order.

### Lazy pandas alone, before (`60a30598b9`) and after (`5782718669`)

Best / median of 7 runs, ms, all 22 queries in order.

| | 8 threads before | after | 16 threads before | after |
|---|---:|---:|---:|---:|
| total, 22 queries (best) | 1814 | 1646 | 1723 | 1567 |
| q16 | 103 / 108 | 45 / 47 | 104 / 105 | 52 / 53 |
| q12 | 101 / 113 | 62 / 62 | 97 / 99 | 59 / 61 |
| q21 | 278 / 296 | 220 / 238 | 245 / 275 | 189 / 204 |
| q21 page faults | 494,566 | 422,073 | 444,431 | 288,785 |
| q3 | 111 / 116 | 108 / 112 | 98 / 105 | 99 / 104 |
| q18 | 129 / 133 | 124 / 130 | 100 / 117 | 92 / 97 |

No query moved the other way by more than this host's run-to-run spread
(q1, untouched, read 72 and 90 ms at 8 threads in the two runs).

### Four engines at `5782718669` (best of 3, 22/22 valid)

| engine | 8 threads total | geomean | 16 threads total | geomean |
|---|---:|---:|---:|---:|
| lazy pandas | 1732.6 | 67.4 | 1731.0 | 67.7 |
| Polars | 4294.6 | 117.6 | 3529.4 | 97.6 |
| DuckDB | 2228.4 | 78.4 | 1705.1 | 61.5 |
| GooseDB | 4399.4 | 139.1 | 3689.1 | 123.8 |

Per query at 16 threads, lazy pandas / DuckDB: q21 216 / 138, q16 52 / 56,
q12 61 / 60, q3 98 / 74; at 8 threads q21 239 / 194, q16 50 / 64,
q12 65 / 83, q3 109 / 89. Still behind DuckDB at 16 threads beyond those:
q2 87 / 17, q4 93 / 57, q5 102 / 63, q15 55 / 31, q11 22 / 11.

### What changed

1. **q16** ran 96% of its time on one core, 57 of 108 ms sorting 1.2M
   (group, value) pairs to count distinct suppliers. Each thread now
   counts the groups whose id hashes to it in a hash set of its own
   (`pairs_nunique_part`), so no two threads write the same group. The
   gathers after its join (two index arrays, the group-key codes, the
   plain columns) go out as one batch of row pieces, and a string key with
   one-byte codes is gathered as bytes and widened after, not widened for
   every row of `part` first.
2. **q12** joined 15M orders to 311K kept lineitems by marking the
   lineitem keys in a byte table over the 60M-wide key range (26 ms, most
   of it faulting the table in) and probing the hits (18 ms), all on one
   core. When the much larger side's keys are strictly increasing, as a
   primary key usually is, each key of the small side is now looked up by
   binary search across the threads (`_sorted_unique_join`). Its two date
   comparisons on the rows the range test kept run in one kernel that
   reads both values in place (`compare_keep_rows`), where gathering both
   columns, comparing and indexing took 12 ms on one core.
3. **q21**: the membership table over 7.3M order keys is cleared and
   marked by slot range across the workers (20 ms on one thread before).
   The two sorted-key aggregates (15M groups each) find their runs first
   and then write group rows and distinct counts straight into the
   outputs; the run sizes are made only for `count` and `mean`. Before,
   every piece returned its arrays and a second pass copied them
   together: 64 bytes of fresh memory per group, now 24.
4. **q3**: the group codes of 305K joined rows (wide-range order keys)
   came from `pd.factorize` on one core, 14 ms. Each thread now hashes the
   keys of its own part and a prefix count over the first appearances
   gives the codes in pandas' order (`_parallel_factorize`). The query's
   one-core share fell from 27% to 17% of its wall time; the time itself
   did not move, the join chain is what is left.

Tried and dropped: running every single join through the morsel join
chain (q12 at SF-1 22 to 36 ms: it loses the fused join-aggregate paths);
a pre-sized serial factorize kernel (no faster than pandas' own); glibc's
`MALLOC_MMAP_THRESHOLD_` / `MALLOC_TRIM_THRESHOLD_` (steadies q16 at
about 52 ms, does nothing for q21, whose arrays are above the 32 MB cap).

### Still open

- q21 (216 vs DuckDB 138 at 16 threads) still maps about 1.2 GB of fresh
  arrays per run: the 38M kept rows of the late-lineitem filter (300 MB)
  and the outputs of two 15M-group aggregates that only feed a filter on
  the distinct count. A semi / anti-join form of those aggregates, or a
  pool for large buffers, is the next step; both are larger changes.
- q3 (98 vs 74): the join chain. q2, q4, q5, q15, q11 as listed above.
- One compiled call per morsel, as its own project.

## q21: the filter on the distinct count runs inside the aggregate (2026-12-20)

Same host as the round above, a new pod, `NUMPY_MADVISE_HUGEPAGE=0` again
for every engine. (The host had recovered by then: with the advice on,
q21 read 133 / 138 ms best / median at 16 threads, 54K page faults.)

q21 groups all of lineitem, and its late rows, by order and counts
distinct suppliers, only to keep the orders with more than one supplier
and with exactly one late supplier. Each aggregate wrote a row, a key and
a count for every one of 15M orders; the filter above then copied the
kept ones, and the join read nothing but the key.

Now the planner moves a filter that compares an `n_unique` with an
integer into the aggregate below it (`PhysicalHashAggregate.having`,
switch `planning/group_filters._GROUP_FILTERS`). Over one sorted int64 key the aggregate
finds each run, counts its distinct values and tests the count in one
pass (`runs_nunique_keep_i8`), writing only the groups that pass. When
the aggregate builds a side of a join chain that reads only its key
(`keys_only`), it writes the keys alone. Any other shape (unsorted key,
other value types, Arrow storage) computes the aggregate as before and
filters its result.

### Lazy pandas alone at `86cf1421f8`, the change off and on in one session

Best / median of 9 runs, ms, all 22 queries in order.

| | 8 threads off | on | 16 threads off | on |
|---|---:|---:|---:|---:|
| q21 | 223 / 235 | 163 / 176 | 203 / 211 | 133 / 150 |
| q21 system time | 706 | 311 | 738 | 240 |
| q21 page faults | 349,697 | 131,129 | 378,599 | 127,266 |
| total, 22 queries (best) | 1638 | 1566 | 1544 | 1480 |

No other query's plan has this shape, so the rest move only by noise.

### Four engines at `86cf1421f8` (best of 3, 22/22 valid)

| engine | 8 threads total | geomean | 16 threads total | geomean |
|---|---:|---:|---:|---:|
| lazy pandas | 1717.8 | 68.0 | 1671.1 | 67.1 |
| Polars | 4448.2 | 121.6 | 3440.8 | 97.1 |
| DuckDB | 2251.4 | 80.1 | 1725.8 | 61.9 |
| GooseDB | 4506.4 | 141.1 | 3759.3 | 123.5 |

q21, lazy pandas / DuckDB: 162 / 139 at 16 threads, 180 / 185 at 8. (In
this benchmark's process, which also holds the other engines' copies of
the tables, lazy pandas runs q21 some 20-30 ms slower than alone.)

Behind DuckDB at 16 threads now: q2 90 / 18, q3 104 / 67, q5 88 / 66,
q4 79 / 62, q15 60 / 34, q21 162 / 139, q22 53 / 40, q11 23 / 11. What q21
still maps per run is mostly the 38M kept rows of the late-lineitem
filter (300 MB of row positions).

## One kernel call per morsel (`5fc1fdb002`)

A morsel of a join-tree pipeline made a kernel call per filter and per
probe, with the interpreter in between (pick buffers, carry the earlier
probes' build rows, count). `lm.MorselProgram` runs all of it, and TPC-H
q5's comparison of two joined columns, under one release of the GIL;
`MorselProgram.results` copies the survivors out in one more. Switch:
`engine/morsel/table_pipeline._COMPILED_MORSELS`. All 44 join pipelines of the 22 queries run
this way.

Machine: 16 vCPU (cpu5m), hugepage advice off. Lazy pandas alone, a call
per step against one call, interleaved, best of 7, ms, default morsel
size (1,048,576 rows at 16 threads, 524,288 at 8):

| | 16 threads steps | one call | 8 threads steps | one call |
|---|---:|---:|---:|---:|
| q3 | 110.8 | 121.2 | 143.2 | 147.8 |
| q4 | 95.3 | 86.1 | 100.8 | 102.7 |
| q5 | 97.9 | 93.1 | 93.3 | 95.9 |
| q7 | 74.3 | 76.0 | 69.9 | 69.0 |
| q8 | 45.4 | 49.6 | 43.4 | 39.3 |
| q9 | 160.2 | 152.3 | 139.6 | 136.0 |
| q10 | 104.1 | 95.1 | 100.5 | 98.6 |
| q12 | 77.1 | 80.2 | 88.6 | 71.6 |
| q18 | 119.7 | 110.0 | 159.5 | 155.4 |
| q21 | 138.6 | 149.0 | 135.1 | 139.7 |
| 13 join queries | 1125.7 | 1119.6 | 1199.4 | 1182.0 |

At the default morsel sizes the change is inside this host's noise (a
query moves 5-10% between runs). The large morsels chosen in the
thread-scaling round had already made the per-morsel interpreter work
rare: a 60M-row table is 57 morsels at 16 threads.

Where it shows is the morsel size. Best of 5, ms, by morsel rows (65,536 /
131,072 / 262,144 / 524,288 / 1,048,576), 16 threads:

| | steps | one call |
|---|---|---|
| q3 | 151 / 113 / 95 / 91 / 88 | 114 / 92 / 86 / 87 / 92 |
| q5 | 257 / 106 / 123 / 135 / 126 | 137 / 108 / 110 / 77 / 79 |
| q7 | 185 / 66 / 72 / 67 / 79 | 115 / 73 / 74 / 64 / 69 |
| q8 | 114 / 48 / 48 / 64 / 58 | 92 / 42 / 43 / 44 / 46 |
| q9 | 489 / 149 / 181 / 172 / 169 | 286 / 144 / 177 / 153 / 144 |
| q10 | 220 / 134 / 129 / 139 / 139 | 203 / 126 / 148 / 125 / 112 |
| q21 | 152 / 137 / 142 / 134 / 140 | 144 / 121 / 123 / 121 / 125 |

Small morsels cost far less than they did (q9 at 65K rows 489 -> 286 ms,
q5 257 -> 137), and q5 and q21 are faster at most sizes, but 65K-row
morsels still lose to 131K and up: what is left per morsel is the
scheduler's hand-off, the projection batches and the sink, not the
probes. The default sizes stay as they are.

At SF-1 on 4 threads (131K-row morsels, 46 per pass over lineitem) the
same A/B gives q5 36.2 -> 29.6 ms, q18 28.8 -> 26.2, q7 23.0 -> 21.3 and
the rest within noise.

### Four engines at `5fc1fdb002` (best of 3, 22/22 valid)

| engine | 8 threads total | geomean | 16 threads total | geomean |
|---|---:|---:|---:|---:|
| lazy pandas | 1776.2 | 68.2 | 1691.0 | 66.7 |
| Polars | 3645.4 | 100.8 | 3373.7 | 91.5 |
| DuckDB | 2068.2 | 74.2 | 1617.4 | 59.3 |
| GooseDB | 4675.7 | 145.6 | 3613.8 | 117.1 |

(A different host from the sections above, so compare engines within the
table, not totals across sections.) q2 is the query that moved since the
last table: 90 ms against DuckDB's 18 before, now 22.9 / 18.5 at 16
threads and 18.0 / 21.3 at 8, from the key filter that goes under its
join chain (`0667952c16`). Behind DuckDB at 16 threads: q3 126 / 59, q4
101 / 58, q5 99 / 66, q15 68 / 30, q22 60 / 36, q11 23 / 12, q20 64 / 50.
