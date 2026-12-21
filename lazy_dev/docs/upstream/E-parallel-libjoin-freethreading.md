# E — Parallel sorted merge-join indexer (GH#51364), GIL vs free-threaded

> **STATUS (2026-12-21): unchanged, unfiled.** #51364 still open. On the fork only `perf-parallel-join-driver` and `perf-parallel-libjoin` exist; `bug-read-csv-interpreter-shutdown` and `cln-shared-worker-count` are not on the fork (they were local branches and may be lost). Related, merged since: OUR #72267 (wrap Arrow libjoin output directly) and #66498 (run-end-encoded Arrow intersections); open: OUR #72271.

**Target:** pandas core — `pandas/_libs/join.pyx` + `Index._inner_indexer`.
GH issue [#51364](https://github.com/pandas-dev/pandas/issues/51364) ("PERF:
parallelize libjoin calls"; open, no activity since 2023-02, no open PR).

> **Status (2026-11-10): implemented and measured; all three PRs are waiting
> on a human go-ahead to file.** Three stacked PRs, rebuilt 2026-11-10 after an
> ultrareview (§2).
> - **Step 1 shipped:** our PR **#66578** (merged 2026-08-02) releases the GIL in
>   the numeric sorted merge-join indexers.
> - **PR 1, `BUG`: local branch `bug-read-csv-interpreter-shutdown`**
>   (`ac557a0915` → `e3af0f40ef`, off `main` `31d7aafccc`, standalone). Fixes a
>   bug in every release since 3.1.0: a large `read_csv` raises `RuntimeError`
>   during interpreter shutdown, and also when the pool cannot start a thread
>   (pids limit, `TasksMax`, `ulimit -u`). Two parts: a shutdown check in
>   `readers._default_n_workers`, and a serial fallback whenever our pool's
>   `submit` refuses work (§2). **Never pushed, not filed.**
> - **PR 2, `CLN`: local branch `cln-shared-worker-count`** (`e9084e8c45` →
>   `43d64043b0`, stacked on PR 1). Moves that resolver and the shutdown check
>   into `pandas/core/util/parallel.py` (`max_workers(default_cap)`,
>   `interpreter_shutting_down()`), then the refusal handling as `PoolRefusal`,
>   so the driver doesn't add a second copy of either. **Never pushed, not
>   filed.**
> - **PR 3, `PERF`: the driver, branch `perf-parallel-join-driver`**
>   (`114878de62` → `cd3131c490` → `4309756f2a`), stacked on PR 2. The driver,
>   the thread-start fallback, and one shared numeric merge walk for the serial
>   and chunked kernels. Tests green on both GIL and free-threaded builds
>   (GIL re-run 2026-11-10). **Force-pushed to `origin` 2026-11-10** (was
>   `b68708dde5`), **not filed.**
> - **The free-threading question has an answer: it buys nothing for this
>   kernel.** Free-threaded 3.14t scales no better than GIL 3.11, and trails it on
>   some shapes at 8 workers (§3).
>   The "isolation trap" was the per-chunk concat, and the count/fill split
>   removes it on either interpreter.
> - **Left over from the prototype:** `perf-parallel-libjoin` (2026-07-26) still
>   holds three unsplit pieces: parallel payload gather, monotonic-intersection
>   dedupe, and a doc page on built-in parallelism (§5).

---

## 1. The target, precisely

`inner_join_indexer(left, right)` (`join.pyx`, fused over `numeric_object_t`) is
a **sorted merge-join** over two monotonic-increasing arrays. It returns **three**
arrays: `(result, lindexer, rindexer)`, the joined key values plus both
indexers. It is already a **two-pass** count-then-fill loop. Since #66578 both
passes run under `with nogil(numeric_object_t is not object)`.

**Who calls it.** Only `Index._inner_indexer` (`indexes/base.py`), which is
reached from:
- `Index.join(how="inner")` via `_join_monotonic`, when both sides are
  monotonic increasing, **at least one is unique**, they are not equal, and
  both pass `_can_use_libjoin`;
- `Index.intersection` via `_intersection`, when both pass `_can_use_libjoin`.

`_can_use_libjoin` requires monotonic increasing and **excludes MultiIndex,
RangeIndex and IntervalIndex**. User-facing routes are `DataFrame.join` and
`merge(left_index=True, right_index=True)` on sorted indexes, plus
intersection-driven alignment such as `concat(join="inner")`.

**Not on this path:** `pd.merge` on columns (it factorizes and calls
`libjoin.inner_join` on intp codes, which was already nogil), MultiIndex joins,
`merge_asof` (`asof_join_*`), and non-unique joins (`_join_non_unique`, hash
based). The original version of this doc claimed all of these; it was wrong.

---

## 2. What the driver does (`perf-parallel-join-driver`)

| Piece | Where |
|---|---|
| `inner_join_count_range`, `inner_join_fill_range`: numeric-only `nogil` kernels; fill writes **global** positions (`lbase + i`, `rbase + j`) into a caller-given slice and is hard-bounded by its length. Both run the same `cdef` merge walk as the serial kernel (`4309756f2a`) | `pandas/_libs/join.pyx` (+`.pyi`) |
| Driver `inner_join_indexer`: eligibility → plan → count pass on a pool → prefix-sum offsets → **one** allocation of all three outputs → fill pass on the pool into disjoint slices → assert written == counted | `pandas/core/array_algos/join.py` (new) |
| Worker count: `max_workers(16)` from **PR 2** (min of CPU count, cap and CPUs available to the process unless `mode.max_threads` is set; WASM → 1) | `pandas/core/util/parallel.py` (PR 2) |
| `Index._inner_indexer` routes through the driver | `pandas/core/indexes/base.py` (+3 lines) |
| `mode.max_threads` docstring generalized beyond `read_csv` | `pandas/core/config_init.py` |
| asv `join_merge.py`, whatsnew **v3.2.0**, tests (`test_join_parallel.py` 490 lines, `test_join.py` +70) | — |

Design points a reviewer will ask about (the commit message has the full
reasoning):
- **Eligibility:** `len(left) ≥ 1_000_000`, same dtype, kind `iuf`, 1-D. Only
  left is checked against the threshold because only left is divided; right is
  clipped to each chunk's key span. Object dtype stays serial.
- **Chunks** = `max(2, min(workers, isqrt(rows / 125k)))`. Workers default to
  `min(available_cpus, 16)`.
- **Split boundaries** never cut a run of equal keys. Two schemes are costed and
  the better one taken: even division (tried first, kept if within 10% of ideal)
  and Merge Path (Odeh et al. 2012, which handles skew). The planner declines
  (serial) unless the estimated speedup is ≥ 1.05×.
- **Cost model:** the kernel's *walk length*, which stops when either side runs
  out, not `len(left) + len(right)`. Each chunk is floored at a dispatch cost of
  65k iterations, so tiny clipped joins don't win a pool.
- **Serial `libjoin.inner_join_indexer` keeps its behaviour**, so small joins
  are bit-identical. Its numeric walk moved into the shared helpers in
  `4309756f2a` (int64 +2.7%, float64 −6%, uint8 +1%, object unchanged; §2).

**Changes made during the 2026-11-08 pickup:** rebase over 1235 commits (whatsnew
entry moved from v3.1.0 to v3.2.0; `mode.max_threads` docstring merged with
main's read_csv cap of 6); the new `test-imports` hook required `pd.Index`
instead of `from pandas import Index`; type annotation added on the nested
`score` helper (mypy `no-untyped-def`); the commit-message paragraph about the
option default was reworded to match main.

**2026-11-09, after `/code-review`** (no correctness bugs found; 8 findings):
- *Fixed:* the stdlib-shadowing `core/util/threading.py` is gone; the driver
  uses PR 2's `core/util/parallel.py`. Its two tests of the helper became one
  driver-level `mode.max_threads` test with a control case (2 → chunks run,
  1 → none), so it can't pass vacuously.
- *Fixed:* the `assert_parallel_ran` fixture docstring named a nonexistent
  `_n_workers()`.
- *Fixed:* the early accept compared the even split against the chunk count
  left **after** key snapping, so a split collapsed by runs of equal keys (16
  requested → 2 near-perfect) skipped Merge Path. It now compares against
  `n_chunks` requested. Regression test included.
- *Fixed:* eligibility checks an exact dtype allowlist (`_KERNEL_DTYPES`: the
  ten native-order `numeric_t` types) instead of dtype kind `iuf`, which let
  float16 and byte-swapped arrays plan and start a pool before the kernel
  raised. Defensive only: today float16 indexes are rejected at construction,
  and a big-endian index never reaches libjoin (its monotonic check and
  hash-table path are already broken, a separate pre-existing problem).
- The three new tests were checked to **fail** with the fixes reverted.
- *Not changed, left for review discussion:* the duplicated walk loop in the
  count/fill kernels (removing it would mean touching the serial kernel; the
  kernels are fuzzed against each other); on-by-default threads (§8); only the
  left side is split (§5).

**Second `/code-review` pass, 2026-11-09** (no correctness bugs: 4,000
random inputs across dtypes, duplicates, -0.0 and uint64 > 2**63 all matched
serial; 10 findings):
- *Fixed, in PR 1 (carried into PR 2's shared resolver):* **the one regression.**
  A pool started during interpreter shutdown raises `RuntimeError: cannot
  schedule new futures after interpreter shutdown`. **This bug is already on
  `main` for `read_csv`, in every release since 3.1.0** (reproduced). There are
  three triggers: an `atexit` handler; a thread still running after the main
  thread exits (the review missed this one); and work still running in a
  `ThreadPoolExecutor` when the script ends, the most realistic of the three
  (fire-and-forget submits; boto3/s3transfer and APScheduler have the same bug
  report).
  - **Check before starting a pool.** The resolver returns 1 when
    `interpreter_shutting_down()` is true. That reads concurrent.futures'
    private `thread._shutdown` flag via `getattr`, with
    `threading.main_thread().is_alive()` as the public fallback. The flag is
    needed: `threading._shutdown` (3.11 and 3.14 source) runs the
    concurrent.futures exit hook, which sets the flag and then **waits for busy
    pool threads**, before it marks the main thread stopped. A pool thread
    still running at exit therefore sees the main thread alive. *The first
    version checked `is_alive()` alone and claimed the two flip together; that
    was wrong, tested only with no pool busy at exit. Found 2026-11-09 by
    reproducing the fire-and-forget case.*
  - **Fall back if the pool refuses work mid-operation.** Shutdown can start
    after the check. `read_csv` and the driver now catch the `RuntimeError`.
    If `interpreter_shutting_down()` is true they redo the work serially;
    otherwise they re-raise, so this doesn't rely on the error message.
    *(Superseded 2026-11-10: any refusal by our own pool's `submit` now goes
    serial, shutdown or not, which covers thread-start failure; see the
    ultrareview below.)*
    Leaving the pool's `with` block has already waited for accepted work.
  - **Tests.** Subprocess tests cover all three triggers for `read_csv`
    (PR 1), `max_workers` (PR 2) and `Index.intersection` (atexit + busy pool,
    PR 3). A refusing executor is injected at each stage of a read or join. A
    `RuntimeError` outside shutdown still raises. Each test was checked to fail
    with its part of the fix reverted.
  - The `mode.max_threads` docs now say the option is ignored during shutdown.
- *Third `/code-review` pass (on PR 1), 2026-11-09, applied across all three
  PRs:*
  - The fallback re-read used to re-emit `ParserWarning`s: the parallel read
    raised its collected warnings on the way out of the error, then the
    serial read warned again. Now `_read_csv_chunks` returns `None` for the
    refusal (the existing "read serially" contract), so it emits nothing.
  - The catch was any `RuntimeError` during shutdown (including
    `RecursionError`, `NotImplementedError`, real bugs). Now only the refusal
    itself is caught: the submit wrapper records the exception, and the
    handler matches it by identity. The driver's `executor.map` became the
    same kind of wrapper. A private exception class was the first try, but the
    `validate-errors-locations` hook only allows exceptions in `pandas/errors`.
  - A refusal after some workers were accepted left them parsing the whole
    file before the with-block exited, only for the serial re-read to parse it
    again. The wrapper now sets `chunk_failed` first, so they stop at the next
    chunk. (Not applicable to the driver: one kernel call per chunk.)
  - `interpreter_shutting_down()` is now flag-first: it reads the futures
    flag whenever it exists and uses `is_alive()` only if the private flag is
    ever removed. `is_alive()` can misreport in embedded hosts, and the flag
    alone covers all three triggers.
  - Tests: subprocess calls have `timeout=60` and show stderr when stdout is
    empty; the late-thread/busy-pool cases poll the futures flag instead of
    `sleep(0.2)` and print whether shutdown had begun; the unit tests patch
    the module's own references, not stdlib state. Declined: marking the
    subprocess tests `slow` (they force `max_threads=4`, so they test the
    path on any runner). Each new test was run against the pre-review code
    and fails there.
- *Fixed, in PR 2:* the `read_csv` tests' `sys.platform` parametrization was
  dead (the decision reads `compat.WASM`), so it was dropped.
- *Fixed, in PR 3:* chunks whose right side clips to nothing are dropped
  before dispatch. If none remain, the empty result comes back without a pool
  (the disjoint case); if one remains, it runs inline with no pool. The
  count/fill logic is factored into `_count_and_fill(mapper, ...)` so the
  inline and pooled paths share it.
- *Fixed, in PR 3:* no-op `astype(np.intp)` copies now use `copy=False`. The
  option docs name the join's cap of 16, and the `_cpu.py` and `test_cpu.py`
  comments name the join callers.
- *Not changed:* the four copies of the walk loop (now flagged by both
  reviews; **since done, see the ultrareview below**);
  splitting only the left side (§5); oversubscription under threaded
  schedulers, and one global option for every operation (§8); Merge Path's
  Python-loop binary search (all of planning measures 0.03–0.04 ms).

**Ultrareview, 2026-11-10** (run on `perf-parallel-join-driver`; four
findings, three fixed as new commits on top of each PR rather than squashed,
so each PR's history shows the review):
- *Fixed, PR 1 (`e3af0f40ef`):* **thread-start failure.** `submit` also raises
  `RuntimeError("can't start new thread")` when the pool cannot start a
  thread (a container's pids limit, systemd `TasksMax`, `ulimit -u`).
  `read_csv` re-raised it because only a refusal *during shutdown* fell back.
  Shutdown and thread-start are the only `RuntimeError`s `submit` raises for
  our own pool, so any of them is now a refusal and the read goes serial;
  `RuntimeError`s from the work itself still propagate. The test
  `test_pool_unable_to_start_threads_reads_serially` (pools allowed 0, 1 or 2
  threads, via an `_adjust_thread_count` override) replaces
  `test_runtime_error_outside_shutdown_propagates`, whose premise this
  reverses. The whatsnew entry now names the process/thread limit too.
- *Fixed, PR 2 (`43d64043b0`):* the closure-held `refused` list and the
  identity-match handler were copied per pool. They are now
  `PoolRefusal` in `pandas/core/util/parallel.py` (`submit(pool, fn, *args)`,
  `is_refusal(err)`), with a doctest and `TestPoolRefusal`. Rebasing PR 2 over
  the new PR 1 also dropped `readers.py`'s now-unused shutdown import and two
  dead monkeypatches in the tests.
- *Fixed, PR 3 (`cd3131c490`):* the join had the same shutdown-only fallback,
  which is worse there: `Index.join`/`Index.intersection` never started
  threads before, so they would newly fail in thread-limited processes. It
  now uses `PoolRefusal`. Tests: `test_pool_unable_to_start_threads_runs_serially`
  (0, 1 or 3 threads) and `test_runtime_error_from_a_chunk_propagates`.
- *Fixed, PR 3 (`4309756f2a`):* **the duplicated merge walk.** The numeric
  walk now lives in two `cdef ... noexcept` helpers, `_inner_join_count` and
  `_inner_join_fill` (each takes `nogil` inside), run by the serial
  `inner_join_indexer` and by both range kernels, so the parallel and serial
  paths cannot drift. Object keeps its own GIL-holding walk: routing it
  through the fused memoryview helpers made object joins 5–10% slower.
  Serial kernel, interleaved against the old build (2M × 1M rows): int64
  25.2 → 25.9 ms, float64 31.7 → 29.8 ms, uint8 7.2 → 7.3 ms, object
  unchanged. (The `[::1]` output memoryviews are what kept int64/uint8 fill
  at par.)
- *Not fixed:* the whatsnew `:issue:\`XXXXX\`` placeholder; it needs a real
  issue or PR number from the human.
- Verified after the fixes: 31,411 passed across the suites listed below (GIL).

**Verified on the final stack (2026-11-09):** the join, resolver and read_csv
parallel tests (398) pass on both GIL 3.11 and free-threaded 3.14t;
`pandas/tests/indexes`, `reshape/merge`, `frame/methods/test_join.py`,
`libs/test_join.py`, `io/parser`, `util`, `config`, `test_cpu.py`:
28 842 passed / 401 skipped / 170 xfailed (GIL). An interleaved re-run of the
§3.2 threshold check after all fixes gave the same numbers (1M: 1.29× /
1.33× / 1.68× median). pre-commit clean on all touched files; mypy clean on the
new modules. The concurrency stress (§3.3) passed on both builds. The §3
numbers were measured before the review fixes; none of the fixes changes the
plan for any benchmarked shape (the early-accept change only matters when
snapping collapses the even split, which none of them does).

---

## 3. Measurements (Apple M1, 4P+4E cores, 16 GiB; numpy 2.4.6)

GIL build: CPython 3.11.14 (`pandas-dev` env). Free-threaded: CPython 3.14.5t,
`sys._is_gil_enabled() == False` (`pandas-ft` env). Same source tree, same
commit. Script: `lazy_dev/benchmarks/bench_parallel_libjoin.py` (best of 5,
warm; every configuration asserted bit-identical to the serial kernel before
timing).

### 3.1 Speedup over the serial kernel, by worker count (`mode.max_threads`)

| shape | n | GIL serial ms | GIL ×2 / ×4 / ×8 | FT serial ms | FT ×2 / ×4 / ×8 |
|---|---|---|---|---|---|
| half_match | 10M | 101.5 | 1.96 / 3.27 / 3.22 | 85.5 | 1.89 / 2.73 / 3.31 |
| all_match | 10M | 80.5 | 1.61 / 2.62 / 2.63 | 46.1 | 1.53 / 1.75 / 2.02 |
| runs_10 | 10M | 68.1 | 1.74 / 1.94 / 2.23 | 48.8 | 1.69 / 2.25 / 2.30 |
| no_match | 10M | 305.2 | 3.13 / 6.09 / 6.57 | 173.7 | 1.85 / 3.54 / 4.73 |
| random | 10M | 245.3 | 2.22 / 3.80 / 4.93 | 189.3 | 1.92 / 3.43 / 5.25 |
| half_match | 30M | 250.2 | 1.87 / 3.27 / 4.01 | 241.2 | 1.83 / 3.10 / 4.15 |
| all_match | 30M | 132.1 | 1.36 / 2.26 / 2.41 | 130.2 | 1.72 / 2.39 / 2.23 |
| runs_10 | 30M | 130.2 | 1.76 / 2.72 / 2.76 | 125.1 | 1.64 / 2.47 / 2.65 |
| no_match | 30M | 502.9 | 1.88 / 3.38 / 5.25 | 503.8 | 1.96 / 3.73 / 4.15 |
| random | 30M | 862.8 | 1.73 / 5.47 / 7.50 | 564.9 | 1.94 / 3.66 / 5.19 |

Shapes: `half_match` = every second left key matches; `all_match` = identical
key sets; `runs_10` = left has runs of 10 equal keys; `no_match` = evens vs
odds; `random` = sorted uniform draws from `[0, 2n)`.

Reading it:
- **Free-threading does not scale better, and at ×8 it is sometimes worse.**
  GIL leads on 6 of 10 rows, by 26–45% on four of them (`no_match` 10M/30M,
  `all_match` 10M, `random` 30M); FT leads on 4, by at most ~8%, which is inside
  the 8–16% run-to-run spread the original commit reported. Whether the GIL lead
  at high thread counts is a real 3.14t tax (biased/atomic refcounting in the
  driver, a different allocator) or noise is **not resolved** by best-of-5.
  Re-run with the interleaved method before quoting it.
- Serial times are **not** comparable across columns (3.11 vs 3.14 and
  different interpreter builds), so compare speedups, not absolute ms.
- The matching-heavy shapes (`all_match`, `runs_10`) taper at about 2.2–2.8×
  past 4 workers: each emitted pair writes three outputs, so they are
  bandwidth-bound. The branchy shapes (`no_match`, `random`) keep scaling to
  5–7.5×.

### 3.2 The 1M-row threshold is marginal on this machine

The best-of-5 sweep above showed **0.65–0.85×** at 1M for `all_match`/`runs_10`
(i.e. slower than serial). **That did not reproduce** under interleaved
measurement (`bench_parallel_libjoin_threshold.py`: 300 alternating
serial/parallel trials, first 20 dropped, default worker count):

| shape | n | GIL median (p10) | FT median (p10) | FT trials slower |
|---|---|---|---|---|
| all_match | 1M | 1.29× (1.16) | 1.21× (**0.72**) | **17%** |
| runs_10 | 1M | 1.33× (1.28) | 1.25× (1.19) | 0% |
| half_match | 1M | 1.70× (1.57) | 1.59× (1.47) | 1% |
| all_match | 2M | 1.63× (1.43) | 1.49× (1.40) | 0% |
| runs_10 | 2M | 1.74× (1.23) | 1.60× (1.39) | 0% |
| half_match | 2M | 3.00× (2.64) | 2.54× (2.14) | 1% |

Decomposition at 1M all_match (GIL, best of 30): serial 3.88 ms vs driver
2.99 ms. Planning is 0.03 ms; pool create + two maps is 0.12 ms. The biggest
single cost is **first-touch page faulting of the three fresh output arrays
(~1.5 ms at 1M)**, which is noisy and is what made best-of-5 unreliable. The
median still wins at 1M, but with a fat tail on FT. At 2M every shape is solid.
**Recommendation for the PR:** keep 1M (it was tuned on the machine the
commit's numbers come from, which the commit does not name; it reports
1.33× / 1.46× for all-match / runs-of-ten at 1M), but mention the M1 tail and
invite reviewers on other hardware to check; raising it to 2M is the fallback.

### 3.3 Concurrency

`stress_parallel_libjoin.py`: 16 callers on an 8-thread outer pool, each doing
10 rounds of (a) the driver on duplicate-heavy sorted keys and (b) `Index.join`
on unique monotonic indexes, both 1–3M rows, so **nested pools**. All results
are bit-identical to serial on both builds. No GIL re-enable warning on 3.14t.

---

## 4. The answer to the original question

The original hypothesis was that free-threading would dissolve the "isolation
trap" and let the chunked join approach `serial / k`. **Measured: free-threading
is not needed here and buys no extra scaling (if anything it trails at 8
workers, §3.1).**
- The trap was the **concat** (the issue author's 1.05 s of 3.9 s). The count
  pass plus disjoint-slice fill removes it, and that works the same on a GIL
  build.
- The driver's Python work is O(chunks), a handful of calls per join, so a GIL
  build has almost no serialized Python left for free-threading to remove. The
  kernels already released the GIL after #66578.
- The ceiling that remains is **memory bandwidth and page faults** (§3.1–3.2),
  which free-threading does not change.

**This agrees with the earlier spike** (`../../benchmarks/spike_freethreaded_join.py`,
2026-06). There, free-threading turned a partitioned `pd.merge` from slower than
serial on 3.11 into 2.67× at 8 threads, because that hash join **holds** the GIL.
The rule across both: free-threading pays when the per-chunk kernel holds the
GIL; once the kernel releases it (as here, after #66578), a GIL build already
gets the parallelism.

For #51364 this means: **viable without Rust and without free-threading.** The
same code runs and scales on both interpreters, and FT gets correctness under
concurrent callers for free (§3.3). State the mechanism as a hypothesis to
maintainers; state the numbers as measured.

---

## 5. Remaining work (in order)

1. **[human go-ahead] Push and file the three PRs, in order.**
   `perf-parallel-join-driver` is already on `origin` (force-pushed
   2026-11-10); push `bug-read-csv-interpreter-shutdown` and
   `cln-shared-worker-count` (both new) to `origin`. PR 1 stands alone off `main` and can merge first. Open PR 2 marked
   as depending on PR 1, and PR 3 on PR 2; pandas has no stacked-PR support, so
   each later PR shows the earlier commits until they merge. PR 1's whatsnew
   entry has an `XXXXX`
   placeholder: replace it with the PR number once filed, or open an issue
   first. Draft bodies are in the
   appendix. Never file from the agent without explicit OK (§7).
2. **Second-machine threshold check.** Re-run
   `bench_parallel_libjoin_threshold.py` (and the §3.1 sweep, interleaved, to
   settle the FT-at-×8 question) on x86 Linux (e.g. a cheap 8–16 vCPU
   box). It decides whether `_PARALLEL_JOIN_MIN_ROWS` stays at 1M or moves to 2M.
   Can be done during review.
3. **Split the rest of `perf-parallel-libjoin` into separate PRs**, each rebased
   on `main` after the driver lands:
   - `PERF: split large payload gathers across threads` (`core/array_algos/take.py`).
     This is the real wide-payload win downstream of the indexer;
   - `PERF: drop duplicates from monotonic index intersections with a linear
     scan` + `deduplicate ... before rewrapping extension dtypes` (+ its
     review-fix commit);
   - `DOC: document pandas' built-in parallelism and how to turn it off`, once
     both the driver and gather are in.
   That branch also contains pre-split copies of #66578 and the driver, so drop
   those two commits when splitting.
4. **Maybe later:** split the larger side rather than always the left. For
   `Index.intersection`, where order doesn't matter, `small.intersection(huge)`
   stays serial today while `huge.intersection(small)` runs in parallel.
5. **Maybe later:** the same driver for `left_join_indexer` / `outer_join_indexer`
   (outer needs a union-shaped count pass); only if a caller with numbers asks.

---

## 6. Environment / reproduce

```bash
cd ~/Workspace/pandas-fangchenli && git checkout perf-parallel-join-driver  # includes PRs 1 and 2
# GIL build (editable; rebuilds on import)
PATH=~/.local/share/mamba/envs/pandas-dev/bin:$PATH python -c "import pandas"
# Free-threaded build: own build dir; ALWAYS run with the ft env first on PATH,
# or the auto-rebuild mixes toolchains and import fails with
# "_cyutility does not export expected C function ..."
PATH=~/.local/share/mamba/envs/pandas-ft/bin:$PATH \
  python -m pip install -e . --no-build-isolation --no-deps -Cbuilddir=build/cp314t
# Measurements (scripts live on the lazy-pandas branch)
B=<lazy-pandas checkout>/lazy_dev/benchmarks
for e in pandas-dev pandas-ft; do
  ~/.local/share/mamba/envs/$e/bin/python -I $B/bench_parallel_libjoin.py
  ~/.local/share/mamba/envs/$e/bin/python -I $B/bench_parallel_libjoin_threshold.py
  ~/.local/share/mamba/envs/$e/bin/python -I $B/stress_parallel_libjoin.py
done
```

`main` already builds every Cython module with `-Xfreethreading_compatible=true`
(`meson.build`), so the original "pandas `_libs` may not build free-threaded"
risk is gone.

---

## 7. Guardrails (unchanged)

- **Never open an issue/PR, push to `upstream`, or comment on #51364 without
  explicit human go-ahead.** Draft in chat; the human posts. Push only to
  `origin`, and only with a per-action OK.
- State measurements as fact and mechanism as hypothesis.
- Keep the lazy engine's own join path out of this; it is an upstream-pandas
  track.

---

## 8. Open risks

- **Threshold portability** (§3.2): tuning machine unrecorded; marginal tail on M1 FT.
- **Default thread use in a library call.** Joins ≥ 1M rows now spin up to 16
  threads by default. `mode.max_threads=1` turns it off; expect a reviewer to
  ask whether the default should be opt-in. `read_csv` set the precedent of
  on-by-default.
- **Count/fill passes must stay in lockstep.** Since `4309756f2a` the numeric
  walk is written once (`_inner_join_count` / `_inner_join_fill`, shared by the
  serial and chunked kernels), so only those two helpers have to agree. They
  are fuzzed against each other, and a disagreement raises rather than
  corrupting memory (fill is bounded by its slice). Object data keeps a
  separate walk, but never takes the parallel path.
- **Bandwidth ceiling:** matching-heavy joins top out at about 2.5× on M1; don't
  promise linear scaling.

---

## 9. Corrections to the 2026-07-26 version of this doc

| Old claim | Reality |
|---|---|
| "Step 1: release the GIL" is to-do | Shipped in #66578 (2026-08-02) |
| Indexer returns `(left_indexer, right_indexer)` | Returns three arrays incl. joined values |
| "Kill the concat" via a new two-pass scheme | The serial kernel was already two-pass; the new work is **bounded range kernels with global offsets** |
| Used by `pd.merge` on sorted keys, MultiIndex joins, merge_asof-adjacent paths | Only `Index.join` (monotonic, one side unique) and `Index.intersection`; MultiIndex is excluded (§1) |
| `_libs` may not build free-threaded | `main` builds all modules freethreading-compatible |
| Free-threading is the payoff (step 5) | Measured: no extra scaling; GIL build equal or ahead (§3–4) |
| Skew not mentioned | Handled by key-boundary snapping + Merge Path costing |

---

## Appendix — draft PR bodies (for the human to review and post)

### PR 1

> **BUG: keep parallel read_csv serial during interpreter shutdown**
>
> - [x] Tests added and passed
> - [x] whatsnew entry (v3.2.0)
>
> A `read_csv` large enough for the parallel reader (3.1.0+) raises
> `RuntimeError: cannot schedule new futures after interpreter shutdown` when
> it runs after shutdown has begun, because `concurrent.futures` refuses new
> work from then on. That happens in an `atexit` handler, in a thread still
> running after the main thread has exited, and in work still running in a
> `ThreadPoolExecutor` when the script ends, e.g. loads submitted to a pool
> without waiting for them:
>
> ```python
> from concurrent.futures import ThreadPoolExecutor
> import pandas as pd
>
> ThreadPoolExecutor().submit(pd.read_csv, "big.csv")  # script ends here
> ```
>
> The same `RuntimeError` (as `can't start new thread`) comes from a process
> that cannot start another thread, e.g. under a container's pids limit,
> systemd `TasksMax` or `ulimit -u`.
>
> The read now goes serial in all of these cases. The fix has two parts:
>
> - `_default_n_workers` returns 1 once shutdown has begun. The check reads
>   `concurrent.futures.thread._shutdown` (private, so via `getattr`), with
>   `threading.main_thread().is_alive()` as the public fallback. The main-thread
>   check alone is not enough: `threading._shutdown` waits for busy pool
>   threads *before* it marks the main thread stopped (CPython 3.11–3.14), so a
>   pool thread still running at exit sees the main thread alive.
> - Shutdown can begin after that check, mid-read, and a thread can fail to
>   start at any point. If the pool's `submit` refuses work, the parallel read
>   returns `None`, the same "read serially" answer it gives for the inputs it
>   cannot handle, so it neither raises nor emits the warnings it collected
>   (the serial read emits them). Workers already running stop at their next
>   chunk. Shutdown and thread-start failure are the only `RuntimeError`s
>   `submit` raises for our own pool, so any of them counts as a refusal. Only
>   the error `submit` raised is caught, matched by identity; a `RuntimeError`
>   raised while parsing still propagates.
>
> Tests: all three shutdown triggers run `read_csv` in a real subprocess, which
> waits for shutdown to begin and checks that it had. A pool that can start
> only 0, 1 or 2 threads reads serially with the same result. A refusing pool
> is injected at each stage of a read, and the refusal is checked not to warn
> twice, to stop running workers, and to leave a `RuntimeError` from the parse
> alone. Each fails without its part of the fix.
>
> Two commits: the shutdown fix, then the thread-start case found in review.
>
> 🤖 Generated with [Claude Code](https://claude.com/claude-code)

### PR 2

> **CLN: share read_csv's worker-count resolver for pandas' thread pools**
>
> Depends on #<PR 1>; only the last two commits are new here.
>
> - [x] Tests added and passed
>
> Moves `read_csv`'s thread-pool plumbing into `pandas.core.util.parallel`, so
> the parallel inner join for #51364 uses the same rules instead of copying
> them. No behaviour change for `read_csv`.
>
> - `_default_n_workers` and `_interpreter_shutting_down` become
>   `max_workers(default_cap)` and `interpreter_shutting_down()`. The rule is
>   unchanged; `read_csv` passes its existing cap of 6. The only other
>   difference is the WebAssembly check, which now uses `pandas.compat.WASM`
>   (so WASI is covered too) instead of `sys.platform == "emscripten"`.
> - The refusal handling from #<PR 1> (record the `RuntimeError` our pool's
>   `submit` raised, fall back to serial only for that exact error) becomes
>   `PoolRefusal`, with `submit(pool, fn, *args)` and `is_refusal(err)`.
>
> Tests: the resolver's unit tests move to `pandas/tests/util/test_parallel.py`,
> which also checks all three shutdown triggers against a real interpreter, and
> `TestPoolRefusal` covers a refusing pool, an error from the work (not a
> refusal) and argument passing. The `read_csv` default tests patch the shared
> module and `WASM` (it is computed at import time) instead of `sys.platform`,
> which no longer affects the decision.
>
> 🤖 Generated with [Claude Code](https://claude.com/claude-code)

### PR 3

> **PERF: run large monotonic inner index joins on a thread pool**
>
> Depends on #<PR 2> (itself on #<PR 1>); only the last three commits are new
> here.
>
> - [x] closes #51364
> - [x] Tests added and passed
> - [x] whatsnew entry (v3.2.0)
>
> #66578 made the sorted merge-join indexers release the GIL. This PR uses that:
> `Index._inner_indexer` (so `Index.join(how="inner")` on monotonic indexes and
> `Index.intersection`) splits the left side at key boundaries and runs the merge
> on a thread pool when the left side has at least 1M rows and is numeric.
>
> The approach in the issue (split, join halves, concatenate) was slower than
> serial because of the concatenation. Here each chunk is counted first, the
> output is allocated once, and each chunk fills its own disjoint slice. Split
> points are costed two ways (even division and Merge Path) so skewed inputs
> don't put all the work on one thread, and the planner falls back to serial
> when the split wouldn't pay.
>
> `mode.max_threads` controls the worker count (`1` disables it). If the pool
> refuses work (interpreter shutdown, or a thread that cannot start under a
> process limit) the join runs serially, using `PoolRefusal` from #<PR 2>;
> `Index.join` never started threads before, so it must not start failing in
> thread-limited processes.
>
> The numeric merge walk is written once, in two `cdef` helpers that the
> serial `inner_join_indexer` and the chunked count/fill kernels all run, so
> the results can't drift apart above and below the threshold. Object data
> keeps its own walk (sharing it made object joins 5–10% slower). Serial
> kernel, interleaved against `main` (2M × 1M rows): int64 25.2 → 25.9 ms,
> float64 31.7 → 29.8 ms, uint8 7.2 → 7.3 ms, object unchanged.
>
> Speedup over serial, 10M rows, 8 workers (Apple M1): 2.2–6.6× depending on
> match density; matching-heavy joins are bandwidth-bound at ~2.5×. A
> free-threaded 3.14t build scales no better (no extra Python-level contention to
> remove), and the parallel path is bit-identical under concurrent callers there.
> Further numbers are in the commit message. At the 1M threshold the median gain on M1 is 1.2–1.3× for
> fully matching keys; happy to raise the threshold if it looks marginal on
> other hardware.
>
> 🤖 Generated with [Claude Code](https://claude.com/claude-code)
