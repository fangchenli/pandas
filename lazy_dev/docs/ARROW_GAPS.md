# Arrow substrate gaps — consolidated registry

> Renumbered 2026-12-21: the decimal `product` gap is **AG24** (was AG20) and
> the `pc.scatter` note **AG25** (was AG21), because `upstream/README.md`
> already uses AG20 (DataFusion Substrait) and A21. Upstream status of every
> item as of 2026-12-21 is in `upstream/README.md` ("Status check").

> Notes and scripts named here that are no longer in the repository, such as
> `PROBE_CHARTER.md`: see "Removed notes" in `README.md`.

Canonical list of Arrow/Acero gaps the probe (`PROBE_CHARTER.md`) surfaced,
gathered from the docs where they were found. This is the **Arrow contribution
backlog**: each gap has a claim, the measured evidence + source doc, an honest
status, the upstream framing, and ecosystem leverage. Crash-class defects keep
their detail in `upstream/UPSTREAM_ISSUES.md`; this registry links them, doesn't dupe.

Status legend: **filed-track** (defect, repro pending) · **planned** (PR
intended) · **needs-verification** (claim not yet airtight) · **quantified /
worked-around** (real, we route around it) · **observed**.

| # | Gap | Status | Leverage | Source |
|---|---|---|---|---|
| AG1 | `take` **segfaults** on >2 GB int32-offset string data (should raise `ArrowInvalid`) | **dup → comment on #25822** (still open, last activity 2026-11-20) | high | upstream/UPSTREAM_ISSUES.md #1 |
| AG2 | acero `hash_aggregate` **aborts (SIGABRT, uncatchable)** on >2 GB string keys | non-dup, repro pending | high | upstream/UPSTREAM_ISSUES.md #2 |
| AG3 | ~~`Table.group_by()` doesn't parallelize~~ **REFUTED (pyarrow 24: 4.3× at low card, chunking irrelevant, 2026-07-09)**; residual high-card-scaling saturation folds into AG5'/#38372 | **resolved/closed** | — | upstream/AG3-table-groupby-parallelism.md |
| AG4 | acero **raw-string key hashing 3.5–10x slower than dict-encoding** the same keys (and ~3.8x slower than Polars per-thread) | **VERIFIED (standalone)** | med-high | ENGINE_DESIGN.md M4; `benchmarks/bench_arrow_string_groupby.py` |
| AG5 | ~~acero `count_distinct` slower than pandas~~ **SHELVED** (Acero faster than pandas on pyarrow 24, 2026-07-09) → **AG5': acero count_distinct ~4–5x behind Polars, thread-insensitive** | AG5 shelved; AG5' non-dup (rel. #38372) | med | upstream/AG5-count-distinct.md |
| AG6 | Acero **per-node overhead** — filter→reduce catastrophic, per-join-node overhead at filtered scale | quantified / worked-around | med | MATERIALIZATION_EXPERIMENT.md I & III |
| AG7 | Acero join/agg wins **die at the Arrow→NumPy round-trip** (boundary tax) | quantified (structural) | high | MATERIALIZATION_EXPERIMENT.md II; PERF_CEILING.md |
| AG8 | **Gandiva**: optional/often-unshipped pyarrow + **not wired into Acero** (expression codegen unavailable in practice) | observed | low-med | MATERIALIZATION_EXPERIMENT.md F4 (corrected below) |
| AG9 | `string_view` **kernel coverage** (at-scale/string gains) | **active contribution — OUR PR #50224 merged 2026-07-07** (Grouper view keys, GH-50223); **OUR PR #50479 (GH-50478) still OPEN 2026-12-21** (see upstream/README.md) (scalar string predicate kernels — the LIKE/substring family; see upstream/AG9-next-string-predicate-kernels.md); #44336 + #50164 open; #50166 + #49964 (view comparison kernels, Periecle) merged | high | upstream/STRING_VIEW_CONTRIBUTION_PLAN.md; upstream/AG9-next-string-predicate-kernels.md |
| AG24 | Decimal **`product` never widens precision** while `sum` was fixed in pyarrow 21 — a product returns an array whose values need more digits than its own declared type, then **wraps silently** past the physical width | **non-dup, file-able — the unfixed half of #35166** (closed; its PR #44184 covered `sum` only) | med-high (correctness, downstream pandas) | Detail below; pandas PR #63416 |
| AG25 | `pc.scatter` unusable for placing group results until **pyarrow 23** — absent before 20, and no `max_index` until 23, so it cannot scatter into an output longer than the input (missing/unobserved groups) | **not a defect — API maturity, already fixed upstream**; do NOT file | low (consumer-side, unblocks when min pyarrow ≥ 23) | Detail below; pandas PR #63416 |
| AG12 | Temporal unit **downcast has no floor rounding** — `*_temporal` kernels lack a `duration` kernel; `cast(safe=False)` truncates toward zero, `safe=True` refuses (numpy floors toward −∞) | **gap #1 fixed upstream: #50395 closed 2026-07-31 by PR #50675 (not ours)**; gap #2 (rounding-mode on `cast`) no issue | med (correctness, downstream pandas) | upstream/AG12-arrow-temporal-duration-floor.md |

## Upstream duplicate-search results (apache/arrow, 2026-06-18)

Searched issues **and** PRs across many phrasings (`gh api search/issues`):

- **AG9 — already actively in-flight; do NOT file.** Umbrella **#44336 "[C++]
  Binary View Compute Kernels" (open)** with open PRs **#50164** (view arrays in
  selection kernels), ~~**#50166** (cast-to-view null buffers)~~ **MERGED
  2026-07-01**, **#48734** (eliminate Array boxing in scalar string kernels) and
  open sub-issues **#43010** (STRING_VIEW/BINARY_VIEW in array_take/array_filter),
  **#46128** (cast-to-StringView memory). Contribution = **join this effort**
  (re-scope to an unaddressed kernel, engage on #44336), not a new issue.
  **Progress (2026-07-08): #50166 merged; #50164/#48734/#43010/#46128 + umbrella
  still open — effort advancing, not complete. OUR PR #50224 (GH-50223,
  string_view/binary_view keys in the hash-aggregate Grouper) MERGED 2026-07-07 —
  the AG9 track's first landed contribution; enables view-key group_by, the path
  around the AG1/AG2 >2 GB int32-offset cliff.**
  **Progress (2026-07-14): our second AG9 contribution is in flight — PR #50479
  (GH-50478, `string_view`/`binary_view` in the scalar string predicate kernels:
  `match_substring`/`match_like`/`starts_with`/`ends_with`/`find_substring`/
  `count_substring`/`*_length`/`utf8_is_*`) OPEN, MERGEABLE, in review;
  `zanmato1984` engaged 07-13 and his one ask is addressed. This is the TPC-H
  `LIKE`-filter payoff (Q2/Q9/Q13/Q14/Q16/Q20). Sibling #50164 (take/filter,
  Periecle) still OPEN and tracker #39634 still has take/filter unchecked, so the
  view-coverage gap remains open overall. Separately, #49964 (view *comparison*
  kernels — `equal`/`less`/… — Periecle) MERGED 2026-06-09 → pyarrow 25; it is a
  different kernel family and must not be read as closing the predicate gap.**
  *Caution recorded 2026-07-14 after a false "it merged" report: verify view
  coverage by reading Arrow `main` source (`scalar_string_ascii.cc` et al. still
  have zero Arrow view-type refs; the many `std::string_view` hits are the stdlib
  type, not the view layout), not by PR-title search — the families' names
  collide.*
  **Progress (2026-07-24) — status sweep + `main`-first gate closures:**
  (1) **AG13 landed** — datafusion-python PR #1627 MERGED 07-14, issue #1626
  closed (empty-partition panic fix). (2) **AG9-next #50479** still OPEN/MERGEABLE,
  no approval; `zanmato1984` left one *optional* test nit 07-14 (exercise a
  numeric-output view kernel in the null-slot regression) — not a blocker.
  (3) **AG18/AG19 `main`-first gate CLOSED** vs Arrow HEAD `62d2dd8270`:
  **AG19** (string-fn coverage) and **AG18(a)** (FetchRel silent-`LIMIT 0`) both
  CONFIRMED LIVE at HEAD; **AG18(b)** (`precision_timestamp`) RESOLVED upstream and
  dropped (an AG17-class released-artifact mirage the gate caught). Both non-dup
  (umbrella #13285 stale-closed 2025-12-05). AG10/AG11 (DataFusion) unchanged.*
  **Progress (2026-07-25): AG18 FILED — OUR PR #50635 (GH-50634) OPEN/draft,
  "Critical Fix".** The version-lag diagnosis generalized: one proto bump
  (substrait v0.44→v0.63) fixes the whole silently-dropped-modern-field family —
  FetchRel `count_expr`/`offset_expr` (silent `LIMIT 0`) **plus a new sibling found
  in the process: AggregateRel GROUP-BY keys moved to `Grouping.expression_references`,
  and reading only the deprecated inline field dropped the keys → collapsed every
  row into one group** — plus the JoinRel `JOIN_TYPE_*_SEMI/ANTI` enum rename. AG19
  (function coverage — a *different* fix class) remains hand-off-ready, not filed.*
- **AG1 — effectively a duplicate.** **#25822 (open)** "[C++] Take kernel can't
  handle ChunkedArrays that don't fit in an Array" is the same root limitation
  (Take concatenates first, breaks past 2 GB). Our angle (it **segfaults**
  rather than raising) is best added as a **comment + repro on #25822**, not a
  new issue. Related open: #33049/#41890/#44164 (concat offset overflow),
  #46814 (large-data segfault).
- **AG2 — non-duplicate.** No existing report of the acero `hash_aggregate`
  SIGABRT on >2 GB string keys.
- **AG4 — non-duplicate** (issues + PRs). Only DataFusion #27498 (closed, Rust,
  different angle).
- **AG3 / AG5 / AG8 — no specific existing issue** (none is file-ready anyway).
- **AG12 — duplicate for the core gap (2026-07-09).** **#50395 "[C++] Support
  duration type in floor_temporal/etc" (open,** enhancement, 0 comments, filed
  2026-07-06) is exactly gap #1 (missing `duration` kernel on the temporal
  rounding functions). Do NOT file anew — a pandas-consumer data-point comment is
  the action. Gap #2 (a `RoundMode` on temporal `cast`) has **no** existing
  issue. See upstream/AG12-arrow-temporal-duration-floor.md.

## Two cross-doc contradictions, resolved

### R1 — Is Arrow's hash aggregate single-threaded? (AG3 vs AG4/M4)

`PARALLEL_GROUPBY_SCOPE.md` measured **`Table.group_by()` not scaling** with
`cpu_count` (124→133 ms, 2-key, ~1.6M groups, single in-memory Table) and a
partition-parallel wrapper beating it ~2.5x. But `ENGINE_DESIGN.md` M4 states
**"acero's hash aggregation is already internally multi-threaded"** (and
measured acero aggregating *dictionary* keys at 13 ms @10M, beating Polars'
18 ms). These are not actually contradictory — they reconcile via **how the
input reaches the kernel**:

- Acero parallelizes across **morsels/batches**. A **single `Table`** handed to
  the `group_by` convenience is effectively one unit → single-threaded (AG3).
- A proper **streaming Acero plan over many batches** engages acero's internal
  threading (M4).

**So AG3 is most likely the single-`Table`-convenience footgun, not a missing
capability** — and the partition-parallel win is essentially "manually split the
Table into morsels so acero's existing parallelism engages." This is precisely
`upstream/UPSTREAM_PARALLEL_GROUPBY_PLAN.md` **gate 1**, and M4 is strong internal
counter-evidence that the broad claim ("Arrow can't parallelize group-by") is
**wrong**. Open question gate 1 must still settle: does multi-batch streaming
acero parallelize a **high-cardinality** (~1.6M-group) aggregate, or does the
shared hash table contend there even when low-cardinality dict-key aggregates
parallelize cleanly? Until tested, AG3 stays **needs-verification** and must be
framed as the footgun, not a capability gap.

**Further weakening (2026-06, from the AG4 benchmark):** `Table.group_by()`
*did* scale with `set_cpu_count` in that benchmark — acero_dict at K=100 went
44.7 → 10.9 ms going 1→8 cores (~4x), and raw-string K=100 96→392... i.e. the
convenience API is **not** unconditionally single-threaded. The original
PARALLEL_GROUPBY_SCOPE no-scaling result (124→133 ms) was a 2-key high-
cardinality *numeric* case; whether that specific shape fails to parallelize
(vs. the string/dict cases that clearly do) is now the open question. Net: AG3
is **weaker than first stated** — likely shape-specific, not a blanket gap.

### R2 — Gandiva is NOT "moribund" (AG8 correction)

`MATERIALIZATION_EXPERIMENT.md` Finding 4 calls Gandiva "moribund." That is
**stale/incorrect** (corrected during the engine-differentiation work): Gandiva
is **actively developed** (commits through 2026). The accurate gap is narrower:
Gandiva is an **expression-only** LLVM compiler, **frequently not shipped in
pyarrow wheels** (`import pyarrow.gandiva` → `ModuleNotFoundError` on the conda
build), and **not wired into Acero** (so it can't fuse joins/aggregates or be
used from a normal pyarrow pipeline). See `ENGINE_DIFFERENTIATION.md`. Treat AG8
as "expression codegen exists but is practically unavailable + non-composable,"
not "abandoned."

**Refresh (2026-06-26) — and AG8 is now LOW value.** `import pyarrow.gandiva`
still `ModuleNotFoundError` on **both 23.0.1 and 24.0.0** wheels (unchanged).
But a measured re-test of the underlying question — *"JIT-compile a pc chain to
remove intermediate materialization?"* (`benchmarks/arrow_fusion_probe.py`,
`MATERIALIZATION_EXPERIMENT.md` addendum) — shows **Acero's `project` node
already removes ~4.4x of the materialization tax on a deep compute chain without
any JIT** (197→45 ms, within ~12% of NumExpr), because morsel-streaming keeps
intermediates cache-resident. So chain-JIT/Gandiva would add only the last ~12%
on compute-bound chains and ~nothing on bandwidth-bound ones. **Do not pursue a
chain-JIT contribution.** The real remaining materialization gap is **filter→
reduce compaction** in Acero's `FilterNode` (gathers selected rows before the
aggregate; `filt6` 70 ms vs raw_pc 5.6 ms) — fix is mask/selection-vector
push-down to the aggregate, not expression JIT. That is the file-able Acero
enhancement worth scoping (currently characterization-stage, not hand-off-ready).

## Detail for the non-obvious gaps

- **AG24 (decimal `product` doesn't widen precision).** Measured 2026-07-28 in
  fresh per-version `uv` envs (`Table.group_by("g").aggregate([("v", "sum"),
  ("v", "product")])` over `decimal128(10, 2)` and `decimal256(40, 2)`):
  **`hash_sum` keeps the input precision through pyarrow 20 and widens to the
  maximum (38 / 76) from 21 onward; `hash_product` keeps the input precision on
  every version measured, 18 through 25** — i.e. `sum` was fixed five releases
  ago and `product` was left behind.
  - **The declared type is a lie, not just narrow.** `decimal128(20, 0)` values
    `1e19 × 1.2e19` aggregate to a column declared `decimal128(20, 0)` holding a
    39-digit value. `as_py()` returns the full value, so nothing raises at the
    Arrow level, but rebuilding an array of that type raises `ArrowInvalid` —
    the invalid state surfaces only in a downstream consumer.
  - **Past the physical width it wraps silently.** `1e19³` (int128) and
    `1e39 × 1e39` (`decimal256`, int256) both return negative garbage with no
    error and no flag.
  - **Consumer evidence:** pandas PR #63416 (`GroupBy.prod`/`sum` on `ArrowDtype`
    decimal) casts product results to max precision itself, gating the same cast
    for `sum` on `pa_version_under21p0`, and falls back to the non-Arrow path when
    the value exceeds the maximum. The silent int256 wrap is recorded as an
    xfail, `test_groupby_prod_exceeds_int256` in
    `pandas/tests/extension/test_arrow.py`.
  - **Also the scalar kernel, not just the hash one:** on 23.0.1 `pc.sum` of
    `decimal128(1, 0)` returns `decimal128(38, 0)` while `pc.product` returns
    `decimal128(1, 0)`, and `pc.product` of the `decimal128(20, 0)` pair returns
    39 digits in a type declared `decimal128(20, 0)`.
  - **Duplicate search done (apache/arrow, 2026-07-28)** — 7 query phrasings
    (`decimal product precision in:title`, `hash_product decimal`, `decimal sum
    precision in:title`, `decimal overflow aggregate`, `product aggregate decimal
    precision`, `increase precision decimals product`, `decimal multiply precision
    aggregate`). **No issue covers the product half.** What exists is the *sum*
    half: **#35166** "pa.compute.sum result for decimal128 doesn't fit into
    precision/scale" (**closed**), fixed by **PR #44184** "[C++][Compute] Increase
    precision of decimals in **sum** aggregates" (merged 2025-07-03 → first
    released in pyarrow 21, which matches the measured 20→21 transition exactly).
    **#44184's own rationale says the bug applies to "a sum, product, or mean"**,
    but the change was scoped to sum and #35166 was closed with product still
    broken. Adjacent but different: **#37536 / GH-37090 "[C++] Add sum_checked
    aggregate function"** (open) — the overflow-*checking* angle.
  - **Verdict: non-duplicate and unusually well-positioned to file** — not a new
    claim to argue, but the unfixed half of an already-accepted, already-fixed
    bug, with the maintainers' own wording naming `product`. Best action is a
    comment on **#35166** asking to reopen (or a narrow new issue referencing it
    and #44184), carrying the repro above.
  - **Status: observed, non-dup, NOT filed.** Remaining gate before filing: a
    `main`-first check that the gap is live at Arrow HEAD (an AG17-class
    released-artifact mirage is plausible here precisely because `sum` was fixed
    once already), then explicit human go-ahead per `upstream/README.md`.

- **AG25 (`pc.scatter` maturity — why the pandas groupby path scatters in
  NumPy).** Placing per-group aggregates back into group order is exactly
  `scatter(values, group_ids, max_index=ngroups - 1)`, but measured 2026-07-28
  across versions:
  - **pyarrow 13, 18, 19: `pc.scatter` does not exist.**
  - **pyarrow 20, 21, 22: exists, but has no `max_index`** — the output length is
    pinned to `len(indices)`, so it cannot scatter into a *longer* output. That is
    the case that matters: unobserved categorical groups, or any `ngroups` larger
    than the number of observed groups.
  - **pyarrow 23+: `max_index` present**, gaps come back null, and every type we
    need works — `int64`, `float64`, `bool`, `decimal128`, `string`,
    `large_string`, and `ChunkedArray`. It would fully replace the hand-rolled
    scatter.
  - **Consumer impact:** pandas supports `pyarrow>=13`, so
    `_groupby_op_pyarrow` in `pandas/core/arrays/arrow/array.py` converts to NumPy
    to scatter (`np.full`/`np.empty` + fancy indexing + a manual null mask), which
    is also what forces the Arrow→NumPy→Arrow round-trip on that path (cf. AG7).
    The code carries a TODO pointing here.
  - **Verdict: NOT an Arrow defect and nothing to file** — the API landed and was
    completed upstream; this is a consumer-side version-floor constraint. Recorded
    so the workaround is deletable on sight: when pandas' minimum pyarrow reaches
    **23**, replace the NumPy scatter with `pc.scatter` + `fill_null` for the
    sum/prod identity.

- **AG4 (string-key hashing). VERIFIED** by a standalone benchmark
  (`benchmarks/bench_arrow_string_groupby.py`, 10M rows, pyarrow 23.0.1 /
  polars 1.37.1, controlled cardinality × thread count):
  - **raw `large_string` keys are 3.5–10x slower than dict-encoding the same
    keys** (raw/dict: K=100 8.5x, K=10K 9.5–9.8x, K=1M 3.5–6x) — robust across
    cardinality and thread count. Correctness identical across methods.
  - Per-thread (1 core) acero-raw is **3.8x slower than Polars** at K=100
    (388 vs 102 ms) — reproduces the original ~3.7x claim.
  - **Dict-encoding makes acero beat Polars** at K=100/10K; **honest residual:**
    at K=1M Polars' high-card hash still edges acero_dict (342 vs 446 ms multi-
    thread), so dict-encoding doesn't fully close the gap at extreme cardinality.
  - **Mechanism hypothesis:** acero re-hashes raw key bytes per row rather than
    interning; dict-encoding eliminates the repeated hashing. The clean,
    file-able framing: *acero's hash-aggregate should dictionary-encode (intern)
    string keys internally* — Polars effectively does. Best upstream candidate:
    well-measured, workaround-validated, reproducible, no morsel-nuance confound.
  - **Duplicate search done (apache/arrow, 2026-06-18):** ~12 query phrasings +
    manual review of adjacent Grouper issues — **no existing report.** Closest
    is DataFusion #27498 (Rust, different angle). → **non-duplicate, file-able.**
    Issue draft in `upstream/UPSTREAM_AG4_STRING_HASH.md`. Not yet filed.
  - **Latest-Arrow gate GREEN (2026-06-26):** re-ran on **pyarrow 24.0.0 /
    polars 1.42.0** (fresh venv) — gap unchanged from 23.0.1 (1-core raw/dict
    8.4x/9.5x/4.0x at K=100/10K/1M; 8-core 7.7x/.../5.3x). Not fixed in two
    releases. Draft refreshed with the 24.0.0 numbers. **Only remaining gate:
    human approval to file.**
- **AG6 (Acero per-node overhead).** filter→reduce in Acero is *catastrophic*
  (`filt6` 70 ms/1-thread vs raw `pc` 5.6 ms and our fused kernel 4.3 ms);
  per-join-node overhead made acero end-to-end 2x slower than our pd.merge on
  real q3. Acero helps map-only projection but loses on filtered/reduced
  pipelines — a "when does Acero pay" characterization, not a single bug.
  **SCOPED + CLOSED (2026-06-26, `upstream/AG6-acero-filter-compaction.md`):** the
  filter→reduce compaction tax is **largely gone on pyarrow 24.0.0 at the default
  multithreaded path** — `filt6` acero_8 is now **1.1×** raw_pc (was 2.9×) and
  simple filter→sum acero_8 *beats* the no-gather masked reduce (0.3×). A
  single-threaded residual remains (2–5×, cost scales with selectivity = the
  compaction signature) but single-thread isn't realistic Acero usage. **Verdict:
  LOW value, do NOT file.** Keep the engine's `fused_filter_aggs` kernel anyway.
- **AG7 (boundary tax).** Acero's hash join is fastest in isolation (229 ms,
  3.3x over Polars) but the `to_numpy()` round-trip on a ~100M-row output costs
  ~435 ms → acero+round-trip ≈ pd.merge. Acero only wins if the pipeline **stays
  Arrow across the operator**. Structural Arrow↔NumPy boundary cost; motivates
  zero-copy handoff / arrow-native execution rather than a single kernel fix.
  **SCOPED + CLOSED (2026-06-26, `upstream/AG7-boundary-tax.md`): NOT an Arrow
  gap.** Decomposed on pyarrow 24.0.0: clean numeric Arrow→NumPy is **zero-copy
  (0 ms)**; all the cost is NumPy/pandas **dtype-model mismatch** — strings
  (159–212 ms = CPython `str` object creation, not Arrow), nulls (no NumPy mask),
  BlockManager consolidation (a pandas cost). The zero-copy escape exists
  (`to_pandas(types_mapper=pd.ArrowDtype)` = **0.1 ms**) but only *defers* the tax
  to the next NumPy consumer. **Do NOT file against Arrow** — Arrow's conversions
  are already zero-copy where dtype models match. Engine-side ArrowDtype output is
  the only lever, and whole-pipeline-Arrow is the already-NO-GO rewrite.

## Upstream priority (Arrow-specific)

1. **Moving / high-leverage:** AG9 `string_view` PR; AG1/AG2 crash reports
   (repro scripts pending, per upstream/UPSTREAM_ISSUES.md).
2. **Cleanest new candidate:** **AG4** (string-key hash kernel quality) — well-
   measured, workaround-validated, no morsel confound.
3. **Verify-then-decide:** **AG3** (parallel group-by) — run gate 1 first; likely
   downgrades to the single-`Table` footgun report.
4. **Document-as-characterization:** AG6 (when Acero pays), AG7 (boundary tax) —
   issues/benchmarks, lower urgency.
5. **Note, not file yet:** AG5 (count_distinct), AG8 (Gandiva availability).

## Maintenance

When a new Arrow gap is found, add a row here (not buried in a session doc), and
when one is filed/fixed upstream, record the issue/PR number. This registry is
the single source of truth for the Arrow track; `PROBE_CHARTER.md`'s inventory
links here for the Arrow subset.
