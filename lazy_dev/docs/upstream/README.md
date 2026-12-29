# Upstream contributions — backlog & hand-off playbook

This folder is the home for upstream contributions surfaced by the lazy-pandas
**substrate probe** (see `../PROBE_CHARTER.md`; gap registry in
`../ARROW_GAPS.md`). Each actionable feature has a **self-contained hand-off
doc** below that a fresh agent can execute end-to-end without prior context.

> Notes and scripts named here that are no longer in the repository, such as
> `PROBE_CHARTER.md`: see "Removed notes" in `../README.md`.

**Where each item stands today is in `TRACKER.md`**, one line each; `check_tracker.py`
looks its numbers up. The table below has the longer history.

**Read this playbook first**, then open the hand-off for your feature.

> **Finding new gaps:** two standing discovery instruments —
> 1. `../DIFFERENTIAL_PROBE.md` (`../../benchmarks/differential_probe.py`) — a
>    fixed workload grid across `{pandas, polars, acero, datafusion-sql,
>    datafusion-df}` emitting RESULT/PLAN/PERF divergences. Rediscovered
>    AG10/AG4/AG5′ from scratch.
> 2. `../SUBSTRAIT_ROUNDTRIP.md` (`../../benchmarks/substrait_roundtrip.py`) —
>    lowers the 22 TPC-H plans, roundtrips each through **Substrait** (the
>    portable IR), and scores survival across DataFusion + Acero consumers.
>    Cross-engine divergences on one IR are free findings; it found **AG17**.
>
> Run both on each new release to generate the next backlog rows (and auto-retire
> fixed ones) instead of finding by accident.

## Status check 2026-12-21

Every row below was re-checked on 2026-12-21 against GitHub (issue and PR
state through `gh api search/issues`; review text from GitHub pages, some
served as a 2026-09-27 copy) and the newest releases: **pyarrow 27.0.0**
(released 2026-12-21), **pandas 3.1.2**, **NumPy 2.5.5 and 2.6.0rc1**,
**datafusion 56.0.0**. The older pyarrow numbers in the hand-offs (23 to 26)
are left as they were measured.

What changed since the last pass (July 2026 for most AG rows):

- **Needs us:** AG10's replacement PR #27080 has changes requested and was
  auto-drafted (2026-12-15). AG9-next #50479 and AG18 #50635 are still open
  with reviewer comments.
- **Landed:** AG11 merged as #27081 (2026-12-16). AG13 is released.
- **Fixed upstream by others, nothing to file:** AG16 (numpy #33212, in 2.6),
  AG12 gap #1 (arrow #50675), most of AG19 (arrow #50989, in pyarrow 27),
  AG20's `output_type` half (datafusion #25090).
- **Already covered:** P2/P3 by our pandas PR #71106; P11 by #61144; the regex
  items P15-P19 by #63683.
- **New:** P20, P21 (pandas); AG24 (Arrow decimal product, moved here from
  `../ARROW_GAPS.md` and renumbered).
- **ID clash fixed:** `../ARROW_GAPS.md` used AG20 / AG21 for other gaps
  (decimal product, `pc.scatter`); they are AG24 / AG25 now.

## Backlog index

| Feature | Gap | Status | Priority | Hand-off |
|---|---|---|---|---|
| AG4 | Acero string-key hash-agg 3.5–10× slower than dict-encoded | verified, **non-dup**, draft ready, **not filed** (no new Arrow issue or PR on string-key hashing since 2026-06, searched 2026-12-21) | **1** | `AG4-acero-string-key-hashing.md` |
| AG1 | `take` segfaults on >2 GB int32-offset string | **dup → comment on #25822** (still open, last activity 2026-11-20) | 2 | `AG1-take-segfault.md` |
| AG2 | `hash_aggregate` SIGABRT on >2 GB string keys | **non-dup**, repro pending | 2 | `AG2-hashagg-abort.md` |
| AG9 | Arrow `string_view` kernel coverage (contribution) | **active contribution.** OUR PR #50224 merged 2026-07-07 (Grouper view keys); OUR PR #50479 still **open** (last activity 2026-11-10, see AG9-next); #44336 and #50164 open; #50166 + #49964 merged | 3 | `AG9-string-view-kernels.md` |
| AG9-next | Arrow view support for **scalar string predicate kernels** (LIKE/substring/prefix), the AG9 follow-up PR | **OUR PR #50479 (GH-50478) still OPEN, not merged (checked 2026-12-21; last activity 2026-11-10).** `zanmato1984` gave a +1; `pitrou` reviewed with two suggestions (a BinaryView variant of the new test; a type-agnostic `GenerateTypeAgnosticVarBinaryViewBase` helper so view kernels register in a loop). Whether both are addressed was not confirmed (GitHub pages read from a 2026-09-27 copy). **Next step on our side: check pitrou's two suggestions are done and ask for a re-review** | 3 | `AG9-next-string-predicate-kernels.md` |
| AG3 | ~~`Table.group_by` doesn't parallelize~~ **REFUTED on pyarrow 24 (scales 4.3× low-card, chunking irrelevant)**; residual high-card scaling folds into AG5'/#38372 | **resolved/closed 2026-07-09** | — | `AG3-table-groupby-parallelism.md` |
| AG5 | ~~Acero `count_distinct` slower than pandas~~ **SHELVED (Acero faster than pandas on pyarrow 24)**; NEW AG5' = Acero count_distinct ~4–5× behind Polars / doesn't parallelize | **resolved 2026-07-09; AG5' non-dup (rel. #38372)** | 4 | `AG5-count-distinct.md` |
| AG10 | **DataFusion** `single_distinct_to_groupby` fires for SQL but not the DataFrame API (~3.9× slower count-distinct) | **ACTION NEEDED.** Issue #23401 open. First PR #23403 was **closed by the stale bot** 2026-09-15 (not merged). Replacement **OUR PR #27080** (opened 2026-11-04) got **changes requested** by `kosiew` 2026-11-30 (generated names `alias1` / `count(alias1)` can collide with grouping columns; asks for collision-free names or a skipped rewrite; two optional nits) and the bot **marked it draft 2026-12-15** after 14 days without a push | **2** | `AG10-datafusion-singledistinct-dataframe.md` |
| AG11 | **DataFusion** `CrossJoinExec` mismatches schema metadata (right-biased `extend` vs left-biased `build_join_schema`; #16221 missed cross join) | **✅ MERGED 2026-12-16 as OUR PR #27081** (replaced #23442, which the stale bot closed 2026-09-16); issue #23434 closed. Not yet in a DataFusion release we checked | — | `AG11-datafusion-crossjoin-metadata.md` |
| AG13 | **DataFusion-Python** `register_record_batches` **panics** on an empty table | **✅ MERGED and RELEASED.** PR #1627 merged 2026-07-14 (issue #1626 closed); shipped from datafusion 54.1.0. On datafusion 56.0.0 (2026-12-19) an empty table now raises `ValueError: Cannot register record batches without a schema` instead of panicking, so our empty-frame guard stays (it now avoids an error, not a crash) | — | `AG13-datafusion-register-empty-panic.md` |
| AG14 | **DataFusion** inlines shared subplans (recompute; both DataFrame API + SQL CTEs) — novel **correctness** angle: a recomputed non-deterministic parallel float `SUM` under exact `==` gives wrong results (TPC-H q15 → 0 rows vs DuckDB 1; flaky, ~50% @ target_partitions=8) | **SHELVED — not actionable for us now** (flaky repro + generalization already accepted upstream #22676/#8777); **workaround kept**, comment not posted | — | `AG14-datafusion-subplan-cse.md` |
| AG15 | **NumPy** `StringDType(na_object=…)` has no coherent NA policy across the `np.strings` ufuncs (several behaviours; case ops leak `descriptor 'upper' … doesn't apply to a 'NoneType'`). Separately `partition`/`rpartition` had no `StringDType` loop | **hand-off-ready, not filed.** Re-checked 2026-12-21: NA policy **unchanged** on NumPy 2.5.5 and 2.6.0rc1 (`upper` still leaks the descriptor error, `str_len` / `add` raise `ValueError`). `partition` **works on 2.6.0rc1** without NA and now raises `ValueError: Null values are not supported` with NA, so drop the partition half | 3 | `AG15-numpy-stringdtype-na-ufuncs.md` |
| AG16 | **NumPy** `nansum`/`nanmean`/`nancumsum` return `NaT` on `timedelta64` with a missing value | **✅ RESOLVED UPSTREAM (not by us).** numpy PR #33212 "ENH: consistent handling of NaT across all nan-aware functions" merged 2026-11-12 (closes #33207). Checked 2026-12-21: NumPy 2.6.0rc1 skips `NaT` (`nansum` → 3 s); 2.5.5 still returns `NaT`. Nothing to file; drop any workaround once NumPy 2.6 is the floor | — | `AG16-numpy-nan-reductions-timedelta-nat.md` |
| AG17 | ~~**DataFusion** omits `ScalarFunction.output_type`~~ | **RESOLVED-UPSTREAM / NOT FILING** — fixed on `main` by PR #20597 (merged 2026-05-27, +regression test); absent only from the 54.0.0 *release* (branch-54 cut before the merge). The probe tested the released pip pkg and wrongly concluded "regression persists on main." Live salvage → **AG20**. Durable value: forced the `main`-first gate (§2.2) | — | `AG17-...md` (post-mortem) |
| AG20 | **DataFusion** producer omits aggregate `Measure.output_type` **and** emits `phase: UNSPECIFIED` + LIKE/ILIKE `output_type: None` | **PARTLY FIXED UPSTREAM (not by us).** `output_type` on aggregates: PR #25090 merged 2026-09-23 (issue #25049). `phase`: issue **#25100 open**, its PR #25146 closed unmerged 2026-10-27. LIKE/ILIKE `output_type` not re-checked. **Do not file; the open piece is #25100** (a data-point comment at most) | 4 | `AG20-datafusion-substrait-aggregate-output-type-phase.md` |
| AG19 | **Arrow** Substrait **consumer** has no mapping for the standard string functions `starts_with`/`ends_with`/`substring` | **MOSTLY FIXED UPSTREAM (not by us).** PR #50989 (GH-50988) merged 2026-09-28 maps `starts_with`, `ends_with` and `contains` both ways; checked on pyarrow 27.0.0 (they round-trip). **`substring` is still unmapped** (`utf8_slice_codeunits` → `No conversion function`), as is `count(distinct)`. DataFusion-side naming (`date_part`/`regexp_like`) unchanged | 4 | `AG19-arrow-substrait-consumer-function-coverage.md` |
| AG18 | **Arrow/Acero** Substrait consumer reads the deprecated `FetchRel.count` (every `LIMIT` silently returns 0 rows) and drops `AggregateRel` grouping `expression_references` (all rows in one group); root cause a vendored-proto lag (Arrow pins substrait v0.44.0) | **OUR PR #50635 (GH-50634) still OPEN** (checked 2026-12-21, last activity 2026-11-10; issue updated 2026-11-25). `kou` questioned the "Critical Fix" label and the AI-generated-code guidance, and asked whether the `ARROW_FLIGHT_SQL` / `ARROW_SUBSTRAIT` clauses in `ThirdpartyToolchain.cmake` can be unified (as of a 2026-09-27 copy of the page). No approval. No other fix on Arrow `main` found | **1** | `AG18-arrow-substrait-fetchrel-limit.md` |
| AG6 | Acero filter→reduce compaction tax | **SCOPED → don't file** (resolved multithreaded on 24.0.0) | — | `AG6-acero-filter-compaction.md` |
| AG7 | Arrow↔NumPy/pandas boundary tax | **SCOPED → not an Arrow gap** (dtype-model mismatch; clean numeric already zero-copy) | — | `AG7-boundary-tax.md` |
| AG8 | Gandiva expression-JIT unpackaged / not in Acero | **SCOPED → low value** (Acero project already removes the materialization tax; chain-JIT redundant) | — | `../MATERIALIZATION_EXPERIMENT.md` addendum + `../ARROW_GAPS.md` R2 |
| AG12 | Temporal unit downcast has no floor rounding (`*_temporal` missing `duration` kernel; `cast` truncates toward zero) | **gap #1 ✅ FIXED UPSTREAM:** #50395 closed 2026-07-31 by PR #50675 ("Support duration inputs in temporal rounding", not ours). Gap #2 (no rounding mode on `cast`) still has no issue | 4 | `AG12-arrow-temporal-duration-floor.md` |
| E | **pandas** sorted merge-join indexer (`Index.join` inner / `Index.intersection`) single-threaded (GH #51364, still open) | **step 1 merged** (OUR PR #66578, 2026-08-02, GIL release). The rest is unfiled: on the fork only `perf-parallel-join-driver` and `perf-parallel-libjoin` exist (checked 2026-12-21); the `bug-read-csv-interpreter-shutdown` and `cln-shared-worker-count` branches the hand-off names are **not on the fork** (local only, possibly lost). Pending human go-ahead | 3 | `E-parallel-libjoin-freethreading.md` |
| P1–P21 | **pandas** eager gaps found by comparing the lazy engine with eager on NumPy / masked / Arrow storage | **recorded, reproduced on pandas 3.1.2 + pyarrow 27.0.0 (2026-12-21), nothing new filed.** **P2 + P3 are covered by OUR open PR #71106** ("BUG: treat ArrowDtype boolean as numeric"); P11 is a duplicate of #61144 (open); P15-P19 belong under #63683 (open, RE2 vs Python regex); P4 and P11 also fit OUR umbrella issue #66626; P5 is #45562. P20 (join / categorical concat types from the data) and P21 (grouped `std` of an object string column raises `ValueError`, the Series `TypeError`) are new. In the 3.1.2 **release**, P8 is worse than on `main`: `int64[pyarrow].clip(2.5, 7.5)` silently truncates to `[2, 5, 7]` | 1 (P1) | `P-pandas-eager-gaps.md` |
| A21 | **Arrow** grouped aggregate given another function's options object returns all nulls silently (`stddev` with `ScalarAggregateOptions`); the scalar function raises | **still reproduces on pyarrow 27.0.0 (2026-12-21)**; second dup search found none; nothing filed | **1** | `P-pandas-eager-gaps.md` |
| A24 | **pyarrow** `make_fragment(row_groups=...)` puts the row groups in a Python set and can read them in another order | found on pyarrow 27.0.0; no report found; nothing filed | 3 | `A24-arrow-make-fragment-row-group-order.md` |
| A23 | **Arrow** `replace_substring_regex`: for an anchored pattern `max_replacements=1` is ~2x SLOWER than the default with the same result; Arrow's replace costs what an extract costs (ClickBench q29) | **still reproduces on pyarrow 27.0.0** (synthetic 300K URLs, one thread: 729 vs 1,456 ns a row); second search found no report; nothing filed | 3 | `A23-arrow-regex-replace-cost.md` |
| A22 | **Arrow** `cumulative_*` have no kernel for boolean / duration / timestamp / string | still no kernels on pyarrow 27.0.0; #39233 (closed 2024) did not cover them; no other report found | 4 | `P-pandas-eager-gaps.md` |
| AG24 | **Arrow** decimal `product` (scalar and hash) never widens precision while `sum` does since pyarrow 21; values overflow the declared type and wrap silently past the physical width | **non-dup, file-able, nothing filed.** Still on pyarrow 27.0.0 (`hash_product` of `decimal128(10, 2)` stays `decimal128(10, 2)`, `sum` gives `(38, 2)`). Unfixed half of #35166 / PR #44184. Was numbered AG20 in `../ARROW_GAPS.md` before 2026-12-21 (clashed with this table's AG20) | 2 | `../ARROW_GAPS.md` (AG24 detail) |
| AG26 | **NumPy** `np.unique` of integers hashes them (`_unique_hash`) and is 10-30x slower than a sort, superlinear (65,536 int64: 14.6 ms vs 0.6) | **already reported, do not file:** numpy #31969 open; #32096 closed, #32873 open work on it. Lazy pandas sorts instead (`backends/numpy/distinct.py`) | — | `AG26-numpy-unique-integer-hash.md` |
| AG27 | **NumPy** `astype` of a datetime64 array of about 1,000+ values to a coarser unit segfaults when a value overflows (fewer values raise `OverflowError`) | **fixed in NumPy 2.5.5** (checked 2026-12-26); nothing to file | — | `AG27-numpy-datetime-cast-overflow-segfault.md` |
| AG28 | **Arrow** `Table.group_by` with float keys of few digits (0.5, 12.0): its hash hardly differs, the time grows with the square of the rows (100,000 rows, two keys: 4.1 s; as integers 6 ms) | found on pyarrow 26.0.1 (2026-12-26); quick search found no report; the lazy engine reverses the bytes of the keys; nothing filed | 1 | `AG28-arrow-group-by-float-keys.md` |
| AG29 | **Arrow** `ChunkedArray.take` of a few rows joins all chunks first (65,536 of 12M rows: 0.4 ms from one chunk, 20 ms from ten); `BooleanArray.to_numpy` reads one bit at a time (12M rows 11 ms, `np.unpackbits` 0.9 ms) | take is arrow #25822 (open); booleans not reported. **Both fixed on the user's fork, not submitted** (`perf-take-few-from-chunks`, `perf-bool-to-numpy`) | 1 | `AG29-arrow-take-and-booleans.md` |
| SG1 | **sqlglot** a percentile in the order key of another is written wrongly for DuckDB | fix and test ready, no report found; nothing filed | 2 | `SG1-sqlglot-nested-percentile.md` |
| AG31 | **Arrow** reads whole Parquet row groups, however few rows are wanted | measured, with a trial fix; arrow #56296 (open) has the ranges, arrow #50453 (open) the decoders; nothing filed | 3 | `AG31-arrow-parquet-row-ranges.md` |
| AG30 | **Arrow** `take` / `filter` of a slice of nested fixed-size lists give wrong rows | reported by others, arrow #56338 (open) | — | — |
| F–H | FT overhead; np.argsort; other | **not hand-off-ready** (characterization / needs scoping) | — | tracked in `../ARROW_GAPS.md` + `../PERF_CEILING.md` |

## Shared playbook (every hand-off assumes these)

### 1. Environment
The repo's `pandas-dev` env is pinned to **old pyarrow (23.0.1)** — do NOT
benchmark/verify upstream claims against it. Spin up a fresh, throwaway venv on
the **current** releases:
```
python -m venv /tmp/upstream-venv && . /tmp/upstream-venv/bin/activate
pip install -U pyarrow polars numpy pandas
python -c "import pyarrow, polars, numpy; print(pyarrow.__version__, polars.__version__)"
```
Run the feature's standalone benchmark here. Record the versions in the issue.

### 2. Standard gates (ALL must pass before filing)
1. **Reproduce on the latest release** (not 23.0.1) — the gap may be fixed.
2. **Confirm the defect exists on the project's `main`/HEAD, not just the released
   package** (added 2026-07-12 after AG17 — a released-artifact mirage). The
   release answers "is it *shipped*"; only `main` answers "is it *fixed*." A
   producer/optimizer/consumer defect can be fixed on `main` yet still present in
   the newest pip/conda binary if the release branch was cut before the fix
   merged. Before any "still broken / regression / incomplete-fix" claim:
   - `git grep`/read the actual source path on `main` for the field or behavior
     (e.g. GitHub raw file), and
   - `git merge-base --is-ancestor <fix-commit> <release-tag>` (or the GitHub
     `compare/<tag>...<sha>` API — `diverged`/`ahead` = fix NOT in the release).

   If a candidate fix is on `main` but not in the release you tested, the finding
   is an **unreleased fix** (zero action — self-resolves next release), NOT a
   regression. AG17 died on exactly this; AG20 is its salvage, gated correctly.
3. **Duplicate search** on the target repo: `gh api -X GET search/issues -f
   q="repo:apache/<repo> <terms>"` across several phrasings **plus** manual
   review of adjacent issues **and the closed PRs that touched the code path**.
   Record what you searched. If a dup exists, attach our benchmark as a data point
   instead of filing anew. Distinguish an *issue* number from the *PR* that closed
   it — they are one fix, not two precedents (an AG17 misread).
4. **Self-contained repro** — a script using only the target library (+ a peer
   like polars for reference), synthetic data, asserts correctness, prints
   versions. Must run on a modest machine.
5. **Human approval** — filing is outward-facing (see guardrails).

### 3. Filing conventions (apache/arrow)
- Title prefix by area: `[C++][Acero]`, `[C++][Compute]`, `[Python]`, etc.
- Labels: `Type: enhancement` / `Type: bug`, `Component: C++` / `Component: Python`.
- Tone: **question + evidence + offer to help**, not a demand. Lead with the
  enhancement framing where it's a perf gap (not a crash).
- Attach/inline the repro; include a results table and the env header.

### 4. Guardrails (non-negotiable)
- **Never open an issue or PR without explicit human go-ahead.** It is
  outward-facing, irreversible, and carries the human's GitHub identity.
- Don't over-claim internal mechanism — state measurements as fact, mechanism as
  hypothesis for maintainers to confirm.
- Keep the engine's local workaround regardless of upstream outcome.

### 5. Definition of done
gates green → draft approved by human → filed → **issue/PR number recorded back
in `../ARROW_GAPS.md`** (and here) → optional: offer a PR if the fix is in scope.

## Maintenance
New upstream item → add a line to `TRACKER.md`, a row above + a hand-off doc here, and a registry row in
`../ARROW_GAPS.md`. This folder is the single source of truth for the upstream
track's execution; `../ARROW_GAPS.md` is the source of truth for the findings.
