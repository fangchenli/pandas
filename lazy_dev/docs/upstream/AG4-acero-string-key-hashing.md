# AG4: Arrow's group-by is slow on `large_string`, not on text as such

**Cause found on 2026-12-29. The draft below is wrong where it says "text": its benchmark
used `large_string` only. Do not send it.** Nothing was posted.

`Grouper::Make` (`cpp/src/arrow/compute/row/grouper.cc`) takes `GrouperFastImpl`, a
SwissTable over whole rows, unless a key is `large_string`, `large_binary` or a view
(`CanUse`). Those go to `GrouperImpl`: a `std::unordered_map<std::string, uint32_t>` with a
new `std::string` for each row. pandas gives Arrow its texts as `large_string`. The fast one
refuses it because its columns have 32-bit offsets.

pyarrow 27.0.0, 4 threads, 2M rows of ClickBench, ms (`large_string.py` in
`upstream-fixes/arrow-group-by` of the project folder):

| | `string` | `large_string` |
|---|---|---|
| q15's group-by, 200,913 rows, 105,634 groups | 25 | 82 |
| the same, cast to `string` and back (the casts take 0.2) | | 27 |
| all rows by phrase | 42 | 176 |
| distinct phrases by region | 57 | 240 |
| join of 200,913 rows to 100,664 phrases | 17 | 61 |

**Fix in Arrow (not tried):** in `GrouperFastImpl`, turn the offsets of each batch of 1,024
rows into 32-bit ones, relative to the first, and widen them again in `GetUniques`. About 100
lines in one file, and tests. To settle: a batch whose text is over 4 GB, and more than 4 GB
of distinct text; both work today (`BatchOver2GB`, `UniqueKeysOver2GB` in `grouper_test.cc`
test 2 GB). Joins refuse `large_string` in a place of their own (`HasLargeBinary` in
`hash_join_node.cc`) and are separate work.

**Threads (AG5'):** each thread fills a table of its own, and `GroupByNode::Merge` puts them
together on one thread. With mostly distinct keys that costs as much as it saves: 2M rows by
`UserID` take 53 ms on one thread and 46 on four. A fix means splitting the keys between the
threads, a redesign; arrow #27873 (closed), "not planned", was the preparation for it.

Searched on 2026-12-29: no issue about `large_string`. arrow #50224 (merged, ours) sends views to the
slow one on purpose. arrow #53816 (open) grows the SwissTable in one step; `grow_double` is
5 to 10% of the time here. arrow #38372 (open) is about another table (`MemoTable`).

---

## Old hand-off: AG4 — Acero string-key hash-aggregate is 3.5–10× slower than dict-encoded

**For:** a fresh agent. Read `README.md` (playbook) first. **Priority 1** — the
most ready upstream item. **Status:** verified + non-duplicate; one gate left
(latest-Arrow re-check) + human approval, then file.

## Goal
File an apache/arrow enhancement issue reporting that Acero's hash aggregate on
raw `string`/`large_string` group keys is 3.5–10× slower than on the
dictionary-encoded form of the same keys, with a reproducible benchmark; offer
to help. (Optionally, scope an internal-dict-encoding fix — discuss first.)

## Context (1 paragraph)
The lazy-pandas probe found that routing groupby through Acero is fast only when
string keys are dictionary-encoded first; raw string keys are multiples slower.
The engine already dict-encodes as a workaround. This is the cleanest upstream
candidate: large, robust, reproducible, no morsel-parallelism confound.

## Evidence (already gathered, pyarrow 23.0.1, 10M rows, 1 string key + float sum)
| distinct keys | raw `large_string` | dict-encoded | ratio | vs Polars (1 core) |
|---|---|---|---|---|
| 100 (1 core) | 388 ms | 46 ms | 8.5× | acero 3.8× slower than polars |
| 10,000 (1 core) | 518 ms | 53 ms | 9.7× | — |
| 1,000,000 (1 core) | 2404 ms | 595 ms | 4.0× | — |
| 100 / 1M (8 cores) | 96 / 2527 ms | 12 / 446 ms | 7.9× / 6.2× | — |
Results identical across methods. Honest residual: at K=1M, Polars' high-card
hash still edges acero_dict (342 vs 446 ms multi-thread) — dict-encoding doesn't
*fully* close the gap at extreme cardinality. Mechanism hypothesis: the grouper
re-hashes raw key bytes per row instead of interning.

## Reproducible artifact (exists)
`../../benchmarks/bench_arrow_string_groupby.py` — standalone (pyarrow + polars +
numpy, synthetic data, cardinality × thread matrix, asserts correctness).
Run per `README.md` §1:
```
POLARS_MAX_THREADS=1 python bench_arrow_string_groupby.py   # per-thread kernel
python bench_arrow_string_groupby.py                        # real-world
```

## Gates (status)
- [x] Verified (above). [x] Duplicate search done — non-duplicate (closest is
  DataFusion #27498, Rust, different). See `UPSTREAM_AG4_STRING_HASH.md` for the
  searched phrasings.
- [x] **Latest-Arrow re-check (June 2026):** re-ran on **pyarrow 24.0.0** /
  polars 1.42.0 (fresh venv). Gap persists, unchanged from 23.0.1
  (1-core ratios 8.4×/9.5×/4.0× at K=100/10k/1M). Draft numbers refreshed.
- [ ] **Human approval to file** — the only remaining gate.

## Deliverable
The ready issue draft (title, labels, body with the table + repro + hypothesis)
is in **`UPSTREAM_AG4_STRING_HASH.md`** → "Draft issue". Update its numbers with
the latest-Arrow run, then file with `gh issue create --repo apache/arrow`
(only after approval). Title:
`[C++][Acero] Hash aggregation on string group keys is 3.5–10× slower than on dictionary-encoded keys`.

## Definition of done
Latest-Arrow gate green → draft refreshed + approved → filed → issue number
recorded in `../ARROW_GAPS.md` AG4 and `README.md` index. Optional next: ask
maintainers whether internal string-key dict-encoding is in scope; if yes, scope
a C++ PR (separate, larger task).
