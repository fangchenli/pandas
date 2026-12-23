# The physical engine as the default of `collect()`

**Switched 2026-12-22** (user: "do 1 then 2", item 1 being this switch).
`collect()` now runs the physical engine; `collect(use_physical_planner=False)`
is the old default evaluator (`eval_plan.py` + `eval.py`, eager pandas calls),
kept as the reference the engine is tested against. A file source and
`workers=...` use the physical engine whatever the flag says.
`streaming=True`, `spill_config` and `order="relaxed"` raise only with
`use_physical_planner=False`.

What the switch took (the rest of this file is the investigation before it):

1. **Hand-offs to eager pandas are quiet** (`compute.lazy.fallback_warnings`,
   default False). They are recorded in any open `conversion_ledger`, and
   `strict=True` raises; the option brings `LazyFallbackWarning` back. The
   lazy test conftest turns it on, so tests still see every hand-off.
2. **A probe of ordinary queries** (casts, windows, aggregates, text, dates;
   150 queries, both evaluators, 2K and 1M rows) found one wrong value
   (when/then text cut to the other value's width) and four spots where the
   physical engine was slower than the eager evaluator (a whole-column text
   min / max / first / last beside row columns, integer `diff`; casts to
   masked types and a whole-column text `n_unique`, a few ms at 1M rows,
   are left). All fixed but the last two.
3. **Tests name the evaluator they mean.** Every test file that compares
   the two now passes `use_physical_planner=False` for the reference (the
   "default" modes of the `MODES` tables too), so the suite checks the same
   pairs as before; files that never named an evaluator now run the
   physical engine.

Still handed to eager pandas (correct, recorded, quiet): grouped median /
quantile of masked, Arrow or float32 columns (NumPy int / float64 columns
run on the key codes with pandas' own `group_quantile` since 2026-12-23, a
column's quantiles in one pass; integer quantiles that stay integers go to
pandas), grouped any / all of masked or Arrow columns (NumPy bool / int /
float on the key codes since 2026-12-23), grouped std / var of masked,
Arrow or float32 columns or with a ddof other than 1 (NumPy int / bool /
float64 columns run on the key codes with pandas' own kernel since
2026-12-22), whole-column
median / quantile, casts to masked / Arrow / `str`,
windows over groups of other value types, `str + str` of `str` columns.
(Grouped min / max of datetimes and durations runs in the engine since
2026-12-22: pandas' own kernel on the int64 view, NaT skipped.)
`median` / `first` / `last` / `n_unique` / `quantile` over partitions
(and over the whole frame) are in the default evaluator since 2026-12-22,
eager's `groupby(keys).transform` values and types; the physical engine
hands them to it. Neither evaluator has `shift` / `diff` / `pct_change`
over partitions yet, nor a `quantile` of booleans (eager has none either).
A plan whose frame has a categorical with categories Arrow cannot hold
(intervals from `pd.cut`, periods, text mixed with numbers) runs whole in
the default evaluator (recorded as a `collect` hand-off): the engine stores
categoricals as Arrow dictionaries. Since 2026-12-22.

## Before the switch

`LazyDataFrame.collect()` ran the plan in the default evaluator unless
`use_physical_planner=True`, a file source or `workers=...` sent it to the
physical engine.

## The experiment

The whole lazy suite was run with `collect()` sending every plan to the
physical engine (a temporary switch in `frame.py`, removed again).

- 23,295 of 23,330 tests passed before the fixes below.
- 24 failures were tests that count kernel calls (`test_cython_join.py`
  `TestStringGroupKeysAsCodes`, `TestJoinChainComposition`): with the switch
  their "reference" `collect()` ran the physical engine too, so every call was
  counted twice. Not a problem of the engine.
- 3 failures were API tests that expect `streaming`, `spill_config` and
  `order="relaxed"` to raise without the physical planner. They would simply
  be accepted.
- 8 failures were real: `when().then().otherwise()` came back masked
  (`Int64`, `boolean`) from the physical engine where the default gives
  `int64` / `bool`, because the plan called every conditional nullable. Fixed:
  it is nullable only without `otherwise` or when a value taken may be
  missing. Looking at it found two more physical bugs, also fixed: a
  fraction taken into an int column was cut (`then(1.5).otherwise(0)` gave
  `1`), and `then(None)` over a NumPy column raised.

## Speed is not a blocker

Best of 15 (7 at 2M rows), 4 cores, one session:

| query | 1,000 rows default / physical | 100,000 rows | 2,000,000 rows |
|---|---|---|---|
| filter + select | 1.27 / 0.56 ms | 2.15 / 1.25 | 36.0 / 11.1 |
| group_by sum | 5.78 / 0.36 | 9.47 / 1.11 | 50.1 / 11.0 |
| with_columns | 0.36 / 0.44 | 2.83 / 1.23 | 40.7 / 23.4 |
| sort head | 0.92 / 0.44 | 2.77 / 1.24 | 34.6 / 13.7 |
| join to a group-by | 7.26 / 1.08 | 16.0 / 2.77 | 100.0 / 32.8 |
| rank over | 1.28 / 1.04 | 35.2 / 14.5 | 1,432 / 517 |
| str contains | 0.81 / 0.83 | 6.49 / 2.81 | 188 / 17.8 |

Only `with_columns` at 1,000 rows was slower (0.08 ms).

## What does block it

1. **Fallback warnings.** The physical engine hands an operation it has no
   kernel for to eager pandas and warns (`LazyFallbackWarning`) each time.
   The default evaluator never warns. As the default, ordinary queries would
   start warning. Under the switch the suite logged 25,853 fallbacks. Common
   ones in ordinary use (checked at 300,000 rows too):
   - window functions over partitions other than rank: `cum_sum().over()`,
     `shift().over()`, `count().over()` (1,758 in the suite). Since
     2026-12-22 row_number, count, sum, mean, min, max, cum_sum / cum_min /
     cum_max and lag / lead of int64, float64 and bool columns over plain
     key columns run in the engine (backends/numpy/grouped_window.py),
     and so do the rolling statistics (sum / mean / min / max / std / var /
     count / median, on pandas' own window kernels, eager's floats) and
     ffill / bfill with a limit (eager's own fill kernel; also datetimes);
     other value types, std / var, cum_prod and lag with a default still
     fall back. Neither evaluator had rolling or fills over partitions
     before that ("Window function not supported")
   - grouped `median` and `quantile` on every storage, grouped `std` of a
     NumPy column
   - `diff` and rolling statistics of masked and Arrow columns
   - casts to masked and Arrow types (`Float64`, `Int64`, `double[pyarrow]`)
   - expressions mixing NumPy and Arrow columns
   - `ffill` / `bfill` with a limit; `between`, `isin`, `clip` and
     comparisons on operand types outside the kernels

   Either the warning becomes opt-in (keep the ledger, warn only under
   `strict` or an option) or these kernels come first. The answers are right
   either way: the fallback is eager pandas over the same columns.
2. **A type disagreement still open:** `when().then(1).otherwise(None)`
   over NumPy columns is `object` in the default evaluator and `Int64` in the
   physical engine (plan: nullable `int64`). The lazy rule for an int column
   that may be missing (EAGER_DIFFERENCES, record P20) says `float64`; neither
   evaluator does that yet.
3. **The default evaluator's role.** Most "evaluators agree" tests use plain
   `collect()` as the reference. They should name it
   (`use_physical_planner=False`) before a switch, and the default evaluator
   should stay available as that reference.

Nothing else turned up: with the fixes above, every other test gives the same
answer with either engine as the default.
