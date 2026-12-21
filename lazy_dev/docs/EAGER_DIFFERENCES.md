# Where lazy deliberately differs from eager pandas

Eager pandas is the reference for values, not ground truth for types. Where
eager's result depends on the storage of a column, on its width, or on whether
a row happens to be missing, lazy picks one rule and applies it to every
storage and in both evaluators (`collect()` and
`collect(use_physical_planner=True)`). This file lists every such rule. Each
one is also a line in the eager-gap record
([upstream/P-pandas-eager-gaps.md](upstream/P-pandas-eager-gaps.md)).

The tests compare lazy with eager through helpers that apply these rules to
the eager result (`_as_lazy_types`, `_fill_reference`, `_bool_arrow_reference`
in `pandas/tests/lazy/test_evaluators_agree.py`; `_stored_like` in
`test_semantic_matrix.py`), so a new difference has to be written down there
before a test passes.

## Differences

| Call | Eager | Lazy | Why |
|---|---|---|---|
| `diff` of a NumPy `int8` / `int16` column | `float32` (wider integers give `float64`) | `float64` | One result type for every integer width (pandas #45562) |
| `shift`, `diff`, `lag`, `lead` of a NumPy `bool` column | an object column holding `True` / `False` / `NaN` | masked `boolean` with `<NA>` | A typed column; arithmetic on the result works. `shift(0)` and a shift with a boolean `fill_value` stay NumPy `bool` (no row goes missing) |
| `fill_null` with a scalar of another kind (`"z"` into numbers, `1` into text, a timestamp into a float) | NumPy and `str` columns become object when a row is missing and are returned unchanged when none is; masked raises `TypeError`, Arrow `ArrowInvalid` | `TypeError` on every storage, whatever the data | The outcome must not depend on the data. A float column takes an integer, an integer column a float without a fraction, an object column anything |
| `cum_sum`, `cum_prod`, `cum_mean`, `cum_min`, `cum_max` of `bool[pyarrow]` | raise `TypeError` | as masked `boolean`: sums and products are `int64[pyarrow]`, the mean `double[pyarrow]`, extremes `bool[pyarrow]` | Missing implementation in eager (record P2) |
| whole-column `std`, `var`, `median` of `bool[pyarrow]` | raise (the grouped forms work) | `double[pyarrow]`, the values of the masked column | Series and group-by disagree in eager (record P3) |
| grouped or whole-column `any` / `all` of `duration[pyarrow]` | NumPy `bool` | `bool[pyarrow]` | Every other Arrow column gives `bool[pyarrow]` (record P4) |
| a whole-column aggregate in `select` / `with_columns` (`col("x").sum()` broadcast over the rows) on a masked or Arrow column | a NumPy column, since eager reduces to a Python scalar first | the storage of the grouped aggregate: `Int64` / `Float64` / `boolean`, or the Arrow type. A sum of integers is 64 bits wide; `count` is `Int64` or `int64[pyarrow]`; `n_unique` stays NumPy `int64` | `select(col("x").sum())` and `group_by(...).agg(col("x").sum())` give the same storage |
| group key or `min` / `max` of an object column of strings | `str` (inferred from the values) | object | A type cannot depend on the values |
| join with suffixes that produce duplicate column names | warns (deprecated) | raises `MergeError` | Lazy refuses duplicate labels |

## Eager behaviour lazy still copies

These were looked at and left as they are; each is a candidate for a later
decision.

- `lag` / `lead` of a NumPy integer column give a masked integer column
  (eager `shift` gives `float64`). This one is lazy's own choice, kept.
- A rolling function with window 0 returns values instead of raising.
- A string test (`str.contains`, ...) on an object column gives `None` for a
  missing row.
- `clip` of an integer column to fractional bounds: `float64` for NumPy, an
  error for masked and Arrow (record P8).
- `isin` is `boolean` for a masked column and NumPy `bool` for an Arrow one
  (record P9).
- `any` / `all` of a string column: the grouped form works for `str` and
  masked strings, the whole-column form raises.
- Aggregates of an object column that holds booleans and `None` are typed
  from the values (the plan says object).
