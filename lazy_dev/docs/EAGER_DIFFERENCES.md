# Where lazy deliberately differs from eager pandas

Eager pandas is the reference for values, not ground truth for types. Where
eager's result depends on the storage of a column, on its width, or on whether
a row happens to be missing, lazy picks one rule and applies it to every
storage and in both evaluators (`collect()`, the physical engine, and
`collect(use_physical_planner=False)`, eager pandas calls). This file lists every such rule. Each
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
| `shift`, `diff`, `lag`, `lead` of a NumPy `bool` column | an object column holding `True` / `False` / `NaN` | masked `boolean` with `<NA>` | A typed column; arithmetic on the result works. `shift(0)` and a shift with a boolean `fill_value` stay NumPy `bool` (no row goes missing). A comparison with a missing value is `<NA>` here and False in eager (`!=`: True); captured eager code has eager's answer ([EAGER_CAPTURE.md](EAGER_CAPTURE.md), "True, False and NaN") |
| `fill_null` with a scalar of another kind (`"z"` into numbers, `1` into text, a timestamp into a float) | NumPy and `str` columns become object when a row is missing and are returned unchanged when none is; masked raises `TypeError`, Arrow `ArrowInvalid` | `TypeError` on every storage, whatever the data | The outcome must not depend on the data. A float column takes an integer, an integer column a float without a fraction, an object column anything |
| `cum_sum`, `cum_prod`, `cum_mean`, `cum_min`, `cum_max` of `bool[pyarrow]` | raise `TypeError` | as masked `boolean`: sums and products are `int64[pyarrow]`, the mean `double[pyarrow]`, extremes `bool[pyarrow]` | Missing implementation in eager (record P2) |
| whole-column `std`, `var`, `median` of `bool[pyarrow]` | raise (the grouped forms work) | `double[pyarrow]`, the values of the masked column | Series and group-by disagree in eager (record P3) |
| grouped or whole-column `any` / `all` of `duration[pyarrow]` | NumPy `bool` | `bool[pyarrow]` | Every other Arrow column gives `bool[pyarrow]` (record P4) |
| a whole-column aggregate in `select` / `with_columns` (`col("x").sum()` broadcast over the rows) on a masked or Arrow column | a NumPy column, since eager reduces to a Python scalar first | the storage of the grouped aggregate: `Int64` / `Float64` / `boolean`, or the Arrow type. A sum of integers is 64 bits wide; `count` is `Int64` or `int64[pyarrow]`; `n_unique` stays NumPy `int64` | `select(col("x").sum())` and `group_by(...).agg(col("x").sum())` give the same storage |
| `isin` on an Arrow column or a masked string column | NumPy `bool` (a masked number gives `boolean`) | `bool[pyarrow]` for Arrow, `boolean` for every masked column | A mask is stored as its column is, as `str.contains` and comparisons are (record P9) |
| `isin` with a `Timestamp` that has nanoseconds, on an Arrow time column | looks up the microsecond below it, as Arrow infers microseconds from a `Timestamp` | the exact time; none is equal in a column of microseconds or less | `==` with the same `Timestamp` is exact in eager too |
| `clip` of an integer column to fractional bounds | `float64` for NumPy; masked and Arrow raise `TypeError` | float64 in the column's storage (`Float64`, `double[pyarrow]`) | `clip` is a min / max with a number, and arithmetic with a float promotes on every storage (record P8) |
| rolling statistics (`rolling_sum`, `rolling_mean`, ..., and `rolling(...).agg(...)` over a time window) of a masked or Arrow column | NumPy `float64`, `NaN` for a short window | `Float64` or `double[pyarrow]`, missing for a short window | `Series.rolling` has no extension-array path |
| `any` / `all` of a text column (`str`, `string`, Arrow string) | answers for `str` (Python truth of a string), for a masked string only when grouped, raises for Arrow | `TypeError` when the query is built, grouped or not. An object column is still answered | Truth of a string is a Python accident, and eager disagrees with itself |
| `quantile`, grouped or whole column | type depends on storage and on grouping: a grouped NumPy `uint8` / `int16` "lower" is `int64`, a grouped NumPy `float32` "lower" is `float64`, a grouped masked or Arrow `float32` "linear" stays float32, a whole-column one follows the column | "lower", "higher", "nearest" give the column's dtype; "linear" and "midpoint" give float64 in the column's storage (`float64`, `Float64`, `double[pyarrow]`); datetimes and timedeltas keep their type | One rule: an element interpolation returns a value the column holds (record P12) |
| `quantile` of a boolean column | NumPy `bool` raises `TypeError`; whole-column `boolean` / `bool[pyarrow]` raise; grouped masked and Arrow booleans count as 0 / 1 | counts as 0 / 1 on every storage, grouped or not; an element interpolation gives a boolean | Eager already defines the answer in its grouped masked path (record P13) |
| `sum` / `mean` of a float32 column | adds in float32: the last bits are off for a good share of the groups of a large column | adds in float64 and rounds to float32 once (the float32 nearest the exact result). The whole-column mean of `float[pyarrow]` is `double[pyarrow]`, as Arrow's is | Correctly rounded, and independent of the order rows are added in, which a parallel engine does not fix (record P14) |
| group key or `min` / `max` of an object column of strings | `str` (inferred from the values) | object | A type cannot depend on the values |
| left / right / outer join and `join_asof`: columns of the side that can come up empty | typed from the data: a NumPy `int64` column stays `int64` when every row found a match and is `float64` when one did not; a NumPy `bool` stays `bool` or becomes object | always the type that can hold a missing row: `float64` for NumPy integers, masked `boolean` for NumPy bools; masked and Arrow columns keep theirs. A key collapsed by `on=` is never missing and keeps its type | A type cannot depend on the values; a masked boolean holds what eager's object column of True / False / NaN holds. A comparison with a missing value is `<NA>` here and False in eager (`!=`: True); captured eager code has eager's answer ([EAGER_CAPTURE.md](EAGER_CAPTURE.md), "True, False and NaN") |
| whole-column `first` / `last` / `min` / `max` of a categorical column in `select` | the value, broadcast as a `str` (or number) column | a categorical column with the input's categories | A whole-column aggregate keeps its column's storage, as for masked and Arrow columns |
| `concat` of categoricals with different categories | one plain column typed from the data (`int64` for integer categories without a missing value, `float64` with one; object for bools) | one plain column that can hold a missing value: `str`, `float64`, masked `boolean` | A categorical can hold a missing value whatever its categories; a type cannot depend on the values |
| join `on=` categoricals with different categories, or one beside a plain column | typed from the data: `int64`, `float64`, `str` or object; an outer join of integer categories raises `AssertionError` (P47) | one plain column, as for `concat` | A type cannot depend on the values |
| right / outer join `on=` numbers or booleans of two types | the left's type if it can take the values (`int32` beside `int64`, `Int64` beside `float64`), object for a masked beside an Arrow column or a boolean beside a number | the type that holds the values of both, masked or Arrow if one of them is | A type cannot depend on the values |
| join with suffixes that produce duplicate column names | warns (deprecated) | raises `MergeError` | Lazy refuses duplicate labels |
| `when` / `otherwise` with a number in one branch and a bool in the other | object for NumPy; masked and Arrow follow the first branch's type or raise | the number's type, True as 1 (nullable or Arrow if one of the branches is) | A type cannot depend on which branch comes first |
| whole numbers of an ArrowDtype column that outgrow the column (`int8 * int8`) | raises `ArrowInvalid` | wraps around, as a NumPy and a masked column do | One rule for every storage; no kernel looks at each value |
| arithmetic with the constant `None` beside a masked column | raises `TypeError` | missing, as with `pd.NA`, and as eager does for an Arrow column | One rule for every storage |
| a narrow integer column and its own aggregate (`int8 + sum`) | wraps around in the column's type | 64-bit integers | An aggregate has a type of its own |
| cast of an infinite or too large masked or Arrow float to a NumPy integer | whatever the processor gives (`-2**63`, 0) | raises, as for a NumPy column | A made-up number is a wrong answer |
| a window (`over`) of a categorical: `sum`, or `min` / `max` without an order | raises `TypeError` when it runs | raises `TypeError` when the query is built | |
| `diff` of a 64-bit integer column | subtracts in the column's type, so it wraps: `[2**63 - 1, -2**63]` gives 1.0, a uint64 `[5, 2]` gives 1.8e19 | the exact difference as float64: int64 subtraction where it does not overflow, float subtraction where it does, uint64 in the direction that does not wrap | A difference is a value, not an overflow accident (record P22) |
| a NumPy column of the other byte order (`>i8`) | kept; `df[mask]` and `take` of the frame raise `ValueError` | read in the machine's byte order (`int64`), same values | Every operation then works (record P23) |
| NaN in a `double[pyarrow]` / `float[pyarrow]` column, aggregated in a group-by | a number: `count` counts it, `sum`, `mean`, `min` and `median` of its group are missing | a missing value, as in NumPy and masked floats | NaN is a missing value everywhere in the engine; the reference evaluator still gives eager's answer |
| `0.0` and `-0.0` in a `double[pyarrow]` / `float[pyarrow]` column: group key (`group_by`, window `over()`), `nunique`, multi-column `drop_duplicates`, a sort on two keys | two groups and two distinct values (Arrow hashes the bits); one-column `drop_duplicates` makes one; `sort_values` on two keys raises `Categorical categories must be unique` | one value everywhere, as for NumPy and masked floats | Equal values are one key (record P25) |
| Grouped `sum` / `product` of an `int8` / `int16` / `int32` (or unsigned) column, NumPy, masked or Arrow | the column's own width while every group's total fits, `int64` when one does not (an unsigned column too) | `int64` (`uint64` for unsigned) in the column's storage, whatever the totals, as the whole-column sum | The type must not depend on the data: the plan can name it, and the partitions of a distributed query agree (ClickBench q10 on workers) |
| `lag` / `lead` (also `over()`) of a NumPy `int64` / `uint64` column, no default | shifted through `float64`, so values past 2**53 round before the masked `Int64` result is made | the integers themselves, exact, in both evaluators | A moved value is the same value |
| Rank within partitions (`over()`) of a `timestamp[pyarrow]` column | `float64` (the whole-column rank is `double[pyarrow]`) | `double[pyarrow]` | A column's storage is kept |
| `//` and `%` of an Arrow number column (`int64[pyarrow]`, `double[pyarrow]`) | `%` raises `NotImplementedError`; `//` by zero raises `ArrowInvalid`; integers are divided through float64 (wrong past 2**53) | the floor quotient and remainder, exact for integers, missing where the divisor is zero, in both evaluators | Arrow columns support the arithmetic NumPy and masked columns do |

## Eager behaviour lazy still copies

These were looked at and left as they are; each is a candidate for a later
decision.

- `cast("category")` takes its categories from the values the column holds,
  so the plan cannot name the dtype and says object; the result is the
  categorical eager builds. `cast(pd.CategoricalDtype([...]))` is planned.
- `lag` / `lead` of a NumPy integer column give a masked integer column
  (eager `shift` gives `float64`). This one is lazy's own choice, kept.
- A rolling function with window 0 returns values instead of raising (a sum
  of 0, a missing mean), the same on every storage.
- A string test (`str.contains`, ...) on an object column gives `None` for a
  missing row.
- `fill_null` of an integer column with a fractional float raises, while
  `clip` to a fractional bound promotes to float. The fill rule keeps the
  column's type; changing it would make a NumPy integer column (which has no
  missing rows) and a masked one answer with different types.
- Aggregates of an object column that holds booleans and `None` are typed
  from the values (the plan says object).
- `fill_null` of an Arrow timestamp or duration column with a value of a
  finer unit (`timestamp[s]` filled with half a second) truncates the value,
  as eager does; a NumPy column widens its unit to hold it (record P24).
- A window function of a NumPy int column over a key that holds a missing
  value (`col("i").cum_sum().over("x")`, `x` float with NaN): rows with a
  missing key are in no partition, so their value is NaN and the column is
  `float64`; with no missing key in the rows it is `int64`. The plan says
  `int64` either way, and a distributed run, where each worker sees other
  rows, can come back `float64` where the whole run is `int64`. Open: the
  plan should say `float64` whenever the key may be missing, but a NumPy
  float key is always planned as possibly missing, so that changes the type
  of every window over a float key.
- An integer divided by zero (`//`, `%`) follows each storage's eager
  answer: a NumPy column becomes `float64` with `inf` / `NaN` (a type that
  depends on the values: the plan says `int64`), a masked column gives
  `0`. An Arrow column gives a missing value (see above). Only rows that
  reach the division decide: one that a filter or a join before it drops
  does not count, and does not make a cast fail either
  (`type_inference.is_value_dependent` keeps such an expression above it).
- Rolling windows read `inf` and `-inf` as missing values, as eager does
  on every storage: `rolling_max(2)` of `[inf, 1.0]` is missing at the
  second row, not `inf`. Sums, means and deviations use pandas' own
  rolling kernels on NumPy columns, so a window after an `inf` or a very
  large value is not spoiled by a running total. `rolling_argmin` and
  `rolling_argmax` (no eager counterpart) follow the same rule, count from
  the window's start and take the first of equal values in every
  evaluator, with or without Bottleneck.
- CSV files: a date column holds dates (`datetime.date` objects, or Arrow
  dates), as with `read_csv(engine="pyarrow")`; eager's default leaves text. A row
  with too few values is filled with missing ones, and one with too many raises
  `ParserError`, as in eager (a compressed or remote file, which Arrow reads, raises
  for both). A first row longer than the header raises; eager makes an index of
  the first column. A column's type is planned from the first block, so
  `LazyDataFrame.schema` can differ from the result until a query has read the
  rest, and `head` gives the types of the rows it read.
- Date columns of files hold `None` for a missing date everywhere, also in the rows
  that an outer join did not match and in running extremes (eager: `NaN`), and the maximum of nothing but
  missing dates is `None` in an object column (eager: `NaN`, `float64`). The dates are
  Arrow dates until the result is made.
- Decimal columns of Parquet files follow the same rule where the engine holds them as
  Arrow decimals (comparisons, casts to floats, smallest and largest, keys, sums,
  differences and products; see OPTIMIZER.md): a missing one is `None` in the result,
  also where eager computes `NaN`, as in `price * (1 - discount)`.
- A mean of such a column is the float nearest to the exact sum, divided by the count,
  in a `float64` column. Eager does the same for a whole column; for groups it adds the
  values as floats, which differs in the last places (442.14374999999995 for
  442.14375), and gives an object column.
- A sum of such a column that has more than 28 digits keeps them all. Python rounds a
  `Decimal` to 28 digits at each addition.
- `sink_parquet` writes a decimal column in the type of the file it was read from
  (`decimal128(15, 2)`), and `Decimal` objects that a query computed in the type of
  their first rows; if later rows have more digits the file is written once more with
  38 digits. Eager's `to_parquet` has all values and takes the fewest digits that hold
  them. Both read back as the same objects.
- A function of a whole-column aggregate or of a literal is that of a column of one row:
  `col("a").max().fill_null(0)`, `(col("a").max() > 1).sum()` (1 or 0, not the number of
  rows). Eager has a scalar there, without such methods.
- In a group or a window such a value is there in every row, as a column would be:
  `lit(1).sum().over("k")` is the number of rows of the group, and so is it in
  `group_by("k").agg(...)`. `.over()` without keys is one group of all rows, as is
  `frame.agg(lit(1).sum())`. The maximum in `col("x").max().sum().over("k")` is that of
  the whole column.
- `.dt` works on a column of `datetime.date` objects, from a file or in memory (eager
  raises `AttributeError`): each function gives what it gives for the timestamp at
  midnight, and `dt.date` the dates. For a missing date numbers are `NaN` (`float64`)
  and flags such as `is_month_end` False, as for NumPy timestamps. A column with any
  other object still raises. A missing `dt.time` is `None` for a file, else `NaT`.
- A constant `None` beside other values in `when` is missing in their type: integers
  and booleans become a masked column (`Int64`, `boolean`), times get `NaT`. A
  constant condition holds for every row or for none.
- `frame.agg(...)` gives what the same aggregate gives in `select`. Without a value it is
  missing in the planned type, not `float64`; `quantile` works on boolean columns
  (eager raises), and `n_unique` of an Arrow column does not count `NaN`.
- `coalesce` of integers with fractions gives floats, as `when` does, and so does
  `fill_null` of a nullable integer column with a column of fractions (eager raises).
- The `default` of `lag` / `lead` is for rows without a row before or after them. A
  missing value of that row stays missing, and integers stay integers.
- Times in different zones, in `concat` or as the values of `when`, are the same moments
  in the zone of the first column (eager makes a column of objects). In `when`, times in
  different units have the finest unit, whatever the order; a constant counts only if it
  has a fraction of the columns' unit.
- Functions of the local time (`dt.hour`, `dt.floor`, ...) of an Arrow column with a
  zone give what they give for a NumPy column. Eager runs Arrow's functions, which know
  no clock changes after 2037, leave out the seconds of offsets before about 1900, and
  raise for a zone like `+05:30`, or for `days_in_month` if the month begins at a time
  that the clock skipped.
- The experimental option `future.distinguish_nan_and_na` is not followed: `NaN` in a
  masked or Arrow column of floats counts as missing in aggregates, `is_null` and
  ranks, as it does without the option. Eager with the option gives `NaN` for a group
  and `NA` for the whole column. (`collect(use_physical_planner=False)` runs eager's
  functions and follows it.)
- `shift`, `diff` and `pct_change` work with `over()`: in each group what they give for
  its rows alone.
- An outer join puts missing times last, as it does with other missing keys (eager puts
  them first).
- Joins match booleans and times whatever holds them: NumPy, masked or Arrow, in any
  unit. `pd.merge` refuses a NumPy time beside an Arrow one, and `isin` finds none equal.
- `isin` finds `-0.0` for `0` on every storage, as `==` does (eager: not in an Arrow
  column).
- `~`, `&` and `|` work on string tests of an object column with missing rows. A missing
  test is false, or missing beside a nullable column (eager raises for `~`).
- A wrong argument (a window of 2.5 rows, an unknown `how`, a column that is not there)
  raises when the query is written, not at `collect()`. Wrong types of operands, such as
  a number added to text, still raise at `collect()`, with eager's message.
- A CSV or Parquet file with one column name twice is refused (`read_csv` names the
  second `a.1`).
- `collect(preserve_index=True)` after a join gives the row labels of the left frame
  (`pd.merge` numbers the rows anew).
- A constant time in a zone compared with a column of times in none raises for `==` too
  when the rows come from a Parquet file (eager, and a frame: no row is equal).
- `var` and `std` of a group with `inf` are missing in a large table. In a small one
  eager's function runs, which gives `inf` for some orders of the rows.
