# Record: eager pandas gaps found by comparing the lazy engine with eager

**For:** a fresh agent or the maintainer. Read `README.md` first. **Target
projects:** `pandas-dev/pandas` (P1 to P47) and `apache/arrow` (A21, A22; A23 has its own file).

This is a **record, not a set of filed issues**. Nothing here has been posted
anywhere from this record (P2 and P3 are covered by the maintainer's own
pandas PR #71106, opened separately).

**Last checked 2026-12-21** (trackers, duplicates and the release re-run
below). Each item needs the README gates (latest release, `main`, a proper
duplicate search, human approval) before anything is filed.

## Where these came from

The evaluators-agree rounds (commits `ed6f973822`, `1f920cd98c`) ran about
3,000 calls through the default evaluator, the physical engine and eager
pandas, on NumPy, masked and Arrow storage
(`pandas/tests/lazy/test_evaluators_agree.py`). Most differences were bugs in
the lazy engine. The ones below are places where **eager pandas itself** is
inconsistent between storages or between `Series` and `groupby`, so matching
it meant copying a gap.

Rule for the engine (maintainer, 2026-12-20): eager pandas is a reference, not
ground truth. A difference from eager is reported, not automatically "fixed" in
the engine.

## Reproducer

`lazy_dev/benchmarks/pandas_eager_gaps_repro.py` (plain pandas and pyarrow, no
`pandas.lazy`). Output below is from this branch's build, pandas
`3.2.0.dev0+1552.gda921bd` (upstream `main` as of 2026-12-18; the branch adds
`pandas/lazy` and does not change the code paths involved), pyarrow 26.0.1,
NumPy 2.5.3.

## pandas items

| Id | Gap | Kind | Priority | Tracker (first pass, 2026-12-20) |
|---|---|---|---|---|
| P2 | `cumsum` / `cumprod` / `cummin` / `cummax` raise on `bool[pyarrow]`; NumPy `bool` and masked `boolean` work | missing implementation | — | **covered by OUR open PR #71106** "BUG: treat ArrowDtype boolean as numeric" (cumsum / cumprod as int64, cummin / cummax as bool). Do not file |
| P3 | `Series.std()` / `Series.median()` raise on `bool[pyarrow]`; `groupby.std()` / `groupby.median()` of the same column work, and so does masked `boolean` | Series vs groupby | — | **covered by OUR open PR #71106** (median / std / var / sem / skew / kurt reduce booleans as int64). Do not file |
| P1 | `boolean & bool[pyarrow]` with a missing value raises `TypeError: boolean value of NA is ambiguous`; `bool[pyarrow] & boolean` works | operand order | **1** | related: #70685 (open, `all`/`any(skipna=False)` on `bool[pyarrow]`), #61713 (closed). Neither covers the binary operator; second search (2026-12-21) found nothing else |
| P4 | `groupby.any()` of `duration[pyarrow]` returns NumPy `bool`, every other Arrow column returns `bool[pyarrow]`; `groupby.any()` of a `string` column works while `Series.any()` raises | result dtype, Series vs groupby | 2 | none specific; fits OUR umbrella issue #66626 "NumPy/object fallbacks in Arrow-backed arrays" (open) |
| P9 | `isin` returns `boolean` for a masked column and NumPy `bool` for an Arrow column | result dtype | 3 | #52474 (closed) is about strictness, not the dtype. Related open: #72356 (`bool[pyarrow]` isin matches truthy values), #53322 (Arrow isin vs `pc.is_in`) |
| P8 | `clip(2.5, 7.5)` of an integer column: NumPy gives float64, `Int64` and `int64[pyarrow]` raise `TypeError: Invalid value` | storage inconsistency | 3 | likely intended (#39584, no silent upcast); related open #72504 (where/mask still upcast); ask before filing. **In the 3.1.2 release `int64[pyarrow]` silently truncates to `[2, 5, 7]`** (main raises) |
| P6 | `fillna` with a value of another type: NumPy and `str` columns silently become object, `Float64` raises `TypeError`, `double[pyarrow]` raises `ArrowInvalid`. `string.fillna(1)` also becomes object although the dtype is NA-backed | storage inconsistency | 3 | related #39584 (closed), #72504 (open, where/mask); none open for `fillna` |
| P5 | `diff` of int8 / int16 is float32, of int32 / int64 / uint8 / uint16 float64, of bool object | result dtype | — | **known: #45562 (open).** Do not file; add the unsigned case as a comment if it is not there |
| P7 | An object column holding only strings comes back as `str` when it is a group key (`reset_index`) or the result of `groupby.min()`; `drop_duplicates` keeps object | value-dependent inference | 4 | none found; probably a consequence of string inference on `Index`. Ask before filing |
| P10 | `Int64 + "z"` and `int64 + "z"` raise NumPy's `UFuncTypeError` (a `TypeError` subclass with a ufunc-loop message); `int64[pyarrow] + "z"` raises a pandas `TypeError` naming the dtype | error message | 4 | searched 2026-12-26, none found |
| P11 | `Series.rolling(...)` statistics of a masked or Arrow column come back as NumPy `float64` with `NaN`, dropping the storage (`Int64` / `double[pyarrow]` in, `float64` out) | result dtype | — | **duplicate: #61144** (open, "rolling sum with pyarrow types results in float64"). Add the masked case there at most |
| P12 | `groupby.quantile` result dtype depends on storage and differs from `Series.quantile`: with `interpolation="lower"` a grouped NumPy `uint8` / `int16` column gives `int64` and a grouped NumPy `float32` gives `float64` (the whole-column call keeps the dtype); with "linear" a grouped `Float32` / `float[pyarrow]` stays float32 while NumPy gives `float64` | result dtype | 3 | searched 2026-12-21, none found |
| P13 | `quantile` of booleans: a NumPy `bool` column raises `TypeError` grouped and whole; `Series.quantile` of `boolean` / `bool[pyarrow]` raises, while the grouped call on the same columns answers (0 / 1) | missing implementation | 4 | searched 2026-12-21, none found. OUR PR #71106 makes `bool[pyarrow]` Series.quantile raise `TypeError` (as NumPy bool) instead of leaking `ArrowNotImplementedError`; the grouped call still answers |
| P14 | `groupby.sum` / `mean` (and `Series.sum`) of float32 accumulate in float32: against the exactly rounded result, 18 of 50 group sums and 26 of 50 group means of a 200K-row column were off in the last bits. Accumulating in float64 and rounding once costs nothing in the Cython kernels | precision | 4 | searched 2026-12-21, none found; NumPy's pairwise float32 sum has the same character, so this may be judged intended |
| P15 | Regex on `str` / `string[pyarrow]`: a pattern with `$` goes to the Python loop for the WHOLE column when any value contains a newline (`_needs_python_regex`), but RE2 and Python only differ on a value that ENDS in a newline | performance (results unchanged) | **2** | belongs under #63683 (open, "differences in regex operations because of engine"); no issue on the newline check itself |
| P16 | Same check, by column instead of by row: for `$` and for `\w` / `\d` / `\b` the difference depends on the row (ends in a newline / not ASCII), yet one such value sends every row through Python | performance (results unchanged) | 3 | under #63683; #70773 added the non-ASCII fallback, #70991 (closed) the `\s` one |
| P17 | `str.replace` of a pattern `^<head>.*$` runs RE2's capture search over the whole tail; capturing over the head only (Polars `MatchesToEnd`) gives the same result 2.6x faster | performance (results unchanged) | 3 | better in Arrow (A23); searched 2026-12-21, none found |
| P18 | Regex results depend on the string dtype: `ArrowDtype` strings get RE2 semantics (no check), `str` / `string[pyarrow]` get Python's; RE2-only failures raise `ArrowInvalid` on `ArrowDtype` only (`str.count("a(?=b)")`) | storage inconsistency | 3 | **under #63683** (open), which already discusses Python vs RE2 by dtype; comment there, do not file |
| P19 | (speculative) `\s`, `\d`, `\w` could stay on RE2 as Unicode classes (`\p{Nd}`, ...) instead of falling back to Python | performance | 4 | unverified: the classes must equal Python's exactly. #70991 (closed) chose Python for `\s` because RE2's `\s` misses `\v` and `\x1c`-`\x1f` |
| P20 | Result types follow the data: a left join's right-side NumPy `int64` column stays `int64` when every row matched and becomes `float64` when one did not (`bool` stays `bool` or becomes object); `concat` of two integer categoricals with different categories is `int64`, or `float64` when one holds a missing value | value-dependent inference | 4 | long-standing design (#15332 "type conversions on merges", closed); record only |
| P21 | Error class of an unsupported aggregate: grouped `std` of an object column of strings raises `ValueError: could not convert string to float`, `Series.std` of it `TypeError`, grouped `std` of `str` `TypeError` | error class | 4 | fits #59580 (open, "consistent error messages for unsupported reduction operations") |
| P22 | `diff` of 64-bit integers wraps: `Series([2**63 - 1, -2**63]).diff()` is `[NaN, 1.0]`, and a uint64 column that goes down (`[5, 2]`) gives `1.8e19` instead of `-3.0` (uint8 `[5, 2]` gives `253.0`). The subtraction is done in the input's integer type before the cast to float | wrong values | 2 | #68100, a pull request for unsigned types, was closed without a merge; `main` still wraps (2026-12-26) (found 2026-12-21 by the lazy engine's capture tests) |
| P23 | A NumPy column of the other byte order (`>i8` on x86) breaks `DataFrame.take`, so `df[mask]`, `df.loc[mask]` and `df.take` raise `ValueError: Big-endian buffer not supported on little-endian compiler`; `Series` boolean indexing works | missing implementation | 3 | none found 2026-12-26; #69470 (merged) deprecates such columns at construction, so probably not worth a report |
| P24 | `fillna` of `timestamp[s][pyarrow]` with `Timestamp("2021-01-01 00:00:00.5")` silently drops the half second; the NumPy `datetime64[s]` column widens to `datetime64[us]` and keeps it (same for durations) | silent truncation, storage inconsistency | 3 | searched 2026-12-26, none found |
| P25 | `groupby` of a `double[pyarrow]` key makes two groups of `0.0` and `-0.0` (Arrow hashes the bits), while `drop_duplicates` of the same column, and `groupby` of NumPy and `Float64` keys, make one; `nunique` and multi-column `drop_duplicates` count two values too, and `sort_values` on two keys of such a frame raises `Categorical categories must be unique` | wrong group count, inconsistency | 2 | searched 2026-12-26, none found |
| P28 | `%` of an `int64[pyarrow]` / `double[pyarrow]` Series raises `NotImplementedError: mod not implemented`; `//` by zero raises `ArrowInvalid` where NumPy and masked give a value | missing operation | 2 | #56693, #58723 found closed; still raises on this branch; **#72998 (open), a pull request by others, adds `%` with pyarrow 26** |
| P29 | `df.groupby(k).resample(f).sum()` raises `TypeError: Setting a MultiIndex dtype ...` when the index holds Arrow timestamps; `df.resample(f)` works | bug | 2 | searched 2026-12-26, none found |
| P30 | `resample` and a single `pd.Grouper(freq=...)` give an index without `freq` when any time is missing, although the bins are regular and the rows of missing times are left out | inconsistency | 1 | searched 2026-12-26, none found |
| P31 | `DataFrame.corr` goes over the rows once for each pair of columns; without missing values one matrix product gives it (16 columns, 300K rows: 162 and 30 ms, equal to 2e-16) | speed | 1 | searched 2026-12-26, none found |
| P32 | Text to dates and numbers reads one value at a time on one core, although the text is Arrow's and Arrow has casts for both (2M rows, four cores: `to_datetime` of ISO dates 309 and 15 ms, `astype(float)` 170 and 13 ms, `astype(int)` 162 and 6.5 ms) | speed | 1 | searched 2026-12-26, none found |
| P33 | A period column to text, and `dt.strftime`, format every row, although days and months repeat (2M rows, periods of a month to text: 278 ms) | speed | 1 | searched 2026-12-26, none found |
| P34 | `timedelta % timedelta` (and `divmod`) is rounded where any value of the column is missing, because the quotient becomes a float: `Series([Timedelta(-8395459644501640337, "ns"), NaT]) % Timedelta(seconds=1)` gives ...498359151 ns, without the `NaT` ...498359663 ns | wrong value | 1 | searched 2026-12-26, none found; the example no longer rounds on pandas 3.1.2 |
| P35 | A `NaT` scalar broadcast into a column is nanoseconds whatever the unit: `DataFrame({"r": np.datetime64("NaT", "s")}, index=range(2))` is `datetime64[ns]`, while `np.datetime64("2020-01-01", "s")` gives `datetime64[s]`; so `Series(['NaT','NaT'], dtype='M8[s]').quantile(.5)` assigned back changes the unit | type | 1 | searched 2026-12-26, none found (found 2026-12-22 by the capture thread) |
| P36 | `Series.str.split(sep).str[i]` (and `.str.get`) gives an object column, or float64 if every value is missing, where `str.split(sep, expand=True)[i]` and every other text method of a `str` column give `str`: `pd.Series(["a-b", None]).str.split("-").str[0].dtype` | inconsistent type | 1 | #61431 (open) is about the same call raising on Arrow text |
| P37 | `groupby(level=[...])` with several levels reads a level by its position with `get_level_values(i)`, which takes `i` for a name if a level has that name: `df.set_index(["k", "g"]).rename_axis([1, "b"]).groupby(level=["b", 0]).sum()` gives the values of `k` for both | wrong value | 1 | searched 2026-12-26, none found (found 2026-12-22 by the capture thread) |
| P38 | `df.groupby(k).resample(freq, on="t")` takes the labels of the rows for their positions: with an index of other integers it raises `IndexError: indices are out-of-bounds` or gives the bins of other rows (a repeated label counts one row several times), and with text labels it raises `ValueError` | wrong value | 1 | searched 2026-12-26, none found (found 2026-12-23 by the capture thread) |
| P39 | `groupby(k).sum(numeric_only=True)` and `df.sum(numeric_only=True)` leave out a `bool[pyarrow]` column and keep `bool` and `boolean` ones | inconsistency | 1 | searched 2026-12-26, none found |
| P40 | `ArrowExtensionArray` of integers with a missing value, cast to a masked integer, can round values above 2**53: `pd.Series([2**53, 2**53 + 1, None], dtype="int64[pyarrow]").astype("Int64")` gives `2**53` twice (also `convert_dtypes(dtype_backend="numpy_nullable")`). `_coerce_to_data_and_mask` goes through float64 and compares only the largest value with the original | wrong value | 1 | searched 2026-12-26, none found (found 2026-12-25 by random queries) |
| P41 | A `dictionary[pyarrow]` column with a missing value cannot be sorted together with other columns or made categorical: `pd.DataFrame({"a": pd.array(["x", None], dtype=pd.ArrowDtype(pa.dictionary(pa.int8(), pa.string()))), "b": [1, 2]}).sort_values(["a", "b"])` raises `ArrowInvalid: Needed to copy 1 chunks`. `Categorical.__init__` calls `arr.indices.to_numpy()`, which has no way to give a missing code | error | 1 | searched 2026-12-26, none found (found 2026-12-25 by random queries) |
| P42 | A `datetime64` column with a missing value minus a `duration[pyarrow]` column fails: `pd.Series([pd.Timestamp("2020-01-31"), pd.NaT]) - pd.Series([pd.Timedelta("1D")] * 2, dtype="duration[us][pyarrow]")` raises `ArrowInvalid: overflow`. NaT goes to Arrow as the smallest integer and not as null. With the times as `timestamp[us][pyarrow]` it works | error | 1 | searched 2026-12-26, none found (found 2026-12-25 by random SQL queries) |
| P43 | `merge_asof` with an Arrow text `by` key fails if one side is `string` and the other `large_string` (`MergeError: incompatible merge keys`), and on a key column that has no chunks (`ArrowInvalid: cannot construct ChunkedArray from empty vector`) | error | 1 | searched 2026-12-26, none found (found 2026-12-25 by random SQL queries) |
| P44 | `r = df.resample(f, on="t"); df["w"] = 1; r["w"].sum()` gives the old values if the times were in no order, and the new ones if they were sorted (`Grouper(freq=f)` too) | inconsistency | 1 | searched 2026-12-26, none found |
| P45 | `dt` functions of a `timestamp[us, tz=...][pyarrow]` column follow Arrow's zone database: no clock changes after 2037 (`dt.hour` of 2089-07-01 12:00 UTC in London is 12, a NumPy column gives 13), and the seconds of offsets before about 1900 are left out | wrong value (from Arrow) | 1 | searched 2026-12-26, none found |
| P46 | `groupby(...).resample(...)` fails on an index of `timestamp[pyarrow]`: `df.set_index("t").groupby("k").resample("D")["v"].sum()` raises `TypeError: Setting a MultiIndex dtype to anything other than object is not supported`, also for one group. Without `groupby` it works. `_wrap_result` casts the index of the result, which has two levels | error | 1 | searched 2026-12-26, none found (found 2026-12-26 by random programs) |
| P47 | `merge` on categoricals of numbers with different categories: `how="outer"` raises `AssertionError: Something has gone wrong, please report a bug` when a row of the right side has no match, and integer categories with a missing value beside float ones raise `ValueError: Cannot convert float NaN to integer` | error | 1 | **#72013 (open), a pull request by others, covers the outer merge** (found 2026-12-26 by random plans) |
| P48 | `isin` of a `timestamp[pyarrow]` column drops the nanoseconds of a `Timestamp`: `pd.Series(pd.to_datetime([1008, 1000])).astype("timestamp[ns][pyarrow]").isin([pd.Timestamp(1008)])` gives `[False, True]`; the NumPy column and `==` give `[True, False]`. (`pa.array([Timestamp])` infers microseconds.) | wrong value | 2 | searched 2026-12-26, none found (found December 26, 2026, pyarrow 26.0.1) |
| P49 | `merge_asof(..., by=text)` of two frames without rows raises `ArrowInvalid: cannot construct ChunkedArray from empty vector and omitted type` when neither text column has a chunk (after a filter, say) | bug | 1 | **known: #72160 (open)**, the same line in `_factorize_keys`, reported for `merge` on two keys. Do not file |
| P50 | `groupby(...).sum()` and `mean()` of floats give other last digits once the rows are sorted by the key: sorted groups go to `np.add.reduceat` (`_reduceat_aggregate`, #65103, merged 2026-05-19), which leaves out the compensated sum of the Cython kernels. 300,000 values of one decimal in 5,000 groups, against `math.fsum`: 62 sums are not exact in any order, 2,523 when sorted (mean: 61 and 2,472). The two differ by at most 5e-16 of the value, but a comparison with a threshold can change, as in a public notebook. Without the shortcut 5M rows take 80 ms, not 45 | precision, depends on the order | 3 | searched 2026-12-26 (four searches), none found |
| P51 | `pd.Series(a, dtype="str")` of a NumPy `<U` array (as `np.select`, `np.where` and `np.char` give) makes a Python string for each value: 2M rows take 190 to 250 ms. Read as code points and stored as Arrow text at once they take 20 (`pandas/lazy/backends/text_reading.py`, `text_of_array`) | speed | 3 | not searched |
| P52 | `groupby(k).var()` and `std()` of a group with `inf` depend on the order of its rows: `NaN` for `[inf, 0, 1]`, as `Series.var()` gives, and `inf` for `[0, 1, inf]` and `[0, inf, 1]` (the running update of `group_var`). New on `main`: pandas 3.1.2 gives `NaN` in every order. It came with `moments_add_value` (`algos.pxd`, #66302, merged 2026-10-18 for 3.2): the first `inf` adds `inf * inf * (n - 1)`, which is `NaN` only as the first value | order of rows | 2 | searched 2026-12-28, none found |
| P53 | `isin` of a `double[pyarrow]` column tells `-0.0` from `0.0`: `Series([0.0, -0.0]).isin([0.0])` is `[True, False]`, while `== 0.0` and `isin` on NumPy and `Float64` find both (Arrow's `is_in` hashes the bits, `equal` compares) | wrong values | 2 | searched 2026-12-28: arrow #46183 (open) comes from this; a fix of `is_in`, arrow #54915, was closed on 2026-11-27 without a merge. #55948 and #56272 (both open) are about skipped row groups of Parquet files |
| P54 | `merge(how="outer")` on a `datetime64` or `timedelta64` key puts `NaT` first. `NaN`, `None`, `Int64`'s `NA` and a missing `timestamp[pyarrow]` go last. The same in 3.1.2 | order of rows | 3 | searched 2026-12-29, none found |
| P55 | `merge` of a NumPy `bool` key with a `bool[pyarrow]` key that has a missing value raises `ArrowInvalid: Could not convert 1 with type int`. It works without missing values, with the two sides swapped, and with `boolean`. The same in 3.1.2 | error | 3 | searched 2026-12-29, none found |
| P56 | Comparing a `timestamp[ns][pyarrow]` or `duration[ns][pyarrow]` column with a `Timestamp` or `Timedelta` beyond the range of ns: `ser < pd.Timestamp("3000-01-01")` is `[False]` for 2020 with NumPy 2.4 (NumPy wraps), and raises `OverflowError` with 2.5 and 2.6. The NumPy column gives `[True]`. With `datetime(3000, 1, 1)` it raises `TypeError`. 3.1.2 and `main` | wrong value or error | 2 | searched 2026-12-29, none found |
| P57 | `isin` of a NumPy `datetime64[ns]` or `timedelta64[ns]` column with a value beyond the range of ns raises `OutOfBoundsDatetime` or `OutOfBoundsTimedelta`; `==` gives `False`. `duration[ns][pyarrow]` raises too, `timestamp[ns][pyarrow]` does not. 3.1.2 and `main` | error | 3 | searched 2026-12-29, none found |
| P58 | `int64[pyarrow]` with a value above 2**53: `* 0.5`, `+ 0.5` and `/ 2.0` raise `ArrowInvalid: Integer value ... not in range`; `/ 2`, `> 0.5` and `Int64` work (rounded). 3.1.2 and `main` | error | 2 | searched 2026-12-29: #56645 (closed) was the division by a whole number; #72568 (open) is `describe` with the same error |
| P59 | `isin` of 32-bit floats compares in another width than `==`: `pd.Series([0.1], dtype=d).isin([0.1])` is `False` for `Float32` and `float32`, where `== 0.1` is `True`; for `float32[pyarrow]` it is the other way round. 3.1.2 and `main` | wrong value | 3 | searched 2026-12-29, none found |
| P60 | `str.repeat` and `str.replace` of a categorical of `str` give `str`; `str.upper`, `str.strip` and `str.slice` give object. 3.1.2 and `main` | result dtype | 3 | searched 2026-12-29, none found |
| P61 | `pd.Series([0, 2, 3]).floordiv(pd.Series([0, 0, 2]))` is `[0, 0, 1]`; `//` gives `[NaN, inf, 1.0]`, and so do `DataFrame.floordiv` and a scalar. The same for `mod`, `rfloordiv`, `rmod`, with a list, an array or `fill_value`, for NumPy integers only (floats and `truediv` are right, `Int64` gives 0 both ways). `Series._binop` applies the operator to the bare arrays and so misses the filling of zeros. 1.5.3, 2.2.3, 3.1.2 and `main` | wrong value | 2 | searched 2027-01-02, none found |

### Output

```
## P1 boolean & bool[pyarrow] with NA: one order raises
  boolean & bool[pyarrow]: RAISES TypeError: boolean value of NA is ambiguous
  bool[pyarrow] & boolean: [True, <NA>, False] dtype=bool[pyarrow]

## P2 cumulative functions on bool[pyarrow]
  bool.cumsum: [1, 1, 2] dtype=int64
  boolean.cumsum: [1, 1, 2] dtype=Int64
  boolean.cummin: [True, False, False] dtype=boolean
  bool[pyarrow].cumsum: RAISES TypeError: dtype 'bool[pyarrow]' does not support operation 'cumsum'
  bool[pyarrow].cummin: RAISES TypeError: dtype 'bool[pyarrow]' does not support operation 'cummin'

## P3 std / median of bool[pyarrow]: Series raises, groupby works
  Series.std(): RAISES TypeError: dtype 'bool[pyarrow]' does not support operation 'std' with pyarrow version 26.0.1 ...
  Series.median(): RAISES TypeError: dtype 'bool[pyarrow]' does not support operation 'median' ...
  groupby.std(): [0.7071067811865476, 0.0] dtype=double[pyarrow]
  groupby.median(): [0.5, 1.0] dtype=double[pyarrow]
  boolean Series.std(): 0.5
  boolean Series.median(): 1.0

## P4 groupby.any result dtype by column type
  int64[pyarrow] groupby.any: [True, True] dtype=bool[pyarrow]
  bool[pyarrow] groupby.any: [True, True] dtype=bool[pyarrow]
  duration[us][pyarrow] groupby.any: [True, True] dtype=bool
  string (NA) groupby.any: [True, True] dtype=bool
  string (NA) Series.any: RAISES TypeError: dtype 'string' does not support operation 'any'

## P5 Series.diff result dtype by integer width
  int8: float32   int16: float32   int32: float64   int64: float64
  uint8: float64  uint16: float64  bool: object

## P6 fillna with a value of another type
  float64.fillna('z'): [1.0, 'z'] dtype=object
  Float64.fillna('z'): RAISES TypeError: Invalid value 'z' for dtype 'Float64'
  double[pyarrow].fillna('z'): RAISES ArrowInvalid: Could not convert 'z' with type str: tried to convert to double
  str.fillna(1): ['a', 1] dtype=object
  string.fillna(1): ['a', 1] dtype=object

## P7 an object column of strings becomes str as a group key
  groupby(k).sum().reset_index().k: ['a', 'b'] dtype=str
  groupby(v).k.min(): ['a', 'b', 'a'] dtype=str
  drop_duplicates('k').k: ['a', 'b'] dtype=object

## P8 clip an integer column to fractional bounds
  int64: [2.5, 5.0, 7.5] dtype=float64
  Int64: RAISES TypeError: Invalid value '2.5' for dtype 'Int64'
  int64[pyarrow]: RAISES TypeError: Invalid value '2.5' for dtype 'int64[pyarrow]'

## P9 isin result dtype
  float64: [True, False] dtype=bool
  Int64: [True, False] dtype=boolean
  int64[pyarrow]: [True, False] dtype=bool
  string: [True, False] dtype=bool
```

### Re-run on the releases, 2026-12-21

pandas 3.1.2, pyarrow 27.0.0 (released that day), NumPy 2.5.5, plain venv,
same script. Every item above reproduces, with these differences from the
`main` output:

- **P8:** `int64[pyarrow].clip(2.5, 7.5)` gives `[2, 5, 7]` (`int64[pyarrow]`)
  in 3.1.2: the bounds are truncated silently. `main` raises `TypeError`, so
  this is fixed for the next release (the fixing PR was not identified).
- **P9:** `int64[pyarrow].isin([...])` raises `ArrowTypeError: Expected bytes,
  got a 'int' object` in 3.1.2; fixed on `main` by #70300.
- P2, P3, P4: same behaviour, the error messages are worded differently.
- A21 and A22 are unchanged on pyarrow 27.0.0.

P20 and P21 output (3.1.2):

```
left join w: int64 c: bool        # every row matched
left join w: float64 c: object    # one row did not
concat cats no NA: int64 with NA: float64
grouped std object str: ValueError could not convert string to float: 'a'
Series std object str: TypeError Could not convert 'a' to numeric
grouped std str: TypeError dtype 'str' does not support operation 'std'
```

### Notes per item

- **P2, P3** are the cleanest, and OUR PR #71106 now does exactly this. Both are a missing branch for booleans in
  `ArrowExtensionArray` (`_accumulate`, `_reduce_pyarrow`): the masked array
  and the groupby path already define the answer (count booleans as 0 / 1),
  so a fix has a reference to test against. They could be one PR.
- **P1**: the failing order goes through `BooleanArray._logical_method`, which
  does not recognise an Arrow operand and falls into a scalar path. Returning
  `NotImplemented` for an `ArrowExtensionArray` operand would defer to the
  reflected method, which works.
- **P4**: the duration case is one more instance of #66626. Worth a comment
  there with the repro rather than a new issue.
- **P6, P8** are API questions more than bugs: pandas has moved to "no silent
  upcast" for setitem-like operations (#39584) but `fillna` and `clip` on
  NumPy columns still upcast. Raise as a question, not as a bug report.

## P15-P19 regex on Arrow-backed strings

Found 2026-12-21 while making the lazy engine answer regexes as eager does
(`pandas/lazy/backends/arrow/regex_compat.py`). How eager works today, on
this branch's pandas (3.2 dev):

- `object` / `string[python]`: `ObjectStringArrayMixin`, Python `re` in a
  Python loop. Python semantics.
- `str` / `string[pyarrow]` (`ArrowStringArray`): Arrow's RE2 kernels after
  `ArrowStringArrayMixin._needs_python_regex`, which sends the whole column
  to the Python loop for lookarounds, backreferences, `\u` / `\N{}`
  escapes and `\s` / `\S` always; for `\w` / `\d` / `\b` when any value
  is non-ASCII; for `$` when any value contains a newline. `\Z` is
  rewritten to `\z`. Flags, `case=False`, compiled patterns, callables and
  `\g<...>` go to Python too. Python semantics.
- `ArrowDtype` strings (`ArrowExtensionArray`): RE2 directly; only flags,
  `case=False`, compiled patterns, callables and `\g<` fall back. RE2
  semantics.

P15: Python's `$` (no MULTILINE) matches at the end or just before a final
newline; RE2's only at the end. A newline elsewhere in the value changes
nothing in either (`.` matches no newline in both, `^` only at the start),
so the check could be `pc.ends_with(arr, "\n")` in place of
`pc.match_substring(arr, "\n")`. One line, same results. ClickBench's 2M
referers hold 35 values with a newline, so every `$` pattern on them runs
in Python today.

P16: run RE2 on every row, then redo in Python only the rows the check
selects (finding them costs ~10 ms for 2M URLs on four threads: the last
byte of each value read through the offsets) (non-ASCII for `\w` / `\d` / `\b`, ending in a newline for `$`),
merged with `pc.replace_with_mask`. The lazy engine does this now
(`answer_in_python`); 1,070 test cases agree with eager on four storages.

P17: see [A23-arrow-regex-replace-cost.md](A23-arrow-regex-replace-cost.md).

P18: the same pattern on the same values answers differently by dtype, for
example `pd.Series(["ab\n"], dtype="str").str.contains("b$")` is True and
with `ArrowDtype(pa.large_string())` False. Making `ArrowExtensionArray`
use the same check would change results for `ArrowDtype` users.

Measurements of eager for P15-P17 are not taken yet.

## Arrow items

| Id | Gap | Kind | Priority | Tracker (first pass) |
|---|---|---|---|---|
| A21 | A grouped aggregate given the options object of another function returns **all nulls, silently**: `Table.group_by(...).aggregate([("f", "stddev", pc.ScalarAggregateOptions())])` gives `[None, None]`; so does `("f", "sum", pc.VarianceOptions(ddof=1))`. The scalar function validates (`pc.stddev(..., options=ScalarAggregateOptions())` raises `TypeError`) | silent wrong result | **1** | none found |
| A22 | `cumulative_sum` / `cumulative_min` / `cumulative_max` have no kernel for boolean, duration, timestamp or string input | missing kernels | 4 | #39233 "duration add missing kernels" (closed): check whether it covered the cumulative functions |

```
## P26 an inner `join(other, on=...)` names the index only when the left frame is empty

`df.head(0).join(other.set_index("k"), on="k", how="inner").index.name` is `"k"`,
and `None` as soon as `df` has a row. A later `sort_values("k")` then raises
"'k' is both an index level and a column label" on the empty input only.
`reshape/merge.py` takes the right labels when the left frame has no rows.

## P27 `GroupBy.value_counts` orders equal counts by an unstable sort

`_value_counts` sorts the counts with `kind="stable"`, then calls
`sort_index(level=..., sort_remaining=False)` with the default kind, which is
not stable: equal counts come in order of appearance for some inputs and not
for others. `sort=False`, documented as order of appearance, is affected the same
way (nine pairs are enough). Passing `kind="stable"` there would keep the order.

## A21 pyarrow: a hash aggregate given another function's options
  stddev, VarianceOptions(ddof=1): [0.7071067811865476, 1.4142135623730951]
  stddev, ScalarAggregateOptions(): [None, None]
  stddev, CountOptions(): [None, None]
  sum, VarianceOptions(ddof=1): [None, None]
  scalar pc.stddev, ScalarAggregateOptions(): RAISES TypeError: Function 'stddev' expected a VarianceOptions parameter ...

## A22 pyarrow: cumulative kernels by type
  cumulative_sum: {'bool': 'no kernel', 'duration': 'no kernel', 'timestamp': 'no kernel', 'string': 'no kernel', 'int8': 'ok'}
```

**A21 is how the engine's own bug happened**: `backends/arrow/groupby.py`
passed `ScalarAggregateOptions()` to every aggregate, so grouped `std` and
`var` of every Arrow or masked column were null until `ed6f973822`. The
expected behaviour is the scalar function's: raise for an options object of
the wrong class. The check probably belongs where `TableGroupBy.aggregate`
(Python) or the hash-aggregate kernel `Init` (C++) resolves options.

## Code in the engine that may be worth offering to pandas

Not assessed in this round. Recorded so it is not lost; each needs a benchmark
against the current pandas implementation before it is a candidate.

- Whole-column `nunique` that skips missing values without building a hash
  table for sorted or dense integer input (`pandas/_libs/lazy_groupby.pyx`).
- First-appearance codes and parallel factorize for wide-span int64 keys
  (`factorize_part_i8`, `remap_part_i8`), related to hand-off **E**.
- `np.take(..., out=, mode="clip")`: the default `mode="raise"` buffers the
  output and serialises threads. pandas' own `take` paths could be checked for
  the same cost.

## Gates before filing any of this

- [x] Re-run the reproducer on the latest pandas and pyarrow releases
      (2026-12-21: pandas 3.1.2, pyarrow 27.0.0). `main`: pandas as of
      2026-12-18 (this branch); Arrow `main` not checked.
- [ ] Duplicate search per item with the README's method (a second keyword
      pass was done 2026-12-21 for every item; still not the full method).
- [ ] Human approval. Per `AGENTS.md`, an agent does not open or comment on
      `pandas-dev/pandas` issues or pull requests.

## Engine status for each item

The rules the engine follows where it does not mirror eager are in
[../EAGER_DIFFERENCES.md](../EAGER_DIFFERENCES.md).

| Id | What the lazy engine does today |
|---|---|
| P2 | Does **not** mirror: computes as the masked `boolean` column does (`int64[pyarrow]` sums and products, `bool[pyarrow]` extremes) |
| P3 | Does **not** mirror: the whole-column form computes too (`double[pyarrow]`) |
| P4 | Does **not** mirror: `bool[pyarrow]` for durations, grouped and whole column |
| P5 | Does **not** mirror: float64 for every integer width; a NumPy bool column gives masked `boolean` |
| P6 | Does **not** mirror: `TypeError` on every storage, whatever the data |
| P7 | Does **not** mirror: an object key stays object |
| P8 | Does **not** mirror: float64 in the column's storage on every storage |
| P9 | Does **not** mirror: the mask is stored as the column is (`bool[pyarrow]`, `boolean`) |
| P11 | Does **not** mirror: `Float64` / `double[pyarrow]`, missing for a short window |
| P12 | Does **not** mirror: element interpolations keep the column's dtype, the others give float64 in the column's storage |
| P13 | Does **not** mirror: booleans count as 0 / 1 on every storage, grouped or not |
| P14 | Does **not** mirror: adds in float64, rounds to float32 once |
| P15-P16 | The engine answers with Python's semantics on `str` / `string[pyarrow]`, by row (`backends/arrow/regex_compat.py`) |
| P17 | Done in the engine (`backends/arrow/regex_tail.py`) |
| P18 | Mirrors eager: RE2 on `ArrowDtype`, Python's semantics on `str` / `string[pyarrow]` |
| P20 | Does **not** mirror: always the type that can hold a missing row (see `../EAGER_DIFFERENCES.md`) |
| P21 | Default evaluator raises `ValueError` as eager; the physical engine raises `TypeError` |
| P22 | Does **not** mirror: the exact difference (integers subtracted exactly, float only where int64 overflows; uint64 in the direction that does not wrap) |
| P23 | Does **not** mirror: a lazy source reads such a column in native byte order, so every operation works (`plan._in_native_byte_order`) |
| P24 | NumPy columns widen as eager does; the Arrow column still truncates, as eager (see `../EAGER_DIFFERENCES.md`, "still copies") |
| P25 | Does **not** mirror: `0.0` and `-0.0` are one key to group_by, `over()`, `distinct()`, `n_unique`, sorts and joins on every storage (`backends/grouped.one_zero`) |
| P26 | Does **not** mirror (capture): the index keeps the left frame's name |
| P27 | Does **not** mirror (capture): equal counts come in order of appearance |
| P28 | Does **not** mirror: exact floor quotient and remainder of Arrow columns (`arrow/core._integer_floor_divmod`), missing where the divisor is zero, in both evaluators; **#72998 (open), a pull request by others, adds `%` with pyarrow 26** |
| P29 | Mirrors eager (capture): the call falls back and raises |
| P30 | Does **not** mirror (capture): the index has its `freq` |
| P31 | Capture uses the matrix product; missing values go to eager |
| P32 | Capture uses Arrow's casts where they are sure to give eager's values; other text goes to eager |
| P33 | Capture formats each different value once |
| P34 | Capture leaves `total_seconds` of nanoseconds to eager, which is exact, as a plan would take `%` |
| P35 | Does **not** mirror: the default evaluator broadcasts a datetime / timedelta scalar as an array of its own unit (`eval_plan._project`) |
| P36 | Does **not** mirror (capture): the parts are text |
| P37 | Does **not** mirror (capture): a level is found by name first and then by position |
| P40 | Does **not** mirror: masked integers are made from Arrow directly (`convert._masked_array`) |
| P42 | Does **not** mirror: a nullable number times a Timedelta is held as `timedelta64` with NaT (`array_eval._planned_timedelta`) |
| P43 | Does **not** mirror: Arrow text keys are made `large_string` in one chunk (`backends/asof.py`) |
| P45 | Does **not** mirror: local times come from pandas' table for every storage (`backends/zones.py`) |
| P47 | Does **not** mirror: both keys become float64 before the join (`planning/planner._numbers_of_categories`) |
| P48 | Does **not** mirror: values are looked up to the nanosecond in both evaluators (`arrow/core.arrow_isin`) |
| P49 | Does **not** mirror: such a column gets a chunk first (`backends/asof.py`) |
| P52 | Mirrors eager on small tables (its function runs there); large ones give `NaN` |
| P53 | Does **not** mirror: `isin` finds both zeros on every storage (`arrow/core.with_both_zeros`), and so do semi and anti joins |
| A21 | Fixed in the engine (`VarianceOptions(ddof=1)`) |
| A22 | Falls back to pandas for those types |
