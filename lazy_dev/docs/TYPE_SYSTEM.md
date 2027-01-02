# The type system of lazy pandas

What the lazy engine knows about a column's type, where that knowledge
comes from, what uses it, and the contract it serves: **a lazy query
returns the dtypes the same operations give in eager pandas**. Code:
`pandas/lazy/types.py` (`LazyDtype`, `Schema`),
`pandas/lazy/type_inference.py` (expressions),
`pandas/lazy/backends/convert.py` (`arrays_to_dataframe`, the output side).

## Why it is not just "the pandas dtype"

pandas has several dtypes for the same values, and they differ in how a
missing value behaves, not in what is stored:

- 64-bit integers: `int64`, `Int64`, `int64[pyarrow]`;
- strings: `str`, `string[pyarrow]`, `string[pyarrow]` as an `ArrowDtype`,
  `object` — the first three all store Arrow strings.

The engine works on bare arrays (NumPy arrays, Arrow arrays, in one
`ArrayDict`), so the array alone does not say which of these a column is.
Two questions have to be answered separately:

1. **Storage**: is the column a NumPy array or an Arrow array? This picks
   kernels (the planner's backend decisions, the fused and morsel paths).
2. **Missing-value semantics**: what does eager pandas do with a missing
   value of this column in a comparison, in arithmetic, in an aggregate,
   and what dtype does the result have?

`LazyDtype` carries both.

## `LazyDtype`

| field | meaning |
|---|---|
| `category` | `"numeric"`, `"string"`, `"datetime"`, `"boolean"`, `"object"` — coarse class used by rewrites and kernel choice |
| `numpy_dtype` | the NumPy dtype of the values, when there is one |
| `arrow_type` | the Arrow type, when the column is stored in Arrow; `storage_backend` is `"arrow"` exactly when this is set |
| `nullable` | whether a missing value is possible; advisory (see below) |
| `na_semantics` | `"nan"`, `"na"` or `"arrow"` |
| `object_in_eager` | a masked boolean here that eager pandas holds as objects (True, False, NaN); for capture, see EAGER_CAPTURE.md |
| `objects` | `"decimal"` or `"date"` where the plan knows what a column of Python objects holds (below) |

The last two are left out when two types are compared (`==`): no rewrite or kernel
depends on them. `Schema.same_as` does look at them.

`na_semantics` is the part the storage does not tell:

- `"nan"`: NumPy dtypes, `str`, `Categorical`. A comparison gives a NumPy
  `bool`; a missing value compares False (`!=`: True).
- `"na"`: masked `Int*` / `Float*` / `boolean`, and `string` (`pd.NA`).
  Kleene logic; results are masked.
- `"arrow"`: `ArrowDtype`. Kleene logic; results are `ArrowDtype`.

Left unset it is derived: a nullable NumPy int/bool is masked, a
`large_string` or a dictionary is `str` / `Categorical`, any other Arrow
type is `ArrowDtype`. `Float64` sets it explicitly, since a NumPy float is
nullable too.

### What each eager dtype becomes

Read from `Schema.from_dataframe`; the last column is
the dtype a query that passes the column through returns.

| eager dtype | category | numpy | arrow | nullable | na | returned as |
|---|---|---|---|---|---|---|
| `int64` | numeric | int64 | | no | nan | `int64` |
| `float64` | numeric | float64 | | yes | nan | `float64` |
| `bool` | boolean | bool | | no | nan | `bool` |
| `Int64` | numeric | int64 | | yes | na | `Int64` |
| `Float64` | numeric | float64 | | yes | na | `Float64` |
| `boolean` | boolean | bool | | yes | na | `boolean` |
| `str` | string | | large_string | yes | nan | `str` |
| `string[pyarrow]` | string | | large_string | yes | na | `string` |
| `object` | object | object | | no | nan | `object` |
| `category` (of strings) | string | | dictionary(int32, large_string) | yes | nan | `category` |
| `datetime64[us]` | datetime | datetime64[us] | | no | nan | `datetime64[us]` |
| `timedelta64[us]` | object | timedelta64[us] | | no | nan | `timedelta64[us]` |
| `int64[pyarrow]` | numeric | int64 | int64 | yes | arrow | `int64[pyarrow]` |
| `ArrowDtype(string)` | string | | string | yes | arrow | `string[pyarrow]` |

Notes on the odd rows:

- `object` is never treated as string: it can hold anything.
- `timedelta64` has category `"object"` but keeps its NumPy dtype, which is
  what temporal arithmetic is typed from.
- A `Categorical` is an Arrow dictionary in the engine (zero-copy, and
  Arrow aggregates dictionary keys several times faster than strings).
  `to_pandas_dtype` cannot name its categories, so it maps back to
  `object`; the output side restores the real categorical from the array.

### What the objects are

A DECIMAL or DATE column of a file is a column of `decimal.Decimal` or `datetime.date`
objects in eager pandas, and here (`dt.date` of NumPy times gives dates too). The plan
keeps track of that in `LazyDtype.objects`, so that a planner of pandas code (capture)
can tell such a column from one of lists or of anything else:

- a plan node passes it on; a concat keeps it if all inputs say the same;
- `min`, `max`, `first`, `last`, `shift`, `fill_null`, `coalesce`, `when`, running
  extremes and those over a window keep it if every value among them is of the kind (a
  `Decimal` or `datetime.date` constant is);
- `+`, `-`, `*`, `/`, `//`, `%`, `**`, negation, `abs`, `sum`, `cum_sum` and `cum_prod`
  of decimals, also with whole numbers that cannot be missing, give decimals. A float
  beside a `Decimal` raises `TypeError`, as in Python;
- anything else says nothing (None): a mean or a median (floats), a comparison, a cast.

As in eager pandas, a sum over no values is the whole number 0 among the decimals, and
what is computed from it is a number too (`0 / 1`).

A filter of a decimal column that goes to Arrow's reader (`scan/arrow_filter.py`) has
to answer as the objects do. A `Decimal` compares exactly, so a whole number or a
`Decimal` constant is given in the column's own type, and a float, a NumPy integer or a
constant with digits that the column does not hold gets no Arrow filter: the engine's
own answers, or raises what Python raises.

### `nullable` is advisory

`Schema.from_dataframe` must cost O(1) per column (it runs on every
`df.lazy()` and again at the start of every `collect`, because the frame
may have changed in between). So `nullable` comes from what is free to
read: Arrow null counts, the mask of a masked array, and the fact that a
NumPy int/bool array has no missing values. A NumPy `float` or `object`
column reports what its dtype allows, without a scan.

Consequences:

- `nullable=True` means "may hold a missing value", never "does".
- Rewrites that are only valid without missing values (`col - col -> 0`)
  check it; operators that can add missing values (the null side of an
  outer join, `shift`, a mixed concat) call `as_nullable()` or
  `after_introducing_nulls()` so that it stays truthful downstream. The
  latter also models eager's widening: a NumPy int that gains a NaN is
  `float64`, a NumPy bool is `object`.
- Kernels never trust it for correctness on floats: a NaN check is part of
  the kernel (for example the grouped sums check their results for NaN
  and fall back).

## Typing expressions

`infer_expr_dtype(node, schema)` types an IR node:

- a column reference is its schema entry; a literal is typed from its
  Python value (an `int` is `int64`, a `Timestamp` is `M8[unit]`);
- a `Cast` is its target;
- a `Call` goes through `_infer_call_dtype`, which decides by the
  operands' `na_semantics` first — any `"arrow"` operand makes the result
  `ArrowDtype`, else any `"na"` operand makes it masked, else NumPy rules
  (`_numpy_arith_dtype`, `_temporal_arith_dtype`) apply.

Two details that exist because eager pandas has them:

- **Grouped vs whole-column aggregates.** A grouped aggregate of a masked
  column is masked (`Int64` sum stays `Int64`); the same aggregate over
  the whole column is a NumPy scalar. `grouped_aggregates()` is the
  context a group-by or window types its aggregates in.
- **A schema remembers the types of calls over it** (`Schema.call_dtypes`, by
  the call's id with a weak reference). The helpers each infer operands again
  (q19's predicate: 6,300 inferences down to 28), and so does each pass of the
  optimizer.

Checked against eager pandas:

| expression | result dtype (lazy = eager) |
|---|---|
| `int64 > 2` | `bool` |
| `Int64 > 2` | `boolean`, `<NA>` where missing |
| `int64[pyarrow] > 2` | `bool[pyarrow]`, `<NA>` where missing |
| `str == "a"` | `bool`, False where missing |
| `string == "a"` | `bool[pyarrow]`, `<NA>` where missing |
| `int64 + Int64` | `Int64` |
| `int64 / 2` | `float64` |
| group-by `sum` / `mean` of `int64` | `int64` / `float64` |
| group-by `sum` / `mean` of `Int64` | `Int64` / `Float64` |
| group-by `sum` of `int64[pyarrow]` | `int64[pyarrow]` |
| group-by `count` | `int64` |
| group-by `max` of `str` | `str` |

## Schemas through a plan

Every logical node resolves a `Schema` (`resolve_schema`, cached per node;
`invalidate_schema_cache` clears it before optimisation). Sources read the
frame; `Project` / `with_columns` type their expressions against the input
schema; joins merge the two sides and mark the null-adding side; an
aggregate types keys and aggregates in the grouped context.

Most passes build nodes again over a new input that has the same schema.
`Schema.derive` remembers what was made of a schema, by the ids of the
expressions, so such a node gets the same `Schema` object and nothing is
inferred twice. A pass that changes no expression must hand on the same tuple
(`optimize/utils.rewritten`). What is remembered is never pickled.

The schema is used for three things:

1. **Validation** at plan-build time (unknown column, wrong operand type).
2. **Decisions**: which backend runs a node, whether a fused or morsel
   path applies (those need NumPy-stored numeric or datetime columns, or
   dictionary-coded strings), whether a rewrite is valid.
3. **The output contract**, below.

## The output contract

Operators pick whatever array form is fastest: a string comparison may run
on Arrow and produce an Arrow boolean, a masked sum may run on the NumPy
values plus a mask. What the user gets must not depend on that. So
`arrays_to_dataframe(..., schema=...)` converts each output column to the
dtype its `LazyDtype` stands for (`to_pandas_dtype`, with the array itself
deciding what the model cannot name, such as categories):

- numeric / bool with `"nan"` semantics: NumPy;
- `"na"`: the masked dtype, mask taken from the array's nulls;
- strings: default `str` by reinterpreting the Arrow buffers (no copy);
  `string` and `ArrowDtype` strings keep their dtype;
- genuine `ArrowDtype` and `Categorical` columns are preserved.

Internal round trips (a join that falls back to `pd.merge`, spill files)
pass no schema and keep the engine's representation.

## How it is tested

- `pandas/tests/lazy/test_differential.py`: random pipelines over frames
  with every dtype family above, compared with eager including dtypes.
- Dtype-contract tests beside each operator's tests (joins, group-by,
  string functions, temporal arithmetic).
- The TPC-H benchmark validates each result against DuckDB.

## Known gaps

- Intervals, periods and sparse columns are of category `"object"`: they work, but on
  Python objects or in eager pandas. Times with a zone have that category too, but the
  engine holds them in Arrow and has kernels for them.
- A dictionary type maps back to `object` in `to_pandas_dtype`; code that
  needs the categorical must look at the array.
- `nullable` for NumPy floats is always True, so rewrites that need "no
  missing values" never fire on float columns even when there are none.
- Derived data is cached only for Arrow arrays (immutable). NumPy columns
  can be written in place, so nothing derived from them is cached across
  queries; this is why dates are not stored as 4-byte values.
