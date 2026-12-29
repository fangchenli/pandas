# Storage decides: no column is converted between NumPy and Arrow

Every column runs on the kernels of the format it is **stored** in. NumPy stays NumPy,
Arrow stays Arrow, and a table may mix the two. The engine never converts a column to the
other format to reach a faster kernel, so there is no choice of a backend in the plan.

Why: a conversion copies the column, and the two formats differ in more than speed, above
all in what a missing value is. A query whose types depended on the kernel that ran would
not give what eager pandas gives. ([TYPE_SYSTEM.md](TYPE_SYSTEM.md) tells how the types
are kept.)

## Expressions

`backends/router.py` looks at the inputs of an operation:

| inputs | runs on |
|---|---|
| all Arrow | an Arrow kernel |
| all NumPy, or only scalars | a NumPy kernel |
| NumPy and Arrow, such as `numpy_column + arrow_column` | eager pandas, on the columns as stored |
| a format without a kernel for the operation | eager pandas, on the columns as stored |

Conditions are not columns: `(numpy_column < 5) & (arrow_column > 3)` stays in the engine,
as do `when` / `then` and `fill_null` over both formats.

Nullable columns (`Int64`, `Float32`, `boolean`) and times with a zone are held in Arrow
inside the engine and get their type back in the result. Arithmetic that Arrow does
differently from pandas (`//`, `%`, `**`, single precision) uses the kernels of pandas'
own nullable arrays.

## Steps that go to eager pandas

The answer is the same, only slower than a kernel. Such a step is counted:
`conversion_ledger` lists them, `collect(strict=True)` raises `StrictModeError`, and the
option `compute.lazy.fallback_warnings` makes each a `LazyFallbackWarning` (off by
default). They are of two kinds:

- `coercion`: the inputs mix the formats, and pandas' rules decide the type of the result;
- `coverage`: the format has no kernel for the operation. Examples: `diff` and
  `pct_change` of Arrow columns, `ffill(limit=)` there, text functions of object and
  categorical columns, `concat` of a NumPy column and an Arrow one.

## Whole operators

A table of both formats does not make an operator go to eager pandas. Only positions and
codes cross from one format to the other:

- **Filter:** the condition gives the rows to keep, and each column is gathered in its
  own format.
- **Group-by, distinct, join, window:** the keys become numbers in their own format
  (codes of texts, or the numbers themselves), and the groups or matches are found on
  these. Values are then aggregated or gathered where they are stored. Keys of different
  formats match by value.
- **Sort:** each key becomes codes in sort order if the keys mix the formats.
- **Arrow columns of numbers and times** in one piece and without a missing value are read
  in place by the kernels for NumPy columns (`backends/arrow/views.py`). Nothing is
  copied, and results get the Arrow type.
  So are conditions that only compare (`backends/arrow/conditions.py`): not arithmetic,
  as a division by zero differs, and not `uint64`. Text keys beside them stay in Arrow.
  Four comparisons stay with Arrow, which answers them in another way than NumPy: a
  float32 column with a Python float that float32 cannot hold (0.1), a constant outside
  of int64, a whole number column with a fraction column (Arrow refuses to lose digits),
  and a column that has a view with one that has none, such as a time with a date.
- **Arrow keys of floats in a sort** are read as NumPy numbers from 4,000 rows, with NaN
  for a missing value, unless the column holds NaN too. That copy only gives the order of
  the rows, which are then taken from the Arrow columns.
- **Spill files** hold NumPy columns with their types, and give NumPy columns back.

## Where the format is chosen

- **A table in memory** keeps the storage of each column.
- **A file** gives the columns that `read_parquet` or `read_csv` would, by the same
  conversion function: NumPy numbers, `str` texts in Arrow, and Arrow for all columns with
  `dtype_backend="pyarrow"`.
- **The result** has the types of eager pandas. A column computed in the other format is
  converted here (a comparison of texts is made in Arrow, and is a NumPy `bool` in
  pandas).

## How it is checked

`convert.conversion_ledger()` records each crossing that goes through the helpers:

| kind | what crosses | allowed |
|---|---|---|
| `data` | a column | **never** |
| `selection` | masks, positions, group codes | yes |
| `source` | a file's columns, as they are read | once |
| `output` | computed columns, in the result | yes |
| `spill` | a NumPy column written to a spill file and read again | yes |

Every test of `pandas/tests/lazy` runs under a ledger and fails if a `data` conversion
happens. Tests of the helpers themselves are marked `allow_conversion`. A direct call of
`.to_numpy()` or `pa.array()` is not seen by the ledger; review has to find those.
