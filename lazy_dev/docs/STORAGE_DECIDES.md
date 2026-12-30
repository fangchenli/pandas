# Storage decides: a column keeps its type, and the plan chooses no backend

Three things hold for every query:

- **A column comes out in the storage it came in with.** NumPy stays NumPy, Arrow stays
  Arrow, a nullable column stays nullable, and a table may mix them. The type of a result
  and what a missing value is never depend on the kernel that ran.
- **The plan chooses no backend.** The storage of its inputs picks the path of each step
  when it runs.
- **No step converts a column for the steps after it.** What a step passes on is in the
  storage it got.

Why: the two formats differ in more than speed, above all in what a missing value is. A
query whose types depended on the kernel that ran would not give what eager pandas gives.
([TYPE_SYSTEM.md](TYPE_SYSTEM.md) tells how the types are kept.)

## Where values do cross

It is not true that no value ever crosses between NumPy and Arrow. Inside one step the
engine reads or copies the columns that step computes on, where the other format has the
faster kernel, and puts the result back into the column's own type. Columns that a step
only passes through are not touched.

| where | what crosses | a copy |
|---|---|---|
| reading a file | numbers and times, decoded by Arrow, become NumPy columns as `read_parquet` gives them (not with `dtype_backend="pyarrow"`) | once, as it is read |
| nullable columns (`Int64`, `boolean`) and times in a zone | held in Arrow inside the engine, their type back in the result | at both ends |
| filters, joins, distincts, group-bys on Arrow numbers and times in one piece without a missing value | read in place by the kernels for NumPy columns (`backends/arrow/views.py`) | no |
| filters inside joins on Arrow numbers and times with missing values or in pieces | values and bits read in place (`StoredRange` in `_libs/lazy_morsel.pyx`) | no |
| group-by | Arrow columns that are added up, if they have missing values or several pieces: as NumPy numbers, NaN for a missing one, where that is exact | yes |
| windows and ranks over groups | Arrow values as NumPy numbers with a mark for the missing ones | yes |
| sort | Arrow keys of floats, from 4,000 rows: the kernel for NumPy keys sorts 6M prices in 0.2 s, Arrow in 1.3 s | yes, of the key |
| joins, distincts, group-bys | keys as numbers or codes, on which rows are matched | yes, of the key |
| arithmetic on times in a zone | the local times as NumPy numbers | yes |
| the result | a column computed in the other format: a comparison of texts is made in Arrow and is a NumPy `bool` in pandas | yes |
| an expression of a NumPy and an Arrow column, or one without a kernel | goes to eager pandas, which converts by its own rules | pandas decides |
| spill files | NumPy columns written through Arrow and read back | yes |

So "storage decides" means the type, the meaning of a missing value and the path. It
does not mean that the bytes of an Arrow column are only ever read by Arrow.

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

A table of both formats does not make an operator go to eager pandas. Between its
columns only positions and codes cross; what an operator copies of the columns it
computes on is in the table at the top.

- **Filter:** the condition gives the rows to keep, and each column is gathered in its
  own format.
- **Group-by, distinct, join, window:** the keys become numbers in their own format
  (codes of texts, or the numbers themselves), and the groups or matches are found on
  these. Values are gathered where they are stored. They are aggregated there too, but
  for Arrow columns that the faster kernels read as NumPy numbers (in place, or by a copy
  if they have missing values). Keys of different formats match by value.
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

**Types.** The tests compare every result with eager pandas, type by type, for the same
data in NumPy, nullable and Arrow columns (`test_differential.py`,
`test_evaluators_agree.py`, the function matrices). This is what guards the first claim.

**Hand-offs.** Each step that goes to eager pandas is recorded (see above), and
`collect(strict=True)` raises for one.

**Crossings.** `conversion_ledger()` (`backends/ledger.py`) records what crosses while
it is open. Every test of `pandas/tests/lazy` runs under one.

| recorded as | what crosses | recorded from |
|---|---|---|
| `source` event | a file's columns, as they are read | the scan |
| `output` event | computed columns, in the result | the result |
| `selection` event, and a copy | masks, positions, group codes | the two helpers for them |
| `spill` event | a NumPy column written to a spill file and read again | the spill store |
| a copy (`ledger.copies`) | what an operator reads of a column in the other format, and a result put back into the column's type | `copied_to_numpy`, `copied_to_arrow`, `counted_in_numpy` |

A copy carries what it is of (`values`, `key`, `mask`, `codes`, `result`, `selection`), the direction,
the bytes, whether the bytes were copied or read in place, the seconds of the call and
the line that made it. `ledger.copied_bytes()` adds up the bytes that were copied. With
no ledger open the helpers cost one lookup.

An operator that needs an Arrow column's values in NumPy, or the reverse, calls one of
the helpers; a direct `.to_numpy(zero_copy_only=False)` or `pa.array()` of a column is
not seen, and a copy made another way (chunks joined, rows gathered) tells the ledger
with `counted_in_numpy`. Not counted: views of an Arrow column's buffers
(`np.frombuffer`) that no operator reports, which copy nothing; the steps handed to eager pandas, which are recorded as hand-offs; the reference
evaluator, eager capture and the distributed exchange.

Nothing fails on a crossing. What guards the claims is the type comparison above.
What the three benchmarks copy is in `log/COPIES_BETWEEN_FORMATS.md`: under 1% of the
time on NumPy tables, 2 to 6% on Arrow tables.
