# AG32: Arrow hashes every text of a Parquet dictionary to hand on the codes

Found on 2026-12-28 (pyarrow 26.0.1) in ClickBench q34, a group-by of URLs read from a
file. Nothing was posted. `repro.py` is in `upstream-fixes/parquet-dictionary-hash` in the
project folder and needs only pyarrow.

With `read_dictionary`, the reader puts the values of each dictionary page into a
`DictionaryBuilder` (`BinaryMemoTable`), one by one, although a writer stores each value
once and the codes in the file could be handed on as they are.

| What is read, one thread, 4M rows, 4 row groups of about 630,000 texts | ms |
|---|---|
| as text | 470 |
| as dictionary | 472 |
| the same texts and codes, written as two plain columns | 137 |

**ClickBench gains nothing** (2026-12-29, the fixed build and 26.0.1 in turns, q34 976 and
984 ms at best, URL as dictionary 407 and 417). DuckDB wrote URL with plain pages in 18 of
the file's 20 row groups, Title in 13, Referer in 19. There the hash table makes the
dictionary, so it is needed. The first version of this note had that wrong.

Searched on 2026-12-28 and 2026-12-29: no issue about the time or the wrong values. arrow
#47151 (open) says that `InsertMemoValues`, the function behind both, should not drop
repeated values.

## Wrong values (found 2026-12-29)

The hash table drops a value that a dictionary holds twice, and the codes behind it then
point at the wrong text. pyarrow 27.0.0 reads `first, first, third` as `first, third, ...`,
or raises `ArrowIndexError`. Arrow's own writer never writes such a file, so `dup.py`
changes a text in one; the Parquet format asks for no unique values that we know of.

The lazy engine reads text as codes, so with a released pyarrow it has these errors for such
a file: a filter by text gave a wrong sum, a group-by raised `IndexError`. With the fix all
six queries tried were right (group-by, distinct, filter, `isin`, sort, distinct count),
read whole and in batches. We know of no writer that makes such files, so the engine has no
guard.

## Fix

Branch `perf-parquet-read-dictionary` of the Arrow fork (6b3f3611b7, on `main` of
2026-12-28): 58 lines in the reader, 74 of tests. The dictionary of the page becomes the
dictionary of the arrays. The hash table is filled only when a column chunk goes on with
plain pages, whose texts must be looked up; that case takes as long as before.

| One thread, ms | Before | After |
|---|---|---|
| 4M rows, 4 row groups of about 630,000 texts (`repro.py`) | 562 | 185 |
| 2M rows, 200,000 texts, one row group | 61 | 17 |
| the same in batches of 65,536 rows | 84 | 19 |
| 2M rows, 10,000 texts | 5.3 | 4.3 |
| 2M rows, 100 texts | 3.3 | 3.5 |
| dictionary too large, goes on with plain pages | 438 | 421 |

Checked: 1,806 C++ tests of Parquet and datasets, pyarrow's tests of both, and 9,270 random
files (plain pages, several row groups, batches, missing values, lists) against a plain read.
Arrow's rules on work done with AI apply (AG31).
