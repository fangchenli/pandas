# AG31: Arrow reads whole Parquet row groups, however few rows are wanted

Looked at on 2026-12-28 for TPC-DS q17 and q25, which keep about 2 rows in 100 of
`store_sales`. Nothing was posted. Files: `upstream-fixes/parquet-row-ranges` in the
project folder (`repro.py` needs only pyarrow; `sel.cc`, `gen.py`, `masks.py`, `cmp.sh`
made the tables below; `decoder-skip-trial.patch` goes on top of arrow #56296).

`repro.py`, pyarrow 27.0.0, 4M rows, 6 columns: reading takes 196 ms, whether all rows
are wanted afterwards or one row of each group. No call takes the wanted rows.

## Who works on it

| Where | What |
|---|---|
| arrow #38865 (open), arrow #39392 (closed: stale) | the request: row ranges for the reader |
| arrow #39608 (closed), arrow #39731 (closed), arrow #39393 (closed) | tries of 2023 and 2024, not merged |
| arrow #45234 (open), arrow #48635 (open) | only the class for the ranges; the review wants it with a reader that uses it |
| **arrow #56296** (open, 2026-12-18) | the whole path in C++: ranges, skipped pages, skipped rows. From Python only one range of one row group (`row_offset`, `row_count`) |
| arrow #50453 (open) | decoders cannot skip: values are decoded and thrown away |
| arrow #55772 (closed) | a fix for #50453, closed in November under Arrow's rules for AI-generated work |

## What skipping would give

Seven columns of `store_sales`, 8.6M rows (scale 3, written by DuckDB 2.0.0), one
thread, ms, best of 5. "Whole" reads all and filters. "Trial" is #56296 with decoders
that skip (31 lines: plain fixed-width values and dictionary codes). The results are
equal in every row.

| Rows wanted | Whole | #56296 | Trial |
|---|---|---|---|
| 1 in 10,000, scattered | 424 | 311 | 223 |
| 1 in 1,000, scattered | 411 | 468 | 252 |
| 1 in 100 (rows that were returned) | 410 | 430 | 326 |
| 2 in 100, scattered | 403 | 530 | 423 |
| 3 in 100 (sold in one quarter) | 405 | 366 | 384 |
| 5 in 100, scattered | 420 | 836 | 590 |
| 10 in 100, scattered | 466 | 1,024 | 831 |
| 2 in 100, one range per row group | 403 | 358 | 319 |

The same data written by pyarrow with a page index (seven pages a column):

| Rows wanted | Whole | #56296 | Trial |
|---|---|---|---|
| 2 in 100, scattered | 774 | 520 | 360 |
| 2 in 100, one range per row group | 765 | 149 | 171 |

Single runs move by 10 to 20%.

- **DuckDB's files have one page a column and row group, and no page index.** There is no
  page to skip. pyarrow writes 20,000 rows a page, but an index only with
  `write_page_index=True`.
- **Decompression is the floor.** With the pyarrow 27 wheel it is 150 of 308 ms, and one
  wanted row needs all of it. So skipping can save about half of the decoding at best.
- **Scattered rows cost a call each.** From the trial: about 170 ns for each run of wanted
  rows in each column, as much as decoding 50 values. So it pays below 1 to 2 rows in 100.
- **DuckDB does not skip more in such a file:** all rows 350 ms on one thread, 1 in 100 by a
  filter on another column 330 (46 of it for the filter). Its lead on q17 came
  from the order of the joins: 17 tickets are left before `store_sales` is read, and
  they are in 13 of 236 row groups. Ours does the same now (`FewKeysFirst`).

## How big a fix is

1. Ranges and pages: #56296, about 1,200 lines without tests, under way. We would need a
   list of ranges from Python, which it does not have (small, once it is merged).
2. Decoders that skip, #50453: 31 lines in the trial, perhaps 150 to 250 with the other
   encodings and tests. Stands alone.
3. Cheaper scattered rows: the record reader has to take all runs of a page in one call.
   Not tried. The largest and least certain part; without it there is no gain at 2 in 100.

The trial was checked only by comparing sums and row counts, not with Arrow's tests.

Arrow's rules for AI-generated work (`docs/source/developers/overview.rst`): the author has
to understand and own every line and say what AI did. This holds for our other Arrow
branches too.
