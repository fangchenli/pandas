# Kernels

A kernel computes one operation over whole columns of one storage. There are three kinds.

## Registered kernels: one operation, one storage

`@register_kernel("add", "numpy")` in `backends/numpy/` and `backends/arrow/` (131
operations). `backends/array_eval.py` calls them for the steps of an expression. Most wrap
one function of NumPy or `pyarrow.compute` and add what pandas does differently, such as NaN
as a missing value or the type of an integer division.

| Operations | NumPy | Arrow |
|---|---|---|
| arithmetic, comparisons, `and`, `or`, `not`, `isin`, `between`, `clip` | yes | yes |
| missing values: `is_null`, `fill_null`, `coalesce`, `ffill`, `bfill` | yes | yes |
| totals of a column: `sum`, `mean`, `min`, `max`, `count`, `std`, `var`, `first`, `last`, `n_unique` | yes | yes |
| `median` | | yes |
| running totals, `shift`, ranks, sorts | yes | yes |
| `diff`, `pct_change`, rolling windows | yes | |
| parts of a time | yes | yes |
| rounding of times | yes | |
| time zones | | yes |
| text functions | | yes |

Where a column has no kernel in its storage, eager pandas computes the step: see
[PHYSICAL_DEFAULT.md](PHYSICAL_DEFAULT.md). NumPy columns of texts are always done this
way; pandas 3 stores texts in Arrow, so they are rare.

## Kernels of pandas

Group-bys, joins and windows use the functions behind eager pandas where they are the
fastest way to the same answer: `pd.merge` for keys that are neither numbers, times nor
texts, `group_quantile`, the rolling windows, `factorize`, and the as-of join.

## Our own, in Cython and C++

`pandas/_libs/lazy_*.pyx` and `pandas/_libs/simd/`. They run without the interpreter lock,
most on all threads, and read NumPy columns and the pieces of Arrow columns where they lie.
The numbers are from a machine with 4 cores.

| Kernel | File | What it does, and what it gained |
|---|---|---|
| single-pass hash join | `lazy_join.pyx` | CSR-grouped open-addressing build + nogil thread-parallel count/fill probe; selective int-key inner joins (single key, or two int keys packed into one int64); feeds `PhysicalHashJoin._try_cython_join` and `PhysicalJoinChain` steps |
| text join keys, and integers too far apart to pack, as small integers | `lazy_text_join.pyx` | one open-addressing table entered by all threads (compare-and-swap), 32 hash bits and a row per slot, texts compared exactly, prefetched in blocks; `TextKeys` (`backends/arrow/text_keys.py`) feeds every integer join path |
| first of equal rows, and rank within groups | `lazy_rows.pyx` | rows hashed over all key columns; an exact open-addressing table a thread, each for its share of the hashes, kept in huge pages; ranks by a counting sort on the group, then insertion, merge or radix sort in each group (`backends/numpy/distinct.py`, `backends/numpy/grouped_rank.py`) |
| rows that may be among the first `k` of their group | `lazy_rows.pyx` | `first_of_groups`: a heap of the `k` smallest values of each group in one pass, then a comparison with its largest; ties stay (`backends/numpy/first_of_groups.py`) |
| smallest and largest of each group | `lazy_rows.pyx` | `add_at_keys` on all threads: a range of the groups for each from 131,072 groups on, else some of the rows; 5M rows with 200,000 groups 50 to 8.5 ms, with 4M groups 127 to 15 (`groupby/reduce._min_max_on_threads`; uint64 goes through pandas' kernel) |
| columns of `datetime.date` objects | `lazy_rows.pyx` | `numbers_of_dates`: year, month and day as one int32 in the order of the dates, for comparisons, join keys and group keys (`backends/numpy/objects.py`); a filter on 73,049 dates 2.6 to 0.25 ms, TPC-DS q77 150 to 126, q32 40 to 30. Other objects, `datetime` and NaT among them, go the eager way |
| six or more keys of whole numbers | `lazy_words.pyx` | one 64-bit word for all of them, then one table (`groupby/keys._one_word`), instead of two hashes over all keys: SQL has two for each column that may have missing values. 1.9M rows with nine keys: the group-by 112 to 56 ms (TPC-DS q75). Not for very many groups, and no gain with fewer keys |
| integer keys of very many groups | `lazy_groupby.pyx` | `scatter_small_keys`, `factorize_small_keys`: keys travel with their row in one 64-bit number to buckets of about 16,000 rows, whose tables fit the cache; the range has to fit 32 bits and those that tell the buckets apart (41 from 4M rows on: 5M rows with as many groups 264 to 104 ms); taken from 700,000 rows on if 98% of a sample of rows have a key of their own; 2.2M rows with 2.1M groups 121 to 57 ms, 8M with 7M 459 to 206; without a number for each row (`count` alone) a third less (`groupby/keys._factorize_small`) |
| object keys whose rows share few objects | `lazy_rows.pyx` | `object_addresses`: a column gathered by a join points to the few objects of the small table; rows are told apart by address and one of each object is hashed; 2.2M Python dates 79 to 22 ms (`groupby/keys._codes_of_repeated_objects`) |
| 128-bit hashes of several keys | `lazy_groupby.pyx` | `hash_int_col`, `hash_string_col`: groups are told apart by the hash alone, so each integer is mixed (`_splitmix`) before the columns are summed; without that, rows of several float keys of few digits beside a text key shared hashes and their groups were merged (fixed December 26, 2026) |
| aggregates of keys with few values | `lazy_rows.pyx` | `aggregate_at_places`: a place for each combination of whole-number, bool or date keys, also whole numbers in a float64 column (NaN is a missing key; `smallest_and_largest` sees on all threads whether they are whole), columns read as they are stored and in the pieces that they come in, NumPy's and Arrow's (with its bits for missing values), no hashing; 3.4 to 6 ns a row for a count, a sum and the first row; standard deviations and variances by eager pandas' own steps (Welford), those of several threads put together by Chan's: 5M rows in 10 to 1,000 groups 80 to 117 → 13 to 18 ms; Kahan's sums of two or four float columns side by side, as each addition waits for the one before it: a batch of TPC-H q1 14.3 → 6.6 ms, same bits (`physical/groupby/places.py`) |
| aggregates of several keys with many values | `lazy_rows.pyx` | `places_of_rows`, `rows_by_places`, `aggregate_rows_at_places`, `take_groups`: the same places, up to four for each row. The rows are brought together by ranges of 2**16 places, which fit a core's cache, and each range is added up by one thread, with the values read by row number. From a million rows, below which hashing is as fast; 1.2 to 2 times as fast there, 5.4M rows in 2.3M groups 240 → 120 ms (`physical/groupby/place_ranges.py`) |
| local times of a zone, and back | `lazy_zones.pyx` | the zone's periods of one offset from pandas' own table, found by one lookup in places of equal width (pandas: a bisection per row); 2M rows in 2 to 3 ms on four threads (`backends/zones.py`) |
| rows and join keys of Arrow columns in several pieces | `lazy_pieces.pyx` | `read_parquet` gives a piece for each group of rows (96 for TPC-DS inventory); one loop looks up the piece of each row, and keys are copied by equal shares of the column instead of piece by piece (`backends/arrow/chunks.py`, `join_keys.int_values`); 12M rows: keys 8 ms, a tenth of the rows 4 ms (Arrow 9 ms in one piece); the 99 TPC-DS queries on Arrow columns 24.8 → 15.9 s |
| texts at rows of an Arrow column | `lazy_pieces.pyx` | `Pieces.find_texts`, `copy_texts`: where each text lies and ends, then the bytes, on all threads and without joining the pieces first. 1M rows of 5M in 40 pieces took 132 ms and take 26 on four threads, 20,000 rows 2.6 and 0.5. On one piece and one thread Arrow is as fast, and used |
| what several threads found for the same places | `lazy_rows.pyx` | `merge_places`: sums (with what rounding lost), counts, smallest, largest and first rows, 16,384 places at a time on all threads; TPC-DS q59, 370,000 places: 19 to 5 ms on four threads |
| join keys in the memory of their column | `lazy_morsel.pyx` | `StoredKeys`: the pieces of a float64, int64 or int32 column with their bitmaps, loaded as int64 numbers for the rows of a morsel; one number stands for a missing key and one for a key that the other table cannot have (a fraction). `mark` and `marked` set and read a table with a byte for each number; `mark` writes only where nothing is marked yet, as memory that several threads write moves between their caches (2.9M rows: 16 to 2 ms) |
| filters of a join on Arrow columns with missing values or in pieces | `lazy_morsel.pyx` | `StoredRange`: a range test, `is_null` or `is_not_null` on the numbers and bits where they lie, before any row is probed. `StoredWords.narrow`: a join on several keys passes over runs of rows whose keys are all outside those of the short table (TPC-DS q72: inventory by item and date). |
| missing values of Arrow numbers | `lazy_pieces.pyx` (`fill_missing`) | `backends/arrow/gaps.py`: NaN or a constant for each missing value, 64 bits of the bitmap at a time; `when(...).then(column)` with nothing otherwise keeps the values and gets new bits. |
| rows of a range in an Arrow column | `lazy_fused_agg.pyx` | `range_rows_*` and `range_mask_*` read each piece of an int64 or double column where it lies, on several threads; `valid_rows` then drops the rows without a bit (`physical/range_mask.py`). No boolean columns in between, which Arrow hands to NumPy one row at a time (TPC-DS q9 in Arrow 200 to 145 ms) |
| texts of a column with up to 255 values | `lazy_string.pyx` | `codes_of_texts`: a byte for each row, by a table of the values that a sample has (their first eight bytes and length, then the rest), on all threads; values that the sample missed are added and the rows gone through again (`backends/arrow/codes.py`). 1.9M rows: 10 to 2 or 3 ms, about one test of the column, so a column is coded when it is first tested |
| filters of several tests joined by AND and OR | `lazy_filter.pyx` | `ColumnTest` compares int64, int32 and float64 values (dates and times as their numbers) with one literal, or looks up the result of a text's one-byte code, in the pieces of the column; `run_tests` joins the results 2,048 rows at a time without the GIL (`physical/filter_tests.py`). Tests of other kinds are evaluated first and read as codes. The same loop in NumPy was slower on four threads than on one, because each short call hands the GIL over. All filters of the 99 TPC-DS queries: 398 to 169 ms in Arrow, 380 to 258 in NumPy columns |
| grouped sums of floats | `lazy_sums.pxd` | `add_exactly`: Kahan's sum, as in eager pandas (0.5 to 1 ns a row more), in `grouped_float_sum`, `runs_sum_f8`, `aggregate_at_places` and, below a million rows, `fused_filter_group_aggs`; the totals of threads are added with what each lost (`physical/groupby/exact_sums.py`). Of 2,000 totals of tenths 1,942 are the round number, as in eager and Polars; plain sums, as in Arrow and DuckDB, give about 800 |
| `when` of values of eight bytes | `lazy_filter.pyx` | `choose`: a column or a constant on either side, 1.7 → 0.4 ns a row against `np.where`; partial sums of a morsel (`lazy_morsel.slot_sums`) take whole numbers too and all columns in one call: TPC-DS q99 at SF-10 165 → 143 ms |
| sum and count of a float column | `lazy_fused_agg.pyx` | `float_total`: one pass, NaN and missing values left out |
| `isin` with up to 64 whole numbers | `lazy_join.pyx` | `hashed_member_chunk`: a multiplier is looked for that gives each member a slot of its own among 4,096, so a row takes one multiplication and one comparison, on all threads (`backends/numpy/core._hashed_isin`, from 65,536 rows); 10M rows and 10 members: `np.isin` 60 ms, 7 here |
| fused filter+aggregate | `lazy_fused_agg.pyx` | chunk-vectorized single pass: range predicates into an L1-resident 4096-row mask, accumulators consume the masked chunk (sum / sum-of-product / count / min / max, plus grouped variants with `sum(a*(1-b))` forms); without keys via `PhysicalFusedFilterAgg` (`physical/fused.py`); with keys it runs where its keys and tests are read in place (`physical/fused_translate.py`) |
