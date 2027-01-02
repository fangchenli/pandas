# Lazy Pandas Query Optimizer

The optimizer (`pandas/lazy/optimize/`) transforms a logical plan into an
equivalent, more efficient one before execution. It is rule-based: a sequence
of passes, each traversing the plan tree, run iteratively (up to 3 rounds)
until a fixpoint, so one pass can create opportunities for another.

The optimized plan is memoized per `LazyDataFrame`
(`frame.py:_get_optimized_plan`), so repeated `collect()`/`explain()` calls on
the same object pay planning cost once. `collect(optimize=False)` bypasses
optimization for debugging.

## Passes and Default Order

Defined in `optimize/base.py`; each pass has a module of `optimize/` (its
name, or the one given).

| # | Pass | Effect |
|---|------|--------|
| 1 | `ConstantFolding` | Evaluate constant subexpressions at plan time (`2 + 3` → `5`) |
| 2 | `ExpressionSimplification` | Algebraic identities: `x*1→x`, `x+0→x`, De Morgan's laws, self-cancellation (`x-x→0`, `x==x→True`), idempotence (`x&x→x`); `x.between(a, b)` of a number column and number bounds as the two comparisons, which the filter kernels know (25 → 3 ms over 6M rows) |
| 3 | `FilterFusion` | `Filter(p1, Filter(p2, X))` → `Filter(p1 AND p2, X)` |
| 3b | `ProjectAboveJoin` (`optimize/project_lift.py`) | `Join(Project(Join(a, b), cols), c)` → `Project(Join(Join(a, b), c), <its columns>)` for a plain selection (no rename, no computed column; `col(x).alias(x)` counts as plain) whose dropped names are not on the other side. Selections a lift stacks are merged first, so a chain of three or more joins with a selection after each becomes one chain. The chain of joins then reaches join reordering and the physical join chain; eager-style code selects after each merge (TPC-H q3 written so: 54 → 24 ms at SF-1) |
| 3c | `UnseenSortRemoval` (`optimize/unseen_sort.py`) | Drop a `Sort` under a join's right side when no row order can show it: inner or left join with at most one right row per key (grouped by the keys, or distinct on them), or any semi / anti join |
| 4 | `PredicatePushdown` | Move filters toward sources (through Project/Join/Concat/file sources) |
| 4a | `InnerForLeft` (`optimize/left_joins.py`) | A left join under a filter that fails where the right columns are missing (`amount > 100`, `coalesce(amount, 0) > 0`), or under an inner or semi join by a right column with a key that is never missing → an inner join, and the filter goes to its right side. Whole numbers of the right table are cast to the floats that the left join makes of them. TPC-DS q49 from files 370 → 250 ms. Only of columns that are read further up: a cast between two joins keeps these in the order they are written in (q49 in memory at scale 10, with the dates first: 350 → 240 ms) |
| 4b | `EqualKeys` (`optimize/equal_keys.py`) | A condition that compares a join key with constants also holds for the key of the other side: `a.filter(k == 3).join(b, on="k")` reads only those rows of `b`. For both sides of an inner or semi join, else for the side that the join does not keep. Not for conditions that a missing key passes (missing keys match each other), categoricals, or one estimated to keep over 90% |
| 4c | `GroupFilters` (`optimize/group_filters.py`) | A condition on group keys goes below the group-by, as the rows of a group have the same keys. A group-by that only filters read stays one group-by: the rows that any of them asks for go in, for each set of columns apart, and the filters stay above (TPC-DS q31, q39). Inputs of a union that keep no row are left out first, also a union in a union (`predicates.keeps_nothing`; q4). With 4b and 8.2, TPC-DS q78: 760 → 290 ms at scale 1 |
| 5 | `AggregatePushdown` | Push aggregates through pass-through projects; a filter above such a project goes below it, right above the aggregate |
| 5b | `ShiftedSumRewrite` (`optimize/shifted_sums.py`) | Two or more `sum(x + c)` of one `int64` expression `x` with integer constants `c` → one `sum(x)`, one `count(x)` and `sum(x) + c * count(x)` in the projection above. Not for narrower integers (they add in their own width) or floats (not exact) |
| 5b2 | `LeftJoinsLater` (`optimize/left_joins.py`) | An inner, semi or anti join by columns of the left table goes below the left join, if it adds no rows and the order of the rows stays or is not seen. TPC-DS q80 joins all sales with their returns and then keeps those of one month: 406 → 237 ms from files, q40 85 → 51, q93 121 → 66. Also through columns that are renamed or computed between the two joins, if the keys are not computed (`under_projection`) |
| 5c | `JoinReorder` (`optimize/join_reorder.py`) | Inner joins next to one another, also with filters and selections between them, in the order that costs least, where no result shows the order of the rows (see "Join Order"). Off with `compute.lazy.join_reorder` |
| 5d | `SemiJoinsLater` (same file) | A semi or anti join below an inner join that keeps fewer rows → above it. The rows and their order are the same (TPC-H q16: 18 → 14 ms). Several of them go up one by one, also through filters and selections between them (TPC-DS q16 at scale 10: 285 → 75 ms, with pass 8b) |
| 5d.1 | `JoinsOfUnions` (`optimize/joins_of_unions.py`) | A selective inner or semi join above a union → the same join in each input, where the rows it drops are left out of what comes after, and only the kept ones are put together (TPC-DS q5 at scale 10: 230 → 170 ms). From 100,000 rows; the table joined must be small next to the union, as it is before the joins that already went into it: a file is read once, at the keys of them all (q54 at scale 10: 465 → 385 ms). Keys that the union turned into floats still match those of a table or file whose whole numbers floats tell apart (q5 from files: 870 → 627 ms). The join goes below the columns that an input computes for the union, such as zeros for those that only another input has, and before a left join in it (q5 at scale 10: 360 → 205 ms, with the short left join of `physical/join/members.py`) |
| 5e | `KeySets` (`optimize/key_sets.py`) | The right side of a semi or anti join only matters as a set of keys: an inner join there that reads one side only and repeats its rows becomes a semi join, and the rows of a table joined with itself on `k` that have different `x` become the `k` with `min(x) < max(x)` (TPC-DS q95: 468 → 78 ms at scale 1). In Arrow and masked columns a missing `x` is not unequal to the others and a missing `k` joins, so there both must have no missing value. An inner join there of which only keys are read takes both sides as sets, and the left side of a semi or anti join below is a set too, so a `DISTINCT` in them goes (TPC-DS q14: three of them) |
| 5f | `ComputedEarly` (`optimize/computed_early.py`) | A column computed from texts of a joined table (`fill_null`, `is_null`, `upper`, `substr`) is computed in that table, if the join has 4 rows or more for each of its rows, 20,000 at least. SQL makes two such columns of each key that may be missing; the group-by can then work with the numbers of the texts in the table (TPC-DS q67 at scale 10: 3.5 → 2.9 s). Nothing that can fail, not for the right side of a left join, and not below a node that is read twice |
| 6 | `ProjectionPruning` | Drop columns and aggregates not needed downstream; push column selection into file scans; leave out a left join to a table with each key once of which nothing is read |
| 7 | `LimitPushdown` | Push `Limit` through `Project`; merge consecutive limits |
| 8 | `SortLimitToTopK` | Sort+Limit → TopK: O(n log k) instead of O(n log n) |
| 8.1 | `FirstRows` (`optimize/first_rows.py`) | `ROW_NUMBER()` or `RANK() OVER (PARTITION BY p ORDER BY o) <= k`: rows that have `k` smaller `o` in their `p` are dropped before the sort by a filter `may_be_first`, which finds them with a small heap for each group and may keep more, as the filter above the sort stays (TPC-DS q67: 660 → 430 ms) |
| 8.2 | `AntiJoinRewrite` (`optimize/antijoin.py`) | A left join and a filter for rows whose right column is missing, with no right column read above → an anti join. The tested column must have no missing value, or be a key whose partner on the left has none |
| 8.3 | `SmallerGroupsFirst` (`optimize/smaller_groups_first.py`) | Group-bys that inner joins put side by side by one of their keys: what the larger one reads is cut by semi joins to the keys that the smaller ones have (after their filters), in the table furthest down that the key comes from. TPC-DS q74 groups shop and web sales by customer and year: the shop sales are grouped for the customers of the web only, one in twenty. Only if nothing outside these joins reads the larger group-by, from 100,000 rows, and if at most a quarter of the keys is expected to be left (rows that fall on the keys at random; a filter of the groups is taken to keep half; a file whose own numbers are the key is taken to have each ten times, as their range can have gaps: TPC-H l_orderkey). At scale 10 from files: q4 1,920 → 1,090 ms, q11 1,210 → 710, q74 720 → 490 |
| 8a | `SemiJoinReduction` (`optimize/semijoin.py`) | A group-by or distinct joined on its key to a small filtered table reads only the rows of that table's keys: a semi join is put above its input, a frame or a Parquet file. The keys are followed through inner, semi, anti and left joins, filters and distincts. A file whose row groups hold ranges of the key (`ColumnStats.in_ranges`) is only read so for fewer keys than a 100th of its rows: grouping it is about as cheap as looking the keys up (TPC-H q4 at scale 1: 114 → 90 ms). TPC-H at scale 10 from Parquet: q20 2.1 to 1.2 s, q17 2.0 to 1.5 s. Only through filters and projections that compute each row alone: `s / s.sum()` over the group-by needs all groups |
| 8b | `SemiJoinSides` (same file) | The right side of a semi or anti join above a chain of joins that is estimated to keep less than a 20th of the rows of a table there is computed for the keys of those rows alone (TPC-DS q95: 110 → 50 ms). A table of whose keys those rows may have more than half is left as it is. A group-by that is read elsewhere too would then be computed twice, so the rows must have at most 1% of its keys (TPC-DS q23: 246 → 175 ms on Arrow columns). The same for a group-by that is inner joined to such a chain, if the rows have at most 1% of its keys: with 5% (TPC-H q21) the semi joins take longer than the group-bys. From a file whose row groups hold ranges of the key, the rows must be fewer than a 2,000th of the file's (TPC-DS q16 at scale 10: 265 → 77 ms, q94: 255 → 168) |
| 8c | `ConstantKeyRemoval` (`optimize/constant_keys.py`) | A constant among the keys of a group-by (`lit(1)`, not missing, beside at least one other key), or a key that a filter below compares with one value → a group-by without it and a projection above that adds it, above the sort, top rows and filter that follow unless they read it (ClickBench q35) |
| 8d | `OneRowJoinsLater` (`optimize/one_row_joins.py`) | A group-by above a cross join with a table of one row (an aggregate without keys, SQL's scalar subquery) that takes only the `min` or `max` of that row's columns → the group-by without it, cross joined with the row: the value is the same in every row of a group. The join below then runs into the group-by (TPC-DS q23) |
| 8e | `EarlyGroups` (`optimize/early_groups.py`) | A group-by of several aggregates with a condition (`sum(CASE WHEN day = 'Sunday' THEN price END)`, also `count`, `min`, `max`) → a first group-by without the conditions, by the keys and the columns that the conditions read, and one over its few groups, which picks by condition. The first goes where the rows of the joins and of the groups are estimated to cost least: above the inner joins, below some of them (by the join's key in place of the columns that it brings), or in each input of a union. A second sum tells of NaN in the first ones (`inf - inf`), which a sum of sums would leave out. Conditions that all test one number made of several columns (`shipped - sold <= 30`, up to 60, and so on) are taken by that number, which has few values where the columns have many (`optimize/tested_values.py`, counted in a sample of 4,096 rows). A column that a filter fixes counts as one value. The rows are estimated with small filtered tables counted: the days of a year are asked how many of them lie among the dates of the sales, which takes 0.4 ms (`optimize/filtered_keys.py`). The order of joins does not use these counts: with them and the cost of a lookup by the size of its table, 36 of the 99 TPC-DS plans changed and took the same time in total. Only from 100,000 rows times conditions, with 20 rows or more for each first group, and not for an expression of over 500 nodes. TPC-DS q59 490 → 93 ms, q2 244 → 75, q43 82 → 61; at scale 10 q66 195 → 170, q99 129 → 103, q62 106 → 84. Also without conditions where a joined table gives keys, and for a distinct where these are texts: see "Keys of a Joined Table" |
| 8f | `TotalsOfUnions` (`optimize/totals_of_unions.py`) | Sums, counts and means of numbers over a `UNION ALL` → the same of each input, inside its joins, and one over these rows. From 100,000 rows, when nothing else reads the union. With group keys if there are 20 rows for each group or more and at most 150,000 groups: the keys are not put together for all rows (scale 10: q76 185 → 145 ms, q2 157 → 136). Also: `Distinct` over a union does not need one in an input that leaves most rows there, as `a UNION b UNION c` has (q75: 500 → 400 ms with the kernel for its nine keys). A flag tells of a sum that is NaN because of infinities, which a sum of sums would leave out. The average over three sales channels in TPC-DS q14: NumPy 92 → 55 ms, Arrow 106 → 74 |
| 8f2 | `OneRowGroups` (`optimize/one_row_groups.py`) | A group-by straight above a join whose keys tell every row from the others → a projection. `EarlyGroups` adds up the sales by customer number and year before the customers are joined; the second group-by, by the customers' ids, names and the year, puts nothing together if no two customers have the same id. Only an Arrow column of text or integers in memory can say so: a sample first, then all values once, which is kept with the column (30 ms for 500,000 ids; a NumPy column can be written to). From 100,000 rows. TPC-DS at scale 10: q4 1,350 → 1,020 ms, q11 745 → 575, q74 530 → 440. Keys that nothing above the group-by reads are pruned once more |
| 8g | `MatchedFirst` (`optimize/matched_first.py`) | A filter above several left joins that asks for a match in any of them (`web > 0 OR catalog > 0`): the rows of the first table, below its group-by, are cut by a semi join to the keys that the others have, and those then to the keys that are left. From 100,000 rows, if at most 5% are expected to match when their keys are independent. Real keys often are not, so these joins may keep all rows (`Join.may_keep_more`): the engine samples how many match, and stops if it is more than half (measured: 13% slower instead of 86%). TPC-DS q78 at scale 10: 1,270 → 430 ms, with the hash tables of `physical/join/members.py` |
| 8g1 | `FewKeysFirst` (`optimize/few_keys_first.py`) | Joins that leave few keys of a large Parquet file whose row groups hold ranges of these keys, done before the file is joined, which then comes first: it reads the row groups of these keys alone. In TPC-DS q17 the returns joined to the catalog sales leave 17 tickets, in 13 of the 236 row groups of `store_sales`: 490 to 190 ms at scale 10, q25 470 to 185, q29 540 to 275. Only where the order of the rows is not seen, and the joins are estimated to leave at most a row for 2,000 of the file and a tenth of their first table |
| 8g2 | `SkippedPartsFirst` (`optimize/skipped_parts.py`) | A Parquet file in the order of a column is joined to the table that needs few of its row groups before it is joined to others by float keys, which no chain of joins takes; TPC-DS q17 660 to 565 ms, q25 660 to 555 (before 8g1). Also before a semi or anti join of the file (q32) |
| 9 | `CommonSubexpressionElimination` | Deduplicate repeated expressions of a projection (folding/simplification first maximize exact matches). What several of them have as a part, such as the difference that each `CASE` of TPC-DS q99 tests, is not a column of the plan: the evaluator computes it once (`repeated_parts.py`) |
| 10 | `DeadCodeElimination` | Remove no-op nodes: `Filter(True)`, identity projections (incl. those CSE/pruning leave behind), `Distinct` over rows that are known to differ (`unique_on`). A second distinct above joins of rows made distinct early goes: on the right of a semi or anti join altogether, on the left it runs after the join (TPC-DS q38 at scale 10: 430 to 297 ms, q87 475 to 373) |
| 11 | `FindMissing` (`optimize/find_missing.py`) | A Parquet file without statistics: reads the integer and bool columns that the query uses once, and types those with a missing value as eager pandas does (`float64`, object). No cost for files with statistics. A CSV source gets the types that an earlier read found (`WithTypes` gives them to a query that starts again) |

All are in the default order (`Optimizer._default_passes`). None chooses between NumPy
and Arrow: the storage of the columns does ([STORAGE_DECIDES.md](STORAGE_DECIDES.md)).

### Why This Order

```
ConstantFolding /     first: maximize literals and shrink the tree so later
ExpressionSimplif.    passes see the simplest form
FilterFusion          before pushdown: a single fused filter is easier to push
PredicatePushdown     before pruning: filters may reference columns that
                      pruning would otherwise remove
ComputedEarly         after the join order is known, before pruning drops the
                      columns that the joins no longer carry
JoinReorder           after pushdown: the rows of a table are those that its
                      filters leave; before pruning, which looks at the final joins
ProjectionPruning     after pushdown: filter columns are now in final position
LimitPushdown         after pruning: fewer columns flow through limits
CSE                   late: folding/simplification have maximized exact-match
                      subexpressions, so dedup catches the most
DeadCodeElimination   after CSE: removes identity/no-op nodes CSE and pruning
                      leave behind
```

Anti-pattern: pruning before pushdown (drops filter columns).

## Safety Rules

- A file can hide missing values: a CSV source knows its types from the first
  block, and a Parquet file may have no statistics. `LogicalPlan.may_hide_missing`
  tells, and rewrites that rely on an integer or bool column having no missing
  value (`count(x)` as a count of rows, `x == x`, joins planned on plain integer
  keys) ask it first. Computed columns can hide them too: a NumPy integer `//` or `%`
  by a column is planned as an integer, and `0 // 0` is missing; so is what a window
  computes for a row whose `over` key is missing.
- A rewrite to a constant changes types: a literal takes the type of what it is added
  to, so `int16 + (k - k)` is int64 and `int16 + 0` int16. `x - x` stays as it is.

Every pass must be semantics-preserving: same values, column order, dtypes,
and NA propagation. The main correctness machinery:

### Predicate Pushdown: Lineage

A filter above a `Project` may reference pass-through, renamed, or computed
columns. `build_project_lineage()` maps each output name to its source
expression; pushdown then:

- **pass-through column** → push as-is
- **renamed column** → push, rewritten to the original name
- **computed column** → either keep the filter in place (conservative
  default), or rewrite the predicate by inlining the defining expression —
  bounded by a complexity limit so large expressions are not duplicated
  (`rewrite_predicate_through_project`)
- a conjunction mixing pushable and non-pushable parts is split on `AND` and
  pushed partially

Filters never push below an `Aggregate` whose output they reference.

### Predicate Pushdown Through Joins

Using join provenance (output name → side + original name,
see ARCHITECTURE.md "Join Column Disambiguation"):

- predicate references only left columns → push to left input
- only right columns → push to right input
- only join-key columns → push to **both** sides
- mixes non-key columns from both sides → not pushed

### Projection Pruning: Required-Columns Analysis

Pruning is driven top-down by what each node *requires* of its input, not
just the final output: filter predicates, join keys, group-by keys,
aggregation inputs, sort keys, and distinct subsets all contribute.
`Distinct` without a subset requires every column (full-row uniqueness), so
nothing is pruned below it. For joins, downstream (possibly suffixed) names
are mapped back through provenance to per-side required sets. An empty
requirement set keeps at least one column so row count is preserved.

A left join of which nothing of the right table is read is left out, if that table
has each key once (`unique_on`: a group-by or a distinct by the keys): every row of the
left table comes out once, as it is. A notebook that fills in a description by a
lookup and then computes totals that never read it plans the lookup, and whatever
text cleaning feeds it, for nothing. Kept where a column that is read would come out
under another name or type.

### Expression Reordering: Dependency DAG

Expressions inside a `Project` can reference earlier outputs and can
overwrite the same name. Reordering is only legal within a topological level
of the dependency DAG, where:

- an edge exists from each expression to the latest earlier producer of any
  column it references, and
- successive producers of the **same** output name are chained, preserving
  overwrite order (last-write-wins must stay observable).

### Dates and Decimals of Files

After the passes, `held_in_arrow` (`optimize/held_in_arrow.py`) looks for date columns of
CSV and Parquet files, and decimal columns of Parquet files, that can stay Arrow columns
in the engine. A column can when every use of it gives the same as for `datetime.date`
or `decimal.Decimal` objects:

- passed on or renamed; keys of a sort, group-by, distinct or window; join keys and
  concats if the columns on all sides can;
- expressions that give such values again: `shift`, `fill_null`, `coalesce`, `when`, the
  smallest, largest, first and last, also over a window (of dates also running). Other
  values among them must be such columns or plain constants: a `datetime.date`, or a
  `Decimal` with the digits after the point that the column has (`Decimal("0.00")`
  among hundredths, not `Decimal(0)` or `Decimal("-0.00")`, which would show);
- comparisons, `between`, `isin`, `is_null` and `is_not_null` with such values, `count`,
  `n_unique` and `rank`. A decimal column is also compared with a whole number or a
  `Decimal` of other digits, if the column's type holds the value. Beside a float, `<`,
  `<=`, `>`, `>=` and `between` take the decimal next to it that answers the same:
  Python compares the two exactly, and the float 0.05 is a little more than 0.05, so
  `discount >= 0.05` is `discount >= Decimal("0.06")` for hundredths;
- casts: of dates to timestamps or text, of decimals to NumPy floats
  (`backends/arrow/decimals.py`: the nearest float, as `float(Decimal)`; Arrow's own
  cast is off in the last bit for 13% of values);
- the functions under `.dt`: `dt.date` gives the dates, any other works on a cast to
  `datetime64[s]`, the timestamp at midnight;
- sums, differences, products, negations and absolute values of decimals, and their
  `sum` and `mean`, as far as the digits go (below).

Two decimal columns meet (a comparison, `coalesce`, a join key, a concat) only if their
Arrow types are equal: Arrow has no type for both in every case.

**A missing value** is where the two differ: `missing != day` is True for objects and
missing for Arrow. A filter takes a missing result for False, so `==`, `<`, `<=`, `>`, `>=`
under "and" and "or" stay as they are there. Any other condition is completed on the spot
(`fill_null`, with True for `!=`, and a cast to a NumPy bool), so what follows, such as a
negation or a sum, is the same as for objects. A rank becomes `float64` in the same way,
and `is_null` a NumPy bool outside a filter.

**Arithmetic on decimals.** Python's `Decimal` keeps 28 digits and rounds beyond them;
an Arrow decimal keeps 38, and the type of a result has room for the digits of both
types (`decimal128(15, 2)` times itself is `decimal128(31, 4)`), so a third factor would
not fit. The analysis therefore follows the smallest and the largest value that each
column and each result can have, as whole numbers of the last place. They start from
the statistics in the files' footers (`ParquetSource.decimal_extremes`), or from the
digits of the type for a file without them. Before `+`, `-` or `*` each operand is cast
to the digits its values have, and a result stays Arrow if

- its largest value has at most 28 digits, so Python would not round it either;
- the other operand is such a column or result, a whole number or a `Decimal` with all
  its digits written (`Decimal("1.5")`, not `Decimal("1E+2")` or `Decimal("-0.00")`);
- a product cannot be a zero below zero (`Decimal("-1.5") * Decimal("0.00")` is
  `Decimal("-0.000")`, which Arrow does not have): one side is never zero, or the other
  never below it.

The result is a value like a column's for all the uses above, with its own Arrow type.

A `sum` stays Arrow if the values have at most 19 digits: fewer than 2**63 of them add
up within 38. The pass puts a projection above the aggregate or window, which makes the
objects' result of it: the whole number 0 where no value was there, and for a `mean` the
float nearest to the sum, divided by the count (a count added next to the sum).

Any other use makes the column objects from the read on: a difference of dates, a
comparison with text, an index; for decimals a division, a power, arithmetic with a
float or with a column of whole numbers, `==`, `!=` or `isin` with a float, a running
sum, a cast to text. The analysis runs for dates and then for decimals, each
twice: first to find the columns, then to rewrite the expressions. `held_in_arrow` also
returns the declared types, to which the result is converted. It does nothing if another
column's type would change, for `optimize=False`, a `dtype_backend`, `preserve_index`
and distributed runs. `sink_parquet` writes the held columns as they are, so a decimal
column keeps the type it has in the file read.

### First Groups Under a Limit

`group_by(...).agg(...).head(k)` without a sort gives the k groups that appear first.
`FirstGroups` (`planning/first_groups.py`) runs the first 65,536 rows of the table to see
which these are, picks the key whose values leave out most rows, and adds
`key.isin(values)` below the group-by. Rows of other groups may stay: they come after the
first k. For `distinct().head(k)` the first rows are the whole input, if they have k
different ones.

It is not one of the passes above, because its plan holds values of the table: the
optimized plan is kept between calls of `collect`, and a NumPy column may be written in
place between them. So `collect` runs it each time, after the kept plan and before the
physical planner. `explain()` does not show it.

Left alone: tables below 2^20 rows, sorts or joins between the group-by and the table,
more than 1,000 groups, keys that are computed or may be NaN, `preserve_index=True`, and
keys whose first groups hold more than a quarter of the rows (`SearchPhrase` in
ClickBench, where most texts are empty).

ClickBench q18, 10M rows, 4 threads: 230 ms before and 95 after from files, 112 and 24 in
memory. `select("UserID", "SearchPhrase").distinct().head(10)`: 315 and 14 from files, 197
and 5 in memory.

### Files Read Once

A query often names a file twice. Not a pass: at the end of physical planning
(`physical/scan/shared_reads.py`) Parquet scans with the same filter share a read, where one
of them has the columns of the others and at most twice their bytes. The first to run
reads and the last drops the columns. Only for scans that are read in one piece and fit
a share of the memory budget; batches are not kept.

TPC-H over Parquet at scale 10: q21 3.1 to 2.0 s (peak 4.4 to 3.3 GB), q17 1.4 to
0.9 s (2.7 to 1.7 GB), q18 1.2 to 0.9 s.

Aggregates of one file under different filters (`planning/one_read.py`): TPC-DS q9 takes
15 averages and counts of the same three columns, each of another range. Where each
column would be read 1.5 times or more on average, row groups that a filter rules out
not counted, the filters stay above the scans, which then are alike and share a read.
Only below aggregates, and if the columns fit the budget. TPC-DS at scale 1 on 4 cores:
q9 521 to 183 ms, q28 356 to 108, q44 144 to 109.

The small files that the joins of a query take whole are read side by side before its
pipelines run (`engine/small_reads.py`): most of such a read is work that no other thread
helps with. All 99 TPC-DS queries at scale 1 take 3 to 4% less, some 15%.

### Repeated Parts of a Query

Before the physical plan is made, `planning/` looks for parts that are the same whatever
their columns are called. `numbering.py` gives equal rows and equal columns the same
number, so that two copies of a subquery are found by their numbers.

- `repeated_subplans.py`: a group-by, a distinct, or a semi or anti join that a query has
  several times runs once, and different aggregates of the same groups are computed
  together. Not inner joins: their rows would be held for all readers (TPC-DS q23 and
  q70 became slower). No semi joins under a memory budget.
- `totals_in_one.py`: totals of the same joins that differ in the conditions on one table
  (TPC-DS q88 counts eight half hours) are taken in one pass, which reads the rows that
  meet any of the conditions, with a column for each that tells which do. Only if the
  joins leave few rows: each total asks for its condition in all of them. Conditions on
  the large table itself are not put together (q9 took four times as long).

- `shared_right_sides.py`: a group-by that only semi or anti joins read, two or more of
  them, for the rows that these are asked about. TPC-DS q23 counts how often each item was
  sold on each day, 14 million groups, and asks for the items of 14 thousand catalog and
  web sales. The semi joins come after the inner joins that drop rows, whatever they are
  estimated to keep themselves, and the tables of the group-by are cut to the keys that
  their left sides have then. The rules are those of `SemiJoinSides`: a 20th of the rows
  of the table at most, and half of its keys. Not under a memory budget, for the left
  sides are held. With the sums by customer done before the joins (`EarlyGroups`), q23
  takes 850 ms instead of 1,700, and 1,550 instead of 2,680 from Parquet (DuckDB 1,430 on
  its own tables).

What is run once for several readers gives its rows in any order if none of them shows it
(`row_order.nodes_in_any_order`, `PhysicalCachedSubplan.any_order`): the 2.3 million groups
of TPC-DS q65 are not sorted by their first rows.

TPC-DS at scale 10 in memory, 4 threads, ms: q88 510 to 135, q65 920 to 595, q9 570 to
440, q44 158 to 105, q90 68 to 50. The search takes 2% of the time to plan.

### Keys of a Joined Table

TPC-DS q11 adds up what each customer paid, by eight columns of the customer. With a
first group-by by the customer's number the texts are looked up and compared once for
each customer and year, not for each sale. `EarlyGroups` does so from 300,000 rows
(below that the second group-by takes longer), and if there are 4 rows or more for each
first group. The numbers of customers and of days do not tell that: a customer buys
twelve things at a time. So `optimize/repeats.py` looks at 8 blocks of 512 rows of the
large table, or the first rows of a file, and counts the rows that differ from all
before them in their block. That takes 1.5 to 3 ms once for each table. The joins after the first
group-by have to be with whole tables: how many rows a filtered one drops is a guess
(TPC-H q18 took 55 ms instead of 35).

Keys that are numbers are cheap to compare, but looking them up for each row takes longer
than adding up by the number that the table is joined by, which has a place of its own in
an array. Here there have to be 20 rows for each first group, or 8 if there are at most a
million groups; and from a file, whose rows are grouped in batches, at most 150,000
groups by several numbers. Not where other joins come first: a chain looks one more key up
in less time than the rows of the chain are grouped. A mean is made of a sum and a count,
which are grouped early like others; integers are added as floats, rounded where they
are too large for one (`Cast.rounds`: Arrow refuses to otherwise). Sums over the 28.8 million store sales of TPC-DS at scale 10,
in memory and from Parquet, ms:

| by | before | after | DuckDB | Parquet before | after |
|---|---|---|---|---|---|
| brand | 760 | 125 | 275 | 960 | 340 |
| brand, the mean | 840 | 125 | 270 | | |
| brand, class, category | 1,300 | 130 | 190 | 1,440 | 380 |
| year | 300 | 116 | 197 | 470 | 300 |
| birth year of the customer | 430 | 270 | | 610 | 460 |

A distinct of texts (TPC-DS q38, q87) is done by the customer's number first, from
20,000 rows. Dates and texts of the other small tables are left out there too: the rows
are told apart by the key of the day, and the date is joined again to those that are
left.

TPC-DS at scale 10 in memory, 4 threads, ms:

| | before | after | DuckDB |
|---|---|---|---|
| q11 | 1,980 | 1,170 | 1,110 |
| q4 | 2,850 | 1,880 | 1,690 |
| q74 | 1,190 | 805 | 460 |
| q38 | 1,030 | 595 | 560 |
| q87 | 1,000 | 700 | 600 |

### Join Order

`row_order.joins_in_any_order` finds the joins whose order of rows no result shows: those
below a sort on all keys of a group-by, below aggregates of the whole frame, in the
right side of a semi or anti join, or marked with `Join(..., any_order=True)`, as SQL
may do. A block of such joins is a list of tables and of classes of equal columns, so
that `a = b` and `b = c` also joins `a` with `c`. Filters between the joins go to the
first join that has their columns, selections to the tables. A filter above all joins
goes along if none is between them (TPC-DS q65 keeps 8% of the rows before it joins the
texts of the items). Beside others it stays: it takes a chain of joins apart, which costs
more than it saves where it keeps most rows (q72).

A join costs the rows that it leaves and three times the rows that go into a table of
keys (the smaller of its right side and its result). From each table one order is
followed that takes the table that leaves the fewest rows next. An order that does not
start with the largest table counts twice. The written order stays unless another costs
less than 0.9 of it, and always if no table has 50,000 rows. The numbers were found by
timing all orders of the joins of TPC-H and TPC-DS: the orders taken are within 3% of the
best ones.

A table joined by several keys that two earlier tables both have, such as catalog sales
by the customer and item of store sales or of their returns, takes them from the shorter
one. A chain of joins then cuts it to the keys of that one before it builds a lookup
(ARCHITECTURE.md, "What a Chain of Joins Skips"; TPC-DS q17, q25, q29).

What the estimates must get right, each found by a query that became slow:

- Rows that a key matches: only the part of a table of dates that lies in the years of
  the sales counts. A filter may leave rows inside that part or spread over all, so the
  geometric mean of both is taken.
- Joins on several keys: no more combinations than a side has rows.
- The groups of a chain of joins: from the rows of the chain, which may be many more than
  its smallest table has (`join_reorder.rows_of_joins`; TPC-DS q65 expected 359 groups of 2.3
  million). `SemiJoinsLater` still takes the lower number, as with the right one TPC-DS
  q23 computes a group-by twice that two semi joins could share.
- An OR above several joins implies a filter for each table. It is only added once, or
  its share is multiplied several times.
- A join that keeps more than 0.8 of the rows is taken to keep them all: the counts of
  distinct values come from samples.
- An anti join keeps at least a fifth: that all keys match cannot be told from a sample.

### Estimates

`column_statistics(name)` tells about how many distinct values a column has, its
range and its missing values. A frame in memory is
sampled: if all values are equally frequent, `n` rows of the sample show
`d * (1 - exp(-n / d))` of `d` values, which is solved for `d`. A Parquet file answers
from its footers, which do not count distinct values: whole numbers are taken to
have as many as their range is wide, if that is no more than the rows. Texts have about
as many as the list of values that Arrow gives for a row group (the most of three, not
read if it takes more than 64 KB; `distinct_texts`). That one quarter's name keeps 1 in
800 days, not 1 in 10, lets TPC-DS q17 join the days before the returns. Joins and
concats pass the statistics of their inputs on, a group-by those of its keys. A column
moved by a constant (`week - 52`), or with a constant for some rows, has those of the
column (`computed_statistics`). A group-by leaves as many rows as its keys have
combinations, each taken to hold as many rows as the others. They only choose between plans that
give the same rows: SQL joins the tables of TPC-DS q72 in another order with them
(over 13 GB before, 0.9 GB now, from files at scale 1).

Times, dates and durations count in seconds (`as_number`), so that `day >= '2001-01-01'`
is estimated from the histogram like a comparison of numbers. The bounds that one column
has in a filter are taken together: `BETWEEN` keeps what lies between them, not the
product of both shares. So are lists of its values: `year IN (2001, 2002) AND (year = 2001
OR year = 2002)` keeps two years, not two of two hundred times two of two hundred. The
sample leaves out missing values and stays in the storage of
the column. A column costs about 1 ms the first time that it is asked for: numbers are
sorted once for all that is asked, and texts hashed where they lie
(`backends/arrow/text_hashes.py`).

### What Planning Costs

The 99 TPC-DS queries take 0.9 s to translate from SQL (0.24 of it in `sqlglot`),
0.55 s to optimize and 0.14 s to plan physically, of 10.6 s in all (December 26, 2026;
1.4 and 1.0 s before). What was left out is work done again: types of columns and
calls ([TYPE_SYSTEM.md](TYPE_SYSTEM.md)), where the columns of a join come from
(`build_join_column_mapping` keeps it with the join, so it must not be changed),
whether missing values may hide (`may_hide_missing`, kept per node), how many rows a
node has (`estimate_row_count`, also kept per node), and column labels
(`types.column_names`: labels of `str` type are converted from Arrow each time).
`JoinReorder` (0.09 s) and `ProjectionPruning` (0.07 s) are the slowest passes.

The first query on a table costs more, as its columns are looked at then. With all tables
at scale 10 new to each query, planning the 99 took 4.2 s until December 28, 2026, and
2.1 s since (0.6 s when asked again). Timings of repeated queries do not show this.
Translating looks for missing values too, each time, because a NumPy column can be written
to: 0.23 of 0.79 s before, 0.09 of 0.61 s now. `sqlglot[c]` saves another 0.12 s.

The first run of all 99 (scale 10, in memory, 4 threads, one run on new tables each) took
18.7 s, DuckDB 17.2 s; the best of three runs 14.9 and 16.5 s. Of our 3.9 s between the
two, 1.5 are planning, half a millisecond for each column looked at. In the
queries looked at, most of the rest was the system handing out memory for the first time,
which no other allocator or setting of Arrow's changed. Filters on texts were the one part
to save: columns are coded faster now (`codes_of_texts`), and six queries (q7, q26, q27,
q48, q85, q91) take 15 to 32% less the first time. The total stays within the noise.

## explain()

```python
ldf.explain()  # logical plan, optimized (default)
ldf.explain(optimized=False)  # plan as written
ldf.explain(format="tree")  # text | tree | json
ldf.explain(physical=True)  # physical plan, marks [BREAKER] nodes
```

JSON output is stable enough for tooling; the physical form shows pipeline
materialization boundaries and chosen backends.

## Testing

- Per-pass unit tests: `tests/lazy/test_optimize.py` (175 cases)
- **Equivalence tests**: `tests/lazy/test_optimizer_equivalence.py` runs
  query corpora with optimization on/off and physical planner on/off and
  asserts identical results — including NaN/NA semantics and column order.
- Plan-quality regression: `benchmarks/bench_optimizer_quality.py` asserts
  expected structural effects (filters fused, TopK conversions, nodes
  reduced) so refactors can't silently disable a pass.
