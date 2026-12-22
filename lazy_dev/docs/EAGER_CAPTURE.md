# Compiling eager pandas into lazy plans

Question (2026-12-21): can existing eager pandas code be compiled, effectively,
into the logical plan that `pandas.lazy` builds?

**Short answer: yes for the common shape of pandas code (method chains and
straight-line scripts over a few frames), with three conditions.** The plan
layer already has what capture needs (index carried as columns, a "stable"
order contract, schema resolved at every step, a physical engine that beats
eager 1.5-4.7x on the captured programs below). What decides whether it is *effective* is
not the plan: it is (1) which answer capture promises when lazy and eager
disagree, (2) eager's index, and (3) how often user code forces a result.
The first prototype was about 460 lines of proxies, with no engine changes.

This revisits "Direction 1" of [ADOPTION.md](ADOPTION.md) with the engine as
it is now and a running prototype; the design there still holds, the findings
below sharpen it.

> **Status, 2026-12-21: first version built** in `pandas/lazy/capture/`, with
> contract 2 of section 3.1. Section 0 says what it does. Sections 1 to 6 are
> the study that led to it; their numbers are the throwaway prototype's.

## 0. The first version

```python
from pandas.lazy.capture import capture, Capture

@capture                      # DataFrame arguments in, ordinary results out
def report(orders, customers): ...

cap = Capture()               # or by hand
df = cap.frame(orders)        # looks like a DataFrame
pd = cap.pandas               # pandas module functions that take captured frames
print(cap.report())           # the lines that ran something, why, and the time
```

Layout: `rows.py` (plans, the index, reuse), `proxies.py` (DataFrame, Series,
group-by), `session.py` (entry points). It uses the lazy API and plan nodes;
nothing in the engine imports it.

`cap.pandas.read_parquet` reads a file as a scan, and `Capture(workers=...)` runs
the queries over it on several workers: see "Code written for eager pandas" in
[DISTRIBUTED.md](DISTRIBUTED.md).

How it works:

- **Fails closed.** A method plans only the arguments it declares. Any other
  argument, type or refusal by the planner runs real pandas and is reported.
- **Rows and columns are separate.** Frames and columns made from the same
  `Rows` are aligned, so they combine. Assigning a column never overwrites the
  stored one, so a mask or column taken earlier keeps its values.
- **The index is never the engine's.** Labels are ordinary columns, a source's
  too, so an index of any type keeps it, and index levels serve as group keys.
  Queries that do not return labels run on a plan without them, so numbering
  rows after a merge does not block filter pushdown. The plan with labels is
  made only when asked for.
- **Views share statistics.** Capture hands the engine Copy-on-Write views, and
  the engine samples columns once per DataFrame object, so views are registered
  with the samples of the user's frame.
- **Reuse.** The first result over some rows runs as one plan. The second one
  computes those rows once, only the columns it reads, and keeps them while a
  proxy can still use them. This needed no engine change.

Best of three, 5M orders and 250k customers, 4 cores:

| Program (`lazy_dev/capture/run_capture.py`) | Eager | Captured |
|---|---:|---:|
| `revenue_by_status` | 245 ms | 136 ms |
| `top_segments` | 766 ms | 116 ms |
| `projection_heavy` (ties in another order) | 164 ms | 39 ms |
| `with_scalar_branch` | 198 ms | 63 ms |
| `uses_unsupported` (pivot in eager) | 328 ms | 316 ms |
| `filter_after_groupby` | 166 ms | 78 ms |
| `several_results` | 773 ms | 493 ms |

Small frames are slower: at 100k rows 2 of the 7 are no slower captured, and at
1,000 rows a program costs a few milliseconds more (up to 20 ms). There is **no
size cutoff**: running small frames in eager would make a result's type depend
on the number of rows, which contract 2 rules out.

Known limits:

- Functions called through the real `pandas` module (`pd.concat`, `pd.merge`)
  raise on a captured frame; use `cap.pandas`, where `isinstance(df,
  pd.DataFrame)` is true too.
- Not planned yet, so they fall back: functions of a group that do more than
  reduce and compute (below), `transform` with `first`, `last`, `median` and
  `nunique`, a rank by order of appearance or that ranks missing values, several
  quantiles at once, `dropna=False` when categorical, object or Arrow float
  keys may be missing, joins on several index levels, `Grouper` and tuples as group keys,
  list aggregates of several columns, unsorted groups for every category,
  tuples or dates as column labels, `map` with a function
  or more than 32 entries.
- An eager DataFrame's own methods do not accept a captured frame
  (`eager.merge(captured)` raises). Results of a fallback are captured again.
- Kept rows use memory that eager would have used for its intermediates.

Tests: `pandas/tests/lazy/test_capture.py` runs programs on 7 kinds of frame
(NumPy, missing values, masked, Arrow, own labels, duplicate labels, empty), and
random programs (`CAPTURE_SEEDS=600` for a long run).

### TPC-H and ClickBench written in eager pandas

`lazy_dev/capture/queries_tpch.py` and `queries_clickbench.py` hold the 22 and
43 queries as ordinary pandas code, not written for capture.
`run_benchmarks.py` runs each one eager, captured, and as the lazy query written
by hand for `lazy_dev/benchmarks`. All 65 captured answers equal eager's (7
ClickBench ones up to the choice or order of ties), and eager's equal the
hand-written ones. In memory, 4 cores, best of 3:

| | Eager | Captured | By hand |
|---|---:|---:|---:|
| TPC-H SF-1, total | 9,839 ms | 833 ms | 625 ms |
| TPC-H SF-1, geometric mean | 231 ms | 34 ms | 25 ms |
| ClickBench 2M rows, total | 11,133 ms | 2,386 ms | 1,721 ms |
| ClickBench 2M rows, geometric mean | 89 ms | 33 ms | 25 ms |

The machine was slower than for the times quoted below (by hand 459 and 1,862
ms then), so compare across a row.

One query, TPC-H q20, still calls eager (`.iloc[0]` and `.unique()` on small
results). What is left between captured and by hand:

- **A scalar has to be computed at once.** `df["x"].sum()` returns a number, so
  its query runs before Python reaches the next line. A stand-in that waits is
  not a number: `pd.DataFrame({"s": [total]})` would store the stand-in. So the
  first total looks ahead instead (`ahead.py`): it reads the caller's source
  from the call on, as far as the code runs straight, and computes the totals it
  finds there over the same rows in the same query. The later calls find their
  values kept. The source is only a hint about what to compute: without it, or
  when it misleads, the answers are the same and a query more or less runs. A
  join with four totals over it takes 56 ms instead of 163 (eager 230).
  `sum(x + c)` of int64 also comes from `sum(x)` and `count(x)` (q30, 90 sums:
  522 to 13 ms). Totals in different branches, loops or functions are still a
  query each.
- **Row labels of top rows**, see below: up to 60 ms on ClickBench q40, which
  counts rows ahead of ten long texts, 10 to 30 ms on q15, q33 and q35.
- **Plans written in another order.** TPC-H q9, q16 and q20 join in an order the
  optimizer keeps and that costs 25 to 35 ms each.
- 1 to 5 ms a query for building the plan, and about 1 ms for each small query.

TPC-H q9 and q10 are 1.7 times the hand-written time. q9 joins in the order it
is written. q10 was 3 times: it labels 20 rows of 38,000 groups, and finding the
groups ahead of them key by key took 40 predicates in the engine for 20 rows
(now Python's `bisect`, 22 to 2 ms); the engine also gathered columns twice for
two selections in a row (now merged). The others were gaps in the engine, now closed: a selection of columns between joins hid the chain of joins
(`optimize/project_lift.py`; q3 69 to 36 ms, q7 60 to 24), and a semi join
hashed all of a large right side (`optimize/semijoin.py`; q4 50 to 26). The
last needs the values of `isin` to keep their column's name.

`between` is planned as two comparisons, as eager computes it, which
the engine's filters run fast (q6 30 to 10 ms, q7 100 to 66).

**Top rows of a group-by.** Eager's `groupby` sorts by its keys, and the row
labels after `reset_index` are positions in that order. So a top 10 by count
used to sort every group for the labels of ten rows (q35 677 ms, q40 616). Now
`Rows.groups` keeps the unsorted groups. No two have the same keys, so sorting
by count and then the keys gives eager's rows, ties included, and the label of
a row is the number of groups whose keys come before its own, which is a count
per row kept (q35 202 ms, q40 around 240). It applies from 20,000 groups and up
to 64 rows, with integer, text and time keys; others
sort as before unless the keys ahead of them tell the kept groups apart. The
places are counted on the groups in memory, for all kept rows in one pass a key.

`isin` with another column's values is planned as a semi or anti join when it
filters, and as a flag from a left join elsewhere. Missing values match each
other in eager and in no join, so a query first checks for them where both
sides may have some.

### Ranks, running values and joins on an index

Planned per group: `rank` (average, min, max, dense; up or down; `pct`),
`cumsum`, `cumprod`, `cummin`, `cummax`, `shift`, `diff`, `cumcount`, their
names in `transform`, `quantile` of one value, and `value_counts`. On a column:
`rank` and `quantile`. On a frame: `join` with a table's one-level index, by a
column (`on=`) or by the labels.

2M rows, 100,000 groups, best of 3 (one call, so nothing to fuse):

| Call | Eager | Captured |
|---|---:|---:|
| `groupby(k)[v].rank()` | 855 ms | 549 ms |
| `groupby(k)[v].rank("min")` | 809 ms | 564 ms |
| `groupby(k)[v].cumsum()` | 71 ms | 95 ms |
| `groupby(k)[v].shift()` | 98 ms | 123 ms |
| `groupby(k)[v].quantile(0.9)` | 101 ms | 113 ms |
| `groupby(g)[w].value_counts()`, 50,000 pairs | 105 ms | 71 ms |
| `join(dim, on=k)` | 36 ms | 77 ms |
| filter, `join(dim, on=k)`, `groupby(g)[p].sum()` | 63 ms | 40 ms |

Apart from rank and the counts, these calls alone gain nothing from a plan. They
are planned so that what comes before and after them stays one plan.

Two eager answers are not copied: `value_counts` per group orders equal counts
by an unstable sort (capture: by order of appearance), and an inner join names
the index only when the left frame is empty (upstream record P26 and P27).

### Functions of a group, and keys from outside the frame

`agg`, `apply` and `transform` take Python functions, which eager calls once per
group. Capture calls the function **once**, with a stand-in for the rows of a
group (`capture/udf.py`). Its reductions become aggregates of the plan, and the
arithmetic on them is computed after the group-by:

    groupby(k)["v"].agg(lambda s: s.max() - s.min())
    groupby(k).apply(lambda g: (g.v * g.w).sum() / g.w.sum())
    groupby(k).apply(lambda g: pd.Series({"a": g.v.sum(), "b": g.w.mean()}))
    groupby(k)["v"].transform(lambda s: (s - s.mean()) / s.std())

| 2M rows, 1,000 groups, best of 3 | Eager | Captured |
|---|---:|---:|
| `agg(max - min)` | 129 ms | 47 ms |
| `apply(weighted mean)` | 291 ms | 63 ms |
| `apply` giving a Series of two values | 279 ms | 52 ms |
| `transform(z-score)` | 343 ms | 92 ms |

Whatever would read a value (a branch, `len`, `float`, `round`, `isinstance` of a
result, a NumPy function other than `sum`, `mean`, `min`, `max`, `sqrt`) and
any method not listed marks the trace as failed, also when the function catches
the error; eager then runs it as written. `isinstance(s, Series)` is true of the
stand-in. Two things differ from eager: a function with side effects has them
once, and with no groups at all the result has the shape it would have with
some (eager gives back the columns of the frame).

Group keys may be arrays, a Series, a function or dict of the labels, or a list
of one value per row. They are stored beside the frame's columns as a new
source, so a filtered frame is computed first. That alone is no faster than
eager (22 against 23 ms, and 26 against 16 for a mean).

### Groups without rows, missing keys, and options

- `observed=False`: the plan builds all categories, crossed with the values of
  the other keys that occur together, and joins the aggregates to them. Groups
  without rows get what eager gives them (0 for a sum or count, 1 for a product,
  missing for the rest). Integer sums pass the join as masked integers, so they
  stay exact.
- `dropna=False`: the engine leaves out missing keys, so such a key is grouped as
  two columns, whether it is missing and a value without gaps. `duplicated` and
  `drop_duplicates(keep=...)` compare rows the same way.
- `value_counts` with `normalize`, `sort`, `ascending` and `dropna`, on a column
  and per group; `set_index` with `drop` and `append`; `df[2:5]` on a default
  index; `group_keys`; `map` with a dict of up to 32 numbers or texts. Integers
  that `map` gives are floats, since a value may be missing from the dict.

On 2M rows, one call at a time:

| | Eager | Captured |
|---|---:|---:|
| `drop_duplicates([a, b])` | 123 ms | 96 ms |
| `drop_duplicates([a, b], keep="last")` | 138 ms | 84 ms |
| `duplicated(a, keep="last")` | 21 ms | 32 ms |
| `groupby(category, observed=False).sum()` | 11 ms | 25 ms |
| `groupby([int, category], observed=False).agg([sum, max])` | 81 ms | 77 ms |
| `groupby(float, dropna=False).sum()` | 94 ms | 120 ms |
| `groupby(float, dropna=False).cumsum()` | 88 ms | 54 ms |
| `groupby(int)[text].value_counts(normalize=True)` | 111 ms | 70 ms |
| `value_counts(normalize=True)` of a text | 28 ms | 37 ms |
| `map` of 20 texts to integers | 471 ms | 146 ms |

Computed keys of a window are first stored as columns (`Rows.as_column`): the
engine's own window code takes plain columns only.

`pipe` hands the stand-in to the function, so the steps inside are captured.

### pandas' own tests through capture

`lazy_dev/capture/shadow.py` is a pytest plugin. Each DataFrame, Series and
group-by call that a test makes runs as always, then once more through capture,
and the answers are compared (usage in its docstring). Over the group-by, merge,
indexing and method tests, 117,000 calls:

| | First run | Now |
|---|---:|---:|
| Planned, same answer | 30,539 | 48,265 |
| Planned, lazy's type | 1,083 | 206 |
| Planned, ties in another order | in the row below | 9 |
| Planned, another answer | 625 | 118 |
| Planned, raises | 268 | 24 |
| Handed to eager pandas | 86,915 | 50,548 |

Of the 118, 64 run under a non-default missing-value option that capture does not
read, 28 are the index type of keys that are all missing, 20 are equal shares in
another order from `value_counts` (P27), three are lazy's type for a bool column with missing values, two are
grouped float sums rounded another way, and one is a DataFrame subclass. The 24
come from the plugin (a column added after the group-by was made).

The counts say what pandas tests, not what users write: half or more of the
fallbacks are group-by calls. About 230 tests fail
under the plugin itself; without it all pass.

### The user guide as a test (2026-12-22)

`lazy_dev/capture/doc_examples.py` runs every example of the user guide, the
cookbook, the tutorials and the comparison pages twice, with pandas and with
`Capture().pandas`, and compares after each statement (15 s; `scale` takes four
minutes, by name only). These are what no benchmark shows: frames that are
changed in place, classes that are called or asked about, functions that make
frames of their own.

The first run: 4,116 statements, 42 raised through capture alone and 16 gave
another answer. Fixed: operators without a method on the stand-ins (`-df`,
`^`, `divmod`), `del`, `pop` and `insert` (which changed nothing), `a += b`
(other names of the object did not see it), `df.index.name = ...`, `flags` and
`attrs`, `pd.DataFrame.from_dict` and `isinstance(x, pd.DataFrame)`, functions
that return captured frames to eager pandas, arguments of eager `.str` methods.
A Series that is made on its own is now planned.

What is left differs by contract (order of ties, lazy's types) or cannot be
seen: a function imported straight from pandas (`from pandas.api.types import
union_categoricals`) gets the stand-in. `pd.api.types.union_categoricals` works.

Statements without a fallback went from 2,764 of 4,116 to 3,335 of 4,083 (the
count now leaves out `scale`). Part of that is a change of what counts: a step
that touches a few rows, or writes into them, of a frame whose rows are ready
has no plan to stop, and eager does it at once. `report()` calls it `direct`,
and 257 of the statements have one. The same step on a planned frame stays a
`fallback`.

Planned since:

- **Rows by label or position.** `loc`, `iloc`, `at`, `s["a"]`: the column half
  of a key is a selection; a single label or a list of them becomes a filter on
  the labels, once per frame (`groupby(...).sum().loc[77]` reads one group). The
  second lookup computes the whole result and reads from that.
- **Whole-frame totals**, `agg` with a list of names and `describe`, in one query.
- **`query` and `eval`** (`query.py`), **`replace`**, `where` and `mask` of
  frames, `cumsum`, `shift`, `diff`, `clip`, `ffill` and `bfill` of frames.
- **`concat`** (`concat.py`) of rows with their labels, `keys`, columns that
  differ, and columns side by side.
- `reindex` of columns. Of rows it stays eager: it needs the index at hand, and
  then a take is fastest.

Single calls on 2M rows, eager and captured ms: `query` and a sum 31 and 4,
`concat` and a group-by 90 and 49, one group of a group-by 48 and 16, text
`replace` 38 and 13. Slower than eager, in the engine: `describe` 131 and 309
(each quantile partitions again), plain `concat` 38 and 109 (copied twice), mean
of three columns 8 and 17, frame `where` 25 and 42.

Checks: 4,900 random programs with 11 new kinds of step, and pandas' own tests:
same 52,763, wrong 138, before `replace` with a missing value was cut back to
NaN (13 of the 20 new ones came from it). 3 are generators that the comparison
itself uses up, the rest are types.

Still without a plan, in statements out of 4,083 (one can count twice):

| what | statements | pages |
|---|---|---|
| the rest of group-by | 72 | 5 |
| categories | 69 | 13 |
| own functions (`apply`, `transform`, `map`) | 54 | 10 |
| the rest of `.str` | 50 | 4 |
| `stack`, `pivot`, `melt`, `.T` | 46 | 11 |
| the rest of `replace` and `where`, `interpolate` | 45 | 6 |
| `resample`, `Grouper` | 39 | 8 |
| `rolling` and the like | 37 | 3 |

### Typical scripts, and going on after a fallback (2026-12-22)

`lazy_dev/capture/typical_scripts.py` has 19 short scripts written as people
write pandas: cleaning, monthly reports, time series, features for a model. It
compares the answers, times both sides and lists the lines that left the plan.

All 19 answers were equal at once, but captured code was slower on every script
(300K rows, total ms: eager 1,813, captured 2,604). The usual pattern is
`df["d"] = pd.to_datetime(df["d"])` on a planned frame. The plan ran for the one
column, the result was "a column of other rows", so the plan ran again for the
whole frame, and all that followed started from a DataFrame.

Now the plan goes on:

- **`Rows.attach`** puts a column that eager pandas computed beside planned
  rows, as a plan node (`Beside`) whose slot keeps the column. The other columns
  are still computed only when a query reads them. It serves `df[x] = ...` with
  anything eager takes (eager aligns it with the labels), operators on a Series
  with the same labels, and keys of `Series.groupby`.
- **`Rows.compute`** computes all columns before a step in eager pandas, when the
  plan has a sort, join or group-by to repeat. Not over a file or a filter,
  where a column that nobody reads would cost more, and not on workers.
- A query that only picks columns of kept rows no longer goes to the engine,
  which copied them.

And planned: `pivot_table` with one named aggregate (the engine computes the
cells, eager lays them out), `head` of a group-by, `numeric_only=True`, a frame
minus or divided by its own totals, several quantiles, `diff` of times and
`cumsum` of true and false within groups, `map` with a small Series, `str.title`,
`capitalize`, `lstrip` and `rstrip`. Up to 32 values given to `isin` are compared
rather than joined.

| rows | eager ms | captured ms | captured / eager | before |
|---|---|---|---|---|
| 300K | 2,097 | 2,656 | 1.27 | 1.44 |
| 2M | 15,519 | 14,253 | 0.92 | not measured |

So these scripts take a quarter longer at 300K rows (44% before) and 8% less at
2M. They have little for an optimizer to do: most of the time is one pass over
one column (`to_datetime`, text to numbers) that both sides make. What is left on
capture's side, at 2M rows: `nunique` of eight columns 890 ms against 520, sorts
by a time and another key (the engine factorizes times), and `rolling`, `ffill`
and `resample` within groups, which stayed eager (they have plans now, see below).

With the engine thread's fixes of the same day (window keys renamed past a sort,
aggregates of several columns side by side) the ratio at 300K rows is 1.18.

Checks: 2,800 random programs with 9 new kinds of step; pandas' own tests: same
52,974 (52,763 before), wrong 126 (138), one of them since fixed; user guide: 3,343
of 4,083 statements without a fallback. TPC-H 920 ms and ClickBench 2,657 ms
captured, as before within the noise.

### The report (2026-12-22)

`cap.report()` lists the caller's lines that ran a query or eager pandas, the
longest first, each with its time, what ran and why (`lines.py`). From the script
`monthly_sales`:

```
   403.4 ms  in all: fallback 8, run 5, direct 5
   163.3 ms  typical_scripts.py:103  df["amount"] = df["amount"].str.replace("$", "").astype(float)
             fallback  Series.astype: astype from str
             run       Series: result needed
             direct    DataFrame[] =: the rows were ready
```

A line's time includes the queries that a fallback needed first: here most of it
is the `drop_duplicates` of an earlier line. Functions of the pandas module, such
as `pd.to_datetime`, are recorded too when they are given captured objects; they
were not before. That takes the user guide from 3,343 statements without a
fallback to 3,331.

### Bins of time (2026-12-22)

`df.resample(f)`, `df.groupby(k).resample(f)` and `pd.Grouper(key=, freq=)`
(`bins.py`). Beside other keys a Grouper is an ordinary key, `dt.floor`. Alone,
and in `resample`, eager also gives the bins without rows. So the engine reduces
each bin to one row, a cell, and eager runs the same call on the cells: `sum` of
sums and counts, `mean` of means. It fills the gaps and gives the index.

Planned where the bins divide a day (`h`, `15min`, `D`; eager counts from the
first midnight, the engine from 1970), start and are named on the left, and hold
times without a zone. Not planned: `first` and `last` (by time in eager, not by
row), `W`, `ME`, other origins, `ffill` and `interpolate` of a resampler. The
index keeps its `freq` where some times are missing, which eager's loses.

2M rows, eager and captured ms: hourly mean 188 and 74, daily sum 149 and 65,
hourly mean in 10 groups 300 and 143, an hourly Grouper beside a key 417 and 150.

### Windows of a number of rows (2026-12-22)

`rolling(n, min_periods)` of a column, a frame or a group-by, then `sum`,
`mean`, `min`, `max`, `std`, `var`, `median`, `count` or a list of them
(`windows.py`); also inside a function given to `transform`. `ffill` and `bfill`
within groups. Eager lays a grouped window out group after group, under the key
and the row's label, so the plan sorts by the keys. Code usually drops the key
again and assigns the result to the frame:

    df["r"] = df.groupby("k")["v"].rolling(24).mean().reset_index(level=0, drop=True)

Capture remembers which rows the windows came from. If their labels are unique,
this is the window beside its row: nothing is sorted or aligned.
`reset_index(level=...)` and `droplevel` have plans too.

Left to eager: windows of a duration (`"7D"`), centered or weighted ones,
`apply`, `sort=False` or `as_index=False` on the group-by, categorical keys.

2M rows, eager and captured ms, for 10 and for 20,000 groups: the statement above
616 and 140, 822 and 155; rolling in a lambda 140 and 137, 2,696 and 133; the
rolling mean alone 350 and 420, 658 and 319; `ffill` 42 and 46, 23 and 26.

The 19 typical scripts after this: 1,951 and 2,141 ms at 300K rows (10% slower),
14,573 and 11,282 ms at 2M rows (23% faster). All answers are eager's.

### Rows that are computed once (2026-12-22)

A query used to run as one plan the first time, and to keep the rows it shares
with others from the second time on. Two kinds of rows are now kept at once, if
the caller's code still has a frame or column of them (weak references tell):

- group-bys, which have few rows;
- a column of text made from other text (`.str.lower()` and the like), if the
  query needs every row. With a filter above, only the rows it leaves are made.

Before a step in eager pandas, only the columns that are still in use are
computed. Columns that a query takes from its source as they are do not pass the
engine, which copies them.

`corr()` is one product of matrices, where eager goes over the rows once for each
pair of columns (300K rows and 16 columns: 30 ms, not 162). Missing values, and
those that are very small, large or close, are left to eager.

300K rows, eager and captured ms: word_counts 20 and 37 (87 before), top_products
20 and 30 (52), features 244 and 168 (334). All 19 scripts: 1,740 and 1,717 ms at
300K rows, 12,848 and 8,415 ms at 2M rows (35% faster).

### Dates and numbers from text, and months as text (2026-12-22)

`pd.to_datetime`, `pd.to_numeric` and `astype(float)` / `astype(int)` of text can
raise, and an error has to come from the line that made it. So these still run at
the call, but with Arrow's casts on all cores (`capture/parse.py`), and the plan
goes on: the result is a column beside the same rows. 2M rows, eager and captured
ms: dates 309 and 15, floats 170 and 13, integers 162 and 6.5.

Arrow and pandas do not read all text alike, so the fast way is taken only where
both are sure to agree, and any other text goes to eager, with its errors and
warnings:

- dates: ISO, all written in one way (one length, one separator), year 1 or later;
- numbers: `astype` has eager's refusals (`"x"`, a missing value to `int`), and
  `to_numeric` leaves `"+1"`, `"nan"` and integers past int64 to eager.

78,000 odd texts read both ways gave no difference.

`dt.to_period("M").astype(str)`, `dt.strftime`, `dt.day_name()` and
`dt.month_name()` format each different value once. The period column itself is
made by eager: the engine has no such type.

A column that eager makes from rows of a plan (`np.sqrt(df["w"])`) is known to
have the same rows, so it is put back beside them without comparing labels, which
also works where labels repeat.

All 19 scripts, one run each: 1,882 and 1,573 ms at 300K rows (16% faster), 13,626
and 7,097 ms at 2M rows (48% faster).

### Wide frames, lengths of time, and windows before a total (2026-12-22)

`unstack` and `pivot_table` give the columns a name (`df.columns.name`), and a
frame with one used to stop every plan. A plan still knows nothing of that name:
the frame keeps it, and the methods that eager gives it on are listed
(`_CARRY_NAMES`, `Naming`); `merge` and `join` drop it, as in eager, and any
other method refuses such a frame. The layout itself is eager's, since the
labels become columns and that takes the values. Column labels of a type that a
list of them would not have (categories, Arrow text) are refused.

`.dt.days` and `.dt.total_seconds()` are planned, except the seconds of times in
nanoseconds, where eager's `%` rounds (P34).

A total between windows and a filter (`df[df["x"] > df["x"].mean()]` after
`shift` or `rolling`) ran the windows up to three times: for the total, for the
filter, and once for each column read later. Such a total now first computes the
columns that are still in use and keeps them, and columns over windows are kept
together. 2M rows, eager and captured ms: 450 and 1,330 before, 500 and 540 now.
It is not done where the script ends in one query, which reads fewer columns.

Left to eager on purpose, because the rows are computed once either way:

- quantiles of dates: a plan for the one column repeats the sort below it, and
  the engine rounds some to the next tick;
- `drop` of rows by label, and `round`.

### What capture itself costs (2026-12-22)

At 20,000 rows more than half of a script's time is not in the engine's queries
but around them. Three causes are gone:

- `isna().sum()` and `isna().mean()` follow from `count()` and the number of
  rows, which takes no column of flags (`_share_missing`);
- columns that were computed before are put together without a query
  (`Rows._put_together`), and rows of which every column is kept take their place
  in a plan without a pass over it (`_Slot.as_source`);
- `df[names]` copies the values, and finds a few names slowly; `select` shares
  them, under Copy-on-Write.

What is left is about as much for the queries as for capture. There is still no
size below which a script runs in eager pandas.

### Functions given to `map` and `apply`, and parts of text (2026-12-22)

`Series.map(func)`, `Series.apply(func)` and `DataFrame.apply(func, axis=1)`
call Python once a row, which is what makes many scripts slow. `rowwise.py`
calls the function once for each way through its branches instead, with
stand-ins for the values of a row, and joins the results with `when / then`.

- **The code is read first** (`dis`). A function that stores something, uses a
  name that is not known to be free of side effects (`random`, `print`,
  `list.append`) or asks for the very object (`type(x)`, `x is np.nan`) runs in
  eager pandas, as often as it would there.
- **An error is a branch.** `1 / x` raises where `x` is 0, so
  `except ZeroDivisionError` works. Rows that end in an error nobody catches
  are looked for at the call; if there is one, eager pandas runs the function
  and raises it.
- **Python's numbers, not NumPy's**, where eager hands over Python's: integers
  past 64 bits, `round` next to a half and text with letters that Arrow changes
  in another way are looked for as well and left to eager.
- `DataFrame.apply(func)` calls the function with the captured columns.

`str.split(sep)` with `expand=True` or followed by `.str[i]`, `str.extract` with
groups that every match has, and `str.cat` run on Arrow's kernels, on all cores.
Rows where Python's `re` and Arrow's differ are answered by Python alone.

| | rows | eager | captured |
|---|---|---|---|
| `apply(lambda row: row.i * 2 if row.j > 2 else row.f, axis=1)` | 300K | 2,240 ms | 13 ms |
| `map` of a function with three ways | 300K | 39 ms | 22 ms |
| `str.split("-").str[0]` | 1M | 1,223 ms | 83 ms |
| `str.split("-", expand=True)` | 1M | 1,922 ms | 68 ms |
| `str.extract` of two groups | 1M | 461 ms | 128 ms |
| `str.cat` | 1M | 429 ms | 49 ms |

Differences from eager: a function of no rows gives the type of the function,
not of the column, and `.str.split(sep).str[i]` gives text, where eager gives
objects (P36).

The random programs also found an older bug: a window of integers over keys
with missing values was planned as integers although such rows are NaN, and
`duplicated` then took the column for one without missing values.

## 1. Prototype result

The prototype had `CFrame` / `CSeries` / `CGroupBy` proxies.
A supported call appends to a `LazyDataFrame`; anything else materializes
(physical engine, index preserved), runs real pandas, and wraps the result.
Every break is recorded. `run_capture.py` runs six unchanged eager functions
on plain DataFrames and on proxies (4 cores, 5M-row orders, 250k customers):

| Program | Eager | Captured | Same answer | Plan breaks |
|---|---:|---:|---|---|
| filter, new column, `groupby()[col].sum()` | 366 ms | 246 ms | yes | 1 (result) |
| merge, `str.contains`, two-key `groupby().agg(dict)` | 863 ms | 182 ms | yes | 1 |
| `assign(lambda)`, `&` filter, column list, `sort_values().head()` | 227 ms | 66 ms | values yes, **tie order no** | 1 |
| scalar `mean()`, `if len(df) > ...` branch | 278 ms | 288 ms | yes | 4 |
| filter then `pivot_table` (not captured) | 451 ms | 332 ms | yes | 1 fallback |
| `groupby(as_index=False)`, filter, left merge | 291 ms | 137 ms | yes | 1 |

At 1,000 rows capture is slower (first program 3 ms eager, 25 ms captured):
planning and proxy costs are fixed per call.

What it shows:

- The mapping is shallow. Every captured call became one or two existing
  plan nodes; nothing needed a new node.
- Eager's index can live as ordinary columns in the plan and become the index
  only at materialization. `groupby` keys, `as_index=False`, `merge`'s fresh
  RangeIndex and the source's own index (`preserve_index=True`) all round-trip.
- Data-dependent Python (the scalar/`len` branch) costs nothing in
  correctness, but each forced result re-runs its plan from the sources, so
  that program gains nothing.
- A partial fallback still wins: filtering lazily then handing a smaller frame
  to `pivot_table` beat eager by 27%.

## 2. The approaches

| Approach | How | Fit here |
|---|---|---|
| **A. Deferred proxies** (FireDucks, Bodo DataFrames, pandas on Snowflake, LaFP's runtime half, Dask) | Objects with the pandas API that record instead of run; execution at observation | **Core.** Works on any code, notebooks included; the prototype is this. |
| **B. Tracing** (`jax.jit`, `torch.fx`) | Run a function once with symbolic inputs, keep the graph, re-run with guards | Little gain. Its graph breaks are A's materialization points; its extra value (reusing a traced graph across calls) matters for hot loops, which pandas scripts rarely are. |
| **C. Static analysis of source or bytecode** (LaFP's `pd.analyze()`, FireDucks' liveness, Dias) | Read the program before running it: which variables and columns are used later | **Useful add-on for scripts**, not notebooks (future cells are unknown). Gives three things A cannot: dead intermediates need no materialization or cache, live-column sets push projections into `read_parquet`/`read_csv`, and `print` can be deferred (LaFP's "lazy print"). |
| **D. Deferral inside pandas** (lazy BlockManager) | Make `DataFrame` itself lazy | No. Touches every code path, and every internal call that inspects values becomes a materialization. |

Recommendation: **A, scoped (`with pd.lazy.capture():` or an explicit
`df.lazy_eager()` entry), plus a narrow C later** for whole-script runs.
Import interception (cudf.pandas style) only after scoped capture proves out.

## 3. What decides "effective"

### 3.1 Which answer capture promises

Capture is only useful if users can trust that it returns eager's answer.
Lazy now differs from eager on purpose in 13 places
([EAGER_DIFFERENCES.md](EAGER_DIFFERENCES.md)) and the prototype found a
fourteenth kind:

- **Unstable sort ties.** `sort_values` defaults to `kind="quicksort"`
  (not stable). Lazy sorts stably. On 5M rows the top 10 by a rounded price
  had two tied rows in the other order. Eager's order there is an accident of
  NumPy's introsort; copying it is neither possible in a parallel sort nor
  desirable.
- **Value-dependent types.** A left merge in eager keeps `int64` when every
  row matched and gives `float64` when one did not; an object column's group
  keys are typed from the values. A plan's types are fixed before it runs, so
  these can only be copied by resolving the type after execution.

Three possible contracts:

1. *Eager's exact answer*: every difference gets an eager-compat switch, and
   value-dependent types are fixed up after execution. Most faithful; drags
   eager's gaps back into lazy, against the 2026-12-21 rule.
2. *Same values, lazy's types and tie order* (recommended): values, row
   order and index match eager wherever eager defines them; types follow lazy's
   rules, listed in one table; ties follow a stable sort. The table of
   differences becomes the capture contract and the existing differential
   tests check it.
3. *Lazy semantics*: whatever lazy returns. Simple, but then capture is a
   new API in disguise, not compilation of existing code.

### 3.2 The index

Same-lineage operations (a column of `df` with a mask built from `df`) need no
alignment and map directly, which covers most real code. The hard cases:

- **Cross-frame Series arithmetic or assignment** (`df["x"] = other["y"]`)
  aligns on labels: an outer join on `__index__` with eager's union ordering,
  and a cartesian blow-up on duplicate labels. Expressible as a plan, but
  it is the first thing to leave on fallback.
- **Label lookups** (`loc` with labels, `at`, `reindex`, `stack`/`unstack`,
  MultiIndex columns) have no plan node. Fallback.
- **Metadata the source cannot hold**: wrapping a fallback's result as a lazy
  source lost `columns.names`. The prototype keeps the eager object while it
  is untouched; anything carried onward needs the plan to keep column-axis
  metadata or stay on fallback.

### 3.3 How often code forces a result

Every `len`, scalar reduction, `if`, `print`, loop over rows, `apply` with a
Python function, plotting call or `to_numpy` is a materialization. In
notebooks `repr` after every cell is one too. Three mechanisms keep this cheap:

- **Result reuse across collects** (missing today). The engine shares a
  subplan within one query (`CachedSubplan`), but each collect starts from the
  sources. A per-session cache keyed by plan node, kept for nodes a live proxy
  still refers to, turns the scalar/`len` program from "same as eager" into a
  win. FireDucks and LaFP both do this, driven by liveness.
- **Cheap observations**: `repr` through `head`/`tail` early termination,
  `len` from row counts, `shape`/`columns`/`dtypes` from the schema without
  running anything (already resolved at each step).
- **Size gate**: below some row count run eager (pandas on Snowflake's
  hybrid mode uses about 100k rows). Small frames are slower captured.

## 4. Things in our favour

- **Copy-on-Write (pandas 3 default)** removes the hardest problem the older
  projects had: no view can change a captured object behind the proxy. A
  `__setitem__` or `inplace=True` call only rebinds that proxy's plan.
- **Errors at the right line.** `LazyDataFrame` resolves the schema on every
  call, so a missing column raises a `KeyError` where the user wrote it, not
  at collect (FireDucks documents the opposite as a trap for `try`/`except`).
  The prototype does not check `df["col"]` yet; the real thing should.
- **Explain and fallback reporting** exist; capture adds a per-session
  report of every break and its cause.

## 5. Engine bugs the prototype hit (fixed)

Two lazy engine bugs, both only with `preserve_index=True`, were found here and
fixed on lazy-pandas at 0587ee3b4a: `group_by().agg().set_index(key)` in the
default evaluator, and `group_by().agg().sort(key).set_index(key).select(...)`
in the physical engine (the sort key was pruned). An aggregate now keeps its
keys as columns while anything above it reads them.

## 6. Suggested next steps, if pursued

1. `pandas/lazy/capture.py` built from the prototype: scoped entry, schema
   checks at call time, per-session report, contract 2.
2. Result reuse across collects plus `len`/`shape`/`repr` fast paths.
3. A captured-vs-eager differential test over the existing query corpus and
   pandas' own groupby/merge/indexing tests run through proxies (counts the
   fallback rate honestly).
4. Then the narrow static pass (liveness, live columns into scans).

## Sources

- FireDucks execution model and liveness analysis:
  https://fireducks-dev.github.io/docs/user-guide/02-exec-model,
  https://fireducks-dev.github.io/posts/20241217_liveness_analysis
- LaFP (Lazy Fat Pandas): https://arxiv.org/abs/2501.08207
- Bodo DataFrames (lazy plan, DuckDB optimizer, fallback to pandas):
  https://www.bodo.ai/blog/rethinking-dataframes-easy-as-pandas-fast-as-a-data-warehouse
- pandas on Snowflake (lazy query graph, hybrid execution):
  https://docs.snowflake.com/developer-guide/snowpark/python/pandas-on-snowflake
- Dask query optimizer: https://docs.dask.org/en/latest/dataframe-optimizer.html
- Modin (eager, compact algebra): https://arxiv.org/abs/2001.00888
- Dias: https://arxiv.org/abs/2303.16146
- TorchDynamo graph breaks and guards:
  https://docs.pytorch.org/docs/main/user_guide/torch_compiler/compile/programming_model.dynamo_core_concepts.html
