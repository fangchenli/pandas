# Running eager pandas code as lazy plans

Code written for eager pandas can run on the lazy engine without a change: it is
traced. `pandas/lazy/capture/` hands the code stand-ins for DataFrames. A method
call on one adds to a plan of `pandas.lazy`. There are two ways to use this:

| | `capture(function, *args)` | `Session().run(function, *args)` |
|---|---|---|
| What comes back | a `LazyDataFrame`: one plan, nothing has run | what pandas would return |
| When queries run | at `collect`, `sink_parquet` or never (`to_query`, `explain`) | whenever the code needs a value |
| A step without a plan | raises `CaptureError` with the line | eager pandas does it, and the report says so |
| For | a job that is scheduled, reviewed or sent to a database | a notebook or script that is to be faster |

```python
from pandas.lazy import scan
from pandas.lazy.capture import Session, capture

def revenue(orders, customers, least=0):
    large = orders[orders["price"] > least]
    both = large.merge(customers, on="customer")
    return both.groupby("city")["price"].sum()

query = capture(revenue, scan("orders/*.parquet"), scan("customers.parquet"), least=5)
query.sink_parquet("revenue.parquet")       # or collect(), explain() ...
print(query.to_query(dialect="postgres"))   # the tables are named as the parameters

session = Session()                         # Session(ignore_index=True): rows numbered
session.run(revenue, orders, customers)     # 0, 1, 2 ... instead of eager's labels
print(session.report())                     # lines that ran something, why, the time
df = session.frame(orders)                  # or by hand: looks like a DataFrame
pd = session.pandas                         # pandas' functions, for captured frames
```

`session.pandas.read_parquet` reads a file as a scan, and `Session(workers=...)` runs
the queries over it on several workers: see "Code written for eager pandas" in
[DISTRIBUTED.md](DISTRIBUTED.md).

This file says what holds now. The study that led here, the approaches that were
compared and the numbers of each round are in its git history (until
2026-12-22).

## One plan: `capture(function, tables)`

The function is an ordinary one: nothing marks it, and it still runs in eager pandas
when it is called. `capture` calls it once with stand-ins and returns the plan.

**What goes in.** Each DataFrame and `LazyDataFrame` among the arguments is a table, also
in a dict, a list or a tuple. Every other argument is a fixed value and part of the plan.

- A DataFrame from outside the function (a global, a variable of an outer function, one
  in another module) is refused: "the table 'rates' is from outside the function: pass
  it as an argument". So the arguments are all that a query reads, beside files that
  the function names itself (`pd.read_parquet(path)`) and small tables that it writes out.
- A DataFrame with an index of its own is refused too, with the advice to call
  `reset_index()`.
- The caller's DataFrames stay as they are. `orders["x"] = 1` in the function is seen in
  the query only.

**What happens inside.** All of the code is traced, with the functions that it calls in
other modules (`replacing.py` copies them on demand, nothing of the caller changes).
Totals stay unknown: `orders["price"].mean()` is a value of the plan, and can be used
in arithmetic, comparisons, `fillna`, `assign` and so on. These need a real value, or
rows, and raise `CaptureError` with the line:

- `if`, `for`, `print`, `float` and `int` of a total, a loop over rows, `to_numpy`;
- a library that is given a table, and writing a file (use the query's `sink_parquet`);
- a method that has no plan. The message says which;
- a cast of text (`astype`, `to_datetime`) in a `try` with an `except`. The error would
  come when the query runs, too late for the handler (`later_errors.py`). A `finally` or
  `with` is no problem.

An `except:` in the code cannot hide such an error: `capture` raises it at the end.

**DECIMAL and DATE columns of files.** pandas reads them as `Decimal` and
`datetime.date` objects, and the query has the same values. So `sum` is an exact
`Decimal`, and `mean` is a float. A column compares with a `Decimal`, a number or a
`datetime.date`. `astype(float)` and `pd.to_datetime` give numbers and times, which most
code wants first. What is an error in pandas is refused, and the message names the cast
that helps: `price * 1.5`, `.dt` of dates, and dates beside a `Timestamp` or text
(`file_objects.py`). One difference: `fillna(0)` and `where(..., 0)` put a `Decimal` 0
into a column of decimals, where pandas has the int. Only a plan that reads the file
knows these types, a DataFrame's column of objects is refused as before.

**What comes out.**

| The function returns | The query has |
|---|---|
| a DataFrame | its columns. Group keys and labels with a meaning come first, row numbers are left out |
| a Series | its labels as columns, and a column with its name, or `value`. Labels of totals (`describe()`) are the column `index` |
| a total | one row with a column `value` |
| a dict of totals | one row with a column for each |
| a tuple, a list, or a dict with tables in it | the same with a query for each item |

**When it runs** the values, the order of rows and the errors are eager's: a date that
cannot be read, a label that is there twice in `map`, bin edges that are equal. The
error says which line of the function made the step. Types are lazy's (see "The
contract"), and these differ from eager's: text made into categories comes out as text,
and whole numbers that `where` may leave out are floats also if it leaves out none.

`pivot_table`, `get_dummies` and the like make columns of values, which only the rows
know: name them with `capture(..., column_values={"status": ["open", "paid"]})`.

`merge(..., validate="m:1")` is planned where the plan itself tells that the keys are
there once, as after a `groupby` by them. Else it is refused: a query does not test its
rows, so leaving the test out without a word would lose it. Test such a table on its own.

`str.contains(case=False)` takes patterns of ASCII letters, as the engine and eager have
other rules for the case of `ß` or `İ`.

`a.floordiv(b)` and `a.mod(b)` are `a // b` and `a % b`. In eager pandas they differ for
whole numbers where `b` is a column with a 0: the methods give 0, the operators `inf` or
`NaN`.

**How totals run.** A total is a node of an expression (`ir.Total`) with a plan of its
own. Before the query runs, the engine computes its totals, those over the same rows
in one query, and puts the values in (`totals.py`). A step that has no kernel, such as
windows by time in groups or a lookup in another table, is turned into joins and
sources whose rows are made when the plan runs (`lowering.py`, `when_run.py`). `to_query`
writes subqueries and its own SQL for the same nodes.

### Before the handover: `check(function, tables)`

`capture` stops at the first line without a plan. `check` takes the same arguments,
with a sample as the tables, and lists all of them. Print what it returns:

    customers: 2 lines to change

    line 25  print(f"kept {len(df)} of {len(raw)} rows")
        ``format`` needs a value that only the rows can tell
        fix: leave it out

    line 54  rfm.reset_index().to_csv("rfm.csv", index=False)
        DataFrame.to_csv has no plan: result needed
        fix: return the table, and let the job write it, as with sink_parquet

If no line is left, it runs the query, compares the result with that of eager pandas,
and tells the time of both and the columns. `check(...).ok` is for a test.

- The function runs statement by statement in two ways at once, each with variables of
  its own: in eager pandas on the sample, and traced as `capture` does (`checking.py`).
  Where the trace is refused, the variables that the statement writes get stand-ins of
  what eager pandas made: a column beside the rows it belongs to, or a table.
- Eager pandas decides which branch runs, so a branch that the sample does not take is
  not looked at. Of a loop over groups or rows, the first three turns are traced.
- Of a line with two such steps the first is named. The second shows the next time.
- The function really runs: what it writes to files is written, once.
- A lambda, a generator, and a function without source or with a `return` in a `try` or
  `with` cannot run in steps. Then the first line is named, and "There may be more".
- The comparison (`compared.py`) takes numbers as equal up to rounding, and does not look
  at types. Another order of the same rows is told, and is no reason against the query.
  A column of a value that the sample lacks, from `column_values`, may be there.

## The contract

From here on this file is about code that runs step by step, in a `Session`, except where
it says otherwise. The plans are the same in both.

**The same values, row order and index as eager; lazy's types; stable ties.**

- Types follow lazy's rules, which know them before a query runs. Eager's depend
  on the values in places: a left merge keeps `int64` only if every row matched.
- One type is eager's, because its values are: a True/False column with gaps (see
  "True, False and NaN").
- `sort_values` is stable here. Eager's default is not, so its order of ties is
  an accident of the algorithm.
- Where eager is inconsistent, capture does the consistent thing. Each case is in
  [the list of eager's gaps](upstream/P-pandas-eager-gaps.md) (P26 to P37).
- The type of a result does not depend on the number of rows. Eager pandas does steps
  on small tables, but only those whose types and order are the same in a plan (see
  "Small tables").
- Grouped float sums make up for rounding as eager's do. They may still differ in the
  last digit where the engine adds up parts: files larger than a memory budget,
  CSV files of many rows, several workers, a key of 500,000 or more Arrow floats.

**It fails closed.** A method plans only the arguments it declares and the types
it is known to be right for. For anything else it raises `Unsupported`, eager
pandas does the step on the finished rows, and the report says so. Only the
errors in `REFUSALS` count as "no plan"; any other is a mistake in capture and is
raised.

**`ignore_index=True` gives up the row labels, nothing else.** An index of whole
numbers without a name is replaced by 0, 1, 2 and so on, in the results only: code
that reads labels on the way still sees eager's. Group keys, dates, text, several
levels and an index with a name stay. `to_pandas(ignore_index=True)` does the same
for one frame. It pays where labels are costly to find, which is the top rows of a
group-by.

## Small tables

To plan a step and to run a query take 1 to 3 ms, whatever the number of rows. Eager
pandas needs 0.02 to 0.5 ms for a step on few rows. So where all tables of a step are
ready and have fewer than 30,000 rows (`small.SMALL_ROWS`; about where plans become
faster), eager pandas does it at once. The report counts it as `direct`, "few rows".

**The types and the order of a result do not depend on the number of rows.** `small.py`
lists the steps for which eager pandas and a plan agree whatever the values are. A few
agree only because eager pandas is asked in another way (`as_planned`):

- `sort_values` and `sort_index` are asked for a stable sort, for the order of ties;
- in left, right and outer joins the side that may miss gets floats for whole numbers
  first, which else stay whole numbers if every row has a match;
- `map` to whole numbers gives floats, for the same reason.

What stays planned: functions of the caller (but for `DataFrame.apply` by column),
Series with another index, shifts of booleans, sums of `int32` and all steps on smaller integers,
objects, categories and nullable types in most steps, `pd.Grouper`, `resample` of
groups, `.str.split` without `expand`, joins that could give over a million rows, and
most steps on empty tables. `SmallView` holds windows, bins, groups, `.str` and `.dt` of
a small table, and hands over to those of a plan for a method not in its list.

A write to a small table changes the eager object in place, so that a group-by made
before sees it, as in eager pandas. Plans have their own copy.

A captured function gets stand-ins, so a write to an argument (`df["z"] = ...`,
`inplace=True`) stays inside the function: the caller's frame is as it was, where eager
pandas would have changed it. Return the frame to get the change.

## Where things are

| Module | What it has |
|---|---|
| `one_plan.py` | `capture`: the arguments, the call, what comes out |
| `checking.py`, `advice.py`, `compared.py` | `check`: a function in steps, what to do about a line, and the comparison with eager pandas |
| `session.py` | `Session`, the captured `pandas` module |
| `base.py` | what stand-ins share: `captured`, the way to eager pandas and back, names of columns |
| `frame.py`, `series.py`, `groupby.py` | the stand-ins; `accessors.py` (`.str`, `.dt`), `indexing.py` (`loc` ...), `operators.py` |
| `derived.py` | steps made of other steps: `pct_change`, `div` and the like, `filter`, `select_dtypes` |
| `joins.py`, `concat.py`, `group_keys.py`, `windows.py`, `bins.py`, `time_bins.py`, `query.py` | one subject each: `merge` and `join`, `concat`, what `by=` says, `rolling`, `resample`, `query` and `eval` |
| `udf.py`, `group_columns.py`, `group_values.py`, `group_functions.py` | functions of a group, traced: the call, the stand-ins for its rows and for one value, and the plan that comes of it |
| `rowwise.py` | functions of a value or a row, traced |
| `reshape.py` | `melt`, `pivot_table`, `crosstab`, `cut` and `qcut` |
| `categories.py` | `.cat`, text made into categories, `get_dummies` |
| `small.py` | which steps on small tables eager pandas does at once |
| `correlations.py` | `corr` and `cov`, by one product of matrices on all cores |
| `labels.py` | column labels, and columns picked and put together, at little cost |
| `numbered.py` | the numbers that stand for intervals and other categories in a plan |
| `ways.py`, `user_code.py` | the branches of a function, and what its code may use |
| `reductions.py`, `totals.py`, `ahead.py` | aggregates, and totals computed together |
| `values.py` | types, labels and literals |
| `rows.py` | `Rows`: a set of rows, their index and their plans |
| `running.py`, `top_rows.py` | running a query and keeping results; labels of top rows |
| `later.py` | what the calling code still reads after a call, from its bytecode |
| `columns.py` | `col`, cached, for all modules here |
| `files.py`, `reads.py`, `lines.py` | files and workers; the report |
| `unrun.py`, `unrun_*.py` | totals, labels, arrays and bins where nothing runs, and what raises there |
| `replacing.py` | copies of the functions that the code calls, which use stand-ins for `pd` and `np` |
| `later_errors.py` | casts that can fail when the query runs: their line, and `try` |
| `kinds.py` | the classes, for modules that cannot import each other |

Capture uses the lazy API and plan nodes. Nothing in the engine imports it.
Text is read by `backends/text_reading.py`, for the engine and for capture.

## How it works

**Rows and columns are separate.** Frames and columns made from the same `Rows`
are aligned, so they combine into one expression. Assigning a column never
overwrites the stored one, so a mask or a column taken earlier keeps its values.

**The index is never the engine's.** Labels are ordinary columns under reserved
names, so an index of any type keeps it and levels serve as group keys. A query
that does not return labels runs on a plan without them, since numbering rows
blocks filter pushdown. The plan with labels is made when asked for.

**Results are kept.** The first query over some rows runs as one plan. The second
one computes those rows once, only the columns it reads, and keeps them as long
as a stand-in can use them (`Slot` in `running.py`). Three kinds are kept the first
time: group-bys and text made of text, if the caller still has a frame of them,
and filtered or joined rows that its next lines read again. `later.py` tells that
from the bytecode, and which columns they name. It decides only what is kept: a
wrong guess costs time, not a wrong answer. In a notebook cell nothing is assumed.
A total over rows with windows first computes the columns that are in use, or the
windows would run again for each.

**A plan goes on after an eager step.** A column that eager pandas made, by
`pd.to_datetime(df["d"])` for one, is put beside the planned rows as a node of
the plan (`Beside`, `Rows.attach`). Before an eager step all columns that are
still in use are computed at once, if the plan would repeat a sort, join or
group-by (`Rows.compute`).

**A number has to be there at once.** `df["x"].sum()` gives a number, so its query
runs. The first total reads the caller's source from that line on and computes
the totals it finds over the same rows in the same query (`ahead.py`). The source
is only a hint: when it misleads, a query more or less runs and the answers are
the same. `sum(x + c)` of int64 follows from `sum(x)` and `count(x)`, and
`isna().sum()` from the count.

**Labels of top rows are counted.** Eager's `groupby` sorts by key, and after
`reset_index` the labels are places in that order. For a top 10 by count,
`top_rows.py` counts how many groups come before each of the ten, by integer,
text and time keys, from 20,000 groups on. These are small queries of their own, and
most of what is left between captured and hand-written top tens; with
`ignore_index=True` they do not run. Ties are settled by the keys inside the
group-by (`physical/groupby/top_groups.py`), so the ten groups are one plan.

**Statistics are shared.** The engine samples columns once per DataFrame object,
and capture hands it Copy-on-Write views, so views are registered with the
samples of the user's frame.

Steps that are cheap alone may not be worth a plan: it can repeat the costly rows
below them. Quantiles of dates, `drop` by label and `round` stay eager for that
reason, and so does `reindex` of rows, which takes the index.

### Functions

`agg`, `apply`, `transform` and `filter` of a group-by call the function with a
stand-in for the rows of a group (`udf.py`), once for each way through its
branches (`ways.py`). Its reductions become aggregates, and arithmetic on them
comes after the group-by:

- Some of the rows, `g[g["w"] > 0]["v"]` or `s.dropna()`, become a value that is
  missing, or changes nothing, for the other rows.
- One row, `s.iloc[-1]`, `g.sort_values("t")["v"].iloc[0]`, `g.loc[g["v"].idxmax(),
  "w"]`, `s.mode()[0]` or `s.value_counts().index[0]`, is found with a window over
  the keys and then aggregated.
- `len`, `float`, `int`, `round`, times (`(now - s.max()).days`), `s.quantile`,
  `s.corr` and NumPy's `median`, `percentile`, `average` and `std` work. NumPy's
  functions of an array give NaN if one value is, and so does the plan.
- The code is read first (`user_code.py`): a function that changes something, or
  uses something unknown from outside or random numbers, runs in eager pandas.
  So does one that iterates over the values (`",".join(s)`).
- Groups for which eager raises an error (a division of Python's numbers by zero,
  the first row of none) or a mean next to a half that is rounded are looked for,
  and eager then runs the function.

`map`, `Series.apply` and `DataFrame.apply(axis=1)` call it once for each way
through its branches, and `when / then` joins the results (`rowwise.py`):

- The code is read first (`dis`). A function that stores something, uses a name
  not known to be free of side effects, or asks for the very object (`x is
  np.nan`) runs in eager pandas, as often as it would there.
- An error is a branch: `1 / x` raises where `x` is 0, so `except
  ZeroDivisionError` works. Rows that end in an error nobody catches are looked
  for at the call, and eager pandas then runs the function and raises it.
- Python's integers past 64 bits, `round` next to a half, and text with letters
  that Arrow changes in another way are looked for as well and left to eager.

Two differences: for no groups or rows at all the result has the type it would have
with some, and a function that gives integers for some groups and floats for others
gives floats.

### Text that is read

`to_datetime`, `to_numeric` and `astype` of text can raise, and the error has to
come from the line that made it. So a session runs them at the call, on Arrow's casts
(`backends/text_reading.py`), where Arrow and pandas are sure to agree: ISO dates written in one
way, and numbers without `"+1"`, `"nan"` or values past int64. `str.split`,
`str.extract` and `str.cat` use Arrow's kernels, and Python's `re` for the rows
where the two differ. `day_name` and periods as text format each different value
once; `strftime` and `.dt.date` each different day, hour or minute, whichever the format
needs. NumPy arrays of text, as `np.select` gives, become Arrow text without a Python
object for each value.

### Tables and bins of values

`crosstab` and `pivot_table` have a plan for the cells, one group-by, and eager
pandas lays out the few rows it gives. It also adds the margins, from the cells
where that is the same: counts, sums, minima and maxima without missing values.
`melt` is one plan for each value column, one below the other. `cut` and `qcut`
run at the call, on all cores, as their categories depend on the values and
their errors belong to that line; the bins become a column of the same rows, so
the plan goes on.

`get_dummies` runs at the call too, because its columns are the values. Text is
coded on all cores first, eager pandas names and types the columns from a frame
without a row, and each of them is a comparison of the codes. The other columns
of the frame stay in the plan. More than 100 columns are left to eager.

### Categories

`astype("category")` or to a given `CategoricalDtype`, `pd.Categorical` and the
methods of `.cat` run at the call, and the result is a column of the same rows.
Text takes 8 ms at 1M rows, against eager's 14, or 90 for given categories. A
text that is no category goes to eager, which warns of it. `value_counts` counts
the codes of rows that are ready, and is planned for others.

The bins of `cut` and `qcut` are intervals, for which Arrow and so the engine's
kernels have no type: a plan that reads some runs in the reference evaluator. In
their place a plan of captured code has categories that are numbers, with the same
codes, and the results get the intervals back (`numbered.py`). The same goes for
periods and times. The numbers start at -2^62 and each set of categories has a
range of its own, so the type tells which one it stands for. No value is ever
compared with them: `==` with an interval, `isin`, `fillna` and `map` go to eager.
At 1M rows a filter that keeps all columns takes 90 ms, against 244 by way of the
reference evaluator and 110 in eager.

### True, False and NaN

A NumPy `bool` column has no missing value. Where a step gives it gaps (the side of a
left, right or outer merge that may find no partner, `shift`, `where` without another
value, a `concat` with a frame that lacks the column), eager pandas holds True, False
and NaN as Python objects, and a missing value then equals nothing: `flag != True`
keeps the rows without a partner, and `up != up.shift()` is True in the first row.
A masked `boolean`, which is what a lazy query gives, says `<NA>` to both, and a
filter drops the row.

Capture has eager's answer. The plan holds the column as a masked boolean and knows
it for what it is (`LazyDtype.object_in_eager`, which the engine does not read):

- `==` and `!=` with True, False or a column of booleans fill what is missing with
  False and True. `&` and `|` take a missing value for False, as eager does.
  `fillna(False)` and `astype(bool)` (a missing value is True) give NumPy bools.
  `sum`, `mean`, `any`, `all`, `count` and `nunique` are the same for both.
- `~flag` and `df[flag]` mean something only if no value is missing: eager has a
  plain `bool` column then. A query finds out ("missing values in it?"), and with
  gaps eager pandas raises its error.
- For every other step the column is one of objects, which capture plans little
  for: eager pandas does the step, on the column as it has it.
- A result has eager's type: objects if a value is missing, `bool` if none is.
  `dtypes` asks the query above.

What differs: eager keeps the objects after `fillna(False)` or `ffill()`, here they
are `bool` again. `~` of such objects is -2 and -1 in eager (Python's `~True`), and a
mask here. A frame without rows has a `bool` column after `shift`, eager an object one.

### Steps of each row alone

`round`, a cast to `int`, functions of NumPy such as `np.log`, totals of rows
(`axis=1`) and `dt.to_period` run in eager pandas at the call: 2M values take 2 to
6 ms, a cast can fail, which has to be at its line, and the values are eager's to
the last bit. The result is a column of the same rows, so the plan goes on from it.
Where the rows are not ready they are computed first, once.

`df.drop(labels)` is a filter, if the labels are there and each has one row. At 2M
rows it takes 41 ms, against 61. `df.div(totals, axis=0)` and the like are planned.

### The rows that `idxmax` finds

`df.loc[df.groupby("k")["v"].idxmax()]` is a filter and a sort: the labels know
the rows they came from and what picks them. On rows that are ready eager pandas
is as fast and does it. After a filter or a join the plan reads once.

### Bins of time and windows

`resample` and `pd.Grouper(freq=)` have a plan for every frequency, also with
`closed`, `label`, `origin`, `offset` and a time zone. Bins that divide a day are
`dt.floor`. For the others, such as weeks and months, eager is asked for the bins
between the first and the last time; the label of each row's bin becomes a column of
the rows, which takes the times at the call. The engine reduces each bin to one row,
and eager runs the same call on those: it adds the empty bins and gives the index.

- `first`, `last` and `ohlc` take the rows in the order of time, as eager does, so
  the plan sorts them. For a list of one `Grouper` eager takes them as they come.
- Rows that are there already and in the order of time go to eager: each bin is a
  slice then, and 2M rows take 20 to 30 ms, less than a plan.
- `ffill`, `bfill`, `nearest` and `asfreq` put rows at the labels of bins. Eager does
  that at the call, at little cost, and a plan can start from the result.
- Bins are of the rows as they were at `resample`, also where the frame is written to
  later. Eager keeps them only if the times were in no order (P44). A column taken
  from a group-by is as it was then too, and a group-by without one sees what is
  written, both as in eager.

`rolling(n, min_periods)` has one on a column, a frame and a group-by. For the
usual `df["r"] = df.groupby("k")["v"].rolling(24).mean().reset_index(level=0,
drop=True)` capture knows which rows the windows came from, so nothing is sorted
or aligned if their labels are unique.

### Categories, missing keys, and columns with a name

- `transform("median")`, `"first"`, `"last"` and `"nunique"` are as fast in eager
  pandas, so they have a plan only where the rows are not ready, and within
  functions, which gain most: `s - s.median()` for 2,000 groups takes 13 ms
  instead of 363.
- `observed=False`: all categories, crossed with the values of the other keys that
  occur together, joined to the aggregates.
- `dropna=False`: the engine leaves out missing keys, so such a key is grouped as
  two columns, whether it is missing and a value without gaps.
- `stack` and `unstack` take the values, which eager lays out at little cost (45 ms
  for a million rows of three columns); a plan can start from the result.
- `unstack` and `pivot_table` name the columns (`df.columns.name`), which a plan
  cannot. The frame keeps the name, and `_CARRY_NAMES` lists the methods that
  pass it on. Eager lays the table out, from cells that the engine computed.

## Not planned

- Of group-bys: functions that build or read whole columns of a group, or that
  take some of the rows of a masked or Arrow column; `idxmax` of several columns
  or as one of several aggregates; a rank by order of appearance, lists of
  aggregates of several columns, unsorted groups for every category,
  `dropna=False` with categorical, object or Arrow float keys that may be missing.
- `rolling` over a duration, centered or weighted; `ffill` and the like of
  bins in groups, and `groupby(k).resample("7h")`, whose bins begin
  elsewhere in each group; `expanding` and `ewm`.
- Joins on several index levels, tuples or dates as column labels.
- `pivot`, margins of a mean, `.T`, `interpolate`, and the rest of `.str`.
- Categories of several types, which run in the reference evaluator, more than
  10,000 categories that are not text or numbers, and aggregates of a categorical
  other than counts, at which the engine is slower than eager.
- `read_parquet` of a file with a saved row index other than the default, or of a
  folder with keys in its names (`b=0/`): eager pandas reads the whole of it.
- A frame with a column of a type that no plan holds, such as periods: every step on
  the frame runs in eager pandas, also those that do not read the column (a group-by of
  400,000 rows: 45 ms against 18). `apply(axis=1)` does so for a categorical column
  that the function does not read (950 ms against 2 for 200,000 rows).

- The order of the inner labels in an `unstack` after `concat(keys=...)`: they are
  sorted here, and in order of appearance in eager if all parts have the same index.
- `a.index is b.index`: labels are made anew.

## Code that is not captured

A library gets stand-ins too, such as seaborn or scikit-learn. A stand-in says that
it is an instance of `pd.DataFrame` or `pd.Series` (`__class__`), and gives pandas
the private attributes that it reads. Capture itself asks `kinds.is_real_frame`.
What pandas makes of one there is a real DataFrame, so tracing ends. In a session use
`session.pandas` in place of functions imported straight from pandas; `capture` replaces
them itself. A pickled stand-in
is a DataFrame at the other end.

## How it is checked

| What | How |
|---|---|
| Programs on seven kinds of frame, and a file per subject | `pandas/tests/lazy/test_capture*.py` |
| Random functions of a group | `test_capture_group_functions.py`, `CAPTURE_SEEDS` too |
| Steps on small tables: same types as a plan, writes after a group-by | `test_capture_small.py` |
| One plan: what goes in, what is refused, what comes out | `test_capture_one_plan.py` |
| Random programs as one plan, against eager pandas | `test_capture_to_query_duckdb.py`, `CAPTURE_SEEDS` too |
| Random programs, 77 kinds of step | `test_capture_random.py`, `CAPTURE_SEEDS=600` for a long run |
| pandas' own tests, each call run twice and compared | `lazy_dev/capture/shadow.py` |
| Every example of the user guide | `lazy_dev/capture/doc_examples.py` |
| Public notebooks (not in the repository) | `lazy_dev/capture/notebooks.py` |
| TPC-H and ClickBench as eager pandas code | `lazy_dev/capture/run_benchmarks.py` |
| 32 scripts as people write them | `lazy_dev/capture/typical_scripts.py` |

`shadow.py` over pandas' group-by, merge, indexing and method tests: of 99,000 calls,
55,927 are planned with eager's answer, 232 with lazy's type and 9 with ties in
another order; 41,997 go to eager. Of 126 other answers most are from missing-value
options that capture does not read, index types of keys that are all missing, and
the order of equal shares. It makes each call twice, planned and as users get it, and
"depends on the size" must stay empty but for errors that only eager pandas raises, names
that are NaN and complex labels. `CAPTURE_SMALL_ROWS=10000` runs the capture tests as
users get them; what fails then are assertions about plans. It counts what pandas tests, not what users write, and
about 230 tests fail under the plugin itself. Over pandas' tests of `resample` (about
2,800 calls on bins, planned or run at the call) no answer differs.

User guide: 3,633 of 4,083 statements run without a fallback (2026-12-23). The
others are spread thin.

Notebooks: 117 of six tutorials and books (Python Data Science Handbook, Python for
Data Analysis, pandas cookbook, pandas exercises, Effective Pandas, DAT8), with
stand-ins for the files that could not be had. Of 6,282 statements 928 fail in this
pandas too, for old calls and missing files, and 460 need eager for a step or
answer with lazy's type or another order of ties. None raises. Eight more differ because
they are random, a time, a plot, `is`, or ties seen through `.values`. They found what
the other checks had not: windows of a whole frame (`df.diff().dropna()`) were
computed after the filter, libraries refused the stand-ins, and a column written
again and again in a loop made each pass slower.

### What still goes to eager in the typical scripts

At 2M rows 27 lines in 19 of the 32 scripts do, and their own work in eager pandas is
1,200 of 9,600 ms (300K rows: 245 of 2,280). By how many scripts have them:

| Call | Scripts | Eager's own time, 2M rows |
|---|---:|---:|
| `round` | 5 | 60 |
| `fillna(..).astype(int)` | 3 | 37 |
| `sum` or `mean` with `axis=1` | 3 | 6 |
| `np.log`, `np.log1p` | 2 | 9 |
| `drop` of rows by label | 2 | 139 |
| `dt.to_period("M").astype(str)` | 1 | 372 |
| `rolling("2h")` in groups | 1 | 208 |
| `interpolate` in groups | 1 | 145 |
| `quantile` of times, `merge_asof`, others | 1 each | 32 or less |

The engine too hands work to eager: quantiles per group (`groupby.describe`) take
830 of the 1,000 ms of `long_form`, which is slower than eager's 650.

## How fast it is

4 cores, in memory, eager's and captured time in ms. The machine drifts by a third
over a day, so compare within a row.

| 2026-12-23 | Eager | Captured | By hand |
|---|---:|---:|---:|
| TPC-H SF-1, 22 queries | 9,454 | 799 | 560 |
| ClickBench 2M rows, 43 queries | 11,163 | 2,208 | 1,470 |
| TPC-H, 2026-12-25 | | 710 (657 with `ignore_index`) | 557 |
| ClickBench, 2026-12-25 | | 1,947 (1,431 with `ignore_index`) | 1,235 |
| Typical scripts, 2K rows | 227 | 409 | |
| Typical scripts, 20K rows | 484 | 495 | |
| Typical scripts, 300K rows | 4,047 | 2,067 | |
| Typical scripts, 2M rows | 30,946 | 10,470 | |

| Single steps | Rows | Eager | Captured |
|---|---:|---:|---:|
| `apply` of a function with a branch, `axis=1` | 300K | 2,240 | 13 |
| `str.split("-").str[0]` | 1M | 1,223 | 83 |
| `to_datetime` of ISO dates | 2M | 309 | 15 |
| `df["r"] =` a rolling mean in 20,000 groups | 2M | 822 | 155 |
| `groupby.apply` of a weighted mean, 1,000 groups | 2M | 291 | 63 |
| `apply` of a mean of some rows, `g[g.w > 0]["v"]`, 5,000 groups | 500K | 1,632 | 26 |
| `agg` of a quantile range, 5,000 groups | 500K | 2,020 | 48 |
| `groupby.describe`, 5,000 groups | 500K | 2,875 | 90 |
| `melt` of three columns | 1M | 73 | 35 |
| `crosstab` with margins | 1M | 187 | 57 |
| `drop_duplicates` of two columns, `keep="last"` | 2M | 138 | 84 |
| `groupby.ffill` | 2M | 42 | 46 |
| `resample("ME")` mean, or `"W"`, times in no order | 2M | 920 | 70 |
| `groupby(["k", pd.Grouper(freq="ME")])` mean | 2M | 1,278 | 109 |

Single steps on 2M rows, 2026-12-26, before and after a round on steps that were no
faster than eager:

| Step | Eager | Before | Now |
|---|---:|---:|---:|
| `groupby("u").nunique` of text | 232 | 2,754 | 80 |
| `nunique` of the whole frame | 854 | 422 | 371 |
| `duplicated` of two columns | 1,550 | 1,361 | 173 |
| `sort_values` by text | 922 | 871 | 297 |
| `rank` | 281 | 283 | 98 |
| `dt.strftime("%Y-%m-%d")` | 374 | 387 | 30 |
| `dt.date` | 276 | 271 | 61 |
| a column from `np.select` of texts | 195 | 202 | 83 |
| `corr` of four columns, one with missing values | 95 | 197 | 64 |
| `describe` with a column of dates | 311 | 316 | 166 |

The typical scripts have few of these: 3.4 to 3.5 s at 1M rows before and after (eager
11.2). Still no faster than eager: windows of a duration (the engine's own are not
either), outer joins, and `where`, `mask` and `stack`, which are single copies.

Many small steps, 2026-12-26, before and after small tables went to eager pandas:

| In a loop or a function | Eager | Before | Now |
|---|---:|---:|---:|
| 100 times `(column * array).sum()`, 200 rows | 8 | 35 | 16 |
| A function of a row that looks a value up, 1,000 rows | 300 | 3,800 | 455 |
| The same with a filter | 290 | 2,580 | 530 |
| `w.apply(lambda x: x / w.apply("sum", axis=1))`, 200 columns | 32 | 334 | 50 |
| `for _, g in d.groupby("k"): g.loc[g["s"].idxmax(), "k"]`, 100 groups | 7 | 125 | 16 |

The 32 typical scripts together, 2026-12-26, in ms, before and after most steps on small
tables went to eager pandas:

| Rows | Eager | Before | Now |
|---:|---:|---:|---:|
| 100 | 184 | 352 | 227 |
| 1,000 | 197 | 347 | 223 |
| 10,000 | 349 | 424 | 329 |
| 20,000 | 493 | 476 | 403 |
| 40,000 | 730 | 586 | 583 |

What is left on small frames is 0.1 to 0.2 ms a step for capture itself. `labels.py`
has what made the most difference: an `Index` of names is cached, and columns are picked and put together
as blocks, not by way of Series. Totals that differ in the last digit put rows of
nearly equal ones in another order (`customers` and `rfm` in the typical scripts). Code that is one pass over one column after the other
gains little from a plan; the gain there is from kernels that use all cores.
Between captured and hand-written queries lie numbers that are needed at once and the
tracing itself, 4 to 5 ms for a TPC-H query.
