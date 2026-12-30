# Planning

How a query becomes operators: the logical plan and the planner after the optimizer. The
optimizer's passes are in [OPTIMIZER.md](OPTIMIZER.md), how the operators run in
[ENGINE_DESIGN.md](ENGINE_DESIGN.md).

```
methods of LazyDataFrame ─> logical plan ─> optimizer ─> planner ─> operators ─> pipelines
```

## Logical Planning

### Construction

Every `LazyDataFrame` verb is non-executing and immutable: it wraps the
current plan in one new node and returns a new `LazyDataFrame`.

```python
def filter(self, predicate: Expr) -> LazyDataFrame:
    return LazyDataFrame(Filter(self._plan, predicate), self._schema)
```

Schema-changing verbs (`select`, `with_columns`, `group_by().agg`, `join`,
`set_index`, …) call `new_plan.resolve_schema()` **at construction time**, so
schema errors surface where the user wrote the bug, not at `collect()`:
unknown columns, ambiguous post-join references (with a message naming both
suffixed candidates), incompatible `concat` inputs, missing aliases.

### The `LogicalPlan` contract

Every node implements three things (`plan.py`):

| Method | Purpose |
|---|---|
| `resolve_schema()` | Output `Schema`; computed once and cached per node (`_cached_schema`) since physical planning re-reads schemas repeatedly |
| `children()` | Tree traversal for the optimizer and planners |
| `estimate_row_count()` | Best-effort cardinality: sources report lengths, Parquet uses file metadata, `Limit` caps, `Concat` sums; `Filter` applies predicate-aware selectivity (`optimize/cardinality.py` — `1/NDV`, histograms, least and greatest values, share of missing values; fixed shares where nothing is known), grouped aggregates use the group key's NDV. `None` still poisons upward when a source is unknown |

Row estimates exist purely to inform physical decisions (join build-side
selection); they are never required for correctness.

### Optimization and caching

`LazyDataFrame._get_optimized_plan()` memoizes the optimizer's output per
object, so `explain()` followed by `collect()` plans once. Plans are shared
structurally (nodes are immutable), so reusing a `LazyDataFrame` as the base
for several queries duplicates nothing.

## The planner

`PhysicalPlanner.plan` (`planning/planner.py`) works in four steps.

**1. Parts that a query has twice** run once:

| Module | Finds |
|---|---|
| `repeated_subplans.py` | equal group-bys, distincts and semi joins, whatever their columns are called |
| `totals_in_one.py` | totals of the same joins under different conditions |
| `shared_right_sides.py` | a group-by that several semi joins read, for the rows these ask about |
| `one_read.py` | aggregates of one file under different filters |

A plan object that is used twice, such as a query that two others start from, is computed
once too.

**2. Each node becomes an operator** (`_plan_recursive`): `Filter` a `PhysicalFilter`,
`Aggregate` a `PhysicalHashAggregate`, `Join` a `PhysicalHashJoin`, and so on. The input of
an operator that needs all rows is wrapped in `PhysicalMaterialize`, which copies nothing:
it marks where a pipeline ends.

**3. Neighbours become one operator** (`fusion.py`, `join_chains.py`):

| Together | Runs as |
|---|---|
| filters, projections and limits | `PhysicalFusedPipeline` |
| a filter below a group-by | one pass over the rows that adds up as it filters |
| inner joins | `PhysicalJoinChain`, whose tables are looked up row by row |
| the group-by above a chain | sums per morsel, inside the chain |

**4. Operators are told of each other** (`_finished`): that a sort may leave columns to be
gathered later, that a chain may keep a table's rows by number, which conditions on the
groups can drop them early.

`first_groups.py` works beside this: a group-by with `head(k)` and no sort first looks for
its groups in the first rows, each time the query is collected.

## Planned, or decided while running

| Planned | Decided while running |
|---|---|
| which operators, and where pipelines end | the way a group-by or join takes, by the keys and sizes it sees |
| columns read and filters given to a scan | the order of a chain's lookups, by the share of rows each keeps |
| the order of joins, from statistics and samples | whether a table is held, streamed or split, from the sizes in the files and the budget |
| whether the order of an operator's rows can be seen | the number of threads, by the rows there are |

Which kernel runs is decided by neither, but by the storage of the columns when the step
runs ([STORAGE_DECIDES.md](STORAGE_DECIDES.md)). Estimates of rows only choose between ways to
the same answer.

## The contract of an operator

| Member | |
|---|---|
| `execute(context)` | the whole result as an `ArrayDict` |
| `execute_batches(context)` | the result in batches; by default `execute()` as one |
| `supports_streaming` | it can work on one batch at a time |
| `is_pipeline_breaker` | it needs all rows before it gives any |
| `output_schema` | names and types, those of the logical node |

`ExecutionContext` carries what belongs to one query: the memory budget, strict mode, the
names of the index, the number of workers.
