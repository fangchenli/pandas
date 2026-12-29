# Benchmarks

Newest totals beside eager pandas, Polars, DuckDB and Quixote:
[../docs/PROPOSAL.md](../docs/PROPOSAL.md#how-fast). Earlier runs, with every
query, on 4 and 16 threads: [THREE_ENGINES.md](THREE_ENGINES.md).

## Three public benchmarks

| Benchmark | Script | Compares with |
|---|---|---|
| TPC-H, 22 queries | `bench_tpch_engines.py` | Polars, DuckDB, GooseDB, Quixote |
| TPC-DS, 99 queries from SQL | `bench_tpcds_engines.py` | Polars, DuckDB, Quixote |
| ClickBench, 43 queries | `bench_clickbench.py` | Polars, DuckDB, ClickHouse, Quixote |

Each tells how to get its data (`--help`), reads frames in memory or Parquet files
(`--source`), and takes `--threads`. The answers of all engines are compared. TPC-DS and
ClickBench queries are not in this repository, for their licences; the scripts load them.

What makes a comparison fair:

- **Every engine reads its own format**, converted once before the clock starts.
- **DuckDB is timed with `con.execute(sql)`** and keeps the footers of files
  (`sql_engines.py`): `con.sql(sql)` plans each query twice.
- **Least time of several runs**, after one that does not count.
- **Old and new in turns.** The speed of a shared machine drifts by 5 to 25%, so two
  versions are run one after the other, several times.
- **Nothing else runs** meanwhile.

More of that kind: `bench_tpch.py` (the lazy and Polars queries of TPC-H, checked against
DuckDB), `bench_tpcds.py` and `bench_sql.py` (SQL text, checked against DuckDB),
`bench_h2o.py` (group-bys and joins of the H2O benchmark), `sql_suites.py` (the test suites
of DuckDB and DataFusion).

## Single operations

`python run_all.py` runs the `bench_*.py` that need no data of their own; `python run_all.py
sort` runs one, and `--quick` takes smaller tables. `bench_sort`, `bench_filter`, `bench_join`,
`bench_aggregations` and `bench_streaming` compare with a run saved on the same machine:

```bash
python bench_sort.py --update-baseline    # before a change
python bench_sort.py                      # after it: fails if something is 25% slower
```

They are not run by CI, whose machines are too uneven to time anything.

## Where the time goes

Profile with [chronon](https://github.com/hudson-trading/chronon), which sees Python,
Cython and Arrow's threads in one picture. Beside it:

| Script | Tells |
|---|---|
| `idle_cores.py` | from a chronon profile: how long how many threads ran, and what ran while few did |
| `profile_serial_sections.py` | which operators use one thread |
| `profile_thread_scaling.py` | how each query scales with threads |
| `profile_page_faults.py` | time spent on fresh memory |
| `profile_physical_planner.py`, `bench_planning_phases.py` | time before a query runs |
| `count_exchanges.py` | how often rows would move between workers |

## The rest

Reproducers for the notes in [../docs/upstream](../docs/upstream/README.md): `acero_*.py`,
`arrow_*.py`, `bench_arrow_string_groupby.py`, `differential_probe.py`,
`pandas_eager_gaps_repro.py`, `spike_freethreaded_join.py`, `substrait_*.py` and
`translate_datafusion.py`.

`log/` has the measurements of each round of work on TPC-H and ClickBench, with their machines
and dates.
