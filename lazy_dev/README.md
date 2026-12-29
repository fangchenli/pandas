# Lazy pandas

A prototype of lazy execution for pandas: a query is written with expressions, SQL or
ordinary eager code, optimized as a whole, and run on all cores by an engine for NumPy and
Arrow columns, also if the data does not fit in memory.

```python
from pandas.lazy import col, scan

(
    scan("events/*.parquet")
    .filter(col("value") > 100)
    .group_by("region")
    .agg(col("value").sum().alias("total"))
    .collect()
)
```

| To | Go to |
|---|---|
| see what it is and what it could become | [docs/PROPOSAL.md](docs/PROPOSAL.md) |
| try it | `python lazy_dev/docs/examples.py` |
| read the code | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), then `pandas/lazy/` |
| find a topic | [docs/README.md](docs/README.md) |
| measure it | [benchmarks/README.md](benchmarks/README.md) |

The folders here are not part of a pandas release: `docs`, `benchmarks`, `capture` and
`sql_export` (checks of these two parts on public code), `etl` (the workers on machines in
the cloud).

An experiment: names and behaviour change without notice.
