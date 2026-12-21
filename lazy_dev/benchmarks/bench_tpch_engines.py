#!/usr/bin/env python3
"""
TPC-H: lazy pandas vs Polars (lazy), DuckDB and GooseDB on one machine.

Every engine runs the same 22 queries on the same data, each on its own
native in-memory input, timed as best-of-N after a warm-up run, with the
result fully materialized:

- lazy pandas: the ``lp_q*`` translations in bench_tpch.py on pandas frames
  (decimals as float64, as bench_tpch.load_tables builds them)
- Polars: the ``pl_q*`` translations on Polars frames converted once, up
  front, from those pandas frames (``LazyFrame.collect()``)
- DuckDB: the TPC-H SQL in tpch_sql/ on native DuckDB tables
- GooseDB: the same SQL on the parquet tables registered as in-memory Arrow
  (``pygoose`` embedded engine)

Each result is validated against DuckDB's (bench_tpch.validate).

Data comes from ``tpchgen-cli`` (pip install tpchgen-cli), which writes the
standard dbgen tables as parquet, so DuckDB's tpch extension is not needed:

    tpchgen-cli parquet -s 1 --output-dir=/tmp/tpch
    python lazy_dev/benchmarks/bench_tpch_engines.py --data /tmp/tpch

The SQL in tpch_sql/ is the standard TPC-H query text with the validation
substitution parameters, taken from GooseDB's repository
(crates/goose-sample/src/tpch_sql, Apache-2.0).
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).parent))


def _threads_from_argv() -> int | None:
    # Polars sizes its pool when it is imported, so the thread count has to
    # be in the environment before the imports below.
    for i, arg in enumerate(sys.argv):
        if arg == "--threads" and i + 1 < len(sys.argv):
            return int(sys.argv[i + 1])
        if arg.startswith("--threads="):
            return int(arg.split("=", 1)[1])
    return None


if _threads_from_argv() is not None:
    os.environ["POLARS_MAX_THREADS"] = str(_threads_from_argv())

import bench_tpch
import duckdb
import polars as pl
import pyarrow.parquet as pq

SQL_DIR = Path(__file__).parent / "tpch_sql"
try:
    import pygoose
except ImportError:
    # not packaged for every platform; the other engines still run
    pygoose = None

ENGINES = ["lazy pandas", "Polars", "DuckDB"]
if pygoose is not None:
    ENGINES.append("GooseDB")


def _decimals_to_float(df):
    """SQL engines return DECIMAL aggregates; compare them as float64."""
    from decimal import Decimal

    for c in df.columns:
        if df[c].dtype == object and len(df) and isinstance(df[c].iloc[0], Decimal):
            df[c] = df[c].astype("float64")
    return df


def best_of(fn, warm: int, runs: int) -> float:
    for _ in range(warm):
        fn()
    best = float("inf")
    for _ in range(runs):
        start = time.perf_counter()
        fn()
        best = min(best, (time.perf_counter() - start) * 1000)
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dir of tpchgen-cli parquet")
    ap.add_argument("--queries", default=None, help="comma list, e.g. 1,6")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--report", default=None, help="write markdown report here")
    args = ap.parse_args()
    data = Path(args.data)
    which = (
        [int(q) for q in args.queries.split(",")]
        if args.queries
        else sorted(bench_tpch.QUERIES)
    )

    con = duckdb.connect()
    con.execute(f"SET threads = {args.threads}")
    import pandas as pd

    pd.set_option("compute.lazy.threads", args.threads)
    assert pl.thread_pool_size() == args.threads or _threads_from_argv() is None
    for name in bench_tpch.TABLES:
        path = data / f"{name}.parquet"
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM read_parquet('{path}')")
    tables = bench_tpch.load_tables(con)
    pl_tables = {name: pl.from_pandas(df) for name, df in tables.items()}
    if pygoose is not None:
        goose = pygoose.connect(num_threads=args.threads)
        for name in bench_tpch.TABLES:
            goose.register(name, pq.read_table(data / f"{name}.parquet"))

    sql = {n: (SQL_DIR / f"q{n:02d}.sql").read_text() for n in which}
    runners = {
        "lazy pandas": lambda n: bench_tpch.QUERIES[n][0](tables).collect(
            use_physical_planner=True
        ),
        "Polars": lambda n: bench_tpch.QUERIES[n][1](pl_tables),
        "DuckDB": lambda n: con.sql(sql[n]).to_arrow_table(),
        "GooseDB": lambda n: goose.sql(sql[n]).to_arrow(),
    }
    as_pandas = {
        "lazy pandas": lambda r: r,
        "Polars": lambda r: r.to_pandas(),
        "DuckDB": lambda r: _decimals_to_float(r.to_pandas()),
        "GooseDB": lambda r: _decimals_to_float(r.to_pandas()),
    }

    print(
        f"TPC-H, lineitem={len(tables['lineitem']):,} rows, "
        f"threads={args.threads}, best of {args.runs}, times in ms"
    )
    print(f"{'query':>6} " + " ".join(f"{e:>12}" for e in ENGINES))
    rows = []
    for n in which:
        ref = _decimals_to_float(con.execute(sql[n]).df())
        times, flags = {}, {}
        for engine in ENGINES:
            run = runners[engine]
            if engine == "Polars":

                def run(n, _f=bench_tpch.QUERIES[n][1]):
                    out = _f(pl_tables)
                    return out.collect() if hasattr(out, "collect") else out

            try:
                ok, msg = bench_tpch.validate(as_pandas[engine](run(n)), ref)
                flags[engine] = "" if ok else f" ({msg})"
                times[engine] = best_of(lambda run=run: run(n), 1, args.runs)
            except Exception as err:  # report and keep going
                flags[engine] = f" (error: {type(err).__name__}: {str(err)[:80]})"
                times[engine] = float("nan")
        rows.append((n, times, flags))
        print(
            f"{'q' + str(n):>6} "
            + " ".join(f"{times[e]:>11.1f}{'*' if flags[e] else ' '}" for e in ENGINES)
        )
        for e in ENGINES:
            if flags[e]:
                print(f"         {e}: {flags[e].strip()}")

    clean = [r for r in rows if not any(r[2].values())]
    summary = {}
    for e in ENGINES:
        vals = [r[1][e] for r in clean]
        summary[e] = (
            sum(vals),
            math.exp(sum(math.log(v) for v in vals) / len(vals)) if vals else math.nan,
        )
    print(f"\nqueries valid on every engine: {len(clean)}/{len(rows)}")
    for e in ENGINES:
        total, geo = summary[e]
        print(f"{e:>12}: total {total:9.1f} ms   geomean {geo:8.1f} ms")

    if args.report:
        _write_report(args, rows, clean, summary, len(tables["lineitem"]))


def _write_report(args, rows, clean, summary, n_lineitem) -> None:
    import platform

    import pandas as pd

    lines = [
        "# TPC-H: lazy pandas vs Polars, DuckDB and GooseDB",
        "",
        f"Generated by `lazy_dev/benchmarks/bench_tpch_engines.py` on "
        f"{time.strftime('%Y-%m-%d')}: lineitem {n_lineitem:,} rows, "
        f"{args.threads} threads ({platform.machine()}, {os.cpu_count()} CPUs), "
        f"best of {args.runs} after a warm-up run. Each engine runs on its own "
        f"in-memory input; results are validated against DuckDB.",
        "",
        f"Versions: pandas {pd.__version__}, polars {pl.__version__}, "
        f"duckdb {duckdb.__version__}, pygoose "
        f"{pygoose.version() if pygoose is not None else 'not installed'}.",
        "",
        "| query | " + " | ".join(f"{e} (ms)" for e in ENGINES) + " |",
        "|---:|" + "---:|" * len(ENGINES),
    ]
    for n, times, flags in rows:
        cells = []
        for e in ENGINES:
            t = times[e]
            cells.append(("n/a" if math.isnan(t) else f"{t:.1f}") + flags[e])
        lines.append(f"| q{n} | " + " | ".join(cells) + " |")
    lines += [
        "",
        f"Queries valid on every engine: {len(clean)}/{len(rows)}. "
        "Totals and geometric means are over those queries.",
        "",
        "| engine | total (ms) | geomean (ms) | geomean vs lazy pandas |",
        "|---|---:|---:|---:|",
    ]
    base = summary["lazy pandas"][1]
    for e in ENGINES:
        total, geo = summary[e]
        lines.append(f"| {e} | {total:.1f} | {geo:.1f} | {base / geo:.2f}x |")
    Path(args.report).write_text("\n".join(lines) + "\n")
    print(f"report written to {args.report}")


if __name__ == "__main__":
    main()
