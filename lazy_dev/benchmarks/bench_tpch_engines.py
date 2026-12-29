#!/usr/bin/env python3
"""
TPC-H: lazy pandas vs Polars (lazy), DuckDB, GooseDB and Quixote.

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

``--source parquet`` makes lazy pandas, Polars, DuckDB and Quixote read the same
Parquet files inside the timed query instead: copies of the data with
decimals as float64 and dates as timestamps, written once by DuckDB, with
``--parquet-version V2`` in the newer encodings. sql_engines.py says how
DuckDB and Quixote are run.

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
import bench_tpch_scan
import duckdb
import polars as pl
import pyarrow.parquet as pq
from sql_engines import (
    copy_options,
    duckdb_connection,
    quixote,
    quixote_session,
    run_duckdb,
    run_quixote,
)

SQL_DIR = Path(__file__).parent / "tpch_sql"
try:
    import pygoose
except ImportError:
    # not packaged for every platform; the other engines still run
    pygoose = None

MEMORY_ENGINES = ["lazy pandas", "Polars", "DuckDB"]
if pygoose is not None:
    MEMORY_ENGINES.append("GooseDB")
PARQUET_ENGINES = ["lazy pandas", "Polars", "DuckDB"]
if quixote is not None:
    PARQUET_ENGINES.append("Quixote")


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


def float_parquet(data: Path, version: str) -> Path:
    """Copies of the tables with float64 for decimals, written once."""
    out = data / f"float_{version.lower()}"
    if out.exists():
        return out
    partial = data / f"float_{version.lower()}.partial"
    partial.mkdir(exist_ok=True)
    con = duckdb.connect()
    for name in bench_tpch.TABLES:
        source = f"read_parquet('{data / name}.parquet')"
        columns = []
        for column, kind, *_ in con.execute(
            f"DESCRIBE SELECT * FROM {source}"
        ).fetchall():
            if kind.startswith("DECIMAL"):
                columns.append(f"{column}::DOUBLE AS {column}")
            elif kind == "DATE":
                columns.append(f"{column}::TIMESTAMP AS {column}")
            else:
                columns.append(column)
        con.execute(
            f"COPY (SELECT {', '.join(columns)} FROM {source}) "
            f"TO '{partial / name}.parquet' ({copy_options(version)})"
        )
    partial.rename(out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dir of tpchgen-cli parquet")
    ap.add_argument("--queries", default=None, help="comma list, e.g. 1,6")
    ap.add_argument("--source", choices=["memory", "parquet"], default="memory")
    ap.add_argument("--parquet-version", choices=["V1", "V2"], default="V1")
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

    engines = MEMORY_ENGINES if args.source == "memory" else PARQUET_ENGINES
    con = duckdb_connection(args.threads)
    import pandas as pd

    pd.set_option("compute.lazy.threads", args.threads)
    assert pl.thread_pool_size() == args.threads or _threads_from_argv() is None
    if args.source == "parquet":
        files = float_parquet(data, args.parquet_version)
        paths = {name: files / f"{name}.parquet" for name in bench_tpch.TABLES}
        for name, path in paths.items():
            con.execute(f"CREATE VIEW {name} AS SELECT * FROM read_parquet('{path}')")
        # the queries of lazy pandas start from a frame's lazy()
        bench_tpch._lp = lambda table: table
        tables = bench_tpch_scan.scan_tables(str(files))
        pl_tables = {name: pl.scan_parquet(path) for name, path in paths.items()}
        if quixote is not None:
            session = quixote_session(args.threads)
            for name, path in paths.items():
                session.register(name, session.scan_parquet(path))
    else:
        for name in bench_tpch.TABLES:
            path = data / f"{name}.parquet"
            con.execute(f"CREATE TABLE {name} AS SELECT * FROM read_parquet('{path}')")
        tables = bench_tpch.load_tables(con)
        pl_tables = {name: pl.from_pandas(df) for name, df in tables.items()}
    if args.source == "memory" and pygoose is not None:
        goose = pygoose.connect(num_threads=args.threads)
        for name in bench_tpch.TABLES:
            goose.register(name, pq.read_table(data / f"{name}.parquet"))

    sql = {n: (SQL_DIR / f"q{n:02d}.sql").read_text() for n in which}
    runners = {
        "lazy pandas": lambda n: bench_tpch.QUERIES[n][0](tables).collect(
            use_physical_planner=True
        ),
        "Polars": lambda n: bench_tpch.QUERIES[n][1](pl_tables),
        "DuckDB": lambda n: run_duckdb(con, sql[n]),
        "Quixote": lambda n: run_quixote(session, sql[n]),
        "GooseDB": lambda n: goose.sql(sql[n]).to_arrow(),
    }
    as_pandas = {
        "lazy pandas": lambda r: r,
        "Polars": lambda r: r.to_pandas(),
        "DuckDB": lambda r: _decimals_to_float(r.to_pandas()),
        "GooseDB": lambda r: _decimals_to_float(r.to_pandas()),
        "Quixote": lambda r: _decimals_to_float(r.to_pandas()),
    }

    n_lineitem = con.execute("SELECT count(*) FROM lineitem").fetchall()[0][0]
    print(
        f"TPC-H, lineitem={n_lineitem:,} rows, source={args.source}, "
        f"files={args.parquet_version}, threads={args.threads}, "
        f"best of {args.runs}, times in ms"
    )
    print(f"{'query':>6} " + " ".join(f"{e:>12}" for e in engines))
    rows = []
    for n in which:
        ref = _decimals_to_float(con.execute(sql[n]).df())
        times, flags = {}, {}
        for engine in engines:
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
            + " ".join(f"{times[e]:>11.1f}{'*' if flags[e] else ' '}" for e in engines)
        )
        for e in engines:
            if flags[e]:
                print(f"         {e}: {flags[e].strip()}")

    clean = [r for r in rows if not any(r[2].values())]
    summary = {}
    for e in engines:
        vals = [r[1][e] for r in clean]
        summary[e] = (
            sum(vals),
            math.exp(sum(math.log(v) for v in vals) / len(vals)) if vals else math.nan,
        )
    print(f"\nqueries valid on every engine: {len(clean)}/{len(rows)}")
    for e in engines:
        total, geo = summary[e]
        print(f"{e:>12}: total {total:9.1f} ms   geomean {geo:8.1f} ms")

    if args.report:
        _write_report(args, engines, rows, clean, summary, n_lineitem)


def _write_report(args, engines, rows, clean, summary, n_lineitem) -> None:
    import platform

    import pandas as pd

    lines = [
        "# TPC-H: lazy pandas vs Polars, DuckDB and GooseDB",
        "",
        f"Generated by `lazy_dev/benchmarks/bench_tpch_engines.py` on "
        f"{time.strftime('%Y-%m-%d')}: lineitem {n_lineitem:,} rows, "
        f"{args.threads} threads ({platform.machine()}, {os.cpu_count()} CPUs), "
        f"best of {args.runs} after a warm-up run. Each engine runs on its own "
        f"input (source `{args.source}`); results are validated against DuckDB.",
        "",
        f"Versions: pandas {pd.__version__}, polars {pl.__version__}, "
        f"duckdb {duckdb.__version__}, pygoose "
        f"{pygoose.version() if pygoose is not None else 'not installed'}.",
        "",
        "| query | " + " | ".join(f"{e} (ms)" for e in engines) + " |",
        "|---:|" + "---:|" * len(engines),
    ]
    for n, times, flags in rows:
        cells = []
        for e in engines:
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
    for e in engines:
        total, geo = summary[e]
        lines.append(f"| {e} | {total:.1f} | {geo:.1f} | {base / geo:.2f}x |")
    Path(args.report).write_text("\n".join(lines) + "\n")
    print(f"report written to {args.report}")


if __name__ == "__main__":
    main()
