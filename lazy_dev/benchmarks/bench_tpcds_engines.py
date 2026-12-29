#!/usr/bin/env python3
"""
TPC-DS: lazy pandas vs Polars (lazy), DuckDB and Quixote on one machine.

Every engine runs the same 99 queries on the same data, timed as best-of-N
after a warm-up run, with the result fully materialized:

- lazy pandas: ``pandas.lazy.sql`` on pandas frames, parsing and planning
  included
- Polars: hand-written ``LazyFrame`` translations (``collect()``)
- DuckDB: the same SQL text as lazy pandas, on native DuckDB tables
- Quixote (Parquet source only): the same SQL text; see sql_engines.py for
  this engine and for how DuckDB is run

The Polars translations and the SQL text they answer to come from the
``cudf-polars`` package (Apache-2.0, NVIDIA), which has each query in both
forms with the qualification parameters of the specification. They are not
part of this repository, and nothing of cudf or a GPU is needed to use them::

    pip download --no-deps cudf-polars-cu12 -d /tmp/cudf
    unzip -d /tmp/cudf/src /tmp/cudf/cudf_polars_cu12-*.whl
    python lazy_dev/benchmarks/bench_tpcds.py --make DIR --sf 1
    python lazy_dev/benchmarks/bench_tpcds_engines.py --data DIR --cudf /tmp/cudf/src

That text differs in places from DuckDB's own copy of the queries, which
``bench_tpcds.py`` runs, so times of the two scripts are not comparable.

``--source memory`` (default) gives each engine its own native tables, loaded
before the clock starts. ``--source parquet`` makes every engine read the
Parquet files inside the timed query. ``--polars-engine streaming`` uses
Polars' streaming engine.

Each result is compared with DuckDB's, rows in any order. Where ``LIMIT``
cuts through ties, the rows themselves are ambiguous. A query whose rows
differ is marked and explained in the output, and stays in the totals;
``--no-validate`` skips the check.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
from decimal import Decimal
import importlib
import json
import math
import os
from pathlib import Path
import sys
import time
import types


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

import polars as pl
from sql_engines import (
    duckdb_connection,
    quixote,
    quixote_session,
    run_duckdb,
    run_quixote,
)

import pandas as pd
from pandas.lazy import (
    scan,
    sql,
)

ENGINES = ["lazy pandas", "Polars", "DuckDB", "Quixote"]
_PACKAGE = "cudf_polars.streaming.benchmarks"


@dataclasses.dataclass
class _QueryResult:
    # what the translations return; only the frame is used here
    frame: pl.LazyFrame
    sort_by: object = None
    nulls_last: object = None
    sort_keys: object = None
    limit: object = None


def load_queries(source: Path, tables: dict[str, pl.LazyFrame]) -> dict:
    """
    ``{number: (sql text, function returning a LazyFrame)}``.

    The parent packages import cudf, which needs a GPU; empty stand-ins for
    them leave only the query modules to import.
    """
    name = ""
    for part in _PACKAGE.split("."):
        name = f"{name}.{part}" if name else part
        package = types.ModuleType(name)
        package.__path__ = [str(source / name.replace(".", "/"))]
        sys.modules[name] = package
    utils = types.ModuleType(f"{_PACKAGE}.utils")
    utils.QueryResult = _QueryResult
    utils.COUNT_DTYPE = pl.UInt32()
    utils.get_data = lambda path, table, suffix="": tables[table]
    sys.modules[utils.__name__] = utils

    config = types.SimpleNamespace(
        scale_factor=1, qualification=True, dataset_path="", suffix=""
    )
    queries = {}
    for n in range(1, 100):
        module = importlib.import_module(f"{_PACKAGE}.pdsds_queries.q{n}")
        text = module.duckdb_impl(config).strip().rstrip(";")
        queries[n] = (text, lambda f=module.polars_impl: f(config).frame)
    return queries


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------
def _cell(value):
    if value is None or value is pd.NA or value is pd.NaT or value != value:
        return None
    if isinstance(value, (dt.datetime, dt.date)):
        return str(value)[:10]
    if isinstance(value, str):
        return value.rstrip()
    if isinstance(value, Decimal):
        return float(value)
    return value.item() if hasattr(value, "item") else value


def _rows(result) -> list[tuple]:
    if isinstance(result, pd.DataFrame):
        columns = [result.iloc[:, i].astype(object) for i in range(result.shape[1])]
        rows = zip(*columns, strict=True)
    elif isinstance(result, pl.DataFrame):
        rows = result.rows()
    else:
        rows = zip(*(c.to_pylist() for c in result.columns), strict=True)
    return [tuple(map(_cell, row)) for row in rows]


def _key(row: tuple) -> tuple:
    # numbers rounded, so that rows equal but for their last digits sort alike
    return tuple(
        (0, "")
        if v is None
        else (1, float(f"{v:.5g}"))
        if isinstance(v, (int, float))
        else (2, str(v))
        for v in row
    )


def _same(a, b) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6)
    return a == b


def difference(result, expected) -> str:
    """Empty if the two results have the same rows, in any order."""
    got, want = sorted(_rows(result), key=_key), sorted(_rows(expected), key=_key)
    if len(got) != len(want):
        return f"{len(got)} rows for {len(want)}"
    unequal = [
        (g, w)
        for g, w in zip(got, want, strict=True)
        if len(g) != len(w) or not all(map(_same, g, w))
    ]
    if unequal:
        return f"{len(unequal)} of {len(want)} rows differ, {unequal[0]}"
    return ""


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--data", type=Path, required=True, help="dir of the tables")
    ap.add_argument("--cudf", type=Path, required=True, help="unpacked cudf-polars")
    ap.add_argument("--queries", default=None, help="comma list, e.g. 1,6")
    ap.add_argument("--engines", default=None, help="comma list of engines")
    ap.add_argument("--source", choices=["memory", "parquet"], default="memory")
    ap.add_argument("--storage", choices=["numpy", "arrow"], default="numpy")
    ap.add_argument("--polars-engine", default="auto", help="e.g. streaming")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--no-validate", action="store_true")
    ap.add_argument("--json", type=Path, help="write the times here")
    args = ap.parse_args()

    engines = (
        [e for e in ENGINES if e in args.engines.split(",")]
        if args.engines
        else list(ENGINES)
    )
    if "Quixote" in engines and (quixote is None or args.source == "memory"):
        engines.remove("Quixote")
    which = [int(q) for q in args.queries.split(",")] if args.queries else range(1, 100)
    pd.set_option("compute.lazy.threads", args.threads)
    con = duckdb_connection(args.threads)
    session = quixote_session(args.threads) if "Quixote" in engines else None
    lazy_tables, polars_tables = {}, {}
    for path in sorted(args.data.glob("*.parquet")):
        name = path.stem
        if args.source == "parquet":
            con.execute(f"CREATE VIEW {name} AS SELECT * FROM '{path}'")
            lazy_tables[name] = scan(path)
            polars_tables[name] = pl.scan_parquet(path)
            if session is not None:
                session.register(name, session.scan_parquet(path))
            continue
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM '{path}'")
        if "lazy pandas" in engines:
            backend = {"dtype_backend": "pyarrow"} if args.storage == "arrow" else {}
            lazy_tables[name] = pd.read_parquet(path, **backend)
        polars_tables[name] = pl.read_parquet(path).lazy()
    queries = load_queries(args.cudf, polars_tables)

    runners = {
        "lazy pandas": lambda n: sql(queries[n][0], lazy_tables).collect(),
        "Polars": lambda n: queries[n][1]().collect(engine=args.polars_engine),
        "DuckDB": lambda n: run_duckdb(con, queries[n][0]),
        "Quixote": lambda n: run_quixote(session, queries[n][0]),
    }

    print(
        f"TPC-DS, source={args.source}, storage={args.storage}, "
        f"polars engine={args.polars_engine}, threads={args.threads}, "
        f"best of {args.runs}, times in ms"
    )
    print(f"{'query':>6} " + " ".join(f"{e:>12}" for e in engines))
    times: dict[str, dict[int, float]] = {e: {} for e in engines}
    notes: dict[str, dict[int, str]] = {e: {} for e in engines}
    for n in which:
        expected = None if args.no_validate else runners["DuckDB"](n)
        for engine in engines:
            run = runners[engine]
            try:
                result = run(n)  # warm-up, and the result that is validated
            except Exception as err:
                times[engine][n] = math.nan
                notes[engine][n] = f"{type(err).__name__}: {str(err)[:200]}"
                continue
            if expected is not None and (note := difference(result, expected)):
                notes[engine][n] = note
            del result
            best = math.inf
            for _ in range(args.runs):
                start = time.perf_counter()
                run(n)
                best = min(best, time.perf_counter() - start)
            times[engine][n] = best * 1e3
        print(
            f"{'q' + str(n):>6} "
            + " ".join(
                f"{times[e][n]:>11.1f}{'*' if n in notes[e] else ' '}" for e in engines
            ),
            flush=True,
        )
        for e in engines:
            if n in notes[e]:
                print(f"       * {e}: {notes[e][n][:400]}")

    ran = [n for n in which if not any(math.isnan(times[e][n]) for e in engines)]
    print(f"\nRan on every engine: {len(ran)}/{len(list(which))}")
    for e in engines:
        ts = [times[e][n] for n in ran]
        if ts:
            geomean = math.exp(sum(map(math.log, ts)) / len(ts))
            print(f"{e:>12}: total {sum(ts):>9.1f} ms, geomean {geomean:>7.1f}")
    if args.json:
        args.json.write_text(json.dumps({"times": times, "notes": notes}))


if __name__ == "__main__":
    main()
