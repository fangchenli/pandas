#!/usr/bin/env python3
"""
The 99 TPC-DS queries from their SQL text (``pandas.lazy.sql``).

Each answer is compared with DuckDB's for the same text and the same tables,
whose decimals are read as floats by both. The queries come from DuckDB's
``tpcds`` extension, and are not part of this repository.

Usage::

    python lazy_dev/benchmarks/bench_tpcds.py --make DIR --sf 1
    python lazy_dev/benchmarks/bench_tpcds.py --data DIR [--queries 1,6]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import duckdb
from sql_engines import (
    copy_options,
    duckdb_connection,
)

import pandas as pd
from pandas.lazy import (
    UnsupportedSQLError,
    scan,
    sql,
)
from pandas.tests.lazy.sql_cases import (
    cell,
    in_any_order,
)


def make(directory: Path, sf: float, extension: str, version: str) -> None:
    con = duckdb.connect()
    if extension == "tpcds":
        con.execute("INSTALL tpcds")
    con.execute(f"LOAD '{extension}'")
    con.execute(f"CALL dsdgen(sf = {sf})")
    directory.mkdir(parents=True, exist_ok=True)
    for (name,) in con.execute("SHOW TABLES").fetchall():
        columns = con.execute(f"DESCRIBE {name}").fetchall()
        plain = ", ".join(
            f"{column}::DOUBLE AS {column}" if kind.startswith("DECIMAL") else column
            for column, kind, *_ in columns
        )
        path = directory / f"{name}.parquet"
        con.execute(
            f"COPY (SELECT {plain} FROM {name}) TO '{path}' ({copy_options(version)})"
        )
    queries = dict(
        con.execute("SELECT query_nr, query FROM tpcds_queries()").fetchall()
    )
    (directory / "queries.json").write_text(json.dumps(queries))


def rounded(row):
    # (long sums of floats differ in their last digits)
    return tuple(float(f"{v:.7g}") if isinstance(v, float) else v for v in row)


def outcome(query, con, tables):
    start = time.perf_counter()
    expected = [rounded(map(cell, row)) for row in con.execute(query).fetchall()]
    theirs = time.perf_counter() - start
    start = time.perf_counter()
    try:
        result = sql(query, tables).collect()
    except UnsupportedSQLError as err:
        return f"not supported: {err}", theirs, 0
    except Exception as err:
        return f"ERROR {type(err).__name__}: {err}", theirs, 0
    ours = time.perf_counter() - start
    columns = [result.iloc[:, i].astype(object) for i in range(result.shape[1])]
    got = [rounded(map(cell, row)) for row in zip(*columns, strict=True)]
    if got == expected:
        return "yes", theirs, ours
    if in_any_order(got) == in_any_order(expected):
        return "yes, ties in another order", theirs, ours
    return (
        f"NO: {got[:3]} for {expected[:3]}, {len(got)}/{len(expected)} rows",
        theirs,
        ours,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make", type=Path, help="write the tables and queries here")
    ap.add_argument("--extension", default="tpcds", help="path of the extension")
    ap.add_argument("--sf", type=float, default=1.0)
    ap.add_argument("--parquet-version", choices=["V1", "V2"], default="V1")
    ap.add_argument("--data", type=Path)
    ap.add_argument("--queries", help="comma list, e.g. 1,6")
    ap.add_argument("--storage", choices=("numpy", "arrow", "parquet"), default="numpy")
    args = ap.parse_args()

    if args.make is not None:
        make(args.make, args.sf, args.extension, args.parquet_version)
        return
    con = duckdb_connection(os.cpu_count())
    tables = {}
    for path in sorted(args.data.glob("*.parquet")):
        con.execute(f"CREATE TABLE {path.stem} AS SELECT * FROM '{path}'")
        if args.storage == "parquet":
            tables[path.stem] = scan(path)
        else:
            backend = {"dtype_backend": "pyarrow"} if args.storage == "arrow" else {}
            tables[path.stem] = pd.read_parquet(path, **backend)
    queries = json.loads((args.data / "queries.json").read_text())
    chosen = args.queries.split(",") if args.queries else list(queries)

    print("| query | valid | lazy pandas ms | DuckDB ms |")
    print("|---|---|---|---|")
    for number in chosen:
        valid, theirs, ours = outcome(queries[number], con, tables)
        print(
            f"| q{number} | {valid} | {ours * 1e3:.0f} | {theirs * 1e3:.0f} |",
            flush=True,
        )


if __name__ == "__main__":
    main()
