#!/usr/bin/env python3
"""
The 22 TPC-H queries from their SQL text (``pandas.lazy.sql``).

Each answer is validated against DuckDB's for the same text, and timed against
the hand-written lazy query of ``bench_tpch.py`` on the same tables. ``plan`` is
the time to read and translate the text; it is part of ``sql``.

Usage::

    python lazy_dev/benchmarks/bench_sql.py --sf 1
    python lazy_dev/benchmarks/bench_sql.py --data DIR --queries 1,6

``--data DIR`` reads ``DIR/<table>.parquet`` in place of generating the tables
with DuckDB's ``tpch`` extension, which has to be downloaded once.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

from bench_tpch import (
    QUERIES,
    TABLES,
    load_tables,
    make_duckdb,
    validate,
)
import duckdb

from pandas.lazy import sql

SQL_DIR = Path(__file__).parent / "tpch_sql"


def best(function, runs):
    """The shortest time of ``function`` in ms, and its last result."""
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        result = function()
        times.append(time.perf_counter() - start)
    return min(times) * 1e3, result


def collected(query):
    return query.collect() if hasattr(query, "collect") else query


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sf", type=float, default=1.0)
    ap.add_argument("--data", type=Path, help="directory of <table>.parquet")
    ap.add_argument("--queries", help="comma list, e.g. 1,6")
    ap.add_argument("--runs", type=int, default=5)
    args = ap.parse_args()

    if args.data is None:
        con = make_duckdb(args.sf)
    else:
        con = duckdb.connect()
        for name in TABLES:
            path = args.data / f"{name}.parquet"
            con.execute(f"CREATE TABLE {name} AS SELECT * FROM '{path}'")
    tables = load_tables(con)
    chosen = map(int, args.queries.split(",")) if args.queries else range(1, 23)

    print("| query | valid | plan ms | sql ms | hand-written ms |")
    print("|---|---|---|---|---|")
    totals = [0.0, 0.0, 0.0]
    for number in chosen:
        text = (SQL_DIR / f"q{number:02}.sql").read_text()
        plan, _ = best(lambda text=text: sql(text, tables), args.runs)
        ms, result = best(lambda text=text: sql(text, tables).collect(), args.runs)
        by_hand = QUERIES[number][0]
        hand, _ = best(lambda query=by_hand: collected(query(tables)), args.runs)
        valid, why = validate(result, con.execute(text).df())
        for i, value in enumerate((plan, ms, hand)):
            totals[i] += value
        shown = "yes" if valid else f"NO: {why}"
        print(f"| q{number} | {shown} | {plan:.0f} | {ms:.0f} | {hand:.0f} |")
    print("| total | | " + " | ".join(f"{value:.0f}" for value in totals) + " |")


if __name__ == "__main__":
    main()
