"""
TPC-H and ClickBench written in eager pandas: eager, captured, and by hand.

    python lazy_dev/capture/run_benchmarks.py tpch <dir of tpchgen-cli parquet>
    python lazy_dev/capture/run_benchmarks.py clickbench <dir of hits_<i>.parquet>

Each query runs as it is written (``queries_*.py``), through ``capture``, and as
the lazy query written by hand for ``lazy_dev/benchmarks``. The captured answer
is compared with eager's, and eager's with the hand-written one.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time

import duckdb

import pandas._testing as tm

from pandas.lazy.capture import capture

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))

import bench_clickbench
import bench_tpch
import queries_clickbench
import queries_tpch


def load(suite, data, files):
    con = duckdb.connect()
    if suite == "tpch":
        for name in bench_tpch.TABLES:
            path = data / f"{name}.parquet"
            con.execute(f"CREATE TABLE {name} AS SELECT * FROM read_parquet('{path}')")
        return bench_tpch.load_tables(con)
    path = bench_clickbench.normalized_parquet(data, files)
    return con.execute(f"SELECT * FROM read_parquet('{path}')").df()


def best_of(func, arg, runs):
    best = math.inf
    for _ in range(runs):
        start = time.perf_counter()
        result = func(arg)
        best = min(best, (time.perf_counter() - start) * 1000)
    return result, best


def same(suite, n, got, expected):
    """ "same", "ties" (equal up to the order or choice of ties) or "DIFF"."""
    try:
        tm.assert_frame_equal(got, expected, check_dtype=False)
        return "same"
    except AssertionError as err:
        why = " ".join(str(err).split())
    if suite == "tpch":
        equal = bench_tpch.validate(got, expected)[0]
    else:
        equal = bench_clickbench.matches(bench_clickbench.CHECKS[n], got, expected)
    return "ties" if equal else "DIFF: " + why[:150]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("suite", choices=["tpch", "clickbench"])
    ap.add_argument("data", type=Path)
    ap.add_argument("--files", type=int, default=2)
    ap.add_argument("--queries", help="comma list, e.g. 1,6")
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()
    data = load(args.suite, args.data, args.files)
    if args.suite == "tpch":
        eager = queries_tpch.QUERIES
        by_hand = {n: funcs[0] for n, funcs in bench_tpch.QUERIES.items()}
        tables = data
    else:
        eager = queries_clickbench.QUERIES
        by_hand = bench_clickbench.LAZY_PANDAS
        tables = data.lazy()
    which = [int(q) for q in args.queries.split(",")] if args.queries else eager

    print(f"{'':>4} {'eager':>8} {'captured':>9} {'by hand':>8}  answer")
    times = []
    for n in which:
        expected, eager_ms = best_of(eager[n], data, args.runs)
        captured = capture(eager[n])
        try:
            got, captured_ms = best_of(captured, data, args.runs)
            answer = same(args.suite, n, got, expected)
        except Exception as err:
            captured_ms, answer = math.nan, f"{type(err).__name__}: {str(err)[:150]}"
        hand, hand_ms = best_of(
            lambda t, n=n: by_hand[n](t).collect(use_physical_planner=True),
            tables,
            args.runs,
        )
        if same(args.suite, n, expected, hand).startswith("DIFF"):
            answer += "  (the eager query disagrees with the one by hand)"
        times.append((eager_ms, captured_ms, hand_ms))
        print(
            f"q{n:<3} {eager_ms:8.1f} {captured_ms:9.1f} {hand_ms:8.1f}  {answer}",
            flush=True,
        )
        session = captured.last_capture
        if session is not None:
            for kind, what, why in dict.fromkeys(session.events):
                if kind == "fallback":
                    print(f"        eager: {what} ({why})")
    done = [t for t in times if not math.isnan(t[1])]
    for i, name in enumerate(("eager", "captured", "by hand")):
        column = [t[i] for t in done]
        mean = math.exp(sum(map(math.log, column)) / len(column))
        print(f"{name:>9}: total {sum(column):9.1f} ms, geometric mean {mean:7.1f} ms")


if __name__ == "__main__":
    main()
