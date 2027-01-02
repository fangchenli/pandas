#!/usr/bin/env python3
"""
Lazy pandas — runnable tour.

A self-contained demonstration of the lazy execution prototype for the
design proposal in PROPOSAL.md. Requires only pandas (this branch) and
pyarrow; writes temporary files to a scratch directory it cleans up.

Usage:
    python lazy_dev/docs/examples.py
"""

from pathlib import Path
import shutil
import tempfile
import time

import numpy as np

import pandas as pd
from pandas.lazy import (
    col,
    lit,
    scan,
    sql,
    when,
)
from pandas.lazy.capture import capture

RNG = np.random.default_rng(42)


def header(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def make_events(n: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "region": RNG.choice(["east", "west", "north", "south"], n),
            "status": RNG.choice(["ok", "error", "timeout"], n, p=[0.9, 0.07, 0.03]),
            "value": RNG.exponential(100.0, n).round(2),
            "user": RNG.integers(0, n // 10 or 1, n),
        }
    )


def example_basics() -> None:
    header("1. Basics: build lazily, inspect, collect")
    df = make_events(1_000)

    ldf = (
        df.lazy()  # enter lazy mode
        .filter(col("status") == "ok")
        .with_columns((col("value") * 0.01).alias("value_pct"))
        .select("region", "value_pct")
    )
    print("Nothing has executed yet. The optimized plan:\n")
    print(ldf.explain())
    result = ldf.collect()  # an ordinary pd.DataFrame
    print(f"\ncollect() -> {type(result).__name__}, {len(result)} rows")
    print(result.head(3))


def example_expressions() -> None:
    header("2. Expressions: when/then, strings, window functions")
    df = pd.DataFrame(
        {
            "name": ["  Alice", "bob ", "CAROL", "dan", "  eve "],
            "score": [82, 95, 58, 73, 95],
        }
    )
    result = (
        df.lazy()
        .with_columns(
            col("name").str.strip().str.lower().alias("name"),
            when(col("score") >= 90)
            .then(lit("A"))
            .when(col("score") >= 70)
            .then(lit("B"))
            .otherwise(lit("C"))
            .alias("grade"),
            (-col("score")).rank().alias("rank"),  # rank by descending score
        )
        .sort("rank")
        .collect()
    )
    print(result)


def example_groupby_join() -> None:
    header("3. Group-by and join")
    events = make_events(10_000)
    regions = pd.DataFrame(
        {
            "region": ["east", "west", "north", "south"],
            "manager": ["amy", "ben", "cho", "dee"],
        }
    )
    result = (
        events.lazy()
        .filter(col("status") != "error")
        .group_by("region")
        .agg(
            col("value").sum().alias("total"),
            col("value").mean().alias("avg"),
            col("user").n_unique().alias("users"),
        )
        .join(regions.lazy(), on="region")
        .sort("total", descending=True)
        .collect()
    )
    print(result)


def example_optimizer() -> None:
    header("4. The optimizer at work")
    df = make_events(1_000)
    ldf = (
        df.lazy()
        .filter(col("value") > 10)
        .filter(col("status") == "ok")  # fused with the filter above
        .with_columns((col("value") * 2).alias("v2"), lit(1).alias("unused"))
        .select("region", "v2")  # 'unused' is pruned
        .sort("v2", descending=True)
        .head(5)  # Sort+Limit -> TopK
    )
    print("As written:\n")
    print(ldf.explain(optimized=False))
    print("\nAfter optimization (filters fused, projection pruned, TopK):\n")
    print(ldf.explain())


def example_scan(tmp: Path) -> None:
    header("5. Lazy file scans with pushdown (Parquet, glob)")
    for i in range(4):
        make_events(50_000).to_parquet(tmp / f"events_{i}.parquet")

    ldf = (
        scan(str(tmp / "events_*.parquet"))
        .filter(col("value") > 400)  # pushed into the Parquet reader
        .select("region", "value")  # only these columns are read
        .head(5)
    )
    print(ldf.explain(physical=True))
    print(ldf.collect())


def example_streaming(tmp: Path) -> None:
    header("6. Streaming execution: batches + early termination")
    path = tmp / "big.parquet"
    make_events(500_000).to_parquet(path)

    ldf = scan(str(path)).filter(col("status") == "timeout")
    batches = ldf.collect(streaming=True, batch_size=65536)
    total = 0
    for i, batch in enumerate(batches):
        total += len(batch)
        print(f"  batch {i}: {len(batch):>6} rows (running total {total})")
    print(f"Streamed {total} matching rows without materializing the scan.")

    t0 = time.perf_counter()
    head = scan(str(path)).head(10).collect()
    print(
        f"head(10) with early termination: {len(head)} rows "
        f"in {(time.perf_counter() - t0) * 1e3:.1f} ms"
    )


def example_pipeline_benchmark() -> None:
    header("7. Where lazy wins: a fused multi-filter pipeline (1M rows)")
    df = make_events(1_000_000).convert_dtypes(dtype_backend="pyarrow")

    def eager() -> pd.DataFrame:
        out = df[df["value"] > 20]
        out = out[out["status"] == "ok"]
        out = out[out["region"].isin(["east", "west"])]
        return out[["region", "value"]]

    lazy_q = (
        df.lazy()
        .filter(col("value") > 20)
        .filter(col("status") == "ok")
        .filter(col("region").isin(["east", "west"]))
        .select("region", "value")
    )

    eager(), lazy_q.collect()  # warmup
    t0 = time.perf_counter()
    e = eager()
    t_eager = time.perf_counter() - t0
    t0 = time.perf_counter()
    lazy = lazy_q.collect()
    t_lazy = time.perf_counter() - t0
    assert len(e) == len(lazy)
    print(f"  eager pandas : {t_eager * 1e3:7.1f} ms")
    print(f"  lazy pandas  : {t_lazy * 1e3:7.1f} ms  ({t_eager / t_lazy:.1f}x)")
    print("  (single simple ops favor eager — lazy pays off on pipelines)")


def example_small_memory(tmp: Path) -> None:
    header("8. A sort in less memory than its rows take")
    source, target = tmp / "unsorted.parquet", tmp / "sorted.parquet"
    make_events(1_000_000).to_parquet(source)
    query = scan(str(source)).sort("value")
    query.sink_parquet(str(target), memory_budget="10MB")
    print(scan(str(target)).head(3).collect())


def example_sql() -> None:
    header("9. SQL in, SQL out")
    events = make_events(1_000)
    try:
        query = sql(
            "SELECT region, avg(value) AS mean FROM events GROUP BY region",
            events=events,
        )
        print(query.collect())
        print(query.to_query(events=events, dialect="duckdb"))
    except ImportError as error:
        print(f"(left out: {error})")


def example_capture() -> None:
    header("10. Ordinary pandas code, run by the engine")

    def report(events: pd.DataFrame) -> pd.DataFrame:
        paid = events[events["status"] == "ok"]
        totals = paid.groupby("region", as_index=False)["value"].sum()
        return totals.sort_values("value", ascending=False)

    print(capture(report, make_events(1_000)).collect())


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="lazy_pandas_demo_"))
    try:
        example_basics()
        example_expressions()
        example_groupby_join()
        example_optimizer()
        example_scan(tmp)
        example_streaming(tmp)
        example_pipeline_benchmark()
        example_small_memory(tmp)
        example_sql()
        example_capture()
        header("Done. See PROPOSAL.md and ARCHITECTURE.md for the design.")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
