"""
The daily orders job: raw files in, clean tables out.

1. ``order_lines``: orders and order lines from CSV files, without the repeated and the
   incomplete ones, joined to their customer, part and supplier.
2. ``daily_revenue``: totals by day, region and brand, from the table just written.
3. Checks: the two tables agree with each other and with the raw files. The job fails if
   they do not.

How busy the machines were in each step is printed and kept in ``--report`` (see
``usage.py``).

It runs on a Ray cluster, on processes of this machine (``--local 4``) or with the
engine alone (``--engine``), all with the same code. ``--other`` runs the same steps
with another engine, to compare with (``other_engines.py``). The engine's tables are
replaced only when their files are complete.

    python pipeline.py --raw abfss://raw@ACCOUNT.dfs.core.windows.net/tpch-100 \\
        --curated abfss://curated@ACCOUNT.dfs.core.windows.net/tpch-100
"""

from __future__ import annotations

import argparse
import json
import time
from typing import TYPE_CHECKING

import make_raw
import usage

from pandas.lazy import (
    col,
    files,
    scan,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    import pandas as pd
    from pandas.lazy.distributed.run import Workers
    from pandas.lazy.frame import LazyDataFrame


DAY = "datetime64[s]"


def table(folder: str, name: str) -> LazyDataFrame:
    ending = "csv" if name in make_raw.CSV_TABLES else "parquet"
    return scan(files.joined(folder, name), format=ending)


def order_lines(raw: str) -> LazyDataFrame:
    """One row for each order line, with what is known of it."""
    orders = (
        table(raw, "orders")
        .select(
            "o_orderkey",
            "o_custkey",
            col("o_orderdate").cast(DAY).alias("day"),
            "o_orderpriority",
        )
        .filter(col("day").is_not_null())
    )
    lines = (
        table(raw, "lineitem")
        .select(
            "l_orderkey",
            "l_linenumber",
            "l_partkey",
            "l_suppkey",
            "l_quantity",
            "l_extendedprice",
            "l_discount",
            col("l_shipdate").cast(DAY).alias("shipped"),
            "l_shipmode",
        )
        .filter(col("l_quantity") > 0)
        .group_by("l_orderkey", "l_linenumber")
        .head(1)
    )
    places = table(raw, "nation").join(
        table(raw, "region"), left_on="n_regionkey", right_on="r_regionkey"
    )
    customers = (
        table(raw, "customer")
        .join(places, left_on="c_nationkey", right_on="n_nationkey")
        .select(
            "c_custkey",
            "c_mktsegment",
            col("n_name").alias("nation"),
            col("r_name").alias("region"),
        )
    )
    parts = table(raw, "part").select("p_partkey", "p_brand", "p_type")
    suppliers = (
        table(raw, "supplier")
        .join(places, left_on="s_nationkey", right_on="n_nationkey")
        .select("s_suppkey", col("n_name").alias("supplier_nation"))
    )
    return (
        lines.join(orders, left_on="l_orderkey", right_on="o_orderkey")
        .join(customers, left_on="o_custkey", right_on="c_custkey")
        .join(parts, left_on="l_partkey", right_on="p_partkey")
        .join(suppliers, left_on="l_suppkey", right_on="s_suppkey")
        .select(
            "day",
            col("l_orderkey").alias("order"),
            col("l_linenumber").alias("line"),
            "region",
            "nation",
            col("c_mktsegment").alias("segment"),
            col("o_custkey").alias("customer"),
            col("l_partkey").alias("part"),
            col("p_brand").alias("brand"),
            col("p_type").alias("type"),
            "supplier_nation",
            col("o_orderpriority").alias("priority"),
            "shipped",
            col("l_shipmode").alias("ship_mode"),
            col("l_quantity").alias("quantity"),
            (col("l_extendedprice") * (1 - col("l_discount"))).alias("revenue"),
        )
    )


def daily_revenue(curated: str) -> LazyDataFrame:
    return (
        table(curated, "order_lines")
        .group_by("day", "region", "brand")
        .agg(
            col("revenue").sum().alias("revenue"),
            col("quantity").sum().alias("quantity"),
            col("line").count().alias("lines"),
        )
        .sort("day", "region", "brand")
    )


def summaries(raw: str, curated: str) -> dict[str, LazyDataFrame]:
    """Totals that have to agree."""
    lines = table(raw, "lineitem")
    revenue = col("revenue").sum().alias("revenue")
    return {
        # (a repeated line is repeated whole)
        "raw": lines.filter(col("l_quantity") > 0)
        .select("l_orderkey", "l_linenumber")
        .distinct()
        .agg(col("l_linenumber").count().alias("lines")),
        "order_lines": table(curated, "order_lines").agg(
            col("line").count().alias("lines"), revenue
        ),
        "daily_revenue": table(curated, "daily_revenue").agg(
            col("lines").sum().alias("lines"), revenue
        ),
    }


def write(
    query: LazyDataFrame, folder: str, workers: Workers | None, row_group_size: int
) -> None:
    if workers is not None:
        query.sink_parquet(
            folder,
            workers=workers,
            overwrite=True,
            strict=False,
            row_group_size=row_group_size,
        )
        return
    # the engine alone, in the same way
    from pandas.lazy.distributed.output import (
        Output,
        Written,
    )

    output = Output(folder, row_group_size=row_group_size, overwrite=True)
    output.begin()
    try:
        path = output.path(0)
        query.sink_parquet(path, row_group_size=row_group_size)
        rows = scan(path).agg(col(query.columns[0]).count().alias("n")).collect()
        output.commit([Written(path, int(rows["n"].iloc[0]), 0.0, None)])
    except BaseException:
        output.discard()
        raise


class Report:
    """What each step took, printed and kept."""

    def __init__(self, workers: Workers | None, used: usage.Usage) -> None:
        self.workers = workers
        self.used = used
        self.steps: dict[str, dict] = {}

    def run(self, name: str, step) -> object:
        start = time.time()
        result = step()
        end = time.time()
        took = {"seconds": round(end - start, 2), "from": start, "to": end}
        took["usage"] = self.used.of(start, end)
        tasks: dict[int, list] = {}
        for run in getattr(self.workers, "stage_runs", []):
            tasks.setdefault(run.stage, []).append(run)
        took["stages"] = {
            stage: {
                "tasks": len(runs),
                "longest": round(max(run.seconds for run in runs), 2),
                "total": round(sum(run.seconds for run in runs), 2),
                "rows": sum(run.rows for run in runs),
            }
            for stage, runs in tasks.items()
        }
        self.steps[name] = took
        print(
            f"{name}: {took['seconds']:.1f} s, {usage.line(took['usage'])}", flush=True
        )
        return result


def agree(found: dict[str, pd.DataFrame]) -> None:
    """Raise unless the totals are the same."""
    lines = {name: int(frame["lines"].iloc[0]) for name, frame in found.items()}
    if len(set(lines.values())) != 1 or not lines["raw"]:
        raise SystemExit(f"the tables have different numbers of order lines: {lines}")
    a, b = (found[n]["revenue"].iloc[0] for n in ("order_lines", "daily_revenue"))
    if abs(a - b) > 1e-9 * abs(a):
        raise SystemExit(f"the tables have different revenues: {a} and {b}")
    print(f"checked: {lines['raw']:,} order lines, revenue {a:,.2f}", flush=True)


def steps_of(
    raw: str, curated: str, workers: Workers | None, rows: int
) -> dict[str, Callable[[], object]]:
    """The steps of the job with the engine, in order."""
    lines, daily = (files.joined(curated, n) for n in ("order_lines", "daily_revenue"))
    how = {} if workers is None else {"workers": workers}
    return {
        "order_lines": lambda: write(order_lines(raw), lines, workers, rows),
        "daily_revenue": lambda: write(daily_revenue(curated), daily, workers, rows),
        **{
            # (made when it runs: the tables have to be there)
            f"check {name}": lambda name=name: summaries(raw, curated)[name].collect(
                **how
            )
            for name in ("raw", "order_lines", "daily_revenue")
        },
    }


def run(steps: dict[str, Callable[[], object]], report: Report) -> dict[str, dict]:
    found = {name: report.run(name, step) for name, step in steps.items()}
    checks = {name.split()[1]: f for name, f in found.items() if " " in name}
    agree(checks)
    return report.steps


def on_cluster(args: argparse.Namespace) -> bool:
    """Whether another engine runs on the Ray cluster, which only Daft can."""
    return args.other == "daft" and args.machines > 0


def workers_of(args: argparse.Namespace) -> tuple[Workers | None, list | None]:
    """What the job runs on, and the machines of the Ray cluster if it is that."""
    if args.engine or (args.other and not on_cluster(args)):
        return None, None
    if args.local:
        from pandas.lazy.distributed import LocalWorkers

        local = LocalWorkers(args.local, args.threads, n_partitions=args.partitions)
        return local, None
    import on_machines
    import ray

    ray.init(address="auto", log_to_driver=False)
    if args.other:
        return None, on_machines.machines(args.machines)
    workers = on_machines.workers(args.machines, args.threads, args.partitions)
    return workers, on_machines.machines(args.machines)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    where = parser.add_mutually_exclusive_group()
    where.add_argument("--engine", action="store_true", help="the engine alone")
    where.add_argument(
        "--other",
        choices=["duckdb", "polars", "daft"],
        help="another engine, here. Daft on the cluster, unless --machines is 0",
    )
    where.add_argument("--local", type=int, help="this many processes here")
    parser.add_argument("--machines", type=int, default=3, help="to wait for")
    parser.add_argument("--threads", type=int, help="of each task")
    parser.add_argument("--partitions", type=int, help="by default from the data")
    parser.add_argument("--report", help="a JSON file for the times, here or at a URL")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True, help="a folder or a URL")
    parser.add_argument("--curated", required=True, help="a folder or a URL")
    parser.add_argument("--row-group-size", type=int, default=1 << 20)
    add_arguments(parser)
    args = parser.parse_args()
    start = time.perf_counter()
    workers, nodes = workers_of(args)
    used = usage.Usage(nodes)
    if args.other:
        import other_engines

        other = other_engines.engine(args.other, args.raw, on_cluster(args))
        todo = other.steps(args.raw, args.curated, args.row_group_size)
    else:
        todo = steps_of(args.raw, args.curated, workers, args.row_group_size)
    steps = run(todo, Report(workers, used))
    seconds = round(time.perf_counter() - start, 2)
    print(f"all: {seconds:.1f} s")
    if nodes and workers:
        import on_machines

        places = on_machines.places(nodes, workers.threads)
        windows = {name: (step["from"], step["to"]) for name, step in steps.items()}
        for name, busy in usage.slots(windows, places).items():
            steps[name].update(busy)
            print(f"{name}: slots {busy['slots']:.0%}, {busy['tasks']} tasks")
    if args.report:
        report = {"seconds": seconds, "steps": steps, "samples": used.machines()}
        with files.create(args.report) as out:
            out.write(json.dumps(report).encode())


if __name__ == "__main__":
    main()
