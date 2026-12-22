"""
The 22 TPC-H queries on one machine and on the cluster.

First the engine runs each query on this machine alone, in a process of its
own, so that a query that runs out of memory does not end the rest. Then the
cluster runs them, and each result is compared with the engine's. Everything
goes to a JSON file after every query.

    python bench.py --data /data/tpch-100 --machines 4
    python bench.py --data /data/tpch-100 --queries 5 9 21 --threads 8
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

import bench_tpch
from count_exchanges import ScanTable
import on_machines
import ray

import pandas as pd
import pandas.testing as tm

from pandas.lazy import scan
from pandas.lazy.backends.convert import LazyFallbackWarning
from pandas.lazy.distributed.on_ray import RayWorkers


def query(number: int, data: Path):
    bench_tpch._lp = lambda t: t._frame if isinstance(t, ScanTable) else t.lazy()
    frames = {
        name: ScanTable(scan(str(data / name / "*.parquet")))
        for name in bench_tpch.TABLES
    }
    return bench_tpch.QUERIES[number][0](frames)


def timed(number: int, data: Path, repeat: int, **how):
    """The result of a query and the seconds that each run took."""
    seconds = []
    for _ in range(repeat):
        start = time.perf_counter()
        result = query(number, data).collect(**how)
        seconds.append(round(time.perf_counter() - start, 3))
    return result, seconds


def on_this_machine(args: argparse.Namespace, number: int) -> dict:
    """Run a query with the engine, in another process."""
    out = args.out / f"engine-{number}.pickle"
    out.unlink(missing_ok=True)
    command = [sys.executable, __file__, "--engine-only", str(number)]
    command += ["--data", str(args.data), "--out", str(args.out)]
    command += ["--repeat", str(args.repeat)]
    done = subprocess.run(command, check=False, capture_output=True, text=True)
    if done.returncode:
        return {"error": f"exit {done.returncode}: {done.stderr[-500:]}"}
    return {"seconds": json.loads(done.stdout.splitlines()[-1])}


def bytes_sent() -> int:
    """What this machine has sent over the network so far."""
    return sum(
        int((card / "statistics/tx_bytes").read_text())
        for card in Path("/sys/class/net").iterdir()
        if card.name != "lo"
    )


def on_the_cluster(args: argparse.Namespace, nodes: list, number: int) -> dict:
    workers = RayWorkers(args.threads, args.partitions)
    sent = sum(on_machines.on_each(nodes, bytes_sent))
    try:
        with (
            warnings.catch_warnings(record=True) as warned,
            pd.option_context("compute.lazy.fallback_warnings", True),
        ):
            warnings.simplefilter("always", LazyFallbackWarning)
            got, seconds = timed(number, args.data, args.repeat, workers=workers)
    except Exception as error:
        return {"error": f"{type(error).__name__}: {error}"[:500]}
    if not workers.stage_runs:
        reasons = [str(w.message) for w in warned]
        return {"error": f"ran on this machine alone: {reasons}"}
    sent = sum(on_machines.on_each(nodes, bytes_sent)) - sent
    tasks: dict[int, list[float]] = {}
    for stage in workers.stage_runs:
        tasks.setdefault(stage.stage, []).append(stage.seconds)
    run = {
        "seconds": seconds,
        "sent_gb": round(sent / args.repeat / 1e9, 3),
        # of the last run: the tasks of each stage, and their seconds
        "stages": {
            stage: {
                "tasks": len(took),
                "longest": round(max(took), 3),
                "total": round(sum(took), 3),
            }
            for stage, took in tasks.items()
        },
        "fallbacks": sorted({str(w.message) for w in warned}),
    }
    engine = args.out / f"engine-{number}.pickle"
    if engine.exists():
        try:
            tm.assert_frame_equal(got, pd.read_pickle(engine), rtol=1e-9)
            run["equal"] = True
        except AssertionError as error:
            run["equal"] = False
            run["difference"] = str(error)[:500]
    return run


def show(number: int, runs: dict) -> str:
    line = f"q{number:<3}"
    for name in ("engine", "cluster"):
        run = runs[name]
        took = f"{min(run['seconds']):.2f} s" if "seconds" in run else "failed"
        line += f" {name} {took:>9}"
    if "seconds" in runs["engine"] and "seconds" in runs["cluster"]:
        ratio = min(runs["engine"]["seconds"]) / min(runs["cluster"]["seconds"])
        line += f"  {ratio:5.2f}x"
    if "sent_gb" in runs["cluster"]:
        line += f"  sent {runs['cluster']['sent_gb']:.2f} GB"
    if runs["cluster"].get("equal") is False:
        line += "  DIFFERENT RESULT"
    return line


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path.home() / "results")
    parser.add_argument("--machines", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4, help="of each task")
    parser.add_argument("--partitions", type=int, help="by default one per task")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--queries", type=int, nargs="+", default=[*range(1, 23)])
    parser.add_argument("--engine-only", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    if args.engine_only:
        number = args.engine_only
        result, seconds = timed(
            number, args.data, args.repeat, use_physical_planner=True
        )
        result.to_pickle(args.out / f"engine-{number}.pickle")
        print(json.dumps(seconds))
        return

    report = args.out / f"{args.data.name}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    results: dict[int, dict] = {}
    for number in args.queries:
        results[number] = {"engine": on_this_machine(args, number)}
        print(f"q{number} engine {results[number]['engine']}", flush=True)

    ray.init(address="auto", log_to_driver=False)
    nodes = on_machines.machines(args.machines)
    # starts the processes, which import pandas once
    timed(1, args.data, 1, workers=RayWorkers(args.threads, args.partitions))
    for number in args.queries:
        results[number]["cluster"] = on_the_cluster(args, nodes, number)
        print(show(number, results[number]), flush=True)
        settings = {
            name: getattr(args, name)
            for name in ("machines", "threads", "partitions", "repeat")
        }
        report.write_text(
            json.dumps({"settings": settings, "queries": results}, indent=1)
        )

    both = [
        runs
        for runs in results.values()
        if "seconds" in runs["engine"] and "seconds" in runs["cluster"]
    ]
    totals = [
        sum(min(runs[name]["seconds"]) for runs in both)
        for name in ("engine", "cluster")
    ]
    print(f"{len(both)} queries: engine {totals[0]:.1f} s, cluster {totals[1]:.1f} s")
    print(report)


if __name__ == "__main__":
    main()
