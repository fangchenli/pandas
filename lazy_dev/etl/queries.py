"""
The 22 TPC-H queries from Parquet files in Blob storage.

``--on cluster`` runs them on the Ray cluster. ``--on engine`` runs them on this machine
alone, each in a process of its own, so that a query that runs out of memory does not
end the rest. So do ``duckdb`` and ``polars``, and ``daft`` with ``--machines 0``; else
Daft is on the Ray cluster too. The engine's results are kept in ``--out``, and the
others are compared with them. The times go there too, after every query, with how
busy the machines were in the fastest run (see ``usage.py``).

    python queries.py --on engine --data abfss://raw@ACCOUNT.dfs.core.windows.net/c \\
        --out abfss://curated@ACCOUNT.dfs.core.windows.net/queries
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickle
import subprocess
import sys
import time
import warnings

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(BENCHMARKS))

import bench_tpch
from count_exchanges import ScanTable
import other_engines
import usage

import pandas as pd
import pandas.testing as tm

from pandas.lazy import (
    files,
    scan,
)
from pandas.lazy.backends.convert import LazyFallbackWarning


ENGINES = ["cluster", "engine", "duckdb", "polars", "daft"]


def query(number: int, data: str):
    bench_tpch._lp = lambda t: t._frame if isinstance(t, ScanTable) else t.lazy()
    frames = {
        name: ScanTable(scan(files.joined(data, name), format="parquet"))
        for name in bench_tpch.TABLES
    }
    return bench_tpch.QUERIES[number][0](frames)


def timed(run, repeat: int) -> tuple[pd.DataFrame, list[tuple[float, float]]]:
    """The result of ``run`` and the time that each call started and ended."""
    times = []
    for _ in range(repeat):
        start = time.time()
        result = run()
        times.append((start, time.time()))
    return result, times


def took(times: list[tuple[float, float]], used: usage.Usage) -> dict:
    """The seconds of each run, and what the machines did in the fastest."""
    start, end = min(times, key=lambda run: run[1] - run[0])
    return {
        "seconds": [round(end - start, 3) for start, end in times],
        "from": start,
        "to": end,
        "usage": used.of(start, end),
    }


def one_here(args: argparse.Namespace, number: int) -> None:
    """Run a query in this process, for ``on_this_machine`` in another."""
    if args.on != "engine":
        run = other_engines.engine(args.on, args.data).query(number, args.data)
    else:
        pd.set_option("compute.lazy.threads", args.engine_threads)
        if args.keep_no_files:
            pd.set_option("compute.lazy.file_cache", 0)

        def run():
            return query(number, args.data).collect(use_physical_planner=True)

    result, times = timed(run, args.repeat)
    if args.on == "engine":
        with files.create(answer_of(args.out, number)) as out:
            out.write(pickle.dumps(result))
    same = {} if args.on == "engine" else alike(result, answer_of(args.out, number))
    print(json.dumps({"times": times, "rows": len(result), **same}))


def on_this_machine(args: argparse.Namespace, used: usage.Usage, number: int) -> dict:
    command = [sys.executable, __file__, "--one", str(number), "--on", args.on]
    command += ["--data", args.data, "--out", args.out, "--repeat", str(args.repeat)]
    command += ["--keep-no-files"] * args.keep_no_files
    if args.engine_threads:
        command += ["--engine-threads", str(args.engine_threads)]
    done = subprocess.run(command, check=False, capture_output=True, text=True)
    if done.returncode:
        return {"error": f"exit {done.returncode}: {done.stderr[-500:]}"}
    ran = json.loads(done.stdout.splitlines()[-1])
    return {**took(ran.pop("times"), used), **ran}


def answer_of(out: str, number: int) -> str:
    return files.joined(out, f"engine-{number}.pickle")


def on_the_cluster(
    args: argparse.Namespace, workers, used: usage.Usage, number: int
) -> dict:
    try:
        with (
            warnings.catch_warnings(record=True) as warned,
            pd.option_context("compute.lazy.fallback_warnings", True),
        ):
            warnings.simplefilter("always", LazyFallbackWarning)
            got, times = timed(
                lambda: query(number, args.data).collect(workers=workers), args.repeat
            )
    except Exception as error:
        return {"error": f"{type(error).__name__}: {error}"[:500]}
    if not workers.stage_runs:
        reasons = [str(w.message) for w in warned]
        return {"error": f"ran on this machine alone: {reasons}"}
    tasks: dict[int, list[float]] = {}
    for stage in workers.stage_runs:
        tasks.setdefault(stage.stage, []).append(stage.seconds)
    return {
        **took(times, used),
        "rows": len(got),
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
        **compared(got, answer_of(args.out, number)),
    }


def daft_on_the_cluster(
    args: argparse.Namespace, engine, used: usage.Usage, number: int
) -> dict:
    try:
        got, times = timed(engine.query(number, args.data), args.repeat)
    except Exception as error:
        return {"error": f"{type(error).__name__}: {error}"[:500]}
    same = alike(got, answer_of(args.out, number))
    return {**took(times, used), "rows": len(got), **same}


def alike(got: pd.DataFrame, path: str) -> dict:
    """Whether another engine has the engine's result, but for its types and the order
    of equal rows."""
    if not files.is_file(path):
        return {}
    with files.open_lines(path) as kept:
        same, why = bench_tpch.validate(got, pickle.loads(kept.read()))
    return {"equal": True} if same else {"equal": False, "difference": why}


def compared(got: pd.DataFrame, path: str) -> dict:
    if not files.is_file(path):
        return {}
    with files.open_lines(path) as kept:
        expected = pickle.loads(kept.read())
    try:
        tm.assert_frame_equal(got, expected, rtol=1e-9)
    except AssertionError as error:
        return {"equal": False, "difference": str(error)[:500]}
    return {"equal": True}


def show(number: int, run: dict) -> str:
    line = f"q{number:<3}"
    if "error" in run:
        return f"{line} FAILED: {run['error']}"
    line += f" {min(run['seconds']):8.2f} s"
    line += f"  {usage.line(run['usage'])}"
    if run.get("equal") is False:
        line += "  DIFFERENT RESULT"
    return line


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--on", choices=ENGINES, required=True)
    parser.add_argument("--data", required=True, help="a folder or a URL")
    parser.add_argument("--out", required=True, help="a folder or a URL")
    parser.add_argument("--machines", type=int, default=3, help="to wait for")
    parser.add_argument("--threads", type=int, default=4, help="of each task")
    parser.add_argument("--partitions", type=int, help="by default from the data")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--queries", type=int, nargs="+", default=[*range(1, 23)])
    parser.add_argument(
        "--keep-no-files", action="store_true", help="the engine downloads them again"
    )
    parser.add_argument("--engine-threads", type=int, help="by default all CPUs")
    parser.add_argument("--one", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    files.make_folder(args.out)
    if args.one:
        one_here(args, args.one)
        return

    on_cluster = args.on == "cluster" or (args.on == "daft" and args.machines > 0)
    if on_cluster:
        import on_machines
        import ray

        ray.init(address="auto", log_to_driver=False)
        nodes = on_machines.machines(args.machines)
        if args.on == "cluster":
            workers = on_machines.workers(args.machines, args.threads, args.partitions)
        else:
            daft = other_engines.engine("daft", args.data, cluster=True)
        used = usage.Usage(nodes)
    else:
        used = usage.Usage()

    name = f"{args.on}{args.machines}" if on_cluster else args.on
    name += "-no-files-kept" * args.keep_no_files
    name += f"-{args.engine_threads}-threads" if args.engine_threads else ""
    report = files.joined(args.out, f"{name}-{time.strftime('%Y%m%d-%H%M%S')}.json")
    results: dict[int, dict] = {}

    def save(**more) -> None:
        kept = {"settings": vars(args), "queries": results, **more}
        with files.create(report) as out:
            out.write(json.dumps(kept).encode())

    for number in args.queries:
        if args.on == "cluster":
            results[number] = on_the_cluster(args, workers, used, number)
        elif on_cluster:
            results[number] = daft_on_the_cluster(args, daft, used, number)
        else:
            results[number] = on_this_machine(args, used, number)
        print(show(number, results[number]), flush=True)
        save()

    if args.on == "cluster":
        windows = {n: (r["from"], r["to"]) for n, r in results.items() if "from" in r}
        places = on_machines.places(nodes, args.threads)
        for number, busy in usage.slots(windows, places).items():
            results[number].update(busy)
            print(f"q{number:<3} slots {busy['slots']:4.0%}, {busy['tasks']} tasks")
    save(samples=used.machines())
    done = [run for run in results.values() if "seconds" in run]
    total = sum(min(run["seconds"]) for run in done)
    print(f"{len(done)} of {len(results)} queries: {total:.1f} s, {report}")
    if len(done) < len(results) or any(run.get("equal") is False for run in done):
        raise SystemExit("some queries failed or have different results")


if __name__ == "__main__":
    main()
