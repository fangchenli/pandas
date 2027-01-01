"""
The 22 TPC-H queries from Parquet files in Blob storage.

``--on cluster`` runs them on the Ray cluster. ``--on engine`` and ``--on duckdb`` run
them on this machine alone, each in a process of its own, so that a query that runs out
of memory does not end the rest. The engine's results are kept in ``--out``, and the
cluster's are compared with them. The times go there too, after every query.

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
import tempfile
import time
import warnings

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(BENCHMARKS))

import bench_tpch
from count_exchanges import ScanTable

import pandas as pd
import pandas.testing as tm

from pandas.lazy import (
    files,
    scan,
)
from pandas.lazy.backends.convert import LazyFallbackWarning


def query(number: int, data: str):
    bench_tpch._lp = lambda t: t._frame if isinstance(t, ScanTable) else t.lazy()
    frames = {
        name: ScanTable(scan(files.joined(data, name), format="parquet"))
        for name in bench_tpch.TABLES
    }
    return bench_tpch.QUERIES[number][0](frames)


def timed(run, repeat: int) -> tuple[pd.DataFrame, list[float]]:
    """The result of ``run`` and the seconds that each call took."""
    seconds = []
    for _ in range(repeat):
        start = time.perf_counter()
        result = run()
        seconds.append(round(time.perf_counter() - start, 3))
    return result, seconds


def duckdb_query(number: int, data: str):
    import duckdb

    con = duckdb.connect()
    # (by default the working folder, which pods cannot write to)
    con.execute(f"SET temp_directory = '{tempfile.gettempdir()}/duckdb'")
    con.execute("SET parquet_metadata_cache = true")  # as the engine keeps footers
    if files.is_url(data) and not data.startswith("file://"):
        account = data.split("@")[1].split(".", maxsplit=1)[0]
        con.execute("LOAD azure")
        con.execute(
            "CREATE SECRET (TYPE azure, PROVIDER credential_chain, "
            f"CHAIN 'workload_identity', ACCOUNT_NAME '{account}')"
        )
    for name in bench_tpch.TABLES:
        pattern = files.joined(data.removeprefix("file://"), f"{name}/*.parquet")
        con.execute(f"CREATE VIEW {name} AS SELECT * FROM read_parquet('{pattern}')")
    text = (BENCHMARKS / "tpch_sql" / f"q{number:02d}.sql").read_text()
    return lambda: con.execute(text).df()


def one_here(args: argparse.Namespace, number: int) -> None:
    """Run a query in this process, for ``on_this_machine`` in another."""
    if args.on == "duckdb":
        run = duckdb_query(number, args.data)
    else:

        def run():
            return query(number, args.data).collect(use_physical_planner=True)

    result, seconds = timed(run, args.repeat)
    if args.on == "engine":
        with files.create(answer_of(args.out, number)) as out:
            out.write(pickle.dumps(result))
    print(json.dumps({"seconds": seconds, "rows": len(result)}))


def on_this_machine(args: argparse.Namespace, number: int) -> dict:
    command = [sys.executable, __file__, "--one", str(number), "--on", args.on]
    command += ["--data", args.data, "--out", args.out, "--repeat", str(args.repeat)]
    done = subprocess.run(command, check=False, capture_output=True, text=True)
    if done.returncode:
        return {"error": f"exit {done.returncode}: {done.stderr[-500:]}"}
    return json.loads(done.stdout.splitlines()[-1])


def answer_of(out: str, number: int) -> str:
    return files.joined(out, f"engine-{number}.pickle")


def bytes_sent() -> int:
    """What this machine has sent over the network so far."""
    return sum(
        int((card / "statistics/tx_bytes").read_text())
        for card in Path("/sys/class/net").iterdir()
        if card.name != "lo"
    )


def on_the_cluster(args: argparse.Namespace, workers, nodes: list, number: int) -> dict:
    import on_machines

    sent = sum(on_machines.on_each(nodes, bytes_sent))
    try:
        with (
            warnings.catch_warnings(record=True) as warned,
            pd.option_context("compute.lazy.fallback_warnings", True),
        ):
            warnings.simplefilter("always", LazyFallbackWarning)
            got, seconds = timed(
                lambda: query(number, args.data).collect(workers=workers), args.repeat
            )
    except Exception as error:
        return {"error": f"{type(error).__name__}: {error}"[:500]}
    if not workers.stage_runs:
        reasons = [str(w.message) for w in warned]
        return {"error": f"ran on this machine alone: {reasons}"}
    sent = sum(on_machines.on_each(nodes, bytes_sent)) - sent
    tasks: dict[int, list[float]] = {}
    for stage in workers.stage_runs:
        tasks.setdefault(stage.stage, []).append(stage.seconds)
    return {
        "seconds": seconds,
        "rows": len(got),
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
        **compared(got, answer_of(args.out, number)),
    }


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
    if "sent_gb" in run:
        line += f"  sent {run['sent_gb']:.2f} GB"
    if run.get("equal") is False:
        line += "  DIFFERENT RESULT"
    return line


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--on", choices=["cluster", "engine", "duckdb"], required=True)
    parser.add_argument("--data", required=True, help="a folder or a URL")
    parser.add_argument("--out", required=True, help="a folder or a URL")
    parser.add_argument("--machines", type=int, default=3, help="to wait for")
    parser.add_argument("--threads", type=int, default=4, help="of each task")
    parser.add_argument("--partitions", type=int, help="by default one per task")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--queries", type=int, nargs="+", default=[*range(1, 23)])
    parser.add_argument("--one", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    files.make_folder(args.out)
    if args.one:
        one_here(args, args.one)
        return

    if args.on == "cluster":
        import on_machines
        import ray

        ray.init(address="auto", log_to_driver=False)
        workers = on_machines.workers(args.machines, args.threads, args.partitions)
        nodes = on_machines.machines(args.machines)

    report = files.joined(args.out, f"{args.on}-{time.strftime('%Y%m%d-%H%M%S')}.json")
    results: dict[int, dict] = {}
    for number in args.queries:
        if args.on == "cluster":
            results[number] = on_the_cluster(args, workers, nodes, number)
        else:
            results[number] = on_this_machine(args, number)
        print(show(number, results[number]), flush=True)
        with files.create(report) as out:
            out.write(json.dumps({"settings": vars(args), "queries": results}).encode())

    done = [run for run in results.values() if "seconds" in run]
    total = sum(min(run["seconds"]) for run in done)
    print(f"{len(done)} of {len(results)} queries: {total:.1f} s, {report}")
    if len(done) < len(results) or any(run.get("equal") is False for run in done):
        raise SystemExit("some queries failed or have different results")


if __name__ == "__main__":
    main()
