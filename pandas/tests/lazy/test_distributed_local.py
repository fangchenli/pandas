"""Distributed plans on worker processes, against the single-node engine."""

import os
import signal
import subprocess
import sys
import time

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    cost,
    scan,
)

pytest.importorskip("pyarrow")

from pandas.lazy.distributed import plan_distributed
from pandas.lazy.distributed.local import (
    LocalWorkers,
    _read,
    _write,
)


@pytest.fixture(scope="module")
def workers():
    with LocalWorkers(2, threads=1) as pool:
        yield pool


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    path = tmp_path_factory.mktemp("local")
    rng = np.random.default_rng(5)
    n = 3000
    fact = pd.DataFrame(
        {
            "id": np.arange(n),
            "k": rng.integers(0, 40, n),
            "s": rng.choice(["ab", "cd", "ef", None], n),
            "x": rng.normal(size=n),
            "t": pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.permutation(n), "h"),
        }
    )
    dim = pd.DataFrame({"k": np.arange(0, 40, 2), "name": list("abcdefghij") * 2})
    fact.to_parquet(path / "fact.parquet", row_group_size=500)
    dim.to_parquet(path / "dim.parquet", row_group_size=7)
    return scan(path / "fact.parquet"), scan(path / "dim.parquet")


QUERIES = {
    "filter": lambda f, d: f.filter(col("x") > 0),
    "hash": lambda f, d: (
        f.join(d, on="k").group_by("s").agg(col("x").median().alias("m"))
    ),
    "join": lambda f, d: f.join(d, on="k", how="left"),
    "range": lambda f, d: f.sort("s", "x", descending=[True, False]),
    "range_of_dates": lambda f, d: f.sort("t"),
    "limit": lambda f, d: f.sort("x").head(7),
    "shared": lambda f, d: f.join(
        f.group_by("k").agg(col("x").max().alias("x")), on=["k", "x"]
    ),
    "summary": lambda f, d: f.select("id", col("x").cum_max().alias("m")),
    "consecutive": lambda f, d: f.join(d, on="k").select(
        "id", col("x").shift(1).alias("before")
    ),
    "nothing": lambda f, d: f.filter(col("x") > 1000).sort("x"),
}


@pytest.mark.parametrize("n", [1, 2, 5])
@pytest.mark.parametrize("name", list(QUERIES))
def test_same_rows_as_one_process(workers, tables, name, n, monkeypatch):
    monkeypatch.setattr(cost, "BROADCAST_MAX_ROWS", 0)
    monkeypatch.setattr(cost, "MERGE_ON_ONE_MAX_ROWS", 0)
    query = QUERIES[name](*tables)
    expected = query.collect(use_physical_planner=True)
    plan = plan_distributed(query._get_optimized_plan())
    tm.assert_frame_equal(workers.run(plan, n), expected, rtol=1e-9)
    assert {(run.stage, run.partition) for run in workers.stage_runs} == {
        (stage.number, i)
        for stage in workers.last_plan.stages
        for i in range(n if stage.split else 1)
    }


def test_rows_in_memory(workers):
    df = pd.DataFrame({"k": [2, 1, 2], "s": ["x", None, "y"]})
    query = df.lazy().group_by("k").agg(col("s").count().alias("n"))
    plan = plan_distributed(query._get_optimized_plan())
    tm.assert_frame_equal(workers.run(plan), query.collect(use_physical_planner=False))


def test_an_error_reaches_the_caller_and_the_workers_go_on(workers, tables, tmp_path):
    path = tmp_path / "gone.parquet"
    pd.DataFrame({"a": range(10)}).to_parquet(path, row_group_size=2)
    query = scan(path).filter(col("a") > 1)
    plan = plan_distributed(query._get_optimized_plan())
    path.unlink()
    with pytest.raises(FileNotFoundError):
        workers.run(plan)
    fact, _ = tables
    query = fact.filter(col("x") > 0)
    result = workers.run(plan_distributed(query._get_optimized_plan()))
    tm.assert_frame_equal(result, query.collect(use_physical_planner=True))


def test_nothing_is_left_behind(tables, tmp_path):
    fact, _ = tables
    query = fact.sort("x")
    plan = plan_distributed(query._get_optimized_plan())
    with LocalWorkers(1, directory=tmp_path) as pool:
        result = pool.run(plan)
        assert pool.bytes_written > 0
        assert list(tmp_path.iterdir()) == []
    # the result outlives the files and can be changed
    result.loc[0, "x"] = 1.0
    assert result["x"][0] == 1.0


@pytest.mark.skipif(sys.platform == "win32", reason="looks for a process id")
def test_workers_end_with_a_killed_caller(tmp_path):
    script = tmp_path / "caller.py"
    script.write_text(
        """
import os
import signal
from pandas.lazy.distributed.local import LocalWorkers

if __name__ == "__main__":
    workers = LocalWorkers(1)
    print(workers._pool.submit(os.getpid).result(), flush=True)
    os.kill(os.getpid(), signal.SIGKILL)
"""
    )
    # not through a pipe, which would stay open as long as the worker runs
    with open(tmp_path / "out", "w") as out:
        subprocess.run([sys.executable, script], stdout=out, check=False)
    worker = int((tmp_path / "out").read_text())
    for _ in range(100):
        try:
            os.kill(worker, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    os.kill(worker, signal.SIGKILL)
    pytest.fail("the worker outlived its caller")


def test_bad_arguments(workers, tables):
    with pytest.raises(ValueError, match="n_workers"):
        LocalWorkers(0)
    plan = plan_distributed(tables[0]._get_optimized_plan())
    with pytest.raises(ValueError, match="n_partitions"):
        workers.run(plan, 0)


def test_files_keep_types(tmp_path):
    frame = pd.DataFrame(
        {
            "i": np.array([1, 2, 3], dtype="int8"),
            "I": pd.array([1, None, 3], dtype="Int64"),
            "s": pd.array(["a", None, "c"], dtype="str"),
            "o": [1, "a", None],
            "c": pd.Categorical(["u", "v", None]),
            "t": pd.date_range("2024", periods=3, tz="UTC", unit="ms"),
            "p": pd.array([1.5, None, 2], dtype="double[pyarrow]"),
        }
    )
    for i, part in enumerate((frame, frame[1:], frame[:0])):
        _write(tmp_path / str(i), part)
        tm.assert_frame_equal(_read(tmp_path / str(i)), part)
