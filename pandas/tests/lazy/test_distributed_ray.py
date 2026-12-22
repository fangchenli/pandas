"""Distributed plans on a Ray cluster of two machines, both of them here."""

from collections import Counter
import time

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    LazyDataFrame,
    col,
    cost,
    scan,
)

from pandas.lazy.backends.convert import LazyFallbackWarning

pytest.importorskip("pyarrow")
ray = pytest.importorskip("ray")
cluster_utils = pytest.importorskip("ray.cluster_utils")

from pandas.lazy.distributed import (
    on_ray,
    plan_distributed,
)
from pandas.lazy.capture import Capture
from pandas.lazy.capture.proxies import unwrap
from pandas.lazy.distributed.kept import (
    Kept,
    KeptSource,
)
from pandas.lazy.distributed.on_ray import RayWorkers
from pandas.lazy.distributed.run import Run

pytestmark = pytest.mark.single_cpu


def _import_pandas():
    # an editable install is built on import, which only one process can do
    import fcntl
    from pathlib import Path
    import tempfile

    with open(Path(tempfile.gettempdir()) / "pandas-ray-import.lock", "w") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        import pandas as pd  # noqa: F401


# Ray sends the function itself, not the name of this module, which would
# import pandas first
_import_pandas.__module__ = "__main__"


@pytest.fixture(scope="module")
def cluster():
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("RAY_USAGE_STATS_ENABLED", "0")
        machines = cluster_utils.Cluster(
            initialize_head=True,
            head_node_args={
                "num_cpus": 1,
                "object_store_memory": 100_000_000,
                "_system_config": {
                    # keep small values on the machine that made them, too
                    "max_direct_call_object_size": 0,
                    "health_check_initial_delay_ms": 0,
                    "health_check_period_ms": 500,
                    "health_check_failure_threshold": 2,
                },
            },
        )
        machines.add_node(num_cpus=1, object_store_memory=100_000_000)
        ray.init(
            address=machines.address,
            log_to_driver=False,
            runtime_env={"worker_process_setup_hook": _import_pandas},
        )
        yield machines
        ray.shutdown()
        machines.shutdown()


@pytest.fixture
def workers(cluster):
    return RayWorkers(threads=1)


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    path = tmp_path_factory.mktemp("ray")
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


@pytest.mark.parametrize("largest_small_input", [0, 1000])
@pytest.mark.parametrize("n", [1, 2, 5])
@pytest.mark.parametrize("name", list(QUERIES))
def test_same_rows_as_one_process(
    workers, tables, name, n, largest_small_input, monkeypatch
):
    monkeypatch.setattr(cost, "BROADCAST_MAX_ROWS", largest_small_input)
    monkeypatch.setattr(cost, "MERGE_ON_ONE_MAX_ROWS", largest_small_input)
    query = QUERIES[name](*tables)
    expected = query.collect(use_physical_planner=True)
    plan = plan_distributed(query._get_optimized_plan())
    tm.assert_frame_equal(workers.run(plan, n), expected, rtol=1e-9)
    assert {(run.stage, run.partition) for run in workers.stage_runs} == {
        (stage.number, i)
        for stage in workers.last_plan.stages
        for i in range(n if stage.split else 1)
    }


def test_frame_in_the_query_is_stored_once(workers, tables, monkeypatch):
    monkeypatch.setattr(cost, "BROADCAST_MAX_ROWS", 0)
    fact, _ = tables
    names = pd.DataFrame({"k": np.arange(40), "label": [f"n{i}" for i in range(40)]})
    query = (
        fact.join(names.lazy(), on="k")
        .group_by("label")
        .agg(col("id").max().alias("m"))
    )
    stored = []
    put = ray.put
    monkeypatch.setattr(ray, "put", lambda value: stored.append(value) or put(value))
    expected = query.collect(use_physical_planner=True)
    result = workers.run(plan_distributed(query._get_optimized_plan()), 3)
    tm.assert_frame_equal(result, expected)
    assert sum(isinstance(value, pd.DataFrame) for value in stored) == 1


def test_errors_are_those_of_the_task(workers, tables, monkeypatch):
    monkeypatch.setattr(cost, "MERGE_ON_ONE_MAX_ROWS", 0)
    fact, _ = tables
    plan = plan_distributed(fact.set_index("k")._get_optimized_plan())
    with pytest.raises(NotImplementedError, match="an index carried"):
        workers.run(plan, 2)


def _counted(run_task, path):
    def counted(planned, threads, work, *args):
        with open(path, "a") as file:
            file.write(f"{planned[1]} {work[0]} {work[1][0]} {work[2]}\n")
        return run_task(planned, threads, work, *args)

    counted.__module__ = "__main__"
    return counted


@pytest.mark.slow
@pytest.mark.parametrize("name", ["hash", "consecutive"])
def test_lost_machine(cluster, tables, name, monkeypatch, tmp_path):
    monkeypatch.setattr(cost, "BROADCAST_MAX_ROWS", 0)
    monkeypatch.setattr(cost, "MERGE_ON_ONE_MAX_ROWS", 0)
    query = QUERIES[name](*tables)
    expected = query.collect(use_physical_planner=True)
    machine = cluster.add_node(num_cpus=1, object_store_memory=100_000_000)
    planned = on_ray._OnRay.planned

    def lose_one(self, tasks):
        planned(self, tasks)
        # the first stage has run, some of it on that machine
        if tasks.version == 1:
            assert machine.node_id in self._places
            cluster.remove_node(machine, allow_graceful=False)

    monkeypatch.setattr(on_ray._OnRay, "planned", lose_one)
    runs = tmp_path / "runs"
    runs.write_text("")
    monkeypatch.setattr(on_ray, "_run_task", _counted(on_ray._run_task, str(runs)))
    plan = plan_distributed(query._get_optimized_plan())
    result = RayWorkers(threads=1).run(plan, 6)
    tm.assert_frame_equal(result, expected, rtol=1e-9)
    assert machine not in cluster.list_all_nodes()
    # what was there was computed again
    ran = Counter(runs.read_text().splitlines())
    assert max(ran.values()) > 1


@pytest.mark.slow
def test_captured_code_loses_a_machine(cluster, tmp_path, monkeypatch):
    # The totals are computed for the maximum and again to be compared with
    # it. Divided otherwise, sums of these come out otherwise.
    rng = np.random.default_rng(0)
    n = 4000
    data = pd.DataFrame({"k": rng.integers(0, 5, n), "x": rng.random(n) / 3})
    path = tmp_path / "data.parquet"
    data.to_parquet(path, row_group_size=100)
    machine = cluster.add_node(num_cpus=1, object_store_memory=100_000_000)
    session = Capture(workers=RayWorkers(threads=1))
    parts = []
    run = Run.__init__

    def spy(self, plan, n, runtime):
        parts.append(n)
        run(self, plan, n, runtime)

    monkeypatch.setattr(Run, "__init__", spy)
    totals = session.pandas.read_parquet(path).groupby("k", as_index=False)["x"].sum()
    largest = totals["x"].max()
    cluster.remove_node(machine, allow_graceful=False)
    deadline = time.monotonic() + 30
    while sum(node["Alive"] for node in ray.nodes()) > 2:
        assert time.monotonic() < deadline
        time.sleep(0.1)
    top = totals[totals["x"] == largest]
    expected = data.groupby("k", as_index=False)["x"].sum()
    expected = expected[expected["x"] == expected["x"].max()]
    tm.assert_frame_equal(unwrap(top), expected)
    assert set(parts) == {3}


@pytest.mark.slow
def test_kept_rows_of_a_lost_machine(cluster, tables, monkeypatch):
    monkeypatch.setattr(cost, "MERGE_ON_ONE_MAX_ROWS", 0)
    fact, _ = tables
    machine = cluster.add_node(num_cpus=1, object_store_memory=100_000_000)
    workers = RayWorkers(threads=1).steady()
    query = fact.group_by("id").agg(col("x").sum().alias("x"))
    kept = workers.keep(plan_distributed(query._get_optimized_plan()))
    assert isinstance(kept, Kept)
    expected = query.collect(use_physical_planner=True)
    cluster.remove_node(machine, allow_graceful=False)
    source = KeptSource(kept)
    rows = LazyDataFrame(source, source.resolve_schema())
    result = rows.filter(col("x") > 0).collect(workers=workers)
    tm.assert_frame_equal(result, expected[expected["x"] > 0].reset_index(drop=True))
    tm.assert_frame_equal(kept.frame(), expected)


def test_not_enough_cpus(workers):
    with pytest.raises(ValueError, match="no machine has 1000 CPUs"):
        RayWorkers(threads=1000).run(None)


def test_collect(workers, tables):
    fact, _ = tables
    query = fact.group_by("k").agg(col("id").sum().alias("s"))
    result = query.collect(workers=workers)
    tm.assert_frame_equal(result, query.collect(use_physical_planner=False))
    assert workers.stage_runs
    # a function without a name cannot be sent to the machines
    largest = col("x").rolling_apply(3, lambda values: values.max())
    query = fact.select("id", largest.alias("m"))
    with tm.assert_produces_warning(LazyFallbackWarning, match="cannot be sent"):
        result = query.collect(workers=workers)
    tm.assert_frame_equal(result, query.collect(use_physical_planner=False))
