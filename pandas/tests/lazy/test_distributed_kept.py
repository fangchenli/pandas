"""Results that stay on the workers, and queries that read them."""

import gc
from pathlib import Path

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

pytest.importorskip("pyarrow")

from pandas.lazy.capture import Capture
from pandas.lazy.distributed import (
    LocalWorkers,
    plan_distributed,
)
from pandas.lazy.distributed.kept import (
    Kept,
    KeptSource,
    with_rows_here,
)
from pandas.lazy.distributed.simulate import (
    simulate,
    simulate_keep,
)


@pytest.fixture(autouse=True)
def rows_stay_divided(monkeypatch):
    monkeypatch.setattr(cost, "BROADCAST_MAX_ROWS", 0)
    monkeypatch.setattr(cost, "MERGE_ON_ONE_MAX_ROWS", 0)


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(3)
    n = 900
    return pd.DataFrame(
        {
            "id": np.arange(n),
            "k": rng.integers(0, 60, n),
            "s": rng.choice(["ab", "cd", "ef", None], n),
            "x": rng.random(n) / 3,
        }
    )


@pytest.fixture(scope="module")
def path(tmp_path_factory, data):
    path = tmp_path_factory.mktemp("kept") / "data.parquet"
    data.to_parquet(path, row_group_size=60)
    return str(path)


def _source(kept):
    plan = KeptSource(kept)
    return LazyDataFrame(plan, plan.resolve_schema())


def _staged(query):
    return plan_distributed(query._get_optimized_plan())


FIRST = {
    "rows": lambda q: q.filter(col("x") > 0.05),
    "groups": lambda q: q.group_by("k", "s").agg(
        col("x").sum().alias("x"), col("id").max().alias("id")
    ),
    "sorted": lambda q: q.sort("x", descending=True),
    "joined": lambda q: q.join(q.select("k", col("id").alias("other")), on="k"),
    "window": lambda q: q.with_columns(col("x").sum().over("k").alias("x")),
}
SECOND = {
    "whole": lambda q: q,
    "columns": lambda q: q.select("x", "k"),
    "filter": lambda q: q.filter(col("k") > 20).select("id"),
    "groups": lambda q: q.group_by("k").agg(col("id").first().alias("first")),
    "sort": lambda q: q.sort("s"),
    "running": lambda q: q.select(col("id").cum_max().alias("m")),
    "join": lambda q: q.join(
        q.group_by("k").agg(col("x").max().alias("x")), on=["k", "x"]
    ),
    "length": lambda q: q.agg(col("k").count().alias("n")),
}


@pytest.mark.parametrize("n", [1, 3])
@pytest.mark.parametrize("second", SECOND)
@pytest.mark.parametrize("first", FIRST)
def test_query_over_kept_rows(path, first, second, n):
    rows = FIRST[first](scan(path))
    kept = simulate_keep(_staged(rows), n)
    assert isinstance(kept, Kept)
    here = rows.collect(use_physical_planner=True)
    assert len(kept) == len(here)
    tm.assert_frame_equal(kept.frame(), here, rtol=1e-9)
    query = SECOND[second](_source(kept))
    expected = SECOND[second](kept.frame().lazy()).collect(use_physical_planner=True)
    tm.assert_frame_equal(simulate(_staged(query), n), expected)
    local = with_rows_here(query).collect(use_physical_planner=True)
    tm.assert_frame_equal(local, expected)


def test_small_result_is_not_left_there(path):
    query = scan(path).agg(col("x").sum().alias("x"))
    assert isinstance(simulate_keep(_staged(query), 3), pd.DataFrame)


def test_other_workers_cannot_read_them(path):
    kept = simulate_keep(_staged(FIRST["groups"](scan(path))), 3)
    with pytest.raises(NotImplementedError, match="other workers kept"):
        simulate(_staged(_source(kept)), 2)


def test_files_are_removed_with_the_last_reference(path, tmp_path):
    rows = FIRST["groups"](scan(path))
    with LocalWorkers(2, threads=1, directory=tmp_path) as workers:
        kept = workers.keep(_staged(rows))
        assert isinstance(kept, Kept)
        query = _source(kept).group_by("s").agg(col("x").max().alias("m"))
        expected = kept.frame().lazy().group_by("s").agg(col("x").max().alias("m"))
        tm.assert_frame_equal(
            query.collect(workers=workers), expected.collect(use_physical_planner=False)
        )
        assert all(Path(name).exists() for name in kept.names)
        del query, kept, expected
        workers.last_plan = None
        gc.collect()
        assert not list(tmp_path.iterdir())


class Refusing:
    """Workers that are this process, and refuse some queries."""

    refuses = False

    def steady(self):
        return self

    def run(self, plan):
        if self.refuses:
            raise NotImplementedError("today")
        return simulate(plan, 3)

    def keep(self, plan):
        if self.refuses:
            raise NotImplementedError("today")
        return simulate_keep(plan, 3)


def _totals(df):
    return df.groupby("k", as_index=False)["x"].sum()


def _means(df):
    return df.groupby(["k", "s"], as_index=False).agg(x=("x", "mean"), n=("x", "count"))


def _running(df):
    df["x"] = df["x"].cumsum()
    return df


@pytest.mark.parametrize("first_refused", [False, True])
@pytest.mark.parametrize("rows", [_totals, _means, _running])
def test_values_of_two_queries_are_the_same(path, rows, first_refused):
    # computed in this process a sum adds in another order than on workers
    workers = Refusing()
    session = Capture(workers=workers)
    df = rows(session.pandas.read_parquet(path))
    workers.refuses = first_refused
    largest = df["x"].max()
    workers.refuses = not first_refused
    top = df[df["x"] == largest]
    assert len(top) == 1
    # a column that was not computed with the others
    everything = rows(pd.read_parquet(path))
    assert top["k"].tolist() == [everything["k"].iloc[everything["x"].argmax()]]
    if first_refused:
        assert "cannot run on workers (today)" in session.report()


def test_only_what_rounds_is_kept(path, monkeypatch):
    workers = Refusing()
    kept = []
    keep = workers.keep
    monkeypatch.setattr(
        workers, "keep", lambda plan: kept.append(plan) or keep(plan), raising=False
    )
    df = Capture(workers=workers).pandas.read_parquet(path)
    df[df["x"] > 0.1].to_pandas()
    df.groupby("k")[["x", "id"]].max().to_pandas()
    df.groupby("k")["id"].sum().to_pandas()
    df.sort_values("x").head(3).to_pandas()
    assert not kept
    df.groupby("k")["x"].sum().max()
    assert len(kept) == 1
