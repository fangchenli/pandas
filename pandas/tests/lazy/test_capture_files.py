"""Files read by captured code: as scans, in this process or on workers."""

import os

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm

pa = pytest.importorskip("pyarrow")

from pandas.lazy import cost
from pandas.lazy.capture import Capture
from pandas.lazy.capture.proxies import unwrap
from pandas.lazy.distributed import LocalWorkers
from pandas.lazy.distributed.simulate import (
    simulate,
    simulate_keep,
)


class Simulated:
    """Workers that are this process."""

    def __init__(self, n=3):
        self.n = n
        self.plans = []

    def steady(self):
        return self

    def run(self, plan):
        self.plans.append(plan)
        return simulate(plan, self.n)

    def keep(self, plan):
        self.plans.append(plan)
        return simulate_keep(plan, self.n)


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    n = 500
    return pd.DataFrame(
        {
            "k": rng.integers(0, 40, n),
            "t": rng.choice(["a", "bb", "", None], n),
            "x": np.where(rng.random(n) < 0.1, np.nan, rng.normal(size=n)),
            "d": pd.Timestamp("2020") + pd.to_timedelta(rng.integers(0, 90, n), "D"),
            "s": rng.integers(0, 100, n).astype("int16"),
        }
    )


@pytest.fixture(scope="module")
def path(data, tmp_path_factory):
    file = tmp_path_factory.mktemp("capture") / "data.parquet"
    data.to_parquet(file, row_group_size=60)
    return str(file)


@pytest.fixture(params=["here", "workers", "large"])
def workers(request, monkeypatch):
    if request.param == "large":
        # nothing is small enough to go to one worker
        monkeypatch.setattr(cost, "BROADCAST_MAX_ROWS", 0)
        monkeypatch.setattr(cost, "MERGE_ON_ONE_MAX_ROWS", 0)
    return None if request.param == "here" else Simulated()


def _changed(df):
    df["y"] = df["x"] * 2
    df.loc[df["k"] > 20, "y"] = 0.0
    return df


def _two_results(df):
    big = df[df["x"] > df["x"].mean()]
    return big.groupby("k")["x"].sum() / big["x"].sum()


def _rolled(df):
    df["r"] = df.groupby("k")["x"].rolling(3).mean().droplevel(0)
    return df


def _join(df):
    sizes = df.groupby("k").size().reset_index(name="n")
    return df.merge(sizes, on="k").sort_values(["n", "x"]).head(20)


PROGRAMS = {
    "whole": lambda df: df,
    "filter": lambda df: df[(df["x"] > 0) & (df["t"] != "a")],
    "labels": lambda df: df[df["x"] > 0].index,
    "column": lambda df: df["x"] + df["s"],
    "head": lambda df: df.head(70),
    "sort": lambda df: df.sort_values(["t", "x"]),
    "groups": lambda df: df.groupby(["t", "k"])[["x", "s"]].max(),
    "median": lambda df: df.groupby("k")["x"].median(),
    "running": lambda df: df.groupby("k")["x"].cumsum(),
    "rolling": lambda df: df.groupby("k")[["x", "s"]].rolling(3).mean(),
    "rolling_beside": _rolled,
    "forward": lambda df: df.groupby("k")["x"].ffill(limit=1),
    "bins": lambda df: df.resample("D", on="d")["x"].mean(),
    "length": len,
    "total": lambda df: df["s"].sum(),
    "distinct": lambda df: df.drop_duplicates(["k", "t"]),
    "dates": lambda df: df.groupby(df["d"].dt.month)["x"].max(),
    "set_index": lambda df: df.set_index("k")["x"],
    "by_label": lambda df: df.loc[df["k"] == 3, ["x", "t"]],
    "one_row": lambda df: df.iloc[123],
    "isin": lambda df: df[df["k"].isin(df.loc[df["x"] > 2, "k"])],
    "changed": _changed,
    "two_results": _two_results,
    "join": _join,
    "not_planned": lambda df: df.pivot_table(index="t", columns="s", values="x"),
}


@pytest.mark.parametrize("name", PROGRAMS)
def test_program_gives_what_eager_gives(data, path, workers, name):
    session = Capture(workers=workers)
    df = session.pandas.read_parquet(path)
    result = PROGRAMS[name](df)
    result = getattr(result, "to_pandas", lambda: result)()
    expected = PROGRAMS[name](pd.read_parquet(path))
    if isinstance(expected, (int, np.integer)):
        assert result == expected
    else:
        # a sum of floats adds in another order on several workers
        tm.assert_equal(result, expected, rtol=1e-9)
    assert not session.fallbacks or name == "not_planned"
    if workers is not None:
        assert workers.plans
    assert not [kind for kind, _, _ in session.events if kind == "local"]


def test_on_processes(path):
    expected = PROGRAMS["groups"](pd.read_parquet(path))
    with LocalWorkers(2) as workers:
        df = Capture(workers=workers).pandas.read_parquet(path)
        result = PROGRAMS["groups"](df).to_pandas()
    tm.assert_frame_equal(result, expected, rtol=1e-9)


def test_reads_what_is_needed(path):
    workers = Simulated()
    df = Capture(workers=workers).pandas.read_parquet(path)
    assert list(df.columns) == ["k", "t", "x", "d", "s"]
    assert df.dtypes["s"] == "int16"
    assert not workers.plans
    df["x"].sum()
    assert "columns=['x']" in repr(workers.plans[0].steps)


def test_rows_stay_with_the_workers(path):
    workers = Simulated()
    df = Capture(workers=workers).pandas.read_parquet(path)
    big = df[df["x"] > 0]
    totals = [big["x"].max(), big["s"].max(), big["k"].nunique()]
    expected = pd.read_parquet(path).query("x > 0")
    assert totals == [
        expected["x"].max(),
        expected["s"].max(),
        expected["k"].nunique(),
    ]
    # each query starts from the file
    n = len(workers.plans)
    big["d"].max()
    assert len(workers.plans) == n + 1
    # but not from a result that is here already
    big.to_pandas()
    n = len(workers.plans)
    big["d"].min()
    assert len(workers.plans) == n


def test_columns(path):
    df = Capture().pandas.read_parquet(path, columns=["x", "k"])
    tm.assert_frame_equal(df.to_pandas(), pd.read_parquet(path, columns=["x", "k"]))


def test_directory(data, tmp_path):
    data[:200].to_parquet(tmp_path / "0.parquet")
    data[200:].reset_index(drop=True).to_parquet(tmp_path / "1.parquet")
    session = Capture(workers=Simulated())
    df = session.pandas.read_parquet(tmp_path)
    assert not session.fallbacks
    tm.assert_frame_equal(df.to_pandas(), pd.read_parquet(tmp_path))


@pytest.mark.parametrize(
    "change",
    [
        lambda df: df.set_index("k"),
        lambda df: df.set_axis(np.arange(len(df)) * 2, axis=0),
        lambda df: df[5:],
        lambda df: df.astype({"t": "category"}),
        lambda df: df.rename_axis("name", axis=1),
    ],
)
def test_files_that_eager_reads(data, tmp_path, change):
    change(data).to_parquet(tmp_path / "f.parquet")
    session = Capture()
    df = session.pandas.read_parquet(tmp_path / "f.parquet")
    assert session.fallbacks == ["read_parquet"]
    tm.assert_frame_equal(df.to_pandas(), pd.read_parquet(tmp_path / "f.parquet"))


def test_calls_that_eager_runs(data, path, tmp_path):
    session = Capture()
    filtered = session.pandas.read_parquet(path, filters=[("k", "==", 3)])
    assert set(filtered["k"].to_pandas()) == {3}
    data.to_parquet(tmp_path / "keys", partition_cols=["k"])
    keys = session.pandas.read_parquet(tmp_path / "keys")
    tm.assert_frame_equal(keys.to_pandas(), pd.read_parquet(tmp_path / "keys"))
    with open(path, "rb") as file:
        session.pandas.read_parquet(file)
    assert session.fallbacks == ["read_parquet"] * 3
    with pytest.raises(FileNotFoundError):
        session.pandas.read_parquet(tmp_path / "none.parquet")


def test_file_that_changes(data, tmp_path):
    path = tmp_path / "f.parquet"
    data.to_parquet(path)
    df = Capture().pandas.read_parquet(path)
    before = df.to_pandas()
    other = Capture().pandas.read_parquet(path)
    data[:10].to_parquet(path)
    os.utime(path, ns=(1, 1))
    with pytest.raises(RuntimeError, match="has changed since it was read"):
        other["x"].sum()
    # the result is here already
    assert df["x"].sum() == before["x"].sum()


@pytest.mark.parametrize("by", ["k", "d"])  # both have ties
def test_column_that_eager_computed(path, by):
    # it is here, and the workers compute the columns beside it
    def program(pd_):
        df = pd_.read_parquet(path).sort_values(by, kind="stable")
        df["y"] = pd_.to_numeric(df["x"].astype(str), errors="coerce")
        return df.groupby("k")["y"].max(), df[df["x"] > 0][["k", "x", "y"]]

    workers = Simulated()
    session = Capture(workers=workers)
    for result, expected in zip(program(session.pandas), program(pd), strict=True):
        tm.assert_equal(unwrap(result), expected)
    assert workers.plans
    assert session.fallbacks


def test_why_workers_do_not_run_a_query(path):
    class Refusing(Simulated):
        def run(self, plan):
            raise NotImplementedError("today")

    session = Capture(workers=Refusing())
    df = session.pandas.read_parquet(path)
    with tm.assert_produces_warning(None):
        assert df["x"].sum() == pd.read_parquet(path)["x"].sum()
    assert "cannot run on workers (today)" in session.report()
