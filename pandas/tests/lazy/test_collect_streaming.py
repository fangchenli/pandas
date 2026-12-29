"""``collect(streaming=True)``: the rows of ``collect()``, in DataFrames of a size."""

import threading

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    scan,
)
from pandas.lazy.backends.budget import MemoryBudget
from pandas.lazy.planning import run

pytest.importorskip("pyarrow")

N = 20_000
SIZE = 1_000


@pytest.fixture(scope="module")
def frame():
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "n": np.arange(N),
            "k": rng.integers(0, 500, N),
            "v": rng.normal(size=N),
            "s": pd.array([f"text {i % 700}" for i in range(N)], dtype="str"),
            "d": pd.Timestamp("2020-01-01") + pd.to_timedelta(np.arange(N), "min"),
            "c": pd.Categorical([["low", "high"][i % 2] for i in range(N)]),
        }
    )


@pytest.fixture(scope="module")
def path(frame, tmp_path_factory):
    path = tmp_path_factory.mktemp("streaming") / "t.parquet"
    frame.to_parquet(path, index=False, row_group_size=3_000)
    return str(path)


QUERIES = {
    "rows": lambda t: t,
    "filter": lambda t: t.filter(col("v") > 1).select(
        "n", "s", (col("v") * 2).alias("w")
    ),
    "nothing": lambda t: t.filter(col("v") > 1e9),
    "head": lambda t: t.head(2_500),
    "tail": lambda t: t.tail(2_500),
    "group_by": lambda t: t.group_by("s").agg(col("v").sum().alias("x")),
    "first_groups": lambda t: t.group_by("s").agg(col("n").max().alias("x")).head(5),
    "sort": lambda t: t.sort("s", "v"),
    "distinct": lambda t: t.select("k", "c").distinct(),
    "window": lambda t: t.with_columns(col("v").sum().over("k").alias("w")),
    "join": lambda t: t.join(
        t.group_by("k").agg(col("n").min().alias("first")), on="k", how="left"
    ),
}


@pytest.mark.parametrize("name", QUERIES)
@pytest.mark.parametrize("from_file", [True, False])
@pytest.mark.parametrize("budget", [None, "1MB"])
def test_rows_of_collect(frame, path, name, from_file, budget):
    query = QUERIES[name](scan(path) if from_file else frame.lazy())
    parts = list(query.collect(streaming=True, batch_size=SIZE, memory_budget=budget))
    assert all(len(part) <= SIZE for part in parts)
    assert all(part.index.equals(pd.RangeIndex(len(part))) for part in parts)
    # (one without rows only where the result has none)
    assert len(parts) == 1 or all(len(part) for part in parts)
    tm.assert_frame_equal(pd.concat(parts, ignore_index=True), query.collect())


@pytest.mark.parametrize("name", ["rows", "filter", "sort", "window"])
def test_keeps_the_index(frame, name):
    indexed = frame.set_index(frame["n"].to_numpy()[::-1] * 3)
    query = QUERIES[name](indexed.lazy())
    parts = query.collect(streaming=True, batch_size=SIZE, preserve_index=True)
    tm.assert_frame_equal(pd.concat(list(parts)), query.collect(preserve_index=True))


def test_index_of_set_index(frame):
    query = frame.lazy().set_index("n").filter(col("v") > 1)
    parts = list(query.collect(streaming=True, batch_size=SIZE))
    assert len(parts) > 1
    tm.assert_frame_equal(pd.concat(parts), query.collect())


def test_categories_arrow_cannot_hold():
    values = pd.Categorical([pd.Interval(i % 3, i % 3 + 1) for i in range(10)])
    query = pd.DataFrame({"c": values, "n": range(10)}).lazy()
    parts = list(query.collect(streaming=True, batch_size=4))
    assert [len(part) for part in parts] == [4, 4, 2]
    tm.assert_frame_equal(pd.concat(parts, ignore_index=True), query.collect())


def test_stays_within_the_budget(path):
    budget = MemoryBudget(1 << 18)
    parts = scan(path).sort("v").collect(streaming=True, memory_budget=budget)
    assert sum(map(len, parts)) == N
    assert budget.spilled_bytes > 0
    budget.close()


def test_stops_with_the_caller(path, monkeypatch):
    given = []
    whole = run.arrays_to_dataframe

    def counted(arrays, **options):
        given.append(True)
        return whole(arrays, **options)

    monkeypatch.setattr(run, "arrays_to_dataframe", counted)
    parts = scan(path).collect(streaming=True, batch_size=10)
    assert next(parts)["n"].tolist() == list(range(10))
    parts.close()
    # (the one taken, two in the queue, and the one that waits to be put there)
    assert len(given) <= 4
    assert not any(t.name == "stream-read" for t in threading.enumerate())


def test_error_comes_after_the_rows_before_it(path, monkeypatch):
    whole = run.arrays_to_dataframe

    def fails(arrays, **options):
        frame = whole(arrays, **options)
        if frame["n"].iloc[0] >= 2 * SIZE:
            raise RuntimeError("no more")
        return frame

    monkeypatch.setattr(run, "arrays_to_dataframe", fails)
    parts = scan(path).collect(streaming=True, batch_size=SIZE)
    assert len(next(parts)) == len(next(parts)) == SIZE
    with pytest.raises(RuntimeError, match="no more"):
        next(parts)


def test_batch_size_must_be_positive(frame):
    with pytest.raises(ValueError, match="batch_size must be positive"):
        frame.lazy().collect(streaming=True, batch_size=0)
