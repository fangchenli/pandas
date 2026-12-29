"""
Group-bys whose text keys are numbered as batches are read
(pandas/lazy/physical/groupby/numbered.py).
"""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    scan,
)
from pandas.lazy.backends.budget import MemoryBudget
from pandas.lazy.engine import (
    group_batches,
    run,
)
from pandas.lazy.physical import batching
from pandas.lazy.physical.groupby import (
    dense,
    numbered,
    stream as groupby_stream,
)
from pandas.lazy.physical.late import stats

pytest.importorskip("pyarrow")

N = 15_000


@pytest.fixture(scope="module")
def frame():
    rng = np.random.default_rng(5)
    many = pd.Series([f"some text of é {i}" for i in rng.zipf(1.3, N) % 5_000])
    few = pd.Series(rng.choice(["", "a", "é", "abc", None], N))
    frame = pd.DataFrame(
        {
            "many": many.astype("str"),
            "few": few.astype("str"),
            "own": pd.Series([f"row {i}" for i in range(N)], dtype="str"),
            "none": pd.Series([None] * N, dtype="str"),
            "a": rng.integers(0, 40, N),
            "x": rng.integers(0, 90, N) / 4,
            "v": rng.normal(size=N).round(3),
            "i": rng.integers(-99, 99, N),
            "day": pd.Timestamp("2020")
            + pd.to_timedelta(rng.integers(0, 20, N), unit="D"),
        }
    )
    frame.loc[rng.random(N) < 0.05, ["many", "v"]] = [None, np.nan]
    frame.loc[rng.random(N) < 0.02, "x"] = np.nan
    frame["whole"] = pd.array(frame["i"], dtype="Int64")
    frame.loc[::7, "whole"] = pd.NA
    return frame


@pytest.fixture(params=[True, False], ids=["codes", "plain"])
def path(frame, tmp_path_factory, request):
    path = tmp_path_factory.mktemp("numbered") / "t.parquet"
    frame.to_parquet(
        path, index=False, row_group_size=1_500, use_dictionary=request.param
    )
    return path


@pytest.fixture(autouse=True)
def small(monkeypatch):
    monkeypatch.setattr(batching, "MIN_STREAM_ROWS", 1_000)
    monkeypatch.setattr(batching, "STREAM_ROWS", 3_000)
    monkeypatch.setattr(run, "_NUMBERED_ROWS", 1_500)
    monkeypatch.setattr(group_batches, "_TEXT_GROUPS_MIN_ROWS", 0)
    monkeypatch.setattr(group_batches, "_TABLE_MIN_ROWS", 0)
    monkeypatch.setattr(groupby_stream, "_MANY_GROUPS", 100)


@pytest.fixture
def ways(monkeypatch):
    """What was done, once each."""
    done = set()

    def noted(owner, name):
        run = getattr(owner, name)

        def note(*args, **kwargs):
            done.add(name)
            return run(*args, **kwargs)

        monkeypatch.setattr(owner, name, note)

    noted(numbered.NumberedKeys, "_numbered")
    noted(numbered.NumberedKeys, "with_texts")
    noted(groupby_stream, "_batch_groups")
    noted(groupby_stream, "_partial_table")
    noted(groupby_stream, "_text_groups")
    noted(dense.DenseGroups, "add")
    return done


AGGS = [
    col("v").sum().alias("s"),
    col("v").mean().alias("m"),
    col("i").min().alias("lo"),
    col("v").max().alias("hi"),
    col("v").count().alias("n"),
]
QUERIES = {
    "many": lambda t: t.group_by("many").agg(*AGGS),
    "few": lambda t: t.group_by("few").agg(*AGGS),
    "two": lambda t: t.group_by("few", "many").agg(*AGGS),
    "integer": lambda t: t.group_by("a", "many").agg(*AGGS),
    "date": lambda t: t.group_by("few", "day").agg(*AGGS),
    "nullable": lambda t: t.group_by("few", "whole").agg(*AGGS),
    "float": lambda t: t.group_by("many", "x").agg(col("i").sum().alias("s")),
    "count": lambda t: t.group_by("many").agg(
        col("many").count().alias("n"), col("few").count().alias("f")
    ),
    "filter": lambda t: t.filter(col("i") > 80).group_by("many").agg(*AGGS),
    "text_filter": lambda t: (
        t.filter(col("many") > "some text of é 5").group_by("many").agg(*AGGS)
    ),
    # (most rows are kept: they stay among the others)
    "most": lambda t: t.filter(col("i") < 90).group_by("few").agg(*AGGS),
    "most_many": lambda t: t.filter(col("i") < 90).group_by("few", "many").agg(*AGGS),
    "most_first": lambda t: (
        t.filter(col("few") != "a")
        .with_columns((col("v") * 2 - col("i")).alias("w"))
        .group_by("many", "few")
        .agg(col("own").first().alias("f"), col("w").sum().alias("s"))
    ),
    "nothing": lambda t: t.filter(col("i") > 1_000).group_by("many").agg(*AGGS),
    "missing": lambda t: t.group_by("none", "a").agg(*AGGS),
    "median": lambda t: t.group_by("many").agg(col("v").median().alias("m")),
    "spread": lambda t: t.group_by("few").agg(col("v").std().alias("m")),
    "first": lambda t: t.group_by("many").agg(
        col("own").first().alias("f"), col("day").max().alias("d")
    ),
    "computed": lambda t: (
        t.with_columns((col("i") * 2).alias("j"))
        .group_by("many")
        .agg(col("j").sum().alias("s"))
    ),
    "having": lambda t: t.group_by("many").agg(*AGGS).filter(col("n") > 3),
    "top": lambda t: t.group_by("many").agg(*AGGS).sort("s", descending=True).limit(20),
}


@pytest.mark.parametrize("budget", ["1GB", 200_000, 30_000])
@pytest.mark.parametrize("query", QUERIES.values(), ids=QUERIES)
def test_same_groups(frame, path, ways, query, budget):
    memory = MemoryBudget(10**9 if budget == "1GB" else budget)
    result = query(scan(path)).collect(memory_budget=memory)
    expected = query(frame.lazy()).collect(memory_budget="4GB")
    tm.assert_frame_equal(result, expected, rtol=1e-12)
    assert memory.used == 0
    if budget in (200_000, 30_000) and query is not QUERIES["nothing"]:
        assert "_numbered" in ways


@pytest.mark.parametrize("budget", [200_000, 30_000])
@pytest.mark.parametrize("name", ["many", "few", "two", "integer", "median"])
def test_written(frame, path, tmp_path, name, budget):
    query = QUERIES[name]
    query(scan(path)).sink_parquet(tmp_path / "out", memory_budget=budget)
    expected = query(frame.lazy()).collect(memory_budget="4GB")
    tm.assert_frame_equal(pd.read_parquet(tmp_path / "out"), expected, rtol=1e-12)


@pytest.mark.parametrize(
    "name, budget, done",
    [
        ("many", 10**9, {"_numbered", "with_texts", "add"}),
        # small partial tables, made on the threads that number the batches
        ("few", 10**9, {"_numbered", "with_texts", "_batch_groups"}),
        # no memory for all texts
        (
            "many",
            200_000,
            {"_numbered", "with_texts", "_partial_table", "_text_groups"},
        ),
    ],
)
def test_ways(path, ways, name, budget, done):
    with pd.option_context("compute.lazy.threads", 2):
        QUERIES[name](scan(path)).collect(memory_budget=budget)
    assert ways - {"add"} == done - {"add"}
    assert "add" not in done or "add" in ways


@pytest.mark.parametrize(
    "query",
    [
        # nearly every row has its own text, or an aggregate reads the key
        lambda t: t.group_by("own").agg(*AGGS),
        lambda t: t.group_by("many").agg(col("many").max().alias("m")),
    ],
)
@pytest.mark.parametrize("budget", ["1GB", 300_000])
def test_texts_kept(frame, path, ways, query, budget):
    result = query(scan(path)).collect(memory_budget=budget)
    tm.assert_frame_equal(result, query(frame.lazy()).collect(), rtol=1e-12)
    assert "_numbered" not in ways


def test_texts_of_the_top_groups_only(path, ways):
    before = stats["rows"]
    QUERIES["top"](scan(path)).collect()
    assert "with_texts" in ways
    # (one more group tells whether the last place is shared)
    assert stats["rows"] - before <= 21


@pytest.mark.parametrize(
    "name, query",
    [("_text_groups", "many"), ("_partial_table", "many"), ("_batch_groups", "few")],
)
def test_an_error(path, monkeypatch, name, query):
    run, calls = getattr(groupby_stream, name), []

    def fail(*args):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("no luck")
        return run(*args)

    monkeypatch.setattr(groupby_stream, name, fail)
    memory = MemoryBudget(200_000)
    with pytest.raises(RuntimeError, match="no luck"):
        QUERIES[query](scan(path)).collect(memory_budget=memory)
    assert memory.used == 0


@pytest.mark.parametrize("n_new", [50, 1_000, 3_000])
def test_order_with_rows_apart(tmp_path, n_new):
    # rows held as they are (median): those with a numbered text split by key, the
    # few others among them in memory
    rng = np.random.default_rng(1)
    frame = pd.DataFrame({"many": np.arange(N) % 300, "v": np.arange(N) % 977})
    frame["many"] = "t" + frame["many"].astype("str")
    at = np.sort(rng.choice(N, n_new, replace=False))
    frame.loc[at, "many"] = [f"new {i}" for i in range(n_new)]
    frame.to_parquet(tmp_path / "t.parquet", index=False, row_group_size=1_500)
    query = QUERIES["median"]
    expected = query(frame.lazy()).collect()
    for budget in (100_000, 250_000, 400_000):
        result = query(scan(tmp_path / "t.parquet")).collect(memory_budget=budget)
        tm.assert_frame_equal(result, expected)


def test_whole_numbers_and_floats(tmp_path, frame):
    # an int64 column divided is float64 in some batches: the table ends there
    data = frame[["many", "a", "i"]].assign(d=np.where(np.arange(N) < N // 2, 2, 0))
    data.to_parquet(tmp_path / "t.parquet", index=False, row_group_size=1_500)

    def query(table):
        table = table.with_columns((col("i") // col("d")).alias("q"))
        return table.group_by("many", "a").agg(col("q").max().alias("m"))

    for budget in ("1GB", 300_000):
        result = query(scan(tmp_path / "t.parquet")).collect(memory_budget=budget)
        tm.assert_frame_equal(result, query(data.lazy()).collect())


def test_texts_need_the_memory(tmp_path, monkeypatch):
    # new texts to the end, and more groups than texts: what is held goes to disk
    # before a text has to do without a number
    rng = np.random.default_rng(0)
    texts = np.arange(4 * N) // 40 - rng.integers(0, 90, 4 * N)
    frame = pd.DataFrame({"many": pd.Series([f"text {i}" for i in texts], dtype="str")})
    frame["a"] = rng.integers(-(2**62), 2**62, 30)[rng.integers(0, 30, 4 * N)]
    frame["v"] = rng.integers(0, 99, 4 * N) / 4
    frame["i"] = np.arange(4 * N)
    frame.to_parquet(tmp_path / "t.parquet", index=False, row_group_size=1_500)
    keys = []
    make_room = groupby_stream._Streamed._make_room

    def noted(self):
        make_room(self)
        assert self.table is None and not self.memory.nbytes
        keys.append(self.numbers)

    monkeypatch.setattr(groupby_stream._Streamed, "_make_room", noted)
    memory = MemoryBudget(1_000_000)
    result = QUERIES["integer"](scan(tmp_path / "t.parquet")).collect(
        memory_budget=memory
    )
    expected = QUERIES["integer"](frame.lazy()).collect(memory_budget="4GB")
    tm.assert_frame_equal(result, expected, rtol=1e-12)
    assert keys and not keys[0]._closed
    assert memory.used == 0


@pytest.mark.parametrize("budget", [30_000, 60_000, 200_000])
def test_input_in_order_of_a_key(tmp_path, ways, budget):
    # a batch has several row groups, each with a dictionary of its own: the groups
    # of texts without a number still have one row each
    frame = pd.DataFrame({"a": np.arange(N) // 70, "v": np.arange(N) % 50})
    frame["many"] = "text " + (frame["a"] % 500).astype("str")
    frame.loc[::20, "many"] = None
    frame.to_parquet(tmp_path / "t.parquet", index=False, row_group_size=400)

    def query(table):
        return table.group_by("a", "many").agg(col("v").sum().alias("s"))

    result = query(scan(tmp_path / "t.parquet")).collect(memory_budget=budget)
    tm.assert_frame_equal(result, query(frame.lazy()).collect())
    assert "_text_groups" in ways or budget > 60_000


def test_batches_without_rows(frame, path, monkeypatch):
    # (a join may hand on such batches, also as its last)
    with_first = groupby_stream.with_first

    def with_empty(first, batches):
        for batch in with_first(first, batches):
            yield batch
            yield {name: arr[:0] for name, arr in batch.items()}

    monkeypatch.setattr(groupby_stream, "with_first", with_empty)

    def query(table):
        return table.group_by("many", "few").agg(col("i").sum().alias("s"))

    got = query(scan(path)).collect(memory_budget=200_000)
    expected = query(frame.lazy()).collect(optimize=False, use_physical_planner=False)
    tm.assert_frame_equal(got, expected)
