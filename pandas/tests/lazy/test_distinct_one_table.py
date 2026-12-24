"""
Distincts of rows that repeat, by one table of their keys
(pandas/lazy/physical/distinct_one_table.py).
"""

import numpy as np
import pyarrow as pa
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    concat,
    scan,
)
from pandas.lazy.backends.budget import MemoryBudget
from pandas.lazy.engine import pipeline
from pandas.lazy.physical import (
    batching,
    distinct_one_table,
    distinct_stream,
)
from pandas.lazy.physical.distinct_one_table import (
    OneTable,
    fits_one_table,
)

N = 40_000


@pytest.fixture
def frame():
    rng = np.random.default_rng(5)
    return pd.DataFrame(
        {
            "a": rng.integers(0, 200, N),
            "b": rng.integers(0, 30, N).astype("int32"),
            "x": rng.integers(0, 5_000, N) // 100 / 100,
            "t": rng.choice(["one", "two", "three", None], N),
            "u": rng.integers(0, 9_000, N).astype(str),
            "row": np.arange(N),
        }
    ).astype({"t": "str", "u": "str"})


@pytest.fixture
def path(frame, tmp_path):
    frame.to_parquet(tmp_path / "1.parquet", index=False, row_group_size=2_000)
    return tmp_path / "1.parquet"


@pytest.fixture
def reads(monkeypatch):
    """Whether all batches were read into one table, each time that began."""
    done = []
    read = OneTable.read

    def noted(self, batches):
        done.append(read(self, batches))
        return done[-1]

    monkeypatch.setattr(OneTable, "read", noted)
    monkeypatch.setattr(distinct_stream, "_FEW", 100)
    monkeypatch.setattr(distinct_stream, "_SAMPLE_ROWS", 4_000)
    monkeypatch.setattr(batching, "MIN_STREAM_ROWS", 1_000)
    monkeypatch.setattr(batching, "STREAM_ROWS", 2_000)
    return done


@pytest.fixture
def too_big(monkeypatch):
    monkeypatch.setattr(MemoryBudget, "too_big_to_read_whole", lambda *a: True)


def _check(query, frame, path, budget="1GB"):
    memory = MemoryBudget(10**9 if budget == "1GB" else budget)
    result = query(scan(path)).collect(memory_budget=memory)
    expected = query(frame.lazy()).collect()
    tm.assert_frame_equal(
        result.reset_index(drop=True), expected.reset_index(drop=True)
    )
    assert memory.used == 0


QUERIES = {
    "all": lambda t: t.select("a", "b").distinct(),
    "subset": lambda t: t.distinct("a", "b"),
    "amounts": lambda t: t.select("a", "x").distinct(),
    "text": lambda t: t.distinct("t", "a"),
    "few": lambda t: t.distinct("t"),
    "sorted after": lambda t: t.select("a", "b").distinct().sort("a"),
    "counted": lambda t: t.distinct("a", "b").agg(col("row").sum().alias("s")),
    "after a filter": lambda t: t.filter(col("row") % 3 > 0).distinct("a", "b"),
}


@pytest.mark.usefixtures("too_big")
class TestDistinct:
    @pytest.mark.parametrize("budget", ["1GB", 700_000, 300_000, 60_000])
    @pytest.mark.parametrize("query", QUERIES)
    def test_files(self, frame, path, reads, query, budget):
        _check(QUERIES[query], frame, path, budget)
        if budget == "1GB":
            assert reads == [True]

    def test_two_files(self, frame, path, reads):
        def query(table):
            return concat([table, table.filter(col("a") > 9)]).distinct("a", "b")

        _check(query, frame, path)
        assert reads == [True]

    @pytest.mark.parametrize("budget", ["1GB", 1_000_000])
    def test_memory_runs_out(self, tmp_path, reads, budget):
        # half of the rows are new, to the end
        rng = np.random.default_rng(0)
        k = np.arange(4 * N) // 2 + rng.integers(0, 2_000, 4 * N)
        frame = pd.DataFrame({"k": k * 7, "row": np.arange(4 * N)})
        frame.to_parquet(tmp_path / "1.parquet", index=False, row_group_size=2_000)
        _check(lambda t: t.distinct("k"), frame, tmp_path / "1.parquet", budget)
        assert reads == [budget == "1GB"]

    @pytest.mark.parametrize("few", [True, False])
    def test_a_value_without_key(self, frame, path, reads, few):
        # the packed keys have no place for it
        frame.loc[N // 2 :: 5_000, "x"] = np.inf
        frame.to_parquet(path, index=False, row_group_size=2_000)
        keys = ["x"] if few else ["x", "a"]
        _check(lambda t: t.distinct(*keys), frame, path)
        assert reads == [False]

    @pytest.mark.parametrize("memory", [True, False])
    def test_a_crowded_region(self, frame, path, reads, monkeypatch, memory):
        # some keys of a batch are in the table then, but not its rows
        enter, calls = distinct_one_table.KeyTable.enter, []

        def crowded(self, keys, added=None):
            done = enter(self, keys, added)
            calls.append(added is not None)
            return done and sum(calls) != 4

        monkeypatch.setattr(distinct_one_table.KeyTable, "enter", crowded)
        if not memory:
            monkeypatch.setattr(OneTable, "_larger", lambda *a: False)
        _check(QUERIES["subset"], frame, path)
        assert reads == [memory]

    @pytest.mark.parametrize("budget, all_in", [("1GB", True), (2_000_000, False)])
    def test_repeats_side_by_side(self, tmp_path, reads, monkeypatch, budget, all_in):
        # no key comes in two batches: with too little memory for all, it stops
        # early
        monkeypatch.setattr(distinct_one_table, "TRIAL_ROWS", 4_000)
        goes_on = []
        check = OneTable._goes_on
        monkeypatch.setattr(
            OneTable, "_goes_on", lambda s: goes_on.append(check(s)) or goes_on[-1]
        )
        frame = pd.DataFrame({"k": np.arange(4 * N) // 4, "row": np.arange(4 * N)})
        frame.to_parquet(tmp_path / "1.parquet", index=False, row_group_size=2_000)
        _check(lambda t: t.distinct("k"), frame, tmp_path / "1.parquet", budget)
        assert reads == goes_on == [all_in]

    def test_an_error(self, frame, path, reads, monkeypatch):
        def fails(self, more):
            raise ZeroDivisionError

        monkeypatch.setattr(OneTable, "_has_room", fails)
        memory = MemoryBudget(10**9)
        with pytest.raises(ZeroDivisionError):
            scan(path).distinct("a", "b").collect(memory_budget=memory)
        assert memory.used == 0


class TestFileThatFits:
    # the batches of a file that could be read whole, where that is faster
    # (engine/pipeline.py ``_few_groups``, ``_many_rows``)
    @pytest.fixture(autouse=True)
    def gates(self, reads, monkeypatch):
        monkeypatch.setattr(MemoryBudget, "too_big_to_read_whole", lambda *a: False)
        monkeypatch.setattr(pipeline, "_TABLE_MIN_ROWS", N // 2)
        monkeypatch.setattr(pipeline, "_DISTINCT_MIN_ROWS", N // 2)
        monkeypatch.setattr(pipeline, "_FEW_GROUPS", 0.003)

    @pytest.mark.parametrize(
        "query, taken",
        [
            (lambda q: q.select("a", "b").distinct(), True),
            (lambda q: q.distinct("a", "x"), False),  # (with a text that is no key)
            (lambda q: q.select("a", "x", "row").distinct("a", "x"), True),
            (lambda q: q.select("x").distinct(), True),
            (lambda q: q.select("t", "a").distinct(), True),
            # few values, whatever comes with them
            (lambda q: q.distinct("t"), True),
            # one whole number, a text of many values
            (lambda q: q.select("a").distinct(), False),
            (lambda q: q.select("a", "u").distinct(), False),
            # too few rows are left
            (lambda q: q.select("a", "b").filter(col("a") < 50).distinct(), False),
            (lambda q: q.select("a", "b").filter(col("a") < 150).distinct(), True),
        ],
        ids=[
            "plain",
            "text_beside",
            "number_beside",
            "float",
            "few_texts",
            "few",
            "one_whole_number",
            "many_texts",
            "few_left",
            "filter",
        ],
    )
    def test_when(self, frame, path, reads, query, taken):
        _check(query, frame, path)
        assert reads == [True] * taken

    def test_a_small_file(self, frame, path, reads, monkeypatch):
        monkeypatch.setattr(pipeline, "_TABLE_MIN_ROWS", N + 1)
        monkeypatch.setattr(pipeline, "_DISTINCT_MIN_ROWS", N + 1)
        _check(lambda q: q.distinct("t"), frame, path)
        assert not reads

    def test_ties(self, frame, path, monkeypatch):
        # the rows keep their order, so that the query does not run again
        runs = []
        batches = distinct_stream.distinct_batches

        def noted(*args):
            runs.append(args[4])
            return batches(*args)

        monkeypatch.setattr(distinct_stream, "distinct_batches", noted)
        _check(lambda q: q.select("a", "b").distinct().sort("a"), frame, path)
        assert runs == [True]


@pytest.mark.parametrize(
    "sample, texts, fits",
    [
        ({"a": np.arange(5), "b": np.arange(5.0)}, 0, True),
        ({"a": pa.array(["x", "y"])}, 2, True),
        ({"a": pa.array(["x", "y"])}, 1, False),
        ({"a": np.arange(2), "b": pa.array(["x", "y"])}, 9, False),
        ({"a": np.arange(2), "b": np.array(["x", 1], dtype=object)}, 9, False),
        ({"a": np.arange(2), "b": pa.array([1, None])}, 9, True),
        ({"a": np.array([0.123456789, 1])}, 9, False),
    ],
)
def test_fits_one_table(sample, texts, fits):
    assert fits_one_table(sample, ["a"], texts) == fits
