"""
Distincts of rows that repeat, by one table of their keys
(pandas/lazy/physical/distinct/one_table.py).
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
from pandas.lazy.engine import group_batches
from pandas.lazy.physical import batching
from pandas.lazy.physical.distinct import (
    one_table as distinct_one_table,
    stream as distinct_stream,
)
from pandas.lazy.physical.distinct.one_table import (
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
    # (the texts of u are stored as they are)
    frame.to_parquet(
        tmp_path / "1.parquet", index=False, row_group_size=2_000, use_dictionary=["t"]
    )
    return tmp_path / "1.parquet"


@pytest.fixture
def reads(monkeypatch):
    """Whether all batches were read into one table, each time that began."""
    done = []
    read = OneTable.read
    tables = []

    def noted(self, batches, trial=True):
        if self not in tables:
            tables.append(self)
            done.append(None)
        # (first a few batches, then the rest)
        done[-1] = read(self, batches, trial)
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

    @pytest.mark.parametrize("budget", ["1GB", 1_000_000, 200_000])
    @pytest.mark.parametrize("dictionary", [True, False])
    @pytest.mark.parametrize("wide", [False, True])
    @pytest.mark.parametrize(
        "query",
        [
            lambda t: t.select("u").distinct(),
            lambda t: t.distinct("u", "t"),
            lambda t: t.distinct("a", "u").sort("row"),
            lambda t: t.filter(col("a") > 40).distinct("u"),
            lambda t: t.filter(col("u") > "3").distinct("a", "u"),
            # numbers that take 64 bits, and some that are no amounts
            lambda t: t.distinct("k", "t"),
            lambda t: t.distinct("k", "f"),
        ],
        ids=["one", "two", "number", "filter", "text_filter", "wide", "floats"],
    )
    def test_many_texts(self, frame, path, reads, query, dictionary, wide, budget):
        rng = np.random.default_rng(1)
        some = rng.integers(-(2**62), 2**62, 900)
        frame["k"] = some[rng.integers(0, 900, N)]
        frame["f"] = (some / 3)[rng.integers(0, 9, N)]
        frame.loc[::50, ["u", "f"]] = np.nan
        frame.loc[1::50, "f"] = 0.0
        frame.loc[2::50, "f"] = -0.0
        if wide:
            frame["u"] = "a longer text " + frame["u"] + " é"
        frame.to_parquet(
            path, index=False, row_group_size=3_000, use_dictionary=dictionary
        )
        _check(query, frame, path, budget)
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
    # (engine/group_batches.py)
    @pytest.fixture(autouse=True)
    def gates(self, reads, monkeypatch):
        monkeypatch.setattr(MemoryBudget, "too_big_to_read_whole", lambda *a: False)
        monkeypatch.setattr(group_batches, "_TABLE_MIN_ROWS", N // 2)
        monkeypatch.setattr(group_batches, "_DISTINCT_MIN_ROWS", N // 2)
        monkeypatch.setattr(group_batches, "_FEW_GROUPS", 0.003)

    @pytest.mark.parametrize(
        "query, taken",
        [
            (lambda q: q.select("a", "b").distinct(), True),
            # a text that is no key, that the file stores as codes or not
            (lambda q: q.select("a", "x", "t").distinct("a", "x"), True),
            (lambda q: q.select("a", "x", "u").distinct("a", "x"), False),
            (lambda q: q.select("a", "x", "row").distinct("a", "x"), True),
            (lambda q: q.select("x").distinct(), True),
            (lambda q: q.select("t", "a").distinct(), True),
            # few values, whatever comes with them
            (lambda q: q.distinct("t"), True),
            (lambda q: q.select("a", "u").distinct(), True),
            # one whole number
            (lambda q: q.select("a").distinct(), False),
            # too few rows are left
            (lambda q: q.select("a", "b").filter(col("a") < 50).distinct(), False),
            (lambda q: q.select("a", "b").filter(col("a") < 150).distinct(), True),
        ],
        ids=[
            "plain",
            "codes_beside",
            "text_beside",
            "number_beside",
            "float",
            "few_texts",
            "few",
            "many_texts",
            "one_whole_number",
            "few_left",
            "filter",
        ],
    )
    def test_when(self, frame, path, reads, query, taken):
        _check(query, frame, path)
        assert reads == [True] * taken

    def test_a_small_file(self, frame, path, reads, monkeypatch):
        monkeypatch.setattr(group_batches, "_TABLE_MIN_ROWS", N + 1)
        monkeypatch.setattr(group_batches, "_DISTINCT_MIN_ROWS", N + 1)
        _check(lambda q: q.distinct("t"), frame, path)
        assert not reads

    def test_ties(self, frame, path, monkeypatch):
        # the rows keep their order, so that the query does not run again
        runs = []
        batches = distinct_stream.distinct_batches

        def noted(*args):
            runs.append(args[4])
            return batches(*args)

        monkeypatch.setattr(
            "pandas.lazy.physical.distinct.distinct.distinct_batches", noted
        )
        _check(lambda q: q.select("a", "b").distinct().sort("a"), frame, path)
        assert runs == [True]


@pytest.mark.parametrize(
    "sample, coded, fits",
    [
        ({"a": np.arange(5), "b": np.arange(5.0)}, set(), True),
        ({"a": pa.array(["x", "y"])}, set(), True),
        ({"a": np.arange(2), "b": pa.array(["x", "y"])}, set(), False),
        ({"a": np.arange(2), "b": pa.array(["x", "y"])}, {"b"}, True),
        ({"a": np.arange(2), "b": np.array(["x", 1], dtype=object)}, set(), False),
        ({"a": np.arange(2), "b": pa.array([1, None])}, set(), True),
        ({"a": np.array([0.123456789, 1])}, set(), True),
        ({"a": pa.array([b"x"])}, set(), False),
    ],
)
def test_fits_one_table(sample, coded, fits):
    assert fits_one_table(sample, ["a"], coded) == fits


def test_after_an_expression_on_the_whole_column(tmp_path):
    # it joins the batches, whose texts are no codes then
    n = 5_000
    frame = pd.DataFrame({"k": [f"t{i % 5}" for i in range(n)], "x": np.arange(n) / 2})
    path = tmp_path / "t.parquet"
    frame.to_parquet(path, row_group_size=300)
    query = scan(path).with_columns((col("x") - col("x").mean()).alias("y")).distinct()
    expected = frame.assign(y=frame["x"] - frame["x"].mean())
    tm.assert_frame_equal(query.collect(memory_budget=60_000), expected)


def test_more_columns_than_64():
    # (raised: the kernel had room for 64)
    rng = np.random.default_rng(0)
    values = np.zeros((3000, 105), dtype=np.int64)
    values[:, :3] = rng.integers(0, 3, (3000, 3))
    frame = pd.DataFrame(values).add_prefix("c")
    result = frame.lazy().distinct().collect()
    tm.assert_frame_equal(result, frame.drop_duplicates().reset_index(drop=True))
