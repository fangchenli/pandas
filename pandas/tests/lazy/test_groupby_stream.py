"""
Group-bys over a file's batches with more groups than the budget holds
(pandas/lazy/physical/groupby_stream.py): split by a hash of the keys, or
cut into runs where the file is in the order of the first key.
"""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pandas._libs.lazy_rows import number_keys

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    scan,
)
from pandas.lazy.backends.budget import (
    MemoryBudget,
    parse_size,
)
from pandas.lazy.backends.raw_file import RawFile
from pandas.lazy.physical import groupby_stream
from pandas.lazy.physical.by_parts import InputOrder
from pandas.lazy.physical.groupby_coded import part_aggregates
from pandas.lazy.physical.groupby_run import SortedRun


class TestNumberKeys:
    @pytest.mark.parametrize("n", [1, 33, 500, 70_000])
    @pytest.mark.parametrize("distinct", [1, 7, 5_000, 10**9])
    @pytest.mark.parametrize("n_keys", [1, 2, 3])
    def test_as_factorize(self, n, distinct, n_keys):
        rng = np.random.default_rng(n + n_keys)
        keys = [rng.integers(-distinct, distinct, n) * 2**31 for _ in range(n_keys)]
        codes, rows, sizes = number_keys(keys)
        frame = pd.DataFrame(dict(enumerate(keys)))
        expected = frame.groupby(list(frame), sort=False).ngroup().to_numpy()
        tm.assert_numpy_array_equal(codes, expected)
        tm.assert_numpy_array_equal(sizes, np.bincount(expected))
        first = np.unique(expected, return_index=True)[1]
        tm.assert_numpy_array_equal(rows, first)

    def test_empty(self):
        codes, rows, sizes = number_keys([np.array([], dtype=np.int64)] * 2)
        assert len(codes) == len(rows) == len(sizes) == 0

    def test_unlike_lengths(self):
        with pytest.raises(ValueError, match="length|rows|as many"):
            number_keys([np.arange(3), np.arange(4)])

    def test_no_keys(self):
        with pytest.raises(ValueError, match="key"):
            number_keys([])


class TestPartAggregates:
    FUNCS = (
        *("sum", "mean", "min", "max", "count", "first", "last"),
        *("std", "var", "median", "n_unique"),
    )

    @pytest.mark.parametrize("keys", [["a"], ["a", "b"]])
    @pytest.mark.parametrize("value", ["i", "f"])
    def test_values(self, keys, value):
        rng = np.random.default_rng(3)
        n = 5_000
        arrays = {
            "a": rng.integers(0, 700, n),
            "b": rng.integers(0, 3, n).astype(np.int32),
            "i": rng.integers(-50, 50, n),
            "f": np.where(rng.random(n) < 0.1, np.nan, rng.normal(size=n)),
        }
        got = part_aggregates(arrays, keys, [(f, value, f) for f in self.FUNCS], {}, {})
        grouped = pd.DataFrame(arrays).groupby(keys, sort=False)[value]
        expected = grouped.agg(
            **{f: "nunique" if f == "n_unique" else f for f in self.FUNCS}
        ).reset_index()
        tm.assert_frame_equal(pd.DataFrame(got), expected)

    @pytest.mark.parametrize(
        "key",
        [
            np.array([1.0, 2.0, 1.0]),
            np.array([1, 2, 1], dtype=np.uint64),
            np.array([1, 1, 2]),
            np.array([], dtype=np.int64),
        ],
    )
    def test_left_to_the_whole_group_by(self, key):
        arrays = {"k": key, "v": np.arange(len(key))}
        assert part_aggregates(arrays, ["k"], [("s", "v", "sum")], {}, {}) is None


def test_raw_file(tmp_path):
    file = RawFile(tmp_path / "x")
    a, b = np.arange(1_000), np.arange(7.0)
    assert file.write([memoryview(a), memoryview(b"")]) == 0
    at = file.write([b, a[::-1].copy()])
    assert at == a.nbytes
    got = np.empty(5)
    file.read_into(got, at + 2 * 8)
    tm.assert_numpy_array_equal(got, b[2:])
    whole = np.empty(1_000, dtype=np.int64)
    file.read_into(whole, at + b.nbytes)
    tm.assert_numpy_array_equal(whole, a[::-1])
    with pytest.raises(EOFError, match="ends before"):
        file.read_into(got, at + b.nbytes + a.nbytes - 8)
    file.remove()
    assert not list(tmp_path.iterdir())


class TestSortedRun:
    @staticmethod
    def _merged(pieces):
        frame = pd.concat([pd.DataFrame(p) for p in pieces])
        out = frame.groupby("k", sort=False, as_index=False).sum()
        return {name: out[name].to_numpy() for name in out}

    @pytest.mark.parametrize("merge", [True, False])
    def test_whole_groups(self, merge):
        run = SortedRun("k", self._merged if merge else None)
        batches = [[1, 1, 2, 2], [2], [2, 3], [], [3, 4, 5], [6, 7]]
        pieces = []
        for keys in batches:
            key = np.array(keys, dtype=np.int64)
            batch = {"k": key, "n": np.ones(len(key), dtype=np.int64)}
            pieces.append(run.cut(self._merged([batch]) if merge else batch))
        pieces.append(run.rest)
        seen = [set(p["k"]) for p in pieces]
        assert sum(map(len, seen)) == len(set().union(*seen)) == 7
        counts = self._merged(pieces)
        assert counts["k"].tolist() == [1, 2, 3, 4, 5, 6, 7]
        assert counts["n"].tolist() == [2, 4, 2, 1, 1, 1, 1]

    def test_ends(self):
        run = SortedRun("k", None)
        assert len(run.cut({"k": np.array([1, 5])})["k"]) == 1
        assert run.cut({"k": np.array([4, 6])}) is None  # below the 5
        assert run.cut({"k": np.array([6, 5])}) is None
        assert run.cut({"k": np.array([6.0, 7.0])}) is None
        assert run.rest["k"].tolist() == [5]


N = 30_000


@pytest.fixture(scope="module", params=["sorted", "last row out of order", "shuffled"])
def frame(request):
    rng = np.random.default_rng(5)
    k = rng.integers(0, N // 4, N)
    if request.param != "shuffled":
        k = np.sort(k)
    if request.param == "last row out of order":
        k[-1] = -1
    out = pd.DataFrame(
        {
            "k": k,
            "k2": rng.integers(0, 3, N),
            "i": rng.integers(-9, 9, N),
            "f": np.where(rng.random(N) < 0.1, np.nan, rng.normal(size=N).round(3)),
            "u": rng.random(N),
        }
    )
    out["t"] = pd.Series([f"t{x}" for x in k], dtype="str")
    out["n"] = pd.array(out["i"], dtype="int64[pyarrow]")
    out.loc[rng.random(N) < 0.1, "n"] = pd.NA
    out.attrs["order"] = request.param
    return out


@pytest.fixture
def path(frame, tmp_path):
    out = str(tmp_path / "in.parquet")
    table = pa.Table.from_pandas(frame.assign(), preserve_index=False)
    pq.write_table(table, out, row_group_size=N // 10)
    return out


QUERIES = {
    "sums": lambda df: df.group_by("k").agg(
        col("i").sum().alias("a"), col("f").mean().alias("b")
    ),
    "two keys": lambda df: df.group_by("k", "k2").agg(
        col("f").min().alias("a"), col("n").sum().alias("b")
    ),
    "first and last": lambda df: (
        df.filter(col("u") < 0.6)
        .group_by("k")
        .agg(col("i").first().alias("a"), col("t").last().alias("b"))
    ),
    "rows kept": lambda df: df.group_by("k").agg(
        col("f").median().alias("a"), col("i").n_unique().alias("b")
    ),
    "text key": lambda df: df.group_by("t").agg(col("i").sum().alias("a")),
    "nullable key": lambda df: df.group_by("k", "n").agg(col("f").sum().alias("a")),
    "having": lambda df: (
        df.group_by("k").agg(col("i").sum().alias("a")).filter(col("a") > 4)
    ),
    "having over all": lambda df: (
        df.group_by("k")
        .agg(col("i").sum().alias("a"))
        .filter(col("a") > col("a").mean())
    ),
    "none left": lambda df: (
        df.group_by("k").agg(col("i").sum().alias("a")).filter(col("a") > 10**6)
    ),
    "no rows": lambda df: (
        df.filter(col("u") > 2)
        .group_by("k", "k2")
        .agg(col("i").sum().alias("a"), col("f").median().alias("b"))
    ),
    "group-by above": lambda df: (
        df.group_by("k", "k2")
        .agg(col("i").sum().alias("a"))
        .group_by("k2")
        .agg(col("a").max().alias("b"), col("a").first().alias("c"))
    ),
    "sort above": lambda df: df.group_by("k").agg(col("i").sum().alias("a")).sort("a"),
}


@pytest.mark.parametrize("budget", ["50KB", "400KB", "4MB", "1GB"])
@pytest.mark.parametrize("query", QUERIES)
def test_same_groups_in_the_same_order(
    frame, path, query, budget, tmp_path, monkeypatch
):
    monkeypatch.setattr(groupby_stream, "_MIN_STREAM_ROWS", 1_000)
    monkeypatch.setattr(groupby_stream, "_RUN_ROWS", 500)
    expected = QUERIES[query](frame.lazy()).collect(memory_budget="6GB")
    out = tmp_path / "out.parquet"
    for sink in (True, False):
        memory = MemoryBudget(parse_size(budget))
        if sink:
            QUERIES[query](scan(path)).sink_parquet(out, memory_budget=memory)
            got = pd.read_parquet(out)
        else:
            got = QUERIES[query](scan(path)).collect(memory_budget=memory)
        assert memory.used == 0
        tm.assert_frame_equal(
            got.reset_index(drop=True),
            expected.reset_index(drop=True),
            check_dtype=len(expected) > 0,
        )


def test_no_split_in_key_order(frame, path, tmp_path, monkeypatch):
    split, ordered, sizes = [], [], []
    part_results = groupby_stream._Streamed._part_results
    init = InputOrder.__init__
    shape = groupby_stream._Streamed._shape
    monkeypatch.setattr(
        groupby_stream._Streamed,
        "_part_results",
        lambda *a: split.append(True) or part_results(*a),
    )
    monkeypatch.setattr(
        InputOrder, "__init__", lambda *a: ordered.append(True) or init(*a)
    )
    monkeypatch.setattr(
        groupby_stream._Streamed,
        "_shape",
        lambda self, piece, ctx: (
            sizes.append(len(piece["k"])) or shape(self, piece, ctx)
        ),
    )
    monkeypatch.setattr(groupby_stream, "_MIN_STREAM_ROWS", 1_000)
    monkeypatch.setattr(groupby_stream, "_RUN_ROWS", 500)
    QUERIES["sums"](scan(path)).sink_parquet(
        tmp_path / "out.parquet", memory_budget="60KB"
    )
    in_order = frame.attrs["order"] == "sorted"
    assert split == ordered == ([] if in_order else [True])
    # handed on in pieces, not as one table
    assert len(sizes) > 3
    assert max(sizes) < N // 8


@pytest.mark.parametrize("func", ["first", "last"])
def test_first_of_the_rows_kept(func):
    # the row that a sorted key's run starts with was given for "first",
    # also when a filter had left it out
    frame = pd.DataFrame(
        {"k": [0, 0, 1, 1, 2, 2], "y": [9, 1, 1, 1, 9, 9], "i": range(6)}
    )
    got = (
        frame.lazy()
        .filter(col("y") < 5)
        .group_by("k")
        .agg(getattr(col("i"), func)().alias("a"), col("i").sum().alias("s"))
        .collect()
    )
    expected = pd.DataFrame(
        {"k": [0, 1], "a": [1, 2] if func == "first" else [1, 3], "s": [1, 5]}
    )
    tm.assert_frame_equal(got, expected)
