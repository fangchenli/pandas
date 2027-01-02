"""
Group-bys over a file's batches with more groups than the budget holds
(pandas/lazy/physical/groupby/stream.py): split by a hash of the keys, or
cut into runs where the file is in the order of the first key.
"""

import gc

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pandas._libs.lazy_rows import (
    add_at_keys,
    halved,
    number_keys,
    read_pieces,
)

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
from pandas.lazy.physical import batching
from pandas.lazy.physical.by_parts import InputOrder
from pandas.lazy.physical.groupby import (
    dense as groupby_dense,
    stream as groupby_stream,
)
from pandas.lazy.physical.groupby.coded import part_aggregates
from pandas.lazy.physical.groupby.dense import DenseGroups
from pandas.lazy.physical.groupby.sorted_run import SortedRun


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


def test_raw_file_goes_with_its_owner(tmp_path):
    # (the rows of a query that ended early: no file left open or on disk)
    file = RawFile(tmp_path / "x")
    file.write([np.arange(9)])
    holder = [file]
    holder.append(holder)  # (found by the collector only)
    del file, holder
    with tm.assert_produces_warning(None):
        gc.collect()
    assert not (tmp_path / "x").exists()
    again = RawFile(tmp_path / "y")
    again.remove()
    again.remove()
    assert not (tmp_path / "y").exists()


def test_raw_file(tmp_path):
    file = RawFile(tmp_path / "x")
    a, b = np.arange(1_000), np.arange(7.0)
    assert file.write([memoryview(a), memoryview(b"")]) == 0
    at = file.write([b, a[::-1].copy()])
    assert at == a.nbytes
    got = file.read([at + 2 * 8, at], [5 * 8, 8]).view(np.float64)
    tm.assert_numpy_array_equal(got, np.append(b[2:], b[0]))
    whole = file.read([at + b.nbytes], [a.nbytes]).view(a.dtype)
    tm.assert_numpy_array_equal(whole, a[::-1])
    assert len(file.read([], [])) == len(file.read([3], [0])) == 0
    with pytest.raises(EOFError, match="too early"):
        file.read([at, at + b.nbytes + a.nbytes - 8], [8, 16])
    with pytest.raises(ValueError, match="size"):
        read_pieces(0, np.array([0]), np.array([4]), np.empty(3, np.uint8))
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
    monkeypatch.setattr(batching, "MIN_STREAM_ROWS", 1_000)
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
    monkeypatch.setattr(batching, "MIN_STREAM_ROWS", 1_000)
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


class TestAddAtKeys:
    # (kind of the kernel, aggregate, whether of floats, what places start with)
    KINDS = (
        (0, "sum", True, 0.0),
        (1, "sum", False, 0),
        (2, "size", False, 0),
        (3, "count", True, 0),
        (4, "min", True, np.nan),
        (5, "max", True, np.nan),
        (6, "min", False, np.iinfo(np.int64).max),
        (7, "max", False, np.iinfo(np.int64).min),
    )

    def test_sums_that_are_not_a_number(self):
        # the step for rows skips a missing value, the one for partial sums
        # (inf - inf) does not
        keys = np.array([0, 1, 0, 1, 2])
        values = np.array([1.5, np.nan, 2, 3, np.inf])
        rows, partials = np.zeros(3), np.zeros(3)
        add_at_keys(keys, 0, 0, 3, None, [(0, rows, values), (8, partials, values)])
        tm.assert_numpy_array_equal(rows, np.array([3.5, 3, np.inf]))
        tm.assert_numpy_array_equal(partials, np.array([3.5, np.nan, np.inf]))

    @pytest.mark.parametrize("n", [0, 1, 512, 5_000])
    @pytest.mark.parametrize("selected", [True, False])
    @pytest.mark.parametrize("low", [0, -300, 2**62])
    def test_as_pandas(self, n, selected, low):
        rng = np.random.default_rng(n)
        size = 200
        keys = rng.integers(3, size - 3, n) + low
        floats = np.where(rng.random(n) < 0.3, np.nan, rng.integers(-99, 99, n) / 4)
        whole = rng.integers(-(2**40), 2**40, n)
        chosen = rng.random(n) < 0.5 if selected else np.ones(n, dtype=bool)
        steps, expected = [], []
        frame = pd.DataFrame({"k": keys - low, "f": floats, "i": whole})[chosen]
        for kind, func, of_floats, start in self.KINDS:
            grouped = frame.groupby("k")["f" if of_floats else "i"].agg(func)
            dtype = float if of_floats and func != "count" else np.int64
            into = np.full(size, start, dtype=dtype)
            want = into.copy()
            want[grouped.index] = grouped.to_numpy()
            expected.append(want)
            values = None if func == "size" else floats if of_floats else whole
            steps.append((kind, into, values))
        selection = chosen.view(np.uint8) if selected else None
        for lo, hi in ((0, 77), (77, 78), (78, 78), (78, size)):
            add_at_keys(keys, low, lo, hi, selection, steps)
        for (_, got, _), want in zip(steps, expected, strict=True):
            tm.assert_numpy_array_equal(got, want)

    @pytest.mark.parametrize(
        "lo, hi, n_values, kind, match",
        [
            (0, 9, 3, 1, "past the last"),
            (-1, 4, 3, 1, "before the first"),
            (0, 4, 2, 1, "as many rows"),
            (0, 4, 3, 9, "no step"),
            (0, 4, 3, 2, "counted without values"),
        ],
    )
    def test_checks(self, lo, hi, n_values, kind, match):
        into = np.zeros(4, dtype=np.int64)
        steps = [(kind, into, np.arange(n_values))]
        with pytest.raises(ValueError, match=match):
            add_at_keys(np.arange(3), 0, lo, hi, None, steps)
        assert not into.any()

    def test_types(self):
        steps = [(0, np.zeros(4, dtype=np.int64), np.arange(3.0))]
        with pytest.raises(ValueError, match="mismatch"):
            add_at_keys(np.arange(3), 0, 0, 4, None, steps)


@pytest.mark.parametrize(
    "values, kept",
    [
        (np.arange(5_000), True),
        (np.array([2**31 - 1, -(2**31)]), True),
        (np.array([0, 2**31]), False),
        (np.append(np.zeros(5_000, dtype=np.int64), -(2**31) - 1), False),
        (np.array([0.25, np.nan, -np.inf, 2.0**100]), True),
        (np.array([0.5, 0.1]), False),
        (np.array([1e300]), False),
        (np.array([], dtype=np.int64), True),
    ],
)
def test_halved(values, kept):
    out = np.empty(len(values), np.float32 if values.dtype == float else np.int32)
    assert halved(values, out) is kept
    if kept:
        tm.assert_numpy_array_equal(out.astype(values.dtype), values)
    with pytest.raises(TypeError, match="do not mix"):
        halved(
            values, np.empty(len(values), np.int32 if out.dtype.kind == "f" else "f4")
        )


class TestDenseGroups:
    @pytest.fixture
    def added(self, monkeypatch):
        """The rows each table of places was given, and the ends of one."""
        added = []
        add = DenseGroups.add
        end = groupby_stream._Streamed._end_dense
        monkeypatch.setattr(
            DenseGroups,
            "add",
            lambda self, arrays, *a, **k: (
                added.append(len(arrays[self.key])) or add(self, arrays, *a, **k)
            ),
        )
        monkeypatch.setattr(
            groupby_stream._Streamed,
            "_end_dense",
            lambda self: (self.dense and added.append("end")) or end(self),
        )
        monkeypatch.setattr(batching, "MIN_STREAM_ROWS", 1_000)
        monkeypatch.setattr(groupby_dense, "_PIECE", 1_000)
        monkeypatch.setattr(groupby_dense, "_SHARED_ROWS", 500)
        return added

    @staticmethod
    def _query(df):
        return (
            df.filter(col("u") < 0.9)
            .group_by("k")
            .agg(
                col("f").sum().alias("a"),
                col("f").mean().alias("b"),
                col("f").count().alias("c"),
                col("f").min().alias("d"),
                col("i").max().alias("e"),
                col("small").min().alias("g"),
                col("i").mean().alias("h"),
            )
        )

    @pytest.mark.parametrize("budget", ["3MB", "1GB"])
    @pytest.mark.parametrize("dtype", ["int64", "int32", "uint8", "uint64"])
    @pytest.mark.parametrize("keys", ["even", "growing", "far off at the end"])
    def test_same_groups(self, budget, dtype, keys, added, tmp_path):
        rng = np.random.default_rng(11)
        few = dtype == "uint8"
        k = rng.integers(0, 200 if few else 4_000, N)
        if keys == "growing" and not few:
            k += np.arange(N) // 3_000 * 700
        if keys == "far off at the end" and not few:
            k[-1] = 2**31 - 1
        f = np.where(rng.random(N) < 0.1, np.nan, rng.integers(-99, 99, N) / 4)
        f[k == 7] = np.nan
        frame = pd.DataFrame(
            {
                "k": k.astype(dtype),
                "f": f,
                "i": rng.integers(-(2**40), 2**40, N),
                "small": rng.integers(-9, 9, N).astype("int16"),
                "u": rng.random(N),
            }
        )
        path, out = tmp_path / "in.parquet", tmp_path / "out.parquet"
        frame.to_parquet(path, row_group_size=N // 15)
        expected = self._query(frame.lazy()).collect(memory_budget="6GB")
        memory = MemoryBudget(parse_size(budget))
        added.clear()
        self._query(scan(path)).sink_parquet(out, memory_budget=memory)
        tm.assert_frame_equal(pd.read_parquet(out), expected)
        assert memory.used == 0
        if dtype in ("int64", "int32") and budget == "3MB":
            assert len(added) > 3
            assert ("end" in added) == (keys == "far off at the end")


def test_split_before_there_is_a_place_for_each_key(tmp_path):
    # The first batches' keys lie too far apart for a place each. Until enough
    # rows came, the rows were split by key and the partial tables given up.
    rng = np.random.default_rng(1)
    values = rng.integers(0, 60_000, 60_000) * 7
    frame = pd.DataFrame({"k": values, "v": np.arange(60_000)})
    path = tmp_path / "f.parquet"
    frame.to_parquet(path, index=False, row_group_size=2_000)
    query = scan(path).group_by("k").agg(col("v").count().alias("n"))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(batching, "MIN_STREAM_ROWS", 1_000)
        mp.setattr(groupby_dense, "_PLACES_PER_ROW", 1)
        result = query.collect(memory_budget=400_000)
    expected = frame.groupby("k", sort=False, as_index=False).agg(n=("v", "count"))
    tm.assert_frame_equal(result, expected)


@pytest.mark.parametrize("dtype_backend", [None, "pyarrow"])
@pytest.mark.parametrize(
    "kind", [pa.timestamp("us", "America/New_York"), pa.timestamp("ms"), pa.date32()]
)
def test_type_of_a_time_key(kind, dtype_backend, tmp_path):
    # Whole batches grouped at places gave zoned times without their zone, which
    # were other keys than those of the small batch.
    n = np.array([500, 20_000, 20_000])
    keys = [pa.array(np.arange(rows, dtype=np.int32) % 40) for rows in n]
    if not pa.types.is_date(kind):
        keys = [key.cast(pa.int64()) for key in keys]
    for i, key in enumerate(keys):
        table = pa.table({"k": key.cast(kind), "v": np.arange(len(key))})
        pq.write_table(table, tmp_path / f"{i}.parquet", row_group_size=20_000)
    options = {} if dtype_backend is None else {"dtype_backend": dtype_backend}
    source = scan(tmp_path / "*.parquet", **options)
    query = source.group_by("k").agg(col("v").count().alias("n"))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(batching, "MIN_STREAM_ROWS", 1_000)
        result = query.collect(memory_budget=400_000)
    expected = (
        source.collect().groupby("k", as_index=False, sort=False).agg(n=("v", "count"))
    )
    tm.assert_frame_equal(result, expected, check_dtype=dtype_backend is None)
    assert result["k"].dtype == expected["k"].dtype
