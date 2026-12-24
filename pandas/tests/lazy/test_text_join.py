"""Joins on text keys: the numbers given to the texts
(pandas/lazy/backends/arrow/text_keys.py), and joins through them in memory,
in chains and batch by batch, against eager pandas."""

import warnings

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    scan,
)
from pandas.lazy.backends.budget import MemoryBudgetWarning
from pandas.lazy.engine.morsel import jointree
from pandas.lazy.physical import (
    join_side,
    join_stream,
)
from pandas.lazy.physical.join_split import split_runs

pa = pytest.importorskip("pyarrow")

from pandas.lazy.backends.arrow import text_keys

# Integers of a side that may have no match come as floats here even when
# every row has one, not in eager pandas: those joins compare values alone.
HOWS = ["inner", "left", "right", "outer", "semi", "anti"]


def texts(rng, n, distinct, longest=30):
    """Texts of every length, some empty, some only told apart by one byte."""
    pool = ["", "a", "b", "é", "aaaaaaaa", "aaaaaaab", "baaaaaaa"]
    while len(pool) < distinct:
        size = int(rng.integers(1, longest))
        pool.append("".join(map(chr, rng.integers(97, 123, size))))
    return np.array(pool, dtype=object)[rng.integers(0, len(pool), n)]


class TestTextKeys:
    @pytest.mark.parametrize("own", [pa.string(), pa.large_string()])
    @pytest.mark.parametrize("other", [pa.string(), pa.large_string()])
    @pytest.mark.parametrize("distinct", [7, 5_000])
    def test_equal_where_the_texts_are(self, own, other, distinct):
        rng = np.random.default_rng(1)
        values = texts(rng, 20_000, distinct)
        asked = np.append(texts(rng, 9_000, 2 * distinct), values[:9_000])
        keys = text_keys.TextKeys(pa.array(values, own))
        # each number is the row of the same text
        assert (values[keys.codes] == values).all()
        assert len(np.unique(keys.codes)) == len(set(values))
        found = keys.find(pa.array(asked, other))
        there = np.isin(asked.astype(str), values.astype(str))
        assert ((found >= 0) == there).all()
        assert (values[found[there]] == asked[there]).all()

    def test_texts_that_do_not_repeat_are_numbered_in_order(self):
        keys = text_keys.TextKeys(pa.array([f"k{i}" for i in range(10_000)]))
        assert (keys.codes == np.arange(10_000)).all()

    @pytest.mark.parametrize("match", [True, False])
    def test_chunks_slices_and_missing_values(self, match):
        values = ["x", None, "yy", "", None, "x", "zz"] * 11
        whole = pa.array(values)
        chunked = pa.chunked_array(
            [whole.slice(0, 9), whole.slice(9, 0), whole.slice(9, 40), whole.slice(49)]
        )
        keys = text_keys.TextKeys(chunked, match)
        found = keys.find(pa.chunked_array([whole.slice(3, 30), whole.slice(33)]))
        same = keys.codes[3:]
        missing = np.array([v is None for v in values])[3:]
        assert (found[~missing] == same[~missing]).all()
        assert (found[~missing] >= 0).all()
        if match:
            assert (found[missing] == same[missing]).all()
        else:
            assert not set(found[missing]) & set(keys.codes)

    def test_a_missing_value_that_the_table_does_not_have(self):
        keys = text_keys.TextKeys(pa.array(["", "a"]))
        assert keys.find(pa.array([None, "", "a", "b"])).tolist() == [-1, 0, 1, -1]

    @pytest.mark.parametrize("n", [0, 1])
    def test_hardly_any_rows(self, n):
        keys = text_keys.TextKeys(pa.array(["a"] * n, pa.string()))
        assert keys.find(pa.array(["a", "b"])).tolist() == [n - 1, -1]
        assert len(keys.find(pa.array([], pa.string()))) == 0

    def test_buffers_are_checked(self):
        from pandas._libs.lazy_text_join import (
            TextColumn,
            TextTable,
        )

        data = np.zeros(4, dtype=np.uint8)
        with pytest.raises(ValueError, match="outside the data"):
            TextColumn(np.array([0, 5]), data)
        with pytest.raises(ValueError, match="int32 or int64"):
            TextColumn(np.array([0, 1], dtype=np.int16), data)
        with pytest.raises(ValueError, match="validity bits"):
            TextColumn(np.arange(5), data, np.zeros(1, dtype=np.uint8), 6)
        column = TextColumn(np.arange(5), data)
        with pytest.raises(ValueError, match="more slots than rows"):
            TextTable(column, np.zeros(4, dtype=np.uint64), -2, -1)
        table = TextTable(column, np.zeros(8, dtype=np.uint64), -2, -1)
        with pytest.raises(ValueError, match="rows outside"):
            table.insert(0, 5, np.zeros(9, dtype=np.int64))
        with pytest.raises(ValueError, match="rows outside"):
            table.find(column, 0, 4, np.zeros(3, dtype=np.int64))


def eager_join(left, right, how, **keys):
    if how not in ("semi", "anti"):
        return left.merge(right, how=how, **keys)
    right_keys = keys.get("right_on") or keys["on"]
    # (a missing key matches nothing here)
    right = right[right_keys].dropna().drop_duplicates()
    rows = left.assign(row=np.arange(len(left))).merge(right, how="inner", **keys)
    hit = np.isin(np.arange(len(left)), rows["row"])
    return left[hit if how == "semi" else ~hit].reset_index(drop=True)


N = 60_000


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    rng = np.random.default_rng(3)
    names = np.array([f"key#{i:07d}" for i in rng.permutation(5_000)], dtype=object)
    left = pd.DataFrame(
        {
            "k": pd.array(names[rng.integers(0, 5_000, N)], dtype="str"),
            "p": pd.array([f"p{i}" for i in rng.integers(0, 60, N)], dtype="str"),
            "j": rng.integers(0, 4, N),
            "v": rng.integers(0, 100, N).astype("float64"),
            "g": rng.integers(0, 7, N),
        }
    )
    left.loc[::97, "k"] = None
    right = pd.DataFrame(
        {
            "k": pd.array(names[:3_000], dtype="str"),
            "n": np.arange(3_000),
            "w": pd.array([f"w{i % 40}" for i in range(3_000)], dtype="str"),
        }
    )
    frames = {
        "left": left,
        "right": right,
        "many": pd.concat([right, right.iloc[::-3]], ignore_index=True),
        "missing": pd.concat(
            [right, pd.DataFrame({"k": [None], "n": [-1], "w": ["none"]})],
            ignore_index=True,
        ).astype(right.dtypes.to_dict()),
        "two": pd.DataFrame(
            {
                "a": pd.array(np.repeat(names[:3_000], 2), dtype="str"),
                "b": np.tile([1, 3], 3_000),
                "n": np.arange(6_000),
            }
        ),
        "part": pd.DataFrame(
            {
                "p": pd.array([f"p{i}" for i in range(50)], dtype="str"),
                "size": np.arange(50) % 5,
            }
        ),
    }
    folder = tmp_path_factory.mktemp("texts")
    paths = {}
    for name, frame in frames.items():
        paths[name] = str(folder / f"{name}.parquet")
        frame.to_parquet(paths[name], index=False, row_group_size=5_000)
    return frames, paths


def collected(lazy, budget=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MemoryBudgetWarning)
        return lazy.collect(memory_budget=budget)


class TestInMemory:
    def test_outer_join_in_the_texts_order(self):
        # texts, then the missing ones; within one text the left rows' order
        left = pd.DataFrame({"k": ["b", None, "é", "", "b", "ab"], "x": range(6)})
        right = pd.DataFrame({"k": ["c", "b", None, "b", "a"], "y": range(5)})
        got = left.lazy().join(right.lazy(), on="k", how="outer").collect()
        tm.assert_frame_equal(got, left.merge(right, on="k", how="outer"))
        assert got["k"].tolist()[:3] == ["", "a", "ab"]
        assert got["k"].isna().tolist() == [False] * 9 + [True]

    @pytest.mark.parametrize("how", HOWS)
    @pytest.mark.parametrize("right", ["right", "many", "missing"])
    def test_as_eager(self, tables, how, right):
        left, other = tables[0]["left"], tables[0][right]
        got = left.lazy().join(other.lazy(), on="k", how=how).collect()
        tm.assert_frame_equal(
            got,
            eager_join(left, other, how, on=["k"]),
            check_dtype=how not in ("right", "outer"),
        )

    @pytest.mark.parametrize("how", HOWS)
    def test_large_table_on_the_right(self, tables, how):
        small, large = tables[0]["many"], tables[0]["left"]
        got = small.lazy().join(large.lazy(), on="k", how=how).collect()
        # (a left join's integers are floats here with or without a match)
        expected = eager_join(small, large, how, on=["k"])
        tm.assert_frame_equal(got, expected, check_dtype=False)

    @pytest.mark.parametrize("how", HOWS)
    def test_text_and_integer_key(self, tables, how):
        left, two = tables[0]["left"], tables[0]["two"]
        keys = {"left_on": ["k", "j"], "right_on": ["a", "b"]}
        got = left.lazy().join(two.lazy(), how=how, **keys).collect()
        tm.assert_frame_equal(got, eager_join(left, two, how, **keys))

    @pytest.mark.parametrize("how", HOWS)
    def test_two_text_keys(self, tables, how):
        left = tables[0]["left"]
        other = left.iloc[::7].drop_duplicates(["k", "p"])[["p", "k", "g"]]
        other = other.reset_index(drop=True)
        got = left.lazy().join(other.lazy(), on=["k", "p"], how=how).collect()
        tm.assert_frame_equal(
            got,
            eager_join(left, other, how, on=["k", "p"]),
            check_dtype=how not in ("right", "outer"),
        )

    @pytest.mark.parametrize("how", HOWS)
    def test_text_of_two_widths(self, tables, how):
        left, other = tables[0]["left"], tables[0]["right"].rename(columns={"k": "q"})
        left = left.astype({"k": pd.ArrowDtype(pa.string())})
        other = other.astype({"q": pd.ArrowDtype(pa.large_string())})
        keys = {"left_on": ["k"], "right_on": ["q"]}
        got = left.lazy().join(other.lazy(), how=how, **keys).collect()
        # (eager gives such keys as object)
        expected = eager_join(left, other, how, **keys)
        tm.assert_frame_equal(got, expected, check_dtype=False)

    @pytest.mark.parametrize("how", HOWS)
    @pytest.mark.parametrize("sides", [(0, 9), (9, 0)])
    def test_empty_side(self, tables, how, sides):
        left = tables[0]["left"].head(sides[0])
        right = tables[0]["right"].head(sides[1])
        got = left.lazy().join(right.lazy(), on="k", how=how).collect()
        expected = eager_join(left, right, how, on=["k"])
        tm.assert_frame_equal(got, expected, check_dtype=False)


@pytest.fixture
def links(monkeypatch):
    """How many text keys each run of a join chain numbered."""
    seen = []
    orig = jointree._numbered_links

    def numbered(made, root, texts):
        seen.append(sum(text_keys.is_text(k) for link in made for k in link[1]))
        return orig(made, root, texts)

    monkeypatch.setattr(jointree, "_numbered_links", numbered)
    monkeypatch.setattr(jointree, "_MIN_ROWS", 1_000)
    return seen


def _three(t):
    joined = t["left"].join(t["many"], on="k").join(t["part"], on="p")
    totals = [col("v").sum().alias("v"), col("n").max().alias("n")]
    return joined.group_by("w").agg(*totals, col("size").sum().alias("s")).sort("w")


class TestChains:
    def test_in_memory(self, tables, links):
        frames = tables[0]
        got = _three({k: f.lazy() for k, f in frames.items()}).collect()
        joined = frames["left"].merge(frames["many"], on="k")
        joined = joined.merge(frames["part"], on="p")
        expected = joined.groupby("w", as_index=False).agg(
            v=("v", "sum"), n=("n", "max"), s=("size", "sum")
        )
        tm.assert_frame_equal(got, expected)
        assert links == [2]

    def test_order_seen(self, tables, links):
        frames = tables[0]
        t = {k: f.lazy() for k, f in frames.items()}
        few = t["part"].filter(col("size") == 2)
        got = t["left"].join(t["many"], on="k").join(few, on="p").collect()
        expected = frames["left"].merge(frames["many"], on="k")
        expected = expected.merge(frames["part"].query("size == 2"), on="p")
        tm.assert_frame_equal(got, expected)

    @pytest.mark.parametrize("budget", ["60KB", "300KB", "1MB"])
    def test_streamed(self, tables, links, budget, monkeypatch):
        batches = []
        orig = join_stream.chain_batches

        def chain_batches(*args):
            for part in orig(*args):
                batches.append(1)
                yield part

        monkeypatch.setattr(join_stream, "chain_batches", chain_batches)
        frames, paths = tables
        expected = _three({k: f.lazy() for k, f in frames.items()}).collect()
        got = collected(_three({k: scan(p) for k, p in paths.items()}), budget)
        tm.assert_frame_equal(got, expected)
        assert len(batches) > 1

    def test_a_table_is_numbered_once(self, tables, links, monkeypatch):
        made = []
        orig = text_keys.TextKeys.__init__

        def init(self, arr, *args):
            made.append(len(arr))
            orig(self, arr, *args)

        monkeypatch.setattr(text_keys.TextKeys, "__init__", init)
        query = _three({k: scan(p) for k, p in tables[1].items()})
        query.collect(memory_budget="2MB")
        assert len(links) > 1
        assert sorted(made) == [50, 4_000]


class TestStreamed:
    @pytest.fixture
    def routes(self, monkeypatch):
        seen = []
        orig = join_side._through_left

        def through(*args):
            seen.append("through the left")
            return orig(*args)

        def runs(*args, **kwargs):
            n = 0
            for run in split_runs(*args, **kwargs):
                n += 1
                yield run
            seen.append("split" if n > 1 else "held")

        joined_to = join_side.HeldSide.joined_to

        def joined(self, left):
            assert self.keys is not None
            if "batches" not in seen:
                seen.append("batches")
            return joined_to(self, left)

        monkeypatch.setattr(join_side, "_through_left", through)
        monkeypatch.setattr(join_side, "split_runs", runs)
        monkeypatch.setattr(join_side.HeldSide, "joined_to", joined)
        return seen

    @pytest.mark.parametrize("how", ["left", "semi", "anti"])
    @pytest.mark.parametrize("right", ["many", "missing"])
    def test_left_table(self, tables, routes, how, right):
        frames, paths = tables
        lazy = scan(paths["left"]).join(scan(paths[right]), on="k", how=how)
        expected = eager_join(frames["left"], frames[right], how, on=["k"])
        tm.assert_frame_equal(collected(lazy, "300KB"), expected)
        assert routes == ["batches"]

    @pytest.mark.parametrize("how", ["left", "semi", "anti"])
    def test_text_and_integer_key(self, tables, routes, how):
        frames, paths = tables
        keys = {"left_on": ["k", "j"], "right_on": ["a", "b"]}
        lazy = scan(paths["left"]).join(scan(paths["two"]), how=how, **keys)
        expected = eager_join(frames["left"], frames["two"], how, **keys)
        tm.assert_frame_equal(collected(lazy, "300KB"), expected)
        assert routes == ["batches"]

    @pytest.mark.parametrize("how", ["left", "outer", "semi", "anti"])
    @pytest.mark.parametrize("small", ["many", "missing"])
    def test_large_right_table(self, tables, routes, how, small):
        frames, paths = tables
        lazy = scan(paths[small]).join(scan(paths["left"]), on="k", how=how)
        count = col("n").count().alias("n")
        got = collected(lazy.group_by("w").agg(count).sort("w"), "1MB")
        expected = eager_join(frames[small], frames["left"], how, on=["k"])
        expected = expected.groupby("w", as_index=False).agg(n=("n", "count"))
        tm.assert_frame_equal(got, expected)
        assert routes == ["through the left"]

    @pytest.mark.parametrize("how", ["left", "outer", "semi", "anti"])
    def test_both_large(self, tables, routes, how):
        frames, paths = tables
        lazy = scan(paths["left"]).join(scan(paths["missing"]), on="k", how=how)
        total = col("v").sum().alias("v")
        got = collected(lazy.group_by("g").agg(total).sort("g"), "40KB")
        expected = eager_join(frames["left"], frames["missing"], how, on=["k"])
        expected = expected.groupby("g", as_index=False).agg(v=("v", "sum"))
        # (an outer join's integers are floats, with or without a match)
        tm.assert_frame_equal(got, expected, check_dtype=how != "outer")
        assert "split" in routes

    @pytest.mark.parametrize("right", ["many", "missing"])
    def test_right_join_is_the_left_one_swapped(self, tables, routes, right):
        frames, paths = tables
        lazy = scan(paths[right]).join(scan(paths["left"]), on="k", how="right")
        expected = frames[right].merge(frames["left"], on="k", how="right")
        tm.assert_frame_equal(collected(lazy, "300KB"), expected)
        assert routes == ["batches"]
