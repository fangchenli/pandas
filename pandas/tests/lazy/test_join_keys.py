"""Joins on keys that are not one or two NumPy integers: the numbers given to
them (pandas/lazy/backends/join_keys.py), and joins on nullable integers and on
three keys in memory, in chains and batch by batch, against eager pandas."""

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
from pandas.lazy.physical.join import (
    side as join_side,
    stream as join_stream,
)

pa = pytest.importorskip("pyarrow")

from pandas.lazy.backends.join_keys import (
    JoinKeys,
    int_values,
    paired_keys,
    ranked_keys,
)

HOWS = ["inner", "left", "right", "outer", "semi", "anti"]
I64 = np.iinfo(np.int64)


def matches(left, right):
    """Which rows of two tables of keys match, by Python's own rules."""
    left, right = (
        list(zip(*(c.to_pylist() for c in t), strict=True)) for t in (left, right)
    )
    return np.array([[a == b for b in right] for a in left])


def chunked(values, typ=pa.int64()):
    half = len(values) // 2
    return pa.chunked_array(
        [pa.array(values[:half], typ), pa.array(values[half:], typ)], typ
    )


class TestJoinKeys:
    @pytest.mark.parametrize("swap", [False, True])
    @pytest.mark.parametrize(
        "left, right",
        [
            # the number a missing value gets, next to the others, is a value
            # of the other side
            ([1, None, 4, 5, 6], [3, None, 1, 4]),
            ([1, 2, 4, 5, None], [3, 1, 4]),
            ([None, None], [0, 1, None]),
            ([I64.max, None, 5, I64.max - 1], [I64.max - 1, None, 7]),
            ([I64.min, None, I64.max, 0, 1, 2], [I64.min, I64.max, None, 1]),
        ],
    )
    def test_missing_integers(self, left, right, swap):
        if swap:
            left, right = right, left
        left, right = chunked(left), chunked(right)
        a, b = paired_keys([left], [right])
        expected = matches([left], [right])
        assert ((a[:, None] == b) == expected).all()
        held = JoinKeys([right])
        assert ((held.numbered([left])[0][:, None] == held.cols[0]) == expected).all()

    @pytest.mark.parametrize("step", [1, 10**6, 10**17])
    def test_three_keys(self, step):
        # with steps of 10**17 no two of the keys fit one number
        rng = np.random.default_rng(1)

        def table(n):
            ints = rng.integers(-3, 3, n) * step
            nulls = [None if v == 0 else v * step for v in rng.integers(0, 4, n)]
            texts = [None if v == 0 else f"t{v}" for v in rng.integers(0, 4, n)]
            return [pa.array(ints), chunked(nulls), pa.array(texts)]

        left, right = table(300), table(200)
        numpy = [arr.to_numpy() for arr in (left[0], right[0])]
        expected = matches(left, right)
        assert expected.any()
        left[0], right[0] = numpy
        a, b = paired_keys(left, right)
        assert ((a[:, None] == b) == expected).all()
        held = JoinKeys(right)
        [found] = held.numbered(left)
        assert ((found[:, None] == held.cols[0]) == expected).all()

    def test_types_of_two_widths(self):
        left, right = pa.array([1, None, 300], pa.int32()), pa.array([1, 44], pa.int8())
        a, b = paired_keys([left], [right])
        assert a.tolist().index(b[0]) == 0
        assert (a[:, None] == b).sum() == 1

    def test_other_kinds(self):
        ints, text = np.arange(3), pa.array(["a", "b", "c"])
        assert paired_keys([ints], [text]) is None
        assert paired_keys([ints.astype("uint64")], [ints]) is None
        assert paired_keys([pa.array(ints, pa.uint64())], [ints]) is None
        assert JoinKeys.of([ints * 0.5]) is None
        assert JoinKeys.of([ints]).numbered([text]) is None
        assert JoinKeys.of([text]).numbered([ints]) is None

    def test_values_as_they_are(self):
        # no copy where none is needed
        arr = pa.array(np.arange(10))[3:]
        values = int_values(arr, 0)
        assert values.tolist() == list(range(3, 10))
        assert values.__array_interface__["data"][0] == arr.buffers()[1].address + 24

    def test_ranked(self):
        left, right = pa.array([5, None, -1]), np.array([7, 5])
        a, b = ranked_keys(left, right)
        assert a.tolist() == [5, 8, -1]
        assert b.tolist() == [7, 5]
        assert ranked_keys(left, np.array([I64.max])) is None


N = 60_000


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    rng = np.random.default_rng(5)
    key = rng.integers(0, 5_000, N)
    left = pd.DataFrame(
        {
            "k": pd.array(key, dtype="Int64"),
            "a": key % 100,
            "b": pd.array(key // 100, dtype="Int32"),
            "c": pd.array([f"c{i}" for i in rng.integers(0, 3, N)], dtype="str"),
            "v": rng.integers(0, 100, N).astype("float64"),
            "g": rng.integers(0, 7, N),
        }
    )
    left.loc[::97, "k"] = pd.NA
    left.loc[::89, "b"] = pd.NA
    keys = rng.permutation(6_000)[:3_000]
    right = pd.DataFrame(
        {
            "k": pd.array(keys, dtype="Int64"),
            "a": keys % 100,
            "b": pd.array(keys // 100, dtype="Int32"),
            "c": pd.array([f"c{i % 3}" for i in range(3_000)], dtype="str"),
            "n": np.arange(3_000),
            "w": pd.array([f"w{i % 40}" for i in range(3_000)], dtype="str"),
        }
    )
    missing = right.iloc[:1].assign(k=pd.array([pd.NA], "Int64"), n=-1, w="none")
    missing["b"] = pd.array([pd.NA], "Int32")
    frames = {
        "left": left,
        "right": right,
        "many": pd.concat([right, right.iloc[::-3]], ignore_index=True),
        "missing": pd.concat([right, missing], ignore_index=True),
        "narrow": right.astype({"k": "Int32"}),
        "plain": right.astype({"k": "int64"}),
    }
    folder = tmp_path_factory.mktemp("keys")
    paths = {}
    for name, frame in frames.items():
        paths[name] = str(folder / f"{name}.parquet")
        frame.to_parquet(paths[name], index=False, row_group_size=5_000)
    return frames, paths


ON = {
    "nullable": (["k"], ["k", "n", "w"]),
    "nullable and integer": (["k", "a"], ["k", "a", "n", "w"]),
    "three": (["a", "b", "c"], ["a", "b", "c", "n", "w"]),
}


def eager_join(left, right, how, on):
    if how not in ("semi", "anti"):
        return left.merge(right, how=how, on=on)
    right = right[on].drop_duplicates()
    rows = left.assign(row=np.arange(len(left))).merge(right, on=on)
    hit = np.isin(np.arange(len(left)), rows["row"])
    return left[hit if how == "semi" else ~hit].reset_index(drop=True)


def collected(lazy, budget=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MemoryBudgetWarning)
        return lazy.collect(memory_budget=budget)


@pytest.fixture
def no_merge(monkeypatch):
    def merge(*args, **kwargs):
        raise AssertionError("pd.merge")

    monkeypatch.setattr(pd, "merge", merge)


class TestInMemory:
    @pytest.mark.parametrize("how", HOWS)
    @pytest.mark.parametrize("keys", list(ON))
    @pytest.mark.parametrize("right", ["many", "missing"])
    def test_as_eager(self, tables, no_merge, how, keys, right):
        on, cols = ON[keys]
        left, other = tables[0]["left"], tables[0][right][cols]
        left = left[[*on, "v", "g"]]
        got = collected(left.lazy().join(other.lazy(), on=on, how=how))
        # (integers that may be missing are floats here, missing or not)
        tm.assert_frame_equal(
            got, eager_join(left, other, how, on), check_dtype=how in ("semi", "anti")
        )
        assert [str(got[k].dtype) for k in on] == [str(left[k].dtype) for k in on]

    @pytest.mark.parametrize("how", HOWS)
    @pytest.mark.parametrize("right", ["narrow", "plain"])
    @pytest.mark.parametrize("swap", [False, True])
    def test_types_of_the_two_sides(self, tables, no_merge, how, right, swap):
        left = tables[0]["left"][["k", "v"]]
        other = tables[0][right][["k", "n"]]
        if swap:
            left, other = other, left
        other = other.rename(columns={"k": "q"})
        got = left.lazy().join(other.lazy(), left_on="k", right_on="q", how=how)
        asked = left.rename(columns={"k": "q"})
        if how in ("semi", "anti"):
            expected = eager_join(
                asked.astype({"q": "Int64"}), other.astype({"q": "Int64"}), how, ["q"]
            )
            expected = expected.astype({"q": left["k"].dtype})
            expected = expected.rename(columns={"q": "k"})
        else:
            expected = left.merge(other, left_on="k", right_on="q", how=how)
        tm.assert_frame_equal(collected(got), expected, check_dtype=False)

    @pytest.mark.parametrize("how", ["inner", "left", "outer"])
    @pytest.mark.parametrize("dtype", ["Int64", "Int32"])
    def test_integers_and_floats(self, how, dtype):
        # neither type holds every value of the other
        big = 2**53 + 1 if dtype == "Int64" else 7
        left = pd.DataFrame({"k": pd.array([1, big, None], dtype=dtype), "x": range(3)})
        right = pd.DataFrame({"q": [1.0, 3e10, np.nan], "y": range(3)})
        on = {"left_on": "k", "right_on": "q"}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            got = collected(left.lazy().join(right.lazy(), how=how, **on))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # (floats no integer is)
            expected = left.merge(right, how=how, **on)
        tm.assert_frame_equal(got, expected, check_dtype=False)
        assert got["k"].dtype == dtype

    def test_wide_keys(self, no_merge):
        # identifiers of 64 bits: three of them, or two, fit no one number
        rng = np.random.default_rng(2)
        ids = rng.integers(I64.min, I64.max, (3, 50))
        rows = rng.integers(0, 50, (3, 4_000))
        left = pd.DataFrame({c: ids[i][rows[i] % 20] for i, c in enumerate("abc")})
        right = left.iloc[::7].drop_duplicates().assign(n=1.5).reset_index(drop=True)
        for on in (["a", "b"], ["a", "b", "c"]):
            other = right[[*on, "n"]].drop_duplicates(on)
            for how in ("inner", "left", "outer"):
                got = collected(left.lazy().join(other.lazy(), on=on, how=how))
                expected = left.merge(other, on=on, how=how)
                tm.assert_frame_equal(got, expected, check_dtype=False)


class TestStreamed:
    @pytest.fixture
    def batches(self, monkeypatch):
        """How the joins took their tables."""
        seen = []
        for name in ("_joined", "_through_left", "_part_by_part", "_marked"):
            orig = getattr(join_side, name)

            def record(*args, name=name, orig=orig):
                seen.append(name)
                return orig(*args)

            monkeypatch.setattr(join_side, name, record)
        orig_chain = join_stream.chain_batches

        def chain_batches(*args):
            for batch in orig_chain(*args):
                seen.append("chain")
                yield batch

        monkeypatch.setattr(join_stream, "chain_batches", chain_batches)
        return seen

    @pytest.mark.parametrize("how", ["inner", "left", "semi", "anti"])
    @pytest.mark.parametrize("keys", list(ON))
    def test_rows_in_order(self, tables, batches, no_merge, how, keys):
        frames, paths = tables
        on, cols = ON[keys]
        lazy = scan(paths["left"]).select(*on, "v")
        lazy = lazy.join(scan(paths["missing"]).select(*cols), on=on, how=how)
        expected = eager_join(
            frames["left"][[*on, "v"]], frames["missing"][cols], how, on
        )
        got = collected(lazy, "200KB")
        tm.assert_frame_equal(got, expected, check_dtype=False)
        assert batches

    @pytest.mark.parametrize("how", HOWS)
    @pytest.mark.parametrize("keys", list(ON))
    @pytest.mark.parametrize("names", [("left", "many"), ("missing", "left")])
    @pytest.mark.parametrize("budget", ["40KB", "1MB"])
    def test_below_a_group_by(
        self, tables, batches, no_merge, how, keys, names, budget
    ):
        frames, paths = tables
        on, _ = ON[keys]
        cols = {"left": [*on, "v"], "many": [*on, "n"], "missing": [*on, "n"]}
        value = "n" if names[0] == "missing" else "v"
        left, right = (scan(paths[n]).select(*cols[n]) for n in names)
        total = [col(value).sum().alias("s"), col(value).count().alias("n")]
        got = left.join(right, on=on, how=how).group_by(on[0]).agg(*total)
        expected = eager_join(*(frames[n][cols[n]] for n in names), how, on)
        grouped = expected.groupby(on[0], as_index=False)
        expected = grouped.agg(s=(value, "sum"), n=(value, "count"))
        tm.assert_frame_equal(
            collected(got.sort(on[0]), budget), expected, check_dtype=False
        )
        assert batches

    def test_marked_keys(self, tables, batches):
        # the keys of a table that is not held, some of them missing
        frames, paths = tables
        for how in ("semi", "anti"):
            lazy = scan(paths["missing"]).join(
                scan(paths["left"]).select("k"), on="k", how=how
            )
            expected = eager_join(frames["missing"], frames["left"], how, ["k"])
            tm.assert_frame_equal(collected(lazy, "300KB"), expected)
        assert batches.count("_marked") == 2

    @pytest.mark.parametrize("budget", [None, "60KB", "1MB"])
    def test_chain(self, tables, no_merge, budget):
        frames, paths = tables

        def query(a, b, c):
            joined = a.join(b.select("k", "n"), on="k", how="inner")
            joined = joined.join(
                c.select("a", "b", "c", "w"), on=["a", "b", "c"], how="inner"
            )
            total = col("n").sum().alias("n"), col("v").sum().alias("v")
            return joined.group_by("w").agg(*total).sort("w")

        names = ["left", "many", "missing"]
        got = collected(query(*(scan(paths[n]) for n in names)), budget)
        left, many, missing = (frames[n] for n in names)
        joined = left.merge(many[["k", "n"]], on="k").merge(
            missing[["a", "b", "c", "w"]], on=["a", "b", "c"]
        )
        expected = joined.groupby("w", as_index=False)[["n", "v"]].sum()
        tm.assert_frame_equal(got, expected)

    def test_keys_numbered_once(self, tables, monkeypatch):
        made = []
        orig = JoinKeys.__init__

        def init(self, keys, *args, **kwargs):
            made.append(len(keys))
            orig(self, keys, *args, **kwargs)

        monkeypatch.setattr(JoinKeys, "__init__", init)
        _, paths = tables
        lazy = scan(paths["left"]).join(
            scan(paths["right"]).drop("k"), on=["a", "b", "c"], how="inner"
        )
        collected(lazy.group_by("w").agg(col("v").sum().alias("v")), "1MB")
        assert made == [3]


# a missing value, two others, and the type
KEY_TYPES = {
    "float64": [None, 1.5, 2.5],
    "Int64": [None, 1, 2],
    "Float64": [None, 1.5, 2.5],
    "boolean": [None, True, False],
    "str": [None, "a", "b"],
    "string[python]": [None, "a", "b"],
    "object": [None, "a", "b"],
    "category": [None, "a", "b"],
    "datetime64[us]": [None, "2020-01-01", "2020-01-02"],
    "datetime64[us, UTC]": [None, "2020-01-01", "2020-01-02"],
    "timedelta64[us]": [None, 1, 2],
    "int64[pyarrow]": [None, 1, 2],
    "double[pyarrow]": [None, 1.5, 2.5],
    "string[pyarrow]": [None, "a", "b"],
    "timestamp[us][pyarrow]": [None, "2020-01-01", "2020-01-02"],
    "bool[pyarrow]": [None, True, False],
}


class TestMissingKeys:
    """A missing key matches a missing key, in every join and for every type."""

    @pytest.mark.parametrize("dtype", list(KEY_TYPES))
    @pytest.mark.parametrize("other_missing", [True, False])
    @pytest.mark.parametrize("n_keys", [1, 2])
    @pytest.mark.parametrize("route", ["memory", "files", "reference"])
    def test_semi_and_anti(self, dtype, other_missing, n_keys, route, tmp_path):
        nothing, a, b = KEY_TYPES[dtype]
        left = pd.DataFrame({"k": pd.Series([a, nothing, b, nothing], dtype=dtype)})
        left["j"] = [1, 1, 1, 2]
        left["row"] = range(4)
        right = pd.DataFrame({"k": pd.Series([a, nothing], dtype=dtype), "j": 1})
        if not other_missing:
            right = right[:1]
        hit = [0]
        if other_missing:
            hit = [0, 1] if n_keys == 2 else [0, 1, 3]
        lazy = left.lazy(), right.lazy()
        kwargs = {}
        if route == "files":
            for name, frame in (("left", left), ("right", right)):
                frame.to_parquet(tmp_path / f"{name}.parquet", index=False)
            lazy = [scan(tmp_path / f"{name}.parquet") for name in ("left", "right")]
            kwargs = {"memory_budget": 2_000}
        elif route == "reference":
            kwargs = {"use_physical_planner": False}
        on = ["k", "j"][:n_keys]
        for how, rows in (
            ("semi", hit),
            ("anti", [i for i in range(4) if i not in hit]),
        ):
            got = lazy[0].join(lazy[1], on=on, how=how).collect(**kwargs)
            assert got["row"].tolist() == rows
        inner = lazy[0].join(lazy[1], on=on, how="inner").collect(**kwargs)
        assert sorted(inner["row"]) == hit


_CATEGORICALS = {
    "a to c": lambda: pd.Categorical(["a", "b", "c", "b"]),
    "b to d": lambda: pd.Categorical(["d", "b", "c", None], categories=list("dcb")),
    "none": lambda: pd.Categorical([None] * 4),
    "all missing": lambda: pd.Categorical([None] * 4, categories=["b"]),
    "text": lambda: pd.array(["b", "c", "e", None], dtype="str"),
}


@pytest.mark.parametrize("how", ["inner", "left", "right", "outer", "semi", "anti"])
@pytest.mark.parametrize("left", _CATEGORICALS)
@pytest.mark.parametrize("right", _CATEGORICALS)
@pytest.mark.parametrize("empty", ["", "left", "right"])
def test_categories_that_differ(left, right, how, empty):
    # the text of a row of the right side alone was lost
    a = pd.DataFrame({"k": _CATEGORICALS[left](), "x": range(4)})
    b = pd.DataFrame({"k": _CATEGORICALS[right](), "y": range(4)})
    a, b = a[: 0 if empty == "left" else 4], b[: 0 if empty == "right" else 4]
    query = a.lazy().join(b.lazy(), on="k", how=how)
    result = query.collect()
    expected = query.collect(optimize=False, use_physical_planner=False)
    by = [c for c in ("x", "y") if c in result]

    def rows(frame):
        frame = frame.sort_values(by, ignore_index=True).astype(object)
        return frame.where(frame.notna(), None)

    tm.assert_frame_equal(rows(result), rows(expected), check_dtype=False)
    if left == "a to c" and right in ("b to d", "text") and how not in ("semi", "anti"):
        assert result["k"].dtype == "str"


@pytest.mark.parametrize("how", ["inner", "left", "right", "outer"])
def test_categories_of_numbers_that_differ(how):
    a = pd.DataFrame({"k": pd.Categorical([1, 2, 3]), "x": 1})
    b = pd.DataFrame({"k": pd.Categorical([2, 3, 4]), "y": 1})
    result = a.lazy().join(b.lazy(), on="k", how=how).collect()
    keys = {"inner": [2, 3], "left": [1, 2, 3], "right": [2, 3, 4]}
    assert result["k"].dtype == np.float64
    assert result["k"].tolist() == keys.get(how, [1, 2, 3, 4])


@pytest.mark.parametrize("how, kept", [("semi", [2]), ("anti", [1, 3])])
def test_whole_numbers_among_fractions_in_arrow(how, kept):
    a = pd.DataFrame({"k": pd.array([1, 2, 3], "int64[pyarrow]")})
    b = pd.DataFrame({"k": pd.array([2, 2.5, None], "double[pyarrow]")})
    assert a.lazy().join(b.lazy(), on="k", how=how).collect()["k"].tolist() == kept
