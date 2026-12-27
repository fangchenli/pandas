"""
Joins on keys that are floats, such as integers with missing values in NumPy storage.

The engine makes them integers (``join_keys.comparable``). Expected values come from
``pd.merge``.
"""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col
from pandas.lazy.backends import join_keys

pytest.importorskip("pyarrow")

HOWS = ["inner", "left", "right", "outer"]


def _whole(n, seed, gaps=True, high=60):
    """Whole numbers as floats, every tenth or so missing."""
    rng = np.random.default_rng(seed)
    values = rng.integers(-5, high, n).astype(np.float64)
    if gaps:
        values[rng.random(n) < 0.1] = np.nan
    return values


KEYS = {
    "whole": lambda n, seed: _whole(n, seed),
    "no gaps": lambda n, seed: _whole(n, seed, gaps=False),
    "float32": lambda n, seed: _whole(n, seed).astype(np.float32),
    "fractions": lambda n, seed: _whole(n, seed) / 4,
    "negative zero": lambda n, seed: np.where(
        np.arange(n) % 2, -0.0, _whole(n, seed, high=3)
    ),
    "infinite": lambda n, seed: np.where(
        np.arange(n) % 7 == 0, np.inf, _whole(n, seed)
    ),
    "arrow": lambda n, seed: pd.array(
        [None if v != v else v for v in _whole(n, seed)], dtype="double[pyarrow]"
    ),
    "all missing": lambda n, seed: np.full(n, np.nan),
    "int64": lambda n, seed: _whole(n, seed, gaps=False).astype(np.int64),
    "uint8": lambda n, seed: np.abs(_whole(n, seed, gaps=False)).astype(np.uint8),
    "Int64": lambda n, seed: pd.array(
        [None if v != v else int(v) for v in _whole(n, seed)], dtype="Int64"
    ),
}


def _rows(frame):
    """The rows as sorted tuples of numbers, None where one is missing."""
    columns = [
        [None if pd.isna(v) else float(v) for v in frame[name]] for name in frame
    ]
    return sorted(
        zip(*columns, strict=True),
        key=lambda row: [(v is None, v or 0.0) for v in row],
    )


def _frames(left, right, n_left=300, n_right=40):
    a = pd.DataFrame({"k": KEYS[left](n_left, 1), "x": np.arange(n_left)})
    b = pd.DataFrame({"j": KEYS[right](n_right, 2), "y": np.arange(n_right) * 10})
    return a, b


def _merged(a, b, how):
    """``pd.merge`` with both keys as nullable floats."""

    def plain(keys):
        return pd.array(
            [None if pd.isna(v) else float(v) for v in keys], dtype="Float64"
        )

    return a.assign(k=plain(a["k"])).merge(
        b.assign(j=plain(b["j"])), left_on="k", right_on="j", how=how
    )


# (integers with other floats still go to ``pd.merge``)
@pytest.mark.filterwarnings("ignore:You are merging on int and float:UserWarning")
@pytest.mark.parametrize("how", HOWS)
@pytest.mark.parametrize("right", KEYS)
@pytest.mark.parametrize("left", KEYS)
def test_join(left, right, how):
    a, b = _frames(left, right)
    got = a.lazy().join(b.lazy(), left_on="k", right_on="j", how=how)
    expected = _merged(a, b, how)
    result = got.collect()
    assert _rows(result[["x", "y"]]) == _rows(expected[["x", "y"]])
    for name in ("k", "j"):
        if name in result:
            pairs = [name, "x", "y"]
            assert _rows(result[pairs]) == _rows(expected[pairs])


@pytest.mark.parametrize("how", ["semi", "anti"])
@pytest.mark.parametrize("right", KEYS)
@pytest.mark.parametrize("left", KEYS)
def test_semi_and_anti_join(left, right, how):
    a, b = _frames(left, right)
    result = a.lazy().join(b.lazy(), left_on="k", right_on="j", how=how).collect()
    matched = a["x"].isin(_merged(a, b, "inner")["x"])
    expected = a["x"][matched if how == "semi" else ~matched]
    assert result["x"].tolist() == expected.tolist()


@pytest.mark.parametrize("how", [*HOWS, "semi", "anti"])
@pytest.mark.parametrize("empty", ["left", "right"])
def test_side_without_rows(empty, how):
    a, b = _frames("whole", "whole")
    a, b = (a.iloc[:0], b) if empty == "left" else (a, b.iloc[:0])
    result = a.lazy().join(b.lazy(), left_on="k", right_on="j", how=how).collect()
    if how == "semi":
        expected = 0
    elif how == "anti":
        expected = len(a)
    else:
        expected = len(a.merge(b, left_on="k", right_on="j", how=how))
    assert len(result) == expected


@pytest.mark.parametrize("how", HOWS)
@pytest.mark.parametrize("second", ["whole", "fractions", "int64", "Int64"])
def test_two_keys(second, how):
    a, b = _frames("whole", "whole", 400, 300)
    a["k2"] = pd.Series(KEYS[second](400, 3)).to_numpy(dtype=object)
    b["j2"] = pd.Series(KEYS[second](300, 4)).to_numpy(dtype=object)
    dtype = "Int64" if second == "Int64" else pd.Series(KEYS[second](1, 3)).dtype
    a["k2"], b["j2"] = a["k2"].astype(dtype), b["j2"].astype(dtype)
    on = {"left_on": ["k", "k2"], "right_on": ["j", "j2"]}
    result = a.lazy().join(b.lazy(), how=how, **on).collect()
    as_objects = [
        f.assign(**{c: f[c].astype("Float64") for c in keys})
        for f, keys in ((a, on["left_on"]), (b, on["right_on"]))
    ]
    expected = as_objects[0].merge(as_objects[1], how=how, **on)
    assert _rows(result[["x", "y"]]) == _rows(expected[["x", "y"]])


@pytest.mark.parametrize("how", HOWS)
def test_missing_key_beside_the_largest_integer(how):
    # no integer is left to stand for a missing value
    top = np.iinfo(np.int64).max
    a = pd.DataFrame({"k": [1.0, np.nan, 2.0], "x": [1, 2, 3]})
    b = pd.DataFrame({"j": [1, top, 3], "y": [10, 20, 30]})
    result = a.lazy().join(b.lazy(), left_on="k", right_on="j", how=how).collect()
    expected = _merged(a, b, how)
    assert _rows(result[["x", "y"]]) == _rows(expected[["x", "y"]])


def test_floats_beyond_exact_integers():
    values = np.array([2.0**53, 2.0**60, 1e19, -1e300, np.nan])
    a = pd.DataFrame({"k": values, "x": range(5)})
    result = a.lazy().join(a.lazy().rename({"x": "y"}), on="k").collect()
    assert result["x"].tolist() == result["y"].tolist() == [0, 1, 2, 3, 4]


def test_not_eager(monkeypatch):
    # with eager pandas a join of a few rows sorted all keys of the large table
    def fail(*args, **kwargs):
        raise AssertionError("joined by eager pandas")

    a, b = _frames("whole", "no gaps", 5000, 20)
    b = b.drop_duplicates("j")
    expected = _merged(a, b, "inner")
    monkeypatch.setattr(pd, "merge", fail)
    monkeypatch.setattr(pd.DataFrame, "merge", fail)
    result = b.lazy().join(a.lazy(), left_on="j", right_on="k").collect()
    assert _rows(result[["x", "y"]]) == _rows(expected[["x", "y"]])


def test_join_of_joins():
    rng = np.random.default_rng(5)
    n = 20_000
    fact = pd.DataFrame(
        {"a": _whole(n, 6), "b": _whole(n, 7, high=30), "v": rng.random(n)}
    )
    dim_a = pd.DataFrame({"ak": np.arange(-5, 60), "p": np.arange(65) % 9})
    dim_b = pd.DataFrame({"bk": np.arange(-5, 30), "q": np.arange(35) % 4})
    query = (
        fact.lazy()
        .join(dim_a.lazy(), left_on="a", right_on="ak")
        .join(dim_b.lazy().filter(col("q") == 1), left_on="b", right_on="bk")
        .group_by("p")
        .agg(col("v").sum().alias("v"))
        .sort("p")
    )
    expected = (
        fact.merge(dim_a, left_on="a", right_on="ak")
        .merge(dim_b[dim_b["q"] == 1], left_on="b", right_on="bk")
        .groupby("p", as_index=False)["v"]
        .sum()
    )
    tm.assert_frame_equal(query.collect(), expected)


def test_ordered_pairs_keep_their_order():
    values = np.array([3.0, np.nan, -2.0, 7.0])
    a, b = join_keys.comparable(values, np.array([9, 1]), ordered=True)
    assert a.tolist() == [3, 10, -2, 7]
    assert b.tolist() == [9, 1]
    fractions = np.array([0.5, 1.0])
    a, b = join_keys.comparable(fractions, fractions, ordered=True)
    assert a is b is fractions


@pytest.mark.parametrize("cheap", [True, False])
@pytest.mark.parametrize("selective", [True, False])
def test_python_filter_beside_a_join(selective, cheap, monkeypatch):
    # an OR of ANDs is evaluated in Python, after a join that keeps few rows
    from pandas.lazy.engine.morsel import table_pipeline

    n = 60_000
    rng = np.random.default_rng(8)
    fact = pd.DataFrame(
        {
            "d": np.where(rng.random(n) < 0.05, np.nan, rng.integers(0, 100, n)),
            "s": rng.integers(0, 10, n),
            "p": rng.random(n) * 100,
            "z": rng.integers(0, 50, n),
        }
    )
    days = pd.DataFrame({"dk": np.arange(100), "y": np.arange(100) % 20})
    shops = pd.DataFrame({"sk": np.arange(10), "name": np.arange(10) * 3})
    either = ((col("p") > 20) & (col("z") < 9)) | ((col("p") < 3) & (col("z") > 30))
    if cheap:
        either = either & (col("z") != 5)
    wanted = col("y") == 3 if selective else col("y") != 3
    monkeypatch.setattr(table_pipeline, "get_morsel_size", lambda: 4096)
    query = (
        fact.lazy()
        .filter(either)
        .join(days.lazy().filter(wanted), left_on="d", right_on="dk")
        .join(shops.lazy(), left_on="s", right_on="sk")
    )
    kept = ((fact["p"] > 20) & (fact["z"] < 9)) | ((fact["p"] < 3) & (fact["z"] > 30))
    if cheap:
        kept &= fact["z"] != 5
    days = days[(days["y"] == 3) if selective else (days["y"] != 3)]
    expected = (
        fact[kept]
        .merge(days, left_on="d", right_on="dk")
        .merge(shops, left_on="s", right_on="sk")
    )
    tm.assert_frame_equal(query.collect()[list(expected)], expected, check_dtype=False)
