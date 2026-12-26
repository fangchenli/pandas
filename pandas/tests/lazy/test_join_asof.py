"""As-of join: every mode gives ``pandas.merge_asof``, with the columns of
the right frame in the type that can hold a missing row whether or not one
is missing (eager types them from the data)."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col

pytest.importorskip("pyarrow")

MODES = {
    "default": {"use_physical_planner": False},
    "default unoptimized": {"use_physical_planner": False, "optimize": False},
    "physical": {"use_physical_planner": True},
    "physical unoptimized": {"use_physical_planner": True, "optimize": False},
}
STORAGES = {
    "numpy": {},
    "masked": {"k": "string", "v": "Int64", "w": "Int64", "x": "Float64"},
    "arrow": {
        "t": "int64[pyarrow]",
        "k": "string[pyarrow]",
        "v": "int64[pyarrow]",
        "w": "int64[pyarrow]",
        "x": "double[pyarrow]",
        "flag": "bool[pyarrow]",
    },
}


def _frames(storage, key="int", rows=300):
    rng = np.random.default_rng(5)
    times = {
        "left": np.sort(rng.integers(0, 2000, rows)),
        "right": np.sort(rng.integers(0, 2000, rows)),
    }
    if key == "datetime":
        times = {
            side: pd.Timestamp("2024-01-01") + pd.to_timedelta(t, unit="s")
            for side, t in times.items()
        }
    left = pd.DataFrame(
        {
            "t": times["left"],
            "k": rng.choice(list("abcd"), rows),
            "v": rng.integers(0, 100, rows),
        }
    )
    right = pd.DataFrame(
        {
            "t": times["right"],
            "k": rng.choice(list("abc"), rows),
            "w": rng.integers(0, 100, rows),
            "x": rng.normal(size=rows),
            "flag": rng.random(rows) > 0.5,
            "v": rng.integers(0, 100, rows),
        }
    )
    types = dict(STORAGES[storage])
    if key == "datetime":
        types.pop("t", None)
    return (
        left.astype({c: t for c, t in types.items() if c in left}),
        right.astype({c: t for c, t in types.items() if c in right}),
    )


def _check(lazy_frame, eager):
    planned = {
        name: field.to_pandas_dtype()
        for name, field in lazy_frame.schema.fields.items()
    }
    assert list(planned) == list(eager.columns)
    # eager's values, in the planned types
    expected = eager.astype(planned)
    for mode, kwargs in MODES.items():
        tm.assert_frame_equal(lazy_frame.collect(**kwargs), expected, obj=mode)
    return expected


@pytest.fixture(params=list(STORAGES))
def storage(request):
    return request.param


@pytest.mark.parametrize("key", ["int", "datetime"])
@pytest.mark.parametrize("strategy", ["backward", "forward", "nearest"])
@pytest.mark.parametrize("by", [None, "k"])
@pytest.mark.parametrize("exact", [True, False])
def test_matches_merge_asof(storage, key, strategy, by, exact):
    left, right = _frames(storage, key)
    eager = pd.merge_asof(
        left, right, on="t", by=by, direction=strategy, allow_exact_matches=exact
    )
    lazy_frame = left.lazy().join_asof(
        right.lazy(), on="t", by=by, strategy=strategy, allow_exact_matches=exact
    )
    _check(lazy_frame, eager)


@pytest.mark.parametrize("key", ["int", "datetime"])
def test_tolerance(storage, key):
    left, right = _frames(storage, key)
    tolerance = 3 if key == "int" else pd.Timedelta("3s")
    eager = pd.merge_asof(left, right, on="t", by="k", tolerance=tolerance)
    expected = _check(
        left.lazy().join_asof(right, on="t", by="k", tolerance=tolerance), eager
    )
    assert expected["w"].isna().any() and expected["w"].notna().any()


def test_differently_named_keys(storage):
    left, right = _frames(storage)
    right = right.rename(columns={"t": "at", "k": "key"})
    eager = pd.merge_asof(
        left, right, left_on="t", right_on="at", left_by="k", right_by="key"
    )
    lazy_frame = left.lazy().join_asof(
        right.lazy(), left_on="t", right_on="at", by_left="k", by_right="key"
    )
    expected = _check(lazy_frame, eager)
    assert list(expected.columns) == [
        "t",
        "k",
        "v_x",
        "at",
        "key",
        "w",
        "x",
        "flag",
        "v_y",
    ]


def test_types_do_not_depend_on_matches():
    # every left row finds a match: eager keeps int64 and bool, lazy plans
    # (and returns) what it would with a row unmatched
    left = pd.DataFrame({"t": [5, 6]})
    right = pd.DataFrame({"t": [1, 2], "w": [10, 20], "flag": [True, False]})
    eager = pd.merge_asof(left, right, on="t")
    assert eager["w"].dtype == "int64"
    expected = _check(left.lazy().join_asof(right, on="t"), eager)
    assert expected["w"].dtype == "float64"
    assert expected["flag"].dtype == "boolean"


def test_inside_a_larger_query(storage):
    left, right = _frames(storage)
    lazy_frame = (
        left.lazy()
        .filter(col("v") > 20)
        .join_asof(right.lazy().filter(col("w") < 80), on="t", by="k")
        .filter(col("w") > 30)
        .group_by("k")
        .agg(col("x").sum().alias("total"), col("t").count().alias("rows"))
        .sort("k")
    )
    merged = pd.merge_asof(left[left["v"] > 20], right[right["w"] < 80], on="t", by="k")
    eager = (
        merged[merged["w"] > 30]
        .groupby("k", as_index=False)
        .agg(total=("x", "sum"), rows=("t", "count"))
        .sort_values("k", ignore_index=True)
    )
    for mode, kwargs in MODES.items():
        got = lazy_frame.collect(**kwargs).reset_index(drop=True)
        tm.assert_frame_equal(got, eager, check_dtype=False, obj=mode)


def test_no_rows(storage):
    left, right = _frames(storage)
    _check(
        left.lazy().join_asof(right.lazy().filter(col("w") > 1000), on="t", by="k"),
        pd.merge_asof(left, right[right["w"] > 1000], on="t", by="k"),
    )
    _check(
        left.lazy().filter(col("v") > 1000).join_asof(right, on="t"),
        pd.merge_asof(left[left["v"] > 1000], right, on="t"),
    )


def test_unsorted_keys_are_refused():
    left, right = _frames("numpy")
    lazy_frame = left.lazy().reverse().join_asof(right, on="t")
    for kwargs in MODES.values():
        with pytest.raises(ValueError, match="left keys must be sorted"):
            lazy_frame.collect(**kwargs)


def test_invalid_arguments():
    left, right = _frames("numpy")
    lazy_frame = left.lazy()
    with pytest.raises(ValueError, match="Must provide either 'on'"):
        lazy_frame.join_asof(right)
    with pytest.raises(ValueError, match="either 'on' or"):
        lazy_frame.join_asof(right, on="t", left_on="t")
    with pytest.raises(ValueError, match="either 'by' or"):
        lazy_frame.join_asof(right, on="t", by="k", by_left="k")
    with pytest.raises(ValueError, match="given together"):
        lazy_frame.join_asof(right, on="t", by_left="k")
    with pytest.raises(ValueError, match="same length"):
        lazy_frame.join_asof(right, on="t", by_left=["k", "v"], by_right="k")
    with pytest.raises(ValueError, match="unknown strategy"):
        lazy_frame.join_asof(right, on="t", strategy="closest")
    with pytest.raises(KeyError, match="right frame has no columns"):
        lazy_frame.join_asof(right, left_on="t", right_on="nope")
    with pytest.raises(pd.errors.MergeError, match="duplicate columns"):
        lazy_frame.join_asof(right, on="t", suffix=("", ""))


@pytest.mark.parametrize("rows", [2, 0])
@pytest.mark.parametrize("how", ["inner", "left", "right", "outer"])
def test_text_keys_after_a_join(how, rows):
    # the engine holds text of a join as large_string
    pa = pytest.importorskip("pyarrow")
    text = pd.ArrowDtype(pa.string())
    frame = pd.DataFrame(
        {
            "a": pd.array([1, 2], "int64[pyarrow]"),
            "s": pd.array(["x", "y"], text),
            "k": pd.array(["x", "y"], text),
        }
    )
    joined = frame.lazy().join(
        frame.head(rows).lazy(), left_on="s", right_on="k", how=how, suffix=("", "_r")
    )
    left = joined.select("a", col("s_r").alias("s")).filter(col("a").is_not_null())
    lazy_frame = left.sort("a").join_asof(frame.head(rows).lazy(), on="a", by="s")
    results = [lazy_frame.collect(**kwargs) for kwargs in MODES.values()]
    matched = ["x", "y"][:rows] if how != "outer" or rows else []
    assert results[0]["k"].dropna().tolist() == matched
    for result in results[1:]:
        tm.assert_frame_equal(result, results[0])


@pytest.mark.parametrize("text", ["arrow", "str"])
def test_text_keys_without_rows(text):
    pa = pytest.importorskip("pyarrow")
    frame = pd.DataFrame({"a": [1, 2], "s": ["x", "y"]})
    if text == "arrow":
        frame = frame.astype({"s": pd.ArrowDtype(pa.string())})
    none = frame.lazy().filter(col("a") > 5).sort("a")
    for kwargs in MODES.values():
        result = none.join_asof(none, on="a", by="s").collect(**kwargs)
        assert result.shape == (0, 2)
        assert result["s"].dtype == frame["s"].dtype
