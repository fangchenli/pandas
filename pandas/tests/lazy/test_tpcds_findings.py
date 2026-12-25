"""Queries that TPC-DS found wrong, made small."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    lit,
    when,
)

pytest.importorskip("pyarrow")


def _reference(query):
    return type(query)(query._plan, query._schema).collect(
        optimize=False, use_physical_planner=False
    )


@pytest.mark.parametrize("concurrent", [True, False])
@pytest.mark.parametrize("on", ["number", "texts"])
def test_texts_of_a_group_by_above_joins_joined_again(on, concurrent):
    # the group-by gave the numbers of the texts
    n = 50_000
    rng = np.random.default_rng(0)
    fact = pd.DataFrame(
        {"a": rng.integers(0, 50, n), "b": rng.integers(0, 40, n), "v": rng.random(n)}
    )
    dim_a = pd.DataFrame({"ak": range(50), "t": [f"c{i % 7}" for i in range(50)]})
    dim_b = pd.DataFrame({"bk": range(40), "u": [f"d{i % 5}" for i in range(40)]})
    other = pd.DataFrame({"b2": range(40), "w": range(40)})

    def totals(factor, name):
        return (
            fact.lazy()
            .join(dim_a.lazy(), left_on="a", right_on="ak")
            .join(dim_b.lazy(), left_on="b", right_on="bk")
            .group_by("t", "u")
            .agg((col("v") * factor).sum().alias(name), col("b").min().alias("low"))
        )

    if on == "number":
        query = totals(1, "s").join(other.lazy(), left_on="low", right_on="b2")
    else:
        query = totals(1, "s").join(
            totals(2, "s2").select("t", "u", "s2"), on=["t", "u"], how="left"
        )
    query = query.sort("t", "u")
    with pd.option_context("compute.lazy.concurrent_pipelines", concurrent):
        result = query.collect()
    assert set(result["t"]) == {f"c{i}" for i in range(7)}
    tm.assert_frame_equal(result, _reference(query))


@pytest.mark.parametrize("backend", ["numpy", "pyarrow"])
def test_joins_that_leave_no_row(tmp_path, backend):
    n = 5000
    fact = pd.DataFrame({"a": np.arange(n) % 50, "v": np.arange(n) * 0.5})
    dim = pd.DataFrame({"ak": range(50), "t": [f"c{i}" for i in range(50)]})
    if backend == "pyarrow":
        fact, dim = (f.convert_dtypes(dtype_backend=backend) for f in (fact, dim))
    query = (
        fact.lazy()
        .join(dim.lazy().filter(col("t") == "none"), left_on="a", right_on="ak")
        .select("t", (col("v") * 2).alias("w"), "a")
    )
    result = query.collect()
    assert result.shape == (0, 3)
    assert result["w"].dtype == fact["v"].dtype
    totals = query.group_by("t").agg(col("w").sum().alias("w")).collect()
    assert totals.shape == (0, 2)


NAN = lit(float("nan"))
FIRST = col("i") == 1


@pytest.mark.parametrize("engine", [True, False])
@pytest.mark.parametrize(
    "value, expected",
    [
        (when(FIRST).then(col("m")).otherwise(NAN), [1.0, np.nan]),
        (when(FIRST).then(NAN).otherwise(col("m")), [np.nan, 2.0]),
        (when(FIRST).then(col("a")).otherwise(NAN), [1.0, np.nan]),
        (when(FIRST).then(col("i")).otherwise(NAN), [1.0, np.nan]),
    ],
)
def test_nan_beside_a_nullable_integer(value, expected, engine):
    # a comparison with the result was missing instead of False
    frame = pd.DataFrame({"i": [1, 2]})
    frame["m"] = frame["i"].astype("Int64")
    frame["a"] = frame["i"].astype("int64[pyarrow]")
    query = frame.lazy().select(
        value.alias("x"),
        (col("i") == value).alias("same"),
        (col("i") != value).alias("other"),
    )
    result = query.collect() if engine else _reference(query)
    same = [v == i for v, i in zip(expected, (1, 2), strict=True)]
    # (the reference evaluator keeps an Arrow result in NumPy)
    tm.assert_series_equal(
        result["x"], pd.Series(expected, name="x"), check_dtype=False
    )
    assert result["same"].tolist() == same
    assert result["other"].tolist() == [not s for s in same]


@pytest.mark.parametrize("grouped", [True, False])
@pytest.mark.parametrize("shift", [0.0, 1e6, 1e9, -1e12])
def test_corr_of_large_close_values(shift, grouped):
    # the squares of large numbers left no digits for their differences
    rng = np.random.default_rng(3)
    x = rng.integers(0, 100, 2000).astype(np.float64)
    frame = pd.DataFrame({"g": np.arange(2000) % 4, "x": x})
    frame["y"] = x * 3 + rng.integers(0, 50, 2000) + shift
    frame["x"] += shift
    frame.loc[::17, "x"] = np.nan
    if not grouped:
        frame["g"] = 0
    result = frame.lazy().group_by("g").agg(col("x").corr(col("y")).alias("r"))
    result = result.sort("g").collect()["r"]
    expected = [part["x"].corr(part["y"]) for _, part in frame.groupby("g")]
    tm.assert_almost_equal(result.to_numpy(), np.array(expected), rtol=1e-9)


@pytest.mark.parametrize("value", [0.1, 5.0, 1e9 + 0.1])
def test_corr_of_one_value_is_missing(value):
    frame = pd.DataFrame({"g": 1, "x": [value] * 3, "y": [1.0, 2.0, 4.0]})
    query = frame.lazy().group_by("g")
    result = query.agg(
        col("x").corr(col("y")).alias("a"), col("y").corr(col("x")).alias("b")
    ).collect()
    assert result[["a", "b"]].isna().all(axis=None)
    line = pd.DataFrame({"g": 1, "x": [0.1, 0.2, 0.3], "y": [0.3, 0.6, 0.9]})
    result = line.lazy().group_by("g").agg(col("x").corr(col("y")).alias("r"))
    assert 1 - 1e-12 < result.collect()["r"].item() <= 1


@pytest.mark.parametrize("engine", [True, False])
@pytest.mark.parametrize("dtype", ["Int64", "UInt8", "int64[pyarrow]"])
def test_fraction_beside_nullable_integers_in_a_nested_when(dtype, engine):
    # raised: the column of integers was to take the fraction
    frame = pd.DataFrame({"i": [1, 2, 3]})
    frame["m"] = pd.array([1, None, 3], dtype=dtype)
    inner = when(col("i") == 2).then(0.5).otherwise(col("m"))
    nested = when(col("i") == 3).then(col("m") / 4).otherwise(inner)
    query = frame.lazy().select(inner.alias("x"), nested.alias("y"))
    result = query.collect() if engine else _reference(query)
    assert result["x"].tolist() == [1, 0.5, 3]
    assert result["y"].tolist() == [1, 0.5, 0.75]


@pytest.mark.parametrize("text", ["string", "string[python]", "large_string[pyarrow]"])
@pytest.mark.parametrize("filled", [True, False])
def test_not_of_a_missing_comparison_beside_a_nested_when(text, filled):
    # text next to a column of constants is computed by pandas: missing stays missing
    pytest.importorskip("pyarrow")
    if "pyarrow" in text:
        import pyarrow as pa

        text = pd.ArrowDtype(pa.large_string())
    frame = pd.DataFrame(
        {
            "s": pd.array([None, "a", None, "b"], text),
            "u": pd.array(["x", "y", "z", "w"], text),
            "i": pd.array([None, 1, 3, None], "Int64"),
        }
    )
    test = ~(col("s") == "a")
    inner = when(col("i") > 0).then(lit("i")).otherwise(lit(""))
    lazy_frame = frame.lazy().select(
        when(test.fill_null(False) if filled else test)
        .then(col("u").str.slice(0, 1))
        .otherwise(inner)
        .alias("c")
    )
    for options in ({}, {"optimize": False, "use_physical_planner": False}):
        assert lazy_frame.collect(**options)["c"].tolist() == ["", "i", "i", "w"]


@pytest.mark.parametrize("dtype", ["Int64", "Float64"])
def test_nullable_numbers_of_days_beside_dates(dtype):
    # computed by Arrow, and NaT, not the smallest integer, where a value is missing
    pytest.importorskip("pyarrow")
    days = pd.array([1, None, 3], "Int64").astype(dtype)
    dates = pd.Series([pd.Timestamp("2020-01-31"), None, pd.Timestamp("2021-01-01")])
    frame = pd.DataFrame({"d": dates.astype("datetime64[us]"), "k": days, "n": 1})
    day = pd.Timedelta(days=1)
    lazy_frame = frame.lazy().select(
        (col("d") + col("k") * day).alias("plus"),
        (col("d") - col("k") * day).alias("minus"),
        (col("d") + (-col("k")) * day).alias("before"),
        (col("n") * day - day * col("k")).alias("negative"),
        (col("d") + col("k") * day > col("d")).alias("later"),
    )
    result = lazy_frame.collect()
    expected = lazy_frame.collect(optimize=False, use_physical_planner=False)
    tm.assert_frame_equal(result, expected)
    assert result["later"].tolist() == [True, False, True]
    assert result["minus"][2] == pd.Timestamp("2020-12-29")


@pytest.mark.parametrize("operation", ["add", "radd", "sub"])
def test_numpy_dates_beside_arrow_numbers_of_days(operation):
    pytest.importorskip("pyarrow")
    dates = pd.Series([pd.Timestamp("2020-01-31"), None, pd.Timestamp("2021-01-01")])
    frame = pd.DataFrame(
        {
            "d": dates.astype("datetime64[us]"),
            "a": pd.array([1, -2, None], "int64[pyarrow]"),
        }
    )
    days = col("a") * pd.Timedelta(days=1)
    moved = {"add": col("d") + days, "radd": days + col("d"), "sub": col("d") - days}
    lazy_frame = frame.lazy().select(moved[operation].alias("v"))
    result = lazy_frame.collect()["v"]
    expected = lazy_frame.collect(optimize=False, use_physical_planner=False)["v"]
    tm.assert_series_equal(result, expected)
    day = 30 if operation == "sub" else 32
    assert result[0] == pd.Timestamp("2020-01-01") + pd.Timedelta(days=day - 1)
    assert result.isna().tolist() == [False, True, True]
