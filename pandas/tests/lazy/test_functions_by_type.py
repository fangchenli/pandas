"""Functions of columns of every type against eager pandas: those that a type
once gave a wrong answer, a wrong type or an error for."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    when,
)

pytest.importorskip("pyarrow")


def computed(df, expr):
    return df.lazy().select(expr.alias("r")).collect()["r"]


TEXT_FUNCTIONS = {
    "capitalize": (),
    "swapcase": (),
    "title": (),
    "upper": (),
    "lower": (),
    "normalize": ("NFC",),
    "repeat": (2,),
    "center": (6,),
    "ljust": (6,),
    "rjust": (6,),
    "pad": (6,),
    "zfill": (5,),
    "get": (1,),
    "slice": (1, 3),
    "strip": (),
    "replace": ("a", "Z"),
}


@pytest.mark.parametrize("name", TEXT_FUNCTIONS)
@pytest.mark.parametrize(
    "dtype", ["category", "object", "str", "string", "string[python]"]
)
def test_text_functions(name, dtype):
    # (the texts of a categorical are no longer among its categories)
    args = TEXT_FUNCTIONS[name]
    df = pd.DataFrame({"a": pd.Series(["abc", " xa1B", None, "", "abc"], dtype=dtype)})
    result = computed(df, getattr(col("a").str, name)(*args))
    expected = getattr(df["a"].str, name)(*args).rename("r")
    if dtype == "category":
        # (eager gives ``str`` for some of these functions)
        assert result.dtype == object
        result = result.fillna("missing")
        expected = expected.fillna("missing").astype(object)
    tm.assert_series_equal(result, expected)


def test_fill_categorical_with_another_value():
    df = pd.DataFrame({"a": pd.Categorical(["x", None])})
    with pytest.raises(TypeError, match="category"):
        computed(df, col("a").fill_null("other"))
    assert computed(df, col("a").fill_null("x")).tolist() == ["x", "x"]


@pytest.mark.parametrize("name", ["product", "any", "all"])
@pytest.mark.parametrize(
    "dtype", ["int64", "float64", "Int64", "Float32", "int64[pyarrow]"]
)
def test_whole_partition(name, dtype):
    df = pd.DataFrame(
        {"g": [1, 1, 2, 2, 1], "a": pd.array([1, 0, 3, 4, 5], dtype=dtype)}
    )
    result = computed(df, getattr(col("a"), name)().over("g"))
    how = {"product": "prod"}.get(name, name)
    expected = df.groupby("g")["a"].transform(how).rename("r")
    tm.assert_series_equal(result, expected)


@pytest.mark.parametrize("name", ["cum_sum", "cum_prod"])
@pytest.mark.parametrize("dtype", ["int8", "Int8", "int8[pyarrow]", "uint8[pyarrow]"])
def test_running_sum_in_partitions_outgrows_the_column(name, dtype):
    # (the sum over all rows does not fit either, and nobody asks for it)
    df = pd.DataFrame({"g": [1, 1, 2, 2], "a": pd.array([100, 100, 3, 4], dtype)})
    result = computed(df, getattr(col("a"), name)().over("g"))
    expected = getattr(df.groupby("g")["a"], name.replace("_", ""))().rename("r")
    tm.assert_series_equal(result, expected)


@pytest.mark.parametrize("name", ["sum", "cum_sum", "mean", "min", "cum_max"])
def test_window_of_a_categorical(name):
    df = pd.DataFrame({"g": [1, 1, 2], "a": pd.Categorical(["b", "a", "b"])})
    with pytest.raises(TypeError, match="categor"):
        computed(df, getattr(col("a"), name)().over("g"))


@pytest.mark.parametrize("dtype", ["float64", "Float64", "Float32", "double[pyarrow]"])
@pytest.mark.parametrize("target", ["int64", "int8", "uint8"])
def test_cast_drops_the_fraction(dtype, target):
    df = pd.DataFrame({"a": pd.array([1.5, 0.2, 3.0, 100.9], dtype=dtype)})
    expected = df["a"].astype(target).rename("r")
    tm.assert_series_equal(computed(df, col("a").cast(target)), expected)


@pytest.mark.parametrize("dtype", ["Float64", "double[pyarrow]"])
@pytest.mark.parametrize("value", [np.inf, 1e30])
def test_cast_of_a_number_beyond_any_integer_raises(dtype, value):
    df = pd.DataFrame({"a": pd.array([value], dtype=dtype)})
    with pytest.raises(ValueError, match="was truncated"):
        computed(df, col("a").cast("int64"))


@pytest.mark.parametrize("dtype", ["uint8", "UInt8", "uint8[pyarrow]"])
def test_cast_wraps_around(dtype):
    df = pd.DataFrame({"a": pd.array([200, 3], dtype=dtype)})
    assert computed(df, col("a").cast("int8")).tolist() == [-56, 3]


@pytest.mark.parametrize("name", ["sqrt", "log", "log2", "log10", "log1p"])
@pytest.mark.parametrize("dtype", ["Int64", "int64[pyarrow]", "double[pyarrow]"])
def test_root_of_a_negative_number_is_missing(name, dtype):
    df = pd.DataFrame({"a": pd.array([-4, 1], dtype=dtype)})
    with np.errstate(invalid="ignore"):
        expected = getattr(np, name)(df["a"]).rename("r")
    tm.assert_series_equal(computed(df, getattr(col("a"), name)()), expected)
    assert computed(df, getattr(col("a"), name)().is_null()).tolist() == [True, False]


@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize(
    "number, truth, dtype",
    [
        ("int8", "bool[pyarrow]", "int8[pyarrow]"),
        ("Int64", "bool", "Int64"),
        ("Int64", "boolean", "Int64"),
        ("float32", "boolean", "Float32"),
        ("Float64", "boolean", "Float64"),
        ("double[pyarrow]", "bool[pyarrow]", "double[pyarrow]"),
    ],
)
def test_when_with_a_number_or_a_bool(number, truth, dtype, missing):
    df = pd.DataFrame(
        {
            "c": [True, False, False],
            "n": pd.array([3, 4, 5], dtype=number),
            "t": pd.array([False, True, False], dtype=truth),
        }
    )
    if missing and truth != "bool":
        df.loc[2, "t"] = pd.NA
    last = pd.NA if missing and truth != "bool" else 0
    result = computed(df, when(col("c")).then(col("n")).otherwise(col("t")))
    tm.assert_series_equal(result, pd.Series([3, 1, last], dtype=dtype, name="r"))
    result = computed(df, when(~col("c")).then(col("t")).otherwise(col("n")))
    tm.assert_series_equal(result, pd.Series([3, 1, last], dtype=dtype, name="r"))


@pytest.mark.parametrize("narrow", ["Int8", "int8[pyarrow]"])
def test_when_holds_the_wider_number(narrow):
    df = pd.DataFrame(
        {
            "c": [True, False],
            "n": pd.array([3, 4], dtype=narrow),
            "w": np.array([1, 1000]),
        }
    )
    result = computed(df, when(col("c")).then(col("n")).otherwise(col("w")))
    dtype = narrow.replace("8", "64")
    tm.assert_series_equal(result, pd.Series([3, 1000], dtype=dtype, name="r"))
