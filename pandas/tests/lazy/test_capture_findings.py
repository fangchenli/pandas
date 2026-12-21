"""
Wrong answers found by running pandas' own tests through eager capture
(2026-12-21), each checked in every evaluator mode.

* descending sort on several keys with the integer minimum (negation
  overflowed);
* ``diff`` of integers above 2**53 (subtracted as floats);
* ``isin`` of an integer column against floats (compared as floats);
* ``fill_null`` of a datetime / timedelta column with a value of a finer
  unit (the value was cast to the column's unit);
* a join with the same name in ``left_on`` and ``right_on`` (planned two
  suffixed columns, produced one);
* a NumPy column of the other byte order (pandas' take refuses it).
"""

import warnings

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col
from pandas.lazy.backends.numpy.core import (
    numpy_fill_null,
    numpy_isin,
)
from pandas.lazy.backends.numpy.misc import numpy_diff

MODES = [
    {},
    {"optimize": False},
    {"use_physical_planner": True},
    {"use_physical_planner": True, "optimize": False},
]


@pytest.fixture(params=MODES, ids=["default", "plain", "physical", "physical-plain"])
def mode(request):
    return request.param


def _same(result, expected):
    tm.assert_frame_equal(
        result.reset_index(drop=True), expected.reset_index(drop=True)
    )


# -- sort ---------------------------------------------------------------------


@pytest.mark.parametrize("n", [3, 300_000])
@pytest.mark.parametrize("dtype", ["int64", "int32", "uint64", "float64"])
@pytest.mark.parametrize("head", [None, 10])
def test_descending_sort_with_extremes(dtype, n, head, mode):
    rng = np.random.default_rng(1)
    a = rng.integers(0, 50, n).astype(dtype)
    if dtype != "float64":
        info = np.iinfo(dtype)
        a[:3] = [info.min, info.max, info.min]
    df = pd.DataFrame({"i": a, "j": rng.integers(0, 5, n)})
    expected = df.sort_values(["i", "j"], ascending=[False, True], kind="stable")
    q = df.lazy().sort("i", "j", descending=[True, False])
    if head is not None:
        q = q.head(head)
        expected = expected.head(head)
    _same(q.collect(**mode), expected)


def test_reported_sort(mode):
    df = pd.DataFrame({"i": [np.iinfo("i8").min, 2, 5], "j": [1, 2, 3]})
    result = df.lazy().sort("i", "j", descending=[True, False]).collect(**mode)
    assert result["i"].tolist() == [5, 2, np.iinfo("i8").min]


# -- diff ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "values, dtype, expected",
    [
        ([2**53, 2**53 + 1, 2**53 + 3], "int64", [np.nan, 1.0, 2.0]),
        ([2**63 - 1, -(2**63), 5], "int64", [np.nan, -(2.0**64), 2.0**63 + 5]),
        ([5, 2, 2**64 - 1, 0], "uint64", [np.nan, -3.0, 2.0**64 - 1, -(2.0**64)]),
        ([5, 2, 200], "uint8", [np.nan, -3.0, 198.0]),
        ([5, 2, 100], "int8", [np.nan, -3.0, 98.0]),
        ([1.5, 2.0, np.nan], "float64", [np.nan, 0.5, np.nan]),
    ],
)
def test_diff_kernel_is_exact(values, dtype, expected):
    out = numpy_diff(np.array(values, dtype=dtype))
    tm.assert_numpy_array_equal(out, np.array(expected))


def test_diff_kernel_negative_periods():
    out = numpy_diff(np.array([2**53 + 1, 2**53, 7]), -1)
    tm.assert_numpy_array_equal(out, np.array([1.0, 2.0**53 - 7, np.nan]))


def test_diff_of_large_ints(mode):
    df = pd.DataFrame({"a": [2**53, 2**53 + 1, 2**53 + 3]})
    result = df.lazy().select(col("a").diff().alias("d")).collect(**mode)
    assert result["d"].tolist()[1:] == [1.0, 2.0]


# -- isin ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "values",
    [
        [float(2**53)],
        [3.5, np.nan, 3.0],
        [True],
        [2**70, -1],
        ["x", 3],
        [None, 3],
        [pd.NA, -1],
        [pd.NaT, 3],
        [],
        [np.float32(3.0), np.int8(-1)],
    ],
)
@pytest.mark.parametrize("dtype", ["int64", "uint64", "int16"])
def test_isin_kernel_matches_eager(values, dtype):
    base = [2**53, 2**53 + 1, 3, 1] if dtype != "int16" else [7, 8, 3, 1]
    arr = np.array(base, dtype=dtype)
    expected = pd.Series(arr).isin(values).to_numpy()
    tm.assert_numpy_array_equal(numpy_isin(arr, values=values), expected)


def test_isin_with_a_float(mode):
    df = pd.DataFrame({"a": [2**53, 2**53 + 1]})
    result = df.lazy().select(col("a").isin([float(2**53)]).alias("m"))
    assert result.collect(**mode)["m"].tolist() == [True, False]


# -- fill_null with a finer unit --------------------------------------------


DT = pd.Series(pd.to_datetime(["2021-01-01", None]).astype("datetime64[s]"))
TD = pd.Series(pd.to_timedelta(["1s", None]).astype("timedelta64[ms]"))


@pytest.mark.parametrize(
    "series, value",
    [
        (DT, pd.Timestamp("2021-01-01 00:00:00.5")),
        (DT, pd.Timestamp("2021-01-01")),
        (DT, np.datetime64("2021-01-01T00:00:00.000000001")),
        (DT, np.datetime64("2021-01-02", "D")),
        (DT, pd.NaT),
        (TD, pd.Timedelta("1.5s")),
        (TD, pd.Timedelta("1us")),
        (TD, np.timedelta64(3, "s")),
    ],
)
def test_fill_null_keeps_a_finer_value(series, value, mode):
    df = pd.DataFrame({"a": series})
    with warnings.catch_warnings():
        # eager deprecates filling with a value its unit cannot hold
        warnings.simplefilter("ignore", pd.errors.Pandas4Warning)
        expected = series.fillna(value).rename("a")
        result = df.lazy().select(col("a").fill_null(value).alias("a"))
        result = result.collect(**mode)
    tm.assert_series_equal(result["a"], expected)


def test_fill_null_kernel_with_an_array_is_unchanged():
    arr = np.array(["2021-01-01", "NaT"], dtype="datetime64[s]")
    fill = np.array(["2020-01-01", "2020-01-02"], dtype="datetime64[s]")
    out = numpy_fill_null(arr, fill)
    assert out.dtype == arr.dtype
    assert out[1] == fill[1]


# -- join with the same key name on both sides --------------------------------


LEFT = pd.DataFrame({"i": [1, 2, 3], "j": [1, 2, 3], "a": [5, 6, 7]})
RIGHT = pd.DataFrame({"i": [1, 2, 4], "k": [1, 2, 4], "j": [7, 8, 9], "a": [1, 2, 3]})
KEY_PAIRS = [
    (["i"], ["i"]),
    (["i", "j"], ["i", "j"]),
    (["i", "j"], ["i", "k"]),
    (["i", "a"], ["a", "i"]),
    (["j"], ["k"]),
]


@pytest.mark.parametrize("how", ["inner", "left", "right", "outer"])
@pytest.mark.parametrize("pairs", KEY_PAIRS, ids=str)
def test_join_names_as_merge(pairs, how, mode):
    left_on, right_on = pairs
    expected = LEFT.merge(RIGHT, left_on=left_on, right_on=right_on, how=how)
    q = LEFT.lazy().join(RIGHT.lazy(), left_on=left_on, right_on=right_on, how=how)
    assert list(q.schema.names) == expected.columns.tolist()
    _same(q.collect(**mode), expected)
    # every planned column can be selected
    for name in q.schema.names:
        got = q.select(col(name)).collect(**mode)
        _same(got, expected[[name]])


# -- byte order ---------------------------------------------------------------


@pytest.fixture
def swapped():
    # eager deprecates storing such a column; a frame may still hold one
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pd.errors.Pandas4Warning)
        return _swapped_frame()


def _swapped_frame():
    return pd.DataFrame(
        {
            "a": np.array([3, 1, 2, 1], dtype=">i8"),
            "b": np.array([1.0, 2.0, 3.0, 4.0], dtype=">f8"),
            "c": [1, 2, 3, 4],
        }
    )


def test_other_byte_order(swapped, mode):
    native = swapped.astype({"a": "int64", "b": "float64"})
    for build in (
        lambda d: d.lazy().filter(col("a") > 1),
        lambda d: d.lazy().sort("a"),
        lambda d: d.lazy().group_by("a").agg(col("b").sum().alias("s")).sort("a"),
        lambda d: d.lazy().select((col("a") + col("b")).alias("x")),
    ):
        _same(build(swapped).collect(**mode), build(native).collect(**mode))


def test_other_byte_order_does_not_change_the_frame(swapped):
    swapped.lazy().filter(col("a") > 1).collect()
    assert swapped["a"].dtype == np.dtype(">i8")


# -- reported by the distributed work (2026-12-21) ----------------------------


@pytest.mark.parametrize("dtype", ["boolean", "bool[pyarrow]", "bool"])
@pytest.mark.parametrize("function", ["cum_sum", "cum_min", "cum_max", "cum_prod"])
def test_cumulative_over_the_whole_frame(dtype, function, mode):
    values = [True, None, False] if dtype != "bool" else [True, False, True]
    df = pd.DataFrame({"b": pd.array(values, dtype=dtype)})
    plain = df.lazy().select(getattr(col("b"), function)().alias("o"))
    over = df.lazy().select(getattr(col("b"), function)().over().alias("o"))
    tm.assert_frame_equal(over.collect(**mode), plain.collect(optimize=False))


@pytest.mark.parametrize("storage", ["float64", "Float64", "double[pyarrow]"])
@pytest.mark.parametrize(
    "function", ["sum", "mean", "var", "std", "min", "max", "median"]
)
def test_rolling_reads_infinity_as_missing(storage, function, mode):
    values = pd.Series([np.inf, 1.0, -np.inf, 3.0, 4.0, np.nan, 5.0, 1e300, 2.0])
    df = pd.DataFrame({"f": values.astype(storage)})
    rolled = getattr(col("f"), f"rolling_{function}")(3, min_periods=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = df.lazy().select(rolled.alias("o")).collect(**mode)["o"]
    expected = getattr(values.rolling(3, min_periods=1), function)()
    tm.assert_numpy_array_equal(
        result.astype("float64").to_numpy(), expected.to_numpy()
    )
