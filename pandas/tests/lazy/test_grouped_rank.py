"""``col(v).rank(method, descending).over(keys)``: the physical engine
ranks within partitions in one sort (backends/numpy/grouped_rank.py); every
evaluator answers as eager ``groupby(keys)[v].rank``."""

import warnings

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col
from pandas.lazy.backends.numpy.grouped_rank import grouped_rank

MODES = [
    {"use_physical_planner": False},
    {"use_physical_planner": False, "optimize": False},
    {"use_physical_planner": True},
    {"use_physical_planner": True, "optimize": False},
]


@pytest.fixture(params=MODES, ids=["default", "plain", "physical", "physical-plain"])
def mode(request):
    return request.param


rng = np.random.default_rng(4)
N = 400
KEYS = rng.integers(0, 12, N)
VALUES = rng.integers(-3, 4, N).astype(float)
VALUES[rng.random(N) < 0.1] = np.nan
VALUES[rng.random(N) < 0.05] = -0.0


def _frame(value_dtype, key_dtype):
    k = pd.Series(KEYS)
    if key_dtype == "str":
        k = k.map(lambda x: f"g{x}")
        k[::17] = None
        k = k.astype("str")
    elif key_dtype == "float_with_nan":
        k = k.astype(float)
        k[::13] = np.nan
        k[::7] = -0.0
    else:
        k = k.astype(key_dtype)
    v = pd.Series(VALUES)
    if value_dtype in ("int64", "uint8"):
        v = v.fillna(0).abs().astype(value_dtype)
    elif value_dtype == "datetime64[ns]":
        v = pd.to_datetime(v.fillna(0) * 1e9)
        v[::11] = pd.NaT
    else:
        v = v.astype(value_dtype)
    return pd.DataFrame({"k": k, "j": KEYS % 2, "v": v})


@pytest.mark.parametrize(
    "value_dtype",
    [
        "float64",
        "int64",
        "uint8",
        "Float64",
        "Int64",
        "double[pyarrow]",
        "datetime64[ns]",
    ],
)
@pytest.mark.parametrize("key_dtype", ["int64", "str", "float_with_nan", "Int64"])
@pytest.mark.parametrize("method", ["min", "max", "average", "dense"])
@pytest.mark.parametrize("descending", [False, True])
def test_rank_over_matches_eager(mode, value_dtype, key_dtype, method, descending):
    df = _frame(value_dtype, key_dtype)
    query = df.lazy().select(
        col("v").rank(method, descending=descending).over("k").alias("r")
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = query.collect(**mode)["r"]
    expected = df.groupby("k")["v"].rank(method=method, ascending=not descending)
    tm.assert_numpy_array_equal(
        result.to_numpy(dtype=float, na_value=np.nan),
        expected.to_numpy(dtype=float, na_value=np.nan),
    )


@pytest.mark.parametrize("method", ["min", "max", "average", "dense"])
def test_rank_over_two_keys(mode, method):
    df = _frame("float64", "int64")
    query = df.lazy().select(col("v").rank(method).over(["k", "j"]).alias("r"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = query.collect(**mode)["r"]
    expected = df.groupby(["k", "j"])["v"].rank(method=method)
    tm.assert_numpy_array_equal(result.to_numpy(dtype=float), expected.to_numpy())


@pytest.mark.parametrize("value_dtype", ["float64", "Float64", "double[pyarrow]"])
@pytest.mark.parametrize("method", ["min", "average"])
def test_whole_column_rank(mode, value_dtype, method):
    df = _frame(value_dtype, "int64")
    query = df.lazy().select(col("v").rank(method, descending=True).alias("r"))
    result = query.collect(**mode)["r"]
    expected = df["v"].rank(method=method, ascending=False)
    tm.assert_numpy_array_equal(
        result.to_numpy(dtype=float, na_value=np.nan),
        expected.to_numpy(dtype=float, na_value=np.nan),
    )


def test_dense_rank_over_matches_eager(mode):
    df = _frame("float64", "int64")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = (
            df.lazy()
            .select(col("v").dense_rank().over("k").alias("r"))
            .collect(**mode)["r"]
        )
    expected = df.groupby("k")["v"].rank(method="dense")
    tm.assert_numpy_array_equal(result.to_numpy(dtype=float), expected.to_numpy())


def test_rank_method_checked():
    with pytest.raises(ValueError, match="rank method"):
        col("v").rank("first")


def test_kernel_declines_text_values():
    assert grouped_rank(np.array(["a", "b"], dtype=object), [np.array([1, 1])]) is None


def test_kernel_on_no_rows():
    out = grouped_rank(np.array([], dtype=float), [np.array([], dtype=np.int64)])
    assert out is not None and len(out) == 0
