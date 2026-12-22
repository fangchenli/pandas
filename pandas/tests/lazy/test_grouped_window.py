"""Windows over partitions (``expr.over(keys)``) computed on the group-by's
key codes (backends/numpy/grouped_window.py) against the default evaluator
(eager pandas' ``groupby(keys, sort=False)``): same values (the float sums
add up as pandas' kernels do), same types, rows with a missing key missing,
row order kept."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col
from pandas.lazy.backends.numpy import grouped_window as W

FUNCTIONS = {
    "row_number": lambda c: c.row_number(),
    "count": lambda c: c.count(),
    "sum": lambda c: c.sum(),
    "mean": lambda c: c.mean(),
    "min": lambda c: c.min(),
    "max": lambda c: c.max(),
    "cum_sum": lambda c: c.cum_sum(),
    "cum_min": lambda c: c.cum_min(),
    "cum_max": lambda c: c.cum_max(),
    "lag": lambda c: c.lag(1),
    "lag2": lambda c: c.lag(2),
    "lead": lambda c: c.lead(1),
    "lead3": lambda c: c.lead(3),
}


def _frame(n=3_000, seed=0):
    rng = np.random.default_rng(seed)
    ints = rng.integers(-50, 50, n)
    floats = rng.normal(size=n) * 1e3
    floats[rng.random(n) < 0.1] = np.nan
    whole = rng.integers(0, 40, n).astype(float)
    whole[rng.random(n) < 0.08] = np.nan
    fractional = rng.choice([-0.0, 0.0, 0.5, 1.25, np.nan], n)
    return pd.DataFrame(
        {
            "i64": ints,
            "i32": ints.astype(np.int32),
            "u8": rng.integers(0, 200, n).astype(np.uint8),
            "f64": floats,
            "f32": floats.astype(np.float32),
            "b": rng.random(n) < 0.4,
            "k_int": rng.integers(0, 30, n),
            "k_wide": rng.integers(0, 10**12, n) % 977 * 10**9,
            "k_whole": whole,
            "k_frac": fractional,
            "k_bool": rng.random(n) < 0.5,
            "k_text": pd.array(
                rng.choice(["a", "bb", "ccc", "dddd"], n), dtype="string[pyarrow]"
            ),
        }
    )


def _check(df, expr):
    query = df.lazy().select(expr.alias("r"))
    got = query.collect(use_physical_planner=True)["r"]
    expected = query.collect()["r"]
    tm.assert_series_equal(got, expected, check_exact=True)


@pytest.mark.parametrize("function", list(FUNCTIONS))
@pytest.mark.parametrize("value", ["i64", "i32", "u8", "f64", "f32", "b"])
@pytest.mark.parametrize(
    "keys",
    [["k_int"], ["k_whole"], ["k_frac"], ["k_int", "k_bool"], ["k_wide", "k_whole"]],
)
def test_matches_eager(function, value, keys):
    df = _frame()
    _check(df, FUNCTIONS[function](col(value)).over(keys))


@pytest.mark.parametrize("function", ["row_number", "sum", "cum_sum", "lag"])
def test_text_key(function):
    df = _frame(seed=1)
    _check(df, FUNCTIONS[function](col("f64")).over("k_text"))


def test_large_code_space_is_renumbered():
    # two keys whose combined space passes _DENSE_SPACE
    rng = np.random.default_rng(2)
    n = 300_000
    a = rng.integers(0, 3_000, n)
    df = pd.DataFrame({"a": a, "b": a % 997, "v": rng.normal(size=n)})
    df.loc[::17, "v"] = np.nan
    for function in ("row_number", "sum", "mean", "cum_sum", "lag", "max"):
        _check(df, FUNCTIONS[function](col("v")).over(["a", "b"]))


def test_kahan_sums_match_eager_bit_for_bit():
    rng = np.random.default_rng(3)
    n = 50_000
    values = rng.choice([1e16, 1.0, -1e16, 3.3, 1e-8], n)
    df = pd.DataFrame({"k": rng.integers(0, 5, n), "v": values})
    for function in ("sum", "mean", "cum_sum"):
        _check(df, FUNCTIONS[function](col("v")).over("k"))


@pytest.mark.filterwarnings("ignore:invalid value:RuntimeWarning")
def test_infinities():
    df = pd.DataFrame(
        {"k": [1, 1, 2, 2, 2, 3], "v": [np.inf, 1.0, -np.inf, np.inf, 2.0, np.nan]}
    )
    for function in ("sum", "mean", "min", "max", "cum_sum", "cum_max", "count"):
        _check(df, FUNCTIONS[function](col("v")).over("k"))


def test_whole_float_key_codes():
    from pandas._libs.lazy_groupby import whole_float_key_codes

    codes, space = whole_float_key_codes(np.array([3.0, np.nan, -0.0, 3.0, 1.0]), 100)
    tm.assert_numpy_array_equal(codes, np.array([3, -1, 0, 3, 1]))
    assert space == 4
    assert whole_float_key_codes(np.array([0.5, 1.0]), 100) is None
    assert whole_float_key_codes(np.array([np.inf, 1.0]), 100) is None
    assert whole_float_key_codes(np.array([0.0, 1e6]), 100) is None


def test_not_taken_falls_back():
    # an object column, a lag with a default: eager pandas answers
    rng = np.random.default_rng(4)
    df = pd.DataFrame(
        {"k": rng.integers(0, 3, 50), "o": rng.choice(["x", "y"], 50).astype(object)}
    )
    df["v"] = rng.normal(size=50)
    assert W.grouped_window("sum", df["o"].to_numpy(), [df["k"].to_numpy()]) is None
    _check(df, col("v").lag(1, default=0.0).over("k"))
    _check(df, col("o").count().over("k"))


def test_covered_windows_do_not_fall_back():
    df = _frame(seed=5)
    with tm.assert_produces_warning(None):
        for function in FUNCTIONS.values():
            df.lazy().select(function(col("f64")).over("k_int").alias("r")).collect(
                use_physical_planner=True
            )


@pytest.mark.parametrize("dtype", ["int64", "uint64"])
@pytest.mark.parametrize(
    "make",
    [
        lambda c: c.lag(1).over("g"),
        lambda c: c.lead(1).over("g"),
        lambda c: c.lag(1),
        lambda c: c.lead(1),
    ],
)
def test_lag_lead_of_large_ints_is_exact(dtype, make):
    # eager shifts a NumPy int column through float64 (2**53 + 1 came back
    # as 2**53); the physical engine also lost it handing the masked window
    # result to broadcast_scalar, which read it as a scalar
    values = np.array([2**53 + 1, 3, 2**60 + 1, 5], dtype=dtype)
    df = pd.DataFrame({"g": [1, 1, 2, 2], "v": values})
    q = df.lazy().select(make(col("v")).alias("x"))
    for physical in (False, True):
        with tm.assert_produces_warning(None, raise_on_extra_warnings=False):
            got = q.collect(use_physical_planner=physical)["x"]
        assert {int(x) for x in got.dropna()} <= {int(x) for x in values}
