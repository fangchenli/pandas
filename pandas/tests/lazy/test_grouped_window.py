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
    expected = query.collect(use_physical_planner=False)["r"]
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


ROLLING = [
    "rolling_sum",
    "rolling_mean",
    "rolling_min",
    "rolling_max",
    "rolling_std",
    "rolling_var",
    "rolling_count",
    "rolling_median",
]


def _eager_rolling(df, value, keys, function, window, min_periods):
    """Eager pandas' ``groupby(keys).rolling(window)`` back in row order."""
    rolled = getattr(
        df[value]
        .astype(float)
        .groupby([df[k] for k in keys], sort=False)
        .rolling(window, min_periods=min_periods),
        function.removeprefix("rolling_"),
    )()
    out = np.full(len(df), np.nan)
    out[rolled.index.get_level_values(-1)] = rolled.to_numpy()
    return pd.Series(out, name="r")


@pytest.mark.parametrize("function", ROLLING)
@pytest.mark.parametrize("value", ["i64", "f64", "f32", "b"])
@pytest.mark.parametrize("keys", [["k_int"], ["k_whole"], ["k_int", "k_bool"]])
@pytest.mark.parametrize(("window", "min_periods"), [(3, None), (5, 2), (1, 1), (4, 0)])
def test_rolling_over_groups_matches_eager(function, value, keys, window, min_periods):
    # rows of a group in row order, results in the rows' own order, a row
    # whose key is missing missing; the floats are eager's (one kernel call
    # over the rows group after group, state restarting at each group)
    df = _frame(n=1_500)
    df.loc[::97, "f64"] = np.inf
    expr = getattr(col(value), function)(window, min_periods=min_periods)
    query = df.lazy().select(expr.over(keys).alias("r"))
    expected = _eager_rolling(df, value, keys, function, window, min_periods)
    for physical in (False, True):
        with tm.assert_produces_warning(None, raise_on_extra_warnings=False):
            got = query.collect(use_physical_planner=physical)["r"]
        tm.assert_series_equal(got, expected, check_exact=True)


@pytest.mark.parametrize("function", ["ffill", "bfill"])
@pytest.mark.parametrize("limit", [None, 1, 3])
@pytest.mark.parametrize("value", ["i64", "f64", "f32", "t", "s"])
@pytest.mark.parametrize("keys", [["k_int"], ["k_whole"], ["k_int", "k_bool"]])
def test_fills_over_groups_match_eager(function, limit, value, keys):
    df = _frame(n=1_500)
    rng = np.random.default_rng(6)
    df["t"] = pd.to_datetime(rng.integers(0, 10**9, len(df)), unit="s")
    df.loc[rng.random(len(df)) < 0.3, "t"] = pd.NaT
    df["s"] = pd.array(rng.choice(["x", "y", None], len(df)), dtype="str")
    expr = getattr(col(value), function)(limit=limit).over(keys)
    query = df.lazy().select(expr.alias("r"))
    grouped = df[value].groupby([df[k] for k in keys], sort=False)
    expected = getattr(grouped, function)(limit=limit).rename("r")
    for physical in (False, True):
        with tm.assert_produces_warning(None, raise_on_extra_warnings=False):
            got = query.collect(use_physical_planner=physical)["r"]
        tm.assert_series_equal(got, expected, check_exact=True)


@pytest.mark.parametrize("function", ["rolling_mean", "rolling_std", "ffill"])
@pytest.mark.parametrize("dtype", ["Int64", "Float64", "double[pyarrow]"])
def test_windows_over_groups_of_other_storage(function, dtype):
    # eager pandas answers (both evaluators agree)
    df = _frame(n=300)
    source = (
        df["i64"].astype(float).mask(df["f64"].isna())
        if dtype == "Int64"
        else df["f64"]
    )
    df["v"] = source.astype(dtype)
    make = (
        (lambda c: c.ffill())
        if function == "ffill"
        else (lambda c: getattr(c, function)(3))
    )
    _check(df, make(col("v")).over("k_int"))


def test_rolling_and_fills_over_groups_do_not_fall_back():
    df = _frame(seed=7)
    with tm.assert_produces_warning(None):
        for function in ROLLING:
            expr = getattr(col("f64"), function)(4, min_periods=2).over("k_int")
            df.lazy().select(expr.alias("r")).collect(use_physical_planner=True)
        for function in ("ffill", "bfill"):
            expr = getattr(col("f64"), function)(limit=2).over(["k_int", "k_bool"])
            df.lazy().select(expr.alias("r")).collect(use_physical_planner=True)


def test_rolling_window_eager_refuses_falls_back():
    df = _frame(n=50)
    assert (
        W.grouped_window(
            "rolling_sum",
            df["f64"].to_numpy(),
            [df["k_int"].to_numpy()],
            options={"window": 2, "min_periods": 3},
        )
        is None
    )


@pytest.mark.parametrize("ddof", [0, 1, 2])
@pytest.mark.parametrize("function", ["std", "var"])
@pytest.mark.parametrize("use_physical_planner", [None, False])
def test_std_var_over_keep_ddof(function, ddof, use_physical_planner):
    # ``ddof`` was dropped: the windows gave ddof=1 whatever was asked
    df = pd.DataFrame({"k": [1, 1, 1, 2, 2], "v": [1.0, 2, 5, 3, 4]})
    stat = getattr(col("v"), function)(ddof=ddof)
    result = (
        df.lazy()
        .select(stat.over("k").alias("by_key"), stat.over().alias("whole"))
        .collect(use_physical_planner=use_physical_planner)
    )
    by_key = df.groupby("k")["v"].transform(function, ddof=ddof)
    whole = getattr(df["v"], function)(ddof=ddof)
    tm.assert_series_equal(result["by_key"], by_key, check_names=False)
    tm.assert_series_equal(
        result["whole"], pd.Series([whole] * len(df)), check_names=False
    )


SUMMARIES = {
    "median": (lambda c: c.median(), lambda g: g.transform("median")),
    "first": (lambda c: c.first(), lambda g: g.transform("first")),
    "last": (lambda c: c.last(), lambda g: g.transform("last")),
    "n_unique": (lambda c: c.n_unique(), lambda g: g.transform("nunique")),
    "quantile": (
        lambda c: c.quantile(0.25, interpolation="lower"),
        lambda g: g.transform("quantile", q=0.25, interpolation="lower"),
    ),
}


@pytest.mark.parametrize("function", list(SUMMARIES))
@pytest.mark.parametrize(
    "values",
    [
        pd.array([1.5, -0.0, 0.0, np.nan, 3.0, 1.5, 0.0, np.nan]),
        pd.array([3, 1, 1, 2, 3, 0, 1, 2]),
        pd.array([1, None, 2, 2, None, 1, 3, 3], dtype="Int64"),
        pd.array(["a", None, "b", "b", "a", None, "c", "a"], dtype="str"),
    ],
    ids=["float", "int", "Int64", "str"],
)
def test_partition_summaries(function, values):
    # median, first, last, n_unique and quantile had no ``over()`` form
    if values.dtype == "str" and function in ("median", "quantile"):
        pytest.skip("no median of text")
    make, eager = SUMMARIES[function]
    df = pd.DataFrame({"k": [1, 2, 1, 2, 2, 1, 3, 3], "v": values})
    query = df.lazy().select(
        make(col("v")).over("k").alias("by_key"), make(col("v")).over().alias("all")
    )
    result = query.collect(use_physical_planner=False)
    tm.assert_frame_equal(query.collect(), result)
    expected_by_key = eager(df.groupby("k", sort=False)["v"])
    expected_all = eager(df.groupby(np.zeros(len(df)), sort=False)["v"])
    tm.assert_series_equal(result["by_key"], expected_by_key, check_names=False)
    tm.assert_series_equal(result["all"], expected_all, check_names=False)
    planned = query._plan.resolve_schema()
    assert result["by_key"].dtype == planned["by_key"].to_pandas_dtype()


GROUP_AGGREGATES = {
    "std": lambda c: c.std(),
    "var": lambda c: c.var(),
    "median": lambda c: c.median(),
    "quantile": lambda c: c.quantile(0.3),
    "n_unique": lambda c: c.n_unique(),
    "first": lambda c: c.first(),
    "last": lambda c: c.last(),
    "sum": lambda c: c.sum(),
    "mean": lambda c: c.mean(),
    "min": lambda c: c.min(),
    "max": lambda c: c.max(),
    "count": lambda c: c.count(),
}


def _other_storage(df):
    """``_frame`` with nullable and Arrow value columns."""
    missing = df["f64"].isna()
    df = df.assign(
        m64=df["i64"].astype("Int64").mask(missing),
        a64=pd.array(df["i64"].mask(missing), dtype="int64[pyarrow]"),
        af=pd.array(df["f64"], dtype="double[pyarrow]"),
        at=pd.array(df["k_text"].mask(missing), dtype="string[pyarrow]"),
    )
    return df


def _fallbacks(query):
    from pandas.lazy.backends.convert import conversion_ledger

    with conversion_ledger() as ledger:
        got = query.collect()
    return got, ledger.fallbacks


@pytest.mark.parametrize("function", list(GROUP_AGGREGATES))
@pytest.mark.parametrize("value", ["f64", "i64", "m64", "a64", "af", "at"])
@pytest.mark.parametrize(
    "keys", [["k_int"], ["k_whole"], ["k_int", "k_bool"], ["k_text"]]
)
def test_partition_aggregates_on_group_kernels(function, value, keys):
    # a window the NumPy window kernels do not take (a summary, a nullable
    # or Arrow column) is the group-by's aggregate of each partition, put
    # at its rows
    if value == "at" and function in (
        "std",
        "var",
        "median",
        "quantile",
        "sum",
        "mean",
    ):
        pytest.skip("no such aggregate of text")
    df = _other_storage(_frame(n=2_000, seed=11))
    query = df.lazy().select(
        GROUP_AGGREGATES[function](col(value)).over(keys).alias("r")
    )
    got, fallbacks = _fallbacks(query)
    expected = query.collect(use_physical_planner=False)
    tm.assert_frame_equal(got, expected, check_exact=False, rtol=1e-12)
    assert fallbacks == []


@pytest.mark.parametrize(
    "make",
    [
        lambda: (col("f64") > 0).sum().over("k_int"),
        lambda: (
            col("k_whole").is_null().cast("int64").count().over(["k_int", "k_bool"])
        ),
        lambda: (col("i64") * 2 + 1).cum_sum().over("k_int"),
        lambda: (col("f64") - col("i64")).mean().over("k_text"),
        lambda: (col("i64") * 3).lag(1).over("k_int"),
        lambda: col("f64").row_number().over((col("k_int") % 4).alias("p")),
        lambda: col("f64").sum().over([col("k_int") % 4, "k_bool"]),
        lambda: (col("f64") * col("f64")).std().over("k_int"),
    ],
)
def test_windows_of_expressions(make):
    # a computed value or partition key was handed to eager pandas whole
    df = _frame(n=2_000, seed=12)
    query = df.lazy().select(make().alias("r"))
    got, fallbacks = _fallbacks(query)
    tm.assert_frame_equal(got, query.collect(use_physical_planner=False))
    assert fallbacks == []


def _running_frame(n=2_000, seed=13):
    rng = np.random.default_rng(seed)
    missing = rng.random(n) < 0.15
    ints = rng.integers(-1_000, 1_000, n)
    floats = rng.normal(size=n)
    key = rng.integers(0, 25, n).astype(float)
    key[rng.random(n) < 0.05] = np.nan
    times = pd.Series(pd.date_range("2020", periods=n, freq="min"))
    times[rng.random(n) < 0.05] = pd.NaT
    return pd.DataFrame(
        {
            "k": key,
            "k_text": pd.array(rng.choice(["a", "b", "c"], n), dtype="string[pyarrow]"),
            "m": pd.array(ints, dtype="Int64"),
            "ai": pd.array(np.where(missing, None, ints), dtype="int64[pyarrow]"),
            "af": pd.array(np.where(missing, None, floats), dtype="double[pyarrow]"),
            "at": pd.array(
                pd.date_range("2021", periods=n, freq="h"),
                dtype="timestamp[us][pyarrow]",
            ),
            "t": times,
            "td": pd.to_timedelta(rng.integers(0, 10**6, n), unit="s"),
        }
    ).assign(m=lambda d: d["m"].mask(missing))


RUNNING = {
    "cum_sum": lambda c: c.cum_sum(),
    "cum_min": lambda c: c.cum_min(),
    "cum_max": lambda c: c.cum_max(),
    "lag": lambda c: c.lag(1),
    "lead2": lambda c: c.lead(2),
}


@pytest.mark.parametrize("function", list(RUNNING))
@pytest.mark.parametrize("value", ["m", "ai", "af", "at", "t", "td"])
@pytest.mark.parametrize("keys", [["k"], ["k_text"]])
def test_running_and_shifts_of_other_columns(function, value, keys):
    # running statistics and lag / lead of nullable, Arrow and time columns
    # went to eager pandas
    if value in ("at", "t", "td") and function.startswith("cum"):
        pytest.skip("eager has no running sum of times; min / max stay eager")
    df = _running_frame()
    query = df.lazy().select(RUNNING[function](col(value)).over(keys).alias("r"))
    got, fallbacks = _fallbacks(query)
    tm.assert_frame_equal(got, query.collect(use_physical_planner=False))
    assert fallbacks == []


def test_arrow_float_with_nan_stays_with_eager():
    # NaN apart from a missing value: eager keeps both
    df = pd.DataFrame(
        {
            "k": [1, 1, 2, 2, 1],
            "v": pd.array([1.0, None, np.nan, 2.0, 3.0], dtype="double[pyarrow]"),
        }
    )
    for make in (lambda c: c.cum_sum(), lambda c: c.lag(1)):
        query = df.lazy().select(make(col("v")).over("k").alias("r"))
        got, _ = _fallbacks(query)
        tm.assert_frame_equal(got, query.collect(use_physical_planner=False))
