"""
Tests for pandas.lazy window functions.
"""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    lit,
)
from pandas.lazy.ir import Call


@pytest.mark.parametrize(
    "expr_func,expected_function",
    [
        (lambda: col("a").rank(), "rank"),
        (lambda: col("a").dense_rank(), "dense_rank"),
        (lambda: col("a").row_number(), "row_number"),
        (lambda: col("a").cum_sum(), "cum_sum"),
        (lambda: col("a").cum_min(), "cum_min"),
        (lambda: col("a").cum_max(), "cum_max"),
    ],
)
def test_window_function_ir(expr_func, expected_function):
    """Test that window function expressions produce correct IR."""
    expr = expr_func()
    assert isinstance(expr._ir, Call)
    assert expr._ir.function == expected_function


@pytest.mark.parametrize(
    "partition_by,expected_len",
    [
        (None, 0),
        ("group", 1),
        (["group1", "group2"], 2),
    ],
)
def test_over_partition_by(partition_by, expected_len):
    """Test .over() with different partition_by arguments."""
    if partition_by is None:
        expr = col("a").sum().over()
    else:
        expr = col("a").sum().over(partition_by)
    assert isinstance(expr._ir, Call)
    assert expr._ir.function == "window"
    assert len(expr._ir.kwargs["partition_by"]) == expected_len


def test_lag_ir():
    """Test lag() produces correct IR with n parameter."""
    expr = col("a").lag(2)
    assert isinstance(expr._ir, Call)
    assert expr._ir.function == "lag"
    assert expr._ir.kwargs["n"] == 2


def test_lead_ir():
    """Test lead() produces correct IR with n parameter."""
    expr = col("a").lead(3)
    assert isinstance(expr._ir, Call)
    assert expr._ir.function == "lead"
    assert expr._ir.kwargs["n"] == 3


class TestWindowAggregations:
    """Tests for window aggregations with .over()."""

    @pytest.fixture
    def sample_df(self):
        return pd.DataFrame(
            {
                "group": ["A", "A", "A", "B", "B", "B"],
                "value": [1, 2, 3, 10, 20, 30],
            }
        )

    def test_sum_over_global(self, sample_df):
        result = (
            sample_df.lazy()
            .with_columns(col("value").sum().over().alias("total"))
            .collect(use_physical_planner=False)
        )
        expected = sample_df.copy()
        expected["total"] = 66  # sum of all values
        tm.assert_frame_equal(result, expected)

    def test_sum_over_partition(self, sample_df):
        result = (
            sample_df.lazy()
            .with_columns(col("value").sum().over("group").alias("group_total"))
            .collect(use_physical_planner=False)
        )
        expected = sample_df.copy()
        expected["group_total"] = [6, 6, 6, 60, 60, 60]
        tm.assert_frame_equal(result, expected)

    def test_mean_over_partition(self, sample_df):
        result = (
            sample_df.lazy()
            .with_columns(col("value").mean().over("group").alias("group_mean"))
            .collect(use_physical_planner=False)
        )
        expected = sample_df.copy()
        expected["group_mean"] = [2.0, 2.0, 2.0, 20.0, 20.0, 20.0]
        tm.assert_frame_equal(result, expected)

    def test_min_over_partition(self, sample_df):
        result = (
            sample_df.lazy()
            .with_columns(col("value").min().over("group").alias("group_min"))
            .collect(use_physical_planner=False)
        )
        expected = sample_df.copy()
        expected["group_min"] = [1, 1, 1, 10, 10, 10]
        tm.assert_frame_equal(result, expected)

    def test_max_over_partition(self, sample_df):
        result = (
            sample_df.lazy()
            .with_columns(col("value").max().over("group").alias("group_max"))
            .collect(use_physical_planner=False)
        )
        expected = sample_df.copy()
        expected["group_max"] = [3, 3, 3, 30, 30, 30]
        tm.assert_frame_equal(result, expected)

    def test_count_over_partition(self, sample_df):
        result = (
            sample_df.lazy()
            .with_columns(col("value").count().over("group").alias("group_count"))
            .collect(use_physical_planner=False)
        )
        expected = sample_df.copy()
        expected["group_count"] = [3, 3, 3, 3, 3, 3]
        tm.assert_frame_equal(result, expected)


class TestWindowRankFunctions:
    """Tests for ranking window functions."""

    @pytest.fixture
    def sample_df(self):
        return pd.DataFrame(
            {
                "group": ["A", "A", "A", "B", "B", "B"],
                "value": [3, 1, 2, 30, 10, 20],
            }
        )

    def test_rank_global(self, sample_df):
        result = (
            sample_df.lazy()
            .with_columns(col("value").rank().over().alias("rank"))
            .collect(use_physical_planner=False)
        )
        expected = sample_df.copy()
        expected["rank"] = sample_df["value"].rank(method="min")
        tm.assert_frame_equal(result, expected)

    def test_rank_over_partition(self, sample_df):
        result = (
            sample_df.lazy()
            .with_columns(col("value").rank().over("group").alias("rank"))
            .collect(use_physical_planner=False)
        )
        expected = sample_df.copy()
        # Within A: 3->3, 1->1, 2->2
        # Within B: 30->3, 10->1, 20->2
        expected["rank"] = [3.0, 1.0, 2.0, 3.0, 1.0, 2.0]
        tm.assert_frame_equal(result, expected)

    def test_dense_rank_over_partition(self, sample_df):
        # Add ties for dense rank testing
        df = pd.DataFrame(
            {
                "group": ["A", "A", "A", "A"],
                "value": [1, 2, 2, 3],
            }
        )
        result = (
            df.lazy()
            .with_columns(col("value").dense_rank().over("group").alias("dense_rank"))
            .collect(use_physical_planner=False)
        )
        expected = df.copy()
        expected["dense_rank"] = [1.0, 2.0, 2.0, 3.0]
        tm.assert_frame_equal(result, expected)

    def test_row_number_over_partition(self, sample_df):
        result = (
            sample_df.lazy()
            .with_columns(col("value").row_number().over("group").alias("row_num"))
            .collect(use_physical_planner=False)
        )
        expected = sample_df.copy()
        # Row numbers within each group (0-indexed cumcount + 1)
        expected["row_num"] = [1, 2, 3, 1, 2, 3]
        tm.assert_frame_equal(result, expected)


@pytest.fixture
def lag_lead_df():
    return pd.DataFrame(
        {
            "group": ["A", "A", "A", "B", "B", "B"],
            "value": [1, 2, 3, 10, 20, 30],
        }
    )


@pytest.mark.parametrize(
    "func_name,expected",
    [
        ("lag", [pd.NA, 1, 2, 3, 10, 20]),
        ("lead", [2, 3, 10, 20, 30, pd.NA]),
    ],
)
def test_lag_lead_global(lag_lead_df, func_name, expected):
    """Test lag/lead over entire DataFrame (no partition)."""
    expr = getattr(col("value"), func_name)(1)
    result = (
        lag_lead_df.lazy()
        .with_columns(expr.over().alias("result"))
        .collect(use_physical_planner=False)
    )
    expected_df = lag_lead_df.copy()
    # Original value column is int64, so result should be Int64
    expected_df["result"] = pd.array(expected, dtype=pd.Int64Dtype())
    tm.assert_frame_equal(result, expected_df)


@pytest.mark.parametrize(
    "func_name,expected",
    [
        ("lag", [pd.NA, 1, 2, pd.NA, 10, 20]),
        ("lead", [2, 3, pd.NA, 20, 30, pd.NA]),
    ],
)
def test_lag_lead_over_partition(lag_lead_df, func_name, expected):
    """Test lag/lead over partition."""
    expr = getattr(col("value"), func_name)(1)
    result = (
        lag_lead_df.lazy()
        .with_columns(expr.over("group").alias("result"))
        .collect(use_physical_planner=False)
    )
    expected_df = lag_lead_df.copy()
    # Original value column is int64, so result should be Int64
    expected_df["result"] = pd.array(expected, dtype=pd.Int64Dtype())
    tm.assert_frame_equal(result, expected_df)


@pytest.mark.parametrize(
    "func_name,default,expected",
    [
        ("lag", 0, [0, 1, 2, 0, 10, 20]),
        ("lead", -1, [2, 3, -1, 20, 30, -1]),
    ],
)
def test_lag_lead_with_default(lag_lead_df, func_name, default, expected):
    """Integers stay integers: with a default nothing is missing."""
    expr = getattr(col("value"), func_name)(1, default=default)
    result = (
        lag_lead_df.lazy()
        .with_columns(expr.over("group").alias("result"))
        .collect(use_physical_planner=False)
    )
    expected_df = lag_lead_df.copy()
    expected_df["result"] = expected
    tm.assert_frame_equal(result, expected_df)


def test_lag_n2(lag_lead_df):
    """Test lag with n=2."""
    result = (
        lag_lead_df.lazy()
        .with_columns(col("value").lag(2).over("group").alias("prev2"))
        .collect(use_physical_planner=False)
    )
    expected = lag_lead_df.copy()
    # Original value column is int64, so result should be Int64
    expected["prev2"] = pd.array(
        [pd.NA, pd.NA, 1, pd.NA, pd.NA, 10], dtype=pd.Int64Dtype()
    )
    tm.assert_frame_equal(result, expected)


def test_cum_sum_global():
    """Test cumulative sum over entire DataFrame."""
    df = pd.DataFrame(
        {
            "group": ["A", "A", "A", "B", "B", "B"],
            "value": [1, 2, 3, 10, 20, 30],
        }
    )
    result = (
        df.lazy()
        .with_columns(col("value").cum_sum().over().alias("running_total"))
        .collect(use_physical_planner=False)
    )
    expected = df.copy()
    expected["running_total"] = [1, 3, 6, 16, 36, 66]
    tm.assert_frame_equal(result, expected)


@pytest.mark.parametrize(
    "func_name,values,expected_result",
    [
        ("cum_sum", [1, 2, 3, 10, 20, 30], [1, 3, 6, 10, 30, 60]),
        ("cum_min", [3, 1, 2, 30, 10, 20], [3, 1, 1, 30, 10, 10]),
        ("cum_max", [1, 3, 2, 10, 30, 20], [1, 3, 3, 10, 30, 30]),
    ],
)
def test_cumulative_over_partition(func_name, values, expected_result):
    """Test cumulative functions over partition."""
    df = pd.DataFrame(
        {
            "group": ["A", "A", "A", "B", "B", "B"],
            "value": values,
        }
    )
    expr = getattr(col("value"), func_name)()
    result = (
        df.lazy()
        .with_columns(expr.over("group").alias("result"))
        .collect(use_physical_planner=False)
    )
    expected = df.copy()
    expected["result"] = expected_result
    tm.assert_frame_equal(result, expected)


class TestWindowMultiplePartitions:
    """Tests for window functions with multiple partition columns."""

    def test_sum_over_two_partitions(self):
        df = pd.DataFrame(
            {
                "region": ["East", "East", "East", "West", "West", "West"],
                "year": [2020, 2020, 2021, 2020, 2020, 2021],
                "sales": [100, 200, 300, 400, 500, 600],
            }
        )
        result = (
            df.lazy()
            .with_columns(
                col("sales").sum().over(["region", "year"]).alias("region_year_total")
            )
            .collect(use_physical_planner=False)
        )
        expected = df.copy()
        # East 2020: 100+200=300, East 2021: 300, West 2020: 400+500=900, West 2021: 600
        expected["region_year_total"] = [300, 300, 300, 900, 900, 600]
        tm.assert_frame_equal(result, expected)


class TestWindowTypeInference:
    """Tests for type inference of window functions."""

    def test_window_sum_type(self):
        from pandas.lazy.ir import FieldRef
        from pandas.lazy.type_inference import infer_expr_dtype
        from pandas.lazy.types import (
            LazyDtype,
            Schema,
        )

        schema = Schema({"a": LazyDtype("numeric", np.dtype("int64"), None, False)})
        # col("a").sum().over()
        inner = Call("sum", (FieldRef("a"),), is_aggregate=True)
        node = Call("window", (inner,), {"partition_by": ()})
        dtype = infer_expr_dtype(node, schema)
        assert dtype.category == "numeric"

    def test_rank_type(self):
        from pandas.lazy.ir import FieldRef
        from pandas.lazy.type_inference import infer_expr_dtype
        from pandas.lazy.types import (
            LazyDtype,
            Schema,
        )

        schema = Schema({"a": LazyDtype("numeric", np.dtype("int64"), None, False)})
        node = Call("rank", (FieldRef("a"),))
        dtype = infer_expr_dtype(node, schema)
        assert dtype.category == "numeric"

    def test_lag_preserves_type(self):
        from pandas.lazy.ir import FieldRef
        from pandas.lazy.type_inference import infer_expr_dtype
        from pandas.lazy.types import (
            LazyDtype,
            Schema,
        )

        schema = Schema({"a": LazyDtype("string", None, None, False)})
        node = Call("lag", (FieldRef("a"),), {"n": 1, "default": None})
        dtype = infer_expr_dtype(node, schema)
        assert dtype.category == "string"

    def test_cum_sum_type(self):
        from pandas.lazy.ir import FieldRef
        from pandas.lazy.type_inference import infer_expr_dtype
        from pandas.lazy.types import (
            LazyDtype,
            Schema,
        )

        schema = Schema({"a": LazyDtype("numeric", np.dtype("float64"), None, False)})
        node = Call("cum_sum", (FieldRef("a"),))
        dtype = infer_expr_dtype(node, schema)
        assert dtype.category == "numeric"


class TestRollingApply:
    @pytest.mark.parametrize("physical", [False, True])
    @pytest.mark.parametrize("min_periods", [None, 1])
    @pytest.mark.parametrize("column", ["v", "i"])
    def test_matches_eager(self, physical, min_periods, column):
        df = pd.DataFrame(
            {"v": [1.0, 2.0, np.nan, 4.0, 5.0, 6.0], "i": [1, 2, 3, 4, 5, 6]}
        )
        expr = col(column).rolling_apply(
            window=3, func=np.nansum, min_periods=min_periods
        )
        result = df.lazy(expr.alias("r")).collect(use_physical_planner=physical)
        expected = (
            df[column]
            .rolling(3, min_periods=min_periods)
            .apply(np.nansum, raw=True)
            .rename("r")
        )
        tm.assert_series_equal(result["r"], expected)

    @pytest.mark.parametrize("physical", [False, True])
    def test_error_in_function_is_raised(self, physical):
        # the function's error is the user's to see, as in eager rolling().apply
        # (the NumPy kernel used to turn it into NaN)
        df = pd.DataFrame({"v": [1.0, 2.0, 3.0, 4.0]})

        def bad(window):
            if window[-1] == 3.0:
                raise ValueError("boom")
            return window.sum()

        lazy = df.lazy(col("v").rolling_apply(window=2, func=bad).alias("r"))
        with pytest.raises(ValueError, match="boom"):
            lazy.collect(use_physical_planner=physical)


class TestRollingMatchesEager:
    """Every rolling statistic against ``Series.rolling``: values, as
    float64 in the column's storage, in both evaluators."""

    @pytest.mark.parametrize("physical", [False, True])
    @pytest.mark.parametrize("min_periods", [None, 1])
    @pytest.mark.parametrize("column", ["f", "i"])
    @pytest.mark.parametrize("storage", ["numpy", "masked", "arrow"])
    @pytest.mark.parametrize(
        "function",
        [
            "sum",
            "mean",
            "min",
            "max",
            "std",
            "var",
            "median",
            "count",
            "skew",
            "kurt",
            "rank",
            "quantile",
        ],
    )
    def test_rolling(self, function, storage, column, min_periods, physical):
        if storage == "arrow":
            pytest.importorskip("pyarrow")
        rng = np.random.default_rng(3)
        f = rng.normal(size=40).round(2)
        f[rng.random(40) < 0.15] = np.nan
        df = pd.DataFrame({"f": f, "i": rng.integers(-5, 5, 40)})
        if storage == "masked":
            df = df.astype({"f": "Float64", "i": "Int64"})
        elif storage == "arrow":
            df = df.convert_dtypes(dtype_backend="pyarrow")
        extra = {"quantile": 0.25} if function == "quantile" else {}
        expr = getattr(col(column), f"rolling_{function}")(
            window=4, min_periods=min_periods, **extra
        )
        result = df.lazy(expr.alias("r")).collect(use_physical_planner=physical)
        rolling = df[column].rolling(4, min_periods=min_periods)
        expected = getattr(rolling, function)(*extra.values()).rename("r")
        # eager's result is NumPy float64 whatever the storage; lazy keeps
        # the column's (lazy_dev/docs/EAGER_DIFFERENCES.md)
        target = {"masked": "Float64", "arrow": "double[pyarrow]"}.get(storage)
        if target:
            expected = expected.astype(target)
        tm.assert_series_equal(result["r"], expected)


@pytest.mark.parametrize("physical", [True, False])
@pytest.mark.parametrize("cast", [False, True])
def test_window_of_a_window(physical, cast):
    # a window (or a whole-column function) over a lag in partitions: the
    # lag comes back as an array, read as a column of the frame
    df = pd.DataFrame({"g": list("aabb"), "v": [1.0, 2.0, 3.0, 4.0]})
    lag = col("v").lag(1).over("g")
    if cast:
        lag = lag.cast(np.dtype("float64"))
    exprs = {
        "sum": lag.sum().over("g"),
        "rolling": lag.rolling_mean(2, min_periods=1).over("g"),
        "rank": lag.rank().over("g"),
        "cum_sum": lag.cum_sum().over("g"),
        "lag": lag.lag(1).over("g"),
        "whole": lag.cum_sum(),
    }
    got = (
        df.lazy()
        .select(*(e.alias(k) for k, e in exprs.items()))
        .collect(use_physical_planner=physical)
    )
    shifted = df.groupby("g")["v"].shift(1)
    expected = {
        "sum": [1.0, 1.0, 3.0, 3.0],
        "rolling": [np.nan, 1.0, np.nan, 3.0],
        "rank": [np.nan, 1.0, np.nan, 1.0],
        "cum_sum": [np.nan, 1.0, np.nan, 3.0],
        "lag": [np.nan] * 4,
        "whole": shifted.cumsum().tolist(),
    }
    for name, values in expected.items():
        tm.assert_numpy_array_equal(
            got[name].to_numpy(dtype="float64", na_value=np.nan),
            np.array(values),
            err_msg=name,
        )


CONSTANTS = {
    "integer": lit(5),
    "float": lit(0.5),
    "bool": lit(True),
    "text": lit("z"),
    "time": lit(pd.Timestamp("2020-01-01")),
    "duration": lit(pd.Timedelta(1, "h")),
    "missing": lit(None),
    "largest number": col("i").max(),
    "largest text": col("s").max(),
    "latest time": col("t").max(),
    "condition": col("i").max() > 2,
}
OF_GROUPS = ["sum", "count", "min", "max", "mean", "first", "last", "n_unique"]


@pytest.mark.parametrize("physical", [False, True])
@pytest.mark.parametrize("arrow", [False, True])
@pytest.mark.parametrize("constant", CONSTANTS)
@pytest.mark.parametrize("function", OF_GROUPS)
def test_window_over_a_constant(physical, constant, function, arrow):
    # raised: it is there in each row of a group, as in ``group_by().agg()``
    if (constant, function) in {
        *(("text", "mean"), ("largest text", "mean")),
        *(("time", "sum"), ("latest time", "sum")),
    }:
        pytest.skip("not defined")
    times = pd.to_datetime(["2020", "2021", None, "2019", None])
    df = pd.DataFrame({"k": [1, 1, 2, 1, 2], "i": range(5), "s": list("abcde")})
    df["t"] = times
    if arrow:
        df = df.convert_dtypes(dtype_backend="pyarrow")
    value = getattr(CONSTANTS[constant], function)()
    grouped = df.lazy().group_by("k").agg(value.alias("r"))
    expected = grouped.collect().set_index("k")["r"].reindex(df["k"].to_numpy())
    whole = df.lazy().agg(value.alias("r")).collect()["r"]
    result = (
        df.lazy()
        .select(value.over("k").alias("by"), value.over().alias("all"))
        .collect(use_physical_planner=physical)
    )
    tm.assert_series_equal(
        result["by"], expected.reset_index(drop=True), check_names=False
    )
    if constant != "missing":  # (typed otherwise by a frame's own ``agg``)
        assert result["all"].tolist() == whole.tolist() * 5


@pytest.mark.parametrize("physical", [False, True])
def test_running_window_over_a_constant(physical):
    df = pd.DataFrame({"k": [1, 1, 2, 1]})
    query = {
        "sum": lit(5).cum_sum().over("k"),
        "rank": lit(5).rank("max").over("k"),
        "lag": lit(5).lag(1).over("k"),
        "all": lit(5).cum_sum().over(),
        "share": col("k") / lit(1).sum().over("k"),
        "constant key": lit(5).sum().over(lit(1)),
    }
    lazy = df.lazy().select(*(e.alias(name) for name, e in query.items()))
    result = lazy.collect(use_physical_planner=physical)
    expected = pd.DataFrame(
        {
            "sum": [5, 10, 5, 15],
            "rank": [3.0, 3.0, 1.0, 3.0],
            "lag": pd.array([None, 5, None, 5], dtype="Int64"),
            "all": [5, 10, 15, 20],
            "share": [1 / 3, 1 / 3, 2.0, 1 / 3],
            "constant key": [20, 20, 20, 20],
        }
    )
    tm.assert_frame_equal(result, expected)


@pytest.mark.parametrize("physical", [False, True])
@pytest.mark.parametrize("backend", ["numpy_nullable", "pyarrow"])
@pytest.mark.parametrize("function", ["max", "mean", "count", "rank", "std"])
def test_window_of_all_rows_keeps_the_storage(physical, backend, function):
    df = pd.DataFrame({"i": [1, 2, 4], "t": pd.to_datetime(["2020", "2021", None])})
    df = df.convert_dtypes(dtype_backend=backend)
    for name in df:
        query = df.lazy().select(getattr(col(name), function)().over().alias("r"))
        result = query.collect(use_physical_planner=physical)
        assert result["r"].dtype == query.schema["r"].to_pandas_dtype()


@pytest.mark.parametrize("physical", [False, True])
def test_mean_of_a_constant_time(physical):
    # a number before
    time = pd.Timestamp("2020-01-01")
    lazy = pd.DataFrame({"a": [1, 2]}).lazy().select(lit(time).mean().alias("r"))
    assert lazy.collect(use_physical_planner=physical)["r"].tolist() == [time] * 2


@pytest.mark.parametrize("physical", [False, True])
@pytest.mark.parametrize("backend", ["numpy", "pyarrow"])
@pytest.mark.parametrize("function", ["mean", "median", "std", "min"])
@pytest.mark.parametrize("name", ["t", "d"])
def test_aggregate_of_all_times(physical, backend, function, name):
    # the kernels add up numbers only: an error before
    times = pd.to_datetime(["2020-01-01", "2020-01-04", None])
    df = pd.DataFrame({"t": times, "d": times - times[0]})
    if backend == "pyarrow":
        df = df.convert_dtypes(dtype_backend=backend)
    query = df.lazy().agg(getattr(col(name), function)().alias("r"))
    result = query.collect(use_physical_planner=physical)["r"]
    assert result.tolist() == [getattr(df[name], function)()]
    if physical:
        assert result.dtype == query.schema["r"].to_pandas_dtype()
