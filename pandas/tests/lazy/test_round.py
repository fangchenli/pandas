"""Rounding with halves away from zero, as in SQL."""

from decimal import Decimal

import numpy as np
import pyarrow as pa
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    sql,
)

VALUES = [0.5, -0.5, 1.5, 2.5, -2.5, 0.49999999999999994, 2.0**52 + 1, 0.125, -1234.5]
VALUES += [35.0, -45.0, 1e300, np.inf, -np.inf, np.nan, 0.0]


def _away(value, decimals):
    if not np.isfinite(value):
        return value
    scale = 10.0 ** abs(decimals)
    size = abs(value) * scale if decimals > 0 else abs(value) / scale
    whole = np.floor(size)
    whole += size - whole >= 0.5
    return np.copysign(whole / scale if decimals > 0 else whole * scale, value)


@pytest.mark.parametrize("physical", [True, False])
@pytest.mark.parametrize("decimals", [0, 1, 2, -1])
@pytest.mark.parametrize(
    "dtype",
    [
        *("float64", "float32", "Float64", "double[pyarrow]"),
        *("int64", "Int64", "int64[pyarrow]"),
    ],
)
def test_half_away_from_zero(dtype, decimals, physical):
    values = [5, -5, 15, 24, -26, 0] if "int" in dtype.lower() else VALUES
    column = pd.Series(values, dtype="float64")
    if dtype == "float32":
        column = column[column.abs() != 1e300]
    if dtype not in ("float64", "float32", "int64"):
        column = column.where(column != 35, None)
    df = pd.DataFrame({"x": column.astype(dtype)})
    query = df.lazy(col("x").round(decimals, "half_away_from_zero").alias("x"))
    result = query.collect(use_physical_planner=physical)["x"]
    assert result.dtype == query.schema["x"].to_pandas_dtype()
    if dtype != "float32":
        numbers = df["x"].to_numpy(dtype="float64", na_value=np.nan)
        expected = [_away(value, decimals) for value in numbers]
        got = result.to_numpy(dtype="float64", na_value=np.nan)
        tm.assert_numpy_array_equal(got, np.array(expected, dtype="float64"))


def test_long_column():
    x = np.random.default_rng(3).normal(size=1_200_000) * 100
    df = pd.DataFrame({"x": x, "y": pd.array(x, dtype="double[pyarrow]")})
    exprs = [col(c).round(1, "half_away_from_zero").alias(c) for c in df]
    result = df.lazy(*exprs).collect()
    expected = np.copysign(np.floor(np.abs(x) * 10 + 0.5) / 10, x)
    tm.assert_numpy_array_equal(result["x"].to_numpy(), expected)
    tm.assert_numpy_array_equal(result["y"].to_numpy(), expected)


def test_decimals():
    pytest.importorskip("sqlglot")
    values = pa.array([Decimal("0.125"), Decimal("-2.500"), None])
    df = pd.DataFrame({"x": pd.arrays.ArrowExtensionArray(values)})
    result = sql("select round(x, 2) as two, round(x) as whole from df", {"df": df})
    result = result.collect()
    assert result["two"].tolist()[:2] == [0.13, -2.5]
    assert result["whole"].tolist()[:2] == [-0.0, -3]


def test_unknown_mode():
    with pytest.raises(ValueError, match="mode is half_to_even"):
        col("x").round(1, "up")


@pytest.mark.parametrize("dialect", ["duckdb", "postgres"])
@pytest.mark.parametrize("decimals", [0, 2, -1])
def test_as_sql(dialect, decimals):
    duckdb = pytest.importorskip("duckdb")
    df = pd.DataFrame({"x": [*VALUES[:-5], 0.0, 0.004999, -7.125]})
    query = df.lazy(col("x").round(decimals, "half_away_from_zero").alias("x"))
    # (DuckDB has the functions of both)
    result = duckdb.sql(query.to_query({"df": df}, dialect=dialect)).df()
    tm.assert_frame_equal(result, query.collect(), rtol=1e-15)
