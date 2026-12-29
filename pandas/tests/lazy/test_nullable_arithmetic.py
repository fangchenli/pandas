"""Arithmetic and comparisons of nullable (``Int64``, ``Float32``, ...) columns, and
constants of NumPy's types or missing ones beside any column, against eager pandas."""

import operator

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    lit,
    scan,
)

pytest.importorskip("pyarrow")

ARITHMETIC = [
    operator.add,
    operator.sub,
    operator.mul,
    operator.truediv,
    operator.floordiv,
    operator.mod,
    operator.pow,
]
COMPARISONS = [
    operator.eq,
    operator.ne,
    operator.lt,
    operator.le,
    operator.gt,
    operator.ge,
]
TYPES = ["Int8", "Int64", "UInt8", "UInt64", "Float32", "Float64"]


def values_of(dtype, turned=False):
    if dtype.startswith("F"):
        values = [0.1, -0.7, 0, 1.3, 1e10, None, 5, np.inf, 0.3]
    elif dtype.startswith("U"):
        values = [3, 7, 0, 1, 100, None, 5, 2, 200]
    else:
        values = [3, -7, 0, 1, 100, None, 5, 2, 7]
    return pd.array(values[::-1] if turned else values, dtype=dtype)


def check(df, op, *names, of=None):
    """``op`` of the columns ``names`` (and the constant ``of``) as eager does it."""
    others = [] if of is None else [of]
    expr = op(*map(col, names), *others)
    try:
        with np.errstate(all="ignore"):
            expected = op(*(df[name] for name in names), *others)
    except (OverflowError, ValueError) as err:
        with pytest.raises(type(err)):
            df.lazy().select(expr.alias("r")).collect()
        return
    result = df.lazy().select(expr.alias("r")).collect()["r"]
    if result.dtype != expected.dtype:
        # eager gives a float where a value was divided by zero; the plan says an
        # integer, or the width of the column
        assert op in (operator.floordiv, operator.mod)
        assert expected.dtype == "Float64"
        assert result.dtype.kind in "iuf"
        expected = expected.astype("Float64").astype(result.dtype)
    tm.assert_series_equal(result, expected.rename("r"), check_exact=True)


@pytest.mark.filterwarnings("ignore:invalid value:RuntimeWarning")
@pytest.mark.parametrize("op", ARITHMETIC + COMPARISONS)
@pytest.mark.parametrize("dtype", TYPES)
def test_two_columns(op, dtype):
    for other in TYPES:
        df = pd.DataFrame({"a": values_of(dtype), "b": values_of(other, True)})
        check(df, op, "a", "b")


@pytest.mark.filterwarnings("ignore:invalid value:RuntimeWarning")
@pytest.mark.parametrize("op", ARITHMETIC + COMPARISONS)
@pytest.mark.parametrize("dtype", TYPES)
@pytest.mark.parametrize(
    "value", [0, 1, -1, 2, 300, 0.0, 0.1, 0.7, -2.5, np.inf, np.nan]
)
def test_column_and_constant(op, dtype, value):
    df = pd.DataFrame({"a": values_of(dtype)})
    check(df, op, "a", of=value)
    if op not in (operator.floordiv, operator.mod):
        check(df, lambda a: op(value, a), "a")


@pytest.mark.parametrize("op", ARITHMETIC)
@pytest.mark.parametrize(
    "value",
    [np.int64(1), np.int64(2), np.int8(2), np.float32(0.5), np.float64(2.5)],
)
@pytest.mark.parametrize(
    "dtype", ["int16", "float32", "Int16", "Float32", "int16[pyarrow]"]
)
def test_numpy_number_does_not_widen_a_column(op, value, dtype):
    if op is operator.mod and dtype.endswith("[pyarrow]"):
        pytest.skip("eager has no % of Arrow columns")
    df = pd.DataFrame({"a": pd.array([1, 2, 5], dtype=dtype)})
    check(df, op, "a", of=value)
    result = df.lazy().select(op(lit(value), col("a")).alias("r")).collect()["r"]
    tm.assert_series_equal(result, op(value, df["a"]).rename("r"))


def test_whole_column_aggregate_beside_a_narrow_column():
    # (eager wraps around: 100 + 103 as Int8 is -53)
    df = pd.DataFrame({"a": pd.array([100, 3, None], dtype="Int8")})
    result = df.lazy().select((col("a") + col("a").sum()).alias("r")).collect()
    expected = pd.DataFrame({"r": pd.array([203, 106, None], dtype="Int64")})
    tm.assert_frame_equal(result, expected)


@pytest.mark.parametrize("op", COMPARISONS)
@pytest.mark.parametrize("value", [0.1, 0.7, 1.3, np.float64(0.1), np.float32(0.7)])
@pytest.mark.parametrize("backend", ["numpy_nullable", "pyarrow", None])
def test_filter_of_single_precision(op, value, backend, tmp_path):
    path = tmp_path / "f.parquet"
    pd.DataFrame({"f": np.array([0.1, 0.7, np.nan, 1.3], "float32")}).to_parquet(path)
    options = {} if backend is None else {"dtype_backend": backend}
    df = pd.read_parquet(path, **options)
    expected = df[op(df["f"], value).fillna(False).astype(bool)]
    for source in (df.lazy(), scan(path, **options)):
        result = source.filter(op(col("f"), value)).collect()
        tm.assert_frame_equal(
            result.reset_index(drop=True), expected.reset_index(drop=True)
        )


@pytest.mark.parametrize("missing", [None, pd.NA])
@pytest.mark.parametrize(
    "dtype", ["Int8", "Float32", "int64[pyarrow]", "string", "str", "boolean"]
)
def test_missing_constant_in_a_sum(dtype, missing):
    value = "1" if dtype.startswith("str") else True if dtype == "boolean" else 1
    df = pd.DataFrame({"a": pd.array([value, value], dtype=dtype)})
    expected = pd.DataFrame({"r": pd.array([None, None], dtype=dtype)})
    for expr in (col("a") + missing, missing + col("a")):
        result = df.lazy().select(expr.alias("r")).collect()
        tm.assert_frame_equal(result, expected)


@pytest.mark.parametrize("op", COMPARISONS)
@pytest.mark.parametrize("dtype", ["int64", "float64"])
def test_comparison_with_na(op, dtype):
    df = pd.DataFrame({"a": np.array([1, 2], dtype)})
    result = df.lazy().select(op(col("a"), pd.NA).alias("r")).collect()["r"]
    tm.assert_series_equal(result, op(df["a"], pd.NA).rename("r"))


def test_large_integers_times_a_fraction():
    df = pd.DataFrame({"a": pd.array([2**60 + 1, None], dtype="Int64")})
    check(df, operator.mul, "a", of=2.5)
    check(df, operator.floordiv, "a", of=2.5)
