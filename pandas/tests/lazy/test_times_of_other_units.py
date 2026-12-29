"""Constants of time that a column's unit cannot hold: too fine or out of range."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    scan,
    when,
)

pa = pytest.importorskip("pyarrow")

TIMES = [
    "1999-12-31",
    "2000-01-01",
    "2000-01-01T00:00:00.5",
    "2000-01-01T00:00:00.000000001",
    "2100-01-01",
    "NaT",
]


def _frame(kind, unit, storage):
    values = np.array(TIMES, "M8[ns]").astype(f"M8[{unit}]")
    if kind == "m":
        values = values - np.datetime64("2000-01-01", unit)
    x = pd.Series(values)
    held = [None if v is pd.NaT else v for v in x]
    if storage == "arrow":
        type_ = pa.timestamp(unit) if kind == "M" else pa.duration(unit)
        x = x.astype(pd.ArrowDtype(type_))
    return pd.DataFrame({"x": x, "i": range(len(x))}), held


def _constants(kind):
    if kind == "M":
        return [pd.Timestamp("1600-01-01"), *map(pd.Timestamp, TIMES[1:5])]
    long = np.timedelta64(-146097 * 86400, "s")
    return [pd.Timedelta(v) for v in (long, "0s", "0.5s", "1ns", "36525D")]


@pytest.mark.parametrize("source", ["memory", "file"])
@pytest.mark.parametrize("storage", ["numpy", "arrow"])
@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
@pytest.mark.parametrize("kind", ["M", "m"])
def test_filters(kind, unit, storage, source, tmp_path):
    df, held = _frame(kind, unit, storage)
    if source == "file":
        # (one row in each group: their statistics rule most of them out)
        path = tmp_path / "x.parquet"
        df.to_parquet(path, row_group_size=1)
        backend = {"dtype_backend": "pyarrow"} if storage == "arrow" else {}
        lazy = scan(path, **backend)
    else:
        lazy = df.lazy()
    x = col("x")
    zero = _constants(kind)[1]
    for c in _constants(kind):
        cases = {
            "==": (x == c, lambda v, c=c: v == c),
            "<": (x < c, lambda v, c=c: v < c),
            "<=": (x <= c, lambda v, c=c: v <= c),
            ">": (x > c, lambda v, c=c: v > c),
            "reflected": (c <= x, lambda v, c=c: v >= c),
            "between": (x.between(zero, c), lambda v, c=c: zero <= v <= c),
            "isin": (x.isin([c]), lambda v, c=c: v == c),
            "isin two": (x.isin([c, zero]), lambda v, c=c: v in (c, zero)),
        }
        for name, (condition, keeps) in cases.items():
            expected = [i for i, v in enumerate(held) if v is not None and keeps(v)]
            result = lazy.filter(condition).select("i").collect()["i"]
            assert result.tolist() == expected, (name, c)
        missing = [i for i, v in enumerate(held) if v is None or v == c]
        result = lazy.filter(x.isin([c, pd.NaT])).select("i").collect()["i"]
        assert result.tolist() == missing, c


def test_columns_of_two_units():
    a = pd.Series(np.array(["2000", "2100", "NaT"], "M8[ns]"))
    b = pd.Series(np.array(["1600", "2500", "2000"], "M8[s]"))
    result = (
        pd.DataFrame({"a": a, "b": b}).lazy().select((col("a") < col("b")).alias("x"))
    )
    assert result.collect()["x"].tolist() == [False, True, False]


def test_missing_times_filled_from_a_finer_column():
    a = pd.Series(np.array(["2000", "NaT"], "M8[s]"))
    b = pd.Series(np.array(["2001", "2000-01-01T00:00:00.5"], "M8[ms]"))
    result = (
        pd.DataFrame({"a": a, "b": b})
        .lazy()
        .select(col("a").fill_null(col("b")).alias("a"))
    )
    expected = pd.Series(np.array(["2000", "2000-01-01T00:00:00.5"], "M8[ms]"))
    tm.assert_series_equal(result.collect()["a"], expected, check_names=False)


@pytest.mark.parametrize(
    "value",
    [
        col("a").fill_null(pd.Timestamp("1600-01-01")),
        when(col("i") > 0).then(col("a")).otherwise(pd.Timestamp("1600-01-01")),
    ],
    ids=["fill_null", "when"],
)
@pytest.mark.filterwarnings("ignore:.*fill value:FutureWarning")
@pytest.mark.filterwarnings("ignore:.*fill value:DeprecationWarning")
def test_a_time_that_the_result_cannot_hold_raises(value):
    a = pd.Series(np.array(["2000", "NaT"], "M8[ns]"))
    query = pd.DataFrame({"a": a, "i": [0, 1]}).lazy().select(value.alias("x"))
    with pytest.raises((OverflowError, pd.errors.OutOfBoundsDatetime)):
        query.collect()
