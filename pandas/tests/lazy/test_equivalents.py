"""Calls computed as other calls (pandas/lazy/equivalents.py)."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    coalesce,
    col,
    lit,
    when,
)

pa = pytest.importorskip("pyarrow")

REFERENCE = {"optimize": False, "use_physical_planner": False}


def _frame(storage, n=60):
    rng = np.random.default_rng(3)
    times = pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 99, n), "D")
    frame = pd.DataFrame(
        {
            "g": rng.choice([1.0, 2.0, 3.0, np.nan], n),
            "i": rng.integers(0, 9, n),
            "u": rng.integers(0, 9, n).astype("uint8"),
            "f": rng.integers(1, 9, n) / 2,
            "b": rng.random(n) < 0.5,
            "t": times,
            "s": rng.choice(["a", "b", "c"], n),
        }
    )
    if storage == "numpy":
        return frame
    kinds = {"na": "numpy_nullable", "arrow": "pyarrow"}
    values = frame.drop(columns="g").convert_dtypes(dtype_backend=kinds[storage])
    values["f"] = values["f"].astype(
        "Float64" if storage == "na" else "double[pyarrow]"
    )
    values = values.mask(pd.Series(rng.random(n) < 0.2))
    return values.assign(g=frame["g"])


@pytest.mark.parametrize("storage", ["numpy", "na", "arrow"])
@pytest.mark.parametrize("periods", [1, 2, -1])
@pytest.mark.parametrize("column", ["i", "u", "f", "b", "t", "s"])
def test_shift_within_groups(storage, column, periods):
    frame = _frame(storage)
    calls = {"shift": col(column).shift(periods)}
    if column != "s" and (column, storage) != ("u", "arrow"):
        # (Arrow raises for the difference of unsigned integers below zero)
        calls["diff"] = col(column).diff(periods)
    if column in ("i", "u", "f"):
        calls["pct_change"] = col(column).pct_change(periods)
        calls["filled"] = col(column).shift(periods, fill_value=5)
    grouped = [call.over("g").alias(name) for name, call in calls.items()]
    query = frame.lazy().with_columns(*grouped)
    result = query.collect()
    tm.assert_frame_equal(result, query.collect(**REFERENCE))
    # group by group, as the functions without ``over``
    for _, rows in frame.groupby("g"):
        alone = (
            rows.lazy()
            .select(*(call.alias(name) for name, call in calls.items()))
            .collect()
        )
        got = result.loc[rows.index, alone.columns].reset_index(drop=True)
        tm.assert_frame_equal(got, alone, check_dtype=False)
    assert result.loc[frame["g"].isna(), "shift"].isna().all()


@pytest.mark.parametrize("function", ["shift", "diff"])
def test_shift_over_all_rows(function):
    frame = _frame("numpy")
    call = getattr(col("i"), function)()
    query = frame.lazy().select(call.over("g").alias("grouped"), call.alias("plain"))
    result = query.filter(col("plain").is_not_null()).collect()
    assert len(result) == len(frame) - 1


@pytest.mark.parametrize("storage", ["na", "arrow"])
def test_integers_and_fractions(storage):
    kinds = {"na": ("Int64", "Float64"), "arrow": ("int64[pyarrow]", "double[pyarrow]")}
    whole, fraction = kinds[storage]
    frame = pd.DataFrame(
        {
            "m": pd.array([1, None, None], whole),
            "x": pd.array([0.5, 1.5, None], fraction),
            "f": [0.5, 1.5, np.nan],
        }
    )
    query = frame.lazy().select(
        coalesce(col("m"), col("x")).alias("mx"),
        coalesce(col("x"), col("m")).alias("xm"),
        coalesce(col("m"), col("f")).alias("mf"),
        coalesce(col("m"), lit(2.5)).alias("constant"),
        coalesce(col("m"), col("x"), lit(7)).alias("three"),
        col("m").fill_null(col("x")).alias("filled"),
    )
    result = query.collect()
    tm.assert_frame_equal(result, query.collect(**REFERENCE))
    values = result.astype("float64").fillna(-1.0)
    assert values["mx"].tolist() == [1.0, 1.5, -1.0]
    assert values["xm"].tolist() == [0.5, 1.5, -1.0]
    assert values["mf"].tolist() == [1.0, 1.5, -1.0]
    assert values["constant"].tolist() == [1.0, 2.5, 2.5]
    assert values["three"].tolist() == [1.0, 1.5, 7.0]
    assert values["filled"].tolist() == [1.0, 1.5, -1.0]
    assert dict(result.dtypes) == {
        name: dtype.to_pandas_dtype() for name, dtype in query.schema.fields.items()
    }


@pytest.mark.parametrize("dtype", ["str", "string", "string[pyarrow]"])
@pytest.mark.parametrize("function", ["rank", "dense_rank"])
def test_rank_of_text_within_groups(dtype, function):
    text = pd.ArrowDtype(pa.string()) if dtype == "string[pyarrow]" else dtype
    frame = pd.DataFrame({"g": [1, 1, 2, 1], "s": ["b", "a", None, "b"]})
    query = (
        frame.astype({"s": text})
        .lazy()
        .select(getattr(col("s"), function)().over("g").alias("r"))
    )
    result = query.collect()
    tm.assert_frame_equal(result, query.collect(**REFERENCE))
    assert result["r"].astype("float64").fillna(0).tolist() == [2.0, 1.0, 0.0, 2.0]


@pytest.mark.parametrize("storage", ["numpy", "na", "arrow"])
def test_default_of_lag_only_where_no_row_is(storage):
    # a missing value of the row before stays missing
    values = {
        "numpy": np.array([1.0, np.nan, 3.0]),
        "na": pd.array([1, None, 3], "Int64"),
        "arrow": pd.array([1, None, 3], "int64[pyarrow]"),
    }
    frame = pd.DataFrame({"g": [1, 1, 1], "x": values[storage]})
    query = frame.lazy().select(
        col("x").lag(1, default=9).over("g").alias("grouped"),
        col("x").lag(1, default=9).alias("before"),
        col("x").lead(1, default=9).over("g").alias("after"),
    )
    result = query.collect()
    tm.assert_frame_equal(result, query.collect(**REFERENCE))
    assert result["grouped"].fillna(-1).tolist() == [9, 1, -1]
    assert result["before"].fillna(-1).tolist() == [9, 1, -1]
    assert result["after"].fillna(-1).tolist() == [-1, 3, 9]
    assert (result.dtypes == frame["x"].dtype).all()


@pytest.mark.parametrize("constant", ["column", "both", "none"])
@pytest.mark.parametrize("kind", ["timedelta", "datetime"])
def test_when_of_times_and_constants(kind, constant):
    day = pd.Timedelta(days=1)
    start = day if kind == "timedelta" else pd.Timestamp("2024-01-01")
    column = pd.Series([start, start + day, pd.NaT]).astype(f"{kind}64[us]")
    frame = pd.DataFrame({"i": [1, 2, 3], "t": column})
    last = {"column": col("t"), "both": lit(start), "none": lit(None)}[constant]
    query = frame.lazy().select(
        when(col("i") > 1).then(lit(start - day)).otherwise(last).alias("a"),
        when(col("i") > 1).then(col("t")).otherwise(lit(start)).alias("b"),
    )
    result = query.collect()
    tm.assert_frame_equal(result, query.collect(**REFERENCE))
    assert result["b"].dtype == column.dtype
    assert result["a"].dtype.kind == column.dtype.kind


def test_when_of_constants_with_a_time_zone():
    first = pd.Timestamp("2024-01-01", tz="Europe/Berlin")
    frame = pd.DataFrame({"i": [1, 2]})
    query = frame.lazy().select(
        when(col("i") > 1).then(lit(first)).otherwise(lit(first)).alias("t")
    )
    assert query.collect()["t"].tolist() == [first, first]
