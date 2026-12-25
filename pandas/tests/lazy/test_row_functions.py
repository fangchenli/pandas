"""Roots, logarithms, and months of times, in both evaluators."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col

pytest.importorskip("pyarrow")

NAMES = ["sqrt", "exp", "log", "log2", "log10", "log1p", "floor", "ceil"]


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize(
    "dtype",
    [
        "float64",
        "float32",
        "Float64",
        "double[pyarrow]",
        "int64",
        "int32",
        "Int64",
        "int64[pyarrow]",
    ],
)
@pytest.mark.parametrize("physical", [True, False])
def test_functions_of_numbers(name, dtype, physical):
    values = [4, 0, 9, 1]
    if "f" in dtype.lower() or "d" in dtype:
        values = [4, 2.5, 0.0, 9, 1]
    df = pd.DataFrame({"x": pd.Series(values, dtype=dtype)})
    if dtype not in ("int64", "int32"):
        df.loc[len(df)] = [None]
    query = df.lazy(getattr(col("x"), name)().alias("x"))
    result = query.collect(use_physical_planner=physical)["x"]
    assert result.dtype == query.schema["x"].to_pandas_dtype()

    missing = df["x"].isna()
    with np.errstate(divide="ignore"):
        expected = getattr(np, name)(df["x"].astype("float64").to_numpy())
    tm.assert_series_equal(result.isna(), missing)
    tm.assert_almost_equal(
        result[~missing].to_numpy(dtype="float64"), expected[~missing], rtol=1e-6
    )
    if name in ("floor", "ceil"):
        assert result.dtype == dtype


TIMES = ["2024-01-31 05:00", None, "2024-05-03", "1965-12-01 23:59:59.5", "2023-02-28"]
STARTS = {
    "month": ["2024-01-01", None, "2024-05-01", "1965-12-01", "2023-02-01"],
    "quarter": ["2024-01-01", None, "2024-04-01", "1965-10-01", "2023-01-01"],
    "year": ["2024-01-01", None, "2024-01-01", "1965-01-01", "2023-01-01"],
    "end": ["2024-01-31", None, "2024-05-31", "1965-12-31", "2023-02-28"],
}


@pytest.mark.parametrize("unit", list(STARTS))
@pytest.mark.parametrize(
    "dtype",
    [
        "datetime64[us]",
        "datetime64[s]",
        "datetime64[ns]",
        "datetime64[us, Europe/Paris]",
        "timestamp[us][pyarrow]",
    ],
)
@pytest.mark.parametrize("physical", [True, False])
def test_months_of_times(unit, dtype, physical):
    def times(texts):
        parsed = pd.to_datetime(pd.Series(texts, name="t"), format="ISO8601")
        parsed = parsed.astype("datetime64[us]")
        if "Paris" in dtype:
            return parsed.dt.tz_localize("Europe/Paris")
        return parsed.astype(dtype)

    df = pd.DataFrame({"t": times(TIMES)})
    dt = col("t").dt
    expr = dt.month_end() if unit == "end" else dt.truncate(unit)
    query = df.lazy(expr.alias("t"))
    result = query.collect(use_physical_planner=physical)["t"]
    assert query.schema["t"].to_pandas_dtype() == dtype
    tm.assert_series_equal(result, times(STARTS[unit]))


def test_a_unit_that_is_not_known():
    with pytest.raises(ValueError, match="unit"):
        col("t").dt.truncate("week")
