"""Statistics of columns and the shares of rows that filters keep
(optimize/cardinality.py)."""

import datetime

import numpy as np
import pytest

import pandas as pd
from pandas.lazy import (
    col,
    scan,
)
from pandas.lazy.optimize.cardinality import (
    as_number,
    compute_column_stats,
    estimate_selectivity,
)

pa = pytest.importorskip("pyarrow")

ROWS = 200_000
DAY = 86_400.0


def _days(kind):
    """A thousand days from 2020, each 200 times."""
    days = pd.Series(pd.Timestamp("2020-01-01") + pd.to_timedelta(range(1000), "D"))
    days = pd.concat([days] * (ROWS // 1000), ignore_index=True)
    if kind == "object":
        return days.dt.date
    if kind == "zoned":
        return days.dt.tz_localize("UTC").dt.tz_convert("Asia/Tokyo")
    if kind == "date32":
        return days.dt.date.astype(pd.ArrowDtype(pa.date32()))
    return days.astype(kind)


@pytest.mark.parametrize(
    "kind",
    ["datetime64[us]", "datetime64[ns]", "zoned", "date32", "object"]
    + [f"timestamp[{unit}][pyarrow]" for unit in ("ms", "us")],
)
@pytest.mark.parametrize("missing", [False, True])
def test_ranges_of_days(kind, missing):
    days = _days(kind)
    if missing:
        days = days.mask(np.arange(ROWS) % 4 == 0)
    stats = compute_column_stats(days)
    first = pd.Timestamp("2020-01-01").timestamp()
    assert stats.min_val == pytest.approx(first, abs=2 * DAY)
    assert stats.max_val == pytest.approx(first + 999 * DAY, abs=2 * DAY)
    assert 700 <= stats.ndv <= 1100
    assert stats.null_count == pytest.approx(ROWS / 4 if missing else 0, abs=2000)

    start, end = datetime.date(2020, 1, 1), datetime.date(2020, 4, 10)
    if kind == "zoned":
        start, end = (pd.Timestamp(day, tz="UTC") for day in (start, end))
    for test, share in [
        (col("d") < end, 0.1),
        (col("d") >= end, 0.9),
        ((col("d") >= start) & (col("d") <= end), 0.1),
        ((col("d") > end) & (col("d") < start), 0.001),
    ]:
        kept = estimate_selectivity(test._ir, {"d": stats}.get)
        assert kept == pytest.approx(share, abs=0.01)


@pytest.mark.parametrize("dtype", ["float64", "Int64", "Float32", "int64[pyarrow]"])
@pytest.mark.parametrize("rows", [2_000, ROWS])
def test_columns_with_missing_values(dtype, rows):
    values = pd.Series(np.arange(rows) % 100).astype(dtype)
    values = values.mask(np.arange(rows) % 7 == 0)
    stats = compute_column_stats(values)
    assert (stats.min_val, stats.max_val, stats.ndv) == (0, 99, 100)
    assert stats.null_count == pytest.approx(rows / 7, rel=0.05)
    kept = estimate_selectivity((col("x") < 25)._ir, {"x": stats}.get)
    assert kept == pytest.approx(0.25, abs=0.03)


@pytest.mark.parametrize(
    "dtype",
    ["float64", "Int64", "int64[pyarrow]", "str", "datetime64[us]", "date32[pyarrow]"],
)
def test_columns_without_values(dtype):
    for rows in (0, 10):
        stats = compute_column_stats(pd.Series([None] * rows, dtype=dtype))
        assert stats.row_count == rows
        assert stats.histogram is None
        assert estimate_selectivity((col("x") < 25)._ir, {"x": stats}.get) <= 1


def test_times_in_a_file(tmp_path):
    days = _days("datetime64[us]")
    since = days - days[0]
    frame = pd.DataFrame(
        {
            "time": days,
            "date": days.dt.date,
            "zoned": days.dt.tz_localize("UTC").dt.tz_convert("Asia/Tokyo"),
            "since": since,
            "since_ms": since.astype("timedelta64[ms]"),
        }
    )
    frame.to_parquet(tmp_path / "days.parquet", row_group_size=ROWS // 2)
    source = scan(tmp_path / "days.parquet")
    end = pd.Timestamp("2020-04-10")
    for name, value in [
        ("time", end),
        ("date", end.date()),
        ("zoned", end.tz_localize("UTC")),
        ("since", pd.Timedelta("100D")),
        ("since_ms", pd.Timedelta("100D")),
    ]:
        rows = source.filter(col(name) < value)._plan.estimate_row_count()
        assert rows == pytest.approx(ROWS / 10, rel=0.02)
    # (whole numbers and days have as many values as their range)
    assert source._plan.column_statistics("date").ndv == 1000
    assert source._plan.column_statistics("time").ndv is None


def test_bounds_of_two_columns():
    frame = pd.DataFrame({"a": np.arange(ROWS), "b": np.arange(ROWS)[::-1]})
    stats = {name: compute_column_stats(frame[name]) for name in frame}
    half = ROWS // 2
    test = (col("a") > half) & (col("b") > half) & (col("a") < ROWS * 0.75)
    kept = estimate_selectivity(test._ir, stats.get)
    assert kept == pytest.approx(0.125, abs=0.01)


def test_constants():
    tokyo = pd.Timestamp("1970-01-02 09:00", tz="Asia/Tokyo")
    assert as_number(tokyo) == as_number(datetime.date(1970, 1, 2)) == DAY
    assert as_number(datetime.datetime(1970, 1, 2)) == DAY
    assert as_number(pd.Timedelta("1D")) == DAY
    assert as_number(2) == 2.0
    for other in (pd.NaT, None, "a", True):
        assert as_number(other) is None
