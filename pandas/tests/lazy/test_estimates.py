"""Statistics of columns and the shares of rows that filters keep
(optimize/cardinality.py)."""

import datetime

import numpy as np
import pytest

import pandas as pd
from pandas.lazy import (
    col,
    scan,
    when,
)
from pandas.lazy.optimize.cardinality import (
    as_number,
    compute_column_stats,
    estimate_selectivity,
)
from pandas.lazy.plan import ParquetSource

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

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


def test_computed_columns():
    frame = pd.DataFrame(
        {"n": np.arange(ROWS) % 1000, "m": np.where(np.arange(ROWS) % 4, 5.0, np.nan)}
    )
    query = frame.lazy().select(
        (col("n") + 10).alias("up"),
        (5 + col("n")).alias("also_up"),
        (col("n") - 10).alias("down"),
        (10 - col("n")).alias("turned"),
        col("m").fill_null(-3).alias("filled"),
        when(col("m") > 1).then(col("n")).otherwise(None).alias("some"),
        when(col("m") > 1).then(col("n")).otherwise(col("m")).alias("two"),
        col("m").is_null().alias("missing"),
    )
    of = query._plan.column_statistics
    for name, low, high in [
        ("up", 10, 1009),
        ("also_up", 5, 1004),
        ("down", -10, 989),
        ("filled", -3, 5),
        ("some", 0, 999),
    ]:
        assert (of(name).min_val, of(name).max_val) == (low, high)
    assert of("up").ndv == pytest.approx(1000, rel=0.1)
    assert of("some").null_count is None  # not known
    assert of("missing").ndv == 2
    assert of("turned") is None
    assert of("two") is None


def test_groups():
    frame = pd.DataFrame({"a": np.arange(ROWS) % 1000, "b": np.arange(ROWS) % 7})
    frame["c"] = np.arange(ROWS) % 900
    one = frame.lazy().group_by("a").agg(col("b").sum().alias("s"))._plan
    assert one.estimate_row_count() == pytest.approx(1000, rel=0.1)
    assert one.column_statistics("a").ndv == pytest.approx(1000, rel=0.1)
    assert one.column_statistics("a").null_count == 0
    assert one.column_statistics("s") is None
    two = frame.lazy().group_by("a", "b").agg(col("c").sum().alias("s"))._plan
    assert two.estimate_row_count() == pytest.approx(7000, rel=0.1)
    # more combinations than rows: most rows are a group, not all
    wide = frame.lazy().group_by("a", "c").agg(col("b").sum().alias("s"))._plan
    assert 150_000 < wide.estimate_row_count() < ROWS


def test_rows_of_a_frame_that_grows():
    frame = pd.DataFrame({"a": [1, 2]})
    table = frame.lazy().filter(col("a") > 0)
    for rows in (2, 3):
        frame.loc[rows - 1] = 3
        # (an estimate is kept until the next query of the same table is planned)
        query = table.select("a")
        assert len(query.collect()) == rows
        assert query._plan.estimate_row_count() == rows


def test_different_texts_of_a_file(tmp_path):
    rows = 30_000
    table = pa.table(
        {
            "state": np.resize([f"state {i}" for i in range(50)], rows),
            "id": [f"id {i}" for i in range(rows)],
            "none": pa.nulls(rows, pa.string()),
            "price": np.random.default_rng(0).normal(size=rows),
        }
    )
    folder = tmp_path / "parts"
    folder.mkdir()
    for part in range(2):
        path = folder / f"{part}.parquet"
        pq.write_table(table, path, row_group_size=10_000)
    for path in (folder / "0.parquet", folder / "*.parquet", folder):
        source = scan(str(path), format="parquet")._plan
        assert source.column_statistics("state").ndv == 50
        assert (source.column_statistics("id").ndv or rows) >= rows
        assert source.column_statistics("price").ndv is None
        assert source.column_statistics("other") is None
        assert (source.column_statistics("none").ndv or 1) == 1

    few = scan(str(folder), format="parquet").filter(col("state") == "state 7")
    assert few._get_optimized_plan().estimate_row_count() == 2 * rows // 50


@pytest.mark.parametrize("kind", ["folder", "pattern", "url", "url pattern"])
def test_filter_of_files_by_any_path(tmp_path, kind):
    # (the filter was left out for patterns and URLs, and with it the plans that
    # small tables get)
    for i in range(3):
        frame = pd.DataFrame({"k": np.arange(1000) + 1000 * i, "v": 1.0})
        frame.to_parquet(tmp_path / f"{i}.parquet")
    path = tmp_path.as_uri() if kind.startswith("url") else str(tmp_path)
    if kind.endswith("pattern"):
        path += "/*.parquet"
    source = ParquetSource(path, predicate=col("k") < 30)
    assert source.estimate_row_count() <= 100
    assert ParquetSource(path).estimate_row_count() == 3000
