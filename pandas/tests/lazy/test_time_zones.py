"""dt.tz_convert and dt.tz_localize of lazy frames against eager pandas."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col

pytest.importorskip("pyarrow")

ZONE = "America/New_York"


@pytest.fixture(params=["numpy", "arrow"])
def storage(request):
    return request.param


@pytest.fixture(params=["s", "us", "ns"])
def unit(request):
    return request.param


def times_of(values, storage, unit, tz=None):
    times = pd.Series(pd.to_datetime(values, format="ISO8601")).astype(
        f"datetime64[{unit}]"
    )
    if tz is not None:
        times = times.dt.tz_localize("UTC").dt.tz_convert(tz)
    if storage == "arrow":
        kind = f"timestamp[{unit}{f', tz={tz}' if tz else ''}][pyarrow]"
        times = times.astype(kind)
    return pd.DataFrame({"t": times})


def check(frame, expr, expected):
    lazy = frame.lazy().select(expr.alias("t"))
    planned = lazy.schema["t"].to_pandas_dtype()
    result = lazy.collect()["t"]
    tm.assert_series_equal(result, expected.rename("t"))
    assert planned == result.dtype
    tm.assert_series_equal(lazy.collect(use_physical_planner=False)["t"], result)


@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("target", [None, "UTC", "Asia/Kolkata"])
def test_tz_convert(storage, unit, target, missing):
    values = ["2021-03-14 06:59", "2021-07-01", None if missing else "2022-01-01"]
    frame = times_of(values, storage, unit, ZONE)
    check(frame, col("t").dt.tz_convert(target), frame["t"].dt.tz_convert(target))


@pytest.mark.parametrize("missing", [False, True])
def test_tz_localize(storage, unit, missing):
    values = ["2021-03-14 03:00", "2021-07-01", None if missing else "2022-01-01"]
    frame = times_of(values, storage, unit)
    check(frame, col("t").dt.tz_localize(ZONE), frame["t"].dt.tz_localize(ZONE))


def test_local_times(storage, unit):
    frame = times_of(["2021-03-14 06:59", "2021-07-01", None], storage, unit, ZONE)
    check(frame, col("t").dt.tz_localize(None), frame["t"].dt.tz_localize(None))


@pytest.mark.parametrize("ambiguous", [True, False])
@pytest.mark.parametrize("nonexistent", ["shift_forward", "shift_backward"])
def test_clock_changes(storage, unit, ambiguous, nonexistent):
    values = ["2021-03-14 02:30", "2021-11-07 01:30", "2021-07-01", None]
    options = {"ambiguous": ambiguous, "nonexistent": nonexistent}
    frame = times_of(values, storage, unit)
    # (eager pandas has no choice of the hour for Arrow columns)
    expected = times_of(values, "numpy", unit)["t"].dt.tz_localize(ZONE, **options)
    if storage == "arrow":
        expected = expected.astype(f"timestamp[{unit}, tz={ZONE}][pyarrow]")
    check(frame, col("t").dt.tz_localize(ZONE, **options), expected)


@pytest.mark.parametrize("value", ["2021-03-14 02:30", "2021-11-07 01:30"])
def test_clock_changes_raise(storage, value):
    lazy = times_of([value], storage, "us").lazy()
    with pytest.raises(ValueError, match="2021"):
        lazy.select(col("t").dt.tz_localize(ZONE).alias("t")).collect()


def test_wrong_kind_of_time(storage):
    naive = times_of(["2021-01-01"], storage, "us").lazy()
    zoned = times_of(["2021-01-01"], storage, "us", ZONE).lazy()
    with pytest.raises(TypeError, match="tz-naive"):
        naive.select(col("t").dt.tz_convert("UTC").alias("t")).collect()
    with pytest.raises((TypeError, ValueError), match="tz-aware|have a timezone"):
        zoned.select(col("t").dt.tz_localize("UTC").alias("t")).collect()


def test_arguments_are_checked():
    with pytest.raises(ValueError, match="ambiguous"):
        col("t").dt.tz_localize("UTC", ambiguous="infer")
    with pytest.raises(ValueError, match="nonexistent"):
        col("t").dt.tz_localize("UTC", nonexistent="NaT")


def test_filter_and_group(storage):
    rng = np.random.default_rng(0)
    hours = pd.Timestamp("2021-03-13") + pd.to_timedelta(rng.integers(0, 72, 200), "h")
    frame = times_of(hours, storage, "us")
    local = frame["t"].dt.tz_localize("UTC").dt.tz_convert(ZONE).dt.tz_localize(None)
    day = col("t").dt.tz_localize("UTC").dt.tz_convert(ZONE).dt.tz_localize(None)
    result = (
        frame.lazy()
        .with_columns(day.dt.floor("D").alias("day"))
        .filter(col("day") > pd.Timestamp("2021-03-13"))
        .group_by("day")
        .agg(col("t").count().alias("n"))
        .sort("day")
        .collect()
    )
    days = local.dt.floor("D")
    expected = days[days > pd.Timestamp("2021-03-13")].value_counts().sort_index()
    assert result["n"].tolist() == expected.tolist()
    assert result["day"].tolist() == expected.index.tolist()


@pytest.mark.parametrize("dtype", ["datetime64[us]", "timestamp[us][pyarrow]"])
@pytest.mark.parametrize(
    "query",
    [
        lambda rows, moment: rows.filter(col("t") < moment),
        lambda rows, moment: rows.filter((col("t") >= moment) & (col("r") > 1)),
        lambda rows, moment: rows.select((col("t") < moment).alias("x")),
        lambda rows, moment: rows.agg((col("t") > moment).sum().alias("x")),
        lambda rows, moment: rows.group_by("r").agg(
            (col("t") < moment).sum().alias("x")
        ),
        lambda rows, moment: rows.select((col("t") - moment).alias("x")),
    ],
)
def test_times_in_no_zone_beside_a_moment(dtype, query):
    # they were taken for times in UTC
    pa = pytest.importorskip("pyarrow")
    times = pd.date_range("2020-01-01", periods=6, freq="12h")
    df = pd.DataFrame({"t": pd.array(times, dtype=dtype), "r": range(6)})
    moment = pd.Timestamp("2020-01-02", tz="America/New_York")
    with pytest.raises((TypeError, pa.ArrowInvalid)):
        query(df.lazy(), moment).collect()
    assert not len(df.lazy().filter(col("t") == moment).collect())
