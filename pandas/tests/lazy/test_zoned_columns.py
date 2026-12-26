"""Columns of times with a zone (``datetime64[us, Europe/Paris]``): held in Arrow by the
engine, with the results of eager pandas."""

from datetime import (
    timedelta,
    timezone,
)

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    concat,
    lit,
    scan,
    when,
)
from pandas.lazy.backends.convert import extract_array
from pandas.lazy.types import arrow_zone_type

pa = pytest.importorskip("pyarrow")

ROWS = 300
HOUR = pd.Timedelta(hours=1)
z, w = col("z"), col("w")

# the last one has no name in Arrow: its times are objects in the engine
ZONES = [
    "America/New_York",
    "UTC",
    timezone(timedelta(hours=5, minutes=30)),
    timezone(timedelta(minutes=5, seconds=3)),
]


@pytest.fixture(params=ZONES, ids=str)
def zone(request):
    return request.param


@pytest.fixture(params=["s", "us", "ns"])
def unit(request):
    return request.param


@pytest.fixture(params=[False, True], ids=["full", "gaps"])
def gaps(request):
    return request.param


def frame_of(zone, unit, gaps, seed=0):
    rng = np.random.default_rng(seed)
    # (over the end of summer time)
    minutes = pd.to_timedelta(rng.integers(0, 60 * 24 * 9, ROWS), unit="min")
    times = pd.Series(pd.Timestamp("2020-10-28", tz="UTC") + minutes)
    times = times.dt.tz_convert(zone).dt.as_unit(unit)
    frame = pd.DataFrame(
        {
            "z": times,
            "w": times.sample(frac=1, random_state=1).array,
            "k": rng.integers(0, 7, ROWS),
            "v": rng.random(ROWS),
        }
    )
    if gaps:
        frame["z"] = frame["z"].mask(rng.random(ROWS) < 0.1)
        frame["w"] = frame["w"].mask(rng.random(ROWS) < 0.1)
    return frame


def check(lazy, expected):
    result = lazy.collect()
    tm.assert_frame_equal(result, expected)
    reference = lazy.collect(optimize=False, use_physical_planner=False)
    tm.assert_frame_equal(reference, expected)


MOMENT = pd.Timestamp("2020-11-02 03:00", tz="UTC").as_unit("s")
INDIA = MOMENT.tz_convert("Asia/Kolkata")

COMPUTED = {
    "column": (z, lambda f: f.z),
    "greater": (z > INDIA, lambda f: f.z > INDIA),
    "not equal": (z != MOMENT, lambda f: f.z != MOMENT),
    "columns": (z < w, lambda f: f.z < f.w),
    "between": (
        z.between(MOMENT, INDIA + HOUR),
        lambda f: f.z.between(MOMENT, MOMENT + HOUR),
    ),
    "isin": (z.isin([MOMENT, INDIA]), lambda f: f.z.isin([MOMENT, INDIA])),
    "plus": (z + HOUR, lambda f: f.z + HOUR),
    "difference": (z - w, lambda f: f.z - f.w),
    "difference to a moment": (z - INDIA, lambda f: f.z - INDIA),
    "is_null": (z.is_null(), lambda f: f.z.isna()),
    "fill_null": (z.fill_null(INDIA), lambda f: f.z.fillna(INDIA)),
    "fill_null from a column": (z.fill_null(w), lambda f: f.z.fillna(f.w)),
    "when": (
        when(z > MOMENT).then(z).otherwise(w),
        lambda f: f.z.where(f.z > MOMENT, f.w),
    ),
    "when with another zone": (
        when(z > MOMENT).then(z).otherwise(lit(INDIA)),
        lambda f: f.z.where(f.z > MOMENT, INDIA),
    ),
    "when with another zone first": (
        when(z > MOMENT).then(lit(INDIA)).otherwise(z),
        lambda f: f.z.mask(f.z > MOMENT, INDIA),
    ),
    "when with None": (
        when(z > MOMENT).then(z).otherwise(None),
        lambda f: f.z.where(f.z > MOMENT),
    ),
    "shift": (z.shift(1), lambda f: f.z.shift(1)),
    "diff": (z.diff(), lambda f: f.z.diff()),
    "cum_max": (z.cum_max(), lambda f: f.z.cummax()),
    "text": (z.cast("str"), lambda f: f.z.astype("str")),
    "max of a group": (z.max().over("k"), lambda f: f.groupby("k").z.transform("max")),
    "shift in a group": (z.shift(1).over("k"), lambda f: f.groupby("k").z.shift(1)),
    "hour": (z.dt.hour, lambda f: f.z.dt.hour),
    "dayofweek": (z.dt.dayofweek, lambda f: f.z.dt.day_of_week),
    "is_month_start": (z.dt.is_month_start, lambda f: f.z.dt.is_month_start),
    "date": (z.dt.date, lambda f: f.z.dt.date),
    "strftime": (
        z.dt.strftime("%Y-%m-%d %H:%M"),
        lambda f: f.z.dt.strftime("%Y-%m-%d %H:%M"),
    ),
    "normalize": (z.dt.normalize(), lambda f: f.z.dt.normalize()),
    "floor": (z.dt.floor("D"), lambda f: f.z.dt.floor("D")),
    "floor and more": (
        z.dt.floor("D") + HOUR,
        lambda f: f.z.dt.floor("D") + HOUR,
    ),
    "another zone": (
        z.dt.tz_convert("Asia/Tokyo"),
        lambda f: f.z.dt.tz_convert("Asia/Tokyo"),
    ),
    "no zone": (z.dt.tz_localize(None), lambda f: f.z.dt.tz_localize(None)),
}


@pytest.mark.parametrize("name", COMPUTED)
def test_expressions(name, zone, unit, gaps):
    frame = frame_of(zone, unit, gaps)
    expr, eager = COMPUTED[name]
    check(frame.lazy().select(expr.alias("x")), eager(frame).rename("x").to_frame())


@pytest.mark.parametrize(
    "name", ["min", "max", "first", "last", "count", "n_unique", "mean", "median"]
)
def test_aggregates(name, zone, unit, gaps):
    frame = frame_of(zone, unit, gaps)
    eager = "nunique" if name == "n_unique" else name
    lazy = frame.lazy().group_by("k").agg(getattr(z, name)().alias("x")).sort("k")
    check(lazy, frame.groupby("k").z.agg(eager).rename("x").reset_index())
    if name not in ("first", "last"):
        lazy = frame.lazy().agg(getattr(z, name)().alias("x"))
        check(lazy, pd.DataFrame({"x": [getattr(frame.z, eager)()]}))


def test_frames(zone, unit, gaps):
    frame = frame_of(zone, unit, gaps)
    lazy = frame.lazy()
    check(lazy.filter(z > INDIA), frame[frame.z > INDIA].reset_index(drop=True))
    check(lazy.sort("z", "v"), frame.sort_values(["z", "v"], ignore_index=True))
    first = frame.sort_values(["z", "v"], ignore_index=True).head(9)
    check(lazy.sort("z", "v").limit(9), first)
    unique = frame[["z"]].drop_duplicates(ignore_index=True)
    check(lazy.select("z").distinct(), unique)
    sums = frame.groupby(["z", "k"]).v.sum().rename("x").reset_index()
    by = lazy.group_by("z", "k").agg(col("v").sum().alias("x")).sort("z", "k")
    check(by, sums)


@pytest.mark.parametrize("how", ["inner", "left", "semi"])
def test_joins(how, zone, unit):
    frame = frame_of(zone, unit, False)
    right = frame_of(zone, unit, False, seed=3)[["z", "v"]].drop_duplicates("z")
    lazy = frame.lazy().join(right.lazy(), on="z", how=how)
    if how == "semi":
        check(lazy, frame[frame.z.isin(right.z)].reset_index(drop=True))
    else:
        check(lazy, frame.merge(right, on="z", how=how))


def test_concat(zone, unit, gaps):
    frame, other = frame_of(zone, unit, gaps), frame_of(zone, unit, gaps, seed=3)
    expected = pd.concat([frame, other], ignore_index=True)
    check(concat([frame.lazy(), other.lazy()]), expected)
    # another zone: the same moments in the zone of the first (eager makes objects)
    elsewhere = other.assign(z=other.z.dt.tz_convert("Asia/Tokyo"))
    check(concat([frame.lazy(), elsewhere.lazy()]), expected)


@pytest.mark.parametrize("storage", ["numpy", "arrow"])
@pytest.mark.parametrize("zone", [None, "Europe/Paris"])
@pytest.mark.parametrize("constant_first", [False, True])
def test_when_keeps_the_fraction_of_a_constant(storage, zone, constant_first):
    times = pd.Series(["2020-01-01", "2021-01-01"], dtype="datetime64[s]")
    moment = pd.Timestamp("2020-05-05 00:00:00.5", tz=zone)
    if zone is not None:
        times = times.dt.tz_localize(zone)
    if storage == "arrow":
        kind = f"timestamp[s{f', tz={zone}' if zone else ''}][pyarrow]"
        times = times.astype(kind)
    frame = pd.DataFrame({"t": times, "c": [constant_first, not constant_first]})
    if constant_first:
        expr = when(col("c")).then(lit(moment)).otherwise(col("t"))
        expected = [moment, frame["t"][1]]
    else:
        expr = when(~col("c")).then(col("t")).otherwise(lit(moment))
        expected = [frame["t"][0], moment]
    lazy = frame.lazy().select(expr.alias("x"))
    for physical in (True, False):
        result = lazy.collect(use_physical_planner=physical)["x"]
        assert result.dtype == lazy.schema["x"].to_pandas_dtype()
        assert result.tolist() == expected


def test_arrow_zone_type():
    kinds = [arrow_zone_type(pd.DatetimeTZDtype("us", zone)) for zone in ZONES]
    names = ["America/New_York", "UTC", "+05:30"]
    assert kinds == [*(pa.timestamp("us", name) for name in names), None]


def test_no_objects_in_the_engine():
    times = frame_of("America/New_York", "us", True)["z"]
    held = extract_array(times)
    assert held.type == pa.timestamp("us", "America/New_York")
    assert held.null_count == times.isna().sum()


@pytest.fixture
def times_with_gaps():
    times = pd.Series(pd.date_range("2020-01-01", periods=40, freq="h", tz="UTC"))
    times = times.dt.tz_convert("Asia/Kolkata").mask(np.arange(40) % 4 == 0)
    return pd.DataFrame({"z": times, "k": np.arange(40) % 2, "v": np.arange(40)})


@pytest.mark.parametrize("name", ["hour", "v"])
def test_count_of_a_part_of_missing_times(times_with_gaps, name):
    # the hours are planned as integers, but are missing where the times are
    hours = times_with_gaps.lazy().with_columns(col("z").dt.hour.alias("hour"))
    query = hours.group_by("k").agg(
        col("hour").last().alias("last"), col(name).count().alias("n")
    )
    assert query.collect()["n"].tolist() == [10 if name == "hour" else 20, 20]
    query = hours.group_by("k").agg(col(name).count().alias("n"))
    assert query.collect()["n"].tolist() == [10 if name == "hour" else 20, 20]


@pytest.mark.parametrize("zone", ["UTC", "Asia/Kolkata"])
@pytest.mark.parametrize("fmt", ["%Y-%m-%d %Z", "%H%z"])
def test_zone_in_the_text_of_days(zone, fmt):
    times = pd.Series(pd.date_range("2020-01-01", periods=30, tz=zone))
    result = times.to_frame("z").lazy().select(col("z").dt.strftime(fmt).alias("z"))
    expected = times.dt.strftime(fmt)
    tm.assert_series_equal(result.collect()["z"], expected, check_names=False)


def test_file_without_rows_left(tmp_path, times_with_gaps):
    times_with_gaps.to_parquet(tmp_path / "times.parquet")
    first = times_with_gaps["z"].min()
    later = when(col("v") > 5).then(col("z")).otherwise(col("z"))
    later = when(col("v") > 3).then(later).otherwise(col("z").dt.ceil("h"))
    rows = scan(tmp_path / "times.parquet").filter(col("z") < first)
    result = rows.select(later.alias("z")).collect()
    assert result["z"].dtype == times_with_gaps["z"].dtype
    assert len(result) == 0
