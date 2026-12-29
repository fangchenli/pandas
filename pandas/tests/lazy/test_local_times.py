"""
Functions of the local time of a zone (``pandas/lazy/backends/zones.py``): the engine
finds the local times by a table of the zone's offsets, and pandas is the reference.
"""

from __future__ import annotations

from datetime import (
    timedelta,
    timezone,
)
import zoneinfo

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col

pa = pytest.importorskip("pyarrow")
pc = pytest.importorskip("pyarrow.compute")

from pandas._libs.lazy_zones import zone_periods

from pandas.lazy.backends import zones

ZONES = [
    "UTC",
    "America/New_York",
    "Europe/London",
    "Europe/Dublin",
    "Australia/Lord_Howe",  # half an hour
    "Pacific/Apia",  # a day that never was
    "America/Sao_Paulo",  # midnight that never was
    "Asia/Kolkata",
    "Africa/Casablanca",
    "Africa/Monrovia",
    "+05:30",
]
PARTS = [
    *("year", "month", "day", "hour", "minute", "second", "dayofweek"),
    *("dayofyear", "quarter", "days_in_month", "is_month_start", "is_month_end"),
    *("is_year_start", "is_year_end", "date", "time"),
]
# (their names in eager pandas)
RENAMED = {"dayofweek": "day_of_week", "dayofyear": "day_of_year"}


def _around_changes(tz, unit, *, years=(1900, 2090)) -> pd.Series:
    """Times around the clock changes of ``tz``, in no order, some missing."""
    if isinstance(tz, str) and "/" in tz:
        starts = zone_periods(zoneinfo.ZoneInfo(tz))[0][1:] // 10**9
    else:
        starts = np.array([0, 10**9])
    steps = np.array([0, -1, 1, -1800, 1800, -3600, 3600, 5400, -40_000, 86_400])
    seconds = (starts[:, None] + steps).ravel()
    low, high = (pd.Timestamp(year, 1, 1).value // 10**9 for year in years)
    seconds = seconds[(seconds > low) & (seconds < high)]
    np.random.default_rng(1).shuffle(seconds)
    times = pd.Series(seconds.astype("datetime64[s]").astype(f"datetime64[{unit}]"))
    times[3] = pd.NaT
    return times.dt.tz_localize("UTC").dt.tz_convert(tz)


def _in_storage(times: pd.Series, storage: str) -> pd.Series:
    """In NumPy, or in Arrow up to 2037 (Arrow has no clock changes after it)."""
    if storage == "numpy":
        return times
    if str(times.dt.tz).startswith("UTC+"):
        pytest.skip("eager pandas has no functions of these times")
    times = times[~(times.dt.year >= 2037)].reset_index(drop=True)
    unit = times.dt.unit
    kind = pa.timestamp(unit, str(times.dt.tz)) if times.dt.tz else pa.timestamp(unit)
    held = times.astype(pd.ArrowDtype(kind))
    if times.dt.tz:
        # (Arrow may read another version of the time zone database than Python)
        local = pd.Series(pc.local_timestamp(held.array._pa_array).to_pandas())
        if not local.equals(times.dt.tz_localize(None).rename(None)):
            pytest.skip("Arrow and Python have other rules for this time zone")
    return held


def _outcome(function):
    try:
        return function()
    except (ValueError, pd.errors.OutOfBoundsDatetime) as err:
        return type(err)


def _check(times: pd.Series, expr) -> None:
    """The engine against the reference evaluator, values and errors."""
    query = pd.DataFrame({"t": times}).lazy().select(expr.alias("x"))
    got = _outcome(query.collect)
    want = _outcome(lambda: query.collect(optimize=False, use_physical_planner=False))
    if isinstance(want, type) or isinstance(got, type):
        # (the engine raises a subclass of pandas' error)
        assert isinstance(got, type) and isinstance(want, type), (got, want)
        assert issubclass(got, want)
    else:
        tm.assert_frame_equal(got, want)


@pytest.mark.parametrize("unit", ["s", "us", "ns"])
def test_every_zone(unit):
    for name in sorted(zoneinfo.available_timezones()):
        tz = zoneinfo.ZoneInfo(name)
        times = _around_changes("UTC" if not name.count("/") else name, unit)
        index = pd.DatetimeIndex(times).tz_convert(tz)
        utc = index.tz_convert("UTC").tz_localize(None).to_numpy()
        local = index.tz_localize(None).to_numpy()

        tm.assert_numpy_array_equal(zones.local_times(utc, tz), local)

        found, rows = zones.moments(local, tz)
        want = pd.DatetimeIndex(local).tz_localize(
            tz, ambiguous="NaT", nonexistent="NaT"
        )
        want = want.tz_convert("UTC").tz_localize(None).to_numpy(copy=True)
        # the rows left to the caller are those that pandas cannot tell
        assert np.isnat(want[rows]).all()
        tm.assert_numpy_array_equal(found, want)


def test_past_the_table():
    # New York changes its clock by a rule after the last period of the table
    tz = zoneinfo.ZoneInfo("America/New_York")
    utc = pd.date_range("2095-01-01", "2150-01-01", freq="37h", unit="us")
    local = zones.local_times(utc.to_numpy(), tz)
    want = utc.tz_localize("UTC").tz_convert(tz).tz_localize(None)
    tm.assert_numpy_array_equal(local, want.to_numpy())

    found, rows = zones.moments(local, tz)
    rest = np.setdiff1d(np.arange(len(utc)), rows)
    assert len(rows) and len(rest)
    tm.assert_numpy_array_equal(found[rest], utc.to_numpy()[rest])

    _check(pd.Series(utc).dt.tz_localize("UTC").dt.tz_convert(tz), col("t").dt.hour)


def test_ends_of_the_range():
    tz = zoneinfo.ZoneInfo("Asia/Tokyo")
    ticks = np.array([np.iinfo("i8").min, np.iinfo("i8").min + 1, 0])
    local = zones.local_times(ticks.view("M8[ns]"), tz)
    want = pd.DatetimeIndex(ticks.view("M8[ns]"), tz="UTC").tz_convert(tz)
    tm.assert_numpy_array_equal(local, want.tz_localize(None).to_numpy())
    with pytest.raises(pd.errors.OutOfBoundsDatetime):
        zones.local_times(np.array([np.iinfo("i8").max]).view("M8[ns]"), tz)


def test_on_several_threads(monkeypatch):
    monkeypatch.setattr(zones, "_PARALLEL_MIN_ROWS", 7)
    tz = zoneinfo.ZoneInfo("Europe/London")
    times = _around_changes("Europe/London", "us")
    index = pd.DatetimeIndex(times)
    local = zones.local_times(index.tz_convert("UTC").tz_localize(None).to_numpy(), tz)
    tm.assert_numpy_array_equal(local, index.tz_localize(None).to_numpy())


def test_zone_without_periods():
    from dateutil.tz import tzlocal

    assert zone_periods(tzlocal()) is None
    times = pd.Series(pd.date_range("2024-01-01", periods=9, freq="5h", tz=tzlocal()))
    _check(times, col("t").dt.hour)


@pytest.mark.parametrize(
    "tz", [timezone(timedelta(hours=-7)), timezone(timedelta(seconds=4000))]
)
def test_fixed_offsets(tz):
    times = pd.Series(pd.date_range("1969-12-30", periods=99, freq="5h", tz=tz))
    _check(times, col("t").dt.hour)
    _check(times, col("t").dt.floor("D"))


@pytest.mark.parametrize("tz", ZONES)
@pytest.mark.parametrize("part", PARTS)
def test_parts(part, tz):
    for unit in ("s", "us", "ns"):
        _check(_around_changes(tz, unit), getattr(col("t").dt, part))


@pytest.mark.parametrize("tz", ZONES)
@pytest.mark.parametrize("part", PARTS)
def test_parts_in_arrow(part, tz):
    # the values of a NumPy column: Arrow's own functions have no clock changes after
    # 2037 and leave out the seconds of an offset
    times = _around_changes(tz, "us")
    kind = pd.ArrowDtype(pa.timestamp("us", tz))
    query = pd.DataFrame({"t": times.astype(kind)}).lazy()
    result = query.select(getattr(col("t").dt, part).alias("x")).collect()["x"]
    missing = times.isna()
    assert result[missing].isna().all()
    want = getattr(times[~missing].dt, RENAMED.get(part, part))
    assert result[~missing].tolist() == want.tolist()


@pytest.mark.parametrize("storage", ["numpy", "arrow"])
@pytest.mark.parametrize("tz", ZONES)
@pytest.mark.parametrize("function", ["floor", "ceil", "round", "normalize"])
def test_rounding(function, tz, storage):
    every = _around_changes(tz, "us")
    # (times whose rounded local time comes once, and all of them: an error in NumPy)
    calm = every[every.dt.hour.between(8, 14)].reset_index(drop=True)
    calm[5] = pd.NaT
    for times in (_in_storage(calm, storage), _in_storage(every, storage)):
        for unit in ("D", "h", "15min") if function != "normalize" else (None,):
            method = getattr(col("t").dt, function)
            _check(times, method() if unit is None else method(unit))


@pytest.mark.parametrize("storage", ["numpy", "arrow"])
@pytest.mark.parametrize("tz", ZONES)
@pytest.mark.parametrize(
    "format", ["%Y-%m", "%d %b %%", "%Y-%m-%d %H:%M", "%H %z", "%Z", "%j %U"]
)
def test_strftime(format, tz, storage):
    times = _in_storage(_around_changes(tz, "s", years=(1990, 2030)), storage)
    _check(times, col("t").dt.strftime(format))


def test_fixed_offset_in_arrow():
    # (Arrow's own functions raise: it has no such name in its database)
    kind = pd.ArrowDtype(pa.timestamp("us", "+05:30"))
    times = pd.Series(pd.date_range("2024-02-28", periods=99, freq="7h", unit="us"))
    query = pd.DataFrame({"t": times.dt.tz_localize("+05:30").astype(kind)}).lazy()
    result = query.select(
        col("t").dt.hour.alias("hour"), col("t").dt.floor("D").alias("day")
    ).collect()
    assert result["hour"].tolist() == times.dt.hour.tolist()
    day = times.dt.floor("D").dt.tz_localize("+05:30").astype(kind)
    tm.assert_series_equal(result["day"], day, check_names=False)


@pytest.mark.parametrize("storage", ["numpy", "arrow"])
@pytest.mark.parametrize("tz", ZONES)
@pytest.mark.parametrize("ambiguous", ["raise", True, False])
@pytest.mark.parametrize("nonexistent", ["raise", "shift_forward", "shift_backward"])
def test_tz_localize(ambiguous, nonexistent, tz, storage):
    times = _around_changes(tz, "us")
    _check(_in_storage(times, storage), col("t").dt.tz_localize(None))
    naive = times.dt.tz_localize(None)
    calm = naive[naive.dt.hour.between(8, 14)].reset_index(drop=True)
    if storage == "arrow" and tz == "+05:30":
        pytest.skip("eager pandas has no functions of these times")
    for local in (naive, calm):
        _check(
            _in_storage(local, storage),
            col("t").dt.tz_localize(tz, ambiguous=ambiguous, nonexistent=nonexistent),
        )


def test_result_has_its_own_memory():
    times = pd.Series(pd.date_range("2024-01-01", periods=50, tz="Asia/Tokyo"))
    frame = pd.DataFrame({"t": times})
    result = frame.lazy().select("t", col("t").alias("u")).collect()
    result.loc[:, "t"] = pd.Timestamp("2000-01-01", tz="Asia/Tokyo")
    tm.assert_series_equal(result["u"], times.rename("u"), check_freq=False)
    tm.assert_series_equal(frame["t"], times, check_names=False, check_freq=False)
