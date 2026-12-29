"""SQL over times with a time zone: against DuckDB, whose session is in the zone of
the columns, and what differs from it by decision."""

import numpy as np
import pytest

import pandas as pd

pytest.importorskip("pyarrow")
pytest.importorskip("sqlglot", minversion="30.41.0")

from pandas.lazy import sql
from pandas.lazy.sql_frontend import (
    SQLError,
    UnsupportedSQLError,
)

ZONES = ["America/New_York", "Europe/Berlin", "America/Sao_Paulo"]
# hours at which the clocks change in one of the zones, a leap day and a plain one
CHANGES = [
    "2021-03-14 07:00",
    "2021-11-07 06:00",
    "2021-03-28 01:00",
    "2021-10-31 01:00",
    "2021-06-30 00:00",
    "2020-02-29 12:00",
]

PARTS = ("year", "month", "day", "hour", "minute", "quarter", "dayofweek")
UNITS = ("minute", "day", "week", "month", "quarter", "year")
LENGTHS = ("1 day", "0 day", "1 week", "1 hour", "36 hour", "1 month", "1 year")

VALUES = [
    "z",
    "z AT TIME ZONE 'UTC'",
    "z AT TIME ZONE 'Asia/Kolkata'",
    "n AT TIME ZONE 'Europe/Berlin'",
    "timezone('UTC', z)",
    "z::TIMESTAMP",
    "z::DATE",
    "z::VARCHAR",
    "epoch(z)",
    "strftime(z, '%Y-%m-%d %H:%M:%S')",
    *(f"{part}(z)" for part in PARTS),
    *(f"date_trunc('{unit}', z)" for unit in UNITS),
    *(f"date_diff('{unit}', z, y)" for unit in UNITS if unit != "week"),
    "date_diff('day', z, n)",
    *(f"z {sign} INTERVAL {length}" for sign in "+-" for length in LENGTHS),
    "z + (INTERVAL 1 DAY + INTERVAL 3 HOUR)",
    "z + 3 * INTERVAL 1 DAY",
    "z + (-(INTERVAL 1 DAY))",
    "z + INTERVAL (i) DAY",
    "z - INTERVAL (i) HOUR",
    "z + INTERVAL (i) MONTH",
    "z + (INTERVAL (i) DAY + INTERVAL 1 DAY)",
    "z + (INTERVAL (i) MONTH + INTERVAL 1 DAY)",
    "z < y",
    "z = x",
    "z > n",
    "n <= y",
    "z > TIMESTAMP '2021-06-01'",
    "z > '2021-03-14 00:00:00+02'",
    "z > DATE '2021-03-14'",
    "z BETWEEN '2021-03-13' AND '2021-06-30 12:00'",
    "z IN (TIMESTAMP '2021-06-30', TIMESTAMP '2021-03-14 03:30')",
    "z NOT IN ('2021-06-30', '2021-07-01')",
    "coalesce(z, y)",
    "coalesce(z, n)",
    "coalesce(n, z)",
    "coalesce(z, TIMESTAMP '2021-01-01')",
    "coalesce(z, n::DATE)",
    "CASE WHEN i > 0 THEN z ELSE x END",
    "CASE WHEN i > 0 THEN n ELSE z END",
    "CASE WHEN i > 0 THEN z END",
    "greatest(z, y)",
    "nullif(z, y)",
    "max(z) OVER (PARTITION BY i)",
    "rank() OVER (ORDER BY z)",
    "count(*) OVER (ORDER BY z RANGE INTERVAL 1 DAY PRECEDING)",
    "count(*) OVER (ORDER BY z RANGE INTERVAL 24 HOUR PRECEDING)",
    "sum(i) OVER (ORDER BY z RANGE BETWEEN INTERVAL 1 MONTH PRECEDING "
    "AND INTERVAL 2 HOUR FOLLOWING)",
]

QUERIES = [
    "SELECT z::DATE AS d, count(*), min(z), max(z) FROM t GROUP BY 1",
    "SELECT hour(z), count(DISTINCT z) FROM t GROUP BY 1",
    "SELECT a.r, b.r FROM t a JOIN t b ON a.z = b.x",
    "SELECT a.r, b.r FROM t a LEFT JOIN t b ON a.n = b.y",
    "SELECT a.r, b.r FROM t a JOIN t b ON a.z::DATE = b.y::DATE",
    "SELECT a.r, b.r FROM t a ASOF JOIN (SELECT * FROM t WHERE z IS NOT NULL) b "
    "ON a.y >= b.z",
    "SELECT z FROM t UNION SELECT y FROM t",
    "SELECT z FROM t UNION ALL SELECT n FROM t",
    "SELECT n FROM t UNION ALL SELECT y FROM t",
    "SELECT z::DATE FROM t UNION ALL SELECT y FROM t",
    "SELECT NULL UNION ALL SELECT x FROM t",
    "SELECT z FROM t INTERSECT SELECT x FROM t",
    "SELECT z FROM t EXCEPT SELECT y FROM t",
    "SELECT r FROM t WHERE z IN (SELECT x FROM t WHERE i > 0)",
    "SELECT r FROM t WHERE z = (SELECT max(z) FROM t)",
    "WITH w AS (SELECT z, i FROM t) SELECT max(z + INTERVAL 1 DAY) FROM w",
]


@pytest.fixture(params=["numpy", "arrow"])
def storage(request):
    return request.param


def table(zone):
    rng = np.random.default_rng(3)
    rows = 60
    moments = pd.Series(pd.to_datetime(CHANGES)[rng.integers(0, len(CHANGES), rows)])
    moments = moments + pd.to_timedelta(rng.integers(-150, 150, rows) * 15, "min")
    moments = moments + pd.to_timedelta(rng.integers(0, 3, rows) * 1_234_567, "us")
    others = moments + pd.to_timedelta(rng.integers(-3000, 3000, rows) * 30, "min")

    def zoned(times, name):
        times = times.dt.tz_localize("UTC").dt.tz_convert(name)
        return times.astype(f"datetime64[us, {name}]")

    frame = pd.DataFrame(
        {
            "r": range(rows),
            "i": rng.integers(-5, 6, rows),
            "n": moments.astype("datetime64[us]"),
            "z": zoned(moments, zone),
            "y": zoned(others, zone),
        }
    )
    for name in ("n", "z", "y"):
        frame.loc[rng.random(rows) < 0.1, name] = pd.NaT
    frame["x"] = frame["z"].dt.tz_convert("Asia/Kolkata")
    return frame


def stored(frame, storage):
    if storage == "arrow":
        return frame.convert_dtypes(dtype_backend="pyarrow")
    return frame


def plain(value):
    if pd.isna(value):
        return None
    if isinstance(value, (bool, int, float, np.number, np.bool_)):
        return round(float(value), 6)
    if hasattr(value, "year"):
        value = pd.Timestamp(value)
        # (a moment is the same in every zone; a DATE is a time at midnight here)
        return str(value) if value.tz is None else str(value.tz_convert("UTC"))
    return str(value)


def rows_of(rows):
    rows = [tuple(map(plain, row)) for row in rows]
    return sorted(rows, key=lambda row: [(value is None, str(value)) for value in row])


@pytest.fixture(scope="module", params=ZONES)
def tables(request):
    duckdb = pytest.importorskip("duckdb")
    frame = table(request.param)
    connection = duckdb.connect()
    try:
        connection.execute(f"SET TimeZone = '{request.param}'")
    except duckdb.Error:
        pytest.skip("DuckDB without time zones")
    connection.register("t", frame)
    return frame, connection


@pytest.mark.parametrize(
    "query", [*(f"SELECT r, {v} FROM t" for v in VALUES), *QUERIES]
)
# (pyarrow 24 asks for them in a group-by of eager pandas)
@pytest.mark.filterwarnings("ignore:Series.values returning")
def test_same_as_duckdb(tables, storage, query):
    frame, connection = tables
    expected = rows_of(connection.execute(query).fetchall())
    result = sql(query, t=stored(frame, storage)).collect()
    assert rows_of(result.astype(object).to_numpy().tolist()) == expected


NEW_YORK = "America/New_York"


@pytest.fixture
def t(storage):
    # half past one before and after the clocks are set back, and a missing time
    times = pd.to_datetime(["2021-11-07 05:30", "2021-11-07 06:30", None])
    frame = pd.DataFrame(
        {"n": times, "z": times.tz_localize("UTC").tz_convert(NEW_YORK)}
    )
    return stored(frame, storage)


def test_storage_and_zone_are_kept(t):
    result = sql(
        "SELECT z + INTERVAL 1 DAY AS a, date_trunc('month', z) AS b, "
        "coalesce(z, n) AS c, z AT TIME ZONE 'UTC' AS d FROM t",
        t=t,
    ).collect()
    assert (result.dtypes[["a", "b", "c"]] == t["z"].dtype).all()
    assert result["d"].dtype == t["n"].dtype


def test_truncated_hour_is_not_after_the_time(t):
    # (DuckDB gives the second one o'clock for both)
    result = sql("SELECT date_trunc('hour', z) AS h FROM t", t=t).collect()["h"]
    expected = pd.to_datetime(["2021-11-07 05:00", "2021-11-07 06:00"], utc=True)
    assert list(result[:2]) == list(expected)


def test_difference_is_the_time_that_passed(storage):
    # (DuckDB counts the day without the hour that it has more)
    days = pd.DataFrame({"a": pd.to_datetime(["2021-11-07"]).tz_localize(NEW_YORK)})
    query = "SELECT (a + INTERVAL 1 DAY) - a AS d FROM days"
    result = sql(query, days=stored(days, storage)).collect()
    assert result["d"][0] == pd.Timedelta(hours=25)


def test_without_a_zone_is_utc(t):
    query = "SELECT n::TIMESTAMPTZ AS a, TIMESTAMPTZ '2021-01-01 02:00+02' AS b FROM t"
    result = sql(query, t=t).collect()
    assert result["a"][0] == pd.Timestamp("2021-11-07 05:30", tz="UTC")
    assert result["b"][0] == pd.Timestamp("2021-01-01", tz="UTC")
    assert str(result["a"][0].tz) == str(result["b"][0].tz) == "UTC"


def test_now(t):
    query = (
        "SELECT now() AS a, now() AT TIME ZONE 'UTC' AS b, localtimestamp AS c, "
        "count(*) AS n FROM t WHERE z < now() AND n < now() - INTERVAL 1 DAY"
    )
    result = sql(query, t=t).collect()
    assert result["n"][0] == 2
    assert result["a"][0].tz_convert(None) == result["b"][0]
    assert result["a"][0].tz_localize(None) == result["c"][0]


def test_recursive_query(t):
    query = (
        "WITH RECURSIVE r AS (SELECT z, 1 AS k FROM t UNION ALL "
        "SELECT {} , k + 1 FROM r WHERE k < 3) SELECT max(z) AS z FROM r"
    )
    result = sql(query.format("z + INTERVAL 1 DAY"), t=t).collect()
    assert result["z"][0] == pd.Timestamp("2021-11-09 01:30", tz=NEW_YORK)
    with pytest.raises(SQLError, match="with a zone"):
        sql(query.format("z::TIMESTAMP"), t=t)


@pytest.mark.parametrize(
    "value, message",
    [
        ("z AT TIME ZONE 'Mars/Base'", "unknown time zone"),
        ("z AT TIME ZONE zone", "must be a constant"),
        ("zone AT TIME ZONE 'UTC'", "not a time"),
        ("z + 1", "needs an interval"),
        ("z = zone", "cannot compare"),
    ],
)
def test_errors(t, value, message):
    t["zone"] = "UTC"
    with pytest.raises(SQLError, match=message):
        sql(f"SELECT {value} FROM t", t=t)


@pytest.mark.parametrize(
    "value",
    [
        "zone::TIMESTAMPTZ",
        "extract(timezone FROM z)",
        "z + (INTERVAL (i) DAY + INTERVAL (i) HOUR)",
    ],
)
def test_not_supported(t, value):
    t["zone"], t["i"] = "UTC", 1
    with pytest.raises(UnsupportedSQLError):
        sql(f"SELECT {value} FROM t", t=t)
