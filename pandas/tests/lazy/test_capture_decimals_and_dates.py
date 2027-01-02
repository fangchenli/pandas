"""``capture`` over files with DECIMAL and DATE columns.

Eager pandas reads them as ``Decimal`` and ``datetime.date`` objects. A query gives
the same values, and refuses what is an error in eager pandas.
"""

import datetime
from decimal import Decimal

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import scan
from pandas.lazy.capture import (
    CaptureError,
    capture,
)

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

DAY = datetime.date(1996, 3, 1)


@pytest.fixture(scope="module", params=[0, 0.2], ids=["full", "missing"])
def path(request, tmp_path_factory):
    rng = np.random.default_rng(4)
    n = 400
    gone = rng.random((n, 3)) < request.param
    cents = rng.integers(-500_000, 900_000, n)
    price = [
        None if m else Decimal(int(c)) / 100
        for c, m in zip(cents, gone[:, 0], strict=True)
    ]
    rate = [
        None if m else Decimal(int(c % 11)) / 100
        for c, m in zip(cents, gone[:, 1], strict=True)
    ]
    days = [
        None if m else DAY + datetime.timedelta(int(c % 900) - 400)
        for c, m in zip(cents, gone[:, 2], strict=True)
    ]
    table = pa.table(
        {
            "key": rng.choice(["a", "b", "c", "d"], n),
            "price": pa.array(price, pa.decimal128(15, 2)),
            "rate": pa.array(rate, pa.decimal128(15, 2)),
            "day": pa.array(days, pa.date32()),
            "count": rng.integers(1, 9, n),
            "weight": rng.random(n),
        }
    )
    file = str(tmp_path_factory.mktemp("files") / "sales.parquet")
    pq.write_table(table, file)
    return file


def plain(out):
    """The values of a result as lists, with one kind of missing value. A group-by of
    decimals gives floats in a column of objects in eager pandas, and of floats here."""
    if isinstance(out, pd.Series):
        out = out.to_frame(out.name or "value")
    if not isinstance(out, pd.DataFrame):
        out = pd.DataFrame({"value": [out]})
    if not isinstance(out.index, pd.RangeIndex):
        if None not in out.index.names:
            out = out.reset_index()
    return [
        [None if pd.isna(v) else v for v in out.iloc[:, i].tolist()]
        for i in range(out.shape[1])
    ]


def check(code, path):
    want = plain(code(pd.read_parquet(path)))
    got = plain(capture(code, scan(path)).collect())
    assert len(got) == len(want)
    for a, b in zip(got, want, strict=True):
        if any(isinstance(v, float) for v in b):
            assert_close(a, b)
        else:
            assert a == b
            # (eager pandas puts the int 0 beside decimals, here it is a Decimal)
            made = [Decimal if type(v) is int else type(v) for v in a + b]
            assert made[: len(a)] == made[len(a) :]


def assert_close(a, b):
    a, b = (np.array(x, dtype=float) for x in (a, b))
    tm.assert_almost_equal(a, b, rtol=1e-9)


def revenue(df):
    df = df.assign(revenue=df["price"] * (1 - df["rate"]))
    return df.groupby("key")["revenue"].sum()


def share(df):
    return df[df["price"] > 0]["price"].sum() / df["price"].sum()


def above_average(df):
    return df[df["price"].astype(float) > df["price"].mean()][["key", "price"]]


def by_month(df):
    day = pd.to_datetime(df["day"])
    df = df[(day >= "1996-01-01") & (day < pd.Timestamp("1997-01-01"))]
    month = pd.to_datetime(df["day"]).dt.month
    return df.assign(month=month).groupby("month")["price"].sum()


def several(df):
    return df.groupby("key").agg(
        total=("price", "sum"),
        mean=("price", "mean"),
        low=("price", "min"),
        first=("day", "min"),
        last=("day", "max"),
        n=("rate", "count"),
    )


WORKS = {
    "revenue": revenue,
    "share": share,
    "above_average": above_average,
    "by_month": by_month,
    "several": several,
    "sum": lambda df: df["price"].sum(),
    "mean": lambda df: df["price"].mean(),
    "std": lambda df: df["price"].std(),
    "var": lambda df: df["price"].var(),
    "median": lambda df: df["price"].median(),
    "max": lambda df: df["price"].max(),
    "nunique": lambda df: df["rate"].nunique(),
    "group_mean": lambda df: df.groupby("key")["price"].mean(),
    "group_std": lambda df: df.groupby("key")["price"].std(),
    "group_median": lambda df: df.groupby("key")["price"].median(),
    "group_last_day": lambda df: df.groupby("key")["day"].max(),
    "transform": lambda df: df.groupby("key")["price"].transform("sum"),
    "where_sum": lambda df: df["price"].where(df["price"] > 0, 0).sum(),
    "where_missing_sum": lambda df: df["price"].where(df["price"] > 0).sum(),
    "mask": lambda df: df["price"].mask(df["price"] > 0),
    "fillna_sum": lambda df: (
        df.assign(price=df["price"].fillna(0)).groupby("key")["price"].sum()
    ),
    "where_missing": lambda df: df["price"].where(df["price"] > 0),
    "where_column": lambda df: df["price"].where(df["price"] > 0, df["rate"]),
    "ratio_of_means": lambda df: df["price"].mean() / df["weight"].mean(),
    "astype_float": lambda df: df["price"].astype(float),
    "astype_float32": lambda df: df["price"].astype("float32"),
    "astype_masked": lambda df: df["price"].astype("Float64"),
    "to_numeric": lambda df: pd.to_numeric(df["price"]),
    "float_first": lambda df: (df["price"].astype(float) * 1.5).sum(),
    "above_number": lambda df: df[df["price"] > 24]["key"],
    "above_float": lambda df: df[df["price"] > 24.5]["key"],
    "above_decimal": lambda df: df[df["price"] >= Decimal("24.50")]["key"],
    "not_equal": lambda df: df["rate"] != Decimal("0.05"),
    "equal_to_float": lambda df: df["rate"] == 0.05,
    "above_int_column": lambda df: df["price"] > df["count"],
    "above_float_column": lambda df: df["price"] > df["weight"],
    "times_int_column": lambda df: df["price"] * df["count"],
    "divided": lambda df: df["price"] / 7,
    "negative": lambda df: 100 - df["price"],
    "between": lambda df: df["price"].between(0, 100),
    "isin": lambda df: df["rate"].isin([Decimal("0.05"), Decimal("0.07")]),
    "fillna": lambda df: df["price"].fillna(0),
    "fillna_decimal": lambda df: df["price"].fillna(Decimal("1.5")),
    "fillna_date": lambda df: df["day"].fillna(DAY),
    "constant": lambda df: df.assign(day=DAY, price=Decimal("1.5")),
    "since": lambda df: df[df["day"] >= DAY],
    "date_equal": lambda df: df["day"] == DAY,
    "date_not_equal": lambda df: df["day"] != DAY,
    "date_between": lambda df: df["day"].between(DAY, datetime.date(1996, 9, 1)),
    "date_isin": lambda df: df["day"].isin([DAY, datetime.date(1996, 9, 1)]),
    "query_dates": lambda df: df.query("day >= @DAY and price > 10"),
    "to_datetime": lambda df: pd.to_datetime(df["day"]),
    "to_datetime_format": lambda df: pd.to_datetime(df["day"], format="%Y-%m-%d"),
    "astype_datetime": lambda df: df["day"].astype("datetime64[ns]"),
    "date_text": lambda df: df["day"].astype(str),
    "year": lambda df: pd.to_datetime(df["day"]).dt.year,
    "by_day": lambda df: df.groupby("day")["price"].sum(),
    "newest_row": lambda df: df.sort_values(["day", "price"]).head(5),
    "where": lambda df: df["price"].where(df["price"] > 0, 0),
    "last_day": lambda df: df[df["day"] == df["day"].max()],
    "largest": lambda df: df[df["price"] == df["price"].max()],
    "self_join": lambda df: df.merge(
        df.groupby("day", as_index=False)["price"].max(), on=["day", "price"]
    ).sort_values(["day", "price", "weight"]),
}


@pytest.mark.parametrize("name", WORKS)
def test_same_as_eager(name, path):
    check(WORKS[name], path)


REFUSED = {
    "times_float": (lambda df: df["price"] * 1.5, "astype"),
    "times_float_column": (lambda df: df["price"] * df["weight"], "astype"),
    "total_times_float": (lambda df: df["price"].sum() * 0.5, "astype"),
    "year_of_date": (lambda df: df["day"].dt.year, "to_datetime"),
    "above_time": (lambda df: df["day"] > pd.Timestamp("1996-03-01"), "to_datetime"),
    "above_text": (lambda df: df["day"] > "1996-03-01", "to_datetime"),
    "sum_of_dates": (lambda df: df["day"].sum(), "not a number"),
}


@pytest.mark.parametrize("name", REFUSED)
def test_error_of_eager_is_refused(name, path):
    code, advice = REFUSED[name]
    with pytest.raises((TypeError, AttributeError)):
        code(pd.read_parquet(path))
    with pytest.raises(CaptureError, match=advice):
        capture(code, scan(path))


def test_time_column_beside_date_is_refused(path):
    def code(df):
        return pd.to_datetime(df["day"]) > DAY

    with pytest.raises(TypeError, match="Invalid comparison"):
        code(pd.read_parquet(path))
    with pytest.raises(CaptureError, match="to_datetime"):
        capture(code, scan(path))


def test_sql_of_inexact_float(path):
    pytest.importorskip("sqlglot")
    with pytest.raises(NotImplementedError, match=r"use Decimal\('0.05'\)"):
        capture(WORKS["equal_to_float"], scan(path)).to_query()


@pytest.mark.parametrize("name", sorted(WORKS.keys() - {"equal_to_float"}))
def test_sql(name, path):
    duckdb = pytest.importorskip("duckdb")
    pytest.importorskip("sqlglot")
    code = WORKS[name]
    want = plain(code(pd.read_parquet(path)))
    con = duckdb.connect()
    con.execute(f"CREATE VIEW df AS SELECT * FROM '{path}'")
    text = capture(code, scan(path)).to_query(dialect="duckdb")
    got = plain(con.execute(text).df())
    for a, b in zip(got, want, strict=True):
        if any(isinstance(v, (float, Decimal)) for v in b):
            assert_close(a, b)
        else:
            assert [same_day(v) for v in a] == [same_day(v) for v in b]


def same_day(value):
    """DuckDB gives a DATE column as times."""
    return pd.Timestamp(value) if isinstance(value, datetime.date) else value


def test_pivot_table(path):
    def code(df):
        return df.pivot_table(
            index="key", columns="count", values="price", aggfunc="sum"
        ).reset_index()

    query = capture(code, scan(path), column_values={"count": list(range(1, 9))})
    got = query.collect()
    want = code(pd.read_parquet(path))
    assert plain(got) == plain(want)
