"""
Group keys that come from one joined table are numbered on that table
(``physical/join/table_keys.py``).
"""

import datetime

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col

pytest.importorskip("pyarrow")

from pandas.lazy.physical.join import table_keys


@pytest.fixture
def numbered(monkeypatch):
    """The keys that were numbered, of small tables too."""
    monkeypatch.setattr(table_keys, "_MIN_ROWS", 10)
    found = []
    joined = table_keys.keys_of_joined_rows

    def noted(*args):
        columns, keys = joined(*args)
        if keys is not None:
            found.append(keys.names)
        return columns, keys

    monkeypatch.setattr(table_keys, "keys_of_joined_rows", noted)
    return found


def _tables(backend=None, n=20_000):
    rng = np.random.default_rng(0)
    sales = pd.DataFrame(
        {
            "customer": rng.integers(0, 300, n),
            "day": rng.integers(0, 50, n),
            "price": rng.integers(0, 100, n) / 4,
            "shop": rng.integers(0, 3, n),
        }
    )
    customers = pd.DataFrame(
        {
            "ck": np.arange(300),
            "name": [f"n{i % 40}" for i in range(300)],
            "city": [None if i % 11 == 0 else f"c{i % 9}" for i in range(300)],
            "age": np.where(np.arange(300) % 13 == 0, np.nan, np.arange(300) % 5),
            "id": [f"id{i}" for i in range(300)],
        }
    )
    days = pd.DataFrame(
        {"dk": np.arange(50), "date": pd.date_range("2020-01-20", periods=50)}
    )
    tables = [sales, customers, days]
    if backend is not None:
        tables = [t.convert_dtypes(dtype_backend=backend) for t in tables]
    return [t.lazy() for t in tables]


def _joined(tables):
    sales, customers, days = tables
    return sales.join(customers, left_on="customer", right_on="ck").join(
        days, left_on="day", right_on="dk"
    )


def _check(query):
    result = query.collect()
    fresh = type(query)(query._plan, query._schema)
    expected = fresh.collect(optimize=False, use_physical_planner=False)
    tm.assert_frame_equal(result, expected, check_dtype=False)
    return result


KEYS = {
    "texts": ["name", "city"],
    "unique": ["id", "name", "city"],
    "missing as a group": [
        col("city").fill_null("").alias("filled"),
        col("city").is_null().alias("none"),
        "name",
    ],
    "numbers": ["age", (col("age") * 2).alias("twice")],
    "two tables": [
        "name",
        col("name").str.upper().alias("upper"),
        col("date").dt.year.alias("year"),
        col("date").dt.month.alias("month"),
    ],
    "with others": ["shop", "name", "city", (col("shop") + col("age")).alias("both")],
}


@pytest.mark.parametrize("morsels", [True, False])
@pytest.mark.parametrize("backend", [None, "pyarrow", "numpy_nullable"])
@pytest.mark.parametrize("keys", KEYS)
def test_same_groups(numbered, keys, backend, morsels):
    exprs = [col(k) if isinstance(k, str) else k for k in KEYS[keys]]
    names = [k if isinstance(k, str) else k._ir.name for k in KEYS[keys]]
    query = (
        _joined(_tables(backend))
        .select(*exprs, (col("price") * 2).alias("double"), "price")
        .group_by(*names)
        .agg(
            col("double").sum().alias("total"),
            col("price").count().alias("n"),
            col("price").first().alias("first"),
        )
    )
    with pd.option_context("compute.lazy.morsel_pipelines", morsels):
        result = _check(query)
    assert len(result)
    if keys == "numbers" and backend is not None:
        # (an Arrow float may hold both NaN and missing values)
        return
    assert len(numbered) == (2 if keys == "two tables" else 1)


def test_filter_and_top_rows_of_the_groups(numbered):
    totals = (
        _joined(_tables())
        .select(
            "name", col("city").fill_null("?").alias("city"), col("price").alias("p")
        )
        .group_by("name", "city")
        .agg(col("p").sum().alias("total"), col("p").count().alias("n"))
    )
    _check(totals.filter(col("total") > 600))
    _check(totals.sort("city", "name").head(5))
    _check(totals.sort("total", "name", "city", descending=True).head(5))
    _check(totals.select("total"))
    assert len(numbered) == 4


def test_groups_joined_again(numbered):
    tables = _tables()

    def totals(name):
        return (
            _joined(tables)
            .select("id", col("city").is_null().alias("none"), "price", "shop")
            .group_by("id", "none", "shop")
            .agg(
                col("price").sum().alias(name), col("price").count().alias(f"n_{name}")
            )
        )

    query = totals("a").join(totals("b"), on=["id", "none", "shop"]).sort("id", "shop")
    for concurrent in (True, False):
        with pd.option_context("compute.lazy.concurrent_pipelines", concurrent):
            fresh = type(query)(query._plan, query._schema)
            _check(fresh)
    assert numbered


def test_few_joined_rows_are_not_numbered(numbered):
    sales, customers, days = _tables()
    query = (
        _joined([sales.filter(col("price") == 1), customers, days])
        .select("name", col("city").fill_null("").alias("city"), "price")
        .group_by("name", "city")
        .agg(col("price").sum().alias("total"), col("price").count().alias("n"))
    )
    _check(query)
    assert not numbered


def test_first_equal_rows():
    numbers = table_keys.first_equal_rows
    texts = pd.array(["a", "b", None, "a", "b"], dtype="str")._pa_array
    others = np.array([1.0, 2.0, 1.0, 1.0, np.nan])
    assert numbers([texts, others], 5).tolist() == [0, 1, -1, 0, -1]
    assert numbers([np.array([3, 3, 1])], 3).tolist() == [0, 0, 2]
    assert numbers([np.array(["x", 1], dtype=object)], 2) is None
    day = datetime.date(2020, 1, 1)
    dates = np.array([day, None, day, day.replace(year=2021)], dtype=object)
    assert numbers([dates], 4).tolist() == [0, -1, 0, 3]
    times = np.array([datetime.datetime(2020, 1, 1)], dtype=object)
    assert numbers([times], 1) is None


@pytest.fixture
def with_dates():
    """The tables with a column of Python dates, one of them missing."""
    sales, customers, _ = _tables()
    dates = [datetime.date(2020, 1, 20 + i % 5) for i in range(50)]
    dates[7] = None
    days = pd.DataFrame({"dk": np.arange(50), "date": pd.Series(dates, dtype=object)})
    return [sales, customers, days.lazy()]


@pytest.mark.parametrize("keys", [["date"], ["shop", "date"], ["name", "date", "id"]])
def test_python_dates(numbered, with_dates, keys):
    query = (
        _joined(with_dates)
        .select(*keys, (col("price") * 2).alias("double"))
        .group_by(*keys)
        .agg(col("double").sum().alias("total"), col("double").count().alias("n"))
    )
    result = _check(query)
    assert result["date"].map(type).eq(datetime.date).all()
    assert ("date",) in numbered


@pytest.mark.parametrize("backend", [None, "pyarrow", "numpy_nullable"])
def test_keys_of_the_kept_groups_only(numbered, backend, monkeypatch):
    # a condition on the aggregates runs before the keys are taken
    taken = []
    at = table_keys.TableKeys.at
    monkeypatch.setattr(
        table_keys.TableKeys,
        "at",
        lambda self, rows: taken.append(len(rows)) or at(self, rows),
    )
    groups = (
        _joined(_tables(backend))
        .select("id", col("city").is_null().alias("none"), "shop", "price")
        .group_by("id", "none", "shop")
    )
    # (a key that is counted may be numbered all the same)
    for counted in ("price", "none", "id"):
        totals = groups.agg(col(counted).count().alias("n"))
        kept = _check(totals.filter(col("n") > 30))
        assert taken.pop() == len(kept) > 0
        assert taken == []
        assert numbered.pop() == ("id", "none")
        # with other conditions, and read twice
        _check(totals.filter((col("n") > 30) & (col("shop") == 1)))
        several = totals.filter(col("n") > 25)
        _check(
            several.join(several.select("id").distinct(), on="id").sort("id", "shop")
        )
        _check(totals.filter(col("n") > 30).select("id"))
        _check(totals.filter(col("n") > 10**6))
        taken.clear()
        numbered.clear()
