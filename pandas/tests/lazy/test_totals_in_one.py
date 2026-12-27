"""Totals of the same joins under different conditions are taken in one pass
(planning/totals_in_one.py)."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    scan,
)
from pandas.lazy.plan import Aggregate
from pandas.lazy.planning import totals_in_one as module
from pandas.lazy.planning.totals_in_one import totals_in_one
from pandas.lazy.walk import each_node


@pytest.fixture(params=["memory", "file"])
def tables(request, tmp_path, monkeypatch):
    """Sales, and the times and stores of them."""
    monkeypatch.setattr(module, "_MIN_ROWS", 0)
    rng = np.random.default_rng(0)
    n = 6_000
    sales = pd.DataFrame(
        {
            "time": pd.Series(rng.integers(0, 260, n), dtype="float64"),
            "store": rng.integers(0, 12, n),
            "paid": rng.normal(size=n),
            "items": rng.integers(1, 9, n),
        }
    )
    sales.loc[::17, "time"] = np.nan
    times = pd.DataFrame({"t": range(240), "hour": np.arange(240) // 10})
    times["shift"] = pd.Series([1, 2, None, 3] * 60, dtype="Int64")
    stores = pd.DataFrame({"s": range(12), "city": list("abc") * 4})
    frames = {"sales": sales, "times": times, "stores": stores}
    if request.param == "memory":
        return {name: frame.lazy for name, frame in frames.items()}
    for name, frame in frames.items():
        frame.to_parquet(tmp_path / f"{name}.parquet", index=False)
    return {n: lambda n=n: scan(tmp_path / f"{n}.parquet") for n in frames}


def joined(tables, when, stores_first=False, city="a"):
    """The sales in stores of ``city`` at the times ``when``."""
    times = tables["times"]().filter(when)
    stores = tables["stores"]().filter(col("city") == city)
    joins = [(times, "time", "t"), (stores, "store", "s")]
    sales = tables["sales"]()
    for table, key, other in reversed(joins) if stores_first else joins:
        sales = sales.join(table, left_on=key, right_on=other)
    return sales


def side_by_side(totals):
    query = totals[0]
    for total in totals[1:]:
        query = query.join(total, how="cross")
    return query


def passes(query):
    plan = totals_in_one(query._get_optimized_plan())
    return sum(isinstance(node, Aggregate) for node in each_node(plan))


def check(query):
    expected = query.collect(optimize=False, use_physical_planner=False)
    tm.assert_frame_equal(query.collect(), expected)


def test_counts_of_hours(tables):
    # (TPC-DS q88, q90) also if the tables are joined in another order
    query = side_by_side(
        [
            joined(tables, col("hour") == hour, stores_first=hour % 2 == 0)
            .select(col("paid").alias(f"paid {hour}"))
            .agg(col(f"paid {hour}").count().alias(f"at {hour}"))
            for hour in range(8, 13)
        ]
    )
    assert passes(query) == 1
    check(query)


@pytest.mark.parametrize("column", ["paid", "items"])
@pytest.mark.parametrize("function", ["count", "sum", "mean", "min", "max"])
def test_functions(tables, column, function):
    query = side_by_side(
        [
            joined(tables, when).agg(getattr(col(column), function)().alias(name))
            for name, when in [
                ("early", col("hour") < 3),
                ("late", col("hour") > 20),
                ("never", col("hour") > 99),
            ]
        ]
    )
    # (whole numbers with missing ones among them have another type)
    whole = column == "items" and function not in ("count", "sum")
    assert passes(query) == (3 if whole else 1)
    check(query)


def test_condition_that_is_missing(tables):
    query = side_by_side(
        [
            joined(tables, (col("shift") == i) & (col("hour") < 9)).agg(
                col("paid").count().alias(f"{i}"), col("paid").sum().alias(f"sum {i}")
            )
            for i in (1, 2, 3)
        ]
    )
    assert passes(query) == 1
    check(query)


def test_other_condition_on_two_tables(tables):
    query = side_by_side(
        [
            joined(tables, col("hour") == hour, city=city).agg(
                col("paid").count().alias(city)
            )
            for hour, city in [(3, "a"), (4, "b")]
        ]
    )
    assert passes(query) == 2
    check(query)


def test_joins_that_keep_most_rows(tables, monkeypatch):
    # each total asks for its condition in all rows that are left
    query = side_by_side(
        [
            joined(tables, when).agg(col("paid").count().alias(name))
            for name, when in [("no", col("hour") != 3), ("nor", col("hour") != 4)]
        ]
    )
    monkeypatch.setattr(module, "_MOST_ROWS", 0.01)
    assert passes(query) == 2
    monkeypatch.setattr(module, "_MOST_ROWS", 10)
    assert passes(query) == 1
    check(query)
