"""
Conditions on a number that several columns make (pandas/lazy/optimize/tested_values.py)
and small filtered tables that are counted (optimize/filtered_keys.py).
"""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    when,
)
from pandas.lazy.optimize import (
    Optimizer,
    early_groups,
)
from pandas.lazy.optimize.filtered_keys import rows_in_range
from pandas.lazy.optimize.join_reorder import rows_of_joins
from pandas.lazy.optimize.key_sets import never_missing
from pandas.lazy.optimize.tested_values import distinct_values
from pandas.lazy.plan import Aggregate
from pandas.lazy.walk import each_node


@pytest.fixture(autouse=True)
def few_rows(monkeypatch):
    monkeypatch.setattr(early_groups, "_EARLY_MIN_ROWS", 0)


@pytest.fixture
def orders():
    rng = np.random.default_rng(0)
    n = 20_000
    sold = rng.integers(0, 1_000, n)
    return pd.DataFrame(
        {
            "sold": sold,
            "shipped": sold + rng.integers(0, 50, n),
            "place": rng.integers(0, 4, n),
            "price": rng.integers(1, 90, n) / 4,
        }
    )


def _by_delay(query, delay, value=1):
    waits = [delay <= 10, (delay > 10) & (delay <= 30), delay > 30]
    inputs = [
        when(wait).then(value).otherwise(0).alias(f"wait{i}")
        for i, wait in enumerate(waits)
    ]
    return (
        query.select("place", *inputs)
        .group_by("place")
        .agg(*(col(f"wait{i}").sum().alias(f"wait{i}") for i in range(3)))
    )


def _groupbys(query):
    plan = Optimizer().optimize(query._plan)
    return [node for node in each_node(plan) if isinstance(node, Aggregate)]


def _check(query, n_groupbys):
    assert len(_groupbys(query)) == n_groupbys
    expected = query.collect(optimize=False, use_physical_planner=False)
    tm.assert_frame_equal(query.collect(), expected)


@pytest.mark.parametrize("value", [1, col("price")])
@pytest.mark.parametrize("backend", ["numpy", "pyarrow"])
def test_difference_of_two_columns(orders, value, backend):
    if backend == "pyarrow":
        orders = orders.convert_dtypes(dtype_backend="pyarrow")
    query = _by_delay(orders.lazy(), col("shipped") - col("sold"), value)
    _check(query, 2)


def test_difference_that_is_missing(orders):
    orders.loc[::7, "sold"] = np.nan
    query = _by_delay(orders.lazy(), col("shipped") - col("sold"))
    _check(query, 2)
    # (a condition can ask for the missing ones)
    delay = col("shipped") - col("sold")
    inputs = [
        when(delay.is_null()).then(1).otherwise(0).alias("open"),
        when(delay > 5).then(1).otherwise(0).alias("late"),
    ]
    query = (
        orders.lazy()
        .select("place", *inputs)
        .group_by("place")
        .agg(col("open").sum().alias("open"), col("late").sum().alias("late"))
    )
    _check(query, 2)


def test_two_numbers_are_not_one(orders):
    # each has few values, but there are many pairs of them
    inputs = [
        when(col("shipped") - col("sold") > 10).then(1).otherwise(0).alias("a"),
        when(col("shipped") + col("sold") > 10).then(1).otherwise(0).alias("b"),
    ]
    query = (
        orders.lazy()
        .select("place", *inputs)
        .group_by("place")
        .agg(col("a").sum().alias("a"), col("b").sum().alias("b"))
    )
    _check(query, 1)


def test_number_with_many_values(orders):
    query = _by_delay(orders.lazy(), col("shipped") * col("sold"))
    _check(query, 1)


def test_distinct_values(orders):
    plan = orders.lazy().filter(col("place") > 1)._plan
    delay = (col("shipped") - col("sold"))._ir
    assert distinct_values(plan, delay) == 50
    named = orders.lazy().select((col("shipped") - 1).alias("s"), "sold")._plan
    assert distinct_values(named, (col("s") - col("sold"))._ir) == 50
    assert distinct_values(plan, (col("shipped") / col("sold"))._ir) is None


def test_column_that_a_filter_fixes(orders):
    # one of ten years: there are 12 groups for each place, not 120
    n = np.arange(len(orders))
    rows = orders.assign(year=1995 + n % 10, month=n // 10 % 12 + 1).lazy()
    in_year = rows.filter(col("year") == 2000)
    names = {"place", "year", "month"}
    assert early_groups._combinations(in_year._plan, names) == 48
    either = rows.filter(col("year").isin([1999, 2000]))._plan
    assert early_groups._combinations(either, names) == 96
    inputs = [
        when(col("month") == m).then(col("price")).otherwise(0).alias(f"m{m}")
        for m in range(1, 13)
    ]
    query = (
        in_year.select("place", "year", *inputs)
        .group_by("place", "year")
        .agg(*(col(f"m{m}").sum().alias(f"m{m}") for m in range(1, 13)))
    )
    _check(query, 2)


@pytest.fixture
def days():
    n = 70_000
    return pd.DataFrame({"day": np.arange(n), "year": 1900 + np.arange(n) // 365})


def test_rows_in_range(days):
    year = days.lazy().filter(col("year") == 2000)
    first = 100 * 365
    assert rows_in_range(year._plan, "day", 0, 70_000) == 365
    assert rows_in_range(year._plan, "day", first + 10, first + 19) == 10
    assert rows_in_range(year._plan, "day", 0, 99) == 0
    renamed = year.select(col("day").alias("key"))._plan
    assert rows_in_range(renamed, "key", 0, first) == 1
    # nothing to count, or not by numbers
    assert rows_in_range(days.lazy()._plan, "day", 0, 99) is None
    texts = days.assign(year=days["year"].astype(str)).lazy()
    assert rows_in_range(texts.filter(col("year") == "2000")._plan, "day", 0, 9) is None


def test_rows_in_range_of_a_changed_frame(days):
    query = days.lazy().filter(col("year") == 2000)
    assert rows_in_range(query._plan, "day", 0, 70_000) == 365
    # (an estimate may stay as it was, the result may not)
    days.loc[:, "year"] = 2000
    assert len(query.collect()) == 70_000


def test_rows_of_a_join_with_one_year(days):
    # sold on days of four years, the days of one of which are asked for
    rng = np.random.default_rng(0)
    first = 98 * 365
    sales = pd.DataFrame({"sold": rng.integers(first, first + 4 * 365, 100_000)})
    year = days.lazy().filter(col("year") == 2000)
    joined = sales.lazy().join(year, left_on="sold", right_on="day")
    assert rows_of_joins(joined._plan, counted=True) == pytest.approx(25_000, rel=0.1)
    assert rows_of_joins(joined._plan) < 10_000


@pytest.mark.parametrize(
    "expr, expected",
    [
        (col("whole") - 1, True),
        (col("whole") * col("whole"), True),
        (col("whole") - col("float"), False),
        (col("float").is_null(), True),
        (col("float").fill_null(0), False),
        (col("whole") / 2, False),
    ],
)
def test_never_missing_when_computed(expr, expected):
    frame = pd.DataFrame({"whole": [1, 2], "float": [1.0, np.nan]})
    plan = frame.lazy().select(expr.alias("x"))._plan
    assert never_missing(plan, "x") is expected
