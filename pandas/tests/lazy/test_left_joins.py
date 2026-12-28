"""
Left joins that lose their rows without a match, or are made after another join
(pandas/lazy/optimize/left_joins.py).
"""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    lit,
)
from pandas.lazy.optimize import Optimizer
from pandas.lazy.optimize.left_joins import InnerForLeft
from pandas.lazy.plan import (
    Join,
    Project,
)
from pandas.lazy.walk import each_node


@pytest.fixture(params=["numpy", "pyarrow"])
def stored(request):
    if request.param == "numpy":
        return lambda frame: frame.lazy()
    return lambda frame: frame.convert_dtypes(dtype_backend="pyarrow").lazy()


@pytest.fixture
def sales(stored):
    rng = np.random.default_rng(0)
    day = rng.integers(0, 50, 400).astype(float)
    day[::17] = np.nan
    return stored(pd.DataFrame({"order": range(400), "day": day, "n": 1}))


@pytest.fixture
def returns(stored):
    order = np.repeat(np.arange(0, 400, 5), 2)
    amount = np.arange(160.0)
    amount[::7] = np.nan
    return stored(
        pd.DataFrame({"r_order": order, "amount": amount, "whole": range(160)})
    )


@pytest.fixture
def days(stored):
    return stored(pd.DataFrame({"d_day": range(20, 24), "week": [3, 3, 3, 4]}))


def _joins(query):
    plan = Optimizer().optimize(query._plan)
    return [node for node in each_node(plan) if isinstance(node, Join)]


def _check(query, hows):
    """The kinds of the joins of the plan, from the last one to the first."""
    assert [join.how for join in _joins(query)] == hows
    expected = query.collect(optimize=False, use_physical_planner=False)
    tm.assert_frame_equal(query.collect(), expected)


@pytest.mark.parametrize(
    "test, how",
    [
        (col("amount") > 20, "inner"),
        (col("amount") == 5, "inner"),
        (col("amount").is_not_null(), "inner"),
        ((col("amount") > 20) & (col("n") == 1), "inner"),
        ((col("amount") > 90) | (col("amount") < 20), "inner"),
        ((col("amount") > 90) | (col("n") == 1), "left"),
        (col("amount").is_null(), "left"),
        (col("amount") != 5, "left"),
        (col("amount").fill_null(50) > 20, "left"),
        (~(col("amount") > 20), "left"),
        (col("n") == 1, "left"),
    ],
)
def test_filter_that_no_missing_value_passes(sales, returns, test, how):
    rows = sales.join(returns, left_on="order", right_on="r_order", how="left")
    _check(rows.filter(test).select("order", "n", "amount"), [how])


def test_types_of_a_left_join(sales, returns):
    # whole numbers of the right table are floats after a left join
    rows = sales.join(returns, left_on="order", right_on="r_order", how="left")
    _check(rows.filter(col("amount") > 20), ["inner"])
    _check(rows.filter(col("amount") > 20).select("whole", "r_order"), ["inner"])


def test_join_by_a_right_column(sales, returns, stored):
    amounts = stored(pd.DataFrame({"a": range(0, 160, 3), "kind": 1}))
    rows = sales.join(returns, left_on="order", right_on="r_order", how="left")
    _check(rows.join(amounts, left_on="amount", right_on="a"), ["inner", "inner"])
    # missing keys match each other
    amounts = stored(pd.DataFrame({"a": [np.nan, 3.0], "kind": 1}))
    query = rows.join(amounts, left_on="amount", right_on="a")
    assert "left" in [join.how for join in _joins(query)]
    expected = query.collect(optimize=False, use_physical_planner=False)
    assert len(expected) > 300
    tm.assert_frame_equal(query.collect(), expected)


@pytest.mark.parametrize("how", ["inner", "semi", "anti"])
def test_join_by_a_left_column_goes_first(sales, returns, days, how):
    # (one row for each day: the order of the rows is the same)
    days = (
        days.group_by("d_day")
        .agg(col("week").max().alias("week"))
        .filter(col("week") == 3)
    )
    rows = sales.join(returns, left_on="order", right_on="r_order", how="left")
    query = rows.join(days, left_on="day", right_on="d_day", how=how)
    _check(query, ["left", how])


@pytest.mark.parametrize("how", ["inner", "semi", "anti"])
def test_join_by_a_renamed_column_goes_first(sales, returns, days, how):
    days = days.group_by("d_day").agg(col("week").max().alias("week"))
    rows = sales.join(returns, left_on="order", right_on="r_order", how="left")
    rows = rows.select("n", "whole", col("day").alias("at"), "order")
    rows = rows.select("at", (col("whole") + col("n")).alias("more"), lit(0).alias("z"))
    query = rows.join(days, left_on="at", right_on="d_day", how=how)
    _check(query, ["left", how])


def test_join_by_a_computed_column(sales, returns, days):
    days = days.group_by("d_day").agg(col("week").max().alias("week"))
    rows = sales.join(returns, left_on="order", right_on="r_order", how="left")
    computed = rows.select("whole", (col("day") + 1).alias("at"))
    _check(computed.join(days, left_on="at", right_on="d_day"), ["inner", "left"])
    # nor below a number of rows, which has all of them
    counted = rows.select(col("day"), col("n").cum_sum().alias("so far"))
    _check(counted.join(days, left_on="day", right_on="d_day"), ["inner", "left"])
    # a name that the join would give twice
    named = rows.select(col("day"), col("amount").alias("a"))
    twice = named.join(days.rename({"week": "amount"}), left_on="day", right_on="d_day")
    _check(twice, ["inner", "left"])


def test_two_left_joins(sales, returns, days):
    more = returns.rename({"amount": "a2", "whole": "w2", "r_order": "r2"})
    rows = sales.join(returns, left_on="order", right_on="r_order", how="left")
    rows = rows.join(more, left_on="order", right_on="r2", how="left")
    days = days.group_by("d_day").agg(col("week").max().alias("week"))
    query = rows.join(days, left_on="day", right_on="d_day")
    _check(query, ["left", "left", "inner"])


def test_keys_that_repeat_keep_the_order(sales, returns, stored):
    # each match in the first table with each in the second: the order of the rows shows
    # which join came first
    days = stored(pd.DataFrame({"d_day": [20, 20, 21], "week": [1, 2, 3]}))
    rows = sales.join(returns, left_on="order", right_on="r_order", how="left")
    query = rows.join(days, left_on="day", right_on="d_day")
    _check(query, ["inner", "left"])


def test_columns_of_the_same_name(sales, returns, days):
    days = days.rename({"week": "amount"})
    rows = sales.join(returns, left_on="order", right_on="r_order", how="left")
    query = rows.join(days, left_on="day", right_on="d_day")
    _check(query, ["inner", "left"])


def test_left_join_that_is_read_twice(sales, returns, days):
    rows = sales.join(returns, left_on="order", right_on="r_order", how="left")
    some = rows.join(days, left_on="day", right_on="d_day").select("order", "week")
    query = rows.join(some, on="order", how="semi")
    expected = query.collect(optimize=False, use_physical_planner=False)
    tm.assert_frame_equal(query.collect(), expected)


def test_no_casts_of_columns_that_nobody_reads():
    # whole numbers are floats after a left join: a cast of them between the joins would
    # keep these from being put in another order (TPC-DS q49)
    sales = pd.DataFrame({"order": range(9), "day": 1, "n": 1})
    returns = pd.DataFrame({"r_order": range(9), "amount": 2.0})
    rows = sales.lazy().join(
        returns.lazy(), left_on="order", right_on="r_order", how="left"
    )
    rows = rows.filter(col("amount") > 1).select(*sales, "r_order", "amount")
    query = rows.group_by("day").agg(col("amount").sum().alias("amount"))
    plan = InnerForLeft().optimize(query._plan)
    casts = [
        node
        for node in each_node(plan)
        if isinstance(node, Project) and "Cast" in str(node)
    ]
    assert not casts
    _check(query, ["inner"])
