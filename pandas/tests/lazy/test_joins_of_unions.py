"""A selective join of a union, made in each input (``optimize/joins_of_unions.py``)."""

import numpy as np
import pytest

import pandas as pd
from pandas import DataFrame
import pandas._testing as tm
from pandas.lazy import (
    col,
    concat,
    lit,
)
from pandas.lazy.optimize import joins_of_unions
from pandas.lazy.plan import (
    Concat,
    Join,
)
from pandas.lazy.walk import each_node


@pytest.fixture(autouse=True)
def _low_gate(monkeypatch):
    monkeypatch.setattr(joins_of_unions, "_UNION_MIN_ROWS", 0)


@pytest.fixture
def sales():
    rng = np.random.default_rng(3)
    return DataFrame({"day": rng.integers(0, 400, 3000), "price": rng.random(3000)})


@pytest.fixture
def returns(sales):
    out = sales.iloc[::3].reset_index(drop=True)
    out["price"] = -out["price"]
    return out


@pytest.fixture
def days():
    return DataFrame({"key": np.arange(500), "month": np.arange(500) // 30})


def _joined_unions(lf):
    """The unions of joins, and the joins of unions, in the optimized plan of ``lf``."""
    nodes = [*each_node(lf._get_optimized_plan())]
    return (
        sum(isinstance(n, Concat) and isinstance(n.inputs[0], Join) for n in nodes),
        sum(isinstance(n, Join) and isinstance(n.left, Concat) for n in nodes),
    )


def _by_month(sales, returns, days, how="inner"):
    both = concat([sales.lazy(), returns.lazy()])
    if how == "semi":
        kept = days.lazy().filter(col("month") == 3)
        joined = both.join(kept, left_on="day", right_on="key", how="semi")
        return joined.group_by("day").agg(
            col("price").sum().alias("price"), col("price").count().alias("n")
        )
    joined = both.join(days.lazy(), left_on="day", right_on="key", how=how)
    return _of_month(joined)


def _of_month(joined):
    joined = joined.filter(col("month") == 3)
    return joined.group_by("day").agg(
        col("price").sum().alias("price"), col("price").count().alias("n")
    )


def _expected(sales, returns, days):
    both = pd.concat([sales, returns], ignore_index=True)
    both = both[both["day"].isin(days["key"][days["month"] == 3])]
    grouped = both.groupby("day", as_index=False)
    return grouped.agg(price=("price", "sum"), n=("price", "count"))


@pytest.mark.parametrize("how", ["inner", "semi"])
def test_below_the_union(sales, returns, days, how):
    lf = _by_month(sales, returns, days, how)
    assert _joined_unions(lf) == (1, 0)
    result = lf.collect().sort_values("day", ignore_index=True)
    tm.assert_frame_equal(result, _expected(sales, returns, days))


def test_missing_keys_in_one_input(sales, returns, days):
    returns["day"] = returns["day"].astype("float64").where(returns.index % 5 != 0)
    lf = _by_month(sales, returns, days)
    assert _joined_unions(lf) == (1, 0)
    result = lf.collect().sort_values("day", ignore_index=True)
    expected = _expected(sales, returns, days)
    tm.assert_frame_equal(result, expected)


def _with_float_keys(days):
    return days.lazy().with_columns(col("key").cast("float64").alias("key"))


def test_keys_made_floats_for_the_union(sales, returns, days):
    # (as SQL does: the union has floats)
    returns["day"] = returns["day"].astype("float64").where(returns.index % 5 != 0)
    both = concat([sales.lazy(), returns.lazy()])
    lf = _of_month(both.join(_with_float_keys(days), left_on="day", right_on="key"))
    assert _joined_unions(lf) == (1, 0)
    result = lf.collect().sort_values("day", ignore_index=True)
    tm.assert_frame_equal(result, _expected(sales, returns, days))


@pytest.mark.parametrize("floats", [False, True])
def test_large_keys_that_floats_mix_up(sales, returns, days, floats):
    # as floats, some of these keys are equal: only the union has them so
    returns["day"] = returns["day"].astype("float64").where(returns.index % 5 != 0)
    days["key"] += 1 << 53
    right = _with_float_keys(days) if floats else days.lazy()
    both = concat([sales.lazy(), returns.lazy()])
    lf = _of_month(both.join(right, left_on="day", right_on="key"))
    assert _joined_unions(lf) == (0, 1)


def test_not_worth_it_or_not_the_same(sales, returns, days):
    both = concat([sales.lazy(), returns.lazy()])
    # nearly all rows are kept
    most = both.join(days.lazy(), left_on="day", right_on="key")
    assert _joined_unions(
        most.group_by("month").agg(col("price").sum().alias("price"))
    ) == (0, 1)
    # its row labels are seen
    few = days.lazy().filter(col("month") == 3)
    seen = both.join(few, left_on="day", right_on="key")
    assert _joined_unions(seen) == (0, 1)
    assert seen.collect().index.equals(pd.RangeIndex(len(seen.collect())))
    # the union is read by others too
    grouped = seen.group_by("day").agg(col("price").sum().alias("price"))
    total = both.group_by("day").agg(col("price").sum().alias("all"))
    assert _joined_unions(grouped.join(total, on="day")) == (0, 1)


def test_zeros_for_the_union_are_made_after_the_joins(sales, returns, days):
    # (TPC-DS q5: the sales have no refund, the returns no price)
    sold = sales.lazy().select("day", "price", lit(0.0).alias("refund"))
    back = returns.lazy().select(
        "day", lit(0.0).alias("price"), col("price").alias("r")
    )
    back = back.rename({"r": "refund"})
    joined = concat([sold, back]).join(days.lazy(), left_on="day", right_on="key")
    query = joined.filter(col("month") == 3)
    query = query.group_by("day").agg(
        col("price").sum().alias("price"), col("refund").sum().alias("refund")
    )
    joins = [n for n in each_node(query._get_optimized_plan()) if isinstance(n, Join)]
    assert len(joins) == 2
    for join in joins:
        assert "refund" not in join.left.resolve_schema().names
    result = query.collect().sort_values("day", ignore_index=True)
    expected = query.collect(optimize=False, use_physical_planner=False)
    expected = expected.sort_values("day", ignore_index=True)
    tm.assert_frame_equal(result, expected)
