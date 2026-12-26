"""
Joins of tables with columns of the same name: the names with a suffix depend on what
both sides have, which the optimizer changes when it drops columns or joins the tables
in another order.
"""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    lit,
)
from pandas.lazy.optimize import key_sets


def check(query):
    expected = query.collect(optimize=False, use_physical_planner=False)
    tm.assert_frame_equal(query.collect(), expected)
    assert len(expected)


@pytest.fixture
def tables():
    n = 60_000
    rng = np.random.default_rng(1)
    rows = pd.DataFrame(
        {"k": rng.integers(0, 1000, n), "m": rng.integers(0, 50, n), "v": rng.random(n)}
    )
    each = pd.DataFrame({"k": np.arange(1000), "v": rng.random(1000)})
    few = pd.DataFrame({"m": np.arange(3), "w": rng.random(3)})
    return rows.lazy(), each.lazy(), few.lazy()


def test_reordered_joins_and_a_filter_on_both_columns(tables):
    # the join with ``few`` goes first; the filter was lost
    rows, each, few = tables
    joined = rows.join(each, on="k").filter(col("v_y") > col("v_x")).select("m", "k")
    query = joined.join(few, on="m").group_by("m").agg(col("k").sum().alias("k"))
    check(query.sort("m"))


@pytest.mark.parametrize("columns", [["m", "v_x"], ["m", "v_x", "v_y"]])
def test_reordered_joins_and_a_selection(tables, columns):
    rows, each, few = tables
    joined = rows.join(each, on="k").filter(col("v_y") > 0.5).select(*columns)
    query = joined.join(few, on="m").group_by("m").agg(col("v_x").max().alias("v"))
    check(query.sort("m"))


def test_reordered_joins_with_a_renamed_key(tables):
    rows, each, few = tables
    others = few.rename({"m": "o"}).with_columns(col("o").alias("m"))
    query = rows.join(others, left_on="m", right_on="o").join(each, on="k")
    query = query.group_by("m_x").agg(col("m_y").max().alias("y")).sort("m_x")
    check(query)


def table(**columns):
    return pd.DataFrame(columns).lazy()


def test_column_named_like_one_with_a_suffix():
    # ``v_x`` is a column of the first table, not its ``v`` beside another
    first = table(k=[1, 2, 3], v_x=[1, 2, 3], v=[4, 5, 6])
    second = table(k=[1, 2, 3], w=[7, 8, 9])
    check(first.join(second, on="k").select("v_x", "w"))
    # a key has no suffix, so ``k_x`` is not the key
    joined = first.rename({"v_x": "k_x"}).join(second, on="k")
    check(joined.select("k_x", "w"))
    assert joined.select("k_x").collect().columns.tolist() == ["k_x"]


def test_joins_one_after_another():
    # the first join makes ``v_x``; the second one finds ``v`` on one side only
    a = table(k=[1, 2, 3], v=[1, 2, 3])
    b = table(k=[1, 2, 3], v=[4, 5, 6])
    joined = a.join(b, on="k").join(table(k=[1, 2], v=[7, 8]), on="k")
    for name in ("v_x", "v_y", "v"):
        check(joined.select(name))


def test_column_kept_for_a_sort():
    # ``v`` is kept on the left for the sort alone: the join above has a ``v`` too
    a = table(k=[1, 2, 3], v=[3, 1, 2])
    b = table(k=[1, 2, 3], v=[4, 5, 6])
    joined = a.sort("v").join(b, on="k").join(table(k=[1, 2, 3], v=[7, 8, 9]), on="k")
    check(joined.select("v"))
    check(joined.select("k", "v"))


@pytest.mark.parametrize("read", [["v_x"], ["v_y"], ["v_x", "v_x_x"]])
def test_key_that_both_sides_have(read):
    a = table(v=[1, 2, 3], v_x=[1, 2, 2])
    b = table(v=[1, 2, 2], v_x=[5, 6, 7])
    check(a.join(b, left_on="v_x", right_on="v").select(*read))


@pytest.mark.parametrize("how", ["semi", "anti"])
def test_semi_join_adds_no_suffix(how):
    a = table(k=[1, 2, 3], v=[1, 2, 3], v_x=[4, 5, 6])
    b = table(k=[1, 2, 5], v=[1, 2, 3])
    for names in (["v"], ["v_x"], ["k", "v"]):
        check(a.join(b, on="k", how=how).select(*names))


@pytest.mark.parametrize("how", ["semi", "anti"])
def test_constant_on_the_right_of_a_semi_join(monkeypatch, how):
    monkeypatch.setattr(key_sets, "_repeats", lambda *args: True)
    a, b = table(o=[1, 1, 2], x=[1, 2, 2]), table(o=[1, 1, 5], y=[1, 2, 2])
    right = a.join(b, on="o").select(lit(2).alias("k"))
    check(table(k=[1, 2, 3]).join(right, on="k", how=how))


@pytest.mark.parametrize("keys", [[np.nan], [np.inf, -np.inf, 1.0]])
@pytest.mark.parametrize("others", [[np.nan, 1.0], [np.inf, 1.0, np.nan]])
def test_order_of_joins_on_infinite_and_missing_keys(keys, others):
    # (the range of such a key is no number)
    n = 60_000
    rows = pd.DataFrame({"k": np.resize(keys, n), "m": np.arange(n) % 50})
    each = pd.DataFrame({"k": others, "j": range(len(others))})
    query = rows.lazy().join(each.lazy(), on="k").join(table(m=[0, 1, 2]), on="m")
    query = query.group_by("m").agg(col("j").sum().alias("j")).sort("m")
    expected = query.collect(optimize=False, use_physical_planner=False)
    with tm.assert_produces_warning(None):
        fresh = type(query)(query._plan, query._schema)
        tm.assert_frame_equal(fresh.collect(), expected)
