"""Group-bys that several semi joins read (planning/shared_right_sides.py)."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import sql
from pandas.lazy.optimize import semijoin
from pandas.lazy.plan import (
    Aggregate,
    Join,
)
from pandas.lazy.planning import shared_right_sides
from pandas.lazy.planning.repeated_subplans import share_repeats
from pandas.lazy.walk import each_node

OFTEN = """
    WITH often AS (
      SELECT i_item, week, count(*) AS n FROM store, days, items
      WHERE s_day = d_day AND s_item = i_item GROUP BY i_item, week HAVING count(*) > 2
    )
"""
WEB = """
    SELECT w_who AS who, sum(w_price) AS total FROM web, days
    WHERE w_day = d_day AND week = 1 AND w_item {test} GROUP BY w_who
"""
CATALOG = """
    SELECT c_who, sum(c_price) FROM catalog, days
    WHERE c_day = d_day AND week = 1 AND c_item {test} GROUP BY c_who
"""


def sales(name, n):
    rng = np.random.default_rng([n, ord(name)])
    return pd.DataFrame(
        {
            f"{name}_item": rng.integers(0, 60, n),
            f"{name}_day": rng.integers(0, 40, n),
            f"{name}_who": rng.integers(0, 9, n),
            f"{name}_price": rng.integers(0, 50, n) / 4,
        }
    )


@pytest.fixture
def tables():
    return {
        "store": sales("s", 4_000),
        "web": sales("w", 60),
        "catalog": sales("c", 90),
        "days": pd.DataFrame({"d_day": range(40), "week": np.arange(40) // 7}),
        "items": pd.DataFrame({"i_item": np.arange(60)[::-1]}),
    }


@pytest.fixture(autouse=True)
def low_gates(monkeypatch):
    monkeypatch.setattr(semijoin, "_MIN_ROWS", 0)


def _optimized(query):
    return share_repeats(query._get_optimized_plan())


def _semi_joins(plan):
    return [n for n in each_node(plan) if isinstance(n, Join) and n.how == "semi"]


def _check(text, tables, cut=True):
    """The same as without the change; whether the group-by reads fewer sales."""
    pytest.importorskip("sqlglot")
    query = sql(text, tables)
    plan = _optimized(query)
    changed = shared_right_sides.sides_for_rows_left(plan)
    assert (changed is not plan) == cut
    result = query.collect()
    fresh = type(query)(query._plan, query._schema)
    expected = fresh.collect(optimize=False, use_physical_planner=False)
    keys = list(result.columns)
    tm.assert_frame_equal(
        result.sort_values(keys, ignore_index=True),
        expected.sort_values(keys, ignore_index=True),
    )
    return changed


IN = "IN (SELECT i_item FROM often)"


def test_group_by_for_the_rows_left(tables):
    text = f"{OFTEN} {WEB} UNION ALL {CATALOG}".format(test=IN)
    plan = _check(text, tables)
    # the two that were there read the same group-by, and one is in it
    (counted,) = (
        node
        for node in each_node(plan)
        if isinstance(node, Aggregate) and len(node.group_by) == 2
    )
    ((inner,), outer) = (_semi_joins(counted), _semi_joins(plan))
    assert len(outer) == 3
    assert inner.key_pairs() == [("s_item", "i_item")]
    # both come after the join with the days
    for join in outer:
        if join is not inner:
            below = [n for n in each_node(join.left) if isinstance(n, Join)]
            assert [n.how for n in below] == ["inner"]


def test_three_readers_with_other_names(tables, monkeypatch):
    # (each of the three asks for some twenty of the sixty items)
    monkeypatch.setattr(semijoin, "_MOST_KEYS", 2.0)
    other = "IN (SELECT number FROM (SELECT i_item AS number, n FROM often) x)"
    text = "{} {} UNION ALL {} UNION ALL {}".format(
        OFTEN,
        WEB.format(test=IN),
        CATALOG.format(test=other),
        WEB.replace("week = 1", "week = 2").format(test=IN),
    )
    _check(text, tables)


def test_rows_without_a_match(tables):
    text = f"{OFTEN} {WEB} UNION ALL {CATALOG}".format(test=IN)
    text = text.replace(
        f"AND c_item {IN}",
        "AND NOT EXISTS (SELECT 1 FROM often WHERE i_item = c_item)",
    )
    assert "NOT EXISTS" in text
    _check(text, tables)


@pytest.mark.parametrize("empty", [["web"], ["web", "catalog"], ["store"]])
def test_no_rows(tables, empty):
    pytest.importorskip("sqlglot")
    for name in empty:
        tables[name] = tables[name].iloc[:0]
    text = f"{OFTEN} {WEB} UNION ALL {CATALOG}".format(test=IN)
    query = sql(text, tables)
    fresh = sql(text, tables)
    expected = fresh.collect(optimize=False, use_physical_planner=False)
    tm.assert_frame_equal(
        query.collect().sort_values("who", ignore_index=True),
        expected.sort_values("who", ignore_index=True),
        check_dtype=False,
    )


def test_group_by_that_is_read_itself(tables):
    # its other groups are asked for too
    both = f"{OFTEN} {WEB} UNION ALL {CATALOG}".format(test=IN)
    _check(f"{both} UNION ALL SELECT i_item, n FROM often", tables, cut=False)


def test_many_rows_left(tables):
    text = f"{OFTEN} {WEB} UNION ALL {CATALOG}".format(test=IN)
    tables["web"] = sales("w", 3_000)
    _check(text, tables, cut=False)


def test_key_that_may_be_missing(tables):
    tables["web"]["w_item"] = tables["web"]["w_item"].astype(float)
    tables["web"].loc[3, "w_item"] = np.nan
    text = f"{OFTEN} {WEB} UNION ALL {CATALOG}".format(test=IN)
    _check(text, tables, cut=False)


def test_memory_budget(tables):
    # the rows that are left would be held for both readers
    pytest.importorskip("sqlglot")
    text = f"{OFTEN} {WEB} UNION ALL {CATALOG}".format(test=IN)
    query = sql(text, tables)
    expected = sql(text, tables).collect()
    result = query.collect(memory_budget=10**9)
    tm.assert_frame_equal(
        result.sort_values(["who", "total"], ignore_index=True),
        expected.sort_values(["who", "total"], ignore_index=True),
    )
