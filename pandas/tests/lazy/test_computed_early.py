"""
Columns computed from texts of a small table before its join
(pandas/lazy/optimize/computed_early.py).
"""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    concat,
)
from pandas.lazy.optimize import (
    Optimizer,
    computed_early,
)
from pandas.lazy.plan import (
    Join,
    Project,
)
from pandas.lazy.walk import each_node


@pytest.fixture(autouse=True)
def few_rows(monkeypatch):
    monkeypatch.setattr(computed_early, "_MIN_ROWS", 0)


@pytest.fixture(params=["numpy", "pyarrow"])
def tables(request):
    rng = np.random.default_rng(0)
    sales = pd.DataFrame({"item": rng.integers(0, 12, 500), "price": rng.random(500)})
    brand = ["Ann", None, "", "bob"] * 3
    items = pd.DataFrame({"i_item": range(12), "brand": brand, "size": range(12)})
    if request.param == "pyarrow":
        sales, items = (
            f.convert_dtypes(dtype_backend="pyarrow") for f in (sales, items)
        )
    return sales.lazy(), items.lazy()


def _below_join(query, how="right"):
    """The projections below the joins of the plan that compute a column."""
    plan = Optimizer().optimize(query._plan)
    return [
        node
        for join in each_node(plan)
        if isinstance(join, Join)
        for node in each_node(getattr(join, how))
        if isinstance(node, Project) and "Call(" in repr([e._ir for e in node.exprs])
    ]


def _check(query, n_below, how="right"):
    assert len(_below_join(query, how)) == n_below
    expected = query.collect(optimize=False, use_physical_planner=False)
    tm.assert_frame_equal(query.collect(), expected)


KEYS = [col("brand").fill_null("").alias("key"), col("brand").is_null().alias("no")]


def test_keys_of_a_group_by(tables):
    sales, items = tables
    rows = sales.join(items, left_on="item", right_on="i_item")
    query = (
        rows.select("price", *KEYS)
        .group_by("key", "no")
        .agg(col("price").max().alias("m"))
    )
    _check(query, 1)


def test_one_projection_after_the_other(tables):
    sales, items = tables
    rows = sales.join(items, left_on="item", right_on="i_item")
    query = rows.select("price", "brand", KEYS[0]).select(
        "price", "key", col("brand").str.upper().alias("upper")
    )
    _check(query, 1)


def test_name_that_a_table_has(tables):
    sales, items = tables
    items = items.rename({"size": "key"})
    rows = sales.join(items, left_on="item", right_on="i_item")
    _check(rows.select(KEYS[0], (col("key") + 1).alias("next")), 1)
    # and the other table, with a suffix after the join
    sales = sales.rename({"price": "key"})
    rows = sales.join(items, left_on="item", right_on="i_item")
    _check(rows.select(KEYS[0], "key_x", "key_y"), 1)


def test_left_join(tables):
    sales, items = tables
    some = items.filter(col("size") < 6)
    # a row without a match has no brand
    rows = sales.join(some, left_on="item", right_on="i_item", how="left")
    _check(rows.select("price", *KEYS), 0)


def test_through_a_join_above(tables):
    sales, items = tables
    sizes = items.select(col("size").alias("s"), col("i_item").alias("j"))
    rows = sales.join(items, left_on="item", right_on="i_item")
    rows = rows.join(sizes, left_on="item", right_on="j", how="left")
    _check(rows.select("price", "s", *KEYS), 1)


def test_join_that_is_read_twice(tables):
    # each reader would have a join of its own
    sales, items = tables
    rows = sales.join(items, left_on="item", right_on="i_item")
    first = rows.select("price", KEYS[0])
    second = rows.select("price", col("brand").str.lower().alias("key"))
    _check(concat([first, second]), 0)


def test_table_joined_with_itself(tables):
    items = tables[1]
    rows = items.join(items, left_on="i_item", right_on="size")
    query = rows.select(col("brand_y").fill_null("").alias("key"), "brand_x")
    _check(query, 0)  # (as many rows as the table)


def test_what_stays_above(tables, monkeypatch):
    sales, items = tables
    rows = sales.join(items, left_on="item", right_on="i_item")
    # numbers, and what may fail
    _check(rows.select("price", col("size").fill_null(0).alias("s")), 0)
    _check(rows.select("price", col("brand").str.len().alias("s")), 0)
    # a table with as many rows as the join
    monkeypatch.setattr(computed_early, "_ROWS_PER_ROW", 1000)
    _check(rows.select("price", *KEYS), 0)
