"""Texts stay numbers between a group-by and what reads them
(physical/numbered_texts.py)."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    concat,
    lit,
    sql,
    when,
)
from pandas.lazy.physical import late


@pytest.fixture
def frames():
    """Sales of items, of which some have no kind."""
    rng = np.random.default_rng(3)
    n = 60_000
    items = pd.DataFrame(
        {
            "item": range(3_000),
            "name": [f"the item with number {i % 2_500}" for i in range(3_000)],
            "kind": pd.Series([f"k{i % 7}" for i in range(3_000)], dtype="str"),
        }
    )
    items.loc[::11, "kind"] = None
    items["name"] = items["name"].astype("str")
    sales = pd.DataFrame(
        {
            "sold": rng.integers(0, 3_000, n),
            "month": rng.integers(0, 12, n),
            "paid": rng.integers(0, 99, n).astype("float64"),
        }
    )
    return {"sales": sales, "items": items}


@pytest.fixture
def groups(frames):
    """20,000 groups or more by a name, a kind and a month."""
    joined = (
        frames["sales"]
        .lazy()
        .join(frames["items"].lazy(), left_on="sold", right_on="item")
    )
    return joined.group_by("name", "kind", "month").agg(col("paid").sum().alias("all"))


def check(query, most_read=None):
    """The result is right, and at most ``most_read`` texts were put together."""
    query.collect()
    late.stats["rows"] = 0
    found = query.collect()
    read = late.stats["rows"]
    with pd.option_context("compute.lazy.late_gather", False):
        tm.assert_frame_equal(found, query.collect())
    expected = query.collect(optimize=False, use_physical_planner=False)
    expected = expected.astype(found.dtypes)
    order = {"by": list(found.columns), "ignore_index": True}
    tm.assert_frame_equal(found.sort_values(**order), expected.sort_values(**order))
    if most_read is not None:
        assert read <= most_read


def test_groups_of_groups(groups):
    query = groups.group_by("name", "kind").agg(col("all").max().alias("most"))
    check(query.group_by("kind").agg(col("most").sum().alias("sum")), 100)


@pytest.mark.parametrize(
    "value",
    [
        col("kind").fill_null("none"),
        col("kind").is_null(),
        col("kind").str.upper(),
        col("kind") == "k3",
        col("kind").str.len(),
        when(col("month") > 3).then(col("kind")).otherwise(None),
        when(col("month") >= 0).then(col("kind")).otherwise(None),
        when(col("month") > 3).then(col("kind")).otherwise(lit("early")),
        when(col("kind") == "k3").then(col("name")).otherwise(None),
    ],
)
def test_values_of_texts(groups, value):
    query = groups.select(value.alias("value"), col("all"), col("month"))
    check(query)
    check(query.group_by("value").agg(col("all").sum().alias("sum")))


def test_text_of_a_dropped_row(frames):
    # "none" is no number, but no row has it when the texts become numbers
    items = frames["items"]
    items["size"] = [str(i % 9) if i % 9 else "none" for i in range(len(items))]
    items["size"] = items["size"].astype("str")
    joined = frames["sales"].lazy().join(items.lazy(), left_on="sold", right_on="item")
    query = joined.group_by("size", "sold").agg(col("paid").sum().alias("all"))
    query = query.filter(col("size") != "none")
    check(query.select(col("size").cast("int64").alias("size"), "all"))


def test_union(groups):
    one = groups.select("kind", "name", "all")
    others = [
        one.filter(col("all") > 100),
        one.select(lit(None).cast("str").alias("kind"), "name", "all"),
        one.select(col("name").alias("kind"), col("kind").alias("name"), "all"),
        one.select(lit("other").alias("kind"), "name", "all"),
    ]
    for other in others:
        both = concat([one, other])
        check(both)
        check(both.group_by("kind").agg(col("all").count().alias("n")))


def test_rollup(frames):
    # (TPC-DS q67)
    query = """
        SELECT * FROM (
            SELECT kind, name, month, total,
                   rank() OVER (PARTITION BY kind ORDER BY total DESC) AS place
            FROM (SELECT kind, name, month, sum(paid) AS total
                  FROM sales, items WHERE sold = item
                  GROUP BY ROLLUP (kind, name, month)) AS a) AS b
        WHERE place <= 5
        ORDER BY kind NULLS FIRST, name NULLS FIRST, month NULLS FIRST, total, place
    """
    check(sql(query, frames), 5_000)


@pytest.mark.parametrize("having", [col("name") > "the item with number 7", None])
def test_text_that_the_filter_reads(groups, having):
    query = groups.group_by("name").agg(
        col("all").sum().alias("sum"), col("kind").count().alias("n")
    )
    check(query if having is None else query.filter(having))
