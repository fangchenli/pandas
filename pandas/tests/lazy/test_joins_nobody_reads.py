"""
A left join to a table that has each key once, of which nothing is read, is left out
(pandas/lazy/optimize/projection_pruning.py).
"""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col
from pandas.lazy.optimize import Optimizer
from pandas.lazy.plan import Join
from pandas.lazy.walk import each_node

MODES = {
    "engine": {},
    "reference": {"use_physical_planner": False},
    "as written": {"optimize": False},
}


@pytest.fixture(params=["numpy", "pyarrow"])
def stored(request):
    if request.param == "numpy":
        return lambda frame: frame.lazy()
    return lambda frame: frame.convert_dtypes(dtype_backend="pyarrow").lazy()


@pytest.fixture
def sales(stored):
    rng = np.random.default_rng(3)
    code = rng.integers(0, 30, 500).astype(float)
    code[::19] = np.nan
    text = rng.choice(["a b", "c", "d  e", None], 500)
    return stored(
        pd.DataFrame({"code": code, "text": text, "n": rng.integers(1, 9, 500)})
    )


def _joins(query):
    plan = Optimizer().optimize(query._plan)
    return [node for node in each_node(plan) if isinstance(node, Join)]


def _same_in_every_mode(query):
    expected = query.collect(optimize=False, use_physical_planner=False)
    for mode in MODES.values():
        tm.assert_frame_equal(query.collect(**mode), expected)


# the most frequent text of each code, as a lookup: each code once
def _names(sales):
    return sales.group_by("code").agg(col("text").max().alias("name"))


QUERIES = {
    "a group-by": lambda sales: sales.join(_names(sales), on="code", how="left"),
    "keys of two names": lambda sales: sales.join(
        _names(sales).select(col("code").alias("key"), "name"),
        left_on="code",
        right_on="key",
        how="left",
    ),
    "a distinct": lambda sales: sales.join(
        sales.select("code", col("n").alias("m")).distinct("code"),
        on="code",
        how="left",
    ),
    "filtered and sorted": lambda sales: sales.join(
        _names(sales).filter(col("name") != "c").sort("name"),
        on="code",
        how="left",
    ),
}


@pytest.mark.parametrize("name", QUERIES)
def test_left_out(sales, name):
    joined = QUERIES[name](sales)
    unread = joined.select("code", "n", (col("n") * 2).alias("twice"))
    assert _joins(unread) == []
    _same_in_every_mode(unread)
    # (a group-by, a filter and a count above it read nothing of it either)
    grouped = joined.group_by("code").agg(col("n").sum().alias("s")).sort("code")
    assert _joins(grouped) == []
    _same_in_every_mode(grouped)
    counted = joined.filter(col("n") > 4).agg(col("n").count().alias("rows"))
    assert _joins(counted) == []
    _same_in_every_mode(counted)
    read = joined.select("code", joined.schema.names[-1])
    assert len(_joins(read)) == 1
    _same_in_every_mode(read)


def test_kept_where_rows_may_change(sales):
    # a key that is there twice gives rows twice
    twice = sales.select("code", col("n").alias("m")).distinct()
    query = sales.join(twice, on="code", how="left").select("code", "n")
    assert len(_joins(query)) == 1
    _same_in_every_mode(query.sort("code", "n"))
    # an inner join drops the rows without a match
    names = _names(sales).filter(col("name") != "c")
    query = sales.join(names, on="code", how="inner").select("code", "n")
    assert len(_joins(query)) == 1
    # a frame as it was read may have a key twice
    frame = pd.DataFrame({"code": [1.0, 2.0], "name": ["x", "y"]})
    query = sales.join(frame.lazy(), on="code", how="left").select("code", "n")
    assert len(_joins(query)) == 1


def test_kept_where_a_column_changes(stored):
    # (the key of whole numbers comes out as floats beside a key of floats)
    left = stored(pd.DataFrame({"k": [1, 2, 3], "v": [1.5, 2.5, 3.5]}))
    right = stored(pd.DataFrame({"k": [1.0, 2.0], "w": [1, 2]}))
    lookup = right.group_by("k").agg(col("w").sum().alias("w"))
    query = left.join(lookup, on="k", how="left").select("k", "v")
    before, after = left.schema["k"], query.schema["k"]
    assert len(_joins(query)) == (0 if before == after else 1)
    _same_in_every_mode(query)
    # a column of the left table that takes a suffix
    named = left.join(
        lookup.select(col("k").alias("key"), col("w").alias("v")),
        left_on="k",
        right_on="key",
        how="left",
    )
    assert len(_joins(named.select("k", "v_x"))) == 1
    _same_in_every_mode(named.select("k", "v_x"))


def test_what_feeds_the_lookup_is_not_computed(sales):
    # (a text function on every row, for a value that is not read)
    cleaned = sales.with_columns(
        col("text").str.replace(r"\s+", " ", regex=True).alias("clean")
    )
    names = cleaned.group_by("code").agg(col("clean").max().alias("name"))
    query = cleaned.join(names, on="code", how="left").select("code", "n")
    plan = Optimizer().optimize(query._plan)
    assert "str_replace" not in repr(plan)
    _same_in_every_mode(query)
