"""A constant among the keys of a group-by is no key (``ConstantKeyRemoval``), and
the query gives what the plain plan gives."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    lit,
    scan,
)

MODES = [
    {"use_physical_planner": False},
    {"use_physical_planner": True},
    {"use_physical_planner": True, "memory_budget": 200_000},
]


@pytest.fixture(params=MODES, ids=["reference", "physical", "small budget"])
def mode(request):
    return request.param


@pytest.fixture(scope="module")
def frame():
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "g": rng.integers(0, 50, 9_000),
            "t": pd.Series(rng.choice(["a", "b", None], 9_000), dtype="str"),
            "v": rng.integers(0, 99, 9_000),
        }
    )


def _groups(table, value, keys=("one", "g", "t")):
    return (
        table.with_columns(lit(value).alias("one"))
        .group_by(*keys)
        .agg(col("v").sum().alias("s"), col("v").count().alias("n"))
    )


def _keys(query):
    return query.explain().split("group_by=[")[1].split("]")[0]


@pytest.fixture(params=["frame", "file"])
def table(request, frame, tmp_path):
    if request.param == "frame":
        return frame.lazy()
    frame.to_parquet(tmp_path / "t.parquet", index=False, row_group_size=2_000)
    return scan(tmp_path / "t.parquet")


@pytest.mark.parametrize("value", [1, -2.5, "text", "", True])
@pytest.mark.parametrize("keys", [("one", "g", "t"), ("g", "one"), ("t", "g", "one")])
def test_same_groups(table, value, keys, mode):
    query = _groups(table, value, keys)
    assert "one" not in _keys(query)
    result = query.collect(**mode)
    assert list(result.columns) == [*keys, "s", "n"]
    tm.assert_frame_equal(result, query.collect(optimize=False))


@pytest.mark.parametrize(
    "then, below",
    [
        (lambda q: q.sort("s", "g", "t", descending=True).head(7), True),
        (lambda q: q.sort("s", "g", "t"), True),
        (lambda q: q.filter(col("n") > 60).sort("n", "g", "t").head(9), True),
        # these read the constant
        (lambda q: q.sort("one", "s", "g", "t").head(7), False),
        (lambda q: q.filter(col("s") > col("one") * 3_000), False),
    ],
    ids=["top", "sort", "filter", "top_by_it", "filter_by_it"],
)
def test_what_follows(table, then, below, mode):
    query = then(_groups(table, 1))
    tree = query.explain().split("Plan tree:")[1]
    # the constant is added at the very end, or before it is read
    assert tree.split()[1].startswith("Project([") == below
    tm.assert_frame_equal(query.collect(**mode), query.collect(optimize=False))


def test_two_constants(table, mode):
    query = _groups(table.with_columns(lit("x").alias("two")), 1, ("two", "g", "one"))
    assert _keys(query) == "'g'"
    tm.assert_frame_equal(query.collect(**mode), query.collect(optimize=False))


def test_aggregate_of_the_constant(table, mode):
    query = (
        table.with_columns(lit(3).alias("one"))
        .group_by("one", "g")
        .agg(col("one").sum().alias("s"))
    )
    assert _keys(query) == "'g'"
    tm.assert_frame_equal(query.collect(**mode), query.collect(optimize=False))


@pytest.mark.parametrize("value", [None, float("nan")])
def test_missing(table, value, mode):
    # no row has a key then
    query = _groups(table, value)
    assert "one" in _keys(query)
    assert len(query.collect(**mode)) == 0


def test_only_constants(table, mode):
    # no rows make no group, and with no key they would make one
    query = _groups(table, 1, ("one",))
    assert "one" in _keys(query)
    assert len(query.collect(**mode)) == 1
    empty = _groups(table.filter(col("v") > 1_000), 1, ("one",))
    assert len(empty.collect(**mode)) == 0


def test_key_with_one_value_in_a_filter(table):
    # a filter below leaves one value: the group-by goes without the key
    query = (
        table.filter(col("g") == 3).group_by("g", "t").agg(col("v").sum().alias("s"))
    )
    assert "'g'" not in _keys(query)
    tm.assert_frame_equal(query.collect(), query.collect(optimize=False))
