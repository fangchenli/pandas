"""A filter with a condition on other rows (``shift``) beside plain ones: no pass may
drop rows below it, not even those that a plain condition drops anyway."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm

pytest.importorskip("pyarrow")

from pandas.lazy import col
from pandas.lazy.backends.numpy import first_of_groups
from pandas.lazy.optimize import group_filters


def after_a_large_one(name, large=5):
    return col(name).shift(1) > large


def left_join_as_inner(t, other):
    query = t.join(other, on="k", how="left")
    return query.filter((col("w") > 0) & after_a_large_one("v"))


def left_join_as_anti_join(t, other):
    query = t.join(other, on="k", how="left")
    query = query.filter(col("w").is_null() & after_a_large_one("v"))
    return query.select("k", "v")


def groups(t, other):
    query = t.group_by("k").agg(col("v").sum().alias("v"))
    return query.filter((col("k") > 1) & after_a_large_one("v", 60))


def first_rows(t, other):
    query = t.sort("k", "v")
    query = query.with_columns(col("v").row_number().over("k").alias("n"))
    return query.filter((col("n") <= 1) & after_a_large_one("v"))


def computed_column(t, other):
    much = col("v")
    for _ in range(25):  # (too much to be computed twice)
        much = much * 1 + 0.5
    return t.with_columns(much.alias("c")).filter(
        (col("k") > 1) & after_a_large_one("c", 18)
    )


@pytest.mark.parametrize(
    "make",
    [left_join_as_inner, left_join_as_anti_join, groups, first_rows, computed_column],
)
def test_same_as_without_the_optimizer(make, monkeypatch):
    monkeypatch.setattr(group_filters, "MOST_KEPT", 2)
    monkeypatch.setattr(first_of_groups, "FIRST_MIN_ROWS", 0)
    monkeypatch.setattr(first_of_groups, "FIRST_MIN_TIMES", 0)
    rng = np.random.default_rng(0)
    t = pd.DataFrame({"k": rng.integers(0, 6, 60), "v": rng.integers(0, 12, 60)})
    other = pd.DataFrame({"k": [1, 3, 4], "w": [1, 1, 1]})
    query = make(t.lazy(), other.lazy())
    expected = query.collect(optimize=False, use_physical_planner=False)
    assert 0 < len(expected) < len(t)
    tm.assert_frame_equal(query.collect(), expected)
