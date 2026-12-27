"""
Two shapes that only broke with the optimizer on.

* A filter whose predicate reads no column. Substituting a constant
  column into a filter leaves ``lit(1) > 5``, which evaluates to one
  scalar: the physical engine must keep every row or none.
* A group-by pushed below a renaming projection. The pushed keys are
  named after their source columns, which can clash with an aggregate's
  output name or with another key read from the same column; such an
  aggregate stays above the projection.
"""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    lit,
)
from pandas.lazy.optimize.aggregate_pushdown import AggregatePushdown
from pandas.lazy.physical import fused

MODES = [
    {"use_physical_planner": False},
    {"use_physical_planner": False, "optimize": False},
    {"use_physical_planner": True},
    {"use_physical_planner": True, "optimize": False},
]


@pytest.fixture(params=MODES, ids=["default", "plain", "physical", "physical-plain"])
def mode(request):
    return request.param


def _frame(n=6):
    rng = np.random.default_rng(3)
    return pd.DataFrame(
        {
            "k": rng.integers(0, 3, n),
            "w": rng.integers(0, 10, n),
            "x": rng.random(n),
        }
    )


def _check(build, mode):
    expected = build().collect(optimize=False, use_physical_planner=False)
    result = build().collect(**mode)
    tm.assert_frame_equal(
        result.reset_index(drop=True), expected.reset_index(drop=True)
    )
    return result


CONSTANT_FILTERS = {
    "substituted_false": lambda f: f.with_columns(lit(1).alias("w")).filter(
        col("w") > 5
    ),
    "substituted_true": lambda f: f.with_columns(lit(1).alias("w")).filter(
        col("w") > 0
    ),
    "literal_false": lambda f: f.filter(lit(False)),
    "literal_true": lambda f: f.filter(lit(True)),
    "constant_and_column_false": lambda f: f.with_columns(lit(1).alias("w")).filter(
        (col("w") > 5) & (col("x") < 0.5)
    ),
    "constant_and_column_true": lambda f: f.with_columns(lit(1).alias("w")).filter(
        (col("x") < 0.5) & (col("w") > 0)
    ),
    "two_filters": lambda f: (
        f.filter(col("x") < 0.7).with_columns(lit(2).alias("w")).filter(col("w") == 2)
    ),
    "before_group_by": lambda f: (
        f.with_columns(lit(1).alias("w"))
        .filter(col("w") > 0)
        .group_by("k")
        .agg(col("x").sum().alias("s"))
        .sort("k")
    ),
    "before_group_by_none": lambda f: (
        f.with_columns(lit(1).alias("w"))
        .filter(col("w") > 5)
        .group_by("k")
        .agg(col("x").sum().alias("s"))
    ),
    "then_select": lambda f: (
        f.with_columns(lit(1).alias("w")).filter(col("w") > 0).select(col("x"))
    ),
}


@pytest.mark.parametrize("n", [6, 120_000])
@pytest.mark.parametrize("case", sorted(CONSTANT_FILTERS))
def test_constant_filter(case, n, mode):
    d = _frame(n)
    _check(lambda: CONSTANT_FILTERS[case](d.lazy()), mode)


def test_constant_filter_keeps_all_or_nothing():
    d = _frame()
    q = CONSTANT_FILTERS["substituted_false"]
    assert len(q(d.lazy()).collect(use_physical_planner=True)) == 0
    q = CONSTANT_FILTERS["substituted_true"]
    assert len(q(d.lazy()).collect(use_physical_planner=True)) == len(d)


def test_constant_filter_from_parquet(tmp_path, mode):
    import pandas.lazy as lz

    d = _frame(50)
    path = tmp_path / "d.parquet"
    d.to_parquet(path)
    for case in ("substituted_false", "substituted_true", "constant_and_column_true"):
        build = CONSTANT_FILTERS[case]
        expected = build(d.lazy()).collect(optimize=False, use_physical_planner=False)
        result = build(lz.scan(str(path))).collect(**mode)
        tm.assert_frame_equal(
            result.reset_index(drop=True), expected.reset_index(drop=True)
        )


@pytest.mark.parametrize("value", [True, False, None, np.bool_(True), pd.NA])
def test_selection_mask_of_a_scalar(value):
    from pandas.lazy.backends.convert import selection_mask

    out = selection_mask(value, 4)
    assert out.dtype == bool
    assert out.tolist() == [bool(value) if value is not pd.NA and value else False] * 4


def test_selection_mask_keeps_arrays():
    from pandas.lazy.backends.convert import selection_mask

    mask = np.array([True, False])
    assert selection_mask(mask, 2) is mask
    assert selection_mask(np.array(True), 3).tolist() == [True] * 3


def test_row_count_of_no_columns():
    assert fused.row_count({}) == 0


RENAMED_KEYS = {
    "key_source_is_output_name": lambda d: (
        d.lazy()
        .select(col("k").alias("i"), col("k").alias("v"))
        .group_by("i")
        .agg(col("v").count().alias("k"))
    ),
    "two_keys_one_source": lambda d: (
        d.lazy()
        .select(col("k").alias("i"), col("k").alias("j"), col("w").alias("v"))
        .group_by("i", "j")
        .agg(col("v").sum().alias("s"))
    ),
    "value_source_is_output_name": lambda d: (
        d.lazy()
        .select(col("k").alias("i"), col("w").alias("v"))
        .group_by("i")
        .agg(col("v").sum().alias("w"))
    ),
    "plain_rename": lambda d: (
        d.lazy()
        .select(col("k").alias("i"), col("w").alias("v"))
        .group_by("i")
        .agg(col("v").sum().alias("s"))
    ),
    "no_rename": lambda d: (
        d.lazy().select(col("k"), col("w")).group_by("k").agg(col("w").sum().alias("s"))
    ),
}


@pytest.mark.parametrize("case", sorted(RENAMED_KEYS))
def test_aggregate_below_renames(case, mode):
    d = _frame(40)
    result = _check(lambda: RENAMED_KEYS[case](d).sort(*_keys(case)), mode)
    assert len(result) > 0


def _keys(case):
    return (
        ["i", "j"]
        if case == "two_keys_one_source"
        else (["k"] if case == "no_rename" else ["i"])
    )


def test_clashing_pushdown_is_left_above():
    d = _frame()
    plan = RENAMED_KEYS["key_source_is_output_name"](d)._plan
    out = AggregatePushdown().optimize(plan)
    assert out.resolve_schema().names == ["i", "k"]


def test_plain_rename_is_still_pushed():
    d = _frame()
    plan = RENAMED_KEYS["plain_rename"](d)._plan
    out = AggregatePushdown().optimize(plan)
    assert type(out).__name__ == "Project"
    assert type(out.input).__name__ == "Aggregate"
    assert out.resolve_schema().names == ["i", "s"]
