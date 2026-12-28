"""The keys of small join inputs, applied to files before their rows move."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm

pytest.importorskip("pyarrow")

from pandas.lazy import (
    col,
    cost,
    scan,
)
from pandas.lazy.distributed import plan_distributed
from pandas.lazy.distributed.simulate import simulate

SEMI = "how='semi'"


@pytest.fixture(autouse=True)
def small_sizes(monkeypatch):
    # every table of these tests moves like a large one
    monkeypatch.setattr(cost, "KEYS_FIRST_MIN_ROWS", 1_000)
    monkeypatch.setattr(cost, "BROADCAST_MAX_ROWS", 100)
    monkeypatch.setattr(cost, "MERGE_ON_ONE_MAX_ROWS", 100)


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    folder = tmp_path_factory.mktemp("tables")
    rng = np.random.default_rng(7)
    n = 8_000
    part = rng.integers(0, 400, n)
    frames = {
        "lines": {
            "part": pd.array(np.where(part == 3, None, part), dtype="Int64"),
            "supplier": rng.integers(0, 10, n),
            "order": np.arange(n) // 4,
            "price": rng.integers(1, 100, n),
        },
        "offers": {
            "of_part": pd.array(np.repeat(np.arange(400), 10), dtype="Int64"),
            "supplier": np.tile(np.arange(10), 400),
            "cost": rng.integers(1, 50, 4_000),
        },
        "parts": {
            "id": pd.array([*range(399), None], dtype="Int64"),
            "color": np.arange(400) % 20,
        },
    }
    for name, columns in frames.items():
        frame = pd.DataFrame(columns)
        frame.to_parquet(folder / f"{name}.parquet", row_group_size=500)
    return lambda name: scan(str(folder / f"{name}.parquet"))


def _plan(query, **how):
    return plan_distributed(query._get_optimized_plan(), **how)


def _check(query, n_semi):
    plan = _plan(query)
    assert plan.to_text().count(SEMI) == n_semi, plan.to_text()
    result = simulate(plan, 3)
    tm.assert_frame_equal(result, query.collect())
    return plan


def _red(tables):
    return tables("parts").filter(col("color") == 3).select("id")


def test_both_files_of_a_join_below(tables):
    query = (
        tables("lines")
        .join(
            tables("offers"),
            left_on=["part", "supplier"],
            right_on=["of_part", "supplier"],
        )
        .join(_red(tables), left_on="part", right_on="id")
        .select("part", "price", "cost", "order")
    )
    plan = _check(query, 2)
    # the parts are read once
    assert plan.to_text().count("parts.parquet") == 1


def test_groups(tables):
    sums = tables("lines").group_by("part").agg(col("price").sum().alias("total"))
    _check(sums.join(_red(tables), left_on="part", right_on="id"), 1)
    # another column of the group
    most = tables("lines").group_by("order").agg(col("part").max().alias("part"))
    _check(most.join(_red(tables), left_on="part", right_on="id"), 0)


@pytest.mark.parametrize(
    "how, n_semi", [("inner", 1), ("left", 0), ("right", 1), ("semi", 2)]
)
def test_kinds_of_joins(tables, how, n_semi):
    sums = tables("lines").group_by("part").agg(col("price").sum().alias("total"))
    query = sums.join(_red(tables), left_on="part", right_on="id", how=how)
    _check(query.sort("part" if how != "right" else "id"), n_semi)


def test_rows_that_a_function_sees(tables):
    # each row's value depends on the rows before it
    lines = tables("lines").with_columns(col("price").cum_sum().alias("sum"))
    joined = lines.join(
        tables("offers"),
        left_on=["part", "supplier"],
        right_on=["of_part", "supplier"],
    )
    query = joined.join(_red(tables), left_on="part", right_on="id")
    # only the offers may lose rows
    plan = _check(query.select("part", "sum", "cost"), 1)
    assert "lines.parquet" in plan.to_text()


def test_first_rows(tables):
    first = tables("lines").head(2_000)
    sums = first.group_by("part").agg(col("price").sum().alias("total"))
    _check(sums.join(_red(tables), left_on="part", right_on="id"), 0)


def test_file_read_twice(tables):
    lines = tables("lines").select("part", "price")
    sums = lines.group_by("part").agg(col("price").sum().alias("total"))
    query = (
        lines.join(sums, on="part")
        .join(_red(tables), left_on="part", right_on="id")
        .sort("part", "price")
    )
    tm.assert_frame_equal(simulate(_plan(query), 3), query.collect())


def test_not_for_most_keys(tables):
    most = tables("parts").filter(col("color") != 3).select("id")
    sums = tables("lines").group_by("part").agg(col("price").sum().alias("total"))
    _check(sums.join(most, left_on="part", right_on="id"), 0)
