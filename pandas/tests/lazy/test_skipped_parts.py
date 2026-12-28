"""Files joined first to the table that lets them be read in part
(optimize/skipped_parts.py)."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    scan,
)
from pandas.lazy.optimize import skipped_parts
from pandas.lazy.plan import (
    Join,
    ParquetSource,
)
from pandas.lazy.walk import each_node

ROWS = 20_000


@pytest.fixture
def files(tmp_path, monkeypatch):
    monkeypatch.setattr(skipped_parts, "_FILE_MIN_ROWS", 1_000)
    rng = np.random.default_rng(0)

    def customers(n):
        found = rng.integers(0, 300, n).astype("float64")
        found[rng.random(n) < 0.05] = np.nan
        return found

    sales = pd.DataFrame(
        {
            "day": np.sort(rng.integers(0, 1_000, ROWS)),
            "customer": customers(ROWS),
            "price": rng.normal(size=ROWS),
        }
    )
    returns = pd.DataFrame({"buyer": customers(400), "amount": rng.normal(size=400)})
    days = pd.DataFrame({"d": np.arange(1_000), "month": np.arange(1_000) // 30})
    frames = {"sales": sales, "returns": returns, "days": days}
    for name, frame in frames.items():
        frame.to_parquet(tmp_path / f"{name}.parquet", index=False, row_group_size=500)
    return frames, {name: scan(tmp_path / f"{name}.parquet") for name in frames}


def query(sales, returns, days, how="inner", key="day", months=1):
    few = days.filter(col("month") < months)
    joined = returns.join(sales, left_on="buyer", right_on="customer", how=how)
    return joined.join(few, left_on=key, right_on="d")


def joined_first(frame):
    """Whether a join has the sales on its left side."""
    joins = [n for n in each_node(frame._get_optimized_plan()) if isinstance(n, Join)]
    assert len(joins) == 2
    return any(
        isinstance(join.left, ParquetSource) and "sales" in join.left.path
        for join in joins
    )


def test_rows_and_their_order_stay(files):
    frames, tables = files
    asked = query(**tables)
    assert joined_first(asked)
    result = asked.collect()
    tm.assert_frame_equal(result, query(**frames_of(frames)).collect())
    tm.assert_frame_equal(result, asked.collect(optimize=False))
    assert len(result)


def frames_of(frames):
    return {name: frame.lazy() for name, frame in frames.items()}


@pytest.mark.parametrize("change", [{"how": "left"}, {"months": 30}])
def test_other_joins_stay(files, change):
    frames, tables = files
    asked = query(**tables, **change)
    assert not joined_first(asked)
    want = query(**frames_of(frames), **change).collect()
    tm.assert_frame_equal(asked.collect(), want)


def test_not_where_the_days_are_in_no_order(files, tmp_path):
    frames, tables = files
    frames["sales"] = frames["sales"].sample(frac=1, random_state=0)
    path = tmp_path / "mixed_sales.parquet"
    frames["sales"].to_parquet(path, index=False, row_group_size=500)
    tables["sales"] = scan(path)
    asked = query(**tables)
    assert not joined_first(asked)


def test_columns_of_the_same_name(files):
    frames, tables = files
    frames["days"] = frames["days"].assign(price=1.0)
    tables["days"] = tables["days"].with_columns((col("d") * 0 + 1.0).alias("price"))
    asked = query(**tables)
    assert not joined_first(asked)
    tm.assert_frame_equal(asked.collect(), query(**frames_of(frames)).collect())


@pytest.mark.parametrize("how", ["semi", "anti"])
@pytest.mark.parametrize("renamed", [False, True])
@pytest.mark.parametrize("months", [1, 30])
def test_before_a_semi_join(files, how, renamed, months):
    # (TPC-DS q32)
    def asked(sales, returns, days):
        kept = sales.join(returns, left_on="customer", right_on="buyer", how=how)
        if renamed:
            kept = kept.select(col("customer").alias("who"), "price", "day")
        few = days.filter(col("month") < months)
        return kept.join(few, left_on="day", right_on="d")

    frames, tables = files
    found = asked(**tables)
    lowest = [n for n in each_node(found._get_optimized_plan()) if isinstance(n, Join)]
    assert lowest[-1].how == ("inner" if months == 1 else how)
    result = found.collect()
    assert len(result)
    tm.assert_frame_equal(result, asked(**frames_of(frames)).collect())
