"""Joins below a semi or anti join that only repeat its keys (optimize/key_sets.py)."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    scan,
)

pytest.importorskip("pyarrow")


def _sales(n=3000, orders=250, seed=0):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "order": rng.integers(0, orders, n),
            "shop": rng.integers(0, 4, n).astype(np.float64),
            "city": rng.choice(["a", "b", "c"], n),
            "cost": rng.integers(0, 100, n),
        }
    )
    # orders of one shop, and missing shops
    frame.loc[frame["order"] % 3 == 0, ["shop", "city"]] = [1.0, "a"]
    frame.loc[rng.random(n) < 0.05, "shop"] = np.nan
    return frame


def _others(frame, column="shop", left=None, keys=("order",)):
    """The rows of an order joined with those that have another ``column``."""
    kept = frame.filter(col(column).is_not_null())
    renamed = {**{k: f"{k}2" for k in keys}, column: "other"}
    return (
        (kept if left is None else left)
        .join(
            kept.select(*renamed).rename(renamed),
            left_on=list(keys),
            right_on=[f"{k}2" for k in keys],
        )
        .filter(col(column) != col("other"))
    )


def _check(query):
    fresh = type(query)(query._plan, query._schema)
    expected = fresh.collect(optimize=False, use_physical_planner=False)
    tm.assert_frame_equal(query.collect(), expected)
    return query.explain()


@pytest.mark.parametrize("how", ["semi", "anti"])
@pytest.mark.parametrize("column", ["shop", "city", "cost"])
@pytest.mark.parametrize("parquet", [True, False])
def test_orders_of_several_shops(tmp_path, parquet, column, how):
    frame = _sales()
    if parquet:
        frame.to_parquet(tmp_path / "sales.parquet")
        sales = scan(str(tmp_path / "sales.parquet"))
    else:
        sales = frame.lazy()
    query = sales.join(_others(sales, column).select("order"), on="order", how=how)
    plan = _check(query)
    assert "how='inner'" not in plan
    assert "Aggregate" in plan


@pytest.mark.parametrize("key", ["order", "order2"])
def test_key_of_either_side(key):
    sales = _sales().lazy()
    query = sales.join(
        _others(sales).select(key), left_on="order", right_on=key, how="semi"
    )
    assert "how='inner'" not in _check(query)


def test_two_keys():
    sales = _sales().lazy()
    others = _others(sales, "shop", keys=("order", "cost")).select("order", "cost")
    plan = _check(sales.join(others, on=["order", "cost"], how="semi"))
    # (the pairs hardly repeat)
    assert "how='inner'" in plan
    few = _sales(orders=8).assign(cost=lambda f: f["cost"] % 3).lazy()
    others = _others(few, "shop", keys=("order", "cost")).select("order", "cost")
    plan = _check(few.join(others, on=["order", "cost"], how="semi"))
    assert "how='inner'" not in plan


def test_joined_with_another_table():
    sales = _sales().lazy()
    returns = pd.DataFrame({"back": np.arange(0, 400, 7)}).lazy()
    twice = returns.join(
        _others(sales).select("order"), left_on="back", right_on="order"
    )
    query = sales.join(twice.select("back"), left_on="order", right_on="back")
    assert "how='inner'" in _check(query)  # (the rows of an inner join count)
    query = sales.join(
        twice.select("back"), left_on="order", right_on="back", how="semi"
    )
    plan = _check(query)
    assert plan.count("how='semi'") == 2
    assert "how='inner'" not in plan


def test_what_is_read_of_both_sides_stays_joined():
    sales = _sales().lazy()
    other = sales.rename({c: f"{c}2" for c in ("order", "shop", "city", "cost")})
    both = sales.join(other, left_on="order", right_on="order2")
    query = sales.join(
        both.select("order", (col("cost") + col("cost2")).alias("cost")),
        on=["order", "cost"],
        how="semi",
    )
    assert "how='inner'" in _check(query)


def test_other_rows_than_those_of_the_table():
    # another filter, a missing value that is unequal to all, another column
    sales = _sales().lazy()
    query = sales.join(
        _others(sales, left=sales.filter(col("cost") > 40)).select("order"),
        on="order",
        how="semi",
    )
    assert "Aggregate" not in _check(query)
    renamed = {"order": "order2", "shop": "other"}
    pairs = sales.join(
        sales.select(*renamed).rename(renamed), left_on="order", right_on="order2"
    )
    for test in (col("shop") != col("other"), col("cost") != col("other")):
        query = sales.join(pairs.filter(test).select("order"), on="order", how="semi")
        assert "Aggregate" not in _check(query)


@pytest.mark.parametrize("dtype", ["Int64", "int64[pyarrow]", "float64"])
def test_missing_keys(dtype):
    frame = _sales()
    frame["order"] = frame["order"].astype(dtype).mask(frame["order"] % 5 == 0)
    sales = frame.lazy()
    for how in ("semi", "anti"):
        query = sales.join(_others(sales).select("order"), on="order", how=how)
        result = query.collect()
        full = type(query)(query._plan, query._schema).collect(optimize=False)
        tm.assert_frame_equal(result, full)


@pytest.mark.parametrize("seed", range(40))
def test_random_joins(seed):
    rng = np.random.default_rng(seed)
    tables = []
    for i in range(3):
        n = int(rng.choice([0, 1, 40, 300]))
        frame = pd.DataFrame(
            {f"{c}{i}": rng.integers(0, rng.choice([3, 30]), n) for c in "kxy"}
        )
        if rng.random() < 0.3:
            frame[f"k{i}"] = frame[f"k{i}"].astype("float64")
        tables.append(frame.lazy())
    right = tables[1].join(
        tables[2], left_on="k1", right_on=str(rng.choice(["k2", "x2"]))
    )
    if rng.random() < 0.5:
        test = rng.choice(["x1", "k1"]), rng.choice(["y2", "k2"])
        right = right.filter(col(str(test[0])) != col(str(test[1])))
    if rng.random() < 0.3:
        right = right.with_columns((col("y1") * 2).alias("y1")).sort("x1", "y1")
    if rng.random() < 0.3:
        right = right.distinct()
    keys = rng.choice(["k1", "x1", "y1", "k2", "x2"], int(rng.integers(1, 3)), False)
    query = tables[0].join(
        right.select(*map(str, keys)),
        left_on=["k0", "x0"][: len(keys)],
        right_on=[str(k) for k in keys],
        how=str(rng.choice(["semi", "anti"])),
    )
    _check(query)


@pytest.mark.parametrize("missing", [(), ("shop",), ("order",), ("shop", "order")])
@pytest.mark.parametrize("dtype", ["Int64", "int64[pyarrow]", "float64", "str"])
@pytest.mark.parametrize("parquet", [True, False])
def test_missing_values_and_keys(tmp_path, dtype, missing, parquet):
    # a missing shop is unequal to the others in NumPy, and NA elsewhere
    rng = np.random.default_rng(0)
    frame = _sales()[["order", "shop"]].astype(dtype)
    for name in missing:
        frame[name] = frame[name].mask(rng.random(len(frame)) < 0.2)
    sales = frame.lazy()
    if parquet:
        backend = {"Int64": "numpy_nullable", "int64[pyarrow]": "pyarrow"}.get(dtype)
        frame.to_parquet(tmp_path / "sales.parquet")
        sales = scan(tmp_path / "sales.parquet", dtype_backend=backend)
    for how in ("semi", "anti"):
        right = _others(sales).select("order")
        plan = _check(sales.join(right, on="order", how=how))
        if "order" in missing:
            assert "Aggregate" not in plan
        elif dtype in ("Int64", "int64[pyarrow]"):
            assert "Aggregate" in plan
