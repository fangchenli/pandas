"""Group-bys that put no rows together (optimize/one_row_groups.py)."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col
from pandas.lazy.optimize import (
    Optimizer,
    early_groups,
    one_row_groups,
)
from pandas.lazy.plan import (
    Aggregate,
    Project,
)
from pandas.lazy.walk import each_node

pytest.importorskip("pyarrow")

N = 40


@pytest.fixture(autouse=True)
def few_rows(monkeypatch):
    monkeypatch.setattr(one_row_groups, "_GROUPED_MIN_ROWS", 0)
    # (each test writes its own first group-by)
    monkeypatch.setattr(early_groups, "_KEYS_MIN_ROWS", 10**9)


def _customers(**columns):
    names = [f"name {i % 7}" for i in range(N)]
    ids = pd.array([f"id {i}" for i in range(N)], dtype="str")
    return pd.DataFrame({"number": range(N), "id": ids, "name": names, **columns})


def _sales(n=400, key=np.int64):
    rng = np.random.default_rng(0)
    price = rng.normal(5, 9, n).round(1)
    price[rng.random(n) < 0.3] = np.nan
    return pd.DataFrame(
        {
            "customer": rng.integers(0, N + 5, n).astype(key),
            "year": rng.integers(2000, 2003, n),
            "price": price,
            "sold": rng.integers(0, 5, n),
        }
    )


def _by_customer(sales, keys=("customer", "year")):
    return (
        sales.lazy()
        .group_by(*keys)
        .agg(
            col("price").sum().alias("total"),
            col("price").max().alias("most"),
            col("sold").sum().alias("sold"),
        )
    )


def _joined(sales, customers, how="inner", **options):
    return _by_customer(sales, **options).join(
        customers.lazy(), left_on="customer", right_on="number", how=how
    )


SUMS = [
    col("total").sum().alias("total"),
    col("most").max().alias("most"),
    col("most").min().alias("least"),
    col("most").sum().alias("added"),
    col("sold").sum().alias("sold"),
]


def _check(query, group_bys):
    fresh = type(query)(query._plan, query._schema)
    expected = fresh.collect(optimize=False, use_physical_planner=False)
    tm.assert_frame_equal(query.collect(), expected)
    plan = Optimizer().optimize(query._plan)
    found = sum(isinstance(node, Aggregate) for node in each_node(plan))
    assert found == group_bys


@pytest.mark.parametrize("key", [np.int64, np.int32, np.float64])
def test_ids_that_are_all_different(key):
    joined = _joined(_sales(key=key), _customers())
    _check(joined.group_by("id", "name", "year").agg(*SUMS), 1)
    # (the customer alone has a row for each year)
    _check(joined.group_by("id", "name").agg(*SUMS), 2)
    _check(joined.group_by("name", "year").agg(*SUMS), 2)


def test_keys_that_nothing_reads():
    joined = _joined(_sales(), _customers(note=[f"note {i}" for i in range(N)]))
    query = joined.group_by("id", "name", "note", "year").agg(*SUMS)
    query = query.select("id", "total")
    _check(query, 1)
    plan = Optimizer().optimize(query._plan)
    read = set().union(
        *(
            node.resolve_schema().names
            for node in each_node(plan)
            if isinstance(node, (Project, Aggregate))
        )
    )
    assert not {"note", "name", "most", "least"} & read


def test_ids_that_repeat():
    ids = pd.array([f"id {max(i, 1)}" for i in range(N)], dtype="str")
    joined = _joined(_sales(), _customers(id=ids))
    _check(joined.group_by("id", "name", "year").agg(*SUMS), 2)


def test_ids_that_are_missing():
    # (a missing id is in no group)
    ids = pd.array([None, *(f"id {i}" for i in range(1, N))], dtype="str")
    joined = _joined(_sales(), _customers(id=ids))
    _check(joined.group_by("id", "year").agg(*SUMS), 2)


def test_numbers_that_can_be_written_to():
    joined = _joined(_sales(), _customers(code=np.arange(N)))
    _check(joined.group_by("code", "year").agg(*SUMS), 2)


def test_other_aggregates():
    joined = _joined(_sales(), _customers())
    for wanted in (col("total").mean(), col("total").std(), col("name").first()):
        _check(joined.group_by("id", "year").agg(wanted.alias("x")), 2)


def test_customers_without_sales():
    # (a missing year is in no group)
    joined = _by_customer(_sales()).join(
        _customers().lazy(), left_on="customer", right_on="number", how="right"
    )
    _check(joined.group_by("id", "year").agg(*SUMS), 2)


def test_rows_dropped_after_the_join():
    # (their numbers would show)
    joined = _joined(_sales(), _customers(limit=np.arange(N) % 9))
    kept = joined.filter(col("total") > col("limit"))
    _check(kept.group_by("id", "year").agg(*SUMS), 2)


def test_numbers_that_match_the_same_float():
    big = 2**53
    left = pd.DataFrame({"key": [float(big), 5.0], "x": [1.0, 2.0]})
    ids = pd.array(["a", "b", "c"], dtype="str")
    right = pd.DataFrame({"number": [big, big + 1, 5], "value": [1, 2, 3]})
    names = pd.DataFrame({"key2": [float(big), 5.0], "id": ids[:2]})
    joined = (
        left.lazy()
        .join(names.lazy(), left_on="key", right_on="key2")
        .join(
            right.lazy().group_by("number").agg(col("value").sum().alias("v")),
            left_on="key",
            right_on="number",
        )
    )
    _check(joined.group_by("id").agg(col("v").sum().alias("v")), 2)


def test_a_look_at_a_column_is_kept(monkeypatch):
    customers = _customers()
    query = _joined(_sales(), customers).group_by("id", "year").agg(*SUMS)
    _check(query, 1)
    monkeypatch.setattr(one_row_groups, "_has_no_repeats", None)
    _check(query, 1)
    # another column is looked at again
    monkeypatch.undo()
    monkeypatch.setattr(one_row_groups, "_GROUPED_MIN_ROWS", 0)
    customers.loc[0, "id"] = "id 1"
    query = _joined(_sales(), customers).group_by("id", "year").agg(*SUMS)
    _check(query, 2)
