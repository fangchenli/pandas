"""Joins that leave few keys of a file, done before it (optimize/few_keys_first.py)."""

from pathlib import Path

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    scan,
    sql,
)
from pandas.lazy.optimize import (
    few_keys_first,
    skipped_parts,
)
from pandas.lazy.physical.scan.parquet import PhysicalParquetScan
from pandas.lazy.plan import (
    Join,
    ParquetSource,
)
from pandas.lazy.walk import each_node

TICKETS = 4_000


@pytest.fixture
def files(tmp_path, monkeypatch):
    monkeypatch.setattr(skipped_parts, "_FILE_MIN_ROWS", 1_000)
    monkeypatch.setattr(few_keys_first, "_ROWS_FOR_A_KEY", 100)
    monkeypatch.setattr(few_keys_first, "_MOST_KEPT", 0.9)
    rng = np.random.default_rng(0)
    ticket = np.repeat(np.arange(TICKETS), 5)
    customer = rng.integers(0, 300, TICKETS).astype("float64")
    customer[rng.random(TICKETS) < 0.05] = np.nan
    sales = pd.DataFrame(
        {
            "ticket": ticket,
            "customer": customer[ticket],
            "item": rng.integers(0, 50, len(ticket)),
            "price": rng.normal(size=len(ticket)),
        }
    )
    back = sales.sample(2_000, random_state=0).sort_values("ticket")
    returns = pd.DataFrame(
        {
            "r_ticket": back["ticket"],
            "r_customer": back["customer"],
            "r_item": back["item"],
            "r_day": rng.integers(0, 100, len(back)),
        }
    )
    orders = pd.DataFrame(
        {
            "o_customer": rng.integers(0, 300, 500).astype("float64"),
            "o_item": rng.integers(0, 50, 500),
            "amount": rng.normal(size=500),
        }
    )
    items = pd.DataFrame({"i": np.arange(50), "brand": np.arange(50) % 7})
    frames = {"sales": sales, "returns": returns, "orders": orders, "items": items}
    for name, frame in frames.items():
        frame.to_parquet(tmp_path / f"{name}.parquet", index=False, row_group_size=500)
    return frames, {name: scan(tmp_path / f"{name}.parquet") for name in frames}


def query(sales, returns, orders, items, days=10, how="inner"):
    back = returns.filter(col("r_day") < days)
    return (
        sales.join(
            back,
            left_on=["ticket", "customer", "item"],
            right_on=["r_ticket", "r_customer", "r_item"],
        )
        .join(items, left_on="item", right_on="i")
        .join(
            orders,
            left_on=["r_customer", "r_item"],
            right_on=["o_customer", "o_item"],
            how=how,
        )
    )


def by_brand(joined):
    totals = col("price").sum().alias("price"), col("amount").sum().alias("amount")
    return joined.group_by("brand").agg(*totals).sort("brand")


def joined_to_the_sales(frame):
    """The files on the right side of the first join of the sales."""
    for node in each_node(frame._get_optimized_plan()):
        if (
            isinstance(node, Join)
            and isinstance(node.left, ParquetSource)
            and "sales" in node.left.path
        ):
            return [
                Path(source.path).stem
                for source in each_node(node.right)
                if isinstance(source, ParquetSource)
            ]
    return None


def in_memory(frames, **changes):
    return query(**{name: frame.lazy() for name, frame in frames.items()}, **changes)


def test_few_row_groups_are_read(files, monkeypatch):
    # (TPC-DS q17)
    frames, tables = files
    asked = by_brand(query(**tables))
    assert sorted(joined_to_the_sales(asked)) == ["orders", "returns"]
    monkeypatch.setattr("pandas.lazy.engine.key_filters._MIN_ROWS", 100)
    shares = []
    read = PhysicalParquetScan._read_whole

    def noted(self, context):
        if "sales" in self.path:
            shares.extend(map(self.share_of_groups, self.group_filters))
        return read(self, context)

    monkeypatch.setattr(PhysicalParquetScan, "_read_whole", noted)
    result = asked.collect()
    assert len(shares) == 1
    assert shares[0] < 0.8
    assert len(result)
    tm.assert_frame_equal(result, by_brand(in_memory(frames)).collect())
    tm.assert_frame_equal(result, asked.collect(optimize=False))


def test_columns_keep_their_order(files):
    # (SQL promises no order of rows)
    pytest.importorskip("sqlglot")
    frames, tables = files
    text = """
        select * from sales, returns, items, orders
        where ticket = r_ticket and customer = r_customer and item = r_item
        and item = i and r_customer = o_customer and r_item = o_item and r_day < 10
    """
    asked = sql(text, tables)
    assert sorted(joined_to_the_sales(asked)) == ["orders", "returns"]
    result = asked.collect().sort_values(["price", "amount"], ignore_index=True)
    order = ["sales", "returns", "items", "orders"]
    names = [name for table in order for name in frames[table]]
    assert list(result) == names
    want = in_memory(frames).collect()
    want = want.sort_values(["price", "amount"], ignore_index=True)
    tm.assert_frame_equal(result, want[names])


@pytest.mark.parametrize("change", [{"days": 100}, {"how": "left"}])
def test_not_for_many_keys_or_other_joins(files, change, monkeypatch):
    frames, tables = files
    if "days" in change:
        monkeypatch.setattr(few_keys_first, "_ROWS_FOR_A_KEY", 2_000)
    asked = by_brand(query(**tables, **change))
    assert joined_to_the_sales(asked) == ["returns"]
    want = by_brand(in_memory(frames, **change)).collect()
    tm.assert_frame_equal(asked.collect(), want)


def test_not_where_the_order_of_rows_shows(files):
    frames, tables = files
    asked = query(**tables)
    assert joined_to_the_sales(asked) == ["returns"]
    tm.assert_frame_equal(asked.collect(), in_memory(frames).collect())


def test_not_where_the_tickets_are_in_no_order(files, tmp_path):
    frames, tables = files
    path = tmp_path / "mixed_sales.parquet"
    mixed = frames["sales"].sample(frac=1, random_state=0)
    mixed.to_parquet(path, index=False, row_group_size=500)
    tables["sales"] = scan(path)
    assert joined_to_the_sales(by_brand(query(**tables))) == ["returns"]


def test_a_chain_with_two_readers_stays(files):
    _, tables = files
    sales, returns, orders, items = tables.values()
    first = sales.join(returns, left_on="ticket", right_on="r_ticket")
    keys = {"left_on": ["r_customer", "r_item"], "right_on": ["o_customer", "o_item"]}
    joined = first.join(orders, **keys)
    asked = by_brand(joined.join(items, left_on="item", right_on="i")).join(
        first.group_by("item").agg(col("price").max().alias("most")),
        left_on="brand",
        right_on="item",
    )
    assert "orders" not in joined_to_the_sales(asked)
    tm.assert_frame_equal(asked.collect(), asked.collect(optimize=False))
