"""The order of several joins (optimize/join_reorder.py, optimize/row_order.py)."""

from dataclasses import replace

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col
from pandas.lazy.optimize.cardinality import (
    _distinct_of_sample,
    estimate_selectivity,
)
from pandas.lazy.optimize.join_reorder import rows_of_joins
from pandas.lazy.plan import (
    Aggregate,
    DataFrameSource,
    Filter,
    Join,
    Project,
)

SALES = 200_000


def frames(seed=0):
    """Sales, and three tables that they point to: ``few`` is read with a filter that
    leaves few rows."""
    rng = np.random.default_rng(seed)
    sales = pd.DataFrame(
        {
            "item": rng.integers(0, 20_000, SALES),
            "shop": rng.integers(0, 500, SALES),
            "day": rng.integers(0, 1_000, SALES),
            "price": rng.integers(1, 100, SALES).astype(float),
        }
    )
    items = pd.DataFrame(
        {"i_item": np.arange(20_000), "kind": rng.integers(0, 50, 20_000)}
    )
    shops = pd.DataFrame({"s_shop": np.arange(500), "town": np.arange(500) % 7})
    days = pd.DataFrame({"d_day": np.arange(1_000), "month": np.arange(1_000) // 30})
    return sales, items, shops, days


def joined(sales, items, shops, days):
    """The selective join last."""
    return (
        sales.lazy()
        .join(items.lazy(), left_on="item", right_on="i_item")
        .join(shops.lazy(), left_on="shop", right_on="s_shop")
        .join(days.lazy().filter(col("month") == 3), left_on="day", right_on="d_day")
    )


def nodes(plan, kind):
    found = [plan] if isinstance(plan, kind) else []
    for child in plan.children():
        found += nodes(child, kind)
    return found


def joins(frame):
    """The right keys of the joins of the optimized plan, the first join first."""
    found = nodes(frame._get_optimized_plan(), Join)
    return [(j.how, (j.right_on or j.on)[0]) for j in reversed(found)]


def with_joins(frame, **changes):
    """``frame`` with a change to its last join."""
    return type(frame)(replace(frame._plan, **changes), frame._schema)


def check(frame, by=None):
    """The same values as from the plan as it was written."""
    result = frame.collect()
    expected = frame.collect(optimize=False, use_physical_planner=False)
    if by is not None:
        result = result.sort_values(by, ignore_index=True)
        expected = expected.sort_values(by, ignore_index=True)
    tm.assert_frame_equal(result, expected)


LATER = [("inner", "i_item"), ("inner", "s_shop"), ("inner", "d_day")]


def test_selective_join_goes_first():
    frame = (
        joined(*frames())
        .group_by("town", "kind")
        .agg(col("price").sum().alias("price"))
    )
    frame = frame.sort("town", "kind")
    assert joins(frame)[0] == ("inner", "d_day")
    check(frame)


def test_written_order_if_rows_are_seen():
    frame = joined(*frames())
    assert joins(frame) == LATER
    check(frame)


def test_any_order():
    frame = with_joins(joined(*frames()), any_order=True)
    assert joins(frame)[0] == ("inner", "d_day")
    assert frame.collect().columns.tolist() == list(frame.columns)
    check(frame, by=["item", "shop", "day", "price"])


def test_small_tables_stay():
    sales, items, shops, days = frames()
    frame = joined(sales[:10_000], items, shops, days)
    frame = frame.group_by("town").agg(col("price").sum().alias("price")).sort("town")
    assert joins(frame) == LATER


def test_renamed_group_keys():
    # as captured from eager code
    frame = (
        joined(*frames())
        .select(col("town").alias("key"), col("price").alias("value"))
        .group_by("key")
        .agg(col("value").sum().alias("total"))
        .select(col("key").alias("town"), col("total"))
        .sort("town")
    )
    assert joins(frame)[0] == ("inner", "d_day")
    check(frame)


def test_whole_frame_aggregate():
    frame = joined(*frames()).agg(
        col("price").sum().alias("price"), col("kind").max().alias("kind")
    )
    assert joins(frame)[0] == ("inner", "d_day")
    check(frame)


def test_first_of_a_group_sees_the_order():
    frame = (
        joined(*frames())
        .group_by("town")
        .agg(col("price").first().alias("price"))
        .sort("town")
    )
    assert joins(frame) == LATER
    check(frame)


@pytest.mark.parametrize("how", ["semi", "anti"])
def test_right_side_of_a_semi_join(how):
    sales, items, shops, days = frames()
    towns = joined(sales, items, shops, days).select("kind")
    kinds = pd.DataFrame({"k": np.arange(60)})
    frame = kinds.lazy().join(towns, left_on="k", right_on="kind", how=how)
    order = [key for _, key in joins(frame)]
    assert order.index("d_day") < order.index("s_shop")
    check(frame)


def test_filters_and_selections_between_joins():
    sales, items, shops, days = frames()
    frame = (
        sales.lazy()
        .join(items.lazy(), left_on="item", right_on="i_item")
        .filter(col("price") > col("kind"))
        .select("shop", "day", "price", "kind")
        .join(shops.lazy(), left_on="shop", right_on="s_shop")
        .filter(col("town") + col("kind") > 10)
        .select("day", "town", "price")
        .join(days.lazy().filter(col("month") == 3), left_on="day", right_on="d_day")
        .group_by("town")
        .agg(col("price").sum().alias("price"))
        .sort("town")
    )
    assert joins(frame)[0] == ("inner", "d_day")
    check(frame)


def test_selection_drops_a_column_that_another_table_has():
    sales, items, shops, days = frames()
    items["month"] = 1.5
    days["kind"] = 7
    frame = (
        sales.lazy()
        .join(items.lazy(), left_on="item", right_on="i_item")
        .select("shop", "day", "price")
        .join(shops.lazy(), left_on="shop", right_on="s_shop")
        .join(days.lazy().filter(col("month") == 3), left_on="day", right_on="d_day")
        .group_by("town", "kind", "month")
        .agg(col("price").sum().alias("price"))
        .sort("town", "kind", "month")
    )
    assert joins(frame)[0] == ("inner", "d_day")
    check(frame)


def test_columns_of_the_same_name_keep_the_order():
    sales, items, shops, days = frames()
    days["town"] = days["d_day"] % 3
    frame = joined(sales, items, shops, days)
    frame = frame.group_by("town_x", "town_y").agg(col("price").sum().alias("price"))
    frame = frame.sort("town_x", "town_y")
    assert joins(frame) == LATER
    check(frame)


def test_keys_equal_through_another_table():
    # days and visits are both joined on the day of the sales: a few days of visits
    # are found from the filtered days first
    sales, _, _, days = frames()
    rng = np.random.default_rng(1)
    visits = pd.DataFrame(
        {"v_day": np.repeat(np.arange(1_000), 3), "n": rng.integers(0, 9, 3_000)}
    )
    frame = (
        sales.lazy()
        .join(visits.lazy(), left_on="day", right_on="v_day")
        .join(days.lazy().filter(col("month") == 3), left_on="day", right_on="d_day")
        .group_by("n")
        .agg(col("price").sum().alias("price"))
        .sort("n")
    )
    assert joins(frame)[0] == ("inner", "d_day")
    check(frame)


def test_join_that_is_read_twice():
    sales, items, shops, days = frames()
    both = joined(sales, items, shops, days)
    totals = both.group_by("town").agg(col("price").sum().alias("price").alias("total"))
    counts = both.group_by("town").agg(col("kind").n_unique().alias("kinds"))
    frame = totals.join(counts, on="town").sort("town")
    check(frame)


@pytest.mark.parametrize("how", ["semi", "anti"])
def test_semi_join_after_a_join_that_keeps_fewer(how):
    # the order of the rows is the same, so also where it is seen
    sales, items, _, days = frames()
    known = items.lazy().filter(col("kind") < (45 if how == "semi" else 5))
    frame = (
        sales.lazy()
        .join(known, left_on="item", right_on="i_item", how=how)
        .join(days.lazy().filter(col("month") == 3), left_on="day", right_on="d_day")
    )
    assert joins(frame) == [("inner", "d_day"), (how, "i_item")]
    check(frame)


def test_two_semi_joins_after_a_join_that_keeps_fewer():
    sales, items, shops, days = frames()
    frame = (
        sales.lazy()
        .join(
            items.lazy().filter(col("kind") < 45),
            left_on="item",
            right_on="i_item",
            how="semi",
        )
        .join(
            shops.lazy().filter(col("town") == 1),
            left_on="shop",
            right_on="s_shop",
            how="anti",
        )
        .join(days.lazy().filter(col("month") == 3), left_on="day", right_on="d_day")
    )
    assert joins(frame) == [("inner", "d_day"), ("semi", "i_item"), ("anti", "s_shop")]
    check(frame)


def test_anti_join_and_filter_after_a_join_that_keeps_fewer():
    # (TPC-DS q16) the anti join is a left join until after the filters are moved
    sales, items, _, days = frames()
    sales.loc[::7, "shop"] = None
    known = items.lazy().filter(col("kind") < 5).select("i_item")
    unknown = sales.lazy().join(known, left_on="item", right_on="i_item", how="left")
    frame = (
        unknown.filter(col("i_item").is_null() & col("shop").is_not_null())
        .select("day", "shop", "price")
        .join(days.lazy().filter(col("month") == 3), left_on="day", right_on="d_day")
    )
    assert joins(frame) == [("inner", "d_day"), ("anti", "i_item")]
    check(frame)


def test_anti_join_keeps_some_rows():
    sales, items, *_ = frames()
    frame = sales.lazy().join(
        items.lazy(), left_on="item", right_on="i_item", how="anti"
    )
    assert SALES * 0.1 < rows_of_joins(frame._plan) < SALES * 0.5


def returns_and_orders(sales, days, same_name=False):
    """Sales, those returned, and orders of the item and shop of a return, which are
    those of the sale as well; of a month, as the last join says."""
    returned = sales.iloc[::4].set_axis(["r_item", "r_shop", "r_day", "back"], axis=1)
    names = ["o_item", "o_shop", "price" if same_name else "o_day", "paid"]
    orders = sales.iloc[::2].set_axis(names, axis=1)
    month = days.lazy().filter(col("month") == 3)
    frame = (
        sales.lazy()
        .join(returned.lazy(), left_on=["item", "shop"], right_on=["r_item", "r_shop"])
        .join(orders.lazy(), left_on=["item", "shop"], right_on=["o_item", "o_shop"])
        .join(month, left_on="day", right_on="d_day")
    )
    return with_joins(frame, any_order=True)


def test_table_is_joined_to_the_shorter_of_two():
    # (TPC-DS q17) orders are then filtered by the items of the returns
    sales, _, _, days = frames()
    frame = returns_and_orders(sales, days)
    (last, *_) = nodes(frame._get_optimized_plan(), Join)
    assert last.key_pairs() == [("r_item", "o_item"), ("r_shop", "o_shop")]
    check(frame, by=["item", "shop", "price", "back", "paid"])


def test_table_that_changes_names():
    sales, _, _, days = frames()
    frame = returns_and_orders(sales, days, same_name=True)
    check(frame, by=["item", "shop", "price_x", "back", "paid", "price_y"])


def test_selective_semi_join_stays_first():
    sales, items, _, days = frames()
    known = items.lazy().filter(col("kind") < 1)
    frame = (
        sales.lazy()
        .join(known, left_on="item", right_on="i_item", how="semi")
        .join(days.lazy().filter(col("month") < 9), left_on="day", right_on="d_day")
    )
    assert joins(frame) == [("semi", "i_item"), ("inner", "d_day")]
    check(frame)


def test_semi_join_that_filters_a_group_by_stays_first():
    # (TPC-H q20) the few items also filter the sales before they are grouped
    sales, items, _, _ = frames()
    few = items.lazy().filter(col("kind") == 1).select("i_item")
    sums = sales.lazy().group_by("item", "shop").agg(col("price").sum().alias("sum"))
    frame = (
        sales.lazy()
        .select("item", "shop")
        .join(few, left_on="item", right_on="i_item", how="semi")
        .join(sums, on=["item", "shop"])
        .filter(col("sum") > 20)
    )
    how = [kind for kind, _ in joins(frame)]
    assert how.count("semi") == 2
    assert how.index("semi") < how.index("inner")
    check(frame)


def test_semi_join_on_a_column_that_the_join_renames():
    sales, items, _, days = frames()
    days["item"] = 1
    known = items.lazy().filter(col("kind") < 45)
    frame = (
        sales.lazy()
        .join(known, left_on="item", right_on="i_item", how="semi")
        .join(days.lazy().filter(col("month") == 3), left_on="day", right_on="d_day")
    )
    assert joins(frame) == [("semi", "i_item"), ("inner", "d_day")]
    check(frame)


def test_filter_of_groups_below_renamed_columns():
    sales, *_ = frames()
    frame = (
        sales.lazy()
        .select(col("item").alias("key"), col("shop").alias("value"))
        .group_by("key")
        .agg(col("value").n_unique().alias("shops"))
        .filter(col("shops") > 12)
        .select(col("key").alias("item"), col("shops"))
        .sort("item")
    )
    (test,) = nodes(frame._get_optimized_plan(), Filter)
    assert isinstance(test.input, Aggregate)
    check(frame)


def test_selection_of_renamed_columns_is_one():
    sales, *_ = frames()
    frame = (
        sales.lazy()
        .filter(col("price") > 50)
        .select(col("item").alias("a"), col("shop").alias("b"), col("item").alias("c"))
        .select(col("b").alias("a"), col("a").alias("b"), (col("c") + 1).alias("c"))
    )
    assert len(nodes(frame._get_optimized_plan(), Project)) == 1
    check(frame)


def test_distinct_values_from_a_sample():
    rng = np.random.default_rng(0)
    for distinct in (100, 30_000, 240_000):
        values = rng.integers(0, distinct, 1_000_000)
        sample = values[np.unique(rng.integers(0, len(values), 65_536))]
        found = _distinct_of_sample(len(np.unique(sample)), len(sample), len(values))
        assert found == pytest.approx(distinct, rel=0.1)
    # hardly a value twice
    assert _distinct_of_sample(999, 1_000, 50_000) == 50_000


def test_selectivity_of_a_list_of_values():
    sales, *_ = frames()
    source = DataFrameSource(sales)
    test = col("shop").isin([1, 2, 3, 4, 5])
    share = estimate_selectivity(test._ir, source.column_statistics)
    assert share == pytest.approx(0.01, rel=0.05)


def test_selectivity_of_several_tests_of_one_column():
    # they are not independent: SQL that is rewritten asks twice for the same values
    sales, *_ = frames()
    stats = DataFrameSource(sales).column_statistics

    def share(test):
        return estimate_selectivity(test._ir, stats)

    shop = col("shop")
    one, two = share(shop == 1), share(shop.isin([1, 2]))
    assert two == pytest.approx(2 * one)
    either = (shop == 1) | (shop == 2)
    assert share(either) == two
    assert share(shop.isin([1, 2]) & either) == two
    assert share(shop.isin([1, 2]) & (shop == 2)) == one
    assert share((shop == 1) & (shop == 2)) == one  # (at least a value)
    other = share(col("day") == 1)
    assert share((shop == 1) & (col("day") == 1)) == pytest.approx(one * other)
    assert share((shop == 1) | (col("day") == 1)) > max(one, other)


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("dtype_backend", [None, "pyarrow", "numpy_nullable"])
def test_random_orders(seed, dtype_backend):
    """Joins, filters and selections in random order, with and without row order."""
    if dtype_backend == "pyarrow":
        pytest.importorskip("pyarrow")
    rng = np.random.default_rng(seed)
    sales, items, shops, days = frames(seed)
    if dtype_backend is not None:
        sales, items, shops, days = (
            f.convert_dtypes(dtype_backend=dtype_backend)
            for f in (sales, items, shops, days)
        )
    tables = {
        "item": (items.lazy().filter(col("kind") < int(rng.integers(2, 50))), "i_item"),
        "shop": (shops.lazy().filter(col("town") < int(rng.integers(1, 7))), "s_shop"),
        "day": (days.lazy().filter(col("month") < int(rng.integers(1, 33))), "d_day"),
    }
    values = {"item": "kind", "shop": "town", "day": "month"}
    frame = sales.lazy()
    kept = ["price", *tables]
    for key in rng.permutation(list(tables)):
        table, right = tables[key]
        frame = frame.join(table, left_on=key, right_on=right)
        kept.append(values[key])
        if rng.random() < 0.4:
            frame = frame.filter(col("price") > col(values[key]))
        if rng.random() < 0.4:
            kept.remove(key)
            frame = frame.select(*kept)
        if rng.random() < 0.3 and key in kept:
            frame = frame.join(
                sales[:3_000].lazy(), on=key, how=str(rng.choice(["semi", "anti"]))
            )
    if rng.random() < 0.7:
        frame = frame.group_by("town", "month").agg(
            col("price").sum().alias("price"), col("kind").n_unique().alias("kinds")
        )
        frame = frame.sort("town", "month")
    check(frame)


def _above_the_mean(sales, items, shops):
    """Sales by item and shop above the mean of the shop, and texts of the item."""
    by = sales.lazy().join(shops.lazy(), left_on="shop", right_on="s_shop")
    sums = by.group_by("item", "shop").agg(col("price").sum().alias("total"))
    means = sums.group_by("shop").agg(col("total").mean().alias("mean"))
    means = means.select(col("shop").alias("m_shop"), col("mean"))
    frame = items.lazy().join(sums, left_on="i_item", right_on="item")
    return frame.join(means, left_on="shop", right_on="m_shop")


def test_filter_above_the_joins_goes_below_one():
    sales, items, shops, _ = frames()
    frame = with_joins(_above_the_mean(sales, items, shops), any_order=True)
    frame = frame.filter(col("total") > col("mean") * 3).select(
        "i_item", "kind", "total"
    )
    plan = frame._get_optimized_plan()
    last = next(node for node in nodes(plan, Join))
    assert last.right_on == ("i_item",)
    assert last.any_order
    assert nodes(last.left, Filter)
    check(frame, by=["i_item", "total"])


def test_filter_above_the_joins_that_needs_all_stays():
    sales, items, shops, _ = frames()
    frame = with_joins(_above_the_mean(sales, items, shops), any_order=True)
    frame = frame.filter(col("total") > col("mean") + col("kind"))
    plan = frame._get_optimized_plan()
    top = next(node for node in nodes(plan, Filter))
    assert len(nodes(top, Join)) == len(nodes(plan, Join))
    check(frame, by=["i_item", "shop"])


def test_filter_above_joins_that_two_read():
    sales, items, shops, _ = frames()
    frame = with_joins(_above_the_mean(sales, items, shops), any_order=True)
    kept = frame.filter(col("total") > col("mean") * 3)
    frame = kept.group_by("kind").agg(col("total").sum().alias("a"))
    other = kept.group_by("kind").agg(col("i_item").max().alias("b"))
    check(frame.join(other, on="kind").sort("kind"))
