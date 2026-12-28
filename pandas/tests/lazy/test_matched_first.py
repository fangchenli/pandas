"""Rows with a match in one of several left joins (optimize/matched_first.py)."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    lit,
    sql,
)
from pandas.lazy.optimize import matched_first
from pandas.lazy.plan import Join
from pandas.lazy.walk import each_node


@pytest.fixture(autouse=True)
def low_gates(monkeypatch):
    monkeypatch.setattr(matched_first, "_CUT_MIN_ROWS", 0)
    monkeypatch.setattr(matched_first, "_MOST_MATCHED", 1e9)
    monkeypatch.setattr("pandas.lazy.physical.join.members._BITS_MIN_ROWS", 1)


def sales(name, n, seed, storage="numpy"):
    """Sales by item and customer (some unknown), returned ones, and their days."""
    rng = np.random.default_rng([seed, n])
    out = pd.DataFrame(
        {
            "item": rng.integers(0, 12, n),
            "who": rng.integers(0, 15, n) + 0.0,
            "day": rng.integers(0, 20, n),
            "number": rng.integers(0, 60, n),
            "price": rng.integers(0, 50, n) / 4,
        }
    )
    out.loc[rng.random(n) < 0.1, "who"] = np.nan
    if storage != "numpy":
        backend = "pyarrow" if storage == "pyarrow" else "numpy_nullable"
        out = out.convert_dtypes(dtype_backend=backend)
    return out.add_prefix(name)


def grouped(table, name, back=None, days=None):
    """The sum by item and customer, of the rows that were not returned."""
    frame = table.lazy()
    if days is not None:
        days = days.rename(columns={"date": f"{name}date", "week": f"{name}week"})
        frame = frame.join(days.lazy(), left_on=f"{name}day", right_on=f"{name}date")
    if back is not None:
        numbers = back.lazy().select(col("r_number"), col("r_item"))
        keys = [f"{name}number", f"{name}item"]
        frame = frame.join(
            numbers, left_on=keys, right_on=["r_number", "r_item"], how="anti"
        )
    keys = [f"{name}item", f"{name}who"]
    return frame.group_by(*keys).agg(col(f"{name}price").sum().alias(f"{name}sum"))


def semi_joins(frame):
    return sum(
        isinstance(node, Join) and node.how == "semi"
        for node in each_node(frame._get_optimized_plan())
    )


def joined(first, *others, how="left"):
    for name, other in others:
        keys = [f"{name}item", f"{name}who"]
        first = first.join(other, left_on=["s_item", "s_who"], right_on=keys, how=how)
    return first


def check(frame, cut=3):
    """The same as the plan as it was written; how many semi joins there are."""
    assert semi_joins(frame) == cut
    result = frame.collect()
    fresh = type(frame)(frame._plan, frame._schema)
    expected = fresh.collect(optimize=False, use_physical_planner=False)
    tm.assert_frame_equal(result, expected)
    return result


ANY = (col("w_sum").fill_null(0) > 0) | (col("c_sum").fill_null(0) > 0)


@pytest.mark.parametrize("storage", ["numpy", "Int64", "pyarrow"])
@pytest.mark.parametrize("seed", range(4))
def test_groups_of_three_tables(storage, seed):
    s, w, c, back = (
        sales(name, n, seed, storage)
        for name, n in (("s_", 500), ("w_", 60), ("c_", 25), ("r_", 40))
    )
    days = pd.DataFrame({"date": range(5, 17), "week": np.arange(5, 17) // 7})
    frame = joined(
        grouped(s, "s_", back, days),
        ("w_", grouped(w, "w_", back, days)),
        ("c_", grouped(c, "c_")),
    )
    result = check(frame.filter(ANY & (col("s_sum") > 1)))
    assert 0 < len(result) < 100
    check(frame.filter(ANY).select("s_item", (col("w_sum") * 2).alias("twice")))


def test_rows_that_no_group_by_reads():
    s, w, c = (sales(*args, 0) for args in (("s_", 300), ("w_", 50), ("c_", 20)))
    frame = joined(s.lazy(), ("w_", w.lazy()), ("c_", c.lazy()))
    check(frame.filter(col("w_price").is_not_null() | (col("c_price") > 3)))
    distinct = s.lazy().select("s_item", "s_who").distinct()
    frame = joined(distinct, ("w_", w.lazy()), ("c_", c.lazy()))
    check(frame.filter(col("w_price").is_not_null() | (col("c_price") > 3)))


def test_two_of_three_joins():
    s, w, c, x = (
        sales(*args, 1) for args in (("s_", 300), ("w_", 50), ("c_", 20), ("x_", 30))
    )
    # (the join in between has other keys, and a column that gets a suffix)
    x = x.rename(columns={"x_price": "s_price"})
    first = s.lazy().join(w.lazy(), left_on=["s_who"], right_on=["w_who"], how="left")
    first = first.join(x.lazy(), left_on="s_item", right_on="x_item", how="left")
    keys = {"left_on": ["s_item", "s_who"], "right_on": ["c_item", "c_who"]}
    frame = first.join(c.lazy(), how="left", **keys)
    check(frame.filter((col("w_price") > 2) | (col("c_price") > 3)))
    check(frame.filter((col("w_price") > 2) | (col("s_price_y") > 3)), cut=0)


@pytest.mark.parametrize(
    "predicate",
    [
        ANY | (col("s_sum") > 90),
        (col("w_sum").fill_null(1) > 0) | (col("c_sum") > 0),
        col("w_sum").is_null() | (col("c_sum") > 0),
        (col("w_sum").fill_null(0) >= 0) | (col("c_sum") > 0),
        col("s_sum") > 3,
    ],
)
def test_filters_that_rows_without_a_match_pass(predicate):
    s, w, c = (sales(*args, 2) for args in (("s_", 300), ("w_", 50), ("c_", 20)))
    others = [("w_", grouped(w, "w_")), ("c_", grouped(c, "c_"))]
    check(joined(grouped(s, "s_"), *others).filter(predicate), cut=0)


def test_tables_with_two_readers_stay():
    s, w, c = (sales(*args, 3) for args in (("s_", 300), ("w_", 50), ("c_", 20)))
    first = grouped(s, "s_")
    frame = joined(first, ("w_", grouped(w, "w_")), ("c_", grouped(c, "c_")))
    total = first.agg(col("s_sum").sum().alias("total"))
    check(frame.filter(ANY).join(total, how="cross"), cut=0)


def test_not_if_most_rows_may_match(monkeypatch):
    monkeypatch.setattr(matched_first, "_MOST_MATCHED", 0.05)
    s, w, c = (sales(*args, 4) for args in (("s_", 300), ("w_", 50), ("c_", 20)))
    others = [("w_", grouped(w, "w_")), ("c_", grouped(c, "c_"))]
    check(joined(grouped(s, "s_"), *others).filter(ANY), cut=0)
    s, w, c = (
        table.assign(
            **{
                f"{name}item": np.arange(len(table)) * 50,
                f"{name}who": np.arange(len(table)) % 97 + 0.0,
            }
        )
        for table, name in ((s, "s_"), (w, "w_"), (c, "c_"))
    )
    others = [("w_", grouped(w, "w_")), ("c_", grouped(c, "c_"))]
    check(joined(grouped(s, "s_"), *others).filter(ANY))


def test_key_types_that_differ():
    s, w, c = (sales(*args, 5) for args in (("s_", 300), ("w_", 50), ("c_", 20)))
    c = c.dropna().astype({"c_who": "int64"})
    others = [("w_", grouped(w, "w_")), ("c_", grouped(c, "c_"))]
    check(joined(grouped(s, "s_"), *others).filter(ANY), cut=0)


def test_computed_keys_are_left_out():
    s, w, c = (sales(*args, 6) for args in (("s_", 300), ("w_", 50), ("c_", 20)))
    first = grouped(s.assign(s_who=s["s_who"] + 1), "s_")
    first = first.with_columns((col("s_who") - 1).alias("s_who"))
    others = [("w_", grouped(w, "w_")), ("c_", grouped(c, "c_"))]
    frame = joined(first, *others).with_columns(lit(1).alias("one"))
    check(frame.filter(ANY))


@pytest.mark.parametrize("seed", range(5))
def test_groups_of_unknown_customers_in_sql(seed):
    # (SQL has a group of them, which matches nothing)
    duckdb = pytest.importorskip("duckdb")
    pytest.importorskip("sqlglot")
    tables = {
        name: sales(name[0] + "_", n, seed)
        for name, n in (("sales", 400), ("web", 60), ("catalog", 30), ("returned", 40))
    }

    def by_customer(table):
        x = table[0]
        return f"""{x} AS (SELECT {x}_item, {x}_who, sum({x}_price) {x}_sum FROM {table}
            LEFT JOIN returned ON r_number = {x}_number AND r_item = {x}_item
            WHERE r_number IS NULL GROUP BY {x}_item, {x}_who)"""

    query = f"""WITH {", ".join(map(by_customer, ("sales", "web", "catalog")))}
        SELECT s_item, s_who, s_sum, coalesce(w_sum, 0) + coalesce(c_sum, 0) other
        FROM s LEFT JOIN w ON w_item = s_item AND w_who = s_who
        LEFT JOIN c ON c_item = s_item AND c_who = s_who
        WHERE coalesce(w_sum, 0) > 0 OR coalesce(c_sum, 0) > 0
        ORDER BY s_item, s_who"""
    frame = sql(query, tables)
    assert semi_joins(frame) == 3
    with duckdb.connect() as con:
        for name, table in tables.items():
            con.register(name, table)
        expected = con.execute(query).df()
    assert len(expected)
    tm.assert_frame_equal(frame.collect(), expected, check_dtype=False)
