"""Group-bys cut to the keys of smaller ones (optimize/smaller_groups_first.py)."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    concat,
    scan,
)
from pandas.lazy.optimize import smaller_groups_first
from pandas.lazy.plan import Join
from pandas.lazy.walk import each_node


@pytest.fixture(autouse=True)
def low_gates(monkeypatch):
    monkeypatch.setattr(smaller_groups_first, "_GROUPED_MIN_ROWS", 0)


def customers(n=300, dtype="str"):
    names = pd.Series([f"c{i % 250:03}" for i in range(n)], dtype=dtype)
    return pd.DataFrame({"number": np.arange(n), "who": names})


def sales(name, n, highest=300, seed=1):
    rng = np.random.default_rng([seed, n])
    return pd.DataFrame(
        {
            f"{name}_number": rng.integers(0, highest, n),
            f"{name}_year": rng.integers(2000, 2003, n),
            f"{name}_price": rng.integers(1, 90, n) / 4,
        }
    )


def grouped(name, table, people, by="who"):
    """The sum of each customer and year."""
    frame = table if hasattr(table, "collect") else table.lazy()
    names = people.lazy() if by == "who" else people.lazy().select(col("number"))
    rows = frame.join(names, left_on=f"{name}_number", right_on="number")
    key = "who" if by == "who" else f"{name}_number"
    return rows.group_by(key, f"{name}_year").agg(
        col(f"{name}_price").sum().alias(f"{name}_sum")
    )


def of_year(name, groups, year, key="who"):
    label = f"{name}{year}"
    rows = groups.filter(col(f"{name}_year") == year)
    return rows.select(col(key).alias(label), col(f"{name}_sum").alias(f"{label}_sum"))


def joined(shop, web, key="who", web_key="who"):
    """Customers of both years in the shops and on the web."""
    first = of_year("s", shop, 2001, key)
    return (
        first.join(of_year("s", shop, 2002, key), left_on="s2001", right_on="s2002")
        .join(of_year("w", web, 2001, web_key), left_on="s2001", right_on="w2001")
        .join(of_year("w", web, 2002, web_key), left_on="s2001", right_on="w2002")
    )


def semi_joins(frame):
    return sum(
        isinstance(node, Join) and node.how == "semi"
        for node in each_node(frame._get_optimized_plan())
    )


def check(frame, cut):
    """The same as the plan as it was written; how many semi joins there are."""
    assert semi_joins(frame) == cut
    result = frame.collect()
    fresh = type(frame)(frame._plan, frame._schema)
    expected = fresh.collect(optimize=False, use_physical_planner=False)
    tm.assert_frame_equal(result, expected)
    return result


@pytest.mark.parametrize("dtype", ["str", "string", "string[pyarrow]"])
def test_years_of_two_kinds_of_sales(dtype):
    people = customers(dtype=dtype)
    people.loc[5, "who"] = None
    shop = grouped("s", sales("s", 5_000), people)
    web = grouped("w", sales("w", 200), people)
    result = check(joined(shop, web), cut=2)
    assert 0 < len(result) < 60


def test_files(tmp_path):
    people = customers()
    sales("s", 5_000).to_parquet(tmp_path / "s.parquet")
    sales("w", 200).to_parquet(tmp_path / "w.parquet")
    shop = grouped("s", scan(tmp_path / "s.parquet"), people)
    web = grouped("w", scan(tmp_path / "w.parquet"), people)
    assert len(check(joined(shop, web), cut=2))


def test_key_of_the_sales_themselves():
    people = customers()
    shop = grouped("s", sales("s", 5_000), people, by="number")
    web = grouped("w", sales("w", 200), people, by="number")
    frame = joined(shop, web, key="s_number", web_key="w_number")
    assert len(check(frame, cut=2))


def test_three_kinds_of_sales():
    # the second is cut to the keys of the first, the third to those of both
    people = customers()
    shop, web, mail = (
        grouped(name, sales(name, n), people)
        for name, n in (("s", 9_000), ("w", 150), ("m", 1_500))
    )
    frame = joined(shop, web).join(
        of_year("m", mail, 2001), left_on="s2001", right_on="m2001"
    )
    check(frame, cut=2 + 3)


def test_groups_that_something_else_reads():
    people = customers()
    shop = grouped("s", sales("s", 5_000), people)
    web = grouped("w", sales("w", 200), people)
    both = joined(shop, web).select(col("s2001_sum").alias("sum"))
    everything = shop.select(col("s_sum").alias("sum"))
    check(concat([both, everything]), cut=0)


def test_groups_joined_by_another_column_too():
    # the shops' groups are read twice, and once without the key of the join
    people = customers()
    shop = grouped("s", sales("s", 2_000), people)
    web = grouped("w", sales("w", 40), people)
    first = shop.select(col("who"), col("s_sum").alias("sum"))
    years = shop.select(col("s_year"), col("s_sum").alias("other"))
    few = web.filter(col("w_sum") > 20).select(col("w_year"), col("who").alias("w"))
    frame = first.join(few, left_on="who", right_on="w").join(
        years, left_on="w_year", right_on="s_year"
    )
    check(frame, cut=0)


def test_two_keys_of_as_many_rows(monkeypatch):
    monkeypatch.setattr(smaller_groups_first, "_MOST_KEPT", 1)
    # one is cut to the keys of the other, not each to those of the other
    rng = np.random.default_rng(0)
    first = pd.DataFrame({"a": rng.integers(0, 40, 30), "b": rng.integers(0, 40, 30)})
    second = pd.DataFrame({"c": rng.integers(0, 40, 30), "d": rng.integers(0, 40, 30)})
    one = first.lazy().group_by("a", "b").agg(col("b").sum().alias("one"))
    other = second.lazy().group_by("d", "c").agg(col("c").sum().alias("other"))
    others = other.filter(col("other") > 0)
    check(one.join(others, left_on=["a", "b"], right_on=["c", "d"]), cut=1)
    check(others.join(one, left_on=["d", "c"], right_on=["b", "a"]), cut=1)


def test_outer_joins_stay():
    people = customers()
    shop = grouped("s", sales("s", 5_000), people)
    web = grouped("w", sales("w", 200), people)
    first = of_year("s", shop, 2001)
    frame = first.join(
        of_year("w", web, 2001), left_on="s2001", right_on="w2001", how="left"
    )
    check(frame, cut=0)


@pytest.mark.parametrize("rows, cut", [(60, 1), (3_000, 0)])
def test_only_if_few_keys_are_asked_for(rows, cut):
    people = customers()
    shop = grouped("s", sales("s", 5_000), people)
    web = grouped("w", sales("w", rows), people)
    frame = of_year("s", shop, 2001).join(
        web.group_by("who").agg(col("w_sum").sum().alias("all")),
        left_on="s2001",
        right_on="who",
    )
    check(frame, cut)


def test_not_for_few_rows(monkeypatch):
    monkeypatch.setattr(smaller_groups_first, "_GROUPED_MIN_ROWS", 100_000)
    people = customers()
    shop = grouped("s", sales("s", 5_000), people)
    web = grouped("w", sales("w", 200), people)
    check(joined(shop, web), cut=0)


def test_numbers_of_a_file_that_have_gaps(tmp_path):
    # (the range of the numbers says 4,000 orders, but there are 1,000 of four lines)
    order = np.repeat(np.arange(1000) * 4, 4)
    late = np.arange(4000) % 3 == 0
    path = tmp_path / "lines.parquet"
    pd.DataFrame({"order": order, "late": late}).to_parquet(path)
    lines = scan(path)
    every = lines.group_by("order").agg(col("late").count().alias("n"))
    some = lines.filter(col("late")).group_by("order").agg(col("late").sum().alias("m"))
    query = every.join(some.filter(col("m") > 1), on="order")
    check(query, cut=0)
