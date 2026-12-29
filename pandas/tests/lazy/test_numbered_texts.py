"""Texts stay numbers between a group-by and what reads them
(physical/numbered_texts.py)."""

import datetime

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    concat,
    lit,
    sql,
    when,
)
from pandas.lazy.backends.numpy.sort import (
    is_ascending,
    stable_argsort,
)
from pandas.lazy.physical import late
from pandas.lazy.physical.numbered_texts import (
    NumberedText,
    as_ranks,
    late_values,
    union_of_texts,
)

pa = pytest.importorskip("pyarrow")
import pyarrow.compute as pc


@pytest.fixture
def frames():
    """Sales of items, of which some have no kind."""
    rng = np.random.default_rng(3)
    n = 60_000
    items = pd.DataFrame(
        {
            "item": range(3_000),
            "name": [f"the item with number {i % 2_500}" for i in range(3_000)],
            "kind": pd.Series([f"k{i % 7}" for i in range(3_000)], dtype="str"),
        }
    )
    items.loc[::11, "kind"] = None
    items["name"] = items["name"].astype("str")
    sales = pd.DataFrame(
        {
            "sold": rng.integers(0, 3_000, n),
            "month": rng.integers(0, 12, n),
            "paid": rng.integers(0, 99, n).astype("float64"),
        }
    )
    return {"sales": sales, "items": items}


@pytest.fixture
def groups(frames):
    """20,000 groups or more by a name, a kind and a month."""
    joined = (
        frames["sales"]
        .lazy()
        .join(frames["items"].lazy(), left_on="sold", right_on="item")
    )
    return joined.group_by("name", "kind", "month").agg(col("paid").sum().alias("all"))


def check(query, most_read=None):
    """The result is right, and at most ``most_read`` texts were put together."""
    query.collect()
    late.stats["rows"] = 0
    found = query.collect()
    read = late.stats["rows"]
    with pd.option_context("compute.lazy.late_gather", False):
        tm.assert_frame_equal(found, query.collect())
    expected = query.collect(optimize=False, use_physical_planner=False)
    expected = expected.astype(found.dtypes)
    order = {"by": list(found.columns), "ignore_index": True}
    tm.assert_frame_equal(found.sort_values(**order), expected.sort_values(**order))
    if most_read is not None:
        assert read <= most_read


def test_groups_of_groups(groups):
    query = groups.group_by("name", "kind").agg(col("all").max().alias("most"))
    check(query.group_by("kind").agg(col("most").sum().alias("sum")), 100)


@pytest.mark.parametrize(
    "value",
    [
        col("kind").fill_null("none"),
        col("kind").is_null(),
        col("kind").str.upper(),
        col("kind") == "k3",
        col("kind").str.len(),
        when(col("month") > 3).then(col("kind")).otherwise(None),
        when(col("month") >= 0).then(col("kind")).otherwise(None),
        when(col("month") > 3).then(col("kind")).otherwise(lit("early")),
        when(col("kind") == "k3").then(col("name")).otherwise(None),
    ],
)
def test_values_of_texts(groups, value):
    query = groups.select(value.alias("value"), col("all"), col("month"))
    check(query)
    check(query.group_by("value").agg(col("all").sum().alias("sum")))


@pytest.mark.parametrize("has_the_text", [True, False])
@pytest.mark.parametrize("missing", [0, 1, 2])
def test_a_text_for_the_missing_ones(has_the_text, missing):
    texts = pa.array(["a", *["-"] * has_the_text, *[None] * missing, "b"])
    column = late.NumberedText(texts, np.arange(40_000) % len(texts))
    arrays = late.LateColumns({"t": column})
    expr = col("t").fill_null("-").alias("t")
    found = dict(late_values((expr,), arrays, None))[id(expr)][1]
    if missing == 0 or (has_the_text and missing == 1):
        # (a union with the column itself needs no new numbers)
        assert found.source is texts
    expected = pc.fill_null(column.gather(), "-")
    assert pa.array(found.gather()).equals(pa.array(expected))


@pytest.mark.parametrize("has_none", [True, False])
def test_missing_rows_share_the_missing_text(has_none):
    texts = pa.array(["a", None, "b"] if has_none else ["a", "b"])
    column = late.NumberedText(texts, np.arange(40_000) % len(texts))
    rows = np.arange(len(column))[::-1]
    found = column.take_or_missing(rows, rows % 3 == 0)
    assert (found.source is texts) == has_none
    assert found.source.null_count == 1
    expected = column.gather().take(pa.array(rows, mask=rows % 3 == 0))
    assert found.gather().equals(expected)


def test_text_of_a_dropped_row(frames):
    # "none" is no number, but no row has it when the texts become numbers
    items = frames["items"]
    items["size"] = [str(i % 9) if i % 9 else "none" for i in range(len(items))]
    items["size"] = items["size"].astype("str")
    joined = frames["sales"].lazy().join(items.lazy(), left_on="sold", right_on="item")
    query = joined.group_by("size", "sold").agg(col("paid").sum().alias("all"))
    query = query.filter(col("size") != "none")
    check(query.select(col("size").cast("int64").alias("size"), "all"))


def test_union(groups):
    one = groups.select("kind", "name", "all")
    others = [
        one.filter(col("all") > 100),
        one.select(lit(None).cast("str").alias("kind"), "name", "all"),
        one.select(col("name").alias("kind"), col("kind").alias("name"), "all"),
        one.select(lit("other").alias("kind"), "name", "all"),
    ]
    for other in others:
        both = concat([one, other])
        check(both)
        check(both.group_by("kind").agg(col("all").count().alias("n")))


@pytest.mark.parametrize(
    "parts",
    [
        [["a", "b", "c", None], ["c", "a"]],
        [["a", "b", "c"], ["c", None, "x"]],
        [["a", None], ["y", None, "x"], ["x", "a", "z"]],
        [["a", "b"], ["c", "d"]],
        [["a", "b", None], [None]],
    ],
)
def test_union_keeps_the_numbers_of_the_longest(parts):
    sources = [pa.array(part, type=pa.large_string()) for part in parts]
    longest = max(sources, key=len)
    # (the first source twice)
    columns = [
        NumberedText(source, np.arange(len(source)).repeat(9))
        for source in [*sources, sources[0]]
    ]
    out = union_of_texts(columns)
    expected = [value for column in columns for value in column.gather().to_pylist()]
    assert out.gather().to_pylist() == expected
    assert out.source.slice(0, len(longest)).equals(longest)
    values = out.source.to_pylist()
    assert len(set(values)) == len(values)


def test_ranks_of_more_texts_than_rows():
    source = pa.array([f"t{i}" for i in range(2_000)], type=pa.large_string())
    assert as_ranks(NumberedText(source, np.arange(5))) is None
    assert as_ranks(NumberedText(source, np.arange(4_000) % 2_000)) is not None


def test_rollup(frames):
    # (TPC-DS q67)
    pytest.importorskip("sqlglot")
    query = """
        SELECT * FROM (
            SELECT kind, name, month, total,
                   rank() OVER (PARTITION BY kind ORDER BY total DESC) AS place
            FROM (SELECT kind, name, month, sum(paid) AS total
                  FROM sales, items WHERE sold = item
                  GROUP BY ROLLUP (kind, name, month)) AS a) AS b
        WHERE place <= 5
        ORDER BY kind NULLS FIRST, name NULLS FIRST, month NULLS FIRST, total, place
    """
    check(sql(query, frames), 5_000)


@pytest.mark.parametrize("having", [col("name") > "the item with number 7", None])
def test_text_that_the_filter_reads(groups, having):
    query = groups.group_by("name").agg(
        col("all").sum().alias("sum"), col("kind").count().alias("n")
    )
    check(query if having is None else query.filter(having))


def day(number):
    return datetime.date(2020, 1, 1) + datetime.timedelta(int(number))


@pytest.fixture
def days(frames):
    """Two tables of the sales of each item on each day it has some, the days as
    objects or as texts."""
    sales = frames["sales"]
    sales["on"] = sales["month"] * 30 + sales["sold"] % 30
    calendar = pd.DataFrame({"number": range(400)})
    calendar["day"] = [day(i) if i % 50 else None for i in range(400)]
    calendar["name"] = [f"day {i}" if i % 50 else None for i in range(400)]
    calendar["name"] = calendar["name"].astype("str")
    joined = sales.lazy().join(calendar.lazy(), left_on="on", right_on="number")
    return [
        joined.filter(test)
        .group_by(col("sold").alias(f"sold{i}"), col(key).alias(f"day{i}"))
        .agg(col("paid").sum().alias(f"paid{i}"))
        for i, (key, test) in enumerate(
            [
                ("day", col("paid") > 40),
                ("day", col("paid") < 60),
                ("name", col("paid") > 40),
                ("name", col("paid") < 60),
            ]
        )
    ]


@pytest.mark.parametrize("texts", [False, True])
@pytest.mark.parametrize("how", ["outer", "left"])
def test_outer_join_and_sort(days, texts, how):
    # (TPC-DS q51)
    i, j = (2, 3) if texts else (0, 1)
    left, right = days[i], days[j]
    joined = left.join(
        right,
        left_on=[f"sold{i}", f"day{i}"],
        right_on=[f"sold{j}", f"day{j}"],
        how=how,
    )
    there = col(f"day{i}").is_not_null()
    either = joined.select(
        when(there).then(col(f"day{i}")).otherwise(col(f"day{j}")).alias("day"),
        col(f"day{j}").alias("other"),
        col(f"sold{i}").alias("item"),
        col(f"paid{i}").alias("first"),
        col(f"paid{j}").alias("second"),
    )
    check(either, 200_000)
    ordered = either.sort(
        "day", "item", "second", "first", descending=[True] + 3 * [False]
    )
    # (the texts of the join's result and of each group's key are never put together)
    check(ordered.limit(50), 1_000 if how == "outer" else None)
    check(either.sort("other", "first", "item").limit(50))


def test_objects_that_are_equal_but_not_the_same():
    # 1 == True == 1.0: the numbers of one must not stand for the others
    kinds = pd.DataFrame({"key": range(4)})
    kinds["value"] = pd.Series([1, True, 1.0, None], dtype=object)
    rows = pd.DataFrame({"at": np.arange(30_000) % 4, "n": np.arange(30_000)})
    joined = rows.lazy().join(kinds.lazy(), left_on="at", right_on="key")
    found = joined.filter(col("n") >= 0).select("value", "n").collect()
    assert found["value"][:4].tolist() == [1, True, 1.0, None]
    assert list(map(type, found["value"][:3])) == [int, bool, float]
    query = joined.group_by("value").agg(col("n").count().alias("n"))
    assert query.collect()["n"].tolist() == [22_500]


@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("step", ["D", "h"])
@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_order_of_days_and_booleans(unit, step, missing, descending):
    rng = np.random.default_rng(5)
    times = rng.integers(-900, 900, 30_000).astype(f"timedelta64[{step}]")
    frame = pd.DataFrame(
        {
            "flag": rng.random(30_000) < 0.5,
            "time": (np.datetime64("1970-01-01") + times).astype(f"M8[{unit}]"),
            "row": np.arange(30_000),
        }
    )
    if missing:
        frame.loc[::7, "time"] = pd.NaT
    by = ["flag", "time", "row"]
    down = [not descending, descending, False]
    expected = frame.sort_values(by, ascending=[not d for d in down], ignore_index=True)
    found = frame.lazy().sort(*by, descending=down)
    tm.assert_frame_equal(found.collect(), expected)
    # (rows in order already)
    again = expected.lazy().sort(*by, descending=down)
    tm.assert_frame_equal(again.collect(), expected)


def test_rows_in_order_are_not_moved():
    assert not is_ascending(np.array([1, 2, 2, 1]))
    assert is_ascending(np.array([1, 2, 2, 5]))
    assert is_ascending(np.array([3]))
    assert is_ascending(np.array([], dtype=np.int64))
    late_drop = np.arange(200_000)
    late_drop[-1] = 0
    assert not is_ascending(late_drop)
    assert stable_argsort(late_drop)[:3].tolist() == [0, 199_999, 1]


@pytest.fixture
def months(frames):
    """Sums by a kind that some items do not have and a month, as SQL has it."""
    pytest.importorskip("sqlglot")
    return sql(
        "SELECT kind, name, month, sum(paid) total FROM sales, items"
        " WHERE sold = item GROUP BY kind, name, month",
        frames,
    )


def test_windows_by_texts(months):
    query = months.with_columns(col("kind").fill_null("").alias("known"))
    query = query.with_columns(
        col("total").mean().over(["kind", "name"]).alias("mean"),
        col("total").max().over(["known", "name", "month"]).alias("most"),
        col("total").cum_sum().over("name").alias("running"),
    )
    plain = query.collect()
    assert plain["mean"].isna().equals(plain["kind"].isna())
    check(query.group_by("kind").agg(col("most").sum().alias("m")), 100)


def test_window_of_the_text_that_it_is_partitioned_by(months):
    check(
        months.with_columns(
            col("name").count().over("name").alias("rows"),
            col("name").min().over("kind").alias("first"),
        )
    )


@pytest.mark.parametrize(
    "test",
    [
        col("kind").is_not_null(),
        col("kind").is_not_null() & (col("name") > "the item with number 2"),
        (col("kind") != "k1") & (col("total") > 50) & col("name").is_not_null(),
        (col("kind") == "k2") | (col("total") > 200),
        col("kind").isin(["k1", "k3"]),
        ~(col("kind") == "k1"),
        col("kind") == "none like this",
    ],
)
def test_filter_of_texts(months, test):
    check(months.filter(test))
    check(months.filter(test).group_by("month").agg(col("total").sum().alias("sum")))


def test_filter_reads_each_text_once(months):
    test = col("kind").is_not_null() & (col("name") > "the item with number 2")
    query = months.filter(test).group_by("month").agg(col("total").sum().alias("sum"))
    check(query, 0)


@pytest.mark.parametrize("min_rows", [0, 10**9])
@pytest.mark.parametrize("same", [False, True])
def test_inner_join_on_texts(months, min_rows, same, monkeypatch):
    # (TPC-DS q47; as morsels and as whole columns)
    monkeypatch.setattr("pandas.lazy.engine.morsel.jointree._MIN_ROWS", min_rows)
    before = months.select(
        col("kind").alias("kind" if same else "kind2"),
        col("name").alias("name" if same else "name2"),
        (col("month") + 1).alias("next"),
        col("total").alias("before"),
    )
    after = before.rename({"next": "last", "before": "after"})
    after = after.with_columns((col("last") - 2).alias("last"))
    left = ["kind", "name", "month"]
    query = months.filter(col("month") > 2)
    for table, name in ((before, "next"), (after, "last")):
        right = [*(left[:2] if same else ["kind2", "name2"]), name]
        query = query.join(table, left_on=left, right_on=right)
        query = query.select(
            *left, "total", "before", *(["after"] if name == "last" else [])
        )
    check(query)
    check(query.sort("total", "kind", "name", "month").head(20), 200)
