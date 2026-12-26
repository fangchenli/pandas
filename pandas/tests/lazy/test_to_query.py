"""The text that ``LazyDataFrame.to_query`` writes, its options and its errors.

``test_to_query_duckdb.py`` compares what the text gives in a database.
"""

import re

import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    SQLWriteError,
    coalesce,
    col,
    concat,
    scan,
    when,
)

pytest.importorskip("sqlglot", minversion="30.41.0")


def squeeze(text):
    """The text on one line."""
    return re.sub(r"\( | (?=\))", lambda m: m[0].strip(), " ".join(text.split()))


@pytest.fixture
def orders():
    return pd.DataFrame(
        {
            "id": [1, 2, 3],
            "city": ["Rome", "Oslo", None],
            "price": [3.0, None, 5.0],
            "count": [1, 2, 3],
            "day": pd.to_datetime(["2026-01-01", "2026-02-01", None]),
        }
    )


def test_one_statement(orders):
    query = (
        orders.lazy()
        .filter(col("price") > 1)
        .group_by("city")
        .agg(col("price").sum().alias("total"))
        .filter(col("total") > 2)
        .sort("total", descending=True)
        .head(3)
    )
    expected = (
        "SELECT orders.city, SUM(orders.price) AS total FROM orders "
        "WHERE orders.price > 1 AND NOT orders.city IS NULL GROUP BY orders.city "
        "HAVING SUM(orders.price) > 2 ORDER BY SUM(orders.price) DESC LIMIT 3"
    )
    assert squeeze(query.to_query(orders=orders)) == expected


def test_not_null_makes_it_shorter(orders):
    query = orders.lazy().group_by("id").agg(col("count").sum().alias("n"))
    long = squeeze(query.to_query(orders=orders))
    assert "COALESCE" in long and "WHERE NOT orders.id IS NULL" in long
    short = squeeze(query.to_query(orders=orders, not_null="data"))
    assert "COALESCE" not in short and "WHERE" not in short
    told = query.to_query(orders=orders, not_null={"orders": ["id", "count"]})
    assert squeeze(told) == short
    one = squeeze(query.to_query(orders=orders, not_null={"orders": "id"}))
    assert "COALESCE" in one and "WHERE" not in one


def test_missing_values_follow_the_storage(orders):
    # NumPy: a missing value is unlike 1; nullable: nothing is known of it
    numpy = squeeze(orders.lazy().filter(col("price") != 1).to_query())
    assert "COALESCE(self.price <> 1, TRUE)" in numpy
    masked = orders.convert_dtypes()
    result = squeeze(masked.lazy().filter(col("price") != 1).to_query())
    assert result.endswith("WHERE self.price <> 1")


def test_join_by_missing_keys(orders):
    query = orders.lazy().join(orders[["city"]].copy().lazy(), on="city")
    with pytest.raises(ValueError, match="no name"):
        query.to_query(orders=orders)
    other = orders[["city"]].copy()
    query = orders.lazy().join(other, on="city")
    assert "IS NOT DISTINCT FROM" in query.to_query(orders=orders, other=other)
    # there such a join would compare every pair of rows
    result = query.to_query(orders=orders, other=other, dialect="postgres")
    assert "DISTINCT" not in result
    result = query.to_query(orders=orders, other=other, not_null={"other": "city"})
    assert "ON orders.city = other.city" in result


def test_table_joined_with_itself(orders):
    query = orders.lazy().join(orders, on="id")
    result = squeeze(query.to_query(orders=orders))
    assert "FROM orders INNER JOIN orders AS orders_2" in result or (
        "FROM orders JOIN orders AS orders_2" in result
    )


def test_shared_step_is_written_once(orders):
    totals = orders.lazy().group_by("city").agg(col("price").sum().alias("price"))
    query = totals.join(totals.select(col("price").max().alias("top")), how="cross")
    assert query.to_query(orders=orders).count("GROUP BY") == 1


@pytest.mark.parametrize(
    "make",
    [
        lambda q: q.head(2),
        lambda q: q.tail(2),
        lambda q: q.with_columns(col("count").cum_sum().alias("n")),
        lambda q: q.with_columns(col("count").shift().alias("before")),
        lambda q: q.group_by("city").agg(col("price").first().alias("p")),
        lambda q: q.distinct("city"),
    ],
)
def test_row_order(orders, make):
    query = make(orders.lazy())
    with pytest.raises(SQLWriteError, match="row_order="):
        query.to_query(orders=orders)
    expected = make(orders.lazy().sort("id")).to_query(orders=orders)
    assert "ORDER BY" in expected
    order = {"orders": "id"}
    assert query.to_query(orders=orders, row_order=order) == expected


def test_default_of_lag_fills_rows_without_a_group(orders):
    lag = col("count").lag(1, default=0).over("city").alias("before")
    result = squeeze(orders.lazy().sort("id").with_columns(lag).to_query())
    assert "LAG(self.count, 1, 0) OVER" in result.replace('"count"', "count")
    assert "ELSE 0 END AS before" in result


def test_unread_columns_of_the_order_are_left_out(orders):
    query = (
        orders.lazy()
        .sort("day", "id")
        .group_by("city")
        .head(1)
        .select("city", "price")
        .sort("city")
    )
    result = query.to_query(orders=orders)
    # nothing but the last sort needs an order after the first rows are found
    assert "__place_" not in result


def test_join_asof(orders):
    days = pd.DataFrame({"day": orders["day"].iloc[:1], "rate": [1.5]})
    query = orders.lazy().sort("day").join_asof(days.lazy(), on="day")
    tables = {"orders": orders, "days": days}
    assert "ASOF LEFT JOIN days" in query.to_query(tables)
    assert "LEFT JOIN LATERAL" in query.to_query(tables, dialect="postgres")
    near = (
        orders.lazy().sort("day").join_asof(days.lazy(), on="day", strategy="nearest")
    )
    with pytest.raises(SQLWriteError, match="nearest"):
        near.to_query(tables)


def test_errors_only_for_what_is_read(orders):
    query = orders.lazy().with_columns(col("city").str.swapcase().alias("other"))
    with pytest.raises(SQLWriteError, match="str_swapcase"):
        query.to_query()
    query.filter(col("id") > 1).select("id").to_query()


@pytest.mark.parametrize(
    "make, match",
    [
        (lambda q: q.filter(col("city").str.contains(r"\bR")), "expression"),
        (lambda q: q.select(col("city").str.slice(-2).alias("c")), "slice"),
        (lambda q: q.agg(col("price").quantile(0.5, "lower").alias("q")), "quantile"),
        (lambda q: q.select(col("price").cast("str").alias("p")), "cast"),
        (lambda q: q.with_columns(col("id").alias("ID")), "case"),
    ],
)
def test_refused(orders, make, match):
    with pytest.raises(SQLWriteError, match=match):
        make(orders.lazy()).to_query()


def test_arguments(orders):
    query = orders.lazy()
    with pytest.raises(ValueError, match="not_null"):
        query.to_query(not_null="all")
    with pytest.raises(ValueError, match="row_order"):
        query.to_query(row_order={"other": "id"})
    with pytest.raises(ValueError, match="no column"):
        query.to_query(row_order={"self": "nothing"})
    with pytest.raises(ValueError, match="dialect"):
        query.to_query(dialect="nothing")


def test_names_are_quoted_where_needed():
    df = pd.DataFrame({"order": [1], "Größe": [2], 'a "b"': [3], "plain": [4]})
    result = df.lazy().to_query({"my table": df})
    for name in ('"order"', '"Größe"', '"a ""b"""', '"my table".plain'):
        assert name in result


def test_text_cannot_leave_its_quotes(orders):
    query = orders.lazy().filter(col("city") == "'; DROP TABLE orders; --")
    assert "'''; DROP TABLE orders; --'" in query.to_query()


def test_dialects(orders):
    query = orders.lazy().select(
        (col("count") / 2).alias("half"),
        (col("count") // 2).alias("whole"),
        coalesce(col("price"), 0).alias("price"),
        when(col("id") > 1).then(1).otherwise(0).alias("flag"),
    )
    assert "DOUBLE PRECISION" in query.to_query(dialect="postgres")
    for dialect in ("snowflake", "bigquery", "sqlite", "mysql"):
        assert query.to_query(dialect=dialect).startswith("SELECT")


def test_duckdb_reads_the_file(orders, tmp_path):
    pytest.importorskip("pyarrow")
    duckdb = pytest.importorskip("duckdb")
    path = tmp_path / "orders.parquet"
    orders.to_parquet(path)
    query = scan(path).filter(col("id") > 1).select("id", "count").sort("id")
    result = duckdb.sql(query.to_query(not_null="data")).df()
    tm.assert_frame_equal(result, query.collect(), check_dtype=False)
    with pytest.raises(ValueError, match="no name"):
        query.to_query(dialect="postgres")
    assert "FROM orders" in query.to_query(orders=scan(path), dialect="postgres")


def test_concat(orders):
    query = concat([orders.lazy().select("id"), orders.lazy().select("id")])
    assert "UNION ALL" in query.to_query(orders=orders)


def test_plan_is_not_changed(orders):
    query = (
        orders.lazy().sort("id").with_columns(col("count").cum_sum().alias("n")).head(2)
    )
    expected = query.collect()
    assert query.to_query() == query.to_query()
    tm.assert_frame_equal(query.collect(), expected)
