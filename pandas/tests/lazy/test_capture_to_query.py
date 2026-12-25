"""SQL for eager code: what the text is, and what is refused."""

import inspect

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    SQLWriteError,
    col,
)
from pandas.lazy.capture import (
    capture,
    to_query,
)

pytest.importorskip("pyarrow")
pytest.importorskip("sqlglot", minversion="30.41.0")

pytestmark = pytest.mark.allow_conversion


@pytest.fixture
def orders():
    return pd.DataFrame(
        {
            "id": [1, 2, 3],
            "customer": [7, 8, 7],
            "city": pd.Series(["Rome", "Oslo", "Rome"], dtype="str"),
            "price": [3.0, 5.0, 4.0],
            "day": pd.to_datetime(["2024-01-01", "2024-02-01", "2024-02-03"]),
        }
    )


def flat(func, *args, **kwargs):
    kwargs.setdefault("not_null", "data")
    return " ".join(to_query(func, *args, **kwargs).split())


def test_a_total_is_a_subquery(orders):
    def dearer(orders):
        return orders.loc[orders["price"] > orders["price"].mean() * 2, ["id"]]

    assert flat(dearer, orders) == (
        "SELECT orders.id FROM orders WHERE orders.price > ( ( SELECT "
        "AVG(orders_2.price) AS value FROM orders AS orders_2 ) * 2 )"
    )


def test_a_result_that_is_one_value(orders):
    assert flat(lambda orders: orders["price"].max(), orders) == (
        "SELECT MAX(orders.price) AS value FROM orders"
    )
    text = flat(lambda orders: orders["price"].max() - orders["price"].min(), orders)
    assert text.startswith("SELECT ( SELECT MAX(") and text.endswith(") AS value")


def test_a_result_of_several_values(orders):
    def report(orders):
        return {"orders": orders.shape[0], "most": orders["price"].max(), "year": 2024}

    text = flat(report, orders)
    assert "AS orders," in text and "AS most," in text and "2024 AS year" in text


def test_group_keys_are_columns(orders):
    text = flat(lambda orders: orders.groupby("city")["price"].sum(), orders)
    assert text == (
        "SELECT orders.city, SUM(orders.price) AS price FROM orders "
        "GROUP BY orders.city ORDER BY orders.city ASC"
    )


def test_rows_are_not_looked_at(orders):
    def code(orders):
        orders = orders[orders["price"] > orders["price"].quantile(0.9)]
        orders = orders.assign(day=pd.to_datetime(orders["city"]))
        return orders.groupby("customer").agg(n=("id", "nunique")).reset_index()

    text = to_query(code, orders)
    assert to_query(code, orders.iloc[:0]) == text
    assert to_query(code, orders.lazy()) == text


def test_names_of_the_tables(orders):
    def joined(left, right, how="inner"):
        return left.merge(right, on="id", how=how)[["id"]]

    text = flat(joined, orders, orders[["id"]], how="left")
    assert "FROM left LEFT JOIN right" in text.replace('"', "")

    def of_dict(t):
        return t["a"].merge(t["b"], on="id")[["id"]]

    assert "FROM a JOIN b" in flat(of_dict, {"a": orders, "b": orders[["id"]]})

    def of_names(**tables):
        return tables["a"][["id"]]

    assert "FROM a" in flat(of_names, a=orders)


def _of_another_function(orders):
    return pd.concat([orders[["id"]], orders[["id"]]])


STEPS = [_of_another_function]


@pytest.mark.parametrize(
    "code",
    [
        lambda orders: _of_another_function(orders),
        lambda orders: STEPS[0](orders),
        _of_another_function,
    ],
)
def test_functions_that_the_code_calls(orders, code):
    assert "UNION ALL" in to_query(code, orders)
    # the functions themselves stay as they are
    assert len(STEPS[0](orders)) == 6


def test_variables_of_the_enclosing_function(orders):
    calls = []

    def twice(df, depth):
        calls.append(depth)
        return twice(df, depth - 1) if depth else np.where(df["id"] > 1, "a", "b")

    def code(orders):
        orders["kind"] = twice(orders, 2)
        return orders[["kind"]]

    assert "CASE WHEN orders.id > 1 THEN 'a' ELSE 'b' END" in flat(code, orders)
    assert calls == [2, 1, 0]
    assert "kind" not in orders


def test_pandas_as_an_argument(orders):
    def code(library, orders):
        return library.concat([orders, orders])

    assert "UNION ALL" in to_query(code, pd, orders)


def test_numpy_choices(orders):
    def code(orders):
        near = orders["city"] == "Rome"
        half = np.where(orders["id"] == 2, orders["price"] / 2, np.nan)
        orders["x"] = np.where(near, orders["price"], half)
        orders["y"] = np.select([near, orders["id"] > 5], [1, 2])
        return orders[["x", "y"]]

    text = flat(code, orders)
    assert "CASE WHEN orders.city = 'Rome' THEN 1 WHEN orders.id > 5 THEN 2" in text
    assert "THEN orders.price WHEN" in text or "THEN orders.price ELSE CASE" in text


def test_isin_values_of_a_column(orders):
    def code(orders):
        known = orders[orders["price"] > 3]["customer"].unique().tolist()
        return orders[orders["customer"].isin(known)]

    assert "EXISTS(" in to_query(code, orders)


def test_row_order(orders):
    def code(orders):
        return orders.head(2)[["id"]]

    with pytest.raises(SQLWriteError, match="has no row order"):
        to_query(code, orders)
    text = flat(code, orders, row_order={"orders": "id"})
    assert text.endswith("ORDER BY orders.id ASC LIMIT 2")


def test_dialect(orders):
    text = to_query(lambda t: t["price"].round(1), orders, dialect="postgres")
    assert "DOUBLE PRECISION" in text


@capture
def _captured(orders):
    return orders[orders["price"] > orders["price"].mean()]


def test_a_captured_function(orders):
    assert "AVG(" in to_query(inspect.unwrap(_captured), orders)
    tm.assert_frame_equal(_captured(orders), orders.iloc[[1]])


def _if_on_a_total(orders):
    if orders["price"].sum() > 3:
        return orders
    return orders[["id"]]


def _swallowed(orders):
    try:
        return orders.head(int(orders["id"].max()))
    except Exception:
        return orders


def _to_another_frame(orders):
    values = np.where(orders["id"] > 1, 1, 2)
    late = orders.sort_values("price")
    late["x"] = values
    return late


@pytest.mark.parametrize(
    "code, message, line",
    [
        (_if_on_a_total, "``bool`` needs a value", 'if orders["price"].sum() > 3'),
        (_swallowed, "``int`` needs a value", 'int(orders["id"].max())'),
        (_to_another_frame, "an array for other rows", 'late["x"] = values'),
        (lambda orders: len(orders), "number of rows", "len(orders)"),
        (lambda orders: [r + 1 for r in orders["id"]], "Series", 'orders["id"]'),
        (lambda orders: orders["id"].to_numpy(), "needed", "to_numpy"),
        (lambda orders: orders["price"].unique()[0], "getitem", "unique()[0]"),
        (
            lambda orders: orders.pivot_table("id", "city", "customer"),
            "DataFrame",
            "pivot",
        ),
        (lambda orders: round(orders["price"].sum()), "round", "round("),
        (lambda orders: f"{orders['price'].sum()}", "format", "sum()"),
    ],
)
def test_code_that_needs_rows(orders, code, message, line):
    with pytest.raises(SQLWriteError, match=message) as err:
        to_query(code, orders)
    text = str(err.value)
    assert "test_capture_to_query.py:" in text and line in text


def test_wrong_calls(orders):
    with pytest.raises(TypeError, match="no argument is a DataFrame"):
        to_query(lambda: 1)
    with pytest.raises(TypeError, match="give a dict"):
        to_query(lambda *t: t[0], orders)
    with pytest.raises(TypeError, match="give a dict"):
        to_query(lambda t: t[0], [orders])
    with pytest.raises(ValueError, match="make them one with reset_index"):
        to_query(lambda t: t, orders.set_index("id"))
    with pytest.raises(SQLWriteError, match="several results"):
        to_query(lambda t: (t, t), orders)
    with pytest.raises(SQLWriteError, match="returns a int"):
        to_query(lambda t: 1, orders)
    with pytest.raises(SQLWriteError, match="that the code itself makes"):
        to_query(lambda t: t.merge(pd.DataFrame({"id": [1]}), on="id"), orders)


def test_an_error_of_the_code_is_raised(orders):
    with pytest.raises(KeyError, match="prize"):
        to_query(lambda t: t["prize"], orders)


@pytest.mark.parametrize("physical", [True, False])
@pytest.mark.parametrize("dtype", ["float64", "Float64", "double[pyarrow]", "int64"])
@pytest.mark.parametrize("decimals", [0, 1, -1])
def test_round_of_the_engine(physical, dtype, decimals):
    df = pd.DataFrame({"x": [0.25, 0.35, 2.5, -15.0, 25.0, 1.005]}).astype(dtype)
    query = df.lazy(col("x").round(decimals).alias("x"))
    result = query.collect(use_physical_planner=physical)
    expected = df["x"].round(decimals)
    assert result["x"].dtype == query.schema["x"].to_pandas_dtype()
    tm.assert_series_equal(result["x"], expected)


def test_round_in_a_lazy_query(orders):
    text = orders.lazy(col("price").round(2).alias("x")).to_query(orders=orders)
    assert "ROUND_EVEN" in text
    with pytest.raises(SQLWriteError, match="round"):
        orders.lazy(col("id").round(-2).alias("x")).to_query(orders=orders)
