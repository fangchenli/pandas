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
    assert text == ("SELECT MAX(orders.price) - MIN(orders.price) AS value FROM orders")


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


def test_functions_of_numpy(orders):
    def code(orders):
        orders["far"] = np.sqrt(orders["price"] ** 2 + 1)
        orders["most"] = np.maximum(orders["price"], orders["id"])
        return orders[np.log(orders["price"]) > round(orders["price"].mean(), 1)]

    text = flat(code, orders)
    assert "SQRT(" in text and "LN(" in text and "ROUND_EVEN(" in text


def test_map_joins_where_the_keys_are_unique(orders):
    def names(orders, customers):
        by_key = customers.set_index("customer")["name"]
        return orders["customer"].map(by_key)

    def spent(orders, customers):
        return orders["customer"].map(orders.groupby("customer")["price"].sum())

    customers = pd.DataFrame({"customer": [7, 8], "name": ["a", "b"]})
    assert "LEFT JOIN" in flat(spent, orders, customers)
    # a subquery with two rows is an error of the database, as eager raises
    text = flat(names, orders, customers)
    assert "JOIN" not in text and "WHERE customers.customer = orders.customer" in text


def test_groups_of_months(orders):
    def periods(orders):
        return orders.groupby(orders["day"].dt.to_period("M"))["price"].sum()

    def beside_a_key(orders):
        return orders.groupby(["city", pd.Grouper(key="day", freq="MS")]).size()

    text = flat(periods, orders, dialect="postgres")
    assert "TO_CHAR(orders.day, 'YYYY-MM')" in text and "GROUP BY" in text
    text = flat(beside_a_key, orders)
    assert "GROUP BY orders.city, DATE_TRUNC('MONTH', orders.day)" in text


def test_bins_sort_by_their_order(orders):
    def code(orders):
        size = pd.cut(orders["price"], [0, 3, 9], labels=["small", "large"])
        return orders.assign(size=size).sort_values("size")

    text = flat(code, orders)
    assert "WHEN orders.price > 0 AND orders.price <= 3 THEN 'small'" in text
    assert "WHEN 'small' THEN 0 WHEN 'large' THEN 1 END ASC" in text

    with pytest.raises(SQLWriteError, match="< or > of categories"):
        to_query(
            lambda t: t[pd.cut(t["price"], [0, 3, 9], labels=["s", "l"]) > "s"], orders
        )
    with pytest.raises(SQLWriteError, match="each category"):
        to_query(
            lambda t: t.groupby(pd.cut(t["price"], [0, 3]), observed=False).size(),
            orders,
        )


def test_totals_of_the_same_rows_are_one_query(orders):
    def code(orders):
        totals = orders.agg({"price": "sum", "id": "max"})
        low, high = orders["price"].quantile([0.25, 0.75])
        return {"n": orders.shape[0], "s": totals["price"], "range": high - low}

    text = flat(code, orders)
    assert text.count("FROM orders") == 1


def test_values_that_become_columns(orders):
    def code(orders):
        return orders.pivot_table(
            index="customer", columns="city", values="price", aggfunc="sum"
        )

    # in the order of pandas, whichever is given
    text = flat(code, orders, column_values={"city": ["Rome", "Oslo"]})
    assert 'MAX(step.v0) AS "Oslo", MAX(step.v1) AS "Rome" FROM step' in text
    # it asks for them, and says for which column
    with pytest.raises(SQLWriteError, match=r"column_values=\{'city': \[...\]\}"):
        to_query(code, orders)


@pytest.mark.parametrize(
    "code, expected",
    [
        (
            lambda t: pd.get_dummies(t[["id", "city"]], columns=["city"]),
            "orders.city = 'Oslo' AS \"city_Oslo\", orders.city = 'Rome'",
        ),
        (
            lambda t: pd.get_dummies(t["city"], drop_first=True, dtype=int),
            "SELECT CAST(CAST(orders.city = 'Rome' AS INT) AS BIGINT) AS \"Rome\" FROM",
        ),
        (
            lambda t: t.groupby(["customer", "city"])["price"].mean().unstack(),
            "THEN AVG(orders.price) END",
        ),
        (lambda t: pd.crosstab(t["customer"], t["city"]), "COALESCE(MAX(step.v0), 0)"),
    ],
)
def test_steps_that_make_columns(orders, code, expected):
    text = flat(lambda orders: code(orders), orders, column_values={"city": CITIES})
    assert expected in text


CITIES = ["Oslo", "Rome"]


def _pivoted(orders, **options):
    return orders.pivot_table(
        **{"index": "customer", "columns": "city", "values": "price", **options}
    )


@pytest.mark.parametrize(
    "code, message",
    [
        (lambda orders: _pivoted(orders, margins=True), "margins"),
        (lambda orders: _pivoted(orders, values=["price"]), "several levels"),
        (lambda orders: _pivoted(orders, index=None), "without rows"),
        (lambda orders: pd.crosstab(orders["id"], orders["city"]).melt(), "var_name"),
        (lambda orders: pd.get_dummies(orders["city"], dummy_na=True), "dummy_na"),
        (
            lambda orders: orders.set_index(["id", "city"])["price"].unstack(),
            "may be there twice",
        ),
        (lambda orders: orders[["price"]].mean().to_frame(""), 'named ""'),
        (
            lambda orders: orders.assign(n=np.arange(1, len(orders) + 1)),
            "only the database knows",
        ),
        (lambda orders: orders[["price", "city"]].stack(), "several types"),
    ],
)
def test_tables_that_are_not_written(orders, code, message):
    with pytest.raises(SQLWriteError, match=message):
        to_query(code, orders, column_values={"city": CITIES})


def test_wrong_column_values(orders):
    def code(orders):
        return pd.get_dummies(orders["city"])

    for values, error, message in [
        ("Oslo", TypeError, "need a list"),
        ([], ValueError, "none"),
        (["Oslo", None], ValueError, "missing"),
        (["Oslo", "Oslo"], ValueError, "twice"),
        ([1, 2], SQLWriteError, "not of the type"),
    ]:
        with pytest.raises(error, match=message):
            to_query(code, orders, column_values={"city": values})
    with pytest.raises(ValueError, match="'town': the code makes no columns"):
        to_query(code, orders, column_values={"city": CITIES, "town": ["Oslo"]})


def test_a_table_of_totals(orders):
    def spread(orders):
        return orders[["price"]].agg(["min", "max"])

    assert flat(spread, orders) == (
        "WITH totals AS ( SELECT MIN(orders.price) AS total_0, MAX(orders.price) AS "
        "total_1 FROM orders ), table_rows AS ( SELECT 'min' AS \"index\", "
        "totals.total_0 AS price, 0 AS row_number FROM totals UNION ALL SELECT 'max' "
        'AS "index", totals.total_1 AS price, 1 AS row_number FROM totals ) SELECT '
        'table_rows."index", table_rows.price FROM table_rows ORDER BY '
        "table_rows.row_number ASC"
    )


def test_describe_reads_only_what_is_used(orders):
    text = flat(lambda orders: orders.describe()["price"], orders)
    assert "QUANTILE_CONT(CAST(orders.price AS DOUBLE), 0.25" in text
    assert "customer" not in text
    with pytest.raises(SQLWriteError, match="describe of a column of times"):
        to_query(lambda orders: orders.describe(), orders)


def test_the_last_row_before(orders):
    def latest(orders):
        firsts = orders[orders["id"] == 1][["day", "price"]]
        out = pd.merge_asof(orders[["id", "day"]].sort_values("day"), firsts, on="day")
        return out[["id", "price"]]

    text = flat(latest, orders)
    assert "ASOF LEFT JOIN" in text and "orders.day >= " in text
    text = flat(latest, orders, dialect="postgres")
    assert "LEFT JOIN LATERAL" in text and "LIMIT 1" in text


def test_parts_of_a_text(orders):
    def parts(orders):
        out = orders[["id", "city"]].copy()
        out[["a", "b"]] = out["city"].str.split("-", n=1, expand=True)
        return out

    text = flat(parts, orders)
    assert "SPLIT_PART(orders.city, '-', 1) AS a" in text
    assert text.count("CASE WHEN") == 1  # b is missing where there is no "-"


def test_every_bin_of_time(orders):
    def by_day(orders):
        return orders.groupby("city").resample("D", on="day")["price"].sum()

    text = flat(by_day, orders)
    assert "UNNEST( GENERATE_SERIES(" in text and "INTERVAL '1' DAY" in text
    assert "LEFT JOIN shared" in text and "COALESCE(shared_2.v0, " in text
    text = flat(by_day, orders, dialect="postgres")
    assert "UNNEST" not in text and "GENERATE_SERIES(" in text
    with pytest.raises(SQLWriteError, match="in this dialect"):
        to_query(by_day, orders, dialect="snowflake")


def test_a_window_by_time(orders):
    def week(orders):
        return orders.sort_values("day").set_index("day")["price"].rolling("7D").sum()

    text = flat(week, orders, row_order={"orders": "id"})
    # the rows of the same time that come later are not in the window
    assert "PRECEDING AND INTERVAL '0.000001' SECOND PRECEDING" in text
    assert "PARTITION BY orders.day ORDER BY orders.day ASC, orders.id ASC" in text
    with pytest.raises(SQLWriteError, match="not sorted by that time first"):
        to_query(
            lambda orders: orders.set_index("day")["price"].rolling("7D").sum(),
            orders,
            row_order={"orders": "id"},
        )


def test_filled_values_without_ignore_nulls(orders):
    def filled(orders):
        return orders.sort_values("id").assign(price=lambda d: d["price"].ffill())

    assert "IGNORE NULLS" in to_query(filled, orders)
    text = flat(filled, orders, dialect="postgres", not_null=None)
    assert "IGNORE NULLS" not in text and "MAX(step.price) OVER" in text


def test_labels_of_rows(orders):
    def others(orders):
        return orders.drop(orders[orders["price"] > 4].index)[["id"]]

    with pytest.raises(SQLWriteError, match="has no row order"):
        to_query(others, orders)
    text = flat(others, orders, row_order={"orders": "id"})
    assert "NOT EXISTS(" in text
    # labels that are data need no order
    text = flat(lambda orders: others(orders.set_index("day")), orders)
    assert "ROW_NUMBER" not in text


def test_the_number_of_rows(orders):
    text = flat(lambda orders: orders[orders["id"] * 2 > len(orders)], orders)
    assert "(SELECT COUNT(*) AS value FROM orders" in text.replace("( ", "(")


def test_several_results(orders):
    def both(orders):
        return orders["price"].sum(), orders[["id"]]

    total, ids = to_query(both, orders)
    assert total == to_query(lambda orders: both(orders)[0], orders)
    assert ids == to_query(lambda orders: both(orders)[1], orders)
    named = to_query(lambda t: {"total": both(t)[0], "ids": both(t)[1]}, orders)
    assert named == {
        "total": total.replace("orders", "t"),
        "ids": ids.replace("orders", "t"),
    }


def test_windows_of_windows(orders):
    # SQL has none: the inner one is a column of a step before
    ldf = orders.lazy().sort("id")
    query = ldf.filter(col("price").shift(1).cum_sum() > 3)
    text = " ".join(query.to_query({"orders": orders}).split())
    assert "SUM(step.inner_0) OVER" in text and "LAG(orders.price" in text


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
        (lambda orders: [1] * len(orders), "index", "len(orders)"),
        (lambda orders: [r + 1 for r in orders["id"]], "Series", 'orders["id"]'),
        (lambda orders: orders["id"].to_numpy(), "needed", "to_numpy"),
        (lambda orders: orders["price"].unique()[0], "getitem", "unique()[0]"),
        (
            lambda orders: orders.pivot_table("id", "city", "customer"),
            "column_values=",
            "pivot",
        ),
        (lambda orders: pd.cut(orders["price"], 3), "the edges", "pd.cut"),
        (lambda orders: pd.qcut(orders["price"], 3), "the names", "pd.qcut"),
        (lambda orders: orders["city"].str.split(), "at blanks", "str.split"),
        (
            lambda orders: orders["city"].str.extract("(a)|(b)")[0],
            "choices",
            "str.extract",
        ),
        (
            lambda orders: orders["city"].astype("category").value_counts(),
            "the categories",
            "value_counts",
        ),
        (
            lambda orders: orders["city"].astype("category").cat.codes,
            "the categories",
            "cat.codes",
        ),
        (
            lambda orders: orders[["price"]].corr().iloc[0],
            "iloc",
            "corr",
        ),
        (
            lambda orders: pd.merge_asof(
                orders, orders, on="day", tolerance=pd.Timedelta("1D")
            ),
            "tolerance",
            "tolerance",
        ),
        (lambda orders: np.sin(orders["price"]), "numpy.sin", "np.sin"),
        (lambda orders: np.log(orders["city"]), "not numbers", "np.log"),
        (lambda orders: orders["day"].dt.to_period("W"), "freq 'W'", "to_period"),
        (
            lambda orders: orders.resample("3D", on="day")["price"].sum(),
            "bins of time by 3D",
            "resample",
        ),
        (
            lambda orders: orders.set_index("day")["price"].rolling("2D").std(),
            "std of windows by time",
            "rolling",
        ),
        (
            lambda orders: orders["price"].interpolate("nearest"),
            "arguments",
            "interpolate",
        ),
        (lambda orders: orders.index + 1, "``add`` of row labels", "orders.index"),
        (
            lambda orders: orders.set_index("city").drop(orders["id"]),
            "labels of type",
            "drop",
        ),
        (
            lambda orders: orders.assign(
                x=orders.set_index("city")["price"].drop(["Oslo"])
            ),
            "not captured",
            "drop",
        ),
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
    with pytest.raises(SQLWriteError, match="returns a int"):
        to_query(lambda t: 1, orders)
    with pytest.raises(SQLWriteError, match="that the code makes itself"):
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


@pytest.mark.parametrize(
    "code",
    [
        lambda orders: orders.assign(x=np.arange(1, 4) / len(orders)),
        lambda orders: orders.assign(x=len(orders) - np.arange(3)),
        lambda orders: orders.assign(x=np.arange(1, 4) * orders["price"].sum()),
    ],
)
def test_arrays_beside_totals(orders, code):
    # (a value for each row, which the text would take for one of all)
    with pytest.raises(SQLWriteError):
        to_query(code, orders)
