"""
Aggregates with conditions whose rows are grouped once before, below joins where these
keep them (pandas/lazy/optimize/early_groups.py).
"""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    concat,
    scan,
    when,
)
from pandas.lazy.optimize import (
    Optimizer,
    early_groups,
)
from pandas.lazy.optimize.repeats import share_of_different
from pandas.lazy.plan import (
    Aggregate,
    Concat,
    Distinct,
    Join,
)

DAYS = ["Sun", "Mon", "Tue"]


@pytest.fixture(autouse=True)
def few_rows(monkeypatch):
    monkeypatch.setattr(early_groups, "_EARLY_MIN_ROWS", 0)
    monkeypatch.setattr(early_groups, "_KEYS_MIN_ROWS", 0)
    monkeypatch.setattr(early_groups, "_DISTINCT_MIN_ROWS", 0)


@pytest.fixture(params=["numpy", "pyarrow"])
def stored(request):
    if request.param == "numpy":
        return lambda frame: frame
    return lambda frame: frame.convert_dtypes(dtype_backend="pyarrow")


@pytest.fixture
def sales(stored):
    rng = np.random.default_rng(0)
    n = 5_000
    date, store = rng.integers(0, 30, n).astype(float), rng.integers(0, 4, n) * 1.0
    price = rng.normal(10, 3, n).round(2)
    for values in (date, store, price):
        values[rng.random(n) < 0.05] = np.nan
    sold = rng.integers(1, 9, n)
    return stored(
        pd.DataFrame({"date": date, "store": store, "price": price, "n": sold})
    )


@pytest.fixture
def dates(stored):
    day = np.array(DAYS)[np.arange(28) % 3]
    return stored(
        pd.DataFrame({"d_date": range(28), "week": np.arange(28) // 7, "day": day})
    )


def _by_day(function, values, otherwise=None):
    return [
        getattr(when(col("day") == day).then(values).otherwise(otherwise), function)()
        for day in DAYS
    ]


def _pivot(rows, keys, columns):
    """Each of the computed ``columns`` in a group-by."""
    inputs = {
        f"{name}_{i}": e for name, es in columns.items() for i, e in enumerate(es)
    }
    calls = {}
    for name, expr in inputs.items():
        call = expr._ir
        inputs[name] = type(expr)(call.args[0]).alias(name)
        calls[name] = getattr(col(name), call.function)().alias(name)
    return rows.select(*keys, *inputs.values()).group_by(*keys).agg(*calls.values())


def _nodes(query, kind):
    found, stack, seen = [], [Optimizer().optimize(query._plan)], set()
    while stack:
        node = stack.pop()
        if id(node) not in seen:
            seen.add(id(node))
            stack.extend(node.children())
            found += [node] * isinstance(node, kind)
    return found


def _check(query, n_groupbys=2):
    assert len(_nodes(query, Aggregate)) == n_groupbys
    expected = query.collect(optimize=False, use_physical_planner=False)
    tm.assert_frame_equal(query.collect(), expected)
    return expected


def test_below_a_join(sales, dates):
    # each date has its place, and most rows find one: they are grouped first
    rows = sales.lazy().join(dates.lazy(), left_on="date", right_on="d_date")
    columns = {
        "sum": _by_day("sum", col("price")),
        "count": _by_day("count", col("price")),
        "min": _by_day("min", col("price") * col("n")),
        "max": _by_day("max", col("n")),
        "times": _by_day("sum", col("price") * 2, otherwise=1),
        "rows": _by_day("sum", 1, otherwise=0),
        "present": _by_day("count", 1),
    }
    query = _pivot(rows, ["week", "store"], columns)
    expected = _check(query)
    assert len(expected) == 16
    (join,) = _nodes(query, Join)
    assert isinstance(join.left, Aggregate)


def test_right_side_of_a_join(sales, dates):
    rows = dates.lazy().join(sales.lazy(), left_on="d_date", right_on="date")
    query = _pivot(rows, ["store", "week"], {"s": _by_day("sum", col("price"))})
    _check(query)
    (join,) = _nodes(query, Join)
    assert Aggregate in (type(join.left), type(join.right))


def test_above_a_join_that_keeps_few_rows(sales, dates):
    some = dates.lazy().filter(col("week") == 2)
    rows = sales.lazy().join(some, left_on="date", right_on="d_date")
    query = _pivot(rows, ["store"], {"s": _by_day("sum", col("price"))})
    _check(query)
    (join,) = _nodes(query, Join)
    assert not isinstance(join.left, Aggregate)


def test_rows_that_a_join_repeats(sales, dates):
    twice = pd.concat([dates, dates], ignore_index=True)
    rows = sales.lazy().join(twice.lazy(), left_on="date", right_on="d_date")
    columns = {
        "s": _by_day("sum", col("price")),
        "c": _by_day("count", col("price")),
    }
    _check(_pivot(rows, ["week"], columns))


def test_union(sales, dates):
    both = concat([sales.lazy(), sales.lazy().filter(col("n") > 2)])
    rows = both.join(dates.lazy(), left_on="date", right_on="d_date")
    query = _pivot(rows, ["week"], {"s": _by_day("sum", col("price"))})
    _check(query, n_groupbys=3)
    (union,) = _nodes(query, Concat)
    assert all(isinstance(node, Aggregate) for node in union.inputs)


def test_keys_computed_of_missing_values(sales, dates):
    # as SQL groups by a column with missing values
    keys = [col("store").fill_null(0).alias("k"), col("store").is_null().alias("no")]
    rows = sales.lazy().join(dates.lazy(), left_on="date", right_on="d_date")
    rows = rows.select("week", "day", "price", *keys)
    query = _pivot(rows, ["week", "k", "no"], {"s": _by_day("sum", col("price"))})
    assert len(_check(query)) == 20


def test_condition_on_a_column_with_missing_values(sales):
    # a group-by would leave out the rows that miss it, which are in no case
    cases = [(col("store") == 1), col("store").is_null()]
    inputs = {
        f"s{i}": when(c).then(col("price")).otherwise(1) for i, c in enumerate(cases)
    }
    query = (
        sales.lazy()
        .select("n", *(e.alias(name) for name, e in inputs.items()))
        .group_by("n")
        .agg(*(col(name).sum().alias(name) for name in inputs))
    )
    _check(query, n_groupbys=1)


def test_both_infinities(stored):
    # their sum is NaN, which is no missing value of the second group-by
    price = [np.inf, -np.inf, np.inf, 1.0, 2.0, np.nan]
    day = ["Sun", "Sun", "Mon", "Mon", "Tue", "Tue"]
    frame = pd.DataFrame({"day": day, "price": price, "k": 1})
    frame = stored(pd.concat([frame] * 50, ignore_index=True))
    query = _pivot(frame.lazy(), ["k"], {"s": _by_day("sum", col("price"))})
    assert len(_nodes(query, Aggregate)) == 2
    result = query.collect()
    assert pd.isna(result["s_0"][0])
    assert result["s_1"][0] == np.inf
    assert result["s_2"][0] == 100


def test_rows_as_they_are(sales, dates, monkeypatch):
    rows = sales.lazy().join(dates.lazy(), left_on="date", right_on="d_date")
    sums = {"s": _by_day("sum", col("price"))}
    # one condition, many groups, an aggregate that does not follow from others
    _check(_pivot(rows, ["store"], {"s": sums["s"][:1]}), n_groupbys=1)
    _check(_pivot(rows, ["price"], sums), n_groupbys=1)
    medians = {"m": _by_day("median", col("price"))}
    _check(_pivot(rows, ["week"], {**sums, **medians}), n_groupbys=1)
    monkeypatch.setattr(early_groups, "_EARLY_MIN_ROWS", 10**6)
    _check(_pivot(rows, ["week"], sums), n_groupbys=1)


def test_name_that_lost_its_suffix(stored):
    # "x" of the left side is not read after the first group-by
    left = stored(pd.DataFrame({"k": [1, 2] * 100, "x": range(200), "v": 1.5}))
    right = stored(pd.DataFrame({"j": [1, 2], "x": [5, 6]}))
    rows = left.lazy().join(right.lazy(), left_on="k", right_on="j")
    inputs = [when(col("x_y") == x).then(col("v")).otherwise(0) for x in (5, 6)]
    query = (
        rows.select("k", *(e.alias(f"s{i}") for i, e in enumerate(inputs)))
        .group_by("k")
        .agg(*(col(name).sum().alias(name) for name in ("s0", "s1")))
    )
    expected = query.collect(optimize=False, use_physical_planner=False)
    tm.assert_frame_equal(query.collect(), expected)


def test_column_that_is_read_twice_in_each_projection():
    # Its expression over the first of them has 2 ** 60 nodes
    frame = pd.DataFrame({"x": [1.0]}).lazy()
    for _ in range(60):
        frame = frame.select((col("x") + col("x")).alias("x"))
    assert early_groups._computed_below(frame._plan) is None


def test_no_row_and_no_value(sales):
    # (there is no group-by without an aggregate)
    inputs = [when(col("n") == n).then(1).otherwise(None).min() for n in (1, 2)]
    query = (
        sales.head(1)
        .lazy()
        .filter(col("n") < 0)
        .group_by("date", "store")
        .agg(*(e.alias(f"a{i}") for i, e in enumerate(inputs)))
    )
    assert query.collect().shape == (0, 4)
    assert len(_nodes(query, Aggregate)) == 1


# ---------------------------------------------------------------------------
# Keys that are texts of a joined table
# ---------------------------------------------------------------------------


@pytest.fixture
def customers(stored):
    name = np.array(["Ann", "Bob", None, "Cy", ""], dtype=object)[np.arange(200) % 5]
    return stored(pd.DataFrame({"c_number": range(200), "name": name}))


@pytest.fixture
def orders(stored):
    # the rows of a customer come together
    rng = np.random.default_rng(1)
    number = np.repeat(rng.permutation(220), 25).astype(float)
    number[100:130] = np.nan
    price = rng.normal(10, 3, len(number)).round(2)
    price[::11] = np.nan
    return stored(pd.DataFrame({"number": number, "price": price, "n": 1}))


def _named(orders, customers):
    rows = orders.lazy().join(customers.lazy(), left_on="number", right_on="c_number")
    flag = col("name").is_null().alias("no")
    return rows.select(
        "number", "price", "n", col("name").fill_null("").alias("k"), flag
    )


def test_sums_by_texts_of_a_joined_table(orders, customers):
    query = (
        _named(orders, customers)
        .group_by("k", "no")
        .agg(
            col("price").sum().alias("s"),
            col("price").count().alias("c"),
            col("price").min().alias("least"),
            col("n").max().alias("most"),
        )
    )
    assert len(_check(query)) == 5
    (join,) = _nodes(query, Join)
    assert isinstance(join.left, Aggregate)


@pytest.mark.parametrize("key", ["town", "c_number"])
def test_sums_by_numbers_of_a_joined_table(orders, customers, key, monkeypatch):
    # (TPC-DS q23)
    town = pd.Series(np.arange(200) % 7, dtype=customers["c_number"].dtype)
    customers = customers.assign(town=town)
    rows = orders.lazy().join(customers.lazy(), left_on="number", right_on="c_number")
    query = rows.group_by(key).agg(
        col("price").sum().alias("s"), col("n").count().alias("c")
    )
    assert len(_check(query)) == (7 if key == "town" else 199)
    (join,) = _nodes(query, Join)
    assert isinstance(join.left, Aggregate)
    # not where they may have few rows each, for looking them up takes little time
    monkeypatch.setattr(early_groups, "_ROWS_PER_GROUP", 50)
    monkeypatch.setattr(early_groups, "_ROWS_PER_NUMBER", 50)
    _check(rows.group_by(key).agg(col("price").sum().alias("s")), n_groupbys=1)
    monkeypatch.setattr(early_groups, "_ROWS_PER_NUMBER", 8)
    monkeypatch.setattr(early_groups, "_MOST_FOR_NUMBERS", 100)
    _check(rows.group_by(key).agg(col("price").sum().alias("s")), n_groupbys=1)


@pytest.mark.parametrize("key", ["number", "both"])
def test_sums_by_several_numbers_of_a_file(
    orders, customers, key, tmp_path, monkeypatch
):
    # batches with a few rows of each group are not worth it
    monkeypatch.setattr(early_groups, "_MOST_IN_BATCHES", 100)
    monkeypatch.setattr(early_groups, "_ROWS_PER_GROUP", 1)
    if orders["number"].dtype == float:
        orders["number"] = orders["number"].astype("Int64")
    orders.assign(day=1).to_parquet(tmp_path / "orders.parquet")
    rows = scan(tmp_path / "orders.parquet").join(
        customers.lazy(), left_on="number", right_on="c_number"
    )
    by = ["c_number"] if key == "number" else ["c_number", "day"]
    query = rows.group_by(*by).agg(col("price").sum().alias("s"))
    _check(query, n_groupbys=2 if key == "number" else 1)


@pytest.mark.parametrize("key", ["name", "town"])
def test_means_by_columns_of_a_joined_table(orders, customers, key):
    town = pd.Series(np.arange(200) % 7, dtype=customers["c_number"].dtype)
    # (one town without a price)
    in_town = orders["number"].isin(range(3, 200, 7))
    prices = orders["price"].mask(in_town) if key == "town" else orders["price"]
    large = orders.assign(price=prices)
    rows = large.lazy().join(
        customers.assign(town=town).lazy(), left_on="number", right_on="c_number"
    )
    query = rows.group_by(key).agg(
        col("price").mean().alias("mean"),
        col("n").max().alias("most"),
        col("price").sum().alias("sum"),
        col("n").mean().alias("ones"),
        col("price").mean().alias("again"),
    )
    expected = _check(query)
    assert list(expected.columns[1:3]) == ["mean", "most"]
    assert (expected["ones"] == 1).all()


@pytest.mark.parametrize("dtype", ["int64", "Int64", "int64[pyarrow]", "int32"])
def test_mean_of_integers_whose_sum_does_not_fit(orders, customers, dtype):
    most = 2**30 if dtype == "int32" else 2**62
    large = orders.assign(big=pd.array([most] * len(orders), dtype=dtype))
    rows = large.lazy().join(customers.lazy(), left_on="number", right_on="c_number")
    query = rows.group_by("name").agg(col("big").mean().alias("m"))
    assert (_check(query)["m"] == most).all()


def test_means_with_conditions(sales, dates):
    rows = sales.lazy().join(dates.lazy(), left_on="date", right_on="d_date")
    _check(_pivot(rows, ["week"], {"m": _by_day("mean", col("price"))}))


def test_mean_of_infinities(orders, customers):
    orders.loc[0, "price"], orders.loc[1, "price"] = np.inf, -np.inf
    query = _named(orders, customers).group_by("k").agg(col("price").mean().alias("m"))
    _check(query)


def test_number_after_another_join(orders, customers):
    # a chain of joins looks more numbers up in little time
    days = pd.DataFrame({"day": range(20), "week": np.arange(20) // 7})
    orders = orders.assign(on=np.arange(len(orders)) % 25)
    rows = (
        orders.lazy()
        .join(days.lazy().filter(col("week") > 0), left_on="on", right_on="day")
        .join(customers.lazy(), left_on="number", right_on="c_number")
    )
    _check(rows.group_by("c_number").agg(col("price").sum().alias("s")), n_groupbys=1)
    _check(rows.group_by("name").agg(col("price").sum().alias("s")))


def test_number_of_the_large_table(orders, customers):
    rows = orders.lazy().join(customers.lazy(), left_on="number", right_on="c_number")
    _check(rows.group_by("number").agg(col("price").sum().alias("s")), n_groupbys=1)


def test_distinct_texts_of_a_joined_table(orders, customers):
    query = _named(orders, customers).select("k", "n", "no").distinct()
    assert len(_nodes(query, Distinct)) == 2
    expected = query.collect(optimize=False, use_physical_planner=False)
    assert len(expected) == 5
    tm.assert_frame_equal(query.collect(), expected)


@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("values", ["several", "one each", "few"])
def test_distinct_days_of_a_joined_table(orders, customers, flip, values):
    # (TPC-DS q38) told apart by the number of the day, not by the date
    days = pd.DataFrame({"day": range(20), "of": pd.date_range("2024", periods=20)})
    days["of"] = days["of"].dt.date
    if values == "several":
        days = pd.concat([days, days.iloc[3:9]], ignore_index=True)
    elif values == "few":
        days["of"] = days["of"].iloc[0]
    orders["on"] = np.arange(len(orders)) // 40 % 25
    sold, few = orders.lazy(), days.lazy().filter(col("day") > 2)
    if flip:
        sold = few.join(sold, left_on="day", right_on="on")
    else:
        sold = sold.join(few, left_on="on", right_on="day")
    query = (
        sold.join(customers.lazy(), left_on="number", right_on="c_number")
        .select("of", "name")
        .distinct()
    )
    dates = ["of" in node.resolve_schema().names for node in _nodes(query, Distinct)]
    assert sorted(dates) == [values == "few", True]
    expected = query.collect(optimize=False, use_physical_planner=False)
    assert len(expected)
    tm.assert_frame_equal(query.collect(), expected)


def test_customer_without_a_number(orders, customers):
    # rows without a number match it, and a group-by would leave them out
    customers.loc[7, "c_number"] = None
    named = _named(orders, customers)
    _check(named.group_by("k").agg(col("price").sum().alias("s")), n_groupbys=1)
    query = named.select("k", "no").distinct()
    expected = query.collect(optimize=False, use_physical_planner=False)
    tm.assert_frame_equal(query.collect(), expected)


def test_customers_with_several_rows(orders, customers):
    twice = pd.concat([customers, customers.iloc[::3]], ignore_index=True)
    named = _named(orders, twice)
    _check(named.group_by("k").agg(col("price").sum().alias("s")))
    query = named.select("k", "no").distinct()
    expected = query.collect(optimize=False, use_physical_planner=False)
    tm.assert_frame_equal(query.collect(), expected)


def test_texts_with_few_rows_each(orders, customers, monkeypatch):
    sums = [col("price").sum().alias("s")]
    # each row has a customer of its own
    alone = orders.iloc[np.random.default_rng(0).permutation(len(orders))[:150]]
    _check(_named(alone, customers).group_by("k").agg(*sums), n_groupbys=1)
    # a text of the large table itself is there anyway
    large = orders.assign(kind=pd.array(["a", "b"] * (len(orders) // 2), dtype="str"))
    rows = large.lazy().join(customers.lazy(), left_on="number", right_on="c_number")
    _check(rows.group_by("kind").agg(*sums), n_groupbys=1)
    monkeypatch.setattr(early_groups, "_KEYS_MIN_ROWS", 10**6)
    _check(_named(orders, customers).group_by("k").agg(*sums), n_groupbys=1)


def test_table_that_may_drop_most_rows(orders, customers):
    # how many a filter leaves is a guess
    named = orders.lazy().join(
        customers.lazy().filter(col("c_number") > 5),
        left_on="number",
        right_on="c_number",
    )
    _check(named.group_by("name").agg(col("price").sum().alias("s")), n_groupbys=1)


@pytest.mark.parametrize("from_file", [False, True])
def test_share_of_different_rows(orders, customers, from_file, tmp_path):
    rows = orders.lazy()
    if from_file:
        orders.to_parquet(tmp_path / "orders.parquet")
        rows = scan(tmp_path / "orders.parquet")
    share = share_of_different(rows._plan, ["number", "n"])
    assert 0.03 < share < 0.07
    assert share_of_different(rows._plan, ["price"]) > 0.4
    assert share_of_different(rows._plan, []) == 1.0
    # through a join, by its keys
    joined = rows.join(customers.lazy(), left_on="number", right_on="c_number")
    joined = joined.filter(col("n") == 1).select(col("name").alias("x"), "n")
    assert share_of_different(joined._plan, ["x", "n"]) == share
    assert share_of_different(orders.head(0).lazy()._plan, ["n"]) == 1.0
