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
    when,
)
from pandas.lazy.optimize import (
    Optimizer,
    early_groups,
)
from pandas.lazy.plan import (
    Aggregate,
    Concat,
    Join,
)

DAYS = ["Sun", "Mon", "Tue"]


@pytest.fixture(autouse=True)
def few_rows(monkeypatch):
    monkeypatch.setattr(early_groups, "_EARLY_MIN_ROWS", 0)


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
    _check(_pivot(rows, ["week"], {"s": sums["s"][:1]}), n_groupbys=1)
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
