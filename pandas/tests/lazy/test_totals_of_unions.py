"""Aggregates of a union (optimize/totals_of_unions.py)."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    concat,
    lit,
)
from pandas.lazy.optimize import totals_of_unions

pytest.importorskip("pyarrow")


@pytest.fixture(autouse=True)
def low_gates(monkeypatch):
    monkeypatch.setattr(totals_of_unions, "_UNION_MIN_ROWS", 0)


def _sales(seed, n=120, storage="numpy"):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "price": rng.integers(0, 80, n) / 4,
            "count": rng.integers(-5, 90, n),
            "shop": rng.choice(["a", "b"], n),
        }
    )
    frame.loc[rng.random(n) < 0.1, "price"] = np.nan
    if storage != "numpy":
        frame = frame.convert_dtypes(dtype_backend=storage)
    return frame


def _check(query, apart=True):
    fresh = type(query)(query._plan, query._schema)
    expected = fresh.collect(optimize=False, use_physical_planner=False)
    tm.assert_frame_equal(query.collect(), expected)
    plan = query.explain()
    assert ("part " in plan) == apart
    return plan


SUMS = [
    col("price").sum().alias("total"),
    col("price").count().alias("rows"),
    col("price").mean().alias("mean"),
    col("count").sum().alias("counted"),
    col("count").mean().alias("of_counted"),
    col("shop").count().alias("shops"),
]


@pytest.mark.parametrize("storage", ["numpy", "numpy_nullable", "pyarrow"])
@pytest.mark.parametrize("which", [slice(None), *range(len(SUMS))])
def test_each_input_by_itself(storage, which):
    parts = [_sales(i, storage=storage).lazy() for i in range(3)]
    sums = SUMS[which] if isinstance(which, slice) else [SUMS[which]]
    # (the floats of a masked column may hold NaN beside missing ones)
    apart = storage != "numpy_nullable" or which in (1, 3, 4, 5)
    plan = _check(concat(parts).agg(*sums), apart)
    assert plan.count("Aggregate(") == (4 if apart else 1)


@pytest.mark.parametrize("storage", ["numpy", "pyarrow"])
def test_no_rows_and_no_values(storage):
    first, second = _sales(0, storage=storage), _sales(1, storage=storage)
    for f in (
        first.iloc[:0],
        first.assign(price=first["price"].mask(first["count"] > -9)),
    ):
        _check(concat([f.lazy(), second.lazy()]).agg(*SUMS))
        _check(concat([f.lazy(), f.lazy()]).agg(*SUMS))


@pytest.mark.filterwarnings("ignore:invalid value:RuntimeWarning")
@pytest.mark.parametrize("storage", ["numpy", "pyarrow"])
@pytest.mark.parametrize("rows", [(0, 1), (0, 200)])
def test_infinities(storage, rows):
    # both in one input, or one in each
    frame = pd.concat([_sales(0), _sales(1)], ignore_index=True)
    frame.loc[list(rows), "price"] = [np.inf, -np.inf]
    if storage != "numpy":
        frame = frame.convert_dtypes(dtype_backend=storage)
    query = concat([frame.iloc[:120].lazy(), frame.iloc[120:].lazy()])
    _check(query.agg(*SUMS))


def test_computed_values_of_nested_unions():
    a, b, c = (_sales(i).lazy() for i in range(3))
    inner = concat([a, b]).select("shop", (col("price") + 1).alias("price"), "count")
    query = concat([inner, c.filter(col("count") > 4)])
    value = (col("price") * col("count")).alias("value")
    query = query.filter(col("shop") == "a").select(value)
    plan = _check(query.agg(col("value").mean().alias("mean")))
    assert plan.count("Aggregate(") == 4


def test_a_running_sum_of_a_nested_union_stays_above_it():
    a, b, c = (_sales(i).lazy() for i in range(3))
    inner = concat([a, b]).select(col("count").cum_sum().alias("count"))
    query = concat([inner, c.select("count")]).agg(col("count").sum().alias("s"))
    plan = _check(query)
    assert plan.count("Aggregate(") == 3


def test_text_of_a_nested_union_of_two_types():
    ints = _sales(0).assign(price=3).lazy()
    inner = concat([ints, _sales(1).lazy()]).select(
        col("price").fill_null(0).cast("str").alias("text")
    )
    texts = concat([inner, pd.DataFrame({"text": ["3", "3.0"]}).lazy()])
    _check(texts.group_by("text").agg(col("text").count().alias("n")), False)


def _distincts(query):
    fresh = type(query)(query._plan, query._schema)
    expected = fresh.collect(optimize=False, use_physical_planner=False)
    tm.assert_frame_equal(query.collect(), expected)
    return query.explain().count("Distinct(")


@pytest.mark.parametrize("storage", ["numpy", "pyarrow"])
def test_distinct_rows_of_unions_once(storage):
    a, b, c, d = (_sales(i, storage=storage).lazy() for i in (0, 1, 0, 2))
    ab = concat([a, b]).distinct()
    abc = concat([ab, c]).distinct()
    assert _distincts(abc) == 1
    assert _distincts(concat([d, abc]).distinct()) == 1
    renamed = abc.select("shop", (col("count") + 1).alias("price"), col("count"))
    assert _distincts(concat([renamed, d.select(*renamed.columns)]).distinct()) == 1


def test_distinct_rows_of_inputs_first():
    a, b, c = (_sales(i, 400).lazy() for i in range(3))
    # few rows are left of the first two
    few = concat([a.select("shop"), b.select("shop")]).distinct()
    assert _distincts(concat([few, c.select("shop")]).distinct()) == 2
    # not the same rows
    some = concat([concat([a, b]).distinct("count"), c]).distinct()
    assert _distincts(some) == 2
    numbered = concat([a, b]).distinct()
    numbered = numbered.with_columns(col("count").cum_sum().alias("count"))
    assert _distincts(concat([numbered, c]).distinct()) == 2


def test_integers_too_large_for_a_sum():
    # (a sum of integers wraps, a mean does not)
    large = pd.DataFrame({"count": [2**62, 2**62, 2**62 - 1]})
    query = concat([large.lazy(), large.lazy()])
    _check(query.agg(col("count").mean().alias("m"), col("count").sum().alias("s")))


@pytest.mark.parametrize("dtype", ["Int64", "int64[pyarrow]"])
def test_integers_that_arrow_casts_to_no_float(dtype):
    parts = [pd.DataFrame({"n": pd.array([2**60, k], dtype=dtype)}) for k in (1, 4)]
    query = concat([part.lazy() for part in parts]).agg(col("n").mean().alias("m"))
    _check(query)


@pytest.mark.parametrize(
    "aggregate",
    [
        col("price").min(),
        col("shop").n_unique(),
        col("price").std(),
        col("price").first(),
        col("price").quantile(0.3),
    ],
)
def test_aggregates_that_stay(aggregate):
    query = concat([_sales(0).lazy(), _sales(1).lazy()])
    _check(query.agg(aggregate.alias("x"), col("price").sum().alias("s")), False)


def test_a_union_with_two_readers_is_made_once():
    both = concat([_sales(0).lazy(), _sales(1).lazy()])
    mean = both.agg(col("price").mean().alias("mean"))
    query = both.join(mean, how="cross").filter(col("price") > col("mean"))
    _check(query, False)


def test_other_shapes_stay():
    both = concat([_sales(0).lazy(), _sales(1).lazy()])
    _check(
        both.select((col("price").cum_sum()).alias("c")).agg(col("c").sum().alias("s")),
        False,
    )
    _check(
        both.select(lit(2).alias("two"), "price").agg(col("two").sum().alias("s")),
        False,
    )
    _check(_sales(0).lazy().agg(*SUMS), False)


@pytest.mark.parametrize("storage", ["numpy", "pyarrow"])
@pytest.mark.parametrize("threads", [1, 4])
def test_few_groups(storage, threads):
    first, second, third = (_sales(i, 300, storage) for i in range(3))
    first.loc[::7, "shop"] = None
    second["shop"] = second["shop"].replace("a", "c")
    third.loc[third["shop"] == "a", "price"] = None  # (a group without values)
    parts = [
        frame.lazy().with_columns(lit(name).alias("channel"))
        for name, frame in zip("xyz", (first, second, third), strict=True)
    ]
    with pd.option_context("compute.lazy.threads", threads):
        for keys in (["shop"], ["shop", "channel"], ["channel"]):
            plan = _check(concat(parts).group_by(*keys).agg(*SUMS))
            assert plan.count("Aggregate(") == 4
        flags = concat(parts).with_columns(
            col("shop").fill_null("").alias("key"), col("shop").is_null().alias("none")
        )
        _check(flags.group_by("none", "channel", "key").agg(*SUMS))


def test_many_groups_stay():
    parts = [_sales(i).lazy() for i in range(3)]
    _check(concat(parts).group_by("count").agg(*SUMS), False)


@pytest.mark.parametrize("computed", ["key", "value"])
def test_computed_of_different_types_stay(computed):
    # the text of 3 is not that of 3.0
    ints = _sales(0).assign(price=3)
    both = concat([ints.lazy(), _sales(1).assign(price=3.0).lazy()])
    text = col("price").cast("str").alias("text")
    if computed == "key":
        query = (
            both.with_columns(text).group_by("text").agg(col("count").sum().alias("s"))
        )
    else:
        query = both.select(text).agg(col("text").count().alias("n"))
    _check(query, False)


def test_inputs_of_different_types():
    ints = _sales(0).assign(price=3)
    query = concat([ints.lazy(), _sales(1).lazy()])
    _check(query.agg(*SUMS))


def test_few_rows_stay(monkeypatch):
    monkeypatch.setattr(totals_of_unions, "_UNION_MIN_ROWS", 1000)
    query = concat([_sales(0).lazy(), _sales(1).lazy()])
    _check(query.agg(*SUMS), False)
