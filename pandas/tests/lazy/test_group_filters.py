"""Conditions that move: on group keys below the group-by (``GroupFilters``), on join
keys to the other side of the join (``EqualKeys``). The result is that of the plain
plan."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    concat,
    lit,
)
from pandas.lazy.optimize.base import Optimizer
from pandas.lazy.optimize.key_sets import never_missing
from pandas.lazy.plan import (
    Aggregate,
    Filter,
    Join,
)


@pytest.fixture(params=["numpy", "arrow"])
def tables(request):
    rng = np.random.default_rng(1)
    n = 2_000
    left = pd.DataFrame(
        {
            "k": np.where(rng.random(n) < 0.1, np.nan, rng.integers(0, 200, n)),
            "t": pd.Series(rng.choice(["a", "b", "c", None], n), dtype="str"),
            "v": rng.integers(0, 99, n),
        }
    )
    right = left.sample(frac=0.5, random_state=0, ignore_index=True)
    right = right.rename(columns={"v": "w"})
    if request.param == "arrow":
        left, right = (f.convert_dtypes(dtype_backend="pyarrow") for f in (left, right))
    return left.lazy(), right.lazy()


def _nodes(plan, kind):
    found, stack, seen = [], [plan], set()
    while stack:
        node = stack.pop()
        if id(node) not in seen:
            seen.add(id(node))
            found += [node] if isinstance(node, kind) else []
            stack.extend(node.children())
    return found


def _check(query):
    """The optimized plan of ``query``, which gives the rows of the plain one."""
    expected = query.collect(optimize=False, use_physical_planner=False)
    assert len(expected)
    for result in (query.collect(), query.collect(use_physical_planner=False)):
        by = list(expected.columns)
        tm.assert_frame_equal(
            result.sort_values(by, ignore_index=True),
            expected.sort_values(by, ignore_index=True),
        )
    return Optimizer().optimize(query._plan)


def _grouped(table, value="v"):
    return table.group_by("k", "t").agg(col(value).sum().alias("s_" + value))


def test_below_the_group_by(tables):
    query = _grouped(tables[0]).filter((col("k") == 3) & (col("s_v") > 5))
    (above,) = _nodes(_check(query), Aggregate)
    assert "'k'" in repr(above.input.predicate)
    assert "s_v" not in repr(above.input.predicate)


def test_computed_and_renamed_key(tables):
    query = (
        tables[0]
        .select((col("k") + 1).alias("t"), col("t").alias("k"), "v")
        .group_by("t", "k")
        .agg(col("v").sum().alias("s"))
        .filter((col("t") > 15) & (col("k") == "a"))
    )
    (above,) = _nodes(_check(query), Aggregate)
    assert _nodes(above.input, Filter)


def test_group_by_read_by_two_filters(tables):
    grouped = _grouped(tables[0])
    one = grouped.filter((col("k") == 3) & (col("t") == "a"))
    other = grouped.filter((col("k") == 4) & (col("t") == "b"))
    query = one.join(other, how="cross", suffix=("", "_o"))
    # one group-by, of the rows that any of the two reads
    (above,) = _nodes(_check(query), Aggregate)
    assert isinstance(above.input, Filter)


def test_group_by_read_without_a_filter(tables):
    grouped = _grouped(tables[0])
    query = concat([grouped.filter(col("k") == 3), grouped])
    (above,) = _nodes(_check(query), Aggregate)
    assert not isinstance(above.input, Filter)


def test_condition_on_a_missing_key(tables):
    grouped = _grouped(tables[0]).filter(col("k").is_null())
    assert len(grouped.collect()) == 0


@pytest.mark.parametrize("how", ["inner", "left", "right", "outer", "semi", "anti"])
@pytest.mark.parametrize("side", ["left", "right"])
def test_other_side_of_a_join(tables, how, side):
    a, b = _grouped(tables[0]), _grouped(tables[1], "w")
    if side == "left":
        a = a.filter(col("k") <= 30)
    else:
        b = b.filter(col("k") <= 30)
    optimized = _check(a.join(b, on=["k", "t"], how=how))
    # the side that the condition was not written for
    limited = {
        "left": how in ("inner", "left", "semi", "anti"),
        "right": how in ("inner", "right", "semi"),
    }[side]
    both = [node for node in _nodes(optimized, Aggregate) if _nodes(node.input, Filter)]
    assert len(both) == 1 + limited


def test_missing_keys_match_each_other(tables):
    a, b = (t.filter(col("t") == "a") for t in tables)
    # true for a missing key: not repeated on the other side
    a = a.filter(col("k").is_null() | (col("k") == 2))
    _check(a.join(b, on="k"))


def test_condition_after_a_rename(tables):
    # a filter on a computed column read the column that got the old name
    query = (
        tables[0]
        .select((col("v") + 1).alias("c"), col("k").alias("v"))
        .filter(col("c") > 50)
    )
    _check(query)


def test_union_of_joins_with_a_suffix():
    # each input kept another set of columns when one no longer needed the suffix
    f = pd.DataFrame({"a": [1, 2, 3], "c": [0, 1, 2], "x": [1.0, None, 3.0]})
    joined = f.lazy().join(f.lazy().filter(col("x").is_null()), on="c", how="left")
    both = concat([joined.filter(col("a_x") > 1), joined.filter(col("c") >= 1)])
    query = f.lazy().join(both.select(col("c")), on="c", how="semi")
    _check(query)


@pytest.mark.parametrize("how", ["left", "inner"])
def test_filter_that_keeps_nothing(tables, how):
    a, b = tables
    nothing = b.filter((col("k") > 5) & lit(False))
    query = a.join(nothing, on=["k", "t"], how=how).select("k", "v", "w")
    expected = query.collect(optimize=False, use_physical_planner=False)
    assert len(query.collect()) == len(expected) == (2_000 if how == "left" else 0)


def test_nested_union_without_rows(tables):
    # (TPC-DS q4: the sales of a union of three shops, by shop and year)
    totals = [
        table.group_by("t", "k")
        .agg(col(x).sum().alias("total"))
        .with_columns(lit(i).alias("shop"))
        for i, (table, x) in enumerate([(tables[0], "v"), (tables[1], "w")] * 2)
    ]
    union = concat([concat(totals[:2]), concat(totals[2:])])
    query = concat(
        [
            union.filter((col("shop") == shop) & (col("k") == key)).select("t", "total")
            for shop, key in ((0, 3), (3, 5))
        ]
    )
    plan = _check(query)
    # ... of the group-bys only two are left, each of the rows with one key
    aggregates = _nodes(plan, Aggregate)
    assert len(aggregates) == 2
    assert all(_nodes(node, Filter) for node in aggregates)


@pytest.mark.parametrize("tested", ["w", "r", "r2"])
def test_anti_join_on_two_keys(tables, tested):
    a, b = tables
    a = a.filter(col("k").is_not_null() & col("t").is_not_null())
    b = b.select(col("k").alias("r"), col("t").alias("r2"), "w").filter(col("w") > 40)
    query = (
        a.join(b, left_on=["k", "t"], right_on=["r", "r2"], how="left")
        .filter(col(tested).is_null() & (col("v") > 90))
        .select("k", "v")
    )
    assert [j.how for j in _nodes(_check(query), Join)] == ["anti"]


def test_anti_join_in_a_union(tables):
    # one input tests for no match alone, the other reads a right column
    a, b = tables
    a = a.filter(col("k").is_not_null())
    b = b.select(col("k").alias("r"), "w").filter(col("w") > 40)
    joined = a.join(b, left_on="k", right_on="r", how="left")
    none = joined.filter(col("r").is_null())
    query = concat(
        [none.filter(col("v") > 90), joined.filter((col("w") > 95) & (col("v") > 60))]
    ).select("k", "v")
    hows = sorted(j.how for j in _nodes(_check(query), Join))
    assert "anti" in hows and len(hows) == 2


@pytest.mark.parametrize("how", ["left", "anti"])
def test_no_anti_join_for_keys_that_may_be_missing(tables, how):
    # a missing key has a match in a missing key, whose column is null there
    a, b = tables
    b = b.select(col("k").alias("r"), "w")
    query = a.join(b, left_on="k", right_on="r", how="left").filter(col("r").is_null())
    if how == "left":
        query = query.select("k", "v")
        assert [j.how for j in _nodes(_check(query), Join)] == ["left"]
    else:
        joined = a.join(b, left_on="k", right_on="r", how="anti")
        assert len(joined.collect()) < len(query.collect())


@pytest.mark.parametrize(
    "dtype", ["category", "string[python]", "str", "large_string[pyarrow]"]
)
@pytest.mark.parametrize("missing", [True, False])
def test_never_missing(dtype, missing):
    values = ["a", None] if missing else ["a", "b"]
    plan = pd.DataFrame({"x": pd.Series(values, dtype=dtype)}).lazy()._plan
    if missing:
        assert not never_missing(plan, "x")
    elif dtype.endswith("[pyarrow]"):
        assert never_missing(plan, "x")


@pytest.mark.parametrize("how", ["semi", "anti"])
@pytest.mark.parametrize("limit, below", [(10, True), (98, False)])
def test_filter_after_a_semi_join(tables, how, limit, below):
    # below it only if it leaves out enough rows to be worth copying the others
    a, b = tables
    query = a.join(b, on="k", how=how).filter(col("v") <= limit)
    if how == "anti":
        query = a.join(b.filter(col("w") > 80), on="k", how=how)
        query = query.filter(col("v") <= limit)
    (join,) = _nodes(_check(query), Join)
    assert isinstance(join.left, Filter) == below
