"""``between`` in a filter is planned as two comparisons
(ExpressionSimplification), and a semi or anti join's large right side is
first reduced to a small left side's keys (SemiJoinReduction); neither
changes a result."""

import warnings

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col
from pandas.lazy.ir import Call
from pandas.lazy.optimize.base import Optimizer
from pandas.lazy.optimize.semijoin import SemiJoinReduction
from pandas.lazy.plan import (
    Filter,
    Join,
)

MODES = [
    {"use_physical_planner": False},
    {"use_physical_planner": False, "optimize": False},
    {"use_physical_planner": True},
    {"use_physical_planner": True, "optimize": False},
]


@pytest.fixture(params=MODES, ids=["default", "plain", "physical", "physical_plain"])
def mode(request):
    return request.param


def _nodes(plan):
    out, stack, seen = [], [plan], set()
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        out.append(node)
        stack.extend(node.children())
    return out


def _calls(ir):
    out, stack = [], [ir]
    while stack:
        node = stack.pop()
        if isinstance(node, Call):
            out.append(node.function)
            stack.extend(node.args)
        elif hasattr(node, "arg"):
            stack.append(node.arg)
    return out


def _filter_calls(lazy):
    plan = Optimizer().optimize(lazy._plan)
    found = []
    for node in _nodes(plan):
        if isinstance(node, Filter):
            found += _calls(node.predicate._ir)
    return found


rng = np.random.default_rng(11)
N = 2_000
VALUES = {
    "int64": rng.integers(-5, 15, N),
    "float64": np.where(rng.random(N) < 0.1, np.nan, rng.integers(0, 11, N) / 10),
    "float32": (rng.integers(0, 11, N) / 10).astype(np.float32),
    "Int64": pd.array(
        np.where(rng.random(N) < 0.1, None, rng.integers(-5, 15, N)), dtype="Int64"
    ),
    "Float64": pd.array(
        np.where(rng.random(N) < 0.1, None, rng.integers(0, 11, N) / 10),
        dtype="Float64",
    ),
    "int64[pyarrow]": pd.array(
        np.where(rng.random(N) < 0.1, None, rng.integers(-5, 15, N)),
        dtype="int64[pyarrow]",
    ),
    "double[pyarrow]": pd.array(
        np.where(rng.random(N) < 0.1, None, rng.integers(0, 11, N) / 10),
        dtype="double[pyarrow]",
    ),
    "uint8": rng.integers(0, 20, N).astype(np.uint8),
}
BOUNDS = [(0.3, 0.7), (2, 8), (0, 0), (8, 2), (-1, np.inf), (np.int64(1), 5.5)]


@pytest.mark.parametrize("dtype", list(VALUES))
@pytest.mark.parametrize("inclusive", ["both", "neither", "left", "right"])
@pytest.mark.parametrize("bounds", BOUNDS, ids=str)
def test_between_filter_as_eager(mode, dtype, inclusive, bounds):
    df = pd.DataFrame({"x": VALUES[dtype], "i": np.arange(N)})
    lo, hi = bounds
    query = df.lazy().filter(col("x").between(lo, hi, inclusive=inclusive))
    result = query.collect(**mode)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        keep = df["x"].between(lo, hi, inclusive=inclusive).fillna(False)
    expected = df[keep.astype(bool).to_numpy()]
    tm.assert_frame_equal(
        result.reset_index(drop=True), expected.reset_index(drop=True)
    )
    if not mode:
        assert "between" not in _filter_calls(query)
        assert "and_" in _filter_calls(query)


@pytest.mark.parametrize("inclusive", ["both", "neither", "left", "right"])
def test_between_in_select_keeps_values(mode, inclusive):
    df = pd.DataFrame({"x": VALUES["Float64"]})
    result = (
        df.lazy()
        .select(col("x").between(0.2, 0.6, inclusive=inclusive).alias("b"))
        .collect(**mode)
    )
    expected = df["x"].between(0.2, 0.6, inclusive=inclusive)
    tm.assert_numpy_array_equal(
        result["b"].to_numpy(dtype=object, na_value=None),
        expected.to_numpy(dtype=object, na_value=None),
    )


@pytest.mark.parametrize(
    "x, lo, hi",
    [
        (pd.date_range("2020", periods=10), "2020-01-03", "2020-01-06"),
        (["a", "c", "e", "g"], "b", "f"),
        ([True, False, True], 0, 1),
    ],
    ids=["datetime", "text", "bool"],
)
def test_between_left_alone_off_numbers(x, lo, hi):
    df = pd.DataFrame({"x": x})
    if isinstance(lo, str) and not isinstance(x, list):
        lo, hi = pd.Timestamp(lo), pd.Timestamp(hi)
    query = df.lazy().filter(col("x").between(lo, hi))
    assert "between" in _filter_calls(query)


@pytest.fixture(scope="module")
def tables():
    rng = np.random.default_rng(3)
    n_fact, n_dim = 500_000, 60_000
    fact = pd.DataFrame(
        {
            "key": np.sort(rng.integers(0, n_dim, n_fact)) * 3,
            "late": rng.random(n_fact) < 0.6,
            "v": rng.random(n_fact),
        }
    )
    dim = pd.DataFrame(
        {
            "o_key": np.arange(n_dim) * 3 + rng.integers(0, 2, n_dim),
            "day": rng.integers(0, 100, n_dim),
        }
    )
    return fact, dim


@pytest.mark.parametrize("how", ["semi", "anti"])
@pytest.mark.parametrize("select_right", [True, False])
def test_semi_join_large_right_reduced(mode, tables, how, select_right):
    fact, dim = tables
    few = dim.lazy().filter(col("day") < 5)
    right = fact.lazy().filter(col("late"))
    if select_right:
        right = right.select("key")
    query = few.join(right, left_on="o_key", right_on="key", how=how)
    result = query.collect(**mode)
    member = dim["o_key"].isin(fact.loc[fact["late"], "key"])
    keep = (dim["day"] < 5) & (member if how == "semi" else ~member)
    tm.assert_frame_equal(
        result.reset_index(drop=True), dim[keep].reset_index(drop=True)
    )
    if not mode:
        plan = Optimizer().optimize(query._plan)
        semis = [n for n in _nodes(plan) if isinstance(n, Join) and n.how == "semi"]
        # the right side holds a semi join to the left side's keys
        assert any(n is not plan for n in semis)


def test_semi_join_not_reduced_by_a_large_left(tables):
    fact, dim = tables
    query = dim.lazy().join(
        fact.lazy().filter(col("late")).select("key"),
        left_on="o_key",
        right_on="key",
        how="semi",
    )
    plan = SemiJoinReduction().optimize(query._plan)
    assert plan is query._plan or not any(
        isinstance(n, Join) and n is not plan for n in _nodes(plan.right)
    )


def test_semi_join_reduced_with_an_aggregate_above(tables):
    fact, dim = tables
    few = dim.lazy().filter(col("day") < 5)
    keys = fact.lazy().filter(col("late")).select("key")
    query = few.join(keys, left_on="o_key", right_on="key", how="semi").agg(
        col("day").count().alias("n")
    )
    expected = int(
        ((dim["day"] < 5) & dim["o_key"].isin(fact.loc[fact["late"], "key"])).sum()
    )
    for m in MODES:
        assert int(query.collect(**m)["n"].iloc[0]) == expected
