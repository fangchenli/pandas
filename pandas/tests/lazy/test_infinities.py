"""
Infinities of both signs in one group add up to NaN, also when they come in
different batches of a file: a partial sum that is NaN is not a missing value.
"""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm

pa = pytest.importorskip("pyarrow")
pc = pytest.importorskip("pyarrow.compute")

from pandas.lazy import (
    col,
    scan,
)
from pandas.lazy.backends.budget import MemoryBudget
from pandas.lazy.backends.raw_file import RawFile
from pandas.lazy.physical import batching
from pandas.lazy.physical.groupby import stream as groupby_stream

# (NumPy's own, as from eager pandas)
pytestmark = pytest.mark.filterwarnings("ignore:invalid value:RuntimeWarning")

N = 20_000
FUNCS = {"sum": "sum", "mean": "mean", "product": "prod", "max": "max"}


@pytest.fixture
def small_batches(monkeypatch):
    monkeypatch.setattr(batching, "MIN_STREAM_ROWS", 500)
    monkeypatch.setattr(batching, "STREAM_ROWS", 2_000)
    monkeypatch.setattr(groupby_stream, "_MANY_GROUPS", 50)


def _frame(n_groups, dtype, rising):
    rng = np.random.default_rng(2)
    values = rng.integers(-8, 8, N) / 4
    # (a few groups have both, some of them in one batch)
    share = 1 / 600 if n_groups < 100 else 0.1
    for value in (np.inf, -np.inf, np.nan):
        values[rng.random(N) < share] = value
    keys = rng.integers(0, n_groups, N)
    frame = pd.DataFrame({"k": np.sort(keys) if rising else keys, "v": values})
    # (a group with no value at all, whose sum is 0)
    frame.loc[frame["k"] == 3, "v"] = np.nan
    frame["t"] = "t" + frame["k"].astype("str")
    frame["row"] = rng.permutation(N)
    frame["v"] = frame["v"].astype(dtype)
    return frame


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    made = {}

    def table(*what):
        if what not in made:
            frame = _frame(*what)
            path = tmp_path_factory.mktemp("inf") / "t.parquet"
            frame.to_parquet(path, index=False, row_group_size=2_000)
            made[what] = frame, path
        return made[what]

    return table


@pytest.mark.parametrize("budget", [60_000, 10**6, 10**9])
@pytest.mark.parametrize("keys", [["k"], ["t"], ["t", "k"]], ids="+".join)
@pytest.mark.parametrize("dtype", ["float64", "Float64", "double[pyarrow]"])
@pytest.mark.parametrize("rising", [False, True])
@pytest.mark.parametrize("n_groups", [30, 3_000])
def test_groups(tables, small_batches, n_groups, rising, dtype, keys, budget):
    frame, path = tables(n_groups, dtype, rising)
    grouped = frame.groupby(keys, sort=False)["v"]
    expected = pd.DataFrame(
        {name: getattr(grouped, func)() for name, func in FUNCS.items()}
    ).reset_index()
    aggs = [getattr(col("v"), name)().alias(name) for name in FUNCS]
    for source in (frame.lazy(), scan(path)):
        result = source.group_by(*keys).agg(*aggs).collect(memory_budget=budget)
        tm.assert_frame_equal(result.reset_index(drop=True), expected)
    # one aggregate alone may be added to a place for each key
    result = scan(path).group_by(*keys).agg(aggs[0]).collect(memory_budget=budget)
    tm.assert_frame_equal(result.reset_index(drop=True), expected[[*keys, "sum"]])


@pytest.mark.parametrize("budget", [60_000, 10**6])
@pytest.mark.parametrize("dtype", ["float64", "double[pyarrow]"])
@pytest.mark.parametrize("n_groups", [30, 3_000])
def test_groups_of_a_sort(tables, small_batches, n_groups, dtype, budget):
    frame, path = tables(n_groups, dtype, False)
    aggs = [getattr(col("v"), name)().alias(name) for name in ("sum", "mean")]
    aggs.append(col("row").first().alias("row"))

    def query(source):
        return source.sort("row").group_by("k").agg(*aggs)

    result = query(scan(path)).collect(memory_budget=budget)
    expected = query(frame.lazy()).collect()
    tm.assert_frame_equal(
        result.reset_index(drop=True), expected.reset_index(drop=True)
    )


@pytest.mark.parametrize("dtype", ["float64", "Float64", "double[pyarrow]"])
def test_whole_column(tables, small_batches, dtype):
    frame, path = tables(30, dtype, False)
    aggs = [getattr(col("v"), name)().alias(name) for name in FUNCS]
    expected = frame.lazy().agg(*aggs).collect()
    assert np.isnan(expected["sum"].astype("float64")[0])
    for budget in (1_000, 10**9):
        result = scan(path).agg(*aggs).collect(memory_budget=budget)
        tm.assert_frame_equal(result, expected)


@pytest.mark.parametrize("function", ["cum_sum", "cum_prod"])
@pytest.mark.parametrize("zeros", [False, True])
def test_running(tmp_path, function, zeros):
    # What the next batch goes on from said nothing of the infinities when
    # their batch had a zero as well (or for a product, none)
    values = np.ones(N)
    if zeros:
        values[::7] = 0
        values[:7_000] = 1
    values[7_100] = np.inf
    values[9_100] = -np.inf if function == "cum_sum" else 0
    path = tmp_path / "t.parquet"
    frame = pd.DataFrame({"v": values})
    frame.to_parquet(path, index=False, row_group_size=1_000)
    result = scan(path).select(getattr(col("v"), function)().alias("r"))
    expected = getattr(frame["v"], function.replace("_", ""))().to_frame("r")
    assert expected["r"].iloc[-1:].isna().all()
    tm.assert_frame_equal(result.collect(memory_budget=40_000), expected)


@pytest.mark.parametrize("method", ["write", "read"])
@pytest.mark.parametrize(
    "query",
    [
        lambda t: t.group_by("k", "row").agg(col("v").sum().alias("v")),
        lambda t: t.group_by("t").agg(col("v").median().alias("v")),
        # (two such columns do not fit the table of keys seen)
        lambda t: t.with_columns((col("v") / 3).alias("w")).distinct("row", "v", "w"),
        lambda t: t.with_columns(col("row").max().over("t").alias("m")),
        lambda t: t.sort("row").group_by("k").agg(col("v").first().alias("v")),
    ],
)
def test_an_error_gives_the_budget_back(
    tables, small_batches, monkeypatch, query, method
):
    # Several queries may share a budget
    _, path = tables(3_000, "float64", False)
    calls = []

    def fail(self, *args):
        calls.append(1)
        if len(calls) == 3:
            raise OSError("no space left")
        return original(self, *args)

    original = getattr(RawFile, method)
    budget = MemoryBudget(200_000)
    with monkeypatch.context() as m:
        m.setattr(RawFile, method, fail)
        with pytest.raises(OSError, match="no space left"):
            query(scan(path)).collect(memory_budget=budget)
    assert budget.used == 0
    assert len(query(scan(path)).collect(memory_budget=budget))
    assert budget.used == 0
    budget.close()


@pytest.mark.parametrize("planned", [True, False])
@pytest.mark.parametrize("dtype", ["float64", "double[pyarrow]"])
@pytest.mark.parametrize("function", ["cum_max", "cum_min"])
def test_running_extreme_of_a_real_infinity(function, dtype, planned):
    # the start value of a running extreme is infinite too
    lowest = pa.array([-np.inf])
    if dtype != "float64" and pc.cumulative_max(lowest).to_pylist() != [-np.inf]:
        pytest.skip("a bug of this version of Arrow, in eager pandas too")
    eager = function.replace("_", "")
    values = [np.nan, -np.inf, np.inf, 1.0, np.nan, 2.0, -np.inf]
    for part in (values, values[::-1]):
        df = pd.DataFrame({"k": [1, 1, 1, 1, 2, 2, 2], "x": part}).astype({"x": dtype})
        plan = df.lazy().select(
            getattr(col("x"), function)().alias("whole"),
            getattr(col("x"), function)().over("k").alias("groups"),
        )
        result = plan.collect(use_physical_planner=planned)
        x = df["x"].astype("float64")
        expected = pd.DataFrame(
            {
                "whole": getattr(x, eager)(),
                "groups": getattr(x.groupby(df["k"]), eager)(),
            }
        )
        tm.assert_frame_equal(result.astype("float64"), expected)


@pytest.mark.parametrize("planned", [True, False])
def test_rolling_after_an_infinity(planned):
    # an infinity spoils the windows that hold it, not those after it
    x = pd.Series([1.0, 2.0, np.inf, 4.0, 5.0, 7.0, 6.0, -np.inf, 1.0, 3.0, 2.0])
    df = pd.DataFrame({"x": x, "y": np.arange(11.0) ** 2 % 7})
    one = {
        name: getattr(col("x"), f"rolling_{name}")(window=3)
        for name in ("sum", "mean", "std", "var")
    }
    two = {
        name: getattr(col("x"), f"rolling_{name}")(col("y"), window=3)
        for name in ("cov", "corr")
    }
    result = (
        df.lazy()
        .select(*(e.alias(name) for name, e in (one | two).items()))
        .collect(use_physical_planner=planned)
    )
    # each window by itself
    clean = [
        i for i in range(2, len(df)) if np.isfinite(df["x"].iloc[i - 2 : i + 1]).all()
    ]
    assert clean == [5, 6, 10]
    for i in clean:
        a, b = (df[name].iloc[i - 2 : i + 1] for name in ("x", "y"))
        expected = [getattr(a, name)() for name in one] + [a.cov(b), a.corr(b)]
        assert result.loc[i].to_list() == pytest.approx(expected, abs=1e-12)
