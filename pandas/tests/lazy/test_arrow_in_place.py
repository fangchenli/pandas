"""Arrow columns read where they lie by the kernels for NumPy columns
(physical/groupby/in_place.py, physical/fused.py), and the plans for them."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col
from pandas.lazy.backends.arrow.views import (
    number_view,
    whole_numbers,
)
from pandas.lazy.optimize.key_sets import is_plain_int_key
from pandas.lazy.physical.fused import PhysicalFusedFilterAgg
from pandas.lazy.physical.groupby import (
    aggregate,
    gates,
)
from pandas.lazy.physical.join.composite import SelectedArrays
from pandas.lazy.planning.planner import PhysicalPlanner

pa = pytest.importorskip("pyarrow")

N = 4_000
VALUES = {
    "int8": pa.int8(),
    "uint8": pa.uint8(),
    "int32": pa.int32(),
    "int64": pa.int64(),
    "uint64": pa.uint64(),
    "float": pa.float32(),
    "double": pa.float64(),
    "nan": pa.float64(),
    "time": pa.timestamp("ms"),
}
AGGS = ["sum", "mean", "min", "max", "count", "n_unique", "first", "last", "var"]


def _arrow(values):
    values = values if isinstance(values, pa.ChunkedArray) else pa.array(values)
    return pd.array(values, dtype=pd.ArrowDtype(values.type))


def _values(name):
    rng = np.random.default_rng(1)
    if name == "double":
        return _arrow(rng.random(N))
    if name == "nan":
        found = rng.random(N)
        found[rng.random(N) < 0.4] = np.nan
        return _arrow(pa.array(found))  # (NaN, not missing)
    return _arrow(pa.array(rng.integers(0, 100, N)).cast(VALUES[name], safe=False))


def _keys(groups, in_order):
    keys = np.random.default_rng(0).integers(0, groups, N)
    return _arrow(np.sort(keys) if in_order else keys)


def _check(query):
    result = query.collect()
    expected = query.collect(optimize=False, use_physical_planner=False)
    tm.assert_frame_equal(result, expected, rtol=1e-6)
    return result


@pytest.fixture
def read_in_place(monkeypatch):
    """How many group-bys read views of their columns."""
    done = []
    whole = aggregate.in_arrow_types

    def noted(*args):
        done.append(1)
        return whole(*args)

    monkeypatch.setattr(aggregate, "in_arrow_types", noted)
    monkeypatch.setattr(gates, "PARALLEL_GROUPBY_MIN_ROWS", 100)
    with pd.option_context("compute.lazy.threads", 4):
        yield done


@pytest.mark.parametrize("name", VALUES)
@pytest.mark.parametrize("groups", [50, 3_000])
@pytest.mark.parametrize("in_order", [False, True])
@pytest.mark.parametrize("filtered", [False, True])
def test_group_by(read_in_place, name, groups, in_order, filtered):
    frame = pd.DataFrame(
        {"k": _keys(groups, in_order), "v": _values(name), "w": _values("double")}
    )
    aggs = [f for f in AGGS if name != "time" or f not in ("sum", "mean", "var")]
    if name == "float":
        aggs.remove("var")  # (float32 in the reference)
    missing = frame.copy()
    if name == "nan":
        # (a missing value to every group-by of the engine, a number to eager pandas)
        missing["v"] = _arrow(pa.array(frame["v"].to_numpy(), from_pandas=True))
    for func in aggs:

        def query(frame):
            source = frame.lazy()
            if filtered:
                source = source.filter(col("w") < 0.6)
            return source.group_by("k").agg(getattr(col("v"), func)().alias("o"))

        result = query(frame).collect()
        expected = query(missing).collect(optimize=False, use_physical_planner=False)
        tm.assert_frame_equal(result, expected, rtol=1e-6)
        # (the number of values is int64, as in eager pandas)
        assert isinstance(result["o"].dtype, pd.ArrowDtype) == (func != "n_unique")
    assert len(read_in_place) == len(aggs)


def test_two_keys(read_in_place):
    frame = pd.DataFrame(
        {"a": _keys(900, False), "b": _values("int8"), "v": _values("double")}
    )
    _check(
        frame.lazy()
        .group_by("a", "b")
        .agg(col("v").sum().alias("s"), col("v").count().alias("n"))
    )
    assert read_in_place


@pytest.mark.parametrize("at", ["k", "v"])
@pytest.mark.parametrize("how", ["missing", "chunks"])
def test_no_view(read_in_place, at, how):
    # a missing value, or a column in several chunks, goes the way it went before
    frame = pd.DataFrame({"k": _keys(50, False), "v": _values("double")})
    values = frame[at].array._pa_array
    if how == "missing":
        values = pa.chunked_array([[None], values[1:].chunk(0)], type=values.type)
        values = pa.chunked_array([values.combine_chunks()])
    else:
        values = pa.chunked_array([values[:9].chunk(0), values[9:].chunk(0)])
    frame[at] = _arrow(values)
    assert number_view(values) is None
    assert whole_numbers(frame["k"].array) is None or at == "v"
    _check(
        frame.lazy()
        .group_by("k")
        .agg(col("v").min().alias("m"), col("v").count().alias("n"))
    )
    assert not read_in_place


def test_view_is_the_same_memory():
    values = pa.array(range(100))
    view = number_view(values[7:])
    assert view.tolist() == list(range(7, 100))
    assert view.__array_interface__["data"][0] == values.buffers()[1].address + 7 * 8
    assert number_view(pa.array(["a"])) is None
    assert number_view(pa.array([True])) is None
    assert number_view(np.arange(3)) is None


def test_rows_that_a_shared_filter_kept(read_in_place):
    # (TPC-H q21) the kept rows of a sorted key, not gathered
    keys, values = _keys(900, True), _values("int64")
    arrays = SelectedArrays(
        {"k": keys._pa_array, "v": values._pa_array}, np.arange(0, N, 3)
    )
    frame = pd.DataFrame({"k": keys, "v": values})
    query = frame.lazy().group_by("k").agg(col("v").n_unique().alias("n"))
    node = PhysicalPlanner().plan(query._get_optimized_plan())
    while not isinstance(node, aggregate.PhysicalHashAggregate):
        (node,) = node.children()
    done = node._execute_selected(arrays, ["k"], [("n", "v", "n_unique")], None)
    assert read_in_place
    expected = frame[::3].groupby("k")["v"].nunique()
    assert done["n"].type == pa.int64()
    assert done["k"].to_pylist() == expected.index.tolist()
    assert done["n"].to_pylist() == expected.tolist()


@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("keys", [[], ["s"]])
def test_filter_and_aggregate_in_one_pass(monkeypatch, missing, keys):
    # (TPC-H q1 and q6)
    done = []
    whole = PhysicalFusedFilterAgg._in_one_pass

    def noted(self, context):
        done.append(whole(self, context))
        return done[-1]

    monkeypatch.setattr(PhysicalFusedFilterAgg, "_in_one_pass", noted)
    days = pd.date_range("2024", periods=N, freq="h")
    frame = pd.DataFrame(
        {
            "s": _arrow(np.array(["A", "B", "C"])[np.arange(N) % 3]),
            "day": _arrow(pa.array(days.as_unit("us"))),
            "v": _values("double"),
            "w": _values("double"),
            "n": _values("int64"),
        }
    )
    if missing:
        frame.loc[5, "v"] = pd.NA
    source = frame.lazy().filter(
        (col("day") < pd.Timestamp("2024-04-01")) & (col("n") >= 20) & (col("w") < 0.8)
    )
    aggs = [
        (col("v") * col("w")).sum().alias("a"),
        col("v").mean().alias("b"),
        col("v").max().alias("c"),
        col("v").count().alias("d"),
    ]
    query = source.group_by(*keys).agg(*aggs) if keys else source.select(*aggs)
    result = _check(query)
    assert all(isinstance(dtype, pd.ArrowDtype) for dtype in result.dtypes)
    assert [found is None for found in done] == [missing]


class TestPlans:
    def _tables(self, arrow):
        rng = np.random.default_rng(1)
        sales = pd.DataFrame(
            {"o": rng.integers(0, 50_000, 200_000), "q": rng.integers(0, 50, 200_000)}
        )
        orders = pd.DataFrame({"k": range(50_000), "day": np.arange(50_000) % 1_000})
        if arrow:
            sales, orders = (
                pd.DataFrame({name: _arrow(df[name].to_numpy()) for name in df})
                for df in (sales, orders)
            )
        return sales, orders

    def _query(self, sales, orders):
        # (TPC-H q17) an average for the few keys that a filter leaves
        few = orders.lazy().filter(col("day") < 5)
        means = sales.lazy().group_by("o").agg(col("q").mean().alias("m"))
        return few.join(means, left_on="k", right_on="o")

    def test_same_plan_as_for_numpy(self):
        of_arrow, of_numpy = (
            self._query(*self._tables(arrow)) for arrow in (True, False)
        )
        assert "how='semi'" in of_numpy.explain()
        assert of_arrow.explain() == of_numpy.explain()
        result = of_arrow.collect()
        expected = of_numpy.collect().astype(result.dtypes)
        tm.assert_frame_equal(result, expected)

    def test_missing_keys(self):
        sales, orders = self._tables(True)
        plan = sales.lazy()._plan
        assert is_plain_int_key(plan, "o")
        sales.loc[3, "o"] = pd.NA
        source = sales.lazy()
        assert not is_plain_int_key(source._plan, "o")
        # (a group-by drops the missing key)
        groups = source.group_by("o").agg(col("q").sum().alias("s"))
        assert is_plain_int_key(groups._plan, "o")
        assert not is_plain_int_key(source.distinct()._plan, "o")
        assert is_plain_int_key(source.distinct()._plan, "q")
        _check(self._query(sales, orders))
