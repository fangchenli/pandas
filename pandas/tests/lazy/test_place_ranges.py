"""
Group-bys whose keys have too many possible values for each thread to have a place for
all (``physical/groupby/place_ranges.py``).
"""

import itertools

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest

from pandas._libs.lazy_rows import (
    aggregate_rows_at_places,
    places_of_rows,
    rows_by_places,
    take_groups,
)

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    sql,
)
from pandas.lazy.optimize.row_order import nodes_in_any_order
from pandas.lazy.physical.groupby import (
    coded,
    place_ranges,
    places,
)
from pandas.lazy.plan import Aggregate
from pandas.lazy.walk import each_node

N = 5_000
FUNCS = ["count", "sum", "min", "max", "std", "var"]


@pytest.fixture(autouse=True, params=[2, 5, 16])
def small(request, monkeypatch):
    """Ranges for few rows, of several sizes."""
    monkeypatch.setattr(place_ranges, "_RANGES_MIN_ROWS", 0)
    monkeypatch.setattr(place_ranges, "_SHIFT", request.param)
    monkeypatch.setattr(place_ranges, "_PLACES_PER_ROW", 10)


@pytest.fixture
def ranged(monkeypatch):
    """What each call of ``aggregates_by_ranges`` gave, and if in order."""
    calls = []
    whole = place_ranges.aggregates_by_ranges

    def recorded(*args):
        out = whole(*args)
        calls.append((out is not None, args[4]))
        return out

    monkeypatch.setattr(coded, "aggregates_by_ranges", recorded)
    return calls


def _frame(seed=0, n=N):
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 40, n) * 2.0
    a[rng.random(n) < 0.1] = np.nan
    v = rng.integers(0, 1_000, n) / 8
    v[rng.random(n) < 0.3] = np.nan
    return {
        "a": a,
        "b": rng.integers(-100, 100, n),
        "v": v,
        "w": rng.integers(-9, 9, n).astype("int16"),
    }


def _expected(frame, keys, specs, selection=None):
    """By eager pandas, in the order of the first rows; and these rows."""
    table = pd.DataFrame(frame).assign(row=np.arange(len(frame[keys[0]])))
    if selection is not None:
        table = table[selection]
    grouped = table.groupby(keys, sort=False)
    out = {name: grouped[col].agg(func).to_numpy() for name, col, func in specs}
    # (the sum of no values is 0 in both)
    return out, grouped["row"].min().to_numpy()


SPECS = [(f"{c}_{f}", c, f) for c in "vw" for f in FUNCS]


@pytest.mark.parametrize("selected", [False, True])
@pytest.mark.parametrize("ordered", [False, True])
def test_values(selected, ordered):
    frame = _frame()
    chosen = np.random.default_rng(1).random(N) < 0.5 if selected else None
    out, reps = place_ranges.aggregates_by_ranges(
        frame, ["a", "b"], SPECS, chosen, ordered
    )
    expected, rows = _expected(frame, ["a", "b"], SPECS, chosen)
    order = np.arange(len(reps)) if ordered else np.argsort(reps)
    tm.assert_numpy_array_equal(reps[order], rows)
    if not ordered:
        # (by the keys, the last first)
        found = pd.DataFrame({"b": frame["b"][reps], "a": frame["a"][reps]})
        tm.assert_frame_equal(found, found.sort_values(["b", "a"]))
    for name, values in expected.items():
        tm.assert_numpy_array_equal(out[name][order], values, check_dtype=False)


def test_float_sums_keep_what_rounding_adds():
    n = 4_000
    frame = {
        "a": np.arange(n) % 2,
        "b": np.arange(n) % 1_999,
        "v": np.full(n, 0.1),
    }
    frame["a"][:], frame["b"][:] = 0, np.arange(n) // 1_000 * 500
    out, _ = place_ranges.aggregates_by_ranges(frame, ["a", "b"], [("s", "v", "sum")])
    assert out["s"].tolist() == [100.0] * 4


def test_arrow_columns_in_pieces(monkeypatch):
    monkeypatch.setattr(places, "_ROWS_PER_PIECE", 1)
    frame = _frame(2)
    missing = np.random.default_rng(3).random(N) < 0.2
    whole = pa.table(
        {
            "a": pa.array(frame["a"], from_pandas=True).cast(pa.int32()),
            "b": pa.array(frame["b"], mask=missing),
            "v": pa.array(frame["w"], mask=missing),
            "w": pa.array(frame["w"]).cast(pa.float64()),
        }
    )
    cuts = [0, 3, 1_111, N]
    pieces = pa.concat_tables(whole[a:b] for a, b in itertools.pairwise(cuts))
    plain = {**frame, "b": np.where(missing, np.nan, frame["b"])}
    plain["v"] = np.where(missing, np.nan, frame["w"])
    expected, rows = _expected(plain, ["a", "b"], SPECS)
    for table in (whole, pieces):
        columns = {name: table[name] for name in table.column_names}
        out, reps = place_ranges.aggregates_by_ranges(columns, ["a", "b"], SPECS)
        tm.assert_numpy_array_equal(reps, rows)
        for name, values in expected.items():
            found = out[name].to_numpy(zero_copy_only=False)
            tm.assert_numpy_array_equal(found, values, check_dtype=False)
            assert not pc.is_nan(out[name].cast(pa.float64())).to_pylist().count(True)


def test_no_groups():
    frame = {**_frame(), "a": np.full(N, np.nan)}
    out, reps = place_ranges.aggregates_by_ranges(frame, ["a", "b"], SPECS)
    assert len(reps) == 0
    assert all(len(values) == 0 for values in out.values())


@pytest.mark.parametrize(
    "keys", [{"b": np.arange(N) * 1_000}, {"b": np.arange(N) + 0.5}, {"b": None}]
)
def test_other_keys(keys):
    frame = {**_frame(), **keys}
    names = ["a"] if keys["b"] is None else ["a", "b"]
    assert place_ranges.aggregates_by_ranges(frame, names, SPECS) is None


def test_group_by_of_a_frame(ranged):
    frame = pd.DataFrame(_frame(4))
    query = (
        frame.lazy()
        .group_by("a", "b")
        .agg(col("v").sum().alias("v"), col("w").max().alias("w"))
    )
    expected = frame.groupby(["a", "b"], sort=False, as_index=False).agg(
        {"v": "sum", "w": "max"}
    )
    tm.assert_frame_equal(query.collect().reset_index(drop=True), expected)
    assert ranged == [(True, True)]


def test_groups_read_twice_in_any_order(ranged):
    pytest.importorskip("sqlglot")
    sales = pd.DataFrame(_frame(5)).dropna().astype({"a": "int64"})
    shops = pd.DataFrame({"shop": np.arange(0, 80, 2), "city": np.arange(40) % 7})
    text = """
        with sums as (select a, b, sum(v) as total from sales group by a, b)
        select city, count(*) as n, max(total) as most
        from sums, shops, (select a as a2, avg(total) as mean from sums group by a) m
        where a = shop and a2 = a and total <= mean
        group by city order by city
    """
    query = sql(text, {"sales": sales, "shops": shops})
    result = query.collect()
    assert (True, False) in ranged
    sums = sales.groupby(["a", "b"], as_index=False)["v"].sum()
    sums = sums[sums["v"] <= sums.groupby("a")["v"].transform("mean")]
    sums = sums.merge(shops, left_on="a", right_on="shop")
    expected = sums.groupby("city", as_index=False).agg(
        n=("v", "size"), most=("v", "max")
    )
    tm.assert_frame_equal(result, expected, check_dtype=False)


def test_order_of_groups_seen():
    frame = pd.DataFrame(_frame(6)).lazy()
    groups = frame.group_by("a", "b").agg(col("v").sum().alias("v"))

    def in_any_order(query):
        plan = query._plan
        first = next(
            node
            for node in each_node(plan)
            if isinstance(node, Aggregate) and len(node.group_by) == 2
        )
        return id(first) in nodes_in_any_order(plan)

    assert not in_any_order(groups)
    assert not in_any_order(groups.group_by("a").agg(col("v").max().alias("v")))
    assert in_any_order(groups.group_by("a").agg(col("v").max().alias("v")).sort("a"))
    assert not in_any_order(groups.head(5))


class TestKernels:
    keys = [(np.array([3, 1, 2, 1]), None, 1, 3, 1, 1)]

    def test_steps(self):
        at, counts = np.empty(4, dtype=np.int32), np.zeros(2, dtype=np.int64)
        assert places_of_rows(self.keys, None, 1, at, counts)
        assert at.tolist() == [2, 0, 1, 0]
        assert counts.tolist() == [3, 1]
        of_range, rows = np.empty((2, 4), dtype=np.int32)
        starts = np.array([0, 3])
        rows_by_places(at, 1, 0, 4, starts, of_range, rows)
        assert starts.tolist() == [3, 4]
        assert of_range.tolist() == [0, 1, 0, 2]
        assert rows.tolist() == [1, 2, 3, 0]
        sizes, first, total = np.zeros((3, 2), dtype=np.int64)
        steps = [(1, total, np.array([5, 6, 7, 8]), None)]
        aggregate_rows_at_places(of_range[:3], rows[:3], 0, steps, 4, sizes, first)
        assert (sizes.tolist(), first.tolist(), total.tolist()) == (
            [2, 1],
            [1, 2],
            [14, 7],
        )
        out = np.zeros(5, dtype=np.int64)
        assert take_groups(np.array([1, 0, 2]), [(np.array([4, 5, 6]), out)], 3) == 2
        assert out.tolist() == [0, 0, 0, 4, 6]

    def test_wrong_input(self):
        at, counts = np.empty(4, dtype=np.int32), np.zeros(2, dtype=np.int64)
        far = [(np.array([9, 1, 2, 1]), None, 1, 3, 1, 1)]
        assert not places_of_rows(far, None, 1, at, counts)
        with pytest.raises(ValueError, match="as many rows or ranges"):
            places_of_rows(self.keys, None, 1, at, counts[:1])
        at[:] = [2, 0, 1, 0]
        of_range, rows = np.empty((2, 4), dtype=np.int32)
        for starts in ([0], [0, 4], [-1, 3]):
            with pytest.raises(ValueError, match="starts do not fit"):
                rows_by_places(at, 1, 0, 4, np.array(starts), of_range, rows)
        with pytest.raises(ValueError, match="no such rows"):
            rows_by_places(at, 1, 0, 5, np.array([0, 3]), of_range, rows)
        sizes, first = np.zeros((2, 2), dtype=np.int64)
        small, chosen = np.array([0, 1], "int32"), np.array([0, 3], "int32")
        for at, some, low in [
            (small, chosen, 1),
            (small + 1, chosen, 0),
            (small, chosen + 1, 0),
            (small, chosen - 1, 0),
        ]:
            with pytest.raises(ValueError, match="past the last"):
                aggregate_rows_at_places(
                    at.astype("int32"),
                    some.astype("int32"),
                    low,
                    [],
                    4,
                    sizes,
                    first,
                )
        ones, out = np.ones(3, dtype=np.int64), np.zeros(5, dtype=np.int64)
        for columns, start in [
            ([(ones, out)], 3),
            ([(ones, out)], -1),
            ([(ones[:2], out)], 0),
            ([(ones.astype("int32"), out)], 0),
            ([(ones, out[::2])], 0),
        ]:
            with pytest.raises(ValueError, match="do not fit"):
                take_groups(ones, columns, start)
