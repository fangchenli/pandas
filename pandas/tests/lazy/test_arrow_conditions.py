"""Conditions, sorts, distinct rows and group-bys with text keys on Arrow columns that
the kernels for NumPy columns read where they lie (backends/arrow/conditions.py)."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    lit,
)
from pandas.lazy.backends.arrow import conditions
from pandas.lazy.backends.arrow.conditions import (
    columns_in_place,
    filtered_in_place,
    only_compares,
)
from pandas.lazy.backends.arrow.reductions import arrow_n_unique
from pandas.lazy.engine.morsel import (
    jointree,
    row_tests,
)
from pandas.lazy.physical import fused
from pandas.lazy.physical.distinct import distinct
from pandas.lazy.physical.groupby import aggregate
from pandas.lazy.physical.sort import order
from pandas.lazy.types import Schema

pa = pytest.importorskip("pyarrow")

N = 60_000
DAY = pd.Timestamp("2024-02-01")


def _table(gaps=False, chunks=1):
    rng = np.random.default_rng(3)
    floats = rng.normal(0, 50, N).round(1)
    floats[rng.random(N) < 0.05] = np.nan
    floats[rng.random(N) < 0.05] = -0.0
    missing = rng.random(N) < 0.1 if gaps else None
    columns = {
        "a": pa.array(rng.integers(-50, 50, N), mask=missing),
        "b": pa.array(rng.integers(-50, 50, N).astype("int32")),
        "u": pa.array(rng.integers(0, 90, N).astype("uint64")),
        "f": pa.array(floats, mask=missing),  # (NaN, which is not missing)
        "g": pa.array(rng.normal(0, 50, N)),
        "t": pa.array(
            rng.integers(0, 90 * 86_400, N) * 10**6 + 1_704_067_200 * 10**6
        ).cast(pa.timestamp("us")),
        "s": pa.array(
            rng.choice(["x", "yy", "zzz", ""], N).tolist(), pa.large_string()
        ),
        "k": pa.array(rng.integers(0, 3_000, N)),
    }
    table = pa.table(columns)
    parts = [table.slice(i, N // chunks) for i in range(0, N, N // chunks)]
    return pa.concat_tables(parts).to_pandas(types_mapper=pd.ArrowDtype)


CONDITIONS = {
    "whole": col("a") > 10,
    "both ends": (col("a") >= -10) & (col("a") < 20),
    "two columns": col("a") < col("b"),
    "floats": (col("f") <= 3.5) & (col("g") > col("f")),
    "not equal": (col("f") != 1.0) & (col("a") > 0),
    "or": (col("f") > 40) | (col("a") == col("b")),
    "unsigned": (col("u") > col("a")) & (col("b") > 3),
    "times": (col("t") >= DAY) & (col("t") < DAY + pd.Timedelta(days=9)),
    "list": col("b").isin([1, 5, 7]) & (col("a") > 0),
    "list of floats": col("f").isin([1, 5, 7]) & (col("a") > 0),
    "text": (col("s") == "yy") & (col("t") > DAY) & (col("a") < col("b")),
    "sum": (col("a") + col("b") > 10) & (col("a") > 0),
    "fraction": (col("a") > 10.5) & (col("b") < 7.25),
}


PARTLY = {"list of floats", "text", "sum", "unsigned"}


@pytest.fixture
def seen(monkeypatch):
    """How many conditions and joins read an Arrow column in place."""
    found = []

    def filtered(arrays, condition, schema):
        out = filtered_in_place(arrays, condition, schema)
        found.append(out[0] is not arrays)
        return out

    monkeypatch.setattr(fused, "filtered_in_place", filtered)
    return found


def _by_arrow(monkeypatch):
    """No column is read in place."""
    monkeypatch.setattr(
        fused, "filtered_in_place", lambda arrays, condition, schema: (arrays, schema)
    )
    for module in (row_tests, jointree):
        monkeypatch.setattr(module, "columns_in_place", lambda *_: None)
    monkeypatch.setattr(row_tests, "InPlace", dict)
    monkeypatch.setattr(aggregate, "group_views", lambda *_: None)
    monkeypatch.setattr(
        distinct, "in_place", lambda c: c if isinstance(c, np.ndarray) else None
    )
    monkeypatch.setattr(order, "_floats_in_numpy", lambda key: key)


@pytest.mark.parametrize("gaps", [False, True])
@pytest.mark.parametrize("name", CONDITIONS)
def test_filter(name, gaps, seen, monkeypatch):
    df = _table(gaps)
    query = df.lazy().filter(CONDITIONS[name])
    result = query.collect()
    if not gaps:
        # (the parts that differ in NumPy read their columns as Arrow)
        assert not seen or any(seen) == (name != "sum")
    _by_arrow(monkeypatch)
    tm.assert_frame_equal(result, query.collect())
    assert 0 < len(result) < N


@pytest.mark.parametrize("gaps", [False, True])
@pytest.mark.parametrize("name", CONDITIONS)
def test_filter_below_join(name, gaps, monkeypatch):
    monkeypatch.setattr(jointree, "_MIN_ROWS", 0)
    monkeypatch.setattr(fused, "_CHAIN_SELECTION_MIN_ROWS", 0)
    monkeypatch.setattr(fused, "_CHAIN_PENDING_MIN_ROWS", 0)
    read = []

    def seen(condition, columns):
        found = columns_in_place(condition, columns)
        read.append(found is not None and found[1])
        return found

    monkeypatch.setattr(row_tests, "columns_in_place", seen)
    monkeypatch.setattr(jointree, "columns_in_place", seen)
    df = _table(gaps)
    names = pa.table({"k": np.arange(2_000), "w": np.arange(2_000) % 60 - 30})
    small = names.to_pandas(types_mapper=pd.ArrowDtype)
    others = pa.table({"b": np.arange(-50, 40, dtype="int32"), "v": np.arange(90) % 7})
    query = (
        df.lazy()
        .filter(CONDITIONS[name])
        .join(small.lazy(), on="k")
        .join(others.to_pandas(types_mapper=pd.ArrowDtype).lazy(), on="b")
        .filter(col("w") < col("b"))
        .group_by("v")
        .agg(col("g").sum().alias("g"), col("a").count().alias("a"))
        .sort("v")
    )
    result = query.collect()
    assert any(read) and (all(read) or gaps or name in PARTLY)
    _by_arrow(monkeypatch)
    tm.assert_frame_equal(result, query.collect())
    assert len(result)


ONLY_ARROW_TELLS = {
    "float32 and 0.1": col("f") == 0.1,
    "float32 above 0.1": (col("f") > 0.1) & (col("i") >= 0),
    "constant past int64": col("i") < 2**64,
    "constant below int64": (col("i") > -(2**63) - 1) | (col("f") < 0),
    "whole number and float32": col("j") == col("f"),
    "whole number and fraction": col("i") <= col("x"),
    "time and date": col("t") >= col("d"),
}


@pytest.mark.parametrize("below_join", [False, True])
@pytest.mark.parametrize("name", ONLY_ARROW_TELLS)
def test_compared_as_arrow_compares(name, below_join, monkeypatch):
    # NumPy would answer each of these in another way than Arrow does, so a
    # column in one piece must give what a column in two pieces gives
    monkeypatch.setattr(jointree, "_MIN_ROWS", 0)
    monkeypatch.setattr(fused, "_CHAIN_SELECTION_MIN_ROWS", 0)
    monkeypatch.setattr(fused, "_CHAIN_PENDING_MIN_ROWS", 0)
    n = 4_000
    days = pd.date_range("2024-01-01", periods=n, freq="12h")
    table = pa.table(
        {
            "k": np.arange(n) % 50,
            "i": np.r_[2**53 + 1, 2**53, np.arange(n - 2)],
            "j": np.r_[2**24 + 1, np.arange(n - 1)].astype("int32"),
            "f": np.r_[0.1, 2.0**24, np.arange(n - 2) / 10].astype("float32"),
            "x": np.r_[2.0**53, np.arange(n - 1) / 4],
            "t": days.as_unit("us"),
            "d": pa.array(days.date),
        }
    )
    query = table.to_pandas(types_mapper=pd.ArrowDtype).lazy()
    query = query.filter(ONLY_ARROW_TELLS[name])
    if below_join:
        small = pd.DataFrame({"k": np.arange(40), "w": np.arange(40.0)})
        query = query.join(small.lazy(), on="k").filter(col("w") > 2)
    query = query.agg(col("k").count().alias("rows"), col("k").sum().alias("sum"))

    def outcome():
        try:
            return query.collect().iloc[0].tolist()
        except (OverflowError, pa.ArrowInvalid) as err:
            return type(err)

    in_place = outcome()
    _by_arrow(monkeypatch)
    assert in_place == outcome()


def test_only_compares():
    def test(expr):
        return only_compares(expr._ir)

    assert test((col("a") > 1) & ((col("b") == col("a")) | (col("t") < DAY)))
    assert test(col("a").isin([1, 2]))
    assert not test(col("a") // col("b") > 1)
    assert not test(col("a") > lit(None))
    assert not test(col("a") > float("nan"))
    assert not test(col("a") == "1")
    assert not test(col("a") == True)  # noqa: E712
    assert not test(col("t") < DAY.tz_localize("UTC"))
    assert test(col("a") > 2**63 - 1) and not test(col("a") > 2**63)
    assert not test(col("a") < -(2**63) - 1)
    assert not test(col("a").isin([1, 2.5]))
    assert not test(~(col("a") > 1))


def test_columns_that_differ_stay():
    df = _table(gaps=True)
    arrays = {name: df[name].array._pa_array for name in df}
    schema = Schema.from_dataframe(df)
    condition = ((col("a") > 1) & (col("u") > 1) & (col("b") > 1) & (col("b") < 9))._ir
    found, types = filtered_in_place(arrays, condition, schema)
    changed = {name for name in arrays if found[name] is not arrays[name]}
    # (one has missing values, one is unsigned)
    assert changed == {"b"}
    assert types["b"].arrow_type is None
    assert types["a"] == schema["a"]
    # a column that another part computes with stays too
    condition = ((col("b") > 1) & (col("b") + col("k") > 1))._ir
    assert filtered_in_place(arrays, condition, schema)[0] is arrays
    # (none but whole numbers are looked for among whole numbers)
    condition = col("g").isin([1, 2])._ir
    assert filtered_in_place(arrays, condition, schema)[0] is arrays
    assert columns_in_place(condition, {"g": arrays["g"]}) is None


def test_columns_in_place():
    df = _table()
    arrays = {name: df[name].array._pa_array for name in "ab"}
    condition = (col("a") < col("b"))._ir
    found, viewed = columns_in_place(condition, arrays)
    assert viewed
    tm.assert_numpy_array_equal(found["a"], arrays["a"].to_numpy())
    plain = {name: column.to_numpy() for name, column in arrays.items()}
    found, viewed = columns_in_place((col("a") + col("b") > 1)._ir, plain)
    assert not viewed
    assert found["a"] is plain["a"]
    assert columns_in_place((col("a") + col("b") > 1)._ir, arrays) is None
    assert conditions.is_arrow(arrays["a"])


@pytest.mark.parametrize("chunks", [1, 3])
@pytest.mark.parametrize("gaps", [False, True])
@pytest.mark.parametrize(
    "keys", [["k"], ["a"], ["f"], ["t"], ["a", "b"], ["b", "k"], ["a", "s"], ["f", "b"]]
)
def test_distinct(keys, gaps, chunks, monkeypatch):
    df = _table(gaps, chunks)
    query = df.lazy().select(*map(col, keys)).distinct()
    result = query.collect()
    _by_arrow(monkeypatch)
    tm.assert_frame_equal(result, query.collect())


@pytest.mark.parametrize("chunks", [1, 3])
@pytest.mark.parametrize("gaps", [False, True])
@pytest.mark.parametrize("keys", [["s"], ["s", "k"], ["b", "s"], ["s", "t"]])
@pytest.mark.parametrize("kept", [False, True])
def test_group_by_text(keys, gaps, chunks, kept, monkeypatch):
    df = _table(gaps, chunks)
    query = df.lazy()
    if kept:
        query = query.filter(col("g") > 0)
    query = query.group_by(*keys).agg(
        col("a").sum().alias("total"),
        col("f").mean().alias("mean"),
        col("f").count().alias("n"),
        col("t" if "t" not in keys else "g").max().alias("last"),
        col("b" if "b" not in keys else "k").n_unique().alias("d"),
    )
    result = query.collect()
    _by_arrow(monkeypatch)
    tm.assert_frame_equal(result, query.collect())


@pytest.mark.parametrize("chunks", [1, 3])
@pytest.mark.parametrize("gaps", [False, True])
@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("keys", [["f"], ["g"], ["f", "a"], ["b", "f"], ["s", "f"]])
def test_sort_by_floats(keys, descending, gaps, chunks, monkeypatch):
    df = _table(gaps, chunks)
    query = df.lazy().sort(*keys, descending=descending)
    first = query.head(100)
    results = query.collect(), first.collect()
    _by_arrow(monkeypatch)
    for result, asked in zip(results, (query, first), strict=True):
        tm.assert_frame_equal(result, asked.collect())


def test_floats_in_numpy():
    def order_of(values, mask=None):
        key = pa.array(np.resize(values, 5_000), mask=np.resize(mask or [False], 5_000))
        return key, order._floats_in_numpy(key)

    key, found = order_of([1.5, np.nan, 2])
    tm.assert_numpy_array_equal(found, key.to_numpy())
    key, found = order_of([1.5, 7, 2], [False, True, False])
    assert np.isnan(found[1])
    # NaN and missing values have an order between them
    key, found = order_of([1.5, np.nan, 2], [False, False, True])
    assert found is key
    short = pa.array([1.5, 2])
    assert order._floats_in_numpy(short) is short


@pytest.mark.parametrize("name", ["a", "u", "f", "t"])
def test_n_unique(name):
    for gaps in (False, True):
        column = _table(gaps)[name]
        assert arrow_n_unique(column.array._pa_array) == (
            pd.Series(column.array._pa_array.to_pandas()).nunique()
        )
