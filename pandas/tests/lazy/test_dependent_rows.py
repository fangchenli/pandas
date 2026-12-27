"""
Sort keys, filters and columns that depend on other rows than their own (a
running sum, a shift, the distance from a mean), next to what the engine does
to rows: another order, batches, a filter moved below, columns left out. Each
query over files at a small budget, and in memory, against the reference
evaluator without the optimizer.
"""

import warnings

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    concat,
    lit,
    scan,
)
from pandas.lazy.backends.budget import MemoryBudgetWarning
from pandas.lazy.expr_props import (
    is_order_transparent,
    is_row_wise,
)
from pandas.lazy.optimize import join_reorder
from pandas.lazy.physical import batching
from pandas.lazy.physical.distinct import stream as distinct_stream
from pandas.lazy.physical.join import memory as join_memory
from pandas.lazy.physical.sort import stream as sort_stream

pytest.importorskip("pyarrow")


@pytest.fixture(autouse=True)
def small_batches(monkeypatch):
    monkeypatch.setattr(batching, "MIN_STREAM_ROWS", 500)
    monkeypatch.setattr(join_memory, "_MIN_BATCH_ROWS", 500)
    monkeypatch.setattr(distinct_stream, "_SAMPLE_ROWS", 500)
    monkeypatch.setattr(sort_stream, "_MIN_BLOCK_ROWS", 50)


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    rng = np.random.default_rng(3)
    n = 6_000
    frames = {
        "a": pd.DataFrame(
            {
                "k": rng.integers(0, 400, n),
                "i": rng.integers(0, 50, n),
                "x": np.round(rng.normal(3, 9, n), 1),
                "row": np.arange(n),
            }
        ),
        "b": pd.DataFrame({"k": rng.permutation(400)[:300], "y": np.arange(300) % 7}),
        "c": pd.DataFrame({"k": np.arange(0, 400, 5)}),
    }
    folder = tmp_path_factory.mktemp("dependent")
    paths = {name: folder / f"{name}.parquet" for name in frames}
    for name, frame in frames.items():
        frame.to_parquet(paths[name], index=False, row_group_size=500)
    return frames, paths


def running():
    return col("i").cum_sum() % 11


def previous():
    return col("i").shift(1)


def from_mean():
    return (col("x") - col("x").mean()) * (col("x") - col("x").mean())


def of_group():
    return col("x").sum().over("i")


KEYS = [running, previous, from_mean, of_group]

QUERIES = {
    "join": lambda a, b, c, key: a.join(b, on="k").sort(key, "row"),
    "join, top": lambda a, b, c, key: a.join(b, on="k").sort(key, "row").head(20),
    "outer join, top": lambda a, b, c, key: (
        a.join(b, on="k", how="outer").sort(key, "row").head(20)
    ),
    "chain": lambda a, b, c, key: a.join(b, on="k").join(c, on="k").sort(key, "row"),
    "distinct, top": lambda a, b, c, key: (
        a.select("k", "i", "x", "row").distinct("k").sort(key, "row").head(20)
    ),
    "filter above": lambda a, b, c, key: a.sort(key, "row").filter(col("i") > 25),
    "top": lambda a, b, c, key: a.sort(key, "row").head(700),
    "group-by": lambda a, b, c, key: (
        a.group_by("k")
        .agg(col("i").sum().alias("i"), col("x").max().alias("x"))
        .sort(key, "k")
        .head(20)
    ),
    "group-by of a join": lambda a, b, c, key: (
        a.join(b, on="k")
        .group_by("k")
        .agg(col("i").sum().alias("i"), col("x").max().alias("x"))
        .with_columns(key.alias("key"))
        .sort("k")
    ),
}


def check(tables, tmp_path, query):
    frames, paths = tables
    names = list(frames)
    expected = query(*[frames[name].lazy() for name in names]).collect(
        optimize=False, use_physical_planner=False
    )
    expected = expected.reset_index(drop=True)
    in_memory = query(*[frames[name].lazy() for name in names]).collect()
    tm.assert_frame_equal(in_memory.reset_index(drop=True), expected)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MemoryBudgetWarning)
        of_files = query(*[scan(paths[name]) for name in names])
        got = of_files.collect(memory_budget="60KB").reset_index(drop=True)
        of_files.sink_parquet(tmp_path / "out.parquet", memory_budget="60KB")
    tm.assert_frame_equal(got, expected)
    tm.assert_frame_equal(pd.read_parquet(tmp_path / "out.parquet"), expected)
    return expected


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("query", list(QUERIES))
def test_sort_key(tables, tmp_path, query, key):
    if key is of_group and query.startswith("group-by"):
        pytest.skip("of single rows")
    out = check(tables, tmp_path, lambda *t: QUERIES[query](*t, key()))
    assert len(out)


def test_the_keys_are_of_both_kinds():
    assert not any(is_row_wise(key()._ir) for key in KEYS)
    seen = [is_order_transparent(key()._ir) for key in KEYS]
    assert seen == [False, False, True, True]


@pytest.mark.parametrize("above", [False, True])
def test_reordered_joins_below_a_group_by(monkeypatch, above):
    """The groups come in the order of the joined rows, which only a sort by
    all their keys, and nothing before it, hides."""
    monkeypatch.setattr(join_reorder, "_MIN_REORDER_ROWS", 1)
    rng = np.random.default_rng(3)
    n = 6_000
    large = pd.DataFrame(
        {
            "k": rng.integers(0, 400, n),
            "j": rng.integers(0, 50, n),
            "i": rng.integers(0, 50, n),
        }
    ).lazy()
    every = pd.DataFrame({"j": rng.permutation(50)}).lazy()
    few = pd.DataFrame({"k": rng.permutation(400)[:20]}).lazy()
    joined = every.join(large, on="j").join(few, on="k")
    grouped = joined.group_by("k").agg(col("i").sum().alias("i"))
    if above:
        query = grouped.with_columns(running().alias("r")).sort("k")
    else:
        query = grouped.sort(running(), "k")
    expected = query.collect(optimize=False, use_physical_planner=False)
    tm.assert_frame_equal(query.collect(), expected)


@pytest.mark.parametrize(
    "between",
    [
        lambda q: q.head(700),
        lambda q: q.slice(100, 700),
        lambda q: q.with_columns((col("x") - col("x").mean()).alias("d")),
        lambda q: q.with_columns(col("i").cum_sum().alias("d")),
        lambda q: q.filter(col("x") > col("x").mean()),
        lambda q: q.with_row_index("d"),
    ],
    ids=["head", "slice", "mean", "running sum", "filter", "row index"],
)
@pytest.mark.parametrize("source", ["scan", "anti join", "distinct"])
def test_between_batches_and_a_sort(tables, tmp_path, source, between):
    """The sort to a file takes batches, which those steps must not."""

    def query(a, b, c):
        if source == "anti join":
            a = a.join(c, on="k", how="anti")
        elif source == "distinct":
            a = a.distinct("i", "row")
        return between(a).sort("k", "row")

    assert len(check(tables, tmp_path, query))


@pytest.mark.parametrize(
    "last",
    [
        lambda q: q.with_row_index("n").select("n"),
        lambda q: q.with_row_index("n").select("n").distinct(),
        lambda q: q.select(lit(3).alias("n")),
        lambda q: q.select((lit(1) + lit(2)).alias("n")),
    ],
    ids=["row index", "distinct row index", "literal", "sum of literals"],
)
@pytest.mark.parametrize(
    "first",
    [
        lambda a, b, c: a,
        lambda a, b, c: a.filter(col("i") > 25),
        lambda a, b, c: a.join(b, on="k").filter(col("y") > 2),
        lambda a, b, c: concat([a, a.filter(col("i") > 25)]),
        lambda a, b, c: concat([a, a]).filter(col("i") > 25),
        lambda a, b, c: a.sort("x").head(30),
        lambda a, b, c: a.distinct("i"),
    ],
    ids=["scan", "filter", "join", "concat", "filtered concat", "top", "distinct"],
)
def test_columns_that_read_none(tables, tmp_path, first, last):
    """As many rows as there are, though no column of them is read."""
    out = check(tables, tmp_path, lambda *t: last(first(*t)))
    assert len(out)


def test_top_rows_by_a_categorical_with_other_categories_a_file(tmp_path):
    """Its order is that of the categories of all files."""
    source = tmp_path / "in"
    source.mkdir()
    for i, labels in enumerate((["b", "c"], ["c", "a", "b"], ["a", "d"])):
        values = pd.Categorical(np.repeat(labels, 200), categories=labels)
        frame = pd.DataFrame({"c": values, "row": np.arange(len(values)) + 1000 * i})
        frame.to_parquet(source / f"{i}.parquet", index=False)
    query = scan(source / "*.parquet").sort("c", "row", descending=[True, False])
    expected = query.collect()
    got = query.head(250).collect()
    assert got["c"].tolist() == expected["c"].tolist()[:250]
    assert got["row"].tolist() == expected["row"].tolist()[:250]
