"""
Joins of CSV files within a memory budget (physical/join/csv_tables.py).
"""

import gzip
import warnings

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    scan,
)
from pandas.lazy.backends import csv_reader
from pandas.lazy.backends.budget import MemoryBudgetWarning
from pandas.lazy.physical import fused
from pandas.lazy.physical.join import (
    memory as join_memory,
    ranges as join_ranges,
    side as join_side,
    stream as join_stream,
)
from pandas.lazy.physical.join.csv_tables import CSVTable
from pandas.lazy.physical.planner import PhysicalPlanner

N = 6000
SMALL = 60_000


def frame(seed, n=N, n_keys=N):
    rng = np.random.default_rng(seed)
    key = rng.integers(0, n_keys, n)
    return pd.DataFrame(
        {
            "k": key,
            "t": [f"key {x}" for x in key],
            f"r{seed}": np.arange(n),
            f"x{seed}": np.round(rng.random(n), 3),
            f"s{seed}": rng.choice(["a", 'q"q', "new\nline", "b,c"], n),
        }
    )


@pytest.fixture
def tables(tmp_path, monkeypatch):
    """Three tables, as frames and as the paths of their files, read in small parts."""
    monkeypatch.setattr(csv_reader, "PART_BYTES", 20_000)
    monkeypatch.setattr(csv_reader, "_LAST_PART_BYTES", 1)
    monkeypatch.setattr(join_memory, "_MIN_BATCH_ROWS", 500)
    monkeypatch.setattr(join_ranges, "_MIN_RANGE", 2000)
    monkeypatch.setattr(fused, "_CHAIN_SELECTION_MIN_ROWS", 1)
    frames = [frame(0), frame(1), frame(2)]
    paths = []
    for i, table in enumerate(frames):
        paths.append(tmp_path / f"{i}.csv")
        table.to_csv(paths[i], index=False)
    return frames, paths


@pytest.fixture
def ways(monkeypatch):
    """How the joins took their tables."""
    seen = []

    def watch(module, name, way):
        original = getattr(module, name)

        def watched(*args, **kwargs):
            seen.append(way)
            return original(*args, **kwargs)

        monkeypatch.setattr(module, name, watched)

    watch(join_stream, "chain_batches", "chain")
    watch(join_stream, "split_runs", "split")
    watch(join_side, "side_batches", "side")
    watch(join_side, "split_runs", "split")
    watch(join_ranges, "range_batches", "ranges")
    return seen


def check(tables, query, memory_budget=SMALL):
    frames, paths = tables
    expected = query(*[table.lazy() for table in frames]).collect()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MemoryBudgetWarning)
        result = query(*map(scan, paths)).collect(memory_budget=memory_budget)
    tm.assert_frame_equal(result, expected)
    return result


def summed(joined):
    return joined.agg(col("x0").sum().alias("x"), col("r0").count().alias("n"))


@pytest.mark.parametrize("on", ["k", "t", ["k", "t"]])
@pytest.mark.parametrize("how", ["inner", "left", "semi", "anti", "right", "outer"])
@pytest.mark.parametrize("filtered", [True, False])
def test_two_large_tables(tables, ways, on, how, filtered):
    def query(a, b, c):
        if filtered:
            a = a.filter(col("x0") < 0.8)
            b = b.filter(col("s1") != "a")
        return summed(a.join(b, on=on, how=how))

    assert len(check(tables, query))
    assert "split" in ways


@pytest.mark.parametrize("how", ["inner", "left", "semi", "anti"])
def test_the_order_of_the_rows(tables, ways, how):
    def query(a, b, c):
        return a.join(b.filter(col("r1") < 300), on="k", how=how)

    assert len(check(tables, query))
    assert {"chain", "side"} & set(ways)


def test_an_outer_join_by_ranges_of_the_key(tables, ways, tmp_path):
    frames, paths = tables
    expected = frames[0].lazy().join(frames[1].lazy(), on="k", how="outer").collect()
    joined = scan(paths[0]).join(scan(paths[1]), on="k", how="outer")
    joined.sink_parquet(tmp_path / "joined.parquet", memory_budget=SMALL)
    tm.assert_frame_equal(pd.read_parquet(tmp_path / "joined.parquet"), expected)
    assert "ranges" in ways


@pytest.mark.parametrize("memory_budget", [None, SMALL])
def test_three_tables(tables, ways, memory_budget):
    def query(a, b, c):
        b = b.filter(col("x1") < 0.5).select("k", "x1")
        c = c.with_columns((col("x2") * 2).alias("y")).filter(col("y") > 0.5)
        return a.join(b, on="k").join(c.select("k", "y"), on="k")

    assert len(check(tables, query, memory_budget))
    assert ("chain" in ways) == (memory_budget is not None)


@pytest.mark.parametrize("memory_budget", [None, 100_000])
def test_a_filter_above_a_distinct(tables, memory_budget):
    # (the filter marks the rows of each batch of the distinct)
    def query(left, right):
        kept = right.distinct("k").filter(col("x1") > 0.5)
        return kept.join(left, on="k", how="inner")

    frames, paths = tables
    expected = query(*(f.lazy() for f in frames[:2])).collect()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MemoryBudgetWarning)
        result = query(*map(scan, paths[:2])).collect(memory_budget=memory_budget)
    tm.assert_frame_equal(result, expected)


def test_several_files(tables, ways, tmp_path):
    frames, paths = tables
    for i in range(3):
        part = frames[0].iloc[i * 2000 : (i + 1) * 2000]
        part.to_csv(tmp_path / f"part{i}.csv", index=False)

    def query(a, b, c):
        return summed(a.join(b, on="k"))

    check((frames, [str(tmp_path / "part*.csv"), *paths[1:]]), query)
    assert "split" in ways


@pytest.mark.parametrize("table", [0, 1])
@pytest.mark.parametrize("column", ["k", "x"])
def test_other_types_found_during_the_join(
    tables, ways, monkeypatch, tmp_path, table, column
):
    # the types of the first block do not hold, and the query starts again
    frames, paths = tables
    name = column if column == "k" else f"x{table}"
    changed = frames[table].copy()
    changed[name] = changed[name].astype(object)
    changed.loc[N - 5 :, name] = "text" if column == "x" else 3.0
    paths[table] = tmp_path / "other.csv"
    changed.to_csv(paths[table], index=False)
    monkeypatch.setattr(join_memory, "_MIN_BATCH_ROWS", 100)
    frames[table] = scan(paths[table]).collect()

    def query(a, b, c):
        return (
            a.join(b, on="k").group_by("s0").agg(col("r1").sum().alias("r")).sort("s0")
        )

    check(tables, query)
    # (a key that is a float on one side only is joined whole)
    assert ("chain" in ways) == (column == "x")


def test_compressed_files_are_read_whole(tables, ways, tmp_path):
    # Arrow reads them, and nothing is known of their size
    frames, paths = tables
    packed = []
    for i, path in enumerate(paths):
        packed.append(tmp_path / f"{i}.csv.gz")
        packed[i].write_bytes(gzip.compress(path.read_bytes()))

    def query(a, b, c):
        return summed(a.filter(col("x0") < 0.5).join(b, on="k"))

    check((frames, packed), query)
    assert not ways


def planned(query):
    return PhysicalPlanner().plan(query._plan)


def test_estimates(tables):
    frames, paths = tables
    query = scan(paths[0]).filter(col("x0") < 0.5).select("t", "k")
    table = CSVTable.of(planned(query))
    assert table.path == str(paths[0])
    assert table.file_rows() == pytest.approx(N, rel=0.05)
    assert table.row_count() is None  # (of the filter)
    assert table.key_range("k") is None
    texts = frames[0]["t"].str.len().sum()
    # an offset with each text
    assert table.held_size(N) == pytest.approx(texts + N * (8 + 8), rel=0.3)

    whole = CSVTable.of(planned(scan(paths[0]).select("k")))
    assert whole.row_count() == whole.file_rows()


@pytest.mark.parametrize("place", [100, 5_000, 1 << 20])
def test_a_sample_of_the_key(tables, monkeypatch, place):
    monkeypatch.setattr(csv_reader, "_PLACE_BYTES", place)
    frames, paths = tables
    query = scan(paths[0]).filter(col("x0") < 0.5).select("r0", "k")
    found = CSVTable.of(planned(query)).sample("r0")
    values = np.concatenate([values for values, _ in found])
    kept = frames[0].loc[frames[0]["x0"] < 0.5, "r0"]
    assert set(values) <= set(kept)
    # from everywhere in the file
    assert values.min() < N * 0.1
    assert values.max() > N * 0.9


@pytest.mark.parametrize("name", ["head", "compressed", "whole column"])
def test_not_such_a_table(tables, tmp_path, name):
    frames, paths = tables
    query = scan(paths[0])
    if name == "head":
        query = query.head(10)
    elif name == "compressed":
        frames[0].to_csv(tmp_path / "a.csv.gz", index=False)
        query = scan(tmp_path / "a.csv.gz")
    else:
        query = query.filter(col("x0") < col("x0").mean())
    assert CSVTable.of(planned(query)) is None
