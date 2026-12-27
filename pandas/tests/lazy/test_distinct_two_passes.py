"""
Distincts of rows that hardly repeat, by reading their files twice
(pandas/lazy/physical/distinct/two_passes.py).
"""

import os

import numpy as np
import pytest

from pandas._libs.lazy_rows import (
    rows_with_bits,
    set_key_bits,
)

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    concat,
    scan,
)
from pandas.lazy.backends.budget import MemoryBudget
from pandas.lazy.physical import batching
from pandas.lazy.physical.base import Again
from pandas.lazy.physical.distinct import (
    stream as distinct_stream,
    two_passes as distinct_two_passes,
)
from pandas.lazy.physical.distinct.seen_keys import KeyTable

N = 40_000


class TestBits:
    @pytest.mark.parametrize("wide", [False, True])
    @pytest.mark.parametrize("words", [1, 40, 5_000])
    def test_repeats_are_found(self, words, wide):
        rng = np.random.default_rng(0)
        # (what tells them apart is the last word)
        keys = np.ones((20_000, 1 + wide), dtype=np.uint64)
        keys[:, -1] = rng.integers(1, 30_000, 20_000)
        bits = np.zeros(words, dtype=np.uint64)
        out = np.empty(len(keys), dtype=np.int64)
        rows = out[: set_key_bits(keys, bits, out)].copy()
        assert (np.diff(rows) > 0).all()
        # all but the first row of each key, and few others with many bits
        repeats = np.flatnonzero(pd.Series(keys[:, -1]).duplicated())
        assert np.isin(repeats, rows).all()
        if words == 5_000:
            assert len(rows) < len(repeats) + 300
        rows = out[: rows_with_bits(keys, bits, out)]
        assert len(rows) == len(keys)
        others = keys.copy()
        others[:, -1] = np.arange(30_000, 50_000)
        n = rows_with_bits(others, bits, out)
        assert n < 1_000 if words == 5_000 else n > 19_000

    def test_checks(self):
        keys = np.ones((3, 1), dtype=np.uint64)
        for kernel in (set_key_bits, rows_with_bits):
            with pytest.raises(ValueError, match="do not fit"):
                kernel(keys, np.zeros(4, np.uint64), np.empty(2, np.int64))
            with pytest.raises(ValueError, match="do not fit"):
                kernel(keys, np.zeros(0, np.uint64), np.empty(3, np.int64))


@pytest.mark.parametrize("words", [1, 2])
def test_a_larger_table(words):
    keys = np.ones((4_999, words), dtype=np.uint64)
    keys[:, -1] = np.arange(1, 5_000)
    table = KeyTable(100, words)
    assert not table.enter(keys)
    while not table.enter(keys):
        size = table.nbytes
        table = table.larger()
        assert table.nbytes > size
    assert len(table) == len(keys)


@pytest.fixture
def passes(monkeypatch):
    """Whether two passes were made, each time they were tried."""
    done = []
    run = distinct_two_passes.distinct_in_two_passes

    def noted(*args):
        out = run(*args)
        done.append(out is not None)
        return out

    monkeypatch.setattr(distinct_stream, "distinct_in_two_passes", noted)
    monkeypatch.setattr(MemoryBudget, "too_big_to_read_whole", lambda *a: True)
    monkeypatch.setattr(distinct_stream, "_FEW", 100)
    monkeypatch.setattr(distinct_stream, "_SAMPLE_ROWS", 4_000)
    monkeypatch.setattr(batching, "MIN_STREAM_ROWS", 1_000)
    monkeypatch.setattr(batching, "STREAM_ROWS", 2_000)
    return done


@pytest.fixture(scope="module")
def frame():
    rng = np.random.default_rng(7)
    days = pd.Timestamp("2020") + pd.to_timedelta(rng.integers(0, 999, N), "D")
    frame = pd.DataFrame(
        {
            "a": rng.integers(0, 2_000, N),
            "b": rng.integers(-300, 300, N).astype("int32"),
            "x": rng.integers(0, 90_000, N) / 100,
            "day": days,
            "t": pd.Series(rng.choice(["one", "two", None], N), dtype="str"),
            # (take a word of the key each)
            "id": rng.integers(-(2**62), 2**62, N),
            "f": rng.normal(size=N),
            "row": np.arange(N),
        }
    )
    frame.loc[rng.random(N) < 0.01, "x"] = np.nan
    frame.loc[rng.random(N) < 0.01, "f"] = np.nan
    frame.loc[rng.random(N) < 0.001, "f"] = -0.0
    # some rows again, far from the first and next to it
    at = np.arange(N)
    again = rng.integers(0, N, N // 50)
    at[again] = again // 2
    return frame.take(at).reset_index(drop=True).assign(row=np.arange(N))


@pytest.fixture(scope="module")
def paths(frame, tmp_path_factory):
    folder = tmp_path_factory.mktemp("two_passes")
    paths = [folder / "1.parquet", folder / "2.parquet"]
    cut = N * 2 // 3
    frame[:cut].to_parquet(paths[0], index=False, row_group_size=3_000)
    frame[cut:].to_parquet(paths[1], index=False, row_group_size=3_000)
    return paths


QUERIES = {
    "all": lambda t: t.select("a", "b", "x").distinct(),
    "subset": lambda t: t.distinct("a", "b", "x"),
    "days": lambda t: t.select("a", "b", "day").distinct(),
    "text": lambda t: t.distinct("a", "t", "x"),
    "wide": lambda t: t.distinct("id", "t"),
    "floats": lambda t: t.select("f", "b").distinct(),
    "computed": lambda t: (
        t.filter(col("row") % 7 > 0)
        .select((col("a") * 2).alias("a"), (col("b") + 1).alias("c"), "x")
        .distinct()
    ),
    "no order": lambda t: t.select("a", "b", "x").distinct().sort("a", "b", "x"),
    "counted": lambda t: t.distinct("a", "b", "x").agg(col("row").sum().alias("s")),
}


@pytest.mark.parametrize("budget", [300_000, 700_000, 10**8])
@pytest.mark.parametrize("n_files", [1, 2])
@pytest.mark.parametrize("query", QUERIES)
def test_same_rows(frame, paths, passes, query, n_files, budget):
    memory = MemoryBudget(budget)
    source = concat([scan(p) for p in paths]) if n_files == 2 else scan(paths[0])
    result = QUERIES[query](source).collect(memory_budget=memory)
    whole = frame if n_files == 2 else frame[: N * 2 // 3]
    expected = QUERIES[query](whole.reset_index(drop=True).lazy()).collect()
    tm.assert_frame_equal(result.reset_index(drop=True), expected)
    assert memory.used == 0
    assert passes == [True] or budget == 300_000
    assert memory.spilled_bytes == 0 or budget == 300_000


@pytest.mark.parametrize(
    "query",
    [
        lambda t: t.head(30_000).distinct("a", "b", "x"),
        lambda t: t.filter(~col("t").str.contains("tw")).distinct("a", "b", "x"),
        lambda t: t.with_columns(col("t").str.upper().alias("t")).distinct(
            "a", "b", "x"
        ),
        lambda t: t.sort("row", descending=True).distinct("a", "b", "x"),
    ],
    ids=["limit", "text filter", "text function", "sort"],
)
def test_not_read_twice(frame, paths, passes, query):
    result = query(concat([scan(p) for p in paths])).collect(memory_budget=700_000)
    expected = query(frame.lazy()).collect()
    tm.assert_frame_equal(result.reset_index(drop=True), expected)
    assert not passes


@pytest.mark.parametrize("change", ["odd values", "all again"])
def test_starts_over(tmp_path, frame, passes, change):
    # what the first rows do not tell: a value without a code, or that the
    # rest are the same rows
    frame = frame[["a", "b", "x", "row"]][: N // 2]
    if change == "odd values":
        frame = pd.concat([frame, frame.assign(x=frame["x"] + 0.001)])
        frame = pd.concat([frame, frame[:3]], ignore_index=True)
    else:
        frame = pd.concat([frame, frame], ignore_index=True)
    frame["row"] = np.arange(len(frame))
    path = tmp_path / "t.parquet"
    frame.to_parquet(path, index=False, row_group_size=3_000)
    memory = MemoryBudget(700_000 if change == "odd values" else 400_000)
    result = scan(path).distinct("a", "b", "x").collect(memory_budget=memory)
    expected = frame.drop_duplicates(["a", "b", "x"]).reset_index(drop=True)
    tm.assert_frame_equal(result.reset_index(drop=True), expected)
    assert passes == [False]
    assert memory.used == 0


@pytest.mark.parametrize("link", [False, True])
def test_the_file_that_is_written(tmp_path, frame, passes, link):
    # it is no longer there to be read again
    path = target = tmp_path / "t.parquet"
    columns = ["a", "b", "x"]
    frame[columns].to_parquet(path, index=False, row_group_size=3_000)
    if link:
        target = tmp_path / "link.parquet"
        os.link(path, target)
    scan(path).distinct().sink_parquet(target, memory_budget=700_000)
    expected = frame[columns].drop_duplicates().reset_index(drop=True)
    tm.assert_frame_equal(pd.read_parquet(target), expected)
    assert not passes


def test_to_another_file(tmp_path, frame, paths, passes):
    out = tmp_path / "out.parquet"
    query = concat([scan(p) for p in paths]).select("a", "b", "x").distinct()
    query.sink_parquet(out, memory_budget=700_000)
    query.sink_parquet(out, memory_budget=700_000)  # (it is there now)
    expected = frame[["a", "b", "x"]].drop_duplicates().reset_index(drop=True)
    tm.assert_frame_equal(pd.read_parquet(out), expected)
    assert passes == [True, True]


@pytest.mark.parametrize("name", ["packed", "_without"])
def test_an_error(monkeypatch, paths, passes, name):
    # in the first pass, or in the second
    calls = []
    run = getattr(distinct_two_passes, name)

    def fail(*args):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("no luck")
        return run(*args)

    monkeypatch.setattr(distinct_two_passes, name, fail)
    memory = MemoryBudget(700_000)
    with pytest.raises(RuntimeError, match="no luck"):
        scan(paths[0]).distinct("a", "b", "x").collect(memory_budget=memory)
    assert memory.used == 0


def test_rows_not_taken(frame):
    # an error elsewhere, before the first batch or after it
    whole = frame[["a", "b", "x"]].to_dict("series")
    batches = [
        {name: s.to_numpy()[i : i + 5_000] for name, s in whole.items()}
        for i in range(0, N, 5_000)
    ]
    for taken in (0, 1):
        memory = MemoryBudget(10**7)
        rows = distinct_two_passes.distinct_in_two_passes(
            batches[0],
            0.0,
            iter(batches[1:]),
            Again(lambda: iter(batches), N),
            ["a", "b", "x"],
            memory,
        )
        assert memory.used > 0
        for _ in range(taken):
            assert len(next(rows)["a"]) > 4_000
        rows.close()
        assert memory.used == 0
