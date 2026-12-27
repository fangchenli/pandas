"""
Rows held in parts, in memory and on disk (pandas/lazy/physical/partitions.py):
whole numbers in half the space until a value needs all of it, and batches
that several threads put in order.
"""

from concurrent.futures import ThreadPoolExecutor
import sys
import threading

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pandas._libs.lazy_rows import (
    float_hashes,
    range_parts,
)

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    scan,
)
from pandas.lazy.backends.budget import (
    MemoryBudget,
    parse_size,
)
from pandas.lazy.physical import (
    batching,
    by_parts,
)
from pandas.lazy.physical.distinct import stream as distinct_stream
from pandas.lazy.physical.partitions import (
    InTurn,
    Partitions,
    key_hashes,
)

BIG = 1 << 40


def _batch(start, n, values):
    at = np.arange(start, start + n)
    return {
        "k": at % 97,
        "v": values(at),
        "small": (at % 5).astype(np.int32),
        "f": at / 4,
        "s": pa.array([None if x % 11 == 3 else f"t{x}" for x in at.tolist()]),
        "row": at,
    }


# The int64 column "v" of three batches one after the other
VALUES = {
    "narrow": [lambda x: x - 500] * 3,
    "wide": [lambda x: x + BIG] * 3,
    "wide later": [lambda x: x, lambda x: x + BIG, lambda x: -x],
    "narrow later": [lambda x: x - BIG, lambda x: x, lambda x: x],
    "limits": [
        lambda x: np.where(x % 2, 2**31 - 1, -(2**31)),
        lambda x: np.where(x % 2, 2**31, 0),
        lambda x: np.where(x % 2, 0, -(2**31) - 1),
    ],
}


def _whole(pieces):
    return {
        name: np.concatenate(
            [
                np.asarray(p[name].to_pylist() if name == "s" else p[name])
                for p in pieces
            ]
        )
        for name in pieces[0]
    }


@pytest.mark.parametrize("disk_after", [0, 1, 2, None])
@pytest.mark.parametrize("values", VALUES)
def test_rows_come_back(values, disk_after, tmp_path):
    parts = Partitions(["k"], 0, "x", n_parts=64)
    batches = [_batch(i * 1_000, 1_000, f) for i, f in enumerate(VALUES[values])]
    for i, batch in enumerate(batches):
        if i == disk_after:
            parts.to_disk(tmp_path)
        parts.write(batch)
    whole = _whole(batches)
    part_of = (key_hashes(whole | {"s": pa.array(whole["s"])}, ["k"]) >> 58).astype(int)
    for i in range(64):
        rows = part_of == i
        got = parts.read(i)
        pieces = list(parts.batches(i, 7))
        if not rows.any():
            assert not got and not pieces
            continue
        for found in (got, _whole(pieces)):
            for name, column in whole.items():
                found_in = np.asarray(
                    found[name].to_pylist()
                    if hasattr(found[name], "to_pylist")
                    else found[name]
                )
                tm.assert_numpy_array_equal(found_in, column[rows])
        assert got["v"].dtype == np.int64
        assert got["small"].dtype == np.int32
        # the size is that of the rows as they are read
        assert parts.sizes[i] >= rows.sum() * 5 * 7
        assert parts.stored[i] <= parts.sizes[i]
        parts.remove(i)
        assert parts.read(i) == {}
    assert not list(tmp_path.iterdir())


def test_whole_numbers_take_half(tmp_path):
    parts = Partitions(["k"], 0, "x")
    n = 10_000
    placed = parts.placed({"k": np.arange(n), "wide": np.arange(n) + BIG})
    assert placed.stored == n * 12
    parts.append(placed)
    assert sum(parts.stored) == n * 12
    assert sum(parts.sizes) == n * 16


@pytest.mark.parametrize("values", ["narrow", "wide later", "limits"])
def test_reduce(values):
    parts = Partitions(["k"], 0, "x")
    batches = [_batch(i * 1_000, 1_000, f) for i, f in enumerate(VALUES[values])]
    for batch in batches:
        parts.write(batch)

    def half(rows):
        return {name: arr[::2] for name, arr in rows.items()}

    for i in range(64):
        before = parts.read(i)
        parts.reduce(i, half)
        after = parts.read(i)
        if not before:
            assert not after
            continue
        assert before.keys() == after.keys()
        for name in ("k", "v", "small", "row"):
            tm.assert_numpy_array_equal(after[name], before[name][::2])
        parts.write(batches[0])


class TestInTurn:
    def test_order_and_limit(self):
        taken = []
        running = []
        most = []
        lock = threading.Lock()

        def task(i):
            with lock:
                running.append(i)
                most.append(len(running))
            with lock:
                running.remove(i)
            return i

        turn = InTurn(taken.append, 3)
        for i in range(60):
            turn.submit(1, lambda i=i: task(i))
        turn.finish()
        assert taken == list(range(60))
        assert max(most) <= 3

    def test_larger_than_the_limit(self):
        taken = []
        turn = InTurn(taken.append, 3)
        for i in range(4):
            turn.submit(100, lambda i=i: i)
            assert len(taken) == i
        turn.finish()
        assert taken == [0, 1, 2, 3]

    def test_error(self):
        def fail():
            raise RuntimeError("placing")

        taken = []
        turn = InTurn(taken.append, None)
        turn.submit(1, lambda: 0)
        turn.submit(1, fail)
        with pytest.raises(RuntimeError, match="placing"):
            turn.finish()
        assert taken == [0]


class TestRangeParts:
    @pytest.mark.parametrize(
        "low, width", [(0, 1), (0, 10), (-500, 7), (-(2**62), 2**55), (2**61, 3)]
    )
    def test_rising_and_even(self, low, width):
        n = 64
        values = low + np.linspace(-1, n * width, 5_000).astype(np.int64)
        got = range_parts(values, low, width, n)
        assert (np.diff(got[np.argsort(values, kind="stable")]) >= 0).all()
        assert got.min() == 0
        assert got.max() == n - 1
        expected = np.clip((values - low) // width, 0, n - 1)
        # (a value next to a bound may go to the part beside it)
        assert np.abs(got - expected).max() <= 1

    def test_extremes(self):
        info = np.iinfo(np.int64)
        values = np.array([info.min, -1, 0, 1, info.max])
        got = range_parts(values, 0, 1, 64)
        assert got.tolist() == [0, 0, 0, 1, 63]
        assert len(range_parts(values[:0], 0, 1, 64)) == 0

    def test_strided(self):
        values = np.arange(20)
        tm.assert_numpy_array_equal(
            range_parts(values[::2], 0, 4, 5), range_parts(values[::2].copy(), 0, 4, 5)
        )

    @pytest.mark.parametrize("width, n", [(0, 4), (-1, 4), (3, 0)])
    def test_no_parts(self, width, n):
        with pytest.raises(ValueError, match="no values"):
            range_parts(np.arange(3), 0, width, n)


@pytest.fixture
def files(tmp_path):
    """Two tables whose keys and values outgrow int32 in a later row group."""
    rng = np.random.default_rng(7)
    n = 40_000
    k = rng.integers(0, 5_000, n)
    k[n // 2 :] += BIG
    left = pd.DataFrame({"k": k, "v": np.arange(n), "w": rng.integers(0, 9, n)})
    left.loc[n * 3 // 4 :, "w"] -= BIG
    keys = np.unique(k)
    right = pd.DataFrame({"k": keys, "r": np.arange(len(keys)) * (BIG // 4_000)})
    out = []
    for name, frame in {"left": left, "right": right}.items():
        out.append(str(tmp_path / f"{name}.parquet"))
        pq.write_table(
            pa.Table.from_pandas(frame, preserve_index=False),
            out[-1],
            row_group_size=len(frame) // 10,
        )
    return left, right, *out


QUERIES = {
    "distinct": lambda a, b: a.select("k", "w").distinct(),
    "window": lambda a, b: a.with_columns(col("w").sum().over("k").alias("s")),
    "inner join": lambda a, b: (
        a.join(b, on="k", how="inner").group_by("k").agg(col("r").sum().alias("x"))
    ),
    "left join": lambda a, b: a.join(b, on="k", how="left"),
    "outer join": lambda a, b: a.join(b, on="k", how="outer"),
    "median": lambda a, b: a.group_by("k").agg(col("w").median().alias("m")),
}


@pytest.mark.parametrize("budget", ["150KB", "600KB", "3MB"])
@pytest.mark.parametrize("query", QUERIES)
def test_values_outgrow_int32(files, query, budget, tmp_path, monkeypatch):
    monkeypatch.setattr(batching, "MIN_STREAM_ROWS", 2_000)
    monkeypatch.setattr(distinct_stream, "_SAMPLE_ROWS", 4_000)
    monkeypatch.setattr(by_parts, "_SMALL_PART", 1 << 14)
    left, right, left_path, right_path = files
    expected = QUERIES[query](left.lazy(), right.lazy()).collect()
    memory = MemoryBudget(parse_size(budget))
    out = tmp_path / "out.parquet"
    with tm.assert_produces_warning(None, raise_on_extra_warnings=False):
        QUERIES[query](scan(left_path), scan(right_path)).sink_parquet(
            out, memory_budget=memory
        )
    got = pd.read_parquet(out)
    by = list(got.columns)
    if query in {"left join", "median"}:
        got = got.sort_values(by, ignore_index=True)
        expected = expected.sort_values(by, ignore_index=True)
    tm.assert_frame_equal(got, expected.reset_index(drop=True))
    assert memory.used == 0


# A column "v" that is whole numbers in some batches, floats in others
KINDS = {
    "whole first": [lambda x: x, lambda x: x / 4, lambda x: x + BIG],
    "whole last": [lambda x: x / 3, lambda x: np.where(x % 9, x, np.inf), lambda x: x],
    "missing": [lambda x: x, lambda x: np.where(x % 5, np.nan, 1.0), lambda x: -x],
    "small": [lambda x: (x % 7).astype(np.int8), lambda x: x, lambda x: x / 2],
}


@pytest.mark.parametrize("disk_after", [0, 1, 2, None])
@pytest.mark.parametrize("values", KINDS)
def test_whole_numbers_and_floats(values, disk_after, tmp_path):
    parts = Partitions(["v"], 0, "x")
    batches = [_batch(i * 1_000, 1_000, f) for i, f in enumerate(KINDS[values])]
    for i, batch in enumerate(batches):
        if i == disk_after:
            parts.to_disk(tmp_path)
        parts.write(batch)
    whole = np.concatenate([b["v"] for b in batches])
    assert whole.dtype == np.float64
    # equal values have one part, whatever type their batch has
    part_of = (key_hashes({"v": whole}, ["v"]) >> 58).astype(int)
    for i in range(64):
        for found in (parts.read(i), *parts.batches(i, 1 << 20)):
            if found:
                tm.assert_numpy_array_equal(found["v"], whole[part_of == i])
        parts.remove(i)


@pytest.mark.parametrize("disk_after", [0, 1, 2, None])
@pytest.mark.parametrize("arrow_in", [[0], [1], [1, 3], [0, 2]])
def test_numpy_and_arrow_batches_of_a_column(arrow_in, disk_after, tmp_path):
    parts = Partitions(["k"], 0, "x")
    for i in range(4):
        k = np.arange(i * 1_000, (i + 1) * 1_000)
        n = pa.array(k * 3) if i in arrow_in else k * 3
        if i == disk_after:
            parts.to_disk(tmp_path)
        parts.write({"k": k, "n": n})
    keys = []
    for i in range(64):
        for found in (parts.read(i), *parts.batches(i, 1 << 20)):
            if found:
                assert np.array_equal(np.asarray(found["n"]), found["k"] * 3)
        keys.append(parts.read(i).get("k", []))
        parts.remove(i)
    assert sorted(np.concatenate(keys)) == list(range(4_000))


def test_float_hashes():
    whole = np.array([0, 1, -1, 5, 2**31, 2**53, -(2**63)])
    floats = np.array([-0.0, 0.5, np.nan, np.inf, -np.inf, 2.0**63, 1e300])
    of_whole = key_hashes({"k": whole}, ["k"])
    tm.assert_numpy_array_equal(key_hashes({"k": whole.astype(float)}, ["k"]), of_whole)
    of_floats = key_hashes({"k": floats}, ["k"])
    assert of_floats[0] == of_whole[0]
    assert len({*of_floats[1:], *of_whole}) == len(floats) - 1 + len(whole)
    missing = pa.array([None, 1.0])
    assert key_hashes({"k": missing}, ["k"])[0] == of_floats[2]
    with pytest.raises(ValueError, match="as many rows"):
        float_hashes(floats, 0, np.empty(2, np.uint64))


def test_parts_reduced_side_by_side():
    # The types of the columns were changed by one thread while another went
    # through them: "dictionary changed size during iteration"
    columns = range(40)
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        for repeat in range(20):
            parts = Partitions([], 0, "x")
            batches = [
                {
                    f"c{j}": np.arange(5) + BIG * ((i * 7 + j) % 64 != repeat)
                    for j in columns
                }
                for i in range(64)
            ]
            for i, batch in enumerate(batches):
                parts.write_part(i, batch)
            with ThreadPoolExecutor(8) as pool:
                list(
                    pool.map(
                        lambda i: parts.reduce(i, lambda rows: rows, in_place=False),
                        range(64),
                    )
                )
            for i in range(0, 64, 9):
                found = parts.read(i)
                for name, column in batches[i].items():
                    tm.assert_numpy_array_equal(found[name], column)
    finally:
        sys.setswitchinterval(interval)
