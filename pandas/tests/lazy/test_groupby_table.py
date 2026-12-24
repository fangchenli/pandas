"""
Group-bys that add every batch to one table of groups
(pandas/lazy/physical/groupby/table.py).
"""

import numpy as np
import pytest

from pandas._libs.lazy_rows import (
    add_to_groups,
    move_groups,
    rows_by_region,
)

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    scan,
)
from pandas.lazy.backends.budget import MemoryBudget
from pandas.lazy.physical import batching
from pandas.lazy.physical.groupby import (
    stream as groupby_stream,
    table as groupby_table,
)
from pandas.lazy.physical.seen_keys import (
    NO_KEY,
    pack_plan,
    packed,
    unpacked,
)

N = 40_000


def _words(size, width):
    return np.zeros(-(-(size * (width + 1) + 8) // 4), dtype=np.uint32)


class TestKernels:
    def _table(self, size, width, n_regions=2):
        regions = [_words(size, width) for _ in range(n_regions)]
        counts = np.zeros(n_regions, dtype=np.int64)
        sizes = np.full(n_regions, size)
        return regions, sizes, counts, np.full(n_regions, size - 1)

    @pytest.mark.parametrize("n_keys", [5, 700])
    def test_every_step(self, n_keys):
        rng = np.random.default_rng(n_keys)
        n = 5_000
        keys = rng.integers(1, n_keys + 1, n).astype(np.uint64)
        x = np.where(rng.random(n) < 0.1, np.nan, rng.normal(size=n))
        i = rng.integers(-(2**40), 2**40, n)
        width = 8 + 6 * 8 + 4 * 4
        steps = [
            (0, 8, x),
            (4, 16, x),
            (5, 24, x),
            (1, 32, i),
            (6, 40, i),
            (7, 48, i),
            (2, 56, None),
            (3, 60, x),
            (9, 64, np.full(n, 3)),
            (10, 68, np.arange(n) + 7),
        ]
        table = self._table(900, width)
        out = np.empty(n, dtype=np.int64)
        assert add_to_groups(keys, None, *table, 0, 2, width, steps, out) == 0
        # (to larger regions and back out)
        held = []
        for region in table[0]:
            into = _words(1_500, width)
            move_groups(region, 900, into, 1_500, width)
            rows = into[: 1_500 * width // 4].reshape(1_500, -1)
            held.append(rows[rows[:, 0] > 0])
        held = np.concatenate(held)
        held = held[np.argsort(held[:, 0])]
        frame = pd.DataFrame({"k": keys.astype("int64"), "x": x, "i": i})
        frame["row"] = np.arange(n) + 7
        by = frame.groupby("k")
        assert held[:, 0].tolist() == list(by.groups)

        def field(offset, dtype):
            size = np.dtype(dtype).itemsize // 4
            return held[:, offset // 4 : offset // 4 + size].copy().view(dtype).ravel()

        for offset, dtype, expected in [
            (8, "f8", by["x"].sum()),
            (16, "f8", by["x"].min()),
            (24, "f8", by["x"].max()),
            (32, "i8", by["i"].sum()),
            (40, "i8", by["i"].min()),
            (48, "i8", by["i"].max()),
            (56, "u4", by.size()),
            (60, "u4", by["x"].count()),
            (64, "u4", by.size() * 3),
            (68, "u4", by["row"].min()),
        ]:
            got = field(offset, dtype)
            tm.assert_almost_equal(got, expected.to_numpy().astype(dtype))

    def test_no_room(self):
        # a region takes no new key past its number, and goes on with the others
        keys = np.array([*range(1, 60), 5, NO_KEY, 0, 6, 59], dtype=np.uint64)
        table = self._table(16, 12)
        table[3][:] = 8
        out = np.empty(len(keys), dtype=np.int64)
        steps = [(2, 8, None)]
        n = add_to_groups(keys, None, *table, 0, 2, 12, steps, out)
        assert table[2].tolist() == [8, 8]
        left = out[:n]
        assert (np.diff(left) > 0).all()
        assert {60, 61} < set(left)
        assert set(keys[left]).isdisjoint(np.delete(keys, left))
        again = add_to_groups(keys, left.copy(), *table, 0, 2, 12, steps, out)
        tm.assert_numpy_array_equal(out[:again], left)

    @pytest.mark.parametrize("some", [False, True])
    def test_threads_have_all_rows(self, some):
        rng = np.random.default_rng(1)
        keys = rng.integers(0, 2**60, 3_000).astype(np.uint64)
        keys[::50] = NO_KEY
        chosen = np.flatnonzero(rng.random(3_000) < 0.4) + 100 if some else None
        cuts = np.array([0, 3, 4, 8])
        rows = np.empty(3_000 if chosen is None else len(chosen), dtype=np.int64)
        ends = rows_by_region(keys, chosen, 100, cuts, rows)
        expected = np.arange(3_000) + 100 if chosen is None else chosen
        tm.assert_numpy_array_equal(np.sort(rows), expected)
        assert ends[-1] == len(rows)
        whole = np.concatenate([np.ones(100, dtype=np.uint64), keys])
        regions, sizes, counts, most = self._table(5_000, 8, n_regions=8)
        out = np.empty(len(rows), dtype=np.int64)
        for i, mine in enumerate(np.split(rows, ends[:-1])):
            assert (np.diff(mine) > 0).all()
            lo, hi = cuts[i], cuts[i + 1]
            n = add_to_groups(
                whole, mine, regions, sizes, counts, most, lo, hi, 8, [], out
            )
            # (only the rows without a number are left)
            assert (whole[out[:n]] == NO_KEY).all()
            assert n == (0 if i else (whole[rows] == NO_KEY).sum())
        assert counts.sum() == len(np.unique(whole[rows])) - 1

    def test_checks(self):
        keys = np.arange(1, 4, dtype=np.uint64)
        out = np.empty(3, dtype=np.int64)
        regions, sizes, counts, most = self._table(16, 12)

        def add(steps=(), chosen=None, sizes=sizes, most=most, width=12):
            args = (keys, chosen, regions, sizes, counts, most, 0, 2, width)
            add_to_groups(*args, list(steps), out)

        add()
        with pytest.raises(ValueError, match="no step"):
            add([(0, 8, np.ones(3))])  # (past the record)
        with pytest.raises(ValueError, match="no step"):
            add([(11, 8, None)])
        with pytest.raises(ValueError, match="as many rows"):
            add([(9, 8, np.arange(2))])
        with pytest.raises(ValueError, match="without values"):
            add([(9, 8, None)])
        with pytest.raises(ValueError, match="free record"):
            add(most=sizes)
        with pytest.raises(ValueError, match="does not fit"):
            add(sizes=sizes + 1)
        with pytest.raises(ValueError, match="past the last"):
            add(chosen=np.array([0, 3]))
        with pytest.raises(ValueError, match="do not fit"):
            add(width=10)
        with pytest.raises(ValueError, match="do not fit"):
            move_groups(regions[0], 16, _words(16, 12), 16, 12)
        with pytest.raises(ValueError, match="cuts"):
            rows_by_region(keys, None, 0, np.array([0, 3]), out)
        with pytest.raises(ValueError, match="past the last"):
            rows_by_region(keys, np.array([5]), 0, np.array([0, 2]), out[:1])


def test_values_of_keys():
    frame = pd.DataFrame(
        {
            "i": np.array([-5, 3, 2**20, 0], dtype="int32"),
            "x": [0.25, -1.5, 100.75, 3.0],
            "d": pd.to_datetime(["2020-01-01", "1969-05-05", "2100-01-01", None]),
            "b": [True, False, True, True],
            "t": pd.Series(["a", "", None, "bc"], dtype="str"),
            "n": pd.array([1, None, 3, -4], dtype="int64[pyarrow]"),
        }
    )
    arrays = {
        name: s.array._pa_array if name in "tn" else s.to_numpy()
        for name, s in frame.items()
    }
    for names in (["i", "x"], ["d", "b"], ["t", "n", "i"], ["x"]):
        columns = pack_plan(arrays, names)
        keys = packed(arrays, columns, missing_has_key=False)
        has = frame[names].notna().all(axis=1).to_numpy()
        assert ((keys != NO_KEY) == has).all()
        values = unpacked(keys[has], columns, arrays)
        for name in names:
            got, like = values[name], arrays[name]
            assert getattr(got, "type", got.dtype if name not in "tn" else 0) == (
                like.type if name in "tn" else like.dtype
            )
            expected = frame[name][has].tolist()
            assert pd.Series(got).tolist() == expected


@pytest.mark.parametrize("groups", [500, 20_000, 3_000_000])
def test_groups_of(groups):
    rows = 10_000
    found = groups * (1 - np.exp(-rows / groups))
    assert groupby_table.estimated_groups(rows, found) == pytest.approx(
        groups, rel=1e-3
    )
    assert groupby_table.estimated_groups(rows, rows) == np.inf


@pytest.fixture(scope="module")
def frame():
    rng = np.random.default_rng(3)
    t = pd.Series(rng.choice(["one", "two", "three", None], N), dtype="str")
    frame = pd.DataFrame(
        {
            "a": rng.integers(0, 700, N) * 1_000_003,
            "b": rng.integers(-5, 5, N).astype("int32"),
            "x": rng.integers(0, 9_000, N) / 100,
            "t": t,
            "day": pd.Timestamp("2020")
            + pd.to_timedelta(rng.integers(0, 20, N), unit="D"),
            "v": rng.normal(size=N).round(3),
            "i": rng.integers(-99, 99, N),
            "one": np.where(np.arange(N) < N // 2, 1, rng.integers(0, 3, N)),
        }
    )
    frame.loc[rng.random(N) < 0.05, "v"] = np.nan
    frame.loc[rng.random(N) < 0.02, "x"] = np.nan
    return frame


@pytest.fixture(scope="module")
def path(frame, tmp_path_factory):
    path = tmp_path_factory.mktemp("group_table") / "t.parquet"
    frame.to_parquet(path, index=False, row_group_size=2_500)
    return path


@pytest.fixture
def tables(monkeypatch):
    """What happened to tables of groups."""
    monkeypatch.setattr(MemoryBudget, "too_big_to_read_whole", lambda *a: True)
    monkeypatch.setattr(batching, "MIN_STREAM_ROWS", 1_000)
    monkeypatch.setattr(batching, "STREAM_ROWS", 5_000)
    monkeypatch.setattr(groupby_stream, "_MANY_GROUPS", 10)
    done = []

    def noted(cls, name):
        run = getattr(cls, name)

        def note(self, *args):
            out = run(self, *args)
            if name != "start" or out:
                done.append(name)
            return out

        monkeypatch.setattr(cls, name, note)

    noted(groupby_table.GroupTable, "start")
    noted(groupby_stream._Streamed, "_add_others")
    noted(groupby_stream._Streamed, "_end_table")
    return done


AGGS = [
    col("v").sum().alias("s"),
    col("v").mean().alias("m"),
    col("i").min().alias("lo"),
    col("v").max().alias("hi"),
    col("v").count().alias("n"),
    col("i").sum().alias("t_"),
]


@pytest.mark.parametrize("budget", [300_000, 900_000, 10**8])
@pytest.mark.parametrize(
    "keys", [["a", "b"], ["b", "a"], ["a", "t"], ["a", "day"], ["b", "x"], ["a"]]
)
@pytest.mark.parametrize("some", [False, True])
def test_same_groups(frame, path, tables, keys, budget, some):
    def query(table):
        if some:
            table = table.filter(col("i") > -40)
        return table.group_by(*keys).agg(*AGGS)

    memory = MemoryBudget(budget)
    result = query(scan(path)).collect(memory_budget=memory)
    expected = query(frame.lazy()).collect()
    tm.assert_frame_equal(result, expected, rtol=1e-12)
    assert memory.used == 0
    if budget == 10**8:
        assert tables[:1] == ["start"]
        # (rows with a missing key are left)
        missing = frame[keys].isna().any(axis=None)
        assert ("_add_others" in tables[1:]) == missing
        assert memory.spilled_bytes == 0


def test_groups_without_room(frame, path, tables, monkeypatch):
    # the table stays as it is: the other groups go to disk
    monkeypatch.setattr(groupby_table.GroupTable, "_grow", lambda *a: False)
    monkeypatch.setattr(groupby_table, "estimated_groups", lambda *a: 2_000)
    monkeypatch.setattr(groupby_stream, "estimated_groups", lambda *a: 2_000)

    def query(table):
        return table.group_by("a", "b").agg(*AGGS)

    memory = MemoryBudget(700_000)
    result = query(scan(path)).collect(memory_budget=memory)
    tm.assert_frame_equal(result, query(frame.lazy()).collect(), rtol=1e-12)
    assert tables.count("_add_others") > 3
    assert memory.used == 0


@pytest.mark.parametrize("room", [False, True])
def test_batches_of_other_types(tmp_path, tables, room, monkeypatch):
    # a division has whole numbers until a divisor is zero, then floats
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {
            "a": rng.integers(0, 3_000, N) * 7_000_001,
            "b": rng.integers(0, 2, N),
            "i": rng.integers(0, 1_000, N),
            "by": np.where(np.arange(N) == N * 2 // 3, 0, 1),
        }
    )
    path = tmp_path / "t.parquet"
    frame.to_parquet(path, index=False, row_group_size=2_500)
    if not room:
        monkeypatch.setattr(groupby_table.GroupTable, "_grow", lambda *a: False)
        monkeypatch.setattr(groupby_stream, "estimated_groups", lambda *a: 2_000)

    def query(table):
        table = table.with_columns((col("i") // col("by")).alias("q"))
        aggs = [col("q").sum().alias("s"), col("q").max().alias("hi")]
        return table.group_by("a", "b").agg(*aggs)

    memory = MemoryBudget(10**6)
    with np.errstate(divide="ignore", invalid="ignore"):
        result = query(scan(path)).collect(memory_budget=memory)
        expected = query(frame.lazy()).collect()
    tm.assert_frame_equal(result, expected, check_dtype=False)
    assert "_end_table" in tables
    assert room or "_add_others" in tables
    assert memory.used == 0


def test_an_error(path, tables, monkeypatch):
    run = groupby_table.add_to_groups
    calls = []

    def fail(*args):
        calls.append(1)
        if len(calls) == 9:
            raise RuntimeError("no luck")
        return run(*args)

    monkeypatch.setattr(groupby_table, "add_to_groups", fail)
    memory = MemoryBudget(10**7)
    with pytest.raises(RuntimeError, match="no luck"):
        scan(path).group_by("a", "b").agg(*AGGS).collect(memory_budget=memory)
    assert memory.used == 0
