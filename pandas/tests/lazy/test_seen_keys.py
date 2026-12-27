"""
The table of the keys seen that leaves out the repeated rows of a distinct as
its batches are read (pandas/lazy/physical/distinct/seen_keys.py).
"""

import numpy as np
import pyarrow as pa
import pytest

from pandas._libs.lazy_rows import (
    enter_keys,
    pack_column,
    unseen_rows,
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
from pandas.lazy.physical.distinct import (
    seen_keys,
    stream as distinct_stream,
)
from pandas.lazy.physical.distinct.one_table import OneTable
from pandas.lazy.physical.distinct.seen_keys import (
    SeenKeys,
    pack_plan,
    packed,
    unpacked,
    without_key,
)

NOT_SEEN = np.iinfo(np.uint64).max


def _of_words(first, words=1):
    """Keys with ``first`` as their last word; one of two words is 0 in the
    second where the first says that there is none."""
    first = np.asarray(first, dtype=np.uint64)
    if words == 1:
        return first[:, None]
    # (few first words, so that the second tells keys apart)
    kind = first % np.uint64(3) + np.uint64(1)
    return np.stack([np.where(first == NOT_SEEN, NOT_SEEN, kind), first], axis=1)


def _seen(arrays, keys=("k",)):
    return SeenKeys.of(
        arrays, list(keys), lambda size: True, lambda size: None, lambda: False
    )


class TestKernels:
    @pytest.mark.parametrize("words", [1, 2])
    @pytest.mark.parametrize("per_region", [8, 300])
    def test_table(self, per_region, words):
        rng = np.random.default_rng(0)
        held = rng.integers(1, 2**60, 64 * per_region // 2).astype(np.uint64)
        slots = np.zeros((64 * per_region, words), dtype=np.uint64)
        counts = np.zeros(64, dtype=np.int64)
        done = [
            enter_keys(_of_words(held, words), slots, counts, i, i + 16)
            for i in range(0, 64, 16)
        ]
        inside = np.unique(slots[slots[:, 0] > 0, -1])
        assert counts.sum() == len(inside)
        assert np.isin(inside, held).all()
        if all(done):
            tm.assert_numpy_array_equal(inside, np.unique(held))
        else:
            assert per_region == 8  # (a small region is soon too full)
            assert counts.max() == 5
        keys = np.concatenate([held, rng.integers(1, 2**60, 999).astype(np.uint64)])
        out = np.empty(len(keys), dtype=np.int64)
        rows = out[: unseen_rows(_of_words(keys, words), slots, out)]
        tm.assert_numpy_array_equal(rows, np.flatnonzero(~np.isin(keys, inside)))

    @pytest.mark.parametrize("words", [1, 2])
    def test_keys_that_are_none(self, words):
        slots = np.zeros((64 * 8, words), dtype=np.uint64)
        counts = np.zeros(64, dtype=np.int64)
        keys = np.zeros((2, words), dtype=np.uint64)
        keys[1, 0] = NOT_SEEN
        assert enter_keys(keys, slots, counts, 0, 64)
        assert counts.sum() == 0
        assert unseen_rows(keys[1:], slots, np.empty(1, dtype=np.int64)) == 1

    def test_checks(self):
        keys = np.ones((3, 1), dtype=np.uint64)
        slots, counts = np.zeros((64 * 8, 1), np.uint64), np.zeros(64, np.int64)
        with pytest.raises(ValueError, match="do not fit"):
            unseen_rows(keys, np.zeros((64, 2), np.uint64), np.empty(3, np.int64))
        with pytest.raises(ValueError, match="one word or two"):
            enter_keys(np.ones((3, 3), np.uint64), slots, counts, 0, 64)
        with pytest.raises(ValueError, match="do not fit"):
            unseen_rows(keys, slots, np.empty(2, dtype=np.int64))
        with pytest.raises(ValueError, match="do not fit"):
            unseen_rows(keys, slots[:9], np.empty(3, dtype=np.int64))
        with pytest.raises(ValueError, match="do not fit"):
            enter_keys(keys, slots, counts, 3, 65)
        with pytest.raises(ValueError, match="do not fit"):
            enter_keys(keys, slots, counts[:5], 0, 64)
        with pytest.raises(ValueError, match="as many rows"):
            pack_column(np.arange(4), None, True, 1, 1, 0, 9, 1, keys)
        with pytest.raises(ValueError, match="unit"):
            pack_column(np.arange(3), None, True, 1, 0, 0, 9, 1, keys)
        with pytest.raises(ValueError, match="scale"):
            pack_column(np.arange(3), None, True, 0, 1, 0, 9, 1, keys)

    @pytest.mark.parametrize("dtype", ["i4", "i8", "f4", "f8"])
    def test_pack(self, dtype):
        values = np.array([-2, -1, 0, 5, 6], dtype=dtype)
        keys = _of_words(np.ones(5))
        missing = np.array([0, 0, 1, 0, 0], dtype=np.uint8)
        pack_column(values, missing, True, 1, 1, -1, 7, 10, keys)
        expected = np.array([NOT_SEEN, 11, 1, 71, NOT_SEEN], dtype=np.uint64)
        tm.assert_numpy_array_equal(keys, expected[:, None])
        # a key that is none stays so
        pack_column(np.zeros(5, np.int64), None, True, 1, 1, 0, 1, 1, keys)
        expected = np.array([NOT_SEEN, 12, 2, 72, NOT_SEEN], dtype=np.uint64)
        tm.assert_numpy_array_equal(keys, expected[:, None])

    def test_pack_multiples(self):
        values = np.array([-7, -4, 0, 2, 5, 8])
        keys = _of_words(np.ones(6))
        pack_column(values, None, True, 1, 3, -4, 4, 1, keys)
        expected = [NOT_SEEN, 2, NOT_SEEN, 4, 5, NOT_SEEN]
        tm.assert_numpy_array_equal(keys, _of_words(expected))

    @pytest.mark.parametrize("words", [1, 2])
    def test_keys_added(self, words):
        slots = np.zeros((64 * 8, words), dtype=np.uint64)
        counts = np.zeros(64, dtype=np.int64)
        added = np.zeros(5, dtype=np.uint8)
        keys = _of_words([5, 6, 5, 7, 6], words)
        assert enter_keys(keys[1:2], slots, counts, 0, 64)
        assert enter_keys(keys, slots, counts, 0, 64, added)
        tm.assert_numpy_array_equal(added, np.array([1, 0, 0, 1, 0], dtype=np.uint8))
        with pytest.raises(ValueError, match="as many rows"):
            enter_keys(keys, slots, counts, 0, 64, added[1:])

    def test_pack_amounts(self):
        values = np.array([0.07, 0.1 + 0.2, -0.0, 1e300, np.inf, np.nan, 90071.25])
        keys = _of_words(np.ones(len(values)))
        pack_column(values, None, True, 100, 1, 0, 10**8, 1, keys)
        # (0.1 + 0.2 is not 0.3)
        expected = [9, NOT_SEEN, 2, NOT_SEEN, NOT_SEEN, 1, 9007127]
        tm.assert_numpy_array_equal(keys, _of_words(expected))
        keys[:] = 1
        pack_column(values, None, False, 100, 1, 0, 10**8, 1, keys)
        assert keys[5, 0] == NOT_SEEN
        # the same number as an integer has the same key
        whole = np.array([3, 2**62, -(2**63)])
        keys = _of_words(np.ones(3))
        pack_column(whole, None, True, 100, 1, 0, 10**8, 1, keys)
        expected = np.array([302, NOT_SEEN, NOT_SEEN], dtype=np.uint64)
        tm.assert_numpy_array_equal(keys, expected[:, None])


class TestSeenKeys:
    def test_grows(self):
        rng = np.random.default_rng(0)
        k = rng.integers(0, 40_000, 3_000)
        seen, known = _seen({"k": k}), set(k.tolist())
        for _ in range(30):
            k = rng.integers(-9, 40_000, 5_000)
            left, keys = seen.unseen({"k": k, "row": np.arange(5_000)})
            rows = np.flatnonzero([value not in known for value in k.tolist()])
            tm.assert_numpy_array_equal(left["row"], rows)
            tm.assert_numpy_array_equal(left["k"], k[rows])
            assert seen.add(keys, len(k)) or len(known) < 1000
            known.update(k.tolist())

    def test_no_memory_for_a_larger_table(self):
        sizes = [10**5]

        def reserve(size):
            if size > sizes[0]:
                return False
            sizes[0] -= size
            return True

        def release(size):
            sizes[0] += size

        def make_room():
            sizes.append(sizes[0])  # (nothing to give)
            return False

        seen = SeenKeys.of({"k": np.arange(2_000)}, ["k"], reserve, release, make_room)
        k = np.arange(100_000)
        assert seen.add(seen.unseen({"k": k})[1], len(k))
        assert len(sizes) == 2
        left = seen.unseen({"k": k})[0]["k"]
        # some are left in, never one left out that was not added
        assert 80_000 < len(left) <= 98_000
        assert left.min() >= 2_000
        seen.close()
        assert sizes[0] == 10**5
        assert len(seen.unseen({"k": k})[0]["k"]) == len(k)

    def test_gone_when_few_repeat(self, monkeypatch):
        monkeypatch.setattr(seen_keys, "TRIAL_ROWS", 1_000)
        seen = _seen({"k": np.arange(2_000)})
        assert seen.add(seen.unseen({"k": np.arange(1_000)})[1], 1_000)
        assert not seen.add(seen.unseen({"k": np.arange(5_000, 6_000)})[1], 1_000)

    @pytest.mark.parametrize(
        "first, then, n_left",
        [
            # equal whatever the type
            (np.array([1, 2, 3]), np.array([1.0, 2.5, -0.0]), 2),
            (np.array([0.25, 3.0, -0.0]), np.array([3, 0, 4]), 1),
            (np.array([1, 2], "uint64"), np.array([1, 2**64 - 1], "uint64"), 1),
            (np.array([-1, 2]), np.array([2**64 - 1, 2], "uint64"), 1),
            (np.array([np.nan, 1.5]), np.array([np.nan, 1.5]), 0),
            # not compared: a bool is no number, nor are days seconds
            (np.array([1, 0]), np.array([True, False]), 2),
            (np.array([1], "M8[s]"), np.array([1], "M8[ms]"), 1),
            (np.array([1, "NaT"], "M8[s]"), np.array(["NaT", 1], "M8[s]"), 0),
            # in Arrow a missing value is not a NaN
            (pa.array([1.5, None]), pa.array([None, float("nan"), 1.5]), 1),
            (pa.array([1, None]), np.array([1, 2]), 2),
            (pa.array([True, None]), pa.array([False, None, True]), 1),
            # texts that are not known are not one
            (pa.array(["a", None]), pa.array(["a", "b", "c", None]), 2),
            (pa.array(["a"]), pa.array(["a", "b"], pa.large_string()), 1),
            (pa.array([None], pa.string()), pa.array(["a", None]), 1),
        ],
    )
    def test_types(self, first, then, n_left):
        seen = _seen({"k": first})
        left, keys = seen.unseen({"k": then})
        assert len(left["k"]) == len(keys) == n_left

    @pytest.mark.parametrize(
        "values",
        [
            np.array(["a", "b"], dtype=object),
            np.array([1j, 2]),
            pa.array([b"a"]),
        ],
    )
    def test_no_table(self, values):
        assert _seen({"k": values}) is None

    def test_too_wide(self):
        wide = np.array([0, 2**40, 1])
        arrays = {"a": wide, "b": wide, "c": wide, "d": wide // 2**20}
        assert _seen(arrays, ["a", "b", "c"]) is None
        # one may have a word of its own
        for keys, words in [("ad", 1), ("ab", 2), ("abd", 2)]:
            seen = _seen(arrays, list(keys))
            assert seen is not None and seen.words == words

    @pytest.mark.parametrize("missing_has_key", [False, True])
    @pytest.mark.parametrize(
        "values",
        [
            np.array([-(2**63), 2**63 - 1, 0, -1]),
            np.array([2**64 - 1, 0, 2**63, 5], dtype="uint64"),
            np.array([1 / 3, np.nan, np.inf, -np.inf, 0.0]),
            np.array([2.0**60, 2.0**60 + 256, -5]),
            np.array([1 / 3, 1.5, np.nan], dtype="float32"),
            pa.array([2**63 - 1, None, -(2**63), 0]),
            pa.array([1 / 3, None, 5.5]),
            np.array([1, "NaT", 2**62, 6], dtype="M8[ns]"),
        ],
    )
    def test_a_word_of_its_own(self, values, missing_has_key):
        rng = np.random.default_rng(0)
        at = np.concatenate([np.arange(len(values)), rng.integers(0, len(values), 99)])
        small = np.arange(len(at)) % 7
        wide = values.take(pa.array(at)) if isinstance(values, pa.Array) else values[at]
        arrays = {"w": wide, "s": small}
        columns = pack_plan(arrays, ["s", "w"])
        assert columns is not None and [c.alone for c in columns] == [False, True]
        keys = packed(arrays, columns, missing_has_key)
        assert keys.shape == (len(at), 2)
        has = without_key(keys) == 0
        missing = pd.isna(pd.Series(wide)).to_numpy()
        assert (has == (missing_has_key | ~missing)).all()
        codes = pd.DataFrame({"w": pd.factorize(at)[0], "s": small})[has]
        expected = codes.groupby(["w", "s"], sort=False).ngroup().to_numpy()
        texts = [str(key) for key in keys[has].tolist()]
        tm.assert_numpy_array_equal(pd.factorize(np.array(texts))[0], expected)
        if missing_has_key:
            return
        back = unpacked([keys[has, 0], keys[has, 1]], columns, arrays)
        for name, got in back.items():
            like = arrays[name]
            if isinstance(like, pa.Array):
                assert got.equals(like.filter(pa.array(has)))
            else:
                tm.assert_numpy_array_equal(got, like[has])

    def test_other_values_in_a_word(self):
        first = {"w": np.array([1 / 3, -0.0, np.nan, 7.0]), "s": np.arange(4)}
        seen = _seen(first, ["w", "s"])
        assert seen.words == 2
        then = {"w": np.array([1 / 3, 0.0, np.nan, 1e300]), "s": np.arange(4)}
        left, keys = seen.unseen(then)
        assert left["s"].tolist() == [3]
        assert seen.add(keys, 4)
        assert len(seen.unseen(then)[1]) == 0
        # whole numbers have other bits, and no key here
        left, keys = seen.unseen({"w": np.array([7]), "s": np.array([3])})
        assert without_key(keys).tolist() == [True]

    def test_multiples(self):
        # days in microseconds take 48 bits for ten years
        days = np.arange("2020", 3_000, dtype="M8[D]").astype("M8[us]")
        second = np.timedelta64(1, "s")
        other = np.arange(3_000) * 1_000_000_007 - 2**40
        # (and beside a number that has a word of its own)
        wide = np.arange(3_000) * 2**50
        first = {"a": days, "b": other, "c": np.arange(3_000), "d": wide}
        seen = _seen(first, ["a", "b", "c", "d"])
        assert len(seen.unseen(first)[1]) == 0
        then = {
            "a": np.array([days[5], days[5] + second, days[-1] + 86_400 * second]),
            "b": np.array([other[5], other[5], other[5]]),
            "c": np.array([5, 5, 5]),
            "d": wide[[5, 5, 5]],
        }
        left, keys = seen.unseen(then)
        tm.assert_numpy_array_equal(left["a"], then["a"][1:])
        assert without_key(keys).tolist() == [True, False]

    def test_many_texts(self, monkeypatch):
        monkeypatch.setattr(seen_keys, "_MAX_TEXTS", 3)
        assert _seen({"k": pa.array(list("abca"))}) is not None
        assert _seen({"k": pa.array(list("abcd"))}) is None
        assert _seen({"k": pa.array(["a"] * 20 + list("abcd"))}) is None

    def test_two_columns(self):
        rng = np.random.default_rng(3)

        def batch(n):
            return {
                "a": rng.integers(-5, 90, n),
                "b": pa.array(rng.choice(["x", "yy", None], n)),
                "c": rng.integers(0, 40, n) / 100,
            }

        first, then = batch(4_000), batch(9_000)
        left, _ = _seen(first, ["a", "b", "c"]).unseen(then)
        first, then = pd.DataFrame(first), pd.DataFrame(then)
        rows = then.merge(first.drop_duplicates(), how="left", indicator=True)
        expected = then[(rows["_merge"] == "left_only").to_numpy()]
        assert 1_000 < len(expected) < 8_000
        tm.assert_frame_equal(pd.DataFrame(left), expected.reset_index(drop=True))


@pytest.fixture
def seen_used(monkeypatch):
    """The rows left out of the batches, and small batches."""
    left_out = []
    unseen = SeenKeys.unseen

    def counted(self, arrays):
        rows, keys = unseen(self, arrays)
        left_out.append(len(next(iter(arrays.values()))) - len(keys))
        return rows, keys

    monkeypatch.setattr(SeenKeys, "unseen", counted)
    # (the way for what one table in memory does not take)
    monkeypatch.setattr(OneTable, "of", lambda *a: None)
    monkeypatch.setattr(MemoryBudget, "too_big_to_read_whole", lambda *a: True)
    monkeypatch.setattr(distinct_stream, "_FEW", 100)
    monkeypatch.setattr(distinct_stream, "_SAMPLE_ROWS", 4_000)
    monkeypatch.setattr(batching, "MIN_STREAM_ROWS", 1_000)
    monkeypatch.setattr(batching, "STREAM_ROWS", 2_000)
    return left_out


QUERIES = {
    "all": lambda t: t.select("a", "b").distinct(),
    "subset": lambda t: t.distinct("a", "b"),
    "amounts": lambda t: t.select("a", "x").distinct(),
    "text": lambda t: t.distinct("t", "a"),
    "no order": lambda t: t.select("a", "b").distinct().sort("a", "b"),
    "counted": lambda t: t.distinct("a", "b").agg(col("row").sum().alias("s")),
    "after a filter": lambda t: t.filter(col("row") % 3 > 0).distinct("a", "b"),
}


@pytest.mark.parametrize("budget", [60_000, 300_000, 700_000])
@pytest.mark.parametrize("query", QUERIES)
def test_distinct_of_files(tmp_path, seen_used, query, budget):
    rng = np.random.default_rng(5)
    n = 40_000
    frame = pd.DataFrame(
        {
            "a": rng.integers(0, 200, n),
            "b": rng.integers(0, 30, n).astype("int32"),
            "x": rng.integers(0, 5_000, n) // 100 / 100,
            "t": rng.choice(["one", "two", "three", None], n),
            "row": np.arange(n),
        }
    ).astype({"t": "str"})
    paths = [tmp_path / "1.parquet", tmp_path / "2.parquet"]
    frame[: n // 2].to_parquet(paths[0], index=False, row_group_size=2_000)
    frame[n // 2 :].to_parquet(paths[1], index=False, row_group_size=2_000)
    memory = MemoryBudget(budget)
    result = QUERIES[query](concat([scan(p) for p in paths]))
    result = result.collect(memory_budget=memory).reset_index(drop=True)
    expected = QUERIES[query](frame.lazy()).collect().reset_index(drop=True)
    tm.assert_frame_equal(result, expected)
    assert memory.used == 0
    # (the smallest has no room for a table)
    assert sum(seen_used) > n // 4 or budget == 60_000


def test_not_over_a_sort(tmp_path, seen_used):
    # a later row may be the first by the sort's keys
    rng = np.random.default_rng(5)
    n = 40_000
    frame = pd.DataFrame({"k": rng.integers(0, 3_000, n), "row": np.arange(n)[::-1]})
    frame.to_parquet(tmp_path / "1.parquet", index=False, row_group_size=2_000)
    query = scan(tmp_path / "1.parquet").sort("row").distinct("k")
    result = query.collect(memory_budget=200_000).reset_index(drop=True)
    expected = frame[::-1].drop_duplicates("k").reset_index(drop=True)
    tm.assert_frame_equal(result, expected)
    assert not seen_used
