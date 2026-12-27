"""
The numbers given to the texts of a stream (pandas/_libs/lazy_text_join.pyx
``TextIds``), the keys packed from them (pandas/lazy/physical/distinct/seen_keys.py) and
text held as codes (pandas/lazy/physical/text_codes.py).
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm

pa = pytest.importorskip("pyarrow")

from pandas._libs.lazy_text_join import TextIds

from pandas.lazy.backends.arrow.text_keys import text_column
from pandas.lazy.physical.distinct import seen_keys
from pandas.lazy.physical.distinct.seen_keys import (
    NO_KEY,
    pack_plan,
    packed,
    without_key,
)
from pandas.lazy.physical.text_codes import (
    codes_at,
    text_codes,
    texts_at,
)


def _numbers(ids, arr):
    out = np.empty(len(arr), dtype=np.int64)
    ids.ids(text_column(arr), out)
    return out


class TestTextIds:
    @pytest.mark.parametrize("kind", [pa.string(), pa.large_string()])
    def test_one_number_for_each_text(self, kind):
        rng = np.random.default_rng(0)
        pool = ["", "a", "é", "aaaaaaaa", "aaaaaaab", "baaaaaaa", "x" * 5_000]
        pool += [f"text {i}" * (i % 4) for i in range(9_000)]
        ids, known = TextIds(), {}
        for _ in range(12):
            batch = [pool[i] for i in rng.integers(0, len(pool), 4_000)]
            for text, number in zip(
                batch, _numbers(ids, pa.array(batch, kind)).tolist(), strict=True
            ):
                assert known.setdefault(text, number) == number
        assert len(set(known.values())) == len(known) == len(ids)
        assert min(known.values()) >= 0
        assert ids.nbytes >= sum(map(len, known))

    def test_missing_and_slices(self):
        ids = TextIds()
        arr = pa.array(["a", None, "b", "a", None, "c"] * 3)
        whole = _numbers(ids, arr)
        assert (whole == -1).tolist() == [False, True, False, False, True, False] * 3
        tm.assert_numpy_array_equal(_numbers(ids, arr.slice(5, 9)), whole[5:14])
        assert len(ids) == 3
        assert len(_numbers(ids, arr.slice(3, 0))) == 0
        assert _numbers(ids, pa.nulls(3, pa.string())).tolist() == [-1] * 3

    def test_threads(self):
        # (all ask for the same texts at once)
        batches = [
            pa.array([f"t{i % 50_000}" for i in range(k, k + 60_000)])
            for k in range(0, 80_000, 10_000)
        ]
        ids = TextIds()
        with ThreadPoolExecutor(8) as pool:
            numbers = list(pool.map(lambda arr: _numbers(ids, arr), batches))
        assert len(ids) == 50_000
        texts = np.concatenate([arr.to_numpy(zero_copy_only=False) for arr in batches])
        frame = pd.DataFrame({"text": texts, "number": np.concatenate(numbers)})
        assert len(frame.drop_duplicates()) == 50_000
        assert frame["number"].nunique() == 50_000

    def test_close(self):
        # a text has its number for all or for none
        ids = TextIds()
        ids.close()
        assert _numbers(ids, pa.array(["a", None])).tolist() == [-2, -1]
        ids = TextIds()
        first = _numbers(ids, pa.array([f"t{i}" for i in range(5_000)]))
        ids.close()
        again = _numbers(ids, pa.array([f"t{i}" for i in range(4_990, 5_010)] + [None]))
        assert again.tolist() == [*first[-10:].tolist(), *[-2] * 10, -1]
        assert len(ids) == 5_000

    def test_move_out(self):
        ids = TextIds()
        texts = ["", "é", *(f"text {i}" for i in range(900))]
        numbers = _numbers(ids, pa.array(texts))
        sizes = ids.sizes()
        assert sizes[:, 0].sum() == len(texts)
        found = {}
        for r, (n, size) in enumerate(sizes.tolist()):
            ends, data = np.zeros(n, dtype=np.int64), np.empty(size, dtype=np.uint8)
            with pytest.raises(ValueError, match="no room"):
                ids.move_out(r, np.zeros(n + 1, dtype=np.int64), data, 0)
            ids.move_out(r, ends, data, 7)
            parts = np.split(data, ends[:-1] - 7)[:n]
            found.update({64 * i + r: bytes(t).decode() for i, t in enumerate(parts)})
        assert [found[number] for number in numbers.tolist()] == texts
        assert ids.nbytes == len(ids) == 0

    def test_checks(self):
        with pytest.raises(IndexError, match="64"):
            TextIds().move_out(64, np.empty(0, np.int64), np.empty(0, np.uint8), 0)
        with pytest.raises(ValueError, match="fewer rows"):
            TextIds().ids(text_column(pa.array(["a", "b"])), np.empty(1, np.int64))


class TestNumberedKeys:
    def _same(self, first, then):
        """The rows of ``then`` that have a key, and it is one of ``first``."""
        columns = pack_plan({"k": first}, ["k"], numbered=True)
        keys = packed({"k": first}, columns)
        other = packed({"k": then}, columns)
        known = set(map(tuple, keys.tolist()))
        return [k[0] != NO_KEY and k in known for k in map(tuple, other.tolist())]

    @pytest.mark.parametrize(
        "first, then, same",
        [
            (pa.array(["a", None]), pa.array(["b", "a", None]), [0, 1, 1]),
            # codes, whatever the dictionary
            (
                pa.array(["a", "b", None]),
                pa.array(["c", "b", None, "c", "b"]).dictionary_encode(),
                [0, 1, 1, 0, 1],
            ),
            (
                pa.array(["a", "b", "c"]).dictionary_encode(),
                pa.array(["d", "c", "b"]).dictionary_encode().slice(1, 1),
                [1],
            ),
            # numbers without a code of their own
            (
                np.array([0.1234567, np.nan, 0.0]),
                np.array([0.5, np.nan, -0.0, 0.1234567]),
                [0, 1, 1, 1],
            ),
            (np.array([2**64 - 1, 3], "uint64"), np.array([3, 4], "uint64"), [1, 0]),
            # of another type: no key
            (np.array([0.1234567, 1.0]), np.array([1, 2]), [0, 0]),
            # in Arrow a missing value is not a NaN
            (
                pa.array([0.1234567, None]),
                pa.array([float("nan"), None, 0.1234567]),
                [0, 1, 1],
            ),
        ],
    )
    def test_same_values(self, first, then, same):
        assert self._same(first, then) == [bool(x) for x in same]

    def test_wide_columns(self):
        rng = np.random.default_rng(0)
        wide = rng.integers(-(2**62), 2**62, 500)
        frame = pd.DataFrame(
            {"a": wide[rng.integers(0, 500, 9_000)], "b": rng.integers(0, 9, 9_000)}
        )
        frame["c"] = wide[rng.integers(0, 50, 9_000)]
        arrays = {name: frame[name].to_numpy() for name in frame}
        # (one has a word of its own, but not two)
        assert pack_plan(arrays, ["a", "b", "c"]) is None
        columns = pack_plan(arrays, ["a", "b", "c"], numbered=True)
        keys = packed(arrays, columns)
        assert not without_key(keys).any()
        assert [c.alone for c in columns].count(True) == 1
        assert [c.ids is not None for c in columns].count(True) == 1
        codes = frame.groupby(["a", "b", "c"], sort=False).ngroup().to_numpy()
        tm.assert_numpy_array_equal(
            pd.DataFrame(keys).groupby([0, 1], sort=False).ngroup().to_numpy(), codes
        )

    def test_too_many_columns(self):
        texts = pa.array([f"t{i}" for i in range(seen_keys._MAX_TEXTS + 1)])
        arrays = dict.fromkeys("abc", texts)
        assert pack_plan(arrays, ["a", "b"], numbered=True) is not None
        assert pack_plan(arrays, ["a", "b", "c"], numbered=True) is None

    def test_too_many_values(self, monkeypatch):
        # a number too large for its place in the key is no key
        monkeypatch.setattr(seen_keys, "_NUMBERS", 999)
        texts = pa.array([f"t{i}" for i in range(5_000)])
        columns = pack_plan({"k": texts}, ["k"], numbered=True)
        columns = [seen_keys.replace(columns[0], width=999)]
        keys = packed({"k": texts}, columns)
        assert 0 < without_key(keys).sum() < 5_000


@pytest.mark.parametrize("chunked", [False, True])
def test_texts_at(chunked):
    parts = [["b", None, "a", "b"], ["c", "a"], ["b", "é", None]]
    arr = pa.chunked_array([pa.array(p).dictionary_encode() for p in parts])
    texts = [text for part in parts for text in part]
    if not chunked:
        arr, texts = arr.chunk(0), parts[0]
    for rows in (None, [0, 1, 3], [2], list(range(len(texts))), []):
        at = None if rows is None else np.array(rows, dtype=np.int64)
        got = texts_at(arr, at, pa.large_string())
        assert got.type == pa.large_string()
        want = texts if rows is None else [texts[i] for i in rows]
        assert got.to_pylist() == want
        if at is not None:
            assert codes_at(arr, at).to_pylist() == want
    codes = text_codes(arr)
    assert (codes == -1).tolist() == [text is None for text in texts]
    of_code = {}
    for code, text in zip(codes.tolist(), texts, strict=True):
        assert of_code.setdefault(code, text) == text
