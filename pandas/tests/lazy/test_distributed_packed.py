"""Rows packed for the way to other partitions come back as they were."""

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")

import pandas as pd
import pandas._testing as tm
from pandas.lazy.distributed import packed as module
from pandas.lazy.distributed.exchange import in_order
from pandas.lazy.distributed.packed import (
    Numbers,
    Texts,
    packed,
    unpacked,
)
from pandas.lazy.distributed.stored import Stored

TEXTS = [
    "str",
    pd.StringDtype("pyarrow"),
    pd.ArrowDtype(pa.string()),
    pd.ArrowDtype(pa.large_string()),
]


def sent(frame, positions=()):
    small, how = packed(frame, 3)
    return Stored(small, positions, how)


@pytest.mark.parametrize("dtype", ["int8", "int16", "int32", "int64", "uint64"])
def test_whole_numbers(dtype):
    info = np.iinfo(dtype)
    for values in (
        [0, 1, 255],
        [info.max - 200, info.max],
        [info.min, info.min + 3],
        [info.min, info.max],
        [5] * 4,
    ):
        values = [v for v in values if v <= info.max]
        frame = pd.DataFrame({"a": np.array(values, dtype=dtype)})
        other = pd.DataFrame({"a": np.array([7, 90], dtype=dtype)})
        result = unpacked([sent(frame), sent(other)], ())
        tm.assert_frame_equal(result, pd.concat([frame, other], ignore_index=True))


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
@pytest.mark.parametrize(
    "times",
    [
        ["1992-01-02", "1969-12-30", "2026-05-01"],
        ["1992-01-02", None, "2026-05-01"],
        ["1992-01-02 10:00", "1992-01-02 10:01"],
        [None, None],
    ],
)
def test_times(unit, times):
    frame = pd.DataFrame({"t": np.array(times, dtype=f"M8[{unit}]")})
    frame["d"] = frame["t"] - np.datetime64("1992-01-01", unit)
    result = unpacked([sent(frame), sent(frame[:1])], ())
    tm.assert_frame_equal(result, pd.concat([frame, frame[:1]], ignore_index=True))


def test_days_are_small():
    days = pd.date_range("1992-01-01", periods=2_400, unit="ns").to_frame(
        index=False, name="t"
    )
    small, how = packed(days, 3)
    assert isinstance(how["t"], Numbers)
    assert small["t"].dtype == np.uint16


@pytest.mark.parametrize("dtype", TEXTS)
def test_texts(dtype):
    one = pd.DataFrame({"t": pd.array(["b", None, "", "b"], dtype=dtype)})
    other = pd.DataFrame({"t": pd.array(["c", "b"], dtype=dtype)})
    missing = pd.DataFrame({"t": pd.array([None, None], dtype=dtype)})
    frames = [one, other, missing, one[:0]]
    parts = [sent(frame) for frame in frames]
    assert isinstance(parts[0].packing["t"], Texts)
    expected = pd.concat(frames, ignore_index=True)
    tm.assert_frame_equal(unpacked(parts, ()), expected)
    # one part sends its texts as they are
    parts[1] = Stored(other)
    tm.assert_frame_equal(unpacked(parts, ()), expected)


def test_texts_past_the_offsets_of_a_chunk():
    how = Texts(pd.ArrowDtype(pa.string()), pa.array(["a" * (1 << 20), "b"]))
    codes = np.zeros(2_100, dtype=np.int8)
    codes[-1] = 1
    result = unpacked([Stored(pd.DataFrame({"t": codes}), (), {"t": how})], ())
    assert result["t"].array._pa_array.num_chunks == 2
    assert result["t"].iloc[-1] == "b"


@pytest.mark.parametrize("dtype", TEXTS)
def test_random_rows_in_order(dtype, monkeypatch):
    rng = np.random.default_rng(3)
    for per_text in (0, 4):
        monkeypatch.setattr(module, "_ROWS_PER_TEXT", per_text)
        frames = []
        where = rng.permutation(900)
        for share in np.split(where, [100, 110, 600]):
            n = len(share)
            texts = np.array(["x", "yy", None, "zürich"], dtype=object)
            frame = pd.DataFrame(
                {
                    "f": rng.normal(size=n),
                    "t": pd.array(texts[rng.integers(0, 4, n)], dtype=dtype),
                    "many": pd.array([str(v) for v in share], dtype=dtype),
                    "i": rng.integers(-5, 10 ** rng.integers(1, 12), n),
                    "c": pd.Categorical.from_codes(rng.integers(-1, 2, n), ["p", "q"]),
                    "m": pd.array(rng.integers(0, 9, n), dtype="Int64"),
                    "b": rng.integers(0, 2, n).astype(bool),
                    "p": np.sort(share) + (1 << 40),
                }
            )
            frames.append(frame)
        result = unpacked([sent(frame, ("p",)) for frame in frames], ("p",))
        tm.assert_frame_equal(result, in_order(frames, ("p",)))


def test_types_that_differ():
    parts = [
        sent(pd.DataFrame({"a": np.array([1, 2], dtype=dtype)}))
        for dtype in ("int64", "int32")
    ]
    with pytest.raises(NotImplementedError, match="disagree about the types of 'a'"):
        unpacked(parts, ())


def test_few_rows_stay(monkeypatch):
    monkeypatch.setattr(module, "MIN_ROWS", 10)
    frame = pd.DataFrame({"a": [1, 2]})
    small, how = packed(frame, 3)
    assert small is frame
    assert not how
