"""Lengths in characters of UTF-8 strings (``lazy_string.utf8_char_lengths``)
at every vector level this CPU has, against Python's own lengths: rows of
every width around the kernel's 64-byte blocks and 1,024-block stretches,
any row range, and buffers that end right after the last row."""

import numpy as np
import pyarrow as pa
import pytest

from pandas._libs import (
    lazy_fused_agg,
    lazy_string,
)

PIECES = ["a", "é", "日本", "😀", "abcdefgh", "ü" * 9, "", "x" * 70, "é" * 40]


@pytest.fixture(params=[2, 1, 0], ids=["avx512", "avx2-or-neon", "baseline"])
def level(request):
    level = request.param
    if level > lazy_fused_agg.simd_level():
        pytest.skip("this CPU has no such vector implementation")
    before = lazy_fused_agg.simd_level(level)
    yield level
    lazy_fused_agg.simd_level(before)


def _buffers(values, tail=0):
    """Offsets and bytes of ``values``, with ``tail`` bytes past the last
    row (0: the buffer ends at the last row)."""
    arr = pa.array(values, type=pa.large_string())
    offsets = np.frombuffer(arr.buffers()[1], np.int64)[: len(arr) + 1]
    raw = arr.buffers()[2]
    data = np.frombuffer(raw, np.uint8) if raw is not None else np.zeros(0, np.uint8)
    end = int(offsets[-1])
    data = np.concatenate([data[:end], np.full(tail, 0x80, np.uint8)])
    return offsets, data


@pytest.mark.parametrize("seed", range(40))
def test_random_rows_match_python(level, seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 400))
    values = ["".join(rng.choice(PIECES, int(rng.integers(0, 14)))) for _ in range(n)]
    offsets, data = _buffers(values, tail=int(rng.integers(0, 3)))
    out = np.full(n, -7, np.int64)
    lo = int(rng.integers(0, n))
    hi = int(rng.integers(lo, n + 1))
    lazy_string.utf8_char_lengths(offsets, data, lo, hi, out)
    assert out[lo:hi].tolist() == [len(v) for v in values[lo:hi]]
    # nothing outside the rows asked for is written
    assert (out[:lo] == -7).all()
    assert (out[hi:] == -7).all()


@pytest.mark.parametrize("width", [0, 1, 63, 64, 65, 127, 128, 129])
def test_rows_around_block_edges(level, width):
    # every row starts at a different place in its block
    values = [("é" * (width + k))[: width + k] for k in range(70)]
    offsets, data = _buffers(values)
    out = np.empty(len(values), np.int64)
    lazy_string.utf8_char_lengths(offsets, data, 0, len(values), out)
    assert out.tolist() == [len(v) for v in values]


def test_rows_over_many_stretches(level):
    # more than 1,024 blocks of 64 bytes, and a row longer than a stretch
    values = ["ab😀é" * 5] * 5000 + ["日" * 30000] + ["", "z"]
    offsets, data = _buffers(values)
    out = np.empty(len(values), np.int64)
    lazy_string.utf8_char_lengths(offsets, data, 0, len(values), out)
    assert out.tolist() == [len(v) for v in values]


def test_empty_rows_and_empty_buffer(level):
    offsets = np.zeros(4, np.int64)
    out = np.full(3, -1, np.int64)
    lazy_string.utf8_char_lengths(offsets, np.zeros(0, np.uint8), 0, 3, out)
    assert out.tolist() == [0, 0, 0]


def test_rows_outside_the_buffer_are_refused():
    offsets = np.array([0, 3, 9], np.int64)
    out = np.empty(2, np.int64)
    with pytest.raises(ValueError, match="rows do not fit"):
        lazy_string.utf8_char_lengths(offsets, np.zeros(5, np.uint8), 0, 2, out)
    with pytest.raises(ValueError, match="rows do not fit"):
        lazy_string.utf8_char_lengths(offsets, np.zeros(9, np.uint8), 0, 3, out)


def test_offsets_that_step_down_are_refused(level):
    offsets = np.array([0, 3, 2, 5], np.int64)
    out = np.empty(3, np.int64)
    with pytest.raises(ValueError, match="step down"):
        lazy_string.utf8_char_lengths(offsets, np.zeros(5, np.uint8), 0, 3, out)
