"""The selection kernels give the same rows through their vector
implementation (pandas/_libs/simd/lazy_select.cpp, used where the CPU has
it) and through their portable loops, and both match NumPy."""

import operator

import numpy as np
import pytest

from pandas._libs import lazy_fused_agg as kernels

import pandas._testing as tm

NAT = np.iinfo(np.int64).min
OPS = [
    operator.lt,
    operator.le,
    operator.gt,
    operator.ge,
    operator.eq,
    operator.ne,
]
# around one vector (8 rows), one chunk (4096 rows), and neither
SIZES = [0, 1, 7, 8, 9, 63, 4095, 4096, 4097, 9001]


@pytest.fixture(params=[True, False], ids=["simd", "portable"])
def simd(request):
    if request.param and not kernels.simd_available():
        pytest.skip("no vector selection kernels for this CPU")
    before = kernels.use_simd(request.param)
    yield request.param
    kernels.use_simd(before)


def _bounds(rng, n):
    start = int(rng.integers(0, n + 1))
    end = int(rng.integers(start, n + 1))
    return start, end


def _expected(keep, start, end):
    return (np.flatnonzero(keep[start:end]) + start).astype(np.intp)


def test_use_simd_switch():
    before = kernels.use_simd()
    try:
        assert kernels.use_simd(False) == before
        assert kernels.use_simd() is False
        kernels.use_simd(True)
        assert kernels.use_simd() == kernels.simd_available()
    finally:
        kernels.use_simd(before)


@pytest.mark.parametrize("n", SIZES)
def test_range_rows_i8(simd, n):
    rng = np.random.default_rng(n)
    vals = rng.integers(-5, 6, n)
    codes = rng.integers(0, 256, n).astype(np.uint8)
    table = (rng.random(256) < 0.5).astype(np.uint8)
    for _ in range(6):
        start, end = _bounds(rng, n)
        lo, hi = sorted(rng.integers(-6, 7, 2).tolist())
        keep = (vals >= lo) & (vals <= hi)
        out = np.empty(end - start, dtype=np.intp)
        k = kernels.range_rows_i8(vals, start, end, lo, hi, out)
        tm.assert_numpy_array_equal(out[:k], _expected(keep, start, end))
        k = kernels.range_code_rows_i8(vals, start, end, lo, hi, codes, table, out)
        keep &= table[codes].astype(bool)
        tm.assert_numpy_array_equal(out[:k], _expected(keep, start, end))


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("lo_strict", [False, True])
@pytest.mark.parametrize("hi_strict", [False, True])
def test_range_rows_f8(simd, n, lo_strict, hi_strict):
    rng = np.random.default_rng(n)
    vals = rng.integers(-5, 6, n).astype(np.float64)
    vals[rng.random(n) < 0.1] = np.nan
    codes = rng.integers(0, 256, n).astype(np.uint8)
    table = (rng.random(256) < 0.5).astype(np.uint8)
    for _ in range(4):
        start, end = _bounds(rng, n)
        lo, hi = sorted(rng.integers(-6, 7, 2).astype(np.float64).tolist())
        if rng.random() < 0.2:
            lo = -np.inf
        if rng.random() < 0.2:
            hi = np.inf
        keep = (vals > lo if lo_strict else vals >= lo) & (
            vals < hi if hi_strict else vals <= hi
        )
        out = np.empty(end - start, dtype=np.intp)
        k = kernels.range_rows_f8(vals, start, end, lo, hi, lo_strict, hi_strict, out)
        tm.assert_numpy_array_equal(out[:k], _expected(keep, start, end))
        k = kernels.range_code_rows_f8(
            vals, start, end, lo, hi, lo_strict, hi_strict, codes, table, out
        )
        keep &= table[codes].astype(bool)
        tm.assert_numpy_array_equal(out[:k], _expected(keep, start, end))


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("op", range(6))
@pytest.mark.parametrize("nat", [False, True])
def test_compare_rows_i8(simd, n, op, nat):
    rng = np.random.default_rng(n + op)
    a = rng.integers(-3, 4, n)
    b = rng.integers(-3, 4, n)
    if nat:
        a[rng.random(n) < 0.1] = NAT
        b[rng.random(n) < 0.1] = NAT
        keep = OPS[op](a.view("M8[ns]"), b.view("M8[ns]"))
    else:
        keep = OPS[op](a, b)
    for _ in range(3):
        start, end = _bounds(rng, n)
        want = _expected(keep, start, end)
        assert kernels.compare_count_i8(a, b, start, end, op, nat) == len(want)
        # exactly its rows and nothing beside them: threads fill
        # neighbouring ranges of one output
        at = int(rng.integers(0, 4))
        out = np.full(at + len(want) + 3, -7, dtype=np.intp)
        k = kernels.compare_rows_i8(a, b, start, end, op, nat, out, at)
        assert k == len(want)
        tm.assert_numpy_array_equal(out[at : at + k], want)
        assert (out[:at] == -7).all()
        assert (out[at + k :] == -7).all()


def test_compare_rows_out_too_short(simd):
    a = np.arange(5000, dtype=np.int64)
    b = a + 1
    out = np.empty(4999, dtype=np.intp)
    with pytest.raises(ValueError, match="out is too short"):
        kernels.compare_rows_i8(a, b, 0, 5000, 0, False, out, 0)


def test_range_rows_rejects_bad_bounds(simd):
    vals = np.arange(100, dtype=np.int64)
    with pytest.raises(ValueError, match="do not fit"):
        kernels.range_rows_i8(vals, 0, 101, 0, 5, np.empty(101, dtype=np.intp))
    with pytest.raises(ValueError, match="do not fit"):
        kernels.range_rows_i8(vals, 0, 100, 0, 5, np.empty(99, dtype=np.intp))
    with pytest.raises(ValueError, match="too short"):
        kernels.range_code_rows_i8(
            vals,
            0,
            100,
            0,
            5,
            np.zeros(99, dtype=np.uint8),
            np.ones(256, dtype=np.uint8),
            np.empty(100, dtype=np.intp),
        )
