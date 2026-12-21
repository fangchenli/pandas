"""The selection kernels give the same rows through their vector
implementation (pandas/_libs/simd/lazy_select.cpp, used where the CPU has
it) and through their portable loops, and both match NumPy."""

import operator

import numpy as np
import pytest

import pandas._testing as tm
from pandas._libs import lazy_fused_agg as kernels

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
SIZES = [0, 1, 7, 8, 9, 15, 16, 17, 63, 4095, 4096, 4097, 9001]


@pytest.fixture(params=[2, 1, 0], ids=["avx512", "avx2-or-neon", "portable"])
def simd(request):
    """Every implementation of the kernels this CPU has: AVX-512F, AVX2
    (also run on an AVX-512 machine, by limiting the level) or NEON, and
    the loops."""
    level = request.param
    if level > kernels.simd_level():
        pytest.skip("this CPU has no such vector implementation")
    before = kernels.simd_level(level)
    yield level
    kernels.simd_level(before)


def test_simd_level_switch():
    found = kernels.simd_level()
    try:
        assert kernels.simd_level(0) == found
        assert kernels.simd_level() == 0
        assert kernels.use_simd() is False
        # a level the CPU lacks is never used
        kernels.simd_level(9)
        assert kernels.simd_level() == found
        assert kernels.use_simd() == (found != 0)
    finally:
        kernels.simd_level(found)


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


@pytest.mark.parametrize("n", [0, 5, 31, 32, 33, 100, 4097])
@pytest.mark.parametrize("listed", [False, True])
def test_morsel_range_sel(simd, n, listed):
    # the join chains' range tests: a range of rows, or the rows a
    # selection vector lists (narrowed in place when out is the vector)
    from pandas._libs import lazy_morsel

    rng = np.random.default_rng(n)
    size = 2 * n + 3
    ints = rng.integers(-5, 6, size)
    floats = ints.astype(np.float64)
    floats[rng.random(size) < 0.1] = np.nan
    if listed:
        sel = np.sort(rng.choice(size, n, replace=False)).astype(np.intp)
        lo = 0
        rows = sel
    else:
        sel = None
        lo = int(rng.integers(0, size - n + 1))
        rows = np.arange(lo, lo + n, dtype=np.intp)
    for a, b in [(-2, 3), (0, 0), (-9, 9), (4, 5)]:
        out = np.empty(n, dtype=np.intp)
        k = lazy_morsel.range_sel_i8(ints, sel, lo, n, a, b, out)
        keep = (ints[rows] >= a) & (ints[rows] <= b)
        tm.assert_numpy_array_equal(out[:k], rows[keep])
        if listed:
            again = sel.copy()
            k = lazy_morsel.range_sel_i8(ints, again, lo, n, a, b, again)
            tm.assert_numpy_array_equal(again[:k], rows[keep])
        for a_strict in (False, True):
            for b_strict in (False, True):
                v = floats[rows]
                keep = (v > a if a_strict else v >= a) & (v < b if b_strict else v <= b)
                k = lazy_morsel.range_sel_f8(
                    floats, sel, lo, n, float(a), float(b), a_strict, b_strict, out
                )
                tm.assert_numpy_array_equal(out[:k], rows[keep])


@pytest.mark.parametrize("first", ["ints", "floats"])
def test_fused_filter_aggs_first_predicate(simd, first):
    # the ungrouped filter-aggregate takes its first range test from the
    # vector kernel; sums stay in row order, so they are equal exactly
    rng = np.random.default_rng(7)
    n = 20_000
    i1 = rng.integers(0, 100, n)
    f1 = rng.uniform(0, 1, n)
    f1[::11] = np.nan
    a = rng.standard_normal(n)
    keep = (f1 >= 0.2) & (f1 <= 0.9)
    i_cols, i_lo, i_hi = [], [], []
    if first == "ints":
        i_cols, i_lo, i_hi = [i1], [10], [60]
        keep &= (i1 >= 10) & (i1 <= 60)
    for start, end in [(0, n), (4_090, 12_301), (5, 5)]:
        out, kept = kernels.fused_filter_aggs(
            i_cols,
            np.array(i_lo, dtype=np.int64),
            np.array(i_hi, dtype=np.int64),
            [f1],
            np.array([0.2]),
            np.array([0.9]),
            np.array([0, 2], dtype=np.int64),
            [a, None],
            [None, None],
            start,
            end,
        )
        rows = np.flatnonzero(keep[start:end]) + start
        assert kept == len(rows)
        total = 0.0
        for chunk in range(start, end, 4096):
            part = rows[(rows >= chunk) & (rows < chunk + 4096)]
            acc = 0.0
            for r in part:
                acc += a[r]
            total += acc
        assert out[0] == total
        assert out[1] == len(rows)


@pytest.fixture(params=[True, False], ids=["vector", "rows"])
def string_simd(request):
    from pandas._libs import lazy_string

    if request.param and not lazy_string.simd_available():
        pytest.skip("no vector literal search in this build")
    before = lazy_string.use_simd(request.param)
    yield lazy_string
    lazy_string.use_simd(before)


def _string_column(rows):
    offsets = np.zeros(len(rows) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(r) for r in rows])
    data = np.frombuffer(b"".join(rows) + b" ", dtype=np.uint8)
    return offsets, data


def _chain_status(row, literals, dotted):
    pos = 0
    first = None
    for lit in literals:
        hit = row.find(lit, pos)
        if hit < 0:
            return 0
        if first is None:
            first = hit
        pos = hit + len(lit)
    if dotted and b"\n" in row[first:pos]:
        return 2
    return 1


@pytest.mark.parametrize("dotted", [False, True])
def test_literal_chain_match(string_simd, dotted):
    rng = np.random.default_rng(3)
    pieces = [
        b"special",
        b"requests",
        b"spec",
        b"s",
        b"ial",
        b"\n",
        b"x" * 40,
        b"re",
        b"quests",
        b"",
        b"al req",
    ]
    rows = [
        b"".join(pieces[j] for j in rng.integers(0, len(pieces), rng.integers(0, 8)))
        for _ in range(600)
    ]
    # a literal split over two rows is in neither
    rows += [b"xxspec", b"ial requests", b"", b"special", b"", b"requests"]
    offsets, data = _string_column(rows)
    n = len(rows)
    for literals in [
        [b"special"],
        [b"special", b"requests"],
        [b"s"],
        [b"s", b"s", b"s"],
        [b"al req", b"re"],
        [b"x" * 40, b"special"],
        [b"\n"],
    ]:
        for start, stop in [(0, n), (17, 400), (n - 6, n), (50, 50)]:
            out = np.full(n, 9, dtype=np.uint8)
            string_simd.literal_chain_match(
                offsets, data, literals, start, stop, out, dotted
            )
            want = np.full(n, 9, dtype=np.uint8)
            want[start:stop] = [
                _chain_status(r, literals, dotted) for r in rows[start:stop]
            ]
            tm.assert_numpy_array_equal(out, want)


def test_literal_chain_match_bad_rows(string_simd):
    offsets, data = _string_column([b"ab", b"cd"])
    out = np.zeros(2, dtype=np.uint8)
    with pytest.raises(ValueError, match="do not fit"):
        string_simd.literal_chain_match(offsets, data, [b"a"], 0, 3, out, False)
