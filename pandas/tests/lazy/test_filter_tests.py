"""Filters tested where the columns lie (physical/filter_tests.py, lazy_filter.pyx)."""

import datetime

import numpy as np
import pytest

from pandas._libs.lazy_filter import (
    AND,
    OR,
    ColumnTest,
    run_tests,
)

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col
from pandas.lazy.backends.array_eval import ArrayEvaluator
from pandas.lazy.backends.convert import selection_mask
from pandas.lazy.physical import filter_tests

pa = pytest.importorskip("pyarrow")

N = 10_000


def _chunks(values, kind, cuts):
    """The values in pieces, one empty and each sliced out of a longer array."""
    pieces = [pa.array([], type=kind)]
    for lo, hi in zip([0, *cuts], [*cuts, len(values)], strict=True):
        longer = pa.array([None, 1, 2, *values[lo:hi]], type=pa.int64())
        if kind == pa.float64():
            longer = pa.array([None, 1.0, 2.0, *values[lo:hi]], type=kind)
        elif kind != pa.int64():
            longer = longer.cast(pa.int32() if kind != pa.timestamp("us") else "int64")
            longer = longer.cast(kind)
        pieces.append(longer.slice(3))
    return pa.chunked_array(pieces, type=kind)


@pytest.fixture
def arrays():
    rng = np.random.default_rng(3)

    def some(high):
        values = rng.integers(0, high, N).astype(object)
        values[rng.random(N) < 0.1] = None
        return list(values)

    texts = np.array(["a", "b", None, "c"], dtype=object)[rng.integers(0, 4, N)]
    floats = [None if v is None else v / 2 for v in some(40)]
    return {
        "i": _chunks(some(20), pa.int64(), [100, 7000]),
        "j": _chunks(some(20), pa.int32(), [4097]),
        "f": _chunks(floats, pa.float64(), [1, 2, 9999]),
        "d": _chunks(some(20), pa.date32(), [5000]),
        "t": _chunks(some(20), pa.timestamp("us"), []),
        "s": pa.chunked_array([texts[:3000].tolist(), texts[3000:].tolist()]),
        "n": np.where(rng.random(N) < 0.1, np.nan, rng.integers(0, 9, N)),
        "m": rng.integers(0, 9, N),
    }


def _day(n):
    return datetime.date(1970, 1, 1) + datetime.timedelta(days=n)


def _expected(arrays, node):
    return selection_mask(ArrayEvaluator(arrays).evaluate(node), N)


@pytest.mark.parametrize("threads", [False, True])
@pytest.mark.parametrize(
    "expr",
    [
        col("i") == 4,
        col("j") > 15,
        col("f") <= 3.5,
        col("f") < 3,
        col("d") >= _day(12),
        col("d") == _day(12),
        col("t") > pd.Timestamp(7, unit="us"),
        col("i").isin([1, 5, 9]),
        col("d").isin([_day(1), _day(2)]),
        (col("i") >= 3) & (col("i") <= 6) & (col("j") < 9),
        (col("i") == 3) | (col("j") == 4) | (col("f") == 1.5),
        ((col("i") >= 3) & (col("j") <= 6)) | ((col("f") > 9) & (col("m") == 1)),
        ((col("i") > 3) | (col("n") > 2)) & ((col("d") < _day(9)) | (col("s") == "a")),
        (col("s") == "b") | (col("i") == 1),
        # not in place: other values, NOT, two columns
        (col("j") == 2**40) | (col("i") == 1),
        (col("i") == 2.5) | (col("j") == 1),
        ~(col("i") == 2) & (col("j") > 1),
        (col("i") < col("j")) | (col("f") > 19),
        (col("i") != 3) & (col("f") > 1),
        col("i").is_null() | (col("j") == 3),
        # the bits of a number
        ~col("m") & (col("m") > 2),
    ],
)
def test_same_rows_as_evaluator(arrays, expr, threads, monkeypatch):
    if threads:
        monkeypatch.setattr(filter_tests, "_PARALLEL_MIN_TESTS", 0)
    got = filter_tests.filter_mask(arrays, expr._ir, None, N)
    want = _expected(arrays, expr._ir)
    assert 0 < want.sum() < N
    tm.assert_numpy_array_equal(got, want)


def test_in_place(arrays, monkeypatch):
    # nothing here goes through the evaluator
    node = ((col("i") >= 3) | (col("d") < _day(4))) & col("j").isin([1, 2])
    want = _expected(arrays, node._ir)
    monkeypatch.setattr(ArrayEvaluator, "evaluate", None)
    got = filter_tests.filter_mask(arrays, node._ir, None, N)
    tm.assert_numpy_array_equal(got, want)


def test_text_codes_of_several_chunks():
    # read_parquet gives a chunk for each group of rows
    texts = ["x", "y", None] * 20_000
    column = pa.chunked_array([texts[:50_000], [], texts[50_000:]], type=pa.string())
    arrays = {"s": column, "i": pa.array(range(60_000))}
    node = ((col("s") == "x") & (col("i") < 30_000)) | (col("s") == "y")
    want = np.array(
        [t == "y" or (t == "x" and i < 30_000) for i, t in enumerate(texts)]
    )
    for _ in range(3):
        got = filter_tests.filter_mask(arrays, node._ir, None, len(texts))
        tm.assert_numpy_array_equal(got, want)
    assert filter_tests.ArrayEvaluator(arrays)._coded_test((col("s") == "x")._ir)


@pytest.mark.parametrize("null", [None, pd.NA, float("nan")])
def test_missing_literal(null):
    arrays = {"i": pa.array([1, None, 3]), "f": pa.array([1.0, None, 3.0])}
    node = ((col("f") >= null) & (col("f") <= 2.0)) | (col("i") == 3)
    got = filter_tests.filter_mask(arrays, node._ir, None, 3)
    assert got.tolist() == [False, False, True]


def test_no_rows():
    arrays = {"i": pa.chunked_array([], type=pa.int64())}
    got = filter_tests.filter_mask(arrays, (col("i") > 3)._ir, None, 0)
    tm.assert_numpy_array_equal(got, np.empty(0, dtype=bool))


@pytest.mark.parametrize("offset", [0, 1, 7, 9])
@pytest.mark.parametrize("n", [1, 6, 8, 23, 2047, 2048, 5000])
def test_bits(n, offset):
    rng = np.random.default_rng(n)
    there = rng.random(offset + n) < 0.8
    bits = np.packbits(there, bitorder="little")
    values = rng.random(n)
    test = ColumnTest([(values, bits, offset)], "less", 0.5)
    out = np.empty(n, dtype=np.uint8)
    run_tests([test], [0], 0, n, out)
    tm.assert_numpy_array_equal(out.view(bool), (values < 0.5) & there[offset:])


def test_kernel_checks_its_input():
    values = np.arange(20.0)
    out = np.empty(20, dtype=np.uint8)
    test = ColumnTest([(values, None, 0)], "less", 5)
    with pytest.raises(ValueError, match="bits are too short"):
        ColumnTest([(values, np.zeros(2, np.uint8), 0)], "less", 5)
    with pytest.raises(ValueError, match="contiguous"):
        ColumnTest([(values[::2], None, 0)], "less", 5)
    with pytest.raises(ValueError, match="several types"):
        ColumnTest([(values, None, 0), (values.astype("i8"), None, 0)], "less", 5)
    with pytest.raises(TypeError, match="no tests of float32"):
        ColumnTest([(values.astype("f4"), None, 0)], "less", 5)
    with pytest.raises(OverflowError, match="no int32"):
        ColumnTest([(values.astype("i4"), None, 0)], "less", 2**31)
    with pytest.raises(TypeError, match="codes must be uint8"):
        ColumnTest([(values, None, 0)], "in", np.zeros(256, np.uint8))
    with pytest.raises(ValueError, match="256 entries"):
        ColumnTest([(values.astype("u1"), None, 0)], "in", np.zeros(9, np.uint8))
    for steps in ([], [0, 0], [0, AND], [0, OR, 0], [0, 0, -3]):
        with pytest.raises(ValueError, match="steps do not fit"):
            run_tests([test], steps, 0, 20, out)
    with pytest.raises(ValueError, match="no such test"):
        run_tests([test], [1], 0, 20, out)
    with pytest.raises(ValueError, match="too short"):
        run_tests([test], [0], 0, 21, np.empty(30, dtype=np.uint8))
    with pytest.raises(ValueError, match="out of bounds"):
        run_tests([test], [0], 0, 20, out[:10])


@pytest.mark.parametrize("tz", [None, "Asia/Tokyo"])
@pytest.mark.parametrize("unit, found", [("ns", [True, False]), ("us", [False, False])])
def test_isin_reads_nanoseconds(unit, found, tz):
    # Arrow makes microseconds of a Timestamp: 1 us + 8 ns was looked up as 1 us
    ticks = pa.array([1_008, 1_000]).cast(pa.timestamp("ns", tz))
    times = ticks.cast(pa.timestamp(unit, tz), safe=False)
    df = pd.DataFrame({"t": pd.array(times, dtype=pd.ArrowDtype(times.type))})
    frame = df.lazy().select(col("t").isin([pd.Timestamp(1_008, tz=tz)]).alias("in"))
    for options in ({}, {"optimize": False, "use_physical_planner": False}):
        assert frame.collect(**options)["in"].tolist() == found
