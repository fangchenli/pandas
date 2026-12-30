"""Missing values of Arrow columns, gone over by their bits (backends/arrow/gaps.py)."""

from itertools import pairwise

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    when,
)

pa = pytest.importorskip("pyarrow")
import pyarrow.compute as pc

from pandas.lazy import threads
from pandas.lazy.backends.arrow import gaps
from pandas.lazy.backends.arrow.core import (
    arrow_fill_null,
    arrow_nan_to_null,
)
from pandas.lazy.backends.ledger import conversion_ledger

NUMBERS = [pa.float64(), pa.float32(), pa.int64(), pa.int32(), pa.uint8()]


@pytest.fixture(params=[threads.SLICED_MIN_ROWS, 16])
def _sliced(request, monkeypatch):
    monkeypatch.setattr(threads, "SLICED_MIN_ROWS", request.param)


def _column(kind, share, pieces=1, offset=0, n=130):
    rng = np.random.default_rng(2)
    chunks = []
    for _ in range(pieces):
        values = rng.integers(0, 90, n + offset).astype(kind.to_pandas_dtype())
        missing = rng.random(len(values)) < share
        chunks.append(pa.array(values, kind, mask=missing).slice(offset))
    return chunks[0] if pieces == 1 else pa.chunked_array(chunks)


@pytest.mark.usefixtures("_sliced")
@pytest.mark.parametrize("kind", NUMBERS, ids=str)
@pytest.mark.parametrize("share", [0, 0.2, 1])
@pytest.mark.parametrize("pieces, offset", [(1, 0), (1, 3), (3, 0), (3, 11)])
def test_floats_with_nan(kind, share, pieces, offset):
    column = _column(kind, share, pieces, offset)
    with conversion_ledger() as ledger:
        result = gaps.floats_with_nan(column)
    tm.assert_numpy_array_equal(result, column.to_numpy(zero_copy_only=False))
    copied = bool(share) or pieces > 1
    assert [event.copied for event in ledger.copies] == [copied]
    low, high = gaps.outer_ends(column)
    ends = pc.min_max(column)
    if ends["min"].is_valid:
        assert low <= ends["min"].as_py() <= ends["max"].as_py() <= high


@pytest.mark.parametrize("kind", NUMBERS, ids=str)
def test_no_rows(kind):
    for column in (pa.array([], kind), pa.chunked_array([], kind)):
        assert gaps.floats_with_nan(column).dtype == kind.to_pandas_dtype()
        assert len(arrow_fill_null(column, 1)) == 0
    assert len(gaps.nan_as_missing(np.empty(0))) == 0


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_nan_as_missing(dtype):
    values = np.arange(100, dtype=dtype)
    for step in (1, 3, 200):
        some = values.copy()
        some[1::step] = np.nan
        result = gaps.nan_as_missing(some)
        result.validate(full=True)
        assert result.equals(pa.array(some, from_pandas=True))
    whole = gaps.nan_as_missing(values)
    assert whole.buffers()[0] is None
    assert whole.buffers()[1].address == values.ctypes.data


@pytest.mark.usefixtures("_sliced")
@pytest.mark.parametrize("kind", NUMBERS, ids=str)
@pytest.mark.parametrize("pieces, offset", [(1, 0), (1, 3), (3, 11)])
@pytest.mark.parametrize("value", [0, 7, 0.5, 0.1, 2**60 + 1, -1, np.nan, np.int64(3)])
def test_filled(kind, pieces, offset, value):
    column = _column(kind, 0.3, pieces, offset)
    try:
        expected = pc.fill_null(column, value)
    except (pa.ArrowInvalid, OverflowError) as err:
        with pytest.raises(type(err)):
            arrow_fill_null(column, value)
        return
    result = arrow_fill_null(column, value)
    assert type(result) is type(expected)
    assert result.type == expected.type
    tm.assert_numpy_array_equal(
        result.to_numpy(zero_copy_only=False), expected.to_numpy(zero_copy_only=False)
    )


def test_not_filled():
    column = _column(pa.int64(), 0.3)
    for value in (True, "a", None, 0.5, 2**63):
        assert gaps.filled(column, value) is None
    assert gaps.filled(_column(pa.int32(), 0.3), 1) is None
    for value in (np.nan, np.inf, 1e300, 2**60):
        assert gaps.filled(_column(pa.float32(), 0.3), value) is None


def test_nan_to_null():
    for values, mask in (
        ([1.0, np.nan, 2.0], None),
        ([1.0, np.nan, 2.0], [True, False, False]),
        # (what lies under a missing value does not count)
        ([1.0, np.nan, 2.0], [False, True, False]),
        ([1.0, 3.0, 2.0], [False, True, False]),
    ):
        column = pa.array(np.array(values), mask=mask and np.array(mask))
        expected = [None if x is None or x != x else x for x in column.to_pylist()]
        assert arrow_nan_to_null(column).to_pylist() == expected
        both = pa.chunked_array([column, column])
        assert arrow_nan_to_null(both).to_pylist() == expected * 2


VALUES = {
    "numbers": pa.array([1, 2, None, 4, 5] * 20),
    "small": pa.array([1, 2, None, 4, 5] * 20, pa.int8()),
    "floats": pa.array([1.5, None, 2.5, 4.0, -0.0] * 20),
    "times": pa.array([1, 2, None, 4, 5] * 20).cast(pa.timestamp("us", "UTC")),
    "days": pa.array([1, 2, 3, 4, 5] * 20, pa.int32()).cast(pa.date32()),
    "texts": pa.array(["a", "", None, "bcd", "é"] * 20),
    "large texts": pa.array(["a", "", "x", "bcd", "é"] * 20, pa.large_string()),
}
OTHERS = {
    "bools": pa.array([True, None] * 50),
    "decimals": pa.array([1, 2] * 50).cast(pa.decimal128(25, 2)),
    "coded": pa.array(["a", "b"] * 50).dictionary_encode(),
}


@pytest.mark.parametrize("name", [*VALUES, *OTHERS])
@pytest.mark.parametrize("condition_offset", [0, 1, 8, 13])
@pytest.mark.parametrize("offset", [0, 1, 8, 13])
def test_value_where(name, offset, condition_offset):
    value = (VALUES | OTHERS)[name].slice(offset, 60)
    chosen = np.random.default_rng(0).random(80) < 0.5
    condition = pa.array(chosen).slice(condition_offset, 60)
    result = gaps.value_where(condition, value)
    if name in OTHERS:
        assert result is None
        return
    result.validate(full=True)
    # (pc.if_else reads wrong texts from a slice before Arrow 24)
    rows = zip(condition.to_pylist(), value.to_pylist(), strict=True)
    expected = [x if there else None for there, x in rows]
    assert result.to_pylist() == expected
    assert result.null_count == expected.count(None)
    # the values themselves are not copied
    assert result.buffers()[-1].address >= value.buffers()[-1].address
    one = gaps.value_where(condition, pa.chunked_array([value]))
    assert one.equals(result)
    assert gaps.value_where(condition, pa.chunked_array([value, value])) is None


@pytest.mark.parametrize("pieces", [1, 3])
@pytest.mark.parametrize("otherwise", [None, 0, 2.5, "column"])
@pytest.mark.parametrize("name", ["f", "i"])
def test_when(name, otherwise, pieces):
    rng = np.random.default_rng(1)
    n = 300
    part = pa.table(
        {
            "f": pa.array(rng.normal(size=n), mask=rng.random(n) < 0.2),
            "i": pa.array(rng.integers(0, 9, n), mask=rng.random(n) < 0.2),
            "k": pa.array(rng.integers(0, 9, n), mask=rng.random(n) < 0.2),
        }
    )
    frame = pa.concat_tables([part] * pieces).to_pandas(types_mapper=pd.ArrowDtype)
    if otherwise == 2.5 and name == "i":
        pytest.skip("whole numbers beside a fraction")
    other = col(name) * 2 if otherwise == "column" else otherwise
    chosen = when(col("k") > 5).then(col(name)).when(col("k") < 2).then(col(name) + 1)
    result = frame.lazy().select(x=chosen.otherwise(other)).collect()["x"]
    expected = []
    for value, key in zip(frame[name].tolist(), frame["k"].tolist(), strict=True):
        there = not pd.isna(value)
        if not pd.isna(key) and key > 5:
            expected.append(value if there else None)
        elif not pd.isna(key) and key < 2:
            expected.append(value + 1 if there else None)
        elif otherwise == "column":
            expected.append(value * 2 if there else None)
        else:
            expected.append(otherwise)
    assert result.array._pa_array.to_pylist() == expected
    # what is computed from it does not see the values that were not chosen
    total = frame.lazy().select(x=chosen.otherwise(other)).select(s=col("x").sum())
    known = [x for x in expected if x is not None]
    tm.assert_almost_equal(float(total.collect().iloc[0, 0]), float(sum(known)))


def _pieces(column, *ends):
    ends = [0, *ends, len(column)]
    return pa.chunked_array([column.slice(a, b - a) for a, b in pairwise(ends)])


@pytest.mark.parametrize("old", [False, True])
@pytest.mark.parametrize("kind", [pa.string(), pa.large_string()])
@pytest.mark.parametrize("offset", [0, 1, 8, 13])
@pytest.mark.parametrize("ends", [None, (), (17, 37)])
def test_if_else_of_texts(monkeypatch, ends, offset, kind, old):
    # GH#64320 pc.if_else itself is wrong here before Arrow 24
    if old:
        monkeypatch.setattr(gaps, "pa_version_under25p0", True)
    chosen = pa.array(np.random.default_rng(0).random(80) < 0.5).slice(3, 60)
    one = pa.array(["a", "", None, "bcd", "\xe9"] * 20, kind).slice(offset, 60)
    two = pa.array(["qq", None, "wwww", "", "r"] * 20, kind).slice(5, 60)
    if ends is not None:
        one, two = _pieces(one, *ends), _pieces(two, 30)
    missing, text = pa.scalar(None, kind), pa.scalar("zz", kind)

    def listed(values):
        return [values.as_py()] * 60 if is_scalar(values) else values.to_pylist()

    def is_scalar(values):
        return isinstance(values, pa.Scalar)

    for value, otherwise in (
        (one, missing),
        (missing, one),
        (one, text),
        (text, one),
        (one, two),
    ):
        result = gaps.if_else(chosen, value, otherwise)
        rows = zip(listed(chosen), listed(value), listed(otherwise), strict=True)
        assert result.type == kind
        assert result.to_pylist() == [x if there else y for there, x, y in rows]
