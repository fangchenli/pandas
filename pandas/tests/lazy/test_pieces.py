"""Arrow columns of several chunks, read in place (_libs/lazy_pieces.pyx,
backends/arrow/chunks.py)."""

import gc

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col

pa = pytest.importorskip("pyarrow")
import pyarrow.compute as pc

from pandas._libs.lazy_pieces import (
    Pieces,
    copy_integers,
)

from pandas.lazy.backends.arrow import chunks
from pandas.lazy.backends.arrow.chunks import take_numbers
from pandas.lazy.backends.arrow.core import arrow_take
from pandas.lazy.backends.join_keys import int_values

INTEGERS = [f"{sign}int{bits}" for sign in ("", "u") for bits in (8, 16, 32, 64)]
TYPES = [
    *INTEGERS,
    "float",
    "double",
    "date32",
    "timestamp[us]",
    "timestamp[ns, tz=Asia/Tokyo]",
    "duration[ms]",
    "time64[us]",
]


def _type(name):
    if name.startswith("timestamp[ns"):
        return pa.timestamp("ns", "Asia/Tokyo")
    kinds = {
        "timestamp[us]": pa.timestamp("us"),
        "duration[ms]": pa.duration("ms"),
        "time64[us]": pa.time64("us"),
        "date32": pa.date32(),
        "float": pa.float32(),
        "double": pa.float64(),
    }
    return kinds.get(name) or getattr(pa, name)()


def _column(rng, kind, sizes, gaps=0.2):
    """Slices of arrays, so that no value starts at the buffer's first bit; some
    chunks without missing values."""
    parts = []
    for size in sizes:
        skipped = int(rng.integers(0, 12))
        numbers = rng.integers(0, 100, size + skipped)
        missing = rng.random(len(numbers)) < rng.choice([0, gaps])
        whole = pa.int32() if kind == pa.date32() else pa.int64()
        array = pa.array(numbers, mask=missing).cast(whole).cast(kind)
        parts.append(array.slice(skipped))
    return pa.chunked_array(parts, type=kind)


@pytest.mark.parametrize("name", TYPES)
@pytest.mark.parametrize("order", ["ascending", "any", "missing"])
def test_take(name, order):
    rng = np.random.default_rng(0)
    for sizes in ([5], [3, 0, 40], [0, 9, 1, 1, 64, 0], [8] * 20):
        column = _column(rng, _type(name), sizes)
        for n in (0, 1, 7, 8, 9, 100):
            rows = rng.integers(-1 if order == "missing" else 0, len(column), n)
            if order == "ascending":
                rows.sort()
            taken = take_numbers(column, rows)
            taken.validate(full=True)
            expected = column.combine_chunks().take(pa.array(rows, mask=rows < 0))
            assert taken.combine_chunks().equals(expected)
            assert taken.null_count == expected.null_count
            if order != "missing":
                assert arrow_take(column, rows).combine_chunks().equals(expected)


def test_take_on_threads(monkeypatch):
    monkeypatch.setattr(chunks, "_TAKE_ROWS", 64)
    rng = np.random.default_rng(1)
    column = _column(rng, pa.int64(), [1000, 1, 3000])
    rows = rng.integers(-1, len(column), 1001)
    expected = column.combine_chunks().take(pa.array(rows, mask=rows < 0))
    assert take_numbers(column, rows).combine_chunks().equals(expected)


def test_rows_outside_and_other_types():
    column = pa.chunked_array([[1, 2], [3]])
    for row in (3, -2, 2**40):
        assert take_numbers(column, np.array([0, row])) is None
    with pytest.raises(pa.ArrowIndexError, match="out of bounds"):
        arrow_take(column, np.array([3]))
    for values in (["a"], [True], [{"a": 1}]):
        assert take_numbers(pa.chunked_array([values] * 2), np.array([1])) is None
    text = pa.chunked_array([["a", "b"], ["c"]])
    assert arrow_take(text, np.array([2, 0])).to_pylist() == ["c", "a"]


def test_pieces_are_kept_as_long_as_the_column():
    column = pa.chunked_array([[1, 2], [3]])
    key = id(column)
    take_numbers(column, np.array([1]))
    known = chunks._PIECES[key][1]
    take_numbers(column, np.array([2]))
    assert chunks._PIECES[key][1] is known
    del column
    gc.collect()
    assert key not in chunks._PIECES


@pytest.mark.parametrize("name", INTEGERS)
def test_integers_of_keys(name):
    rng = np.random.default_rng(2)
    for sizes in ([], [0], [7], [3, 0, 40], [1000, 1, 70_000, 9]):
        column = _column(rng, _type(name), sizes)
        filled = int_values(column, -7)
        assert filled.dtype == np.int64 or not column.null_count
        expected = pc.fill_null(column.cast(pa.int64()), -7).to_numpy()
        tm.assert_numpy_array_equal(filled.astype(np.int64), expected)


def test_wrong_buffers():
    values = np.arange(4)
    with pytest.raises(ValueError, match="shorter than its piece"):
        Pieces(8, [(values, None, 1, 4)])
    with pytest.raises(ValueError, match="without rows"):
        Pieces(8, [(values, None, 0, 0)])
    with pytest.raises(ValueError, match="1, 2, 4 or 8"):
        Pieces(3, [])
    out, valid = np.empty(8, np.uint8), np.empty(1, np.uint8)
    pieces = Pieces(8, [(values, None, 0, 4)])
    with pytest.raises(ValueError, match="as long as the rows"):
        pieces.take(np.array([0, 1]), out, valid)
    with pytest.raises(ValueError, match="differ in length"):
        copy_integers(values, np.zeros(1, np.uint8), 5, 0, np.empty(4, np.int64))


@pytest.mark.parametrize("missing", [0, 0.1])
def test_query_of_columns_in_pieces(missing):
    rng = np.random.default_rng(3)
    n = 60_000
    frame = pd.DataFrame(
        {
            "k": rng.integers(0, 500, n),
            "j": rng.integers(0, 40, n),
            "v": rng.random(n),
            "t": ["a", "b", "c"] * (n // 3),
        }
    ).convert_dtypes(dtype_backend="pyarrow")
    frame = frame.mask(rng.random(frame.shape) < missing)
    pieces = pd.concat([frame[i : i + 700] for i in range(0, n, 700)])
    pieces = pieces.reset_index(drop=True)
    assert pieces["k"].array._pa_array.num_chunks > 50
    small = pd.DataFrame({"k": np.arange(0, 500, 3), "w": np.arange(167)})
    small = small.convert_dtypes(dtype_backend="pyarrow")

    def query(data, how):
        joined = data.lazy().join(small.lazy(), on="k", how=how).filter(col("j") < 30)
        return joined.with_columns((col("v") * 2).alias("x")).collect()

    for how in ("inner", "left", "semi", "anti"):
        tm.assert_frame_equal(query(pieces, how), query(frame, how))
