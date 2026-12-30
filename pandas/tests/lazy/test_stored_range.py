"""Tests of Arrow columns, and joins of several of them, that the kernels of a join run
on the columns' own memory (``StoredRange``, ``StoredWords.narrow``)."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col
from pandas.lazy.engine.morsel import (
    row_tests,
    table_pipeline,
)

pa = pytest.importorskip("pyarrow")

# (needs pyarrow)
from pandas._libs.lazy_morsel import (
    StoredRange,
    StoredWords,
)

from pandas.lazy.backends.convert import (
    arrow_values,
    valid_bits,
)
from pandas.lazy.backends.join_keys import stored_words

TYPES = ["int64", "int32", "float64"]


def _column(dtype, n, share, pieces, offset, seed=0):
    """An Arrow column in ``pieces`` that start ``offset`` rows into their buffers."""
    rng = np.random.default_rng(seed)
    chunks = []
    for _ in range(pieces):
        values = rng.integers(-20, 20, n + offset).astype(dtype)
        if dtype == "float64":
            values[rng.random(len(values)) < 0.1] = np.nan
            values[rng.random(len(values)) < 0.1] = -0.0
        missing = rng.random(len(values)) < share
        chunks.append(pa.array(values, mask=missing, from_pandas=False).slice(offset))
    return pa.chunked_array(chunks)


def _pieces(column):
    return [(arrow_values(chunk), *valid_bits(chunk)) for chunk in column.chunks]


def _kept(test, sel, lo, n):
    out = np.full(max(n, 1), -1, dtype=np.intp)
    return out[: test.keep(sel, lo, n, out)].tolist()


@pytest.mark.parametrize("dtype", TYPES)
@pytest.mark.parametrize("share", [0, 0.1, 0.9, 1])
@pytest.mark.parametrize("pieces, offset", [(1, 0), (1, 5), (3, 0), (4, 9)])
def test_rows_in_a_range(dtype, share, pieces, offset):
    column = _column(dtype, 150, share, pieces, offset)
    values, n = column.to_pylist(), len(column)
    strict = [(False, False)]
    if dtype == "float64":
        strict += [(True, False), (False, True), (True, True)]
    for above, below in strict:
        test = StoredRange(_pieces(column), -5, 7, above, below)

        def passes(value, above=above, below=below):
            if value is None or not -5 <= value <= 7:
                return False
            return not (above and value == -5) and not (below and value == 7)

        for lo, hi in ((0, n), (1, n - 3), (140, n), (n, n)):
            expected = [i for i in range(lo, hi) if passes(values[i])]
            assert _kept(test, None, lo, hi - lo) == expected
        sel = np.flatnonzero(np.random.default_rng(1).random(n) < 0.4)
        assert _kept(test, sel, 0, len(sel)) == [i for i in sel if passes(values[i])]
        # the result in place of the rows
        rows = sel.copy()
        kept = test.keep(rows, 0, len(rows), rows)
        assert rows[:kept].tolist() == [i for i in sel if passes(values[i])]


@pytest.mark.parametrize("pieces, offset", [(1, 0), (3, 7)])
def test_missing_rows(pieces, offset):
    column = _column("int64", 100, 0.3, pieces, offset)
    values = column.to_pylist()
    absent = StoredRange(_pieces(column), 0, 0, absent=True)
    assert _kept(absent, None, 0, len(values)) == [
        i for i, value in enumerate(values) if value is None
    ]
    whole = _pieces(_column("int64", 100, 0, pieces, offset))
    assert _kept(StoredRange(whole, 0, 0, absent=True), None, 0, 100) == []


def test_a_range_that_cannot_be():
    pieces = _pieces(_column("int64", 10, 0, 1, 0))
    with pytest.raises(ValueError, match="ends that pass"):
        StoredRange(pieces, 0, 3, True)
    test = StoredRange(pieces, 0, 3)
    out = np.empty(10, dtype=np.intp)
    with pytest.raises(IndexError, match="no such row"):
        test.keep(None, 5, 6, out)
    with pytest.raises(IndexError, match="no such row"):
        test.keep(np.array([10]), 0, 1, out)
    with pytest.raises(ValueError, match="fewer rows"):
        test.keep(None, 0, 10, out[:9])


def test_ends_of_each_key():
    held = [np.array([3, 9, 5]), np.array([100, 130, 90])]
    probed = [np.arange(200) % 12, np.arange(200)]
    words, others = stored_words(held, probed, {})
    made = np.empty(3, dtype=np.int64)
    words.load(None, 0, 3, made)
    assert words.ends(made) == [(3, 9), (90, 130)]
    assert words.ends(np.append(made[:1], -1)) == [(3, 3), (100, 100)]
    assert words.ends(np.array([-1])) is None
    assert words.ends(made[:0]) is None
    others.narrow([(3, 9), (90, 130)])
    with pytest.raises(ValueError, match="other columns"):
        others.narrow([(3, 9)])
    with pytest.raises(ValueError, match="other columns"):
        StoredWords([], 0, 0).narrow([(0, 1)])


N = 80_000


def _tables(pieces, share):
    rng = np.random.default_rng(0)

    def with_gaps(values, kind=None):
        return pa.array(values, kind, mask=rng.random(len(values)) < share)

    floats = rng.normal(0, 10, N).round()
    floats[::7] = np.nan
    big = pa.table(
        {
            "row": np.arange(N),
            # (in the order of its days, as sales are)
            "day": with_gaps(np.sort(rng.integers(0, 900, N))),
            "item": with_gaps(rng.integers(0, 300, N)),
            "i": with_gaps(rng.integers(-50, 50, N).astype("int32")),
            "f": pa.array(floats, mask=rng.random(N) < share),
            "t": with_gaps(rng.integers(0, 10**15, N), pa.int64()).cast(
                pa.timestamp("us")
            ),
        }
    )
    step = -(-N // pieces)
    big = pa.concat_tables([big.slice(i, step) for i in range(0, N, step)])
    days = pa.table({"d": np.arange(300, 420), "year": np.arange(120) // 60})
    pairs = pa.table(
        {
            "d2": with_gaps(rng.integers(400, 460, 500)),
            "item2": with_gaps(rng.integers(0, 300, 500)),
            "x": np.arange(500),
        }
    )
    return [t.to_pandas(types_mapper=pd.ArrowDtype) for t in (big, days, pairs)]


def _missing(column):
    if isinstance(column, pd.Series):
        # (NaN counts as missing)
        return column.isna() | (column != column).fillna(True)
    return column.is_null()


CONDITIONS = {
    "f": lambda c: c("f") > 3,
    "f two": lambda c: (c("f") >= -5) & (c("f") < 5),
    "f not": lambda c: c("f") != 3,
    "f or": lambda c: (c("f") < -8) | (c("f") > 8),
    "i": lambda c: (c("i") > -10) & (c("i") <= 20),
    "i equal": lambda c: c("i") == 4,
    "t": lambda c: c("t") >= pd.Timestamp("1980-01-01"),
    "missing": lambda c: _missing(c("i")),
    "there": lambda c: ~_missing(c("i")) & ~_missing(c("t")),
    "f missing": lambda c: _missing(c("f")),
    "none": lambda c: c("i") > 1000,
}


@pytest.mark.parametrize("compiled", [True, False])
@pytest.mark.parametrize("pieces, share", [(1, 0.1), (5, 0), (5, 0.1)])
@pytest.mark.parametrize("condition", CONDITIONS)
def test_filter_inside_a_join(condition, pieces, share, compiled, monkeypatch):
    monkeypatch.setattr(table_pipeline, "_COMPILED_MORSELS", compiled)
    big, days, _ = _tables(pieces, share)
    test = CONDITIONS[condition]
    kept = big[test(big.__getitem__).fillna(False).astype(bool)]
    expected = kept.merge(days, left_on="day", right_on="d")
    expected = expected.sort_values("row", ignore_index=True)
    joined = big.lazy().filter(test(col)).join(days.lazy(), left_on="day", right_on="d")
    result = joined.collect().sort_values("row", ignore_index=True)
    tm.assert_frame_equal(result[expected.columns], expected)


def test_which_tests_read_in_place():
    big, _, _ = _tables(3, 0.1)
    source = {name: big[name].array._pa_array for name in big}
    for name, stored in {
        "f": True,
        "f two": True,
        "f not": False,
        "i": True,
        "t": True,
        "missing": True,
        "f missing": False,
    }.items():
        found = row_tests._stored_test(source, CONDITIONS[name](col)._ir)
        # (two bounds are two tests, or one range)
        if name in ("f two", "i"):
            continue
        assert (found is not None) == stored, name


@pytest.mark.parametrize("pieces, share", [(1, 0), (6, 0), (6, 0.05)])
@pytest.mark.parametrize("how", ["inner", "left", "semi", "anti"])
def test_join_of_two_keys_over_a_few_days(how, pieces, share):
    # most of the long table's rows are on days that the short one does not have
    big, _, pairs = _tables(pieces, share)
    keys = {"left_on": ["day", "item"], "right_on": ["d2", "item2"]}
    result = big.lazy().join(pairs.lazy(), how=how, **keys).collect()
    # (missing keys match each other)
    if how in ("inner", "left"):
        expected = big.merge(pairs, how=how, **keys)
    else:
        both = big.merge(
            pairs.drop_duplicates(["d2", "item2"]), how="left", indicator=True, **keys
        )
        assert len(both) == len(big)
        expected = big[(both["_merge"] == "both").to_numpy() == (how == "semi")]
    order = ["row", "x"] if how in ("inner", "left") else ["row"]
    tm.assert_frame_equal(
        result.sort_values(order, ignore_index=True)[expected.columns],
        expected.sort_values(order, ignore_index=True),
    )
