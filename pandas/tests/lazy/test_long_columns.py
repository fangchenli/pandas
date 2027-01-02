"""The ways through long columns that eager pandas and Arrow take row by row: each is
compared with what they give. Size gates are lowered, so that short columns do."""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm

pa = pytest.importorskip("pyarrow")
pc = pytest.importorskip("pyarrow.compute")

from pandas.lazy import col
from pandas.lazy.backends.arrow import text_sort
import pandas.lazy.backends.numpy.sort as nsort
from pandas.lazy.capture import Session
from pandas.lazy.capture.base import unwrap

N = 3_000


@pytest.fixture(autouse=True)
def low_gates(monkeypatch):
    monkeypatch.setattr(text_sort, "TEXT_SORT_MIN_ROWS", 1)
    monkeypatch.setattr(nsort, "RANK_MIN_ROWS", 1)


@pytest.fixture
def frame():
    rng = np.random.default_rng(7)
    times = pd.Timestamp("1969-12-20") + pd.to_timedelta(
        rng.integers(0, 40 * 86_400, N), unit="s"
    )
    frame = pd.DataFrame(
        {
            "t": times.as_unit("us"),
            "f": rng.normal(size=N).round(1),
            "g": rng.normal(size=N),
            "i": rng.integers(0, 20, N),
            "s": rng.choice(["a", "bb", "\u00e9", ""], N),
            "b": rng.random(N) < 0.5,
        }
    )
    frame.loc[::17, "t"] = pd.NaT
    frame.loc[::13, "f"] = np.nan
    frame.loc[::19, "s"] = None
    return frame


def captured(frame, step):
    session = Session()
    return unwrap(step(session.frame(frame)))


TEXTS = {
    "few": ["b", "a", "", "abc"],
    "many": [f"{i * 7919 % 100_003}" for i in range(N)],
    "same start": [f"a common start of texts {i % 1_001:05d}" for i in range(N)],
    "zeros": ["a", "a\0", "a\0\0", "", "\0", "a\0b", *map(str, range(N))],
    "not ascii": [chr(0x3B1 + i % 900) + str(i % 7) for i in range(N)],
    "very long": ["x" * 200 + str(i) for i in range(N)],
    "one": ["a"],
}


@pytest.mark.parametrize("texts", TEXTS, ids=str)
@pytest.mark.parametrize("missing", ["none", "some", "all"])
@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("type_", ["string", "large_string"])
def test_text_order(texts, missing, descending, type_):
    values = TEXTS[texts]
    if missing != "none":
        values = [
            None if missing == "all" or i % 5 == 0 else v for i, v in enumerate(values)
        ]
    arr = pa.array(values, type=type_)
    order = text_sort.text_order(arr, descending)
    ranks = text_sort.text_ranks(arr, descending)
    assert (order is None) == (ranks is None)
    if order is None:
        assert texts == "very long"
        return
    there = [i for i, v in enumerate(values) if v is not None]
    # sorted() keeps the order of equal texts, also with reverse
    expected = sorted(there, key=lambda i: values[i].encode(), reverse=descending)
    expected += [i for i, v in enumerate(values) if v is None]
    assert order.tolist() == expected
    in_order = ranks[order]
    same = [values[a] == values[b] for a, b in pairwise(order)]
    assert (np.diff(in_order) == 0).tolist() == same


def test_text_order_of_no_rows():
    assert text_sort.text_order(pa.array([], type="string"), False) is None


@pytest.mark.parametrize("method", ["average", "min", "max", "first", "dense"])
@pytest.mark.parametrize("ascending", [True, False])
@pytest.mark.parametrize("name", ["f", "g", "i"])
def test_rank(frame, method, ascending, name):
    result = captured(frame, lambda d: d[name].rank(method=method, ascending=ascending))
    expected = frame[name].rank(method=method, ascending=ascending)
    tm.assert_series_equal(result, expected)


def test_distinct_counts(frame):
    frame["z"] = np.where(frame["i"] % 2 == 0, 0.0, -0.0)
    result = captured(frame, lambda d: d.groupby("i")[["s", "f", "z"]].nunique())
    tm.assert_frame_equal(result, frame.groupby("i")[["s", "f", "z"]].nunique())
    for name in ("s", "f", "g", "z"):
        assert captured(frame, lambda d, c=name: d[c].nunique()) == (
            frame[name].nunique()
        )
    lazy = frame.lazy().select(col("z").n_unique().alias("n")).collect()
    assert lazy["n"].unique().tolist() == [1]


@pytest.mark.parametrize(
    "keys", [["f", "i"], ["t", "i"], ["b", "i", "f"], ["s", "f"], ["f"]], ids=str
)
@pytest.mark.parametrize("keep", ["first", "last", False])
def test_duplicated(frame, keys, keep):
    result = captured(frame, lambda d: d.duplicated(keys, keep=keep))
    tm.assert_series_equal(result, frame.duplicated(keys, keep=keep))


@pytest.mark.parametrize(
    "date_format",
    ["%Y-%m-%d", "%Y-%m", "%H", "%H:%M", "%A %d %B", "%Y-%m-%d %H:%M:%S", "%%d", "%j"],
)
def test_times_as_text(frame, date_format):
    result = captured(frame, lambda d: d["t"].dt.strftime(date_format))
    tm.assert_series_equal(result, frame["t"].dt.strftime(date_format))


def test_dates_of_times(frame):
    result = captured(frame, lambda d: d["t"].dt.date)
    tm.assert_series_equal(result, frame["t"].dt.date)


@pytest.mark.parametrize("name", ["corr", "cov"])
@pytest.mark.parametrize("columns", [["g", "i"], ["f", "g", "i", "b"]], ids=str)
def test_correlations(frame, name, columns):
    frame = frame.assign(one=1.5)[[*columns, "one"]]
    result = captured(frame, lambda d: getattr(d, name)())
    tm.assert_frame_equal(result, getattr(frame, name)())


def test_correlations_of_too_few_rows():
    frame = pd.DataFrame({"a": [1.0, np.nan, 2.0], "b": [np.nan, 1.0, 5.0]})
    for name in ("corr", "cov"):
        result = captured(frame, lambda d, n=name: getattr(d, n)())
        tm.assert_frame_equal(result, getattr(frame, name)())


@pytest.mark.parametrize(
    "columns",
    [["t", "g"], ["g", "t", "i"], ["i", "g"], ["t"], ["s", "t", "f"]],
    ids=str,
)
def test_describe_with_dates(frame, columns):
    frame = frame[columns].rename_axis(columns="which")
    frame["took"] = pd.to_timedelta(np.arange(N), unit="min")
    result = captured(frame, lambda d: d.describe())
    tm.assert_frame_equal(result, frame.describe())


def test_column_from_np_select(frame):
    def step(d):
        d = d.copy()
        d["size"] = np.select([d["g"] < -1, d["g"] < 1], ["low", "middle"], "high")
        return d

    tm.assert_frame_equal(captured(frame, step), step(frame))


@pytest.mark.parametrize(
    "texts", [["a", "", "long"], ["\u00e9", "a", "b"], ["a\0b", "a", ""]], ids=str
)
def test_column_of_numpy_texts(texts):
    frame = pd.DataFrame({"a": [1, 2, 3]})
    result = captured(frame, lambda d: d.assign(b=np.array(texts)))
    tm.assert_frame_equal(result, frame.assign(b=np.array(texts)))
