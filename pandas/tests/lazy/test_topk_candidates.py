"""Top-k by text or by several keys compares only candidate rows (those
whose first key is among the k smallest by a coarse number), and gives what
the full stable sort gives."""

import warnings

import numpy as np
import pyarrow as pa
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col
from pandas.lazy.backends.numpy.reductions import (
    numpy_max,
    numpy_min,
)
from pandas.lazy.backends.numpy.sort import numpy_top_k
from pandas.lazy.physical.groupby import (
    gates as physical_groupby_gates,
    reduce as physical_groupby_reduce,
)
from pandas.lazy.physical.sort import order

MODES = [
    {"use_physical_planner": False},
    {"use_physical_planner": False, "optimize": False},
    {"use_physical_planner": True},
    {"use_physical_planner": True, "optimize": False},
]


@pytest.fixture(params=MODES, ids=["default", "plain", "physical", "physical-plain"])
def mode(request):
    return request.param


@pytest.fixture(params=[1, 4], ids=["one-thread", "four-threads"])
def small_gates(request, monkeypatch):
    # the candidate search starts at 65,536 rows; run it on small frames
    monkeypatch.setattr(order, "_TOPK_PREFILTER_MIN_ROWS", 64)
    monkeypatch.setattr(order, "_TOPK_PREFILTER_CHUNK_ROWS", 64)
    with pd.option_context("compute.lazy.threads", request.param):
        yield


# texts that tie on their first eight bytes, differ only past them, differ
# only in a trailing zero byte, and non-ASCII text
TEXTS = [
    "",
    "a",
    "a\x00",
    "a\x00\x00",
    "aaaaaaaa",
    "aaaaaaaab",
    "aaaaaaaac",
    "aaaaaaa",
    "b",
    "http://example.com/a",
    "http://example.com/b",
    "http://exam",
    "zzzz",
    "ü",
    "üü",
    "日本語",
    "\x7f",
    " leading space",
]


def _frame(n=4000, seed=0, text="str"):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "text": pd.Series(rng.choice(np.array(TEXTS, dtype=object), n)).astype(
                text
            ),
            "when": pd.Timestamp("2020-01-01")
            + pd.to_timedelta(rng.integers(0, 300, n), unit="s"),
            "delta": pd.to_timedelta(rng.integers(-50, 50, n), unit="min"),
            "number": rng.integers(0, 40, n),
            "id": np.arange(n),
        }
    )
    return frame


def _expected(frame, by, descending, k):
    ascending = [not d for d in descending]
    return (
        frame.sort_values(by, ascending=ascending, kind="stable")
        .head(k)
        .reset_index(drop=True)
    )


BY = [
    (["text"], [False]),
    (["text"], [True]),
    (["when", "text"], [False, False]),
    (["when", "text"], [True, False]),
    (["text", "when"], [False, True]),
    (["text", "number"], [True, True]),
    (["delta", "number"], [False, True]),
    (["when"], [False]),
    (["when"], [True]),
    (["delta"], [True]),
]


@pytest.mark.parametrize(
    "by, descending", BY, ids=["+".join(b) + str(d) for b, d in BY]
)
@pytest.mark.parametrize("k", [1, 10, 200])
@pytest.mark.parametrize("text", ["str", "string[pyarrow]"])
def test_matches_the_stable_sort(by, descending, k, text, mode, small_gates):
    frame = _frame(text=text)
    result = frame.lazy().sort(*by, descending=descending).head(k).collect(**mode)
    expected = _expected(frame, by, descending, k)
    # rows that tie on every key may come in any order from a single-key
    # top-k: compare the keys, and the rows where the keys decide
    tm.assert_frame_equal(result[by].reset_index(drop=True), expected[by])
    if len(by) > 1:
        tm.assert_frame_equal(result.reset_index(drop=True), expected)


@pytest.mark.parametrize("descending", [False, True])
def test_after_a_filter(descending, mode, small_gates):
    frame = _frame()
    result = (
        frame.lazy()
        .filter(col("text") != "")
        .select("text")
        .sort("text", descending=descending)
        .head(10)
        .collect(**mode)
    )
    kept = frame.loc[frame["text"] != "", ["text"]]
    expected = _expected(kept, ["text"], [descending], 10)
    tm.assert_frame_equal(result.reset_index(drop=True), expected)


@pytest.mark.parametrize("column", ["text", "when"])
@pytest.mark.parametrize("descending", [False, True])
def test_missing_values_sort_last(column, descending, mode, small_gates):
    frame = _frame()
    frame.loc[::7, column] = None
    result = (
        frame.lazy()
        .sort(column, "id", descending=[descending, False])
        .head(650)
        .collect(**mode)
    )
    expected = (
        frame.sort_values(
            [column, "id"],
            ascending=[not descending, True],
            kind="stable",
            na_position="last",
        )
        .head(650)
        .reset_index(drop=True)
    )
    tm.assert_frame_equal(result.reset_index(drop=True), expected)


class TestPrefixKeys:
    def test_order_as_the_text(self):
        from pandas._libs.lazy_groupby import string_prefix_keys

        texts = sorted(set(TEXTS) | {"x" * i for i in range(12)}, key=str.encode)
        arr = pa.array(texts, type=pa.large_string())
        offsets = np.frombuffer(arr.buffers()[1], dtype=np.int64, count=len(texts) + 1)
        data = np.frombuffer(arr.buffers()[2], dtype=np.uint8)
        keys = np.empty(len(texts), dtype=np.uint64)
        string_prefix_keys(np.ascontiguousarray(offsets), data, keys, 0, len(texts))
        # never out of order; equal only for a shared eight-byte prefix
        assert (keys[1:] >= keys[:-1]).all()
        for i in range(len(texts) - 1):
            a = texts[i].encode()[:8].rstrip(b"\x00")
            b = texts[i + 1].encode()[:8].rstrip(b"\x00")
            assert (keys[i] == keys[i + 1]) == (a == b)

    def test_coarse_key_of_text(self, small_gates):
        arr = pa.chunked_array([pa.array(TEXTS[:9]), pa.array(TEXTS[9:])])
        up = order._coarse_key(arr, False)
        down = order._coarse_key(arr, True)
        by = np.argsort([t.encode() for t in TEXTS], kind="stable")
        assert (np.diff(up[by].astype(object)) >= 0).all()
        assert (np.diff(down[by].astype(object)) <= 0).all()

    @pytest.mark.parametrize(
        "arr",
        [
            pa.array(["a", None, "b"]),
            np.array(["a", "b"], dtype=object),
        ],
        ids=["text-null", "object"],
    )
    def test_no_coarse_key(self, arr):
        assert order._coarse_key(arr, False) is None


class TestDatetimeReductions:
    @pytest.mark.parametrize("unit", ["s", "ms", "us", "ns", "D"])
    @pytest.mark.parametrize("kind", ["M8", "m8"])
    @pytest.mark.parametrize("missing", ["none", "some", "all"])
    def test_min_max(self, unit, kind, missing):
        arr = np.array([5, 3, 9, -4, 0], dtype=np.int64).view(f"{kind}[{unit}]").copy()
        if missing == "some":
            arr[[0, 3]] = "NaT"
        elif missing == "all":
            arr[:] = "NaT"
        series = pd.Series(arr)
        for kernel, expected in ((numpy_min, series.min()), (numpy_max, series.max())):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                result = kernel(arr)
            if missing == "all":
                assert np.isnat(result)
                continue
            assert result.dtype == arr.dtype
            wrap = pd.Timestamp if kind == "M8" else pd.Timedelta
            assert wrap(result) == expected

    @pytest.mark.parametrize("values", [[np.nan, np.nan], [1.5, np.nan, -2.0], [3.0]])
    def test_float_min_max_do_not_warn(self, values):
        arr = np.array(values)
        with tm.assert_produces_warning(None):
            low, high = numpy_min(arr), numpy_max(arr)
        series = pd.Series(arr)
        tm.assert_almost_equal(float(low), float(series.min()))
        tm.assert_almost_equal(float(high), float(series.max()))

    @pytest.mark.parametrize("order", ["ascending", "descending"])
    @pytest.mark.parametrize("kind", ["M8[s]", "m8[ms]"])
    def test_select_k(self, order, kind):
        rng = np.random.default_rng(1)
        arr = rng.integers(-500, 500, 3000).view(kind)
        result = numpy_top_k(arr, 25, order == "descending")
        expected = np.argsort(
            -arr.view(np.int64) if order == "descending" else arr.view(np.int64),
            kind="stable",
        )[:25]
        tm.assert_numpy_array_equal(np.asarray(result), expected)

    @pytest.mark.parametrize("order", ["ascending", "descending"])
    @pytest.mark.parametrize("dtype", ["i8", "i4", "u2", "i1"])
    @pytest.mark.parametrize("k", [1, 3, 10])
    def test_select_k_of_many_ties(self, order, dtype, k):
        # (a heap of k: np.partition degenerates on values that nearly
        # all tie) ties keep the earliest rows, as a stable sort
        rng = np.random.default_rng(2)
        arr = np.ones(5000, dtype=dtype)
        arr[rng.choice(5000, 4, replace=False)] = 2
        arr[rng.choice(5000, 3, replace=False)] = 0
        result = numpy_top_k(arr, k, order == "descending")
        key = -arr.astype(np.int64) if order == "descending" else arr
        expected = np.argsort(key, kind="stable")[:k]
        tm.assert_numpy_array_equal(np.asarray(result), expected)


def test_scattered_ids_of_a_large_source_are_not_checked(monkeypatch):
    # hashing a whole source column to prove a key unique costs more than
    # grouping by every key: the guard says "not known"
    ids = np.random.default_rng(0).permutation(np.arange(2000, dtype=np.int64)) * 2**40
    frame = pd.DataFrame({"id": ids})
    assert physical_groupby_reduce._source_key_unique(frame, "id") is True
    monkeypatch.setattr(physical_groupby_gates, "PARALLEL_FACTORIZE_MIN_ROWS", 1000)
    assert physical_groupby_reduce._source_key_unique(frame, "id") is False
    # the cheap proofs still hold at any size
    assert physical_groupby_reduce._source_key_unique(
        pd.DataFrame({"id": np.sort(ids)}), "id"
    )
    assert physical_groupby_reduce._source_key_unique(
        pd.DataFrame({"id": np.random.default_rng(1).permutation(2000)}), "id"
    )


@pytest.mark.parametrize("down", [False, True])
@pytest.mark.parametrize("k", [1, 10, 300, 900])
def test_arrow_numbers_and_flags(k, down, small_gates):
    """Missing values and NaN come last, by either direction."""
    rng = np.random.default_rng(k)
    n = 1_000
    some = [None, np.nan, np.inf, -np.inf, 0.0, -0.0, 1.5, -2.5]
    floats = pa.array(rng.choice(np.array(some, dtype=object), n), pa.float64())
    flags = pa.array(rng.choice(np.array([None, True, False], dtype=object), n))
    row = pa.array(np.arange(n))
    for first in (floats, floats.cast(pa.float32()), flags):
        keys = [first, pa.chunked_array([row])]
        found = order.first_in_order(keys, (down, not down), k)
        expected = order.row_order(keys, (down, not down))[:k]
        assert np.asarray(found).tolist() == np.asarray(expected).tolist()
        assert (
            order._candidates([first], (down,), k) is None
            or len(order._candidates([first], (down,), k)) >= k
        )


@pytest.mark.parametrize("down", [False, True])
@pytest.mark.parametrize("missing", [0.0, 0.1, 0.995])
@pytest.mark.parametrize("k", [1, 10, 300])
def test_texts_that_begin_alike(k, missing, down, small_gates):
    """Ids with the same first bytes, and texts of which some are missing."""
    rng = np.random.default_rng(k)
    gaps = rng.random(2_000) < missing
    ids = [f"AAAAAAAA{number:04}" for number in rng.integers(0, 700, 2_000)]
    texts = pa.array([None if gap else i for i, gap in zip(ids, gaps, strict=True)])
    row = pa.array(np.arange(2_000))
    for first in (texts, pa.chunked_array([texts[:900], texts[900:]])):
        keys = [first, pa.chunked_array([row])]
        found = order.first_in_order(keys, (down, not down), k)
        expected = order.row_order(keys, (down, not down))[:k]
        assert np.asarray(found).tolist() == np.asarray(expected).tolist()
        candidates = order._candidates(keys, (down, not down), k)
        if missing < 0.5 and k < 300:
            assert k <= len(candidates) < 200
