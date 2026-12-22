"""Regex replace of a pattern ending in ``.*$`` through its head
(pandas/lazy/backends/arrow/regex_tail.py)."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col
from pandas.lazy.backends.arrow import core as arrow_core
from pandas.lazy.backends.arrow.regex_tail import split_tail

pa = pytest.importorskip("pyarrow")
pc = pytest.importorskip("pyarrow.compute")

URL_HOST = r"^https?://(?:www\.)?([^/]+)/.*$"

MODES = [
    {"use_physical_planner": False},
    {"use_physical_planner": False, "optimize": False},
    {"use_physical_planner": True},
    {"use_physical_planner": True, "optimize": False},
]


@pytest.fixture(params=MODES, ids=["default", "plain", "physical", "physical-plain"])
def mode(request):
    return request.param


class TestSplit:
    @pytest.mark.parametrize(
        "pattern, replacement, head, pieces",
        [
            (URL_HOST, r"\1", r"^https?://(?:www\.)?(?P<g1>[^/]+)/", [1]),
            (URL_HOST, r"<\1>", r"^https?://(?:www\.)?(?P<g1>[^/]+)/", ["<", 1, ">"]),
            (r"^(a)(b)?.*$", r"\2\\\1", r"^(?P<g1>a)(?P<g2>b)?", [2, "\\", 1]),
            (r"^([]a(])x.*$", r"\1", r"^(?P<g1>[]a(])x", [1]),
            (r"^(\()(.).*$", r"\2", r"^(?P<g1>\()(?P<g2>.)", [2]),
            (r"^(a)x.*$", "", r"^(?P<g1>a)x", []),
        ],
    )
    def test_split(self, pattern, replacement, head, pieces):
        split = split_tail(pattern, replacement)
        assert split is not None
        assert split.named_head == head
        assert split.pieces == pieces

    @pytest.mark.parametrize(
        "pattern, replacement",
        [
            (URL_HOST, r"\0"),  # the whole match runs past the head
            (URL_HOST, r"\2"),  # no such group
            (URL_HOST, r"\n"),  # not a group reference
            (URL_HOST, "x\\"),
            (r"^https?://([^/]+)/", r"\1"),  # no tail
            (r"^(a).*?$", r"\1"),  # lazy tail
            (r"^(a)\.*$", r"\1"),  # escaped dot
            (r"^(a)\\.*$", r"\1"),  # escaped backslash, then a real tail
            (r"(a).*$", r"\1"),  # not anchored at the start
            (r"^a|(b).*$", r"\1"),  # alternation at the top
            (r"^(?i)(a).*$", r"\1"),  # flags
            (r"^(?s)(a).*$", r"\1"),
            (r"^(?P<host>a).*$", r"\1"),  # named group
            (r"^([[:alpha:]]+).*$", r"\1"),  # POSIX class
            (r"^(a)$", r"\1"),
            (r"^(a.*$", r"\1"),  # does not parse
            (r"^a.*$", "x"),  # no group
        ],
    )
    def test_not_split(self, pattern, replacement):
        split = split_tail(pattern, replacement)
        if pattern == r"^(a)\\.*$":
            # ``\\`` is a literal backslash: the tail is a real ``.*$``
            assert split is not None and split.named_head == r"^(?P<g1>a)\\"
        else:
            assert split is None


def _texts(rng, n, trailing_newline=True):
    hosts = ["a.com", "www.b.org", "c.ru", "яндекс.рф", "x"]
    starts = ["http://", "https://", "ftp://", "", "http:/"]
    tails = ["/", "/p/q?x=1", "", "/a\nb", "\n/", "/日本"]
    if trailing_newline:
        tails.append("/\n")
    return [
        starts[rng.integers(len(starts))]
        + hosts[rng.integers(len(hosts))]
        + tails[rng.integers(len(tails))]
        for _ in range(n)
    ]


@pytest.mark.parametrize(
    "pattern, replacement",
    [
        (URL_HOST, r"\1"),
        (URL_HOST, r"[\1]"),
        (r"^(https?)://(www\.)?([^/]*).*$", r"\3|\2|\1\\"),
        (r"^(x)?(h)?.*$", r"\2\1"),
        (r"^([a-z]+):.*$", ""),
    ],
)
@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("type_", ["string", "large_string"])
def test_same_as_arrow(pattern, replacement, seed, type_):
    rng = np.random.default_rng(seed)
    values = _texts(rng, 300)
    values[5] = None
    values[9] = ""
    arr = pa.array(values, type=getattr(pa, type_)())
    split = split_tail(pattern, replacement)
    assert split is not None
    want = pc.replace_substring_regex(arr, pattern, replacement)
    assert split.apply(arr).equals(want)
    for lo, length in [(0, 0), (3, 40), (100, 200), (299, 1)]:
        piece = arr.slice(lo, length)
        assert split.apply(piece).equals(want.slice(lo, length))
    chunked = pa.chunked_array([arr.slice(0, 120), arr.slice(120)])
    assert split.apply(chunked).combine_chunks().equals(want)


@pytest.mark.parametrize("storage", ["str", "string[pyarrow]"])
@pytest.mark.parametrize("threads", [1, 4])
def test_query_matches_eager(mode, storage, threads, monkeypatch):
    # the row split across threads starts at a million rows; use it here
    monkeypatch.setattr(arrow_core, "_PARALLEL_ELEMENTWISE_MIN_ROWS", 16)
    rng = np.random.default_rng(3)
    # values ending in a newline included: Python's ``$`` matches before
    # one and RE2's does not; those rows are answered with Python's re
    # (backends/arrow/regex_compat.py), as eager does
    values = _texts(rng, 500)
    values[7] = None
    frame = pd.DataFrame({"u": pd.array(values, dtype=storage)})
    expected = frame.assign(h=frame["u"].str.replace(URL_HOST, r"\1", regex=True))
    with pd.option_context("compute.lazy.threads", threads):
        result = (
            frame.lazy()
            .with_columns(col("u").str.replace(URL_HOST, r"\1").alias("h"))
            .collect(**mode)
        )
    tm.assert_frame_equal(result, expected)
