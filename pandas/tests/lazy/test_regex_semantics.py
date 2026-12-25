"""Regex calls answer as eager pandas does on every storage and in every
evaluator (pandas/lazy/backends/arrow/regex_compat.py).

Eager runs a ``str`` / ``string[pyarrow]`` column's regex through Arrow's
RE2 only where RE2 and Python's ``re`` agree; the physical engine used RE2
on every row."""

import re

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col
from pandas.lazy.backends.arrow import core as arrow_core
from pandas.lazy.backends.arrow.regex_compat import python_rows

pa = pytest.importorskip("pyarrow")

# eager's advice for ``contains`` of a pattern with groups
pytestmark = pytest.mark.filterwarnings(
    "ignore:This pattern is interpreted as a regular expression:UserWarning"
)

MODES = [
    {"use_physical_planner": False},
    {"use_physical_planner": False, "optimize": False},
    {"use_physical_planner": True},
    {"use_physical_planner": True, "optimize": False},
]

TEXTS = [
    "abc",
    "ab\n",
    "a\nb",
    "x1y",
    "é1ü",
    "naïve word",
    "a\x0bb",
    "  a b ",
    None,
    "",
    "ABC",
    "foo.bar\n",
    "日本語2",
    "cat\n\n",
]

PATTERNS = [
    r"(?s)a.*b",
    r"a.*b",
    r"b$",
    r"^a",
    r"\w+",
    r"\d",
    r"\bword",
    r"\Bor",
    r"\s",
    r"a(?=b)",
    r"(a)\1",
    r"b\Z",
    r".$",
    r"[a-z]+$",
    r"(\w)(\w)",
    r"\u00e9",
    r"a.*b",
    r"^(\w+)\s.*$",
]

STORAGES = ["str", "string[pyarrow]", "string[python]", object]


def _replacement(pattern):
    return "<\\1>" if re.compile(pattern).groups else "#"


OPS = {
    "contains": (lambda c, p: c.str.contains(p), lambda s, p: s.str.contains(p)),
    "replace": (
        lambda c, p: c.str.replace(p, _replacement(p)),
        lambda s, p: s.str.replace(p, _replacement(p), regex=True),
    ),
    "count": (lambda c, p: c.str.count(p), lambda s, p: s.str.count(p)),
    "match": (lambda c, p: c.str.match(p), lambda s, p: s.str.match(p)),
}


@pytest.fixture(params=MODES, ids=["default", "plain", "physical", "physical-plain"])
def mode(request):
    return request.param


def _frame(storage, repeat=1):
    values = TEXTS * repeat
    if storage is object:
        return pd.DataFrame({"s": pd.Series(values, dtype=object)})
    return pd.DataFrame({"s": pd.array(values, dtype=storage)})


@pytest.mark.parametrize("storage", STORAGES, ids=str)
@pytest.mark.parametrize("op", list(OPS))
@pytest.mark.parametrize("pattern", PATTERNS)
def test_matches_eager(storage, op, pattern, mode):
    frame = _frame(storage)
    lazy_op, eager_op = OPS[op]
    expected = eager_op(frame["s"], pattern).rename("r")
    result = frame.lazy().select(lazy_op(col("s"), pattern).alias("r")).collect(**mode)
    tm.assert_series_equal(result["r"], expected)


@pytest.mark.parametrize("pattern", [r"b$", r"\w+", r"^(\w+)\s.*$", r"[a-z]+$"])
@pytest.mark.parametrize("op", list(OPS))
def test_rows_split_across_threads(pattern, op, monkeypatch):
    # the row split across threads starts at a million rows; use it here
    monkeypatch.setattr(arrow_core, "_PARALLEL_ELEMENTWISE_MIN_ROWS", 16)
    frame = _frame("str", repeat=9)
    lazy_op, eager_op = OPS[op]
    expected = eager_op(frame["s"], pattern).rename("r")
    with pd.option_context("compute.lazy.threads", 4):
        result = (
            frame.lazy()
            .select(lazy_op(col("s"), pattern).alias("r"))
            .collect(use_physical_planner=True)
        )
    tm.assert_series_equal(result["r"], expected)


@pytest.mark.parametrize("pattern", [r"b$", r"\d", r"\s", r"a.*b"])
def test_filter(pattern, mode):
    frame = _frame("str", repeat=2).assign(i=np.arange(2 * len(TEXTS)))
    expected = frame.loc[frame["s"].str.contains(pattern), ["i"]]
    result = (
        frame.lazy().filter(col("s").str.contains(pattern)).select("i").collect(**mode)
    )
    tm.assert_frame_equal(
        result.reset_index(drop=True), expected.reset_index(drop=True)
    )


class TestPythonRows:
    @pytest.mark.parametrize(
        "pattern, whole, non_ascii, trailing",
        [
            (r"abc", False, False, False),
            (r"a.*b", False, False, False),
            (r"^a", False, False, False),
            (r"b\Z", False, False, False),
            (r"b$", False, False, True),
            (r"\w", False, True, False),
            (r"[\d]", False, True, False),
            (r"\bx", False, True, False),
            (r"\w+$", False, True, True),
            (r"\s", True, False, False),
            (r"a(?!b)", True, False, False),
            (r"(a)\1", True, False, False),
            (r"\u00e9", True, False, False),
        ],
    )
    def test_rule(self, pattern, whole, non_ascii, trailing):
        rows = python_rows(pattern)
        assert (rows.whole, rows.non_ascii, rows.trailing_newline) == (
            whole,
            non_ascii,
            trailing,
        )

    def test_mask_skips_missing_rows(self):
        arr = pa.array(["é", None, "a\n", "a"], type=pa.large_string())
        mask = python_rows(r"\w$").mask(arr)
        tm.assert_numpy_array_equal(mask, np.array([True, False, True, False]))
        assert python_rows(r"\w").mask(pa.array(["a", None])) is None
