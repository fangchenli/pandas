"""The byte matcher for the head of an anchored regex (regex_tail), and the
grouped min / max of text without Arrow's hash table."""

import random
import re

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col

pa = pytest.importorskip("pyarrow")
pc = pytest.importorskip("pyarrow.compute")

from pandas.lazy.backends.arrow.regex_tail import (
    compile_head,
    split_tail,
)
from pandas.lazy.backends.arrow.string import grouped_text_extremes

HOST = r"^https?://(?:www\.)?([^/]+)/.*$"


class TestHeadProgram:
    @pytest.mark.parametrize(
        "pattern",
        [
            HOST,
            r"^(a|ab)(c|bcd)(d*).*$",
            r"^([a-c]+?)b.*$",
            r"^(.)(é+)?.*$",
            r"^(x{1,3})(y?).*$",
        ],
    )
    def test_compiles(self, pattern):
        assert compile_head(pattern) is not None

    @pytest.mark.parametrize(
        "pattern",
        [
            r"^(\d+).*$",  # a class Python reads as Unicode digits
            r"^(?i:a)(b).*$",  # flags in a group
            r"^(a)\1.*$",  # a back-reference
            r"^(a*)*.*$",  # a loop that can match nothing
            r"^([é-ü]).*$",  # a range outside ASCII
        ],
    )
    def test_refuses(self, pattern):
        assert compile_head(pattern) is None

    def test_backtracks_out_of_an_optional_group(self):
        # with "www." taken the host would be empty: give it back
        tail = split_tail(HOST, r"\1")
        arr = pa.array(["http://www./x", "https://www.a.org/b", "http://é.fr/é"])
        assert tail.apply(arr).to_pylist() == ["www.", "a.org", "é.fr"]

    @pytest.mark.parametrize("seed", range(4))
    def test_random_patterns_answer_as_re2_and_python(self, seed):
        rng = random.Random(seed)
        alphabet = "ab/.:wé-1"

        def atom(depth):
            k = rng.random()
            if k < 0.35:
                return re.escape(rng.choice(alphabet))
            if k < 0.5:
                return rng.choice(["[^/]", "[a-c]", "[^a.]", "[ab/]", "."])
            if k < 0.65 and depth < 3:
                return "(" + sequence(depth + 1) + ")"
            if k < 0.75 and depth < 3:
                return "(?:" + sequence(depth + 1) + ")"
            if k < 0.85 and depth < 3:
                return "(?:" + sequence(depth + 1) + "|" + sequence(depth + 1) + ")"
            return re.escape(rng.choice(alphabet))

        def sequence(depth):
            out = ""
            for _ in range(rng.randint(1, 3)):
                piece = atom(depth)
                q = rng.random()
                quantifier = (
                    "?"
                    if q < 0.15
                    else "+"
                    if q < 0.25
                    else "*"
                    if q < 0.32
                    else "{1,3}"
                    if q < 0.38
                    else "+?"
                    if q < 0.42
                    else "??"
                    if q < 0.45
                    else ""
                )
                out += piece + quantifier
            return out

        checked = 0
        for _ in range(150):
            pattern = "^(" + sequence(0) + ").*$"
            replacement = rng.choice([r"\1", r"<\1>", "z"])
            tail = split_tail(pattern, replacement)
            if tail is None or tail.head is None:
                continue
            values = [
                "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 10)))
                for _ in range(40)
            ] + [None, "", "a\nb"]
            for arrow_type in (pa.large_string(), pa.string()):
                arr = pa.array(values, arrow_type)
                expected = pc.replace_substring_regex(arr, pattern, replacement)
                assert tail.apply(arr).to_pylist() == expected.to_pylist(), pattern
                sliced = arr.slice(3, 30)
                assert (
                    tail.apply(sliced).to_pylist()
                    == (
                        pc.replace_substring_regex(sliced, pattern, replacement)
                    ).to_pylist()
                )
            python = [
                None if v is None else re.sub(pattern, replacement, v)
                for v in values
                if v is None or "\n" not in v
            ]
            no_newline = pa.array([v for v in values if v is None or "\n" not in v])
            assert tail.apply(no_newline).to_pylist() == python
            checked += 1
        assert checked > 100


class TestGroupedTextExtremes:
    @pytest.mark.parametrize("want_max", [False, True])
    @pytest.mark.parametrize("chunked", [False, True])
    def test_against_python(self, want_max, chunked):
        rng = np.random.default_rng(0)
        n = 300_000  # large enough for the threaded parts
        words = ["", "a", "ab", "b", "é", "éa", "zz", "a\x00", None]
        values = [words[i] for i in rng.integers(0, len(words), n)]
        codes = rng.integers(-1, 40, n)  # -1: dropped
        arr = pa.array(values, pa.large_string())
        if chunked:
            arr = pa.chunked_array([arr.slice(0, 1000), arr.slice(1000)])
        got = grouped_text_extremes(arr, codes, 41, want_max).to_pylist()
        expected = [None] * 41
        for value, g in zip(values, codes, strict=True):
            if g < 0 or value is None:
                continue
            have = expected[g]
            if have is None or (value > have if want_max else value < have):
                expected[g] = value
        assert got == expected

    def test_through_a_group_by(self):
        rng = np.random.default_rng(1)
        n = 200_000
        df = pd.DataFrame(
            {
                "k": rng.integers(0, 50, n),
                "s": pd.Series(rng.choice(["x", "yy", "é", None, "a"], n), dtype="str"),
                "l": pd.Series(rng.integers(0, 9, n), dtype="int64[pyarrow]"),
            }
        )
        query = (
            df.lazy()
            .group_by("k")
            .agg(
                col("s").min().alias("lo"),
                col("s").max().alias("hi"),
                col("s").count().alias("n"),
                col("l").mean().alias("m"),
            )
        )
        physical = query.collect(use_physical_planner=True)
        tm.assert_frame_equal(physical, query.collect(use_physical_planner=False))
