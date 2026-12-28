"""
One-byte dictionary codes of low-cardinality string columns
(pandas/lazy/backends/arrow/codes.py) and the tests answered from them.
"""

import gc

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col

pa = pytest.importorskip("pyarrow")

from pandas.lazy.backends.arrow import codes

WORDS = ["AIR", "REG AIR", "MAIL", "SHIP", "", "RAIL", "Zürich", "air"]


def _strings(n, nulls=True, seed=0, type_=None):
    rng = np.random.default_rng(seed)
    values = [WORDS[i] for i in rng.integers(0, len(WORDS), n)]
    if nulls:
        values[::17] = [None] * len(values[::17])
    return pa.array(values, type=type_ or pa.large_string())


@pytest.fixture
def coded_everywhere(monkeypatch):
    monkeypatch.setattr(codes, "_MIN_ROWS", 0)


class TestColumnCodes:
    @pytest.mark.parametrize("nulls", [True, False])
    @pytest.mark.parametrize("parallel", [True, False])
    @pytest.mark.parametrize("type_", [pa.string(), pa.large_string()])
    def test_codes_decode_to_the_column(self, monkeypatch, nulls, parallel, type_):
        monkeypatch.setattr(codes, "_MIN_ROWS", 0)
        monkeypatch.setattr(codes, "_PARALLEL_MIN_ROWS", 0 if parallel else 10**9)
        arr = _strings(5_000, nulls, type_=type_)
        coded = codes.column_codes(arr)
        assert coded.codes.dtype == np.uint8
        assert coded.has_null is nulls
        assert len(set(coded.dictionary.to_pylist())) == len(coded.dictionary)
        values = coded.test_values()
        index = coded.codes.astype(np.int64)
        index[coded.codes == 255] = len(coded.dictionary)
        assert values.take(pa.array(index)).equals(arr)

    def test_chunked_column_and_cache_identity(self, coded_everywhere):
        arr = pa.chunked_array([_strings(300)])
        first = codes.column_codes(arr)
        assert codes.column_codes(arr) is first
        assert codes.column_codes(arr, peek=True) is first

    def test_several_chunks(self, coded_everywhere):
        empty = _strings(0)
        arr = pa.chunked_array([_strings(300), empty, _strings(10).slice(3)])
        coded = codes.column_codes(arr)
        values = [*coded.dictionary.to_pylist(), *[None] * 256]
        assert [values[code] for code in coded.codes] == arr.to_pylist()

    def test_column_is_encoded_on_its_first_test(self, coded_everywhere):
        arr = _strings(1_000)
        assert codes.column_codes(arr, peek=True) is None
        coded = codes.column_codes(arr)
        assert codes.column_codes(arr, peek=True) is coded is not None

    @pytest.mark.parametrize("type_", [pa.string(), pa.large_string()])
    def test_texts_that_the_sample_misses(self, coded_everywhere, type_):
        # every text of a few bytes and more, with an equal start or zero bytes
        rare = [
            *("a" * n for n in range(20)),
            *("a" * n + "b" for n in range(20)),
            *("\0" * n for n in range(1, 12)),
            "aaaaaaaa\0",
        ]
        rows = ["common"] * 60_000
        for i, text in enumerate(rare):
            rows[16 * (7 * i + 3) + 1] = text
        rows[5] = None
        arr = pa.array(rows, type_)
        for column in (arr, arr.slice(4), pa.chunked_array([arr.slice(3), arr[:9]])):
            coded = codes.column_codes(column)
            values = [*coded.dictionary.to_pylist(), *[None] * 256]
            assert len(set(values)) == len(coded.dictionary) + 1
            assert [values[code] for code in coded.codes] == column.to_pylist()

    def test_too_many_texts_outside_the_sample(self, coded_everywhere):
        rows = ["common"] * 60_000
        for i in range(255):
            rows[200 * i + 7] = f"rare {i}"
        assert codes.column_codes(pa.array(rows)) is None
        rows[7] = "common"
        assert len(codes.column_codes(pa.array(rows)).dictionary) == 255

    def test_kernel_checks_its_rows(self):
        from pandas._libs.lazy_string import codes_of_texts

        offsets, data = np.array([0, 1, 2]), np.frombuffer(b"ab", np.uint8)
        none = np.empty(0, np.uint8)
        out = np.empty(3, np.uint8)
        for first, start, stop in ((0, 0, 3), (1, 0, 2), (-1, 0, 1), (0, -1, 1)):
            with pytest.raises(ValueError, match="outside the column"):
                codes_of_texts(
                    offsets, data, none, first, start, stop, offsets, data, out
                )

    def test_short_or_high_cardinality_or_other_types(self, monkeypatch):
        assert codes.column_codes(_strings(100)) is None  # under _MIN_ROWS
        monkeypatch.setattr(codes, "_MIN_ROWS", 0)
        many = pa.array([f"v{i}" for i in range(20_000)], type=pa.large_string())
        assert codes.column_codes(many) is None
        assert codes.column_codes(many) is None  # remembered, not retried
        at_limit = pa.array([f"v{i % 255}" for i in range(2_000)])
        assert len(codes.column_codes(at_limit).dictionary) == 255
        over = pa.array([f"v{i % 256}" for i in range(2_000)])
        assert codes.column_codes(over) is None
        assert codes.column_codes(pa.array([1, 2, 3])) is None
        assert codes.column_codes(np.array(["a", "b"], dtype=object)) is None

    def test_option_turns_codes_off(self, coded_everywhere):
        arr = _strings(200)
        with pd.option_context("compute.lazy.string_code_cache", False):
            assert codes.column_codes(arr) is None
        assert codes.column_codes(arr) is not None
        with pd.option_context("compute.lazy.string_code_cache", False):
            assert codes.column_codes(arr) is None

    def test_entry_is_dropped_with_the_array(self, coded_everywhere):
        arr = _strings(200)
        key = id(arr)
        codes.column_codes(arr)
        assert key in codes._CACHE
        del arr
        gc.collect()
        assert key not in codes._CACHE

    def test_lookup_matches_table_indexing(self, monkeypatch):
        monkeypatch.setattr(codes, "_MIN_ROWS", 0)
        monkeypatch.setattr(codes, "_PARALLEL_MIN_ROWS", 1_000)
        arr = _strings(4_321)
        coded = codes.column_codes(arr)
        rng = np.random.default_rng(1)
        table = rng.random(len(coded.test_values())) < 0.5
        index = coded.codes.astype(np.int64)
        index[coded.codes == 255] = len(coded.dictionary)
        tm.assert_numpy_array_equal(coded.lookup(table), table[index])


def _frame(n=4_000, dtype="string[pyarrow]", seed=0):
    rng = np.random.default_rng(seed)
    s = pd.array([WORDS[i] for i in rng.integers(0, len(WORDS), n)], dtype=dtype)
    s[::17] = pd.NA
    return pd.DataFrame(
        {
            "s": s,
            "t": pd.array([WORDS[i] for i in rng.integers(0, 4, n)], dtype=dtype),
            "k": rng.integers(0, 100, n),
            "f": rng.integers(0, 100, n).astype(float),
            "d": pd.Timestamp("1994-01-01")
            + pd.to_timedelta(rng.integers(0, 400, n), unit="D"),
            "a": rng.integers(0, 50, n),
            "b": rng.integers(0, 50, n),
        }
    )


TESTS = {
    "eq": lambda c: c == "MAIL",
    "ne": lambda c: c != "MAIL",
    "lt": lambda c: c < "MAIL",
    "ge": lambda c: c >= "MAIL",
    "isin": lambda c: c.isin(["AIR", "", "nope"]),
    "isin_empty": lambda c: c.isin([]),
    "is_null": lambda c: c.is_null(),
    "is_not_null": lambda c: c.is_not_null(),
    "startswith": lambda c: c.str.startswith("A"),
    "endswith": lambda c: c.str.endswith("AIR"),
    "contains": lambda c: c.str.contains("AI"),
    "contains_regex": lambda c: c.str.contains("^R.*L$"),
    "not_startswith": lambda c: ~c.str.startswith("A"),
    "or": lambda c: (c == "MAIL") | c.str.startswith("Z"),
    "and_not": lambda c: (c != "MAIL") & ~c.isin(["AIR", "SHIP"]),
    "not_null_or": lambda c: ~(c.is_null() | (c == "")),
}


def _on_and_off(build):
    with pd.option_context("compute.lazy.string_code_cache", False):
        off = build().collect(use_physical_planner=True)
    on = build().collect(use_physical_planner=True)
    return on, off


@pytest.mark.parametrize("dtype", ["string[pyarrow]", "str"])
@pytest.mark.parametrize("name", list(TESTS))
class TestCodedTests:
    def test_as_a_column(self, coded_everywhere, name, dtype):
        df = _frame(dtype=dtype)
        on, off = _on_and_off(
            lambda: df.lazy().select(col("k"), TESTS[name](col("s")).alias("r"))
        )
        assert codes.column_codes(df["s"].array._pa_array, peek=True) is not None
        tm.assert_frame_equal(on, off)

    def test_as_a_filter(self, coded_everywhere, name, dtype):
        df = _frame(dtype=dtype)
        on, off = _on_and_off(lambda: df.lazy().filter(TESTS[name](col("s"))))
        tm.assert_frame_equal(on, off)

    def test_next_to_other_conjuncts(self, coded_everywhere, name, dtype, monkeypatch):
        from pandas.lazy.physical import fused

        monkeypatch.setattr(fused, "_CONJUNCT_MIN_ROWS", 0)
        df = _frame(dtype=dtype)
        lo, hi = pd.Timestamp("1994-02-01"), pd.Timestamp("1994-05-01")
        for extra in [
            (col("d") >= lo) & (col("d") < hi),  # int64 range, sparse
            (col("f") > 10) & (col("f") <= 30),  # float range
            (col("k") >= 0) & (col("k") < 95),  # dense range
            col("a") < col("b"),
            (col("t") == "AIR")
            & (col("a") < col("b"))
            & (col("k") >= 5)
            & (col("k") < 40),
        ]:
            on, off = _on_and_off(
                lambda extra=extra: df.lazy().filter(TESTS[name](col("s")) & extra)
            )
            tm.assert_frame_equal(on, off)


class TestCodedPaths:
    def test_filter_runs_on_codes_and_matches_eager(
        self, coded_everywhere, monkeypatch
    ):
        from pandas.lazy.physical import (
            filter_tests,
            fused,
        )

        monkeypatch.setattr(fused, "_CONJUNCT_MIN_ROWS", 0)
        df = _frame(20_000)
        calls = []
        orig = filter_tests.selection_table

        def spy(result, coded):
            calls.append(1)
            return orig(result, coded)

        monkeypatch.setattr(filter_tests, "selection_table", spy)
        got = (
            df.lazy()
            .filter(
                col("s").isin(["MAIL", "SHIP"])
                & (col("k") >= 90)
                & (col("k") < 95)
                & (col("a") < col("b"))
            )
            .collect(use_physical_planner=True)
        )
        got2 = df.lazy().filter(col("s") == "RAIL").collect(use_physical_planner=True)
        assert calls
        want = df[
            df["s"].isin(["MAIL", "SHIP"])
            & (df["k"] >= 90)
            & (df["k"] < 95)
            & (df["a"] < df["b"])
        ]
        tm.assert_frame_equal(got, want.reset_index(drop=True))
        want2 = df[(df["s"] == "RAIL").fillna(False)]
        tm.assert_frame_equal(got2, want2.reset_index(drop=True))

    def test_assigning_into_the_column_is_seen(self, coded_everywhere):
        df = _frame(2_000)
        q = lambda: (
            df.lazy().filter(col("s") == "MAIL").collect(use_physical_planner=True)
        )
        before = len(q())
        assert before == (df["s"] == "MAIL").sum()
        df.loc[df["s"] == "MAIL", "s"] = "SHIP"
        assert len(q()) == 0
        df.loc[:9, "s"] = "MAIL"
        assert len(q()) == 10

    def test_group_by_a_coded_key_after_a_join(self, coded_everywhere, monkeypatch):
        from pandas.lazy.physical import (
            string_keys,
        )

        monkeypatch.setattr(string_keys, "CODE_KEYS_MIN_ROWS", 0)
        dim = _frame(300, seed=3).assign(k=np.arange(300))
        fact = pd.DataFrame(
            {
                "k": np.random.default_rng(4).integers(0, 300, 5_000),
                "v": np.arange(5_000.0),
            }
        )
        build = lambda: (
            fact.lazy()
            .join(dim.lazy().select(col("k"), col("s")), on="k")
            .group_by("s")
            .agg(col("v").sum().alias("v"))
        )
        build().collect(use_physical_planner=True)  # the key is coded now
        on, off = _on_and_off(build)
        tm.assert_frame_equal(on, off)


class TestRangeCodeRows:
    @pytest.mark.parametrize("n", [0, 1, 4_095, 4_096, 10_001])
    def test_kernels_match_numpy(self, n):
        from pandas._libs.lazy_fused_agg import (
            range_code_rows_f8,
            range_code_rows_i8,
        )

        rng = np.random.default_rng(n)
        ints = rng.integers(-50, 50, n)
        floats = rng.uniform(-50, 50, n)
        floats[::13] = np.nan
        floats[1::29] = 21.0
        floats[2::31] = -7.0
        code = rng.integers(0, 256, n).astype(np.uint8)
        table = (rng.random(256) < 0.4).view(np.uint8)
        keep = table.view(bool)[code]
        out = np.empty(max(n, 1), dtype=np.intp)
        for start, end in [(0, n), (n // 3, n - n // 4)]:
            rows = np.arange(start, end)
            k = range_code_rows_i8(ints, start, end, -7, 21, code, table, out)
            want = rows[(ints[rows] >= -7) & (ints[rows] <= 21) & keep[rows]]
            tm.assert_numpy_array_equal(out[:k], want.astype(np.intp))
            for lo_strict in (False, True):
                for hi_strict in (False, True):
                    k = range_code_rows_f8(
                        floats,
                        start,
                        end,
                        -7.0,
                        21.0,
                        lo_strict,
                        hi_strict,
                        code,
                        table,
                        out,
                    )
                    v = floats[rows]
                    with np.errstate(invalid="ignore"):
                        ok = (v > -7 if lo_strict else v >= -7) & (
                            v < 21 if hi_strict else v <= 21
                        )
                    want = rows[ok & keep[rows]]
                    tm.assert_numpy_array_equal(out[:k], want.astype(np.intp))

    def test_range_rows_with_codes(self):
        from pandas.lazy.physical.range_mask import range_rows

        rng = np.random.default_rng(8)
        n = 1_200_000  # parallel
        arrays = {"i": rng.integers(0, 100, n), "f": rng.uniform(0, 100, n)}
        code = rng.integers(0, 7, n).astype(np.uint8)
        table = np.zeros(256, dtype=bool)
        table[[1, 3]] = True
        for name, v in arrays.items():
            node = ((col(name) >= 10) & (col(name) < 30))._ir
            got = range_rows(arrays, node, None, code, table)
            want = np.flatnonzero((v >= 10) & (v < 30) & table[code])
            tm.assert_numpy_array_equal(got, want)
            assert range_rows(arrays, node, 0.01, code, table) is None
            assert range_rows(arrays, node, 0.2, code, table) is not None
