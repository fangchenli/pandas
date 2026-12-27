"""
One-pass range predicates, range-union merging and masked string tests
used by conjunct-at-a-time filtering (pandas/lazy/physical/range_mask.py,
pandas/lazy/physical/fused.py).
"""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col
from pandas.lazy.physical.range_mask import (
    as_range,
    merge_range_union,
    pair_ranges,
    range_mask,
    range_rows,
)

pa = pytest.importorskip("pyarrow")


def _ir(expr):
    return expr._ir


class TestMergeRangeUnion:
    def _merged(self, expr):
        out = merge_range_union(_ir(expr))
        rng = as_range(out)
        if rng is None:
            return None
        lo, hi = rng[1], rng[2]
        return lo.function, lo.args[1].value, hi.function, hi.args[1].value

    def test_overlapping_and_touching_ranges_merge(self):
        q = col("q")
        expr = (
            ((q >= 1) & (q <= 11)) | ((q >= 10) & (q <= 20)) | ((q >= 20) & (q <= 30))
        )
        assert self._merged(expr) == ("greater_equal", 1, "less_equal", 30)

    def test_order_of_the_ranges_does_not_matter(self):
        q = col("q")
        expr = ((q >= 20) & (q <= 30)) | ((q <= 11) & (q >= 1)) | ((q > 5) & (q < 25))
        assert self._merged(expr) == ("greater_equal", 1, "less_equal", 30)

    def test_touching_point_needs_one_inclusive_side(self):
        q = col("q")
        # 10 itself is in neither range: a gap, left alone
        assert self._merged(((q >= 1) & (q < 10)) | ((q > 10) & (q <= 20))) is None
        got = self._merged(((q >= 1) & (q < 10)) | ((q >= 10) & (q < 20)))
        assert got == ("greater_equal", 1, "less", 20)

    def test_strictness_of_the_covering_bounds_is_kept(self):
        q = col("q")
        got = self._merged(((q > 1) & (q <= 10)) | ((q >= 1) & (q < 10)))
        assert got == ("greater_equal", 1, "less_equal", 10)

    @pytest.mark.parametrize(
        "expr",
        [
            ((col("q") >= 1) & (col("q") <= 5)) | ((col("q") >= 7) & (col("q") <= 9)),
            ((col("q") >= 1) & (col("q") <= 5)) | ((col("r") >= 2) & (col("r") <= 9)),
            ((col("q") >= 1) & (col("q") <= 5)) | (col("q") >= 3),
            ((col("q") >= 5) & (col("q") <= 1)) | ((col("q") >= 0) & (col("q") <= 9)),
            ((col("q") >= "a") & (col("q") <= "c"))
            | ((col("q") >= "b") & (col("q") <= "d")),
        ],
        ids=["gap", "two-columns", "half-open-leaf", "empty-leaf", "strings"],
    )
    def test_left_alone(self, expr):
        node = _ir(expr)
        assert merge_range_union(node) is node


class TestPairRanges:
    def test_lone_lower_and_upper_bound_are_joined(self):
        parts = [
            _ir(col("d") >= 3),
            _ir(col("s") == "x"),
            _ir(col("d") < 9),
            _ir(col("e") > 1),
        ]
        out = pair_ranges(parts)
        assert len(out) == 3
        assert as_range(out[0])[0] == "d"
        assert out[1] is parts[1]
        assert out[2] is parts[3]

    def test_two_bounds_on_one_side_are_not_joined(self):
        parts = [_ir(col("d") >= 3), _ir(col("d") > 5)]
        assert pair_ranges(parts) == parts


class TestRangeMask:
    @pytest.mark.parametrize("lo_op", ["ge", "gt"])
    @pytest.mark.parametrize("hi_op", ["le", "lt"])
    @pytest.mark.parametrize("n", [1000, 1_200_000])  # serial; parallel
    def test_int64_and_float64_match_numpy(self, lo_op, hi_op, n):
        rng = np.random.default_rng(0)
        ints = rng.integers(-50, 50, n)
        floats = rng.uniform(-50, 50, n)
        floats[::97] = np.nan
        arrays = {"i": ints, "f": floats}
        for name, values in arrays.items():
            c = col(name)
            lo = c >= -7 if lo_op == "ge" else c > -7
            hi = c <= 21 if hi_op == "le" else c < 21
            want = (values >= -7 if lo_op == "ge" else values > -7) & (
                values <= 21 if hi_op == "le" else values < 21
            )
            got = range_mask(arrays, _ir(lo & hi))
            tm.assert_numpy_array_equal(got, want)
            # bounds given upper-first are the same range
            tm.assert_numpy_array_equal(range_mask(arrays, _ir(hi & lo)), want)

    def test_float_bounds_on_a_float_column(self):
        f = np.array([0.1, 0.25, 0.5, 0.75, np.nan, -np.inf, np.inf])
        got = range_mask({"f": f}, _ir((col("f") > 0.25) & (col("f") <= 0.75)))
        tm.assert_numpy_array_equal(got, (f > 0.25) & (f <= 0.75))

    @pytest.mark.parametrize("unit", ["us", "ns", "s"])
    def test_datetime_with_nat(self, unit):
        d = pd.date_range("1994-01-01", periods=800, freq="D").to_numpy()
        d = d.astype(f"datetime64[{unit}]").copy()
        d[::13] = np.datetime64("NaT", unit)
        lo, hi = pd.Timestamp("1994-06-01"), pd.Timestamp("1995-06-01")
        got = range_mask({"d": d}, _ir((col("d") >= lo) & (col("d") < hi)))
        want = (d >= lo.to_datetime64()) & (d < hi.to_datetime64())
        tm.assert_numpy_array_equal(got, want)

    def test_empty_range_is_all_false(self):
        i = np.arange(10)
        got = range_mask({"i": i}, _ir((col("i") > 5) & (col("i") < 6)))
        assert not got.any()

    @pytest.mark.parametrize(
        "arrays, expr",
        [
            ({"i": np.arange(10)}, (col("i") >= 1.5) & (col("i") <= 5)),
            ({"i": np.arange(10, dtype="int32")}, (col("i") >= 1) & (col("i") <= 5)),
            ({"i": np.arange(10)}, (col("i") >= 1) & (col("j") <= 5)),
            ({"i": np.arange(10)}, (col("i") >= 1) & (col("i") >= 5)),
            ({"s": pa.array(["a", "b"])}, (col("s") >= "a") & (col("s") <= "b")),
            (
                {"d": np.array(["2020-01-01T00:00:01"], dtype="datetime64[s]")},
                # a sub-second literal does not convert exactly to seconds
                (col("d") >= pd.Timestamp("2020-01-01 00:00:00.5"))
                & (col("d") < pd.Timestamp("2021-01-01")),
            ),
        ],
        ids=[
            "float-bound-on-int",
            "int32",
            "two-columns",
            "same-side",
            "arrow",
            "inexact-datetime",
        ],
    )
    def test_not_a_supported_range(self, arrays, expr):
        assert range_mask(arrays, _ir(expr)) is None


class TestFilterEndToEnd:
    """Conjunctive filters through the engine against eager pandas."""

    @pytest.fixture
    def frame(self):
        rng = np.random.default_rng(3)
        n = 250_000  # above the conjunct-at-a-time gate
        modes = np.array(["AIR", "REG AIR", "MAIL", "SHIP", "", "DELIVER IN PERSON"])
        s = pd.array(modes[rng.integers(0, len(modes), n)], dtype="string[pyarrow]")
        s[::101] = pd.NA
        return pd.DataFrame(
            {
                "q": rng.integers(0, 60, n).astype(float),
                "k": rng.integers(0, 1000, n),
                "d": pd.Timestamp("1994-01-01")
                + pd.to_timedelta(rng.integers(0, 900, n), unit="D"),
                "s": s,
                "v": rng.standard_normal(n),
            }
        )

    def _check(self, frame, pred, eager_mask):
        got = frame.lazy().filter(pred).collect(use_physical_planner=True)
        want = frame[eager_mask.fillna(False).astype(bool)].reset_index(drop=True)
        tm.assert_frame_equal(got, want)

    def test_union_of_ranges_with_string_tests(self, frame):
        q, s = col("q"), col("s")
        pred = (
            (((q >= 1) & (q <= 11)) | ((q >= 10) & (q <= 20)) | ((q >= 20) & (q <= 30)))
            & s.isin(["AIR", "REG AIR", ""])
            & (col("k") < 900)
        )
        f = frame
        eager = (f["q"] >= 1) & (f["q"] <= 30) & f["s"].isin(["AIR", "REG AIR", ""])
        self._check(f, pred, eager & (f["k"] < 900))

    def test_date_range_then_long_string_literal(self, frame):
        lo, hi = pd.Timestamp("1994-03-01"), pd.Timestamp("1995-03-01")
        pred = (
            (col("d") >= lo)
            & (col("d") < hi)
            & (col("s") == "DELIVER IN PERSON")
            & (col("v") > -1.0)
        )
        f = frame
        eager = (f["d"] >= lo) & (f["d"] < hi) & (f["s"] == "DELIVER IN PERSON")
        self._check(f, pred, eager & (f["v"] > -1.0))

    def test_sparse_mask_before_the_string_test(self, frame):
        # few rows survive the numeric tests: the string test skips the rest
        pred = (col("k") >= 5) & (col("k") <= 6) & col("s").isin(["MAIL", "SHIP"])
        f = frame
        eager = (f["k"] >= 5) & (f["k"] <= 6) & f["s"].isin(["MAIL", "SHIP"])
        self._check(f, pred, eager)


class TestMaskedStringKernel:
    @pytest.mark.parametrize("dense", [True, False])
    @pytest.mark.parametrize("chunked", [False, True])
    def test_matches_arrow_under_a_mask(self, dense, chunked):
        from pandas.lazy.backends.arrow import string

        rng = np.random.default_rng(4)
        words = np.array(
            ["", "a", "AIR", "AIR REG", "REG AIR", "12345678", "123456789", "ééé"]
        )
        n = 5000
        values = words[rng.integers(0, len(words), n)].tolist()
        values[7] = None
        values[-1] = "AIR"  # the last rows sit at the end of the data buffer
        arr = pa.array(values, type=pa.large_string())
        if chunked:
            arr = pa.chunked_array([arr.slice(0, 1234), arr.slice(1234)])
        mask = rng.random(n) < (0.9 if dense else 0.01)
        mask[-3:] = True
        literals = ["AIR", "123456789", "ééé", ""]
        got = string.string_literals_mask(arr, literals, mask)
        want = np.array([v in literals for v in values]) & mask
        tm.assert_numpy_array_equal(got, want)
        assert mask.any()  # the input mask is not modified
        tm.assert_numpy_array_equal(
            string.string_literals_mask(arr, literals, np.ones(n, dtype=bool)),
            np.array([v in literals for v in values]),
        )

    def test_not_a_plain_string_array(self):
        from pandas.lazy.backends.arrow import string

        mask = np.ones(2, dtype=bool)
        assert string.string_literals_mask(pa.array([1, 2]), ["a"], mask) is None
        assert string.string_literals_mask(pa.array(["a", "b"]), ["a", 1], mask) is None


def test_numpy_take_kernel_keeps_negative_and_bounds_semantics():
    # the in-bounds fast path must not change what np.take does otherwise
    from pandas.lazy.backends import dispatch_kernel

    arr = np.arange(50_000, dtype=np.float64)
    idx = np.random.default_rng(5).integers(0, 50_000, 20_000)
    tm.assert_numpy_array_equal(dispatch_kernel("take", "numpy", arr, idx), arr[idx])
    neg = idx.copy()
    neg[3] = -1
    tm.assert_numpy_array_equal(dispatch_kernel("take", "numpy", arr, neg), arr[neg])
    bad = idx.copy()
    bad[3] = 50_000
    with pytest.raises(IndexError, match="out of bounds"):
        dispatch_kernel("take", "numpy", arr, bad)


def test_parallel_flatnonzero_matches_numpy(monkeypatch):
    from pandas.lazy.backends.numpy import slices

    monkeypatch.setattr(slices, "_PARALLEL_NONZERO_MIN_ROWS", 1000)
    monkeypatch.setattr(slices, "_PARALLEL_NONZERO_MIN_KEPT", 1)
    mask = np.random.default_rng(6).random(10_007) < 0.3
    tm.assert_numpy_array_equal(slices.nonzero_rows(mask), np.flatnonzero(mask))


class TestRangeRows:
    """Kept rows of a lone range filter, without the mask."""

    @pytest.mark.parametrize("lo_op", ["ge", "gt"])
    @pytest.mark.parametrize("hi_op", ["le", "lt"])
    @pytest.mark.parametrize("n", [0, 1000, 1_200_000])  # serial; parallel
    def test_matches_flatnonzero_of_the_mask(self, lo_op, hi_op, n):
        rng = np.random.default_rng(1)
        floats = rng.uniform(-50, 50, n)
        floats[::97] = np.nan
        arrays = {
            "i": rng.integers(-50, 50, n),
            "f": floats,
            "d": (
                pd.Timestamp("1994-01-01").as_unit("us").value
                + rng.integers(-40, 40, n) * 86_400_000_000
            ).view("datetime64[us]"),
        }
        arrays["d"][::89] = np.datetime64("NaT", "us")
        bounds = {
            "i": (-7, 21),
            "f": (-7, 21),
            "d": (pd.Timestamp("1993-12-25"), pd.Timestamp("1994-01-21")),
        }
        for name in arrays:
            c = col(name)
            lo_v, hi_v = bounds[name]
            lo = c >= lo_v if lo_op == "ge" else c > lo_v
            hi = c <= hi_v if hi_op == "le" else c < hi_v
            node = _ir(lo & hi)
            got = range_rows(arrays, node)
            assert got.dtype == np.intp
            tm.assert_numpy_array_equal(got, np.flatnonzero(range_mask(arrays, node)))

    def test_empty_range_and_non_range(self):
        arrays = {"i": np.arange(10), "s": pa.array(["a"] * 10)}
        assert len(range_rows(arrays, _ir((col("i") > 5) & (col("i") < 3)))) == 0
        assert range_rows(arrays, _ir(col("i") > 5)) is None
        assert range_rows(arrays, _ir((col("s") >= "a") & (col("s") <= "b"))) is None

    def test_declines_a_dense_range_when_asked(self):
        arrays = {"i": np.arange(200_000) % 100}
        dense = _ir((col("i") >= 0) & (col("i") < 90))
        sparse = _ir((col("i") >= 0) & (col("i") < 5))
        assert range_rows(arrays, dense, max_fraction=0.125) is None
        assert len(range_rows(arrays, sparse, max_fraction=0.125)) == 10_000
        assert len(range_rows(arrays, dense)) == 180_000

    @pytest.mark.parametrize("hi", [3, 80])  # sparse: rows; dense: mask
    def test_range_filter_under_group_by_matches_eager(self, hi):
        rng = np.random.default_rng(5)
        n = 150_000
        df = pd.DataFrame(
            {
                "k": rng.integers(0, 40, n),
                "d": rng.integers(0, 100, n),
                "v": rng.standard_normal(n),
            }
        )
        got = (
            df.lazy()
            .filter((col("d") >= 1) & (col("d") < hi))
            .group_by("k")
            .agg(col("v").sum().alias("s"), col("v").count().alias("c"))
            .collect(use_physical_planner=True)
        )
        sel = df[(df["d"] >= 1) & (df["d"] < hi)]
        want = sel.groupby("k", sort=False).agg(s=("v", "sum"), c=("v", "count"))
        tm.assert_frame_equal(got, want.reset_index(), check_dtype=False)

    def test_range_filter_then_projection_matches_eager(self):
        df = pd.DataFrame(
            {"d": np.arange(1000) % 50, "v": np.arange(1000.0)},
            index=np.arange(1000)[::-1],
        )
        got = (
            df.lazy()
            .filter((col("d") >= 10) & (col("d") <= 12))
            .select((col("v") * 2).alias("w"))
            .collect(use_physical_planner=True)
        )
        want = (df.loc[(df["d"] >= 10) & (df["d"] <= 12), "v"] * 2).to_frame("w")
        tm.assert_frame_equal(got, want.reset_index(drop=True))


@pytest.mark.parametrize("parallel", [True, False])
@pytest.mark.parametrize("missing", [0, 0.2, 1])
@pytest.mark.parametrize("dtype", ["int64", "float64"])
class TestArrowColumns:
    """Ranges of a column in pieces, read in place."""

    def _column(self, dtype, missing):
        rng = np.random.default_rng(5)
        values = (rng.integers(-20, 20, 500) / 2).astype(dtype)
        whole = pa.array(values, mask=rng.random(500) < missing)
        return pa.chunked_array(
            [whole.slice(3, 0), whole.slice(3, 70), whole.slice(73, 1), whole.slice(74)]
        )

    @pytest.mark.parametrize("low, high", [(-3, 5), (5, -3), (-100, 100)])
    @pytest.mark.parametrize("strict", [True, False])
    def test_rows_and_mask(
        self, dtype, missing, parallel, low, high, strict, monkeypatch
    ):
        monkeypatch.setattr(
            "pandas.lazy.physical.range_mask._PARALLEL_RANGE_MIN_ROWS",
            0 if parallel else 10**9,
        )
        column = self._column(dtype, missing)
        if strict:
            node = _ir((col("a") > low) & (col("a") < high))
            kept = [
                x is not None and low < x < high  # (a missing value is not kept)
                for x in column.to_pylist()
            ]
        else:
            node = _ir((col("a") >= low) & (col("a") <= high))
            kept = [x is not None and low <= x <= high for x in column.to_pylist()]
        arrays = {"a": column}
        tm.assert_numpy_array_equal(range_mask(arrays, node), np.array(kept))
        rows = range_rows(arrays, node)
        tm.assert_numpy_array_equal(rows, np.flatnonzero(kept))
        codes = (np.arange(len(kept)) % 3).astype(np.uint8)
        table = np.arange(256) == 1
        tm.assert_numpy_array_equal(
            range_rows(arrays, node, None, codes, table),
            np.flatnonzero(np.array(kept) & (codes == 1)),
        )

    def test_boolean_column(self, dtype, missing, parallel):
        pc = pytest.importorskip("pyarrow.compute")
        from pandas.lazy.backends.convert import selection_to_numpy

        column = pc.greater(self._column(dtype, missing), 0)
        expected = np.array([x is True for x in column.to_pylist()])
        tm.assert_numpy_array_equal(selection_to_numpy(column), expected)
        for chunk in column.chunks:
            part = np.array([x is True for x in chunk.to_pylist()], dtype=bool)
            tm.assert_numpy_array_equal(selection_to_numpy(chunk), part)


def test_nan_is_in_no_range_of_an_arrow_column():
    column = pa.array([1.0, np.nan, None, 2.0], from_pandas=False)
    node = _ir((col("a") >= 0) & (col("a") <= 9))
    assert range_mask({"a": column}, node).tolist() == [True, False, False, True]
    assert range_rows({"a": column}, node).tolist() == [0, 3]


class TestTakeAllColumns:
    def test_lone_string_column_is_gathered_in_pieces(self, monkeypatch):
        from pandas.lazy.physical import gather

        rng = np.random.default_rng(2)
        n = 5_000
        words = pa.array(
            [None if i % 53 == 0 else f"w{i % 700}" for i in range(n)],
            type=pa.large_string(),
        )
        arrays = {
            "s": pa.chunked_array([words]),
            "t": words,
            "x": np.arange(n),
        }
        idx = rng.integers(0, n, 3_000)
        want = gather.take_all_columns(arrays, idx)
        monkeypatch.setattr(gather, "_SPLIT_STRING_TAKE_MIN_ROWS", 64)
        got = gather.take_all_columns(arrays, idx)
        assert list(got) == list(want)
        assert isinstance(got["s"], pa.ChunkedArray)
        assert got["s"].num_chunks == 1
        assert got["s"].equals(want["s"])
        assert isinstance(got["t"], pa.Array)
        assert got["t"].equals(want["t"])
        tm.assert_numpy_array_equal(got["x"], want["x"])

    def test_every_row_in_order_is_not_gathered(self):
        from pandas.lazy.physical.gather import take_all_columns

        arrays = {"x": np.arange(100.0), "s": pa.array([str(i) for i in range(100)])}
        out = take_all_columns(arrays, np.arange(100))
        assert out["x"] is arrays["x"]
        assert out["s"] is arrays["s"]
        # same ends, different order in between: a real gather
        idx = np.arange(100)
        idx[[40, 41]] = [41, 40]
        out = take_all_columns(arrays, idx)
        tm.assert_numpy_array_equal(out["x"], arrays["x"][idx])
        # a prefix is a gather too
        assert len(take_all_columns(arrays, np.arange(50))["x"]) == 50


class TestSmallIntIsin:
    @pytest.mark.parametrize("dtype", ["int64", "int32", "uint8", "int16"])
    @pytest.mark.parametrize("n", [5_000, 1_100_000])  # serial; parallel
    def test_matches_numpy(self, dtype, n):
        from pandas.lazy.backends.numpy.core import (
            _small_int_isin,
            numpy_isin,
        )

        rng = np.random.default_rng(9)
        arr = rng.integers(0, 120, n).astype(dtype)
        for values in ([49, 14, 23, 45, 19, 3, 36, 9], [-3, 500, 7], [7]):
            assert _small_int_isin(arr, values) is not None
            tm.assert_numpy_array_equal(
                numpy_isin(arr, values=values), np.isin(arr, values)
            )
        tm.assert_numpy_array_equal(
            numpy_isin(arr[::3], values=[5, 9]), np.isin(arr[::3], [5, 9])
        )

    def test_other_inputs_use_numpy(self):
        from pandas.lazy.backends.numpy.core import (
            _small_int_isin,
            numpy_isin,
        )

        arr = np.arange(10_000)
        assert _small_int_isin(arr[:100], [1, 2]) is None  # short
        assert _small_int_isin(arr, [1, 10**9]) is None  # wide
        assert _small_int_isin(arr, [1.0, 2]) is None  # not all ints
        assert _small_int_isin(arr, [True, 2]) is None
        assert _small_int_isin(arr, []) is None
        assert _small_int_isin(arr.astype(float), [1, 2]) is None
        assert _small_int_isin(arr.astype(np.uint64), [1, 2]) is None
        for values in ([1, 10**9], [1.0, 2], [True, 2], []):
            tm.assert_numpy_array_equal(
                numpy_isin(arr, values=values), np.isin(arr, values)
            )


class TestPackedSortKey:
    def test_matches_lexsort(self):
        from pandas.lazy.backends.numpy.sort import _keys_in_one_word

        rng = np.random.default_rng(10)
        n = 5_000
        codes = [
            -rng.integers(0, 40, n),
            rng.integers(-5, 7, n),
            rng.integers(10**9, 10**9 + 30, n).astype(np.int32),
        ]
        key = _keys_in_one_word(codes, (False,) * len(codes))
        tm.assert_numpy_array_equal(
            np.argsort(key, kind="stable"), np.lexsort(codes[::-1])
        )

    def test_declines_what_does_not_pack(self):
        from pandas.lazy.backends.numpy.sort import _keys_in_one_word

        a = np.arange(10)
        assert _keys_in_one_word([a], (False,)) is None  # one key: nothing to pack
        assert _keys_in_one_word([a, a.astype(np.uint64)], (False, False)) is None
        wide = np.array([0, 2**40] * 5)
        assert _keys_in_one_word([wide, wide], (False, False)) is None
        assert _keys_in_one_word([a[:0], a[:0]], (False, False)) is None

    def test_sort_by_count_then_string_keys_matches_eager(self):
        rng = np.random.default_rng(11)
        n = 3_000
        df = pd.DataFrame(
            {
                "c": rng.integers(0, 5, n),
                "s": pd.array(
                    np.array(["b", "a", "", "ü", None], dtype=object)[
                        rng.integers(0, 5, n)
                    ],
                    dtype="string[pyarrow]",
                ),
                "k": rng.integers(0, 20, n),
            }
        )
        got = (
            df.lazy()
            .sort("c", "s", "k", descending=[True, False, True])
            .collect(use_physical_planner=True)
        )
        want = df.sort_values(
            ["c", "s", "k"], ascending=[False, True, False], kind="stable"
        ).reset_index(drop=True)
        tm.assert_frame_equal(got, want)


def test_nunique_over_scattered_groups_matches_eager():
    rng = np.random.default_rng(12)
    n = 50_000
    df = pd.DataFrame(
        {"g": rng.integers(0, 3_000, n), "v": rng.integers(0, 500, n).astype(float)}
    )
    df.loc[::37, "v"] = np.nan
    got = (
        df.lazy()
        .group_by("g")
        .agg(col("v").n_unique().alias("n"))
        .collect(use_physical_planner=True)
    )
    want = df.groupby("g", sort=False)["v"].nunique().rename("n").reset_index()
    tm.assert_frame_equal(got, want, check_dtype=False)


def test_dtype_inference_is_linear_in_expression_depth(monkeypatch):
    import pandas.lazy.type_inference as ti

    df = pd.DataFrame(
        {"s": pd.array(["a", "b"], dtype="string[pyarrow]"), "x": [1.0, 2.0]}
    )
    pred = (col("s") == "a") & (col("x") > 0)
    for i in range(12):
        pred = (pred & (col("x") < i + 5)) | ((col("s") == "b") & (col("x") >= i))
    calls = []
    orig = ti._infer_call_dtype

    def spy(node, schema):
        calls.append(1)
        return orig(node, schema)

    monkeypatch.setattr(ti, "_infer_call_dtype", spy)
    lf = df.lazy()
    schema = lf._plan.resolve_schema() if hasattr(lf, "_plan") else None
    if schema is None:
        pytest.skip("no plan schema accessor")
    dtype = ti.infer_expr_dtype(pred._ir, schema)
    assert dtype.category == "boolean"
    # 12 levels of 5 calls each (plus the base): once per node, where the
    # operand helpers used to re-infer each subtree several times a level
    assert len(calls) < 100
