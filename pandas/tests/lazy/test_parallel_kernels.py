"""Kernels that spread one-core sections of TPC-H q3, q12, q16 and q21
across the threads: each is checked against the plain NumPy / pandas
computation it replaces."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas._libs import (
    lazy_fused_agg as lf,
    lazy_groupby as lg,
    lazy_morsel as lm,
)
from pandas.lazy.backends.numpy import join as nj
from pandas.lazy.engine.morsel import jointree
from pandas.lazy.ir import (
    Call,
    FieldRef,
)
from pandas.lazy.physical import (
    groupby as gb,
    join as pj,
    range_mask,
)

pa = pytest.importorskip("pyarrow")


@pytest.fixture
def rng():
    return np.random.default_rng(77)


@pytest.fixture(autouse=True)
def four_threads():
    with pd.option_context("compute.lazy.threads", 4):
        yield


def _merge_indexers(left, right):
    merged = pd.DataFrame({"k": left, "l": np.arange(len(left))}).merge(
        pd.DataFrame({"k": right, "r": np.arange(len(right))}), on="k"
    )
    return merged["l"].to_numpy(), merged["r"].to_numpy()


class TestSortedUniqueJoin:
    @pytest.mark.parametrize("seed", range(12))
    @pytest.mark.parametrize("parallel", [False, True])
    def test_matches_merge(self, seed, parallel, monkeypatch):
        rng = np.random.default_rng(seed)
        monkeypatch.setattr(nj, "_SORTED_PROBE_MIN_ROWS", 16 if parallel else 10**9)
        n_left = int(rng.integers(1, 5000))
        left = np.cumsum(rng.integers(1, 4, n_left)).astype(np.int64)
        # misses below, between and above the left keys; repeats; any order
        right = rng.integers(-3, left[-1] + 5, int(rng.integers(1, 600)))
        if seed % 3 == 0:
            right = np.sort(right)
        got = nj._sorted_unique_join(left, right.astype(np.int64))
        want = _merge_indexers(left, right)
        tm.assert_numpy_array_equal(got[0], want[0], check_dtype=False)
        tm.assert_numpy_array_equal(got[1], want[1], check_dtype=False)

    @pytest.mark.parametrize(
        "left",
        [
            np.array([1, 2, 2, 3], dtype=np.int64),  # a repeat
            np.array([1, 3, 2, 4], dtype=np.int64),  # out of order
            np.array([1, 2, 3, 4], dtype=np.int32),
            np.arange(8, dtype=np.int64)[::2],  # not contiguous
        ],
    )
    def test_declines(self, left):
        assert nj._sorted_unique_join(left, np.array([2], dtype=np.int64)) is None

    def test_no_match(self):
        left = np.arange(0, 100, 2, dtype=np.int64)
        got = nj._sorted_unique_join(left, np.array([1, 3, 999], dtype=np.int64))
        assert len(got[0]) == 0 and len(got[1]) == 0

    @pytest.mark.parametrize("sorted_left", [True, False])
    def test_through_the_join(self, rng, monkeypatch, sorted_left):
        monkeypatch.setattr(nj, "_PRESCREEN_MIN_ROWS", 0)
        monkeypatch.setattr(nj, "_INCREASING_CHUNK_ROWS", 500)
        left = np.arange(4000, dtype=np.int64) * 3
        if not sorted_left:
            left = rng.permutation(left)
        right = rng.integers(0, 12_500, 300).astype(np.int64)
        got = nj.inner_join_indexers_i8(left, right)
        want = _merge_indexers(left, right)
        tm.assert_numpy_array_equal(got[0], want[0], check_dtype=False)
        tm.assert_numpy_array_equal(got[1], want[1], check_dtype=False)

    def test_hit_fraction_bails(self, monkeypatch):
        monkeypatch.setattr(nj, "_PRESCREEN_MIN_ROWS", 0)
        left = np.arange(1000, dtype=np.int64)
        # (repeats: unique build keys take the position-array join)
        right = np.repeat(np.arange(50, dtype=np.int64), 2)
        assert nj.inner_join_indexers_i8(left, right, 0.05) is None
        assert nj.inner_join_indexers_i8(left, right, 0.5) is not None


class TestGroupedNunique:
    @pytest.mark.parametrize("seed", range(10))
    def test_matches_pandas(self, seed, monkeypatch):
        rng = np.random.default_rng(seed)
        n = int(rng.integers(1, 4000))
        n_groups = int(rng.integers(1, 60))
        k = int(rng.integers(1, 50))
        gid = rng.integers(0, n_groups, n).astype(np.int64)
        vals = rng.integers(-1, k, n).astype(np.int64)  # -1: a missing value
        valid = np.ones(n, dtype=bool) if seed % 2 else rng.random(n) < 0.8
        monkeypatch.setattr(gb, "_PARALLEL_NUNIQUE_MIN_ROWS", 0)
        got = gb._grouped_nunique(gid, valid, vals, k, n_groups)
        frame = pd.DataFrame({"g": gid, "v": vals})[valid & (vals >= 0)]
        want = (
            frame.groupby("g")["v"]
            .nunique()
            .reindex(range(n_groups), fill_value=0)
            .to_numpy()
        )
        tm.assert_numpy_array_equal(got, want)

    def test_parts_cover_every_group_once(self, rng):
        gid = rng.integers(0, 500, 20_000).astype(np.int64)
        vals = rng.integers(0, 30, 20_000).astype(np.int64)
        whole = np.zeros(500, dtype=np.int64)
        lg.pairs_nunique_part(gid, vals, None, 30, 0, 1, whole)
        for n_parts in (2, 7, 16):
            out = np.zeros(500, dtype=np.int64)
            for part in range(n_parts):
                lg.pairs_nunique_part(gid, vals, None, 30, part, n_parts, out)
            tm.assert_numpy_array_equal(out, whole)

    def test_query(self, rng, monkeypatch):
        monkeypatch.setattr(gb, "_PARALLEL_NUNIQUE_MIN_ROWS", 0)
        df = pd.DataFrame(
            {"g": rng.integers(0, 40, 3000), "v": rng.integers(0, 25, 3000)}
        )
        got = (
            df.lazy()
            .group_by("g")
            .agg(pd.lazy.col("v").n_unique().alias("n"))
            .collect()
        )
        want = df.groupby("g", as_index=False).agg(n=("v", "nunique"))
        tm.assert_frame_equal(
            got.sort_values("g", ignore_index=True), want, check_dtype=False
        )


class TestParallelFactorize:
    @pytest.mark.parametrize("seed", range(10))
    def test_matches_factorize(self, seed):
        rng = np.random.default_rng(seed)
        n = int(rng.integers(1, 6000))
        span = int(rng.integers(1, 3000))
        scale = int(rng.choice([1, 523, 2**40 + 7]))
        keys = (rng.integers(-span, span, n) * scale).astype(np.int64)
        codes, n_keys = gb._parallel_factorize(keys)
        want, uniques = pd.factorize(keys)
        tm.assert_numpy_array_equal(codes, want.astype(np.int64))
        assert n_keys == len(uniques)

    def test_extreme_keys(self):
        info = np.iinfo(np.int64)
        keys = np.array([info.max, info.min, 0, -1, info.max, -1], dtype=np.int64)
        codes, n_keys = gb._parallel_factorize(keys)
        assert codes.tolist() == [0, 1, 2, 3, 0, 3] and n_keys == 4

    def test_used_for_wide_int_keys(self, rng, monkeypatch):
        monkeypatch.setattr(gb, "_PARALLEL_FACTORIZE_MIN_ROWS", 0)
        keys = rng.integers(0, 500, 4000) * 10**9  # too wide to address
        codes, n_keys = gb._first_appearance_key_codes(keys)
        want, uniques = pd.factorize(keys)
        tm.assert_numpy_array_equal(codes, want.astype(np.int64))
        assert n_keys == len(uniques)

    def test_part_kernel_reports_first_rows(self, rng):
        keys = rng.integers(0, 50, 1000).astype(np.int64)
        codes = np.full(1000, -9, dtype=np.int64)
        firsts = [lg.factorize_part_i8(keys, p, 3, codes) for p in range(3)]
        assert (codes >= 0).all()
        rows = np.sort(np.concatenate(firsts))
        _, first_seen = np.unique(keys, return_index=True)
        tm.assert_numpy_array_equal(rows, np.sort(first_seen))


class TestMemberTableAcrossWorkers:
    @pytest.mark.parametrize("n_pieces", [1, 3, 8])
    def test_matches_one_call(self, rng, monkeypatch, n_pieces):
        keys = (rng.permutation(60_000)[:9000] + 11).astype(np.int64)
        pieces = [np.ascontiguousarray(p) for p in np.array_split(keys, n_pieces)]
        monkeypatch.setattr(jointree, "_PARALLEL_MEMBER_MIN_KEYS", 10**12)
        one = jointree.Lookup.member_of(pieces)
        monkeypatch.setattr(jointree, "_PARALLEL_MEMBER_MIN_KEYS", 0)
        many = jointree.Lookup.member_of(pieces)
        assert many.kmin == one.kmin and many.kind == "member"
        tm.assert_numpy_array_equal(many.table, one.table)

    def test_repeat_and_span(self, rng, monkeypatch):
        monkeypatch.setattr(jointree, "_PARALLEL_MEMBER_MIN_KEYS", 0)
        keys = np.arange(100, dtype=np.int64)
        assert jointree.Lookup.member_of([keys, keys[:1].copy()]) is None
        wide = np.array([0, 2**40], dtype=np.int64)
        assert jointree.Lookup.member_of([wide]) is None

    def test_kernels(self, rng):
        keys = np.ascontiguousarray(rng.choice(1000, 400, replace=False)) + 7
        pieces = [keys[:150], keys[150:150], keys[150:]]
        assert lm.pieces_bounds(pieces) == (int(keys.min()), int(keys.max()))
        with pytest.raises(ValueError, match="no keys"):
            lm.pieces_bounds([keys[:0]])
        table = np.full(1000, 9, dtype=np.uint8)
        assert not lm.member_pieces_range(pieces, 7, 0, 600, table)
        assert not lm.member_pieces_range(pieces, 7, 600, 1000, table)
        want = np.zeros(1000, dtype=np.uint8)
        want[keys - 7] = 1
        tm.assert_numpy_array_equal(table, want)
        assert lm.member_pieces_range([keys, keys[:1]], 7, 0, 1000, table)
        with pytest.raises(ValueError, match="outside"):
            lm.member_pieces_range(pieces, 7, 0, 1001, table)


OPS = {
    "less": np.less,
    "less_equal": np.less_equal,
    "greater": np.greater,
    "greater_equal": np.greater_equal,
    "equal": np.equal,
    "not_equal": np.not_equal,
}


class TestCompareKeepRows:
    @staticmethod
    def _keep(a, b, op, idx):
        node = Call(op, (FieldRef("a"), FieldRef("b")))
        return range_mask.compare_keep_rows({"a": a, "b": b}, node, idx)

    @pytest.mark.parametrize("op", list(OPS))
    @pytest.mark.parametrize("parallel", [False, True])
    def test_int64(self, op, parallel, rng, monkeypatch):
        if parallel:
            monkeypatch.setattr(range_mask, "_COMPARE_KEEP_PARALLEL_MIN_ROWS", 0)
        a = rng.integers(-5, 5, 20_011)
        b = rng.integers(-5, 5, 20_011)
        idx = np.flatnonzero(rng.random(20_011) < 0.4)
        got = self._keep(a, b, op, idx)
        tm.assert_numpy_array_equal(got, idx[OPS[op](a[idx], b[idx])])
        assert got.dtype == np.intp

    @pytest.mark.parametrize("op", list(OPS))
    @pytest.mark.parametrize("unit", ["M8[us]", "m8[ns]"])
    def test_nat_compares_as_numpy(self, op, unit, rng):
        a = rng.integers(0, 6, 9001).astype(unit)
        b = rng.integers(0, 6, 9001).astype(unit)
        a[rng.random(9001) < 0.2] = np.array("NaT", dtype=unit)
        b[rng.random(9001) < 0.2] = np.array("NaT", dtype=unit)
        idx = rng.permutation(9001)[:5000].astype(np.intp)  # any order
        got = self._keep(a, b, op, idx)
        tm.assert_numpy_array_equal(got, idx[OPS[op](a[idx], b[idx])])

    @pytest.mark.parametrize("n", [0, 1, 4095, 4096, 4097, 8193])
    def test_chunk_edges(self, n):
        a = np.arange(n, dtype=np.int64)
        b = np.full(n, n // 2, dtype=np.int64)
        idx = np.arange(n, dtype=np.intp)
        tm.assert_numpy_array_equal(self._keep(a, b, "greater", idx), idx[a > b])

    def test_declines(self, rng):
        a = rng.integers(0, 5, 100)
        idx = np.arange(100, dtype=np.intp)
        assert self._keep(a, a.astype(np.float64), "less", idx) is None
        assert self._keep(a, a, "less", idx.astype(np.int32)) is None
        node = Call("less", (FieldRef("a"), FieldRef("missing")))
        assert range_mask.compare_keep_rows({"a": a}, node, idx) is None

    def test_kernel_checks_rows(self):
        a = np.arange(10, dtype=np.int64)
        out = np.empty(2, dtype=np.intp)
        with pytest.raises(IndexError, match="outside"):
            lf.compare_keep_rows_i8(a, a, np.array([3, 10]), 0, 2, 4, False, out)
        with pytest.raises(ValueError, match="too short"):
            lf.compare_keep_rows_i8(a, a, np.arange(5), 0, 5, 4, False, out)

    def test_filter_query(self, rng, monkeypatch):
        # a sparse range opens the filter in row positions; the comparison
        # of two columns then runs on those rows
        n = 30_000
        df = pd.DataFrame(
            {
                "day": rng.integers(0, 1000, n),
                "a": rng.integers(0, 50, n),
                "b": rng.integers(0, 50, n),
                "v": rng.standard_normal(n),
            }
        )
        c = pd.lazy.col
        got = (
            df.lazy()
            .filter((c("day") >= 10) & (c("day") < 40) & (c("a") < c("b")))
            .collect()
        )
        want = df[(df.day >= 10) & (df.day < 40) & (df.a < df.b)]
        tm.assert_frame_equal(got.reset_index(drop=True), want.reset_index(drop=True))


class TestGatheredStringCodes:
    @pytest.mark.parametrize("nulls", [False, True])
    def test_matches_string_codes(self, rng, nulls):
        words = np.array(["red", "green", "blue", "ünï", ""], dtype=object)
        values = words[rng.integers(0, 5, 3000)]
        if nulls:
            values[rng.random(3000) < 0.1] = None
        arr = pa.array(values, type=pa.string())
        idx = rng.integers(0, 3000, 7000)
        codes, dictionary = pj.string_codes(arr)
        job, finish, got_dictionary = pj.gathered_string_codes(arr, idx)
        got = finish(job[0][job[1]])
        assert got.dtype == np.int64
        decode = np.array([*dictionary.to_pylist(), None], dtype=object)
        got_decode = np.array([*got_dictionary.to_pylist(), None], dtype=object)
        tm.assert_numpy_array_equal(got_decode[got], decode[codes[idx]])

    def test_not_a_string_column(self):
        idx = np.arange(3)
        assert pj.gathered_string_codes(pa.array([1, 2, 3]), idx) is None
