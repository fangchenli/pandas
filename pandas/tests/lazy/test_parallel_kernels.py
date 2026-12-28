"""Kernels that spread one-core sections of TPC-H q3, q12, q16 and q21
across the threads: each is checked against the plain NumPy / pandas
computation it replaces."""

import datetime
import itertools

import numpy as np
import pytest

from pandas._libs import (
    lazy_fused_agg as lf,
    lazy_groupby as lg,
    lazy_morsel as lm,
)
from pandas._libs.lazy_rows import object_addresses

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col
from pandas.lazy.backends.numpy import (
    join as nj,
    objects,
    sort as nsort,
)
from pandas.lazy.engine.morsel import key_lookup
from pandas.lazy.ir import (
    Call,
    FieldRef,
)
from pandas.lazy.physical import (
    range_mask,
    string_keys,
)
from pandas.lazy.physical.groupby import (
    aggregate as gb,
    gates as gb_gates,
    keys as gb_keys,
    reduce as gb_reduce,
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
        monkeypatch.setattr(nj, "_INCREASING_MIN_ROWS", 500)
        left = np.arange(4000, dtype=np.int64) * 3
        if not sorted_left:
            left = rng.permutation(left)
        right = rng.integers(0, 12_500, 300).astype(np.int64)
        got = nj.inner_join_indexers_i8(left, right)
        want = _merge_indexers(left, right)
        tm.assert_numpy_array_equal(got[0], want[0], check_dtype=False)
        tm.assert_numpy_array_equal(got[1], want[1], check_dtype=False)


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
        monkeypatch.setattr(gb_reduce, "_PARALLEL_NUNIQUE_MIN_ROWS", 0)
        got = gb_reduce._grouped_nunique(gid, valid, vals, k, n_groups)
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
        monkeypatch.setattr(gb_reduce, "_PARALLEL_NUNIQUE_MIN_ROWS", 0)
        df = pd.DataFrame(
            {"g": rng.integers(0, 40, 3000), "v": rng.integers(0, 25, 3000)}
        )
        got = (
            df.lazy()
            .group_by("g")
            .agg(pd.lazy.col("v").n_unique().alias("n"))
            .collect(use_physical_planner=False)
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
        codes, n_keys = gb_keys._parallel_factorize(keys)
        want, uniques = pd.factorize(keys)
        tm.assert_numpy_array_equal(codes, want.astype(np.int64))
        assert n_keys == len(uniques)

    def test_extreme_keys(self):
        info = np.iinfo(np.int64)
        keys = np.array([info.max, info.min, 0, -1, info.max, -1], dtype=np.int64)
        codes, n_keys = gb_keys._parallel_factorize(keys)
        assert codes.tolist() == [0, 1, 2, 3, 0, 3] and n_keys == 4

    def test_used_for_wide_int_keys(self, rng, monkeypatch):
        monkeypatch.setattr(gb_gates, "PARALLEL_FACTORIZE_MIN_ROWS", 0)
        keys = rng.integers(0, 500, 4000) * 10**9  # too wide to address
        codes, n_keys = gb_keys._first_appearance_key_codes(keys)
        want, uniques = pd.factorize(keys)
        tm.assert_numpy_array_equal(codes, want.astype(np.int64))
        assert n_keys == len(uniques)

    def test_part_kernel_reports_first_rows(self, rng):
        keys = rng.integers(0, 50, 1000).astype(np.int64)
        codes = np.full(1000, -9, dtype=np.int64)
        found = [lg.factorize_part_i8(keys, p, 3, codes) for p in range(3)]
        assert (codes >= 0).all()
        rows = np.concatenate([f for f, _ in found])
        sizes = np.concatenate([s for _, s in found])
        order = np.argsort(rows)
        _, first_seen, counts = np.unique(keys, return_index=True, return_counts=True)
        by_first = np.argsort(first_seen)
        tm.assert_numpy_array_equal(rows[order], first_seen[by_first])
        tm.assert_numpy_array_equal(sizes[order], counts[by_first])


class TestManyKeys:
    """Keys of very many groups, moved to small buckets first."""

    @pytest.fixture(autouse=True)
    def low_gate(self, monkeypatch):
        monkeypatch.setattr(gb_gates, "SMALL_KEYS_MIN_ROWS", 0)
        monkeypatch.setattr(gb_gates, "PARALLEL_GROUPBY_MIN_ROWS", 0)

    @pytest.mark.parametrize("n", [1, 2, 700, 40_000])
    @pytest.mark.parametrize("least", [-(2**63), -7, 0, 2**63 - 2**36])
    @pytest.mark.parametrize("n_keys", [1, 50, 2**32, 2**36, 2**64 - 1])
    def test_matches_factorize(self, n, least, n_keys):
        rng = np.random.default_rng(n)
        offsets = rng.integers(0, n_keys, n, dtype=np.uint64)
        keys = (offsets + np.uint64(least % 2**64)).view(np.int64)
        ways = {None} if n_keys > 2**36 else {None, int(keys.min())}
        want, uniques = pd.factorize(keys)
        first_rows = np.unique(want, return_index=True)[1]
        for ordered, lowest in itertools.product((True, False), ways):
            codes, reps, sizes = gb_keys._factorize_many(keys, lowest, ordered)
            assert len(reps) == len(uniques)
            tm.assert_numpy_array_equal(keys[reps][codes], keys)
            tm.assert_numpy_array_equal(np.sort(reps), first_rows)
            tm.assert_numpy_array_equal(np.bincount(codes), sizes, check_dtype=False)
            if ordered:
                tm.assert_numpy_array_equal(codes, want.astype(np.int64))
            none, same, equal = gb_keys._factorize_many(keys, lowest, ordered, False)
            assert len(none) == 0
            tm.assert_numpy_array_equal(same, reps)
            tm.assert_numpy_array_equal(equal, sizes)

    def test_taken_for_many_groups(self, rng):
        keys = rng.permutation(50_000) * 80_000 - 3
        assert gb_keys._are_many(keys)
        assert not gb_keys._are_many(keys % 1000)
        assert not gb_keys._are_many(keys[:0])
        assert not gb_keys._is_sorted(keys[:0])  # (as one row: no order seen)
        least = gb_keys._least_of_small
        assert least(keys) == -3
        assert least(keys * 16 - 3) == -51  # (32 bits, and the 16 buckets)
        assert least(keys * 32) is None

    def test_wide_keys_with_the_same_record(self):
        """The record has 32 of the bits that the bucket leaves open."""
        times = 0x9E3779B97F4A7C15
        back = pow(times, -1, 2**64)
        mixed = [5 << 40, 5 << 40 | 1, 5 << 40, 7 << 40, 5 << 40 | 2, 5 << 40 | 1]
        keys = np.array([m * back % 2**64 for m in mixed], np.uint64).view(np.int64)
        codes, reps, sizes = gb_keys._factorize_many(keys, None, ordered=True)
        assert codes.tolist() == [0, 1, 0, 2, 3, 1]
        assert reps.tolist() == [0, 1, 3, 4]
        assert sizes.tolist() == [2, 2, 1, 1]

    def test_kernels_refuse_keys_and_arrays_that_do_not_fit(self):
        keys = np.array([0, 2**36], dtype=np.int64)
        counts = np.zeros(16, dtype=np.int64)
        with pytest.raises(ValueError, match="too many bits"):
            lg.count_small_keys(keys, 0, 0, 2, 60, counts)
        with pytest.raises(ValueError, match="fewer counts"):
            lg.count_small_keys(keys, 0, 0, 2, 59, counts)
        with pytest.raises(ValueError, match="fewer counts"):
            lg.count_small_keys(keys, 0, 0, 2, 64, counts)
        records = np.zeros(1, dtype=np.uint64)
        with pytest.raises(ValueError, match="fewer records"):
            lg.scatter_small_keys(keys, 0, 0, 2, 60, counts, records)
        short = np.empty(1, dtype=np.int32)
        records = np.zeros(2, dtype=np.uint64)
        with pytest.raises(ValueError, match="do not fit"):
            lg.factorize_small_keys(records, np.array([0, 2]), 0, 1, short)
        with pytest.raises(ValueError, match="fewer keys"):
            lg.factorize_small_keys(
                records, np.array([0, 2]), 0, 1, short[:0], keys[:1]
            )
        with pytest.raises(ValueError, match="do not fit"):
            lg.codes_of_small_keys(records, 0, 2, short, keys, keys.copy())

    @pytest.mark.parametrize("backend", [None, "pyarrow"])
    def test_rows_of_each_group(self, rng, backend):
        frame = pd.DataFrame(
            {
                "a": rng.integers(0, 10**9, 30_000),
                "b": rng.integers(0, 2, 30_000),
                "v": np.where(rng.random(30_000) < 0.2, np.nan, 1.0),
            }
        )
        frame.loc[20_000:, "a"] = frame["a"].iloc[:10_000].to_numpy()
        if backend is not None:
            frame = frame.convert_dtypes(dtype_backend=backend)
        for counted in (["a"], ["a", "b"], ["v"], ["a", "v"]):
            query = (
                frame.lazy()
                .group_by("a", "b")
                .agg(*(col(c).count().alias(f"n_{c}") for c in counted))
            )
            got = query.collect()
            want = query.collect(optimize=False, use_physical_planner=False)
            tm.assert_frame_equal(got, want)


def test_repeated_objects_as_factorize(rng, monkeypatch):
    # objects are told apart by address; equal ones and missing ones still count as one
    monkeypatch.setattr(objects, "REPEATED_MIN_ROWS", 0)
    day = datetime.date(2020, 1, 1)
    same = [day, day.replace(year=2020), "".join(["a", "b"]), "ab", 1, 1.0, True]
    values = [*same, None, np.nan, float("nan"), pd.NaT, (1, 2), 5]
    table = np.empty(len(values), dtype=object)
    table[:] = values
    for size in (1, 5, 4_000):
        column = table[rng.integers(0, len(table), size)]
        want, uniques = pd.factorize(column)
        codes, n_keys = gb_keys._first_appearance_key_codes(column)
        tm.assert_numpy_array_equal(codes, want.astype(np.int64))
        assert n_keys == len(uniques)
        # every second row, which is not contiguous
        got = gb_keys._first_appearance_key_codes(column[::2])
        tm.assert_numpy_array_equal(got[0], pd.factorize(column[::2])[0].astype("i8"))
    assert objects.codes_of_objects(column) is not None
    alone = np.array([str(i) for i in range(100)], dtype=object)
    assert objects.codes_of_objects(alone) is None
    with pytest.raises(ValueError, match="not a column of objects"):
        object_addresses(np.arange(3))


class TestMinMaxOnThreads:
    """The smallest and largest of each group, by ranges of groups or of rows."""

    @pytest.mark.parametrize("by_groups", [True, False])
    @pytest.mark.parametrize("func", ["min", "max"])
    @pytest.mark.parametrize(
        "dtype",
        ["f8", "f4", "i8", "i4", "u4", "i1", "M8[ns]", "M8[s]", "m8[us]"],
    )
    def test_matches_eager(self, rng, monkeypatch, by_groups, func, dtype):
        monkeypatch.setattr(gb_gates, "PARALLEL_GROUPBY_MIN_ROWS", 0)
        most = 0 if by_groups else 10**9
        monkeypatch.setattr(gb_reduce, "_GROUP_RANGES_MIN_GROUPS", most)
        monkeypatch.setattr(gb_reduce, "threads_for", lambda n, least: 3)
        n, n_groups = 4000, 900
        gid = rng.integers(-1, n_groups, n)
        gid[gid == 5] = -1  # a group without rows
        values = rng.integers(-100, 100, n)
        if dtype[0] == "f":
            values = values.astype(dtype)
            values[rng.random(n) < 0.5] = np.nan
        elif dtype[0] in "mM":
            values = values.astype(dtype)
            values[rng.random(n) < 0.5] = "NaT"
        else:
            values = values.astype(dtype)
        got = gb_reduce._min_max_on_threads(gid, values, n_groups, func)
        assert got.dtype == values.dtype
        frame = pd.DataFrame({"g": gid, "v": values})[gid >= 0]
        expected = frame.groupby("g")["v"].agg(func)
        present = np.flatnonzero(np.arange(n_groups) != 5)
        present = present[np.isin(present, gid)]
        tm.assert_index_equal(expected.index, pd.Index(present), check_names=False)
        tm.assert_numpy_array_equal(got[present], expected.to_numpy())

    def test_left_to_the_kernel_of_pandas(self, monkeypatch):
        monkeypatch.setattr(gb_gates, "PARALLEL_GROUPBY_MIN_ROWS", 0)
        gid = np.array([0, 1, 0])
        large = np.array([2**64 - 1, 2, 3], dtype=np.uint64)
        assert gb_reduce._min_max_on_threads(gid, large, 2, "max") is None
        got = gb_reduce._grouped_min_max(gid, large, 2, "max")
        tm.assert_numpy_array_equal(got, large[:2])
        monkeypatch.setattr(gb_reduce, "threads_for", lambda n, least: 1)
        one = np.array([1, 2, 3])
        assert gb_reduce._min_max_on_threads(gid, one, 2, "max") is None


class TestMemberTableAcrossWorkers:
    @pytest.mark.parametrize("n_pieces", [1, 3, 8])
    def test_matches_one_call(self, rng, monkeypatch, n_pieces):
        keys = (rng.permutation(60_000)[:9000] + 11).astype(np.int64)
        pieces = [np.ascontiguousarray(p) for p in np.array_split(keys, n_pieces)]
        monkeypatch.setattr(key_lookup, "_PARALLEL_MEMBER_MIN_KEYS", 10**12)
        one = key_lookup.Lookup.member_of(pieces)
        monkeypatch.setattr(key_lookup, "_PARALLEL_MEMBER_MIN_KEYS", 0)
        many = key_lookup.Lookup.member_of(pieces)
        assert many.kmin == one.kmin and many.kind == "member"
        tm.assert_numpy_array_equal(many.table, one.table)

    def test_repeat_and_span(self, rng, monkeypatch):
        monkeypatch.setattr(key_lookup, "_PARALLEL_MEMBER_MIN_KEYS", 0)
        keys = np.arange(100, dtype=np.int64)
        assert key_lookup.Lookup.member_of([keys, keys[:1].copy()]) is None
        wide = np.array([0, 2**40], dtype=np.int64)
        assert key_lookup.Lookup.member_of([wide]) is None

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
            .collect(use_physical_planner=False)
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
        codes, dictionary = string_keys.string_codes(arr)
        job, finish, got_dictionary = string_keys.gathered_string_codes(arr, idx)
        got = finish(job[0][job[1]])
        assert got.dtype == np.int64
        decode = np.array([*dictionary.to_pylist(), None], dtype=object)
        got_decode = np.array([*got_dictionary.to_pylist(), None], dtype=object)
        tm.assert_numpy_array_equal(got_decode[got], decode[codes[idx]])

    def test_not_a_string_column(self):
        idx = np.arange(3)
        assert string_keys.gathered_string_codes(pa.array([1, 2, 3]), idx) is None


COMPARE = [np.less, np.less_equal, np.greater, np.greater_equal, np.equal, np.not_equal]


def _plan_nodes(query):
    from pandas.lazy.planning.planner import PhysicalPlanner

    out = []
    stack = [PhysicalPlanner().plan(query._get_optimized_plan())]
    while stack:
        node = stack.pop()
        out.append(node)
        stack.extend(node.children())
    return out


def _aggregates(query):
    return [n for n in _plan_nodes(query) if isinstance(n, gb.PhysicalHashAggregate)]


class TestGroupsKeptByDistinctCount:
    """A filter on a distinct count runs inside the aggregate."""

    @pytest.mark.parametrize("seed", range(24))
    def test_kernel_matches_pandas(self, seed):
        rng = np.random.default_rng(seed)
        n = int(rng.integers(1, 3000))
        # short runs, and runs past the pairwise limit of 32 rows
        per_key = int(rng.choice([1, 3, 8, 60, 200]))
        key = np.sort(rng.integers(0, max(1, n // per_key), n)).astype(np.int64)
        vals = rng.integers(0, int(rng.integers(1, 50)), n).astype(np.int64)
        rows = None
        if seed % 2:
            rows = np.flatnonzero(rng.random(n) < 0.6)
            if not len(rows):
                rows = np.array([0], dtype=np.intp)
        op, bound = seed % 6, int(rng.integers(0, 6))
        m_rows = n if rows is None else len(rows)
        keys_out = np.empty(m_rows, dtype=np.int64)
        counts_out = np.empty(m_rows, dtype=np.int64) if seed % 3 else None
        m = lg.runs_nunique_keep_i8(
            key, vals, rows, 0, m_rows, op, bound, keys_out, counts_out
        )
        frame = pd.DataFrame({"k": key, "v": vals})
        if rows is not None:
            frame = frame.iloc[rows]
        counts = frame.groupby("k")["v"].nunique()
        counts = counts[COMPARE[op](counts, bound)]
        tm.assert_numpy_array_equal(keys_out[:m], counts.index.to_numpy())
        if counts_out is not None:
            tm.assert_numpy_array_equal(counts_out[:m], counts.to_numpy())

    def test_kernel_row_range(self, rng):
        key = np.repeat(np.arange(100, dtype=np.int64), 3)
        vals = rng.integers(0, 2, 300).astype(np.int64)
        out = np.empty(60, dtype=np.int64)
        m = lg.runs_nunique_keep_i8(key, vals, None, 30, 90, 3, 1, out, None)
        tm.assert_numpy_array_equal(out[:m], np.arange(10, 30, dtype=np.int64))

    def test_kernel_refuses(self):
        key = np.array([1, 1, 3, 2], dtype=np.int64)
        out = np.empty(4, dtype=np.int64)
        assert lg.runs_nunique_keep_i8(key, key, None, 0, 4, 2, 0, out, None) == -1
        with pytest.raises(ValueError, match="comparison"):
            lg.runs_nunique_keep_i8(key, key, None, 0, 4, 6, 0, out, None)
        with pytest.raises(ValueError, match="outside"):
            lg.runs_nunique_keep_i8(key, key, None, 0, 5, 2, 0, out, None)
        with pytest.raises(ValueError, match="too short"):
            lg.runs_nunique_keep_i8(key, key, None, 0, 4, 2, 0, out[:3], None)
        with pytest.raises(ValueError, match="length"):
            lg.runs_nunique_keep_i8(key, key[:3].copy(), None, 0, 4, 2, 0, out, None)

    @pytest.mark.parametrize("seed", range(8))
    def test_pieces_match_aggregate_then_filter(self, seed, monkeypatch):
        rng = np.random.default_rng(seed)
        monkeypatch.setattr(gb_gates, "PARALLEL_GROUPBY_MIN_ROWS", 0)
        n = int(rng.integers(50, 4000))
        key = np.sort(rng.integers(0, max(2, n // 4), n)).astype(np.int64)
        vals = rng.integers(0, 6, n).astype(np.int64)
        rows = np.flatnonzero(rng.random(n) < 0.7) if seed % 2 else None
        op, bound = seed % 6, int(rng.integers(1, 4))
        arrays = {"k": key, "v": vals}
        values, reps = gb._sorted_key_aggs(
            arrays, ["k"], [("n", "v", "n_unique")], rows=rows
        )
        keep = COMPARE[op](values["n"], bound)
        keys, counts = gb._sorted_key_having(key, vals, rows, op, bound, True)
        tm.assert_numpy_array_equal(keys, key[reps][keep])
        tm.assert_numpy_array_equal(counts, values["n"][keep])
        only_keys, none = gb._sorted_key_having(key, vals, rows, op, bound, False)
        assert none is None
        tm.assert_numpy_array_equal(only_keys, keys)

    def test_pieces_decline(self, rng, monkeypatch):
        monkeypatch.setattr(gb_gates, "PARALLEL_GROUPBY_MIN_ROWS", 0)
        key = np.sort(rng.integers(0, 50, 400)).astype(np.int64)
        vals = rng.integers(0, 5, 400).astype(np.int64)
        having = gb._sorted_key_having
        assert having(key, vals, None, 2, 1, True) is not None
        assert having(rng.permutation(key), vals, None, 2, 1, True) is None
        assert having(key.astype(np.int32), vals, None, 2, 1, True) is None
        assert having(key, vals.astype(np.float64), None, 2, 1, True) is None
        assert having(key, vals, np.arange(3, dtype=np.int32), 2, 1, True) is None
        assert having(key, vals, np.empty(0, dtype=np.intp), 2, 1, True) is None

    @staticmethod
    def _frames(rng, sorted_key=True, n=3000):
        order = rng.integers(0, 700, n)
        line = pd.DataFrame(
            {
                "order": np.sort(order) if sorted_key else order,
                "supp": rng.integers(0, 5, n),
                "qty": rng.integers(1, 50, n),
            }
        )
        supplier = pd.DataFrame({"supp": np.arange(5), "name": list("abcde")})
        return line, supplier

    def test_plan_moves_the_filter(self, rng):
        c = pd.lazy.col
        line, _ = self._frames(rng)
        counts = line.lazy().group_by("order").agg(c("supp").n_unique().alias("n"))
        (agg,) = _aggregates(counts.filter(c("n") > 1))
        assert agg.having is not None and not agg.keys_only
        # another aggregate, a float bound, a test on the key: left above
        sums = line.lazy().group_by("order").agg(c("qty").sum().alias("n"))
        for query in (
            sums.filter(c("n") > 1),
            counts.filter(c("n") > 1.5),
            counts.filter(c("order") > 1),
        ):
            assert all(a.having is None for a in _aggregates(query))

    def test_plan_drops_the_count_a_chain_does_not_read(self, rng):
        c = pd.lazy.col
        line, supplier = self._frames(rng)
        lazy = line.lazy()
        counts = lazy.group_by("order").agg(c("supp").n_unique().alias("n"))
        joined = lazy.join(counts.filter(c("n") == 2), on="order").join(
            supplier.lazy(), on="supp"
        )
        unread = joined.group_by("name").agg(c("order").count().alias("waits"))
        read = joined.group_by("name").agg(c("n").sum().alias("waits"))
        flags = {
            name: [a.keys_only for a in _aggregates(q) if a.having is not None]
            for name, q in (("unread", unread), ("read", read))
        }
        assert flags == {"unread": [True], "read": [False]}

    @pytest.mark.parametrize("sorted_key", [True, False])
    @pytest.mark.parametrize("pushed", [True, False])
    @pytest.mark.parametrize("op", ["==", ">", "<=", "!="])
    def test_query_matches_eager(self, rng, monkeypatch, sorted_key, pushed, op):
        from pandas.lazy.planning import group_filters

        monkeypatch.setattr(group_filters, "_GROUP_FILTERS", pushed)
        monkeypatch.setattr(gb_gates, "PARALLEL_GROUPBY_MIN_ROWS", 0)
        c = pd.lazy.col
        line, supplier = self._frames(rng, sorted_key)
        test = {
            "==": lambda n: n == 2,
            ">": lambda n: n > 2,
            "<=": lambda n: n <= 1,
            "!=": lambda n: n != 3,
        }[op]
        lazy = line.lazy()
        counts = lazy.group_by("order").agg(c("supp").n_unique().alias("n"))
        kept = counts.filter(test(c("n")))
        eager_counts = line.groupby("order", sort=False).agg(n=("supp", "nunique"))
        eager_counts = eager_counts.reset_index()
        eager_kept = eager_counts[test(eager_counts["n"])]

        # the groups themselves, count included
        got = kept.collect(use_physical_planner=True)
        tm.assert_frame_equal(
            got.sort_values("order", ignore_index=True),
            eager_kept.sort_values("order", ignore_index=True),
            check_dtype=False,
        )
        # as a side of a join chain that reads only the key
        got = (
            lazy.join(kept, on="order")
            .join(supplier.lazy(), on="supp")
            .group_by("name")
            .agg(c("qty").sum().alias("total"))
            .collect(use_physical_planner=True)
        )
        want = (
            line.merge(eager_kept, on="order")
            .merge(supplier, on="supp")
            .groupby("name", as_index=False)
            .agg(total=("qty", "sum"))
        )
        tm.assert_frame_equal(
            got.sort_values("name", ignore_index=True), want, check_dtype=False
        )

    @pytest.mark.parametrize("dtype", ["int32", "float64", "string[pyarrow]"])
    def test_other_value_types_filter_the_result(self, rng, monkeypatch, dtype):
        # not the one-pass kernel's shape: the aggregate filters its result
        monkeypatch.setattr(gb_gates, "PARALLEL_GROUPBY_MIN_ROWS", 0)
        c = pd.lazy.col
        line, _ = self._frames(rng)
        line["supp"] = line["supp"].astype("int64").astype(dtype)
        query = (
            line.lazy()
            .group_by("order")
            .agg(c("supp").n_unique().alias("n"))
            .filter(c("n") >= 3)
        )
        assert [a.having is not None for a in _aggregates(query)] == [True]
        got = query.collect(use_physical_planner=True)
        want = line.groupby("order", as_index=False).agg(n=("supp", "nunique"))
        want = want[want["n"] >= 3].reset_index(drop=True)
        tm.assert_frame_equal(
            got.sort_values("order", ignore_index=True), want, check_dtype=False
        )

    def test_keeps_nothing(self, rng, monkeypatch):
        monkeypatch.setattr(gb_gates, "PARALLEL_GROUPBY_MIN_ROWS", 0)
        c = pd.lazy.col
        line, _ = self._frames(rng)
        got = (
            line.lazy()
            .group_by("order")
            .agg(c("supp").n_unique().alias("n"))
            .filter(c("n") > 99)
            .collect(use_physical_planner=True)
        )
        assert list(got.columns) == ["order", "n"] and len(got) == 0


class TestKernelInputChecks:
    """The kernels run without bounds checks: an input that would read or
    write outside an array is refused before the pass, not trusted."""

    def test_factorize_part_refuses_short_codes(self):
        from pandas._libs.lazy_groupby import factorize_part_i8

        keys = np.arange(10, dtype=np.int64)
        with pytest.raises(ValueError, match="shorter"):
            factorize_part_i8(keys, 0, 1, np.empty(9, dtype=np.int64))
        with pytest.raises(ValueError, match="part"):
            factorize_part_i8(keys, 2, 2, np.empty(10, dtype=np.int64))

    def test_remap_rows_refuses_a_rank_outside_the_table(self):
        from pandas._libs.lazy_groupby import remap_rows_i8

        keys = np.arange(4, dtype=np.int64)
        codes = np.array([0, 1, 5, 0], dtype=np.int64)
        ranks = np.arange(2, dtype=np.int64)
        bounds = np.array([0, 2], dtype=np.int64)
        with pytest.raises(IndexError, match="rank"):
            remap_rows_i8(keys, 0, 4, codes, ranks, bounds)
        with pytest.raises(ValueError, match="fit"):
            remap_rows_i8(keys, 0, 5, codes, ranks, bounds)

    def test_merge_ranks_of_run_refuses_a_run_outside_the_bounds(self):
        from pandas._libs.lazy_groupby import merge_ranks_of_run

        rows = np.arange(3, dtype=np.int64)
        bounds = np.array([0, 3], dtype=np.int64)
        with pytest.raises(ValueError, match="fit"):
            merge_ranks_of_run(rows, bounds, np.empty(3, dtype=np.int64), 1)

    @pytest.mark.parametrize(
        "gid, vals", [([0, 3], [0, 0]), ([0, -1], [0, 0]), ([0, 1], [0, -1])]
    )
    def test_pairs_nunique_refuses_codes_out_of_range(self, gid, vals):
        from pandas._libs.lazy_groupby import pairs_nunique_part

        out = np.zeros(2, dtype=np.int64)
        with pytest.raises(IndexError, match="out of range"):
            pairs_nunique_part(
                np.array(gid, dtype=np.int64),
                np.array(vals, dtype=np.int64),
                None,
                4,
                0,
                1,
                out,
            )

    def test_pairs_nunique_refuses_columns_of_different_length(self):
        from pandas._libs.lazy_groupby import pairs_nunique_part

        with pytest.raises(ValueError, match="length"):
            pairs_nunique_part(
                np.zeros(3, dtype=np.int64),
                np.zeros(2, dtype=np.int64),
                None,
                4,
                0,
                1,
                np.zeros(1, dtype=np.int64),
            )

    @pytest.mark.parametrize("row", [-1, 4])
    def test_runs_nunique_keep_refuses_a_row_outside_the_columns(self, row):
        from pandas._libs.lazy_groupby import runs_nunique_keep_i8

        keys = np.array([1, 1, 2, 2], dtype=np.int64)
        rows = np.array([0, 1, row], dtype=np.intp)
        with pytest.raises(IndexError, match="outside"):
            runs_nunique_keep_i8(
                keys, keys, rows, 0, 3, 3, 1, np.empty(3, dtype=np.int64), None
            )


@pytest.mark.parametrize(
    "values",
    [
        np.array([], dtype=np.int64),
        np.array([3], dtype=np.int32),
        np.random.default_rng(0).integers(-50, 50, 1000),
        np.random.default_rng(1).integers(0, 2, 100).astype(bool),
        np.random.default_rng(2).integers(0, 9, 100).astype(np.uint8),
        np.array([1.0, np.nan, 1.0, np.nan]),
    ],
)
def test_sorted_distinct_is_unique(values):
    from pandas.lazy.backends.numpy.distinct import (
        distinct_count,
        sorted_distinct,
    )

    tm.assert_numpy_array_equal(sorted_distinct(values), np.unique(values))
    assert distinct_count(values) == len(np.unique(values))


class TestTickSteps:
    """``dt.floor`` of a fixed step and the codes of a stepped datetime key
    divide in float64 and correct to the exact int64 floor."""

    def test_extreme_ticks_at_a_step_of_one(self):
        # the quotient of a tick near INT64_MAX does not survive a double
        big = np.iinfo(np.int64).max
        ticks = np.array([big, big - 1, -big, 0], dtype=np.int64)
        out = np.empty(4, dtype=np.int64)
        lf.floor_ticks(ticks, 1, out, 0, 4)
        tm.assert_numpy_array_equal(out, ticks)
        # a value past INT64_MAX from the least has no slot
        assert not lf.stepped_slots(ticks, -big, 1, np.empty(4, dtype=np.int64))
        assert lg.first_appearance_stepped_codes(ticks, -big, 1, 10) is None
        slots = np.empty(2, dtype=np.int64)
        assert lf.stepped_slots(ticks[:2], big - 1, 1, slots)
        tm.assert_numpy_array_equal(slots, np.array([1, 0]))

    @pytest.mark.parametrize("step", [1, 3, 1000, 60_000_000, 86_400 * 10**9])
    def test_floor_ticks_is_the_int64_floor(self, step):
        from pandas._libs.lazy_fused_agg import floor_ticks

        rng = np.random.default_rng(step)
        ticks = rng.integers(-(2**62), 2**62, 5_000)
        ticks[:3] = [np.iinfo(np.int64).min, -1, 0]
        out = np.empty_like(ticks)
        floor_ticks(ticks, step, out, 0, len(ticks))
        expected = ticks // step * step
        expected[0] = ticks[0]  # NaT stays NaT
        tm.assert_numpy_array_equal(out, expected)

    def test_floor_ticks_refuses_rows_outside(self):
        from pandas._libs.lazy_fused_agg import floor_ticks

        ticks = np.arange(4, dtype=np.int64)
        with pytest.raises(ValueError, match="fit"):
            floor_ticks(ticks, 2, np.empty(3, dtype=np.int64), 0, 4)
        with pytest.raises(ValueError, match="fit"):
            floor_ticks(ticks, 0, np.empty(4, dtype=np.int64), 0, 4)

    def test_stepped_slots(self):
        from pandas._libs.lazy_fused_agg import stepped_slots

        step = 60_000_000
        ticks = (np.arange(1000) * 7 % 997 * step + 1_373_000_000_000_000).astype(
            np.int64
        )
        least = int(ticks.min())
        out = np.empty_like(ticks)
        assert stepped_slots(ticks, least, step, out)
        tm.assert_numpy_array_equal(out, (ticks - least) // step)
        ticks[500] += 1  # off the step
        assert not stepped_slots(ticks, least, step, out)
        assert not stepped_slots(ticks, least + 1, step, out)  # below the least

    def test_first_appearance_stepped_codes(self):
        from pandas._libs.lazy_groupby import first_appearance_stepped_codes

        rng = np.random.default_rng(3)
        step = 60_000_000
        slots = np.repeat(rng.integers(0, 40, 300), rng.integers(1, 4, 300))
        ticks = (slots * step + 1_373_000_000_000_000).astype(np.int64)
        least = int(ticks.min())
        space = (int(ticks.max()) - least) // step + 1
        codes, n_groups, firsts = first_appearance_stepped_codes(
            ticks, least, step, space
        )
        expected, uniques = pd.factorize(ticks)
        assert n_groups == len(uniques)
        tm.assert_numpy_array_equal(codes, expected.astype(np.int64))
        first = np.full(n_groups, len(ticks))
        np.minimum.at(first, expected, np.arange(len(ticks)))
        tm.assert_numpy_array_equal(firsts, first)
        ticks[len(ticks) // 2] += 1  # off the step
        assert first_appearance_stepped_codes(ticks, least, step, space) is None


class TestConjunctionMask:
    """A filter that ANDs comparisons of plain NumPy columns with number
    literals runs as one compiled pass: the same booleans as NumPy's."""

    TYPES = [
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
        np.uint16,
        np.uint32,
        np.float64,
        np.bool_,
    ]

    @pytest.mark.parametrize("seed", range(4))
    def test_matches_numpy(self, seed):
        from pandas.lazy.backends.array_eval import _compiled_conjunction

        rng = np.random.default_rng(seed)
        n = 50_003
        columns = {}
        for t in self.TYPES:
            if t is np.float64:
                v = rng.random(n) * 10 - 3
                v[::11] = np.nan
            elif t is np.bool_:
                v = rng.random(n) < 0.5
            else:
                v = rng.integers(0, 9, n).astype(t)
            columns[np.dtype(t).name] = v
        ufuncs = [
            np.less,
            np.less_equal,
            np.greater,
            np.greater_equal,
            np.equal,
            np.not_equal,
        ]
        for _ in range(60):
            leaves = []
            expected = np.ones(n, dtype=bool)
            for _ in range(rng.integers(1, 5)):
                v = columns[rng.choice(list(columns))]
                ufunc = ufuncs[rng.integers(0, 6)]
                literal = (
                    float(rng.random() * 8 - 1)
                    if rng.random() < 0.3
                    else int(rng.integers(-2, 10))
                )
                if v.dtype == np.bool_:
                    literal = bool(rng.random() < 0.5)
                if rng.random() < 0.5:
                    leaves.append(("cmp", ufunc, v, literal))
                    expected &= ufunc(v, literal)
                else:
                    leaves.append(("cmp", ufunc, literal, v))
                    expected &= ufunc(literal, v)
            tree = leaves[0]
            for leaf in leaves[1:]:
                tree = ("and_", tree, leaf)
            compiled = _compiled_conjunction(tree)
            assert compiled is not None
            out = np.empty(n, dtype=bool)
            compiled.mask_parts(out, range(0, n, 3 * 4096), 4096)
            compiled.mask_parts(out, range(4096, n, 3 * 4096), 4096)
            compiled.mask_parts(out, range(8192, n, 3 * 4096), 4096)
            tm.assert_numpy_array_equal(out, expected)

    def test_other_shapes_stay_with_numpy(self):
        from pandas.lazy.backends.array_eval import _compiled_conjunction

        x = np.arange(10, dtype=np.int64)
        f32 = np.arange(10, dtype=np.float32)
        assert (
            _compiled_conjunction(
                ("or_", ("cmp", np.less, x, 3), ("cmp", np.less, x, 5))
            )
            is None
        )
        assert _compiled_conjunction(("cmp", np.less, f32, 3.5)) is None
        assert _compiled_conjunction(("cmp", np.less, x, x)) is None
        assert _compiled_conjunction(("cmp", np.less, x, 2**70)) is None

    def test_refuses_columns_that_do_not_fit(self):
        from pandas._libs.lazy_fused_agg import conjunction_mask

        cols = [np.arange(10, dtype=np.int64)]
        args = (
            np.array([3]),
            np.array([0]),
            np.array([5]),
            np.array([0.0]),
            np.array([0], dtype=np.uint8),
        )
        with pytest.raises(ValueError, match="fit"):
            conjunction_mask(cols, *args, np.empty(11, dtype=np.uint8), 0, 11)
        with pytest.raises(ValueError, match="fit"):
            conjunction_mask(
                [np.arange(10, dtype=np.int32)], *args, np.empty(10, np.uint8), 0, 10
            )


@pytest.mark.parametrize(
    "bounds", [[0, 5, 2], [-1, 1, 2], [0, 1, 99]], ids=["down", "negative", "past"]
)
def test_rank_kernels_refuse_bounds_that_do_not_fit(bounds):
    bounds = np.array(bounds, dtype=np.int64)
    rows = np.arange(3, dtype=np.int64)
    with pytest.raises(ValueError, match="do not fit"):
        lg.merge_ranks_of_run(rows, bounds, np.empty(3, dtype=np.int64), 0)
    with pytest.raises(ValueError, match="do not fit"):
        lg.remap_rows_i8(
            rows, 0, 3, np.zeros(3, dtype=np.int64), np.zeros(3, dtype=np.int64), bounds
        )


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
@pytest.mark.parametrize("field", ["hour", "minute", "second"])
def test_clock_fields_off_the_ticks(unit, field, monkeypatch):
    # floor division and floor remainder, as pandas reads them; NaT gives a
    # float64 column with NaN, as in pandas; by row slices when long
    from pandas.lazy.backends.numpy import datetime as ndt

    monkeypatch.setattr(ndt, "_PARALLEL_FLOOR_MIN_ROWS", 0)
    rng = np.random.default_rng(14)
    info = np.iinfo(np.int64)
    ticks = np.concatenate(
        [rng.integers(-(10**17), 10**17, 5_000), [info.max, info.min + 1, -1, 0, 1]]
    )
    for with_nat in (False, True):
        values = np.append(ticks, info.min) if with_nat else ticks
        times = values.view(f"M8[{unit}]")
        expected = getattr(pd.Series(times).dt, field).to_numpy()
        with pd.option_context("compute.lazy.threads", 4):
            got = ndt.clock_field(times, field)
        tm.assert_numpy_array_equal(got, expected)
    assert ndt.clock_field(np.arange(3).view("M8[D]"), field) is None


class TestKeysInOneWord:
    @pytest.fixture(autouse=True)
    def low_gate(self, monkeypatch):
        monkeypatch.setattr(nsort, "RADIX_MIN_ROWS", 1)

    @pytest.mark.parametrize(
        "descending", [(False, False), (True, False), (True, True)]
    )
    @pytest.mark.parametrize("low, high", [(0, 3), (-40, 5), (-(2**40), 2**39)])
    @pytest.mark.parametrize("gaps", [False, True])
    def test_order(self, rng, descending, low, high, gaps):
        n = 700
        keys = [
            rng.integers(low, high, n),
            rng.integers(-2, 3, n).astype(np.int32),
        ]
        if gaps:
            keys = [key.astype(np.float64) for key in keys]
            for key in keys:
                key[rng.random(n) < 0.1] = np.nan
        assert nsort.in_one_word(keys, 54, descending) is not None
        got = nsort.radix_lexsort(keys, descending)
        frame = pd.DataFrame(dict(enumerate(keys)))
        by = [-frame[i] if desc else frame[i] for i, desc in enumerate(descending)]
        expected = pd.concat(by, axis=1).sort_values([0, 1], kind="stable").index
        tm.assert_numpy_array_equal(np.asarray(got, np.int64), expected.to_numpy())

    @pytest.mark.parametrize(
        "key",
        [
            np.array([0.5, 1, 2]),
            np.array([1, 2, 0.5]),
            np.array([1.0, np.inf, 2]),
            np.full(3, np.nan),
            np.array([0, 2**53, 1]),
            np.array([0, 2**52, 1]),
            np.array([np.iinfo(np.int64).min, 0, 1]),
        ],
    )
    def test_other_values(self, key):
        # (the last but one: 2 ** 52 and the other key do not fit)
        other = np.array([0, 2**12, 5])
        assert nsort.in_one_word([key, other], 62) is None

    @pytest.mark.parametrize("ordered", [True, False])
    def test_many_group_keys(self, rng, monkeypatch, ordered):
        monkeypatch.setattr(gb_gates, "PARALLEL_FACTORIZE_MIN_ROWS", 0)
        n = 5000
        row = rng.integers(0, 60, n)
        wide = np.where(row % 7, row * 10.0**9, -0.0)
        keys = [wide, row % 7 == 0, row % 5, (row % 5).astype(np.int8), row % 3, row]
        word = gb_keys._one_word(keys)
        codes, n_groups = gb_keys._hashed_key_tuple_codes(keys, n, ordered)
        expected, uniques = pd.factorize(row)
        assert len(np.unique(word)) == n_groups == len(uniques)
        if ordered:
            tm.assert_numpy_array_equal(codes, expected.astype(np.int64))
        else:
            pairs = np.unique(np.stack([codes, expected]), axis=1)
            assert pairs.shape[1] == n_groups
        # few keys, missing values, parts of numbers, and very many groups
        assert gb_keys._one_word(keys[:5]) is None
        for other in (np.where(row == 3, np.nan, 1.0), row / 2, np.arange(n) * 999):
            assert gb_keys._one_word([*keys[1:], other]) is None


@pytest.mark.parametrize("dtype", ["int64", "float32", "float64", "M8[us]", "m8[ns]"])
def test_where_on_threads(rng, monkeypatch, dtype):
    from pandas.lazy.backends.numpy.slices import where

    monkeypatch.setattr("pandas.lazy.threads.SLICED_MIN_ROWS", 1000)
    n = 300_000
    value, other = rng.integers(0, 99, (2, n)).astype(dtype)
    condition = rng.random(n) < 0.3
    for one in (value, value[:1].reshape(())):
        got = where(condition, one, other)
        tm.assert_numpy_array_equal(got, np.where(condition, one, other))


@pytest.mark.parametrize("function", ["ffill", "bfill"])
@pytest.mark.parametrize("limit", [None, 1])
@pytest.mark.parametrize(
    "dtype", ["Int64", "Float64", "boolean", "str", "int8[pyarrow]", "string[pyarrow]"]
)
def test_fills_of_masked_and_arrow_columns(rng, function, limit, dtype):
    n = 500
    values = pd.Series(rng.integers(0, 2, n))
    values = values.astype(str if "str" in dtype else int).astype(dtype)
    group = pd.Series(rng.integers(0, 9, n), dtype="Int64").mask(rng.random(n) < 0.05)
    frame = pd.DataFrame({"g": group, "v": values.mask(rng.random(n) < 0.5)})
    fill = getattr(col("v"), function)(limit=limit).over("g").alias("v")
    got = frame.lazy().select(fill).collect()
    expected = getattr(frame.groupby("g")[["v"]], function)(limit=limit)
    tm.assert_frame_equal(got, expected)


def test_many_places(rng):
    """More groups by place than fit a cache, on several threads."""
    from pandas.lazy.physical.groupby import coded

    n = 1 << 22
    frame = pd.DataFrame({"g": rng.integers(0, 1_000, n), "v": rng.random(n)})
    frame["h"] = rng.integers(0, 400, n)
    found = []
    real = coded.aggregates_by_place

    def counted(*args, **kwargs):
        found.append(real(*args, **kwargs))
        return found[-1]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(coded, "aggregates_by_place", counted)
        got = frame.lazy().group_by("g", "h").agg(col("v").sum().alias("v")).collect()
    assert found and found[0] is not None
    expected = frame.groupby(["g", "h"], sort=False, as_index=False)["v"].sum()
    tm.assert_frame_equal(got, expected)


@pytest.mark.parametrize("function", ["var", "std", "sem"])
@pytest.mark.parametrize("n_groups", [1, 3, 5_000])
def test_spreads_by_ranges_of_groups(rng, monkeypatch, function, n_groups):
    from pandas.lazy.physical.groupby import reduce

    monkeypatch.setattr(reduce, "_SPREAD_ON_THREADS_MIN_ROWS", 10)
    gid = rng.integers(-1, n_groups, 20_000)
    values = rng.normal(1e6, 1, len(gid))
    values[::7] = np.nan
    result = reduce._grouped_spread(gid, values, n_groups, function)
    rows = gid >= 0
    expected = getattr(pd.Series(values[rows]).groupby(gid[rows]), function)()
    expected = expected.reindex(range(n_groups)).to_numpy()
    tm.assert_numpy_array_equal(result, expected)


def test_zeros_and_nans_have_one_equality_value(rng):
    from pandas.lazy.backends.numpy.distinct import equality_values

    values = rng.choice([0.0, -0.0, np.nan, -np.nan, 1.5], 200_000)
    result = equality_values(values)
    assert len(np.unique(result)) == 3
    tm.assert_numpy_array_equal(result == 0, values == 0)


def test_missing_keys_of_a_wide_key_space(rng):
    # five keys of 40,000 values each do not fit one int64: the first ones are
    # numbered again, and a row with one of those missing must still be dropped
    n = 60_000
    df = pd.DataFrame({f"k{i}": rng.integers(0, 40_000, n) for i in range(6)})
    for name in ("k0", "k1", "k5"):
        df[name] = df[name].where(rng.random(n) > 0.1)
    df = pd.concat([df, df[::3]], ignore_index=True)
    keys = list(df.columns)
    df["v"] = np.arange(len(df))
    result = df.lazy().group_by(*keys).agg(pd.lazy.col("v").sum().alias("v")).collect()
    expected = df.groupby(keys, as_index=False)["v"].sum()
    tm.assert_frame_equal(
        result.sort_values(keys, ignore_index=True),
        expected.sort_values(keys, ignore_index=True),
    )
