"""Group-bys and whole-frame work on wide keys and columns (large integer
ids, long text): the paths a web-analytics table takes."""

import warnings

import numpy as np
import pyarrow as pa
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col
from pandas.lazy.backends.convert import LazyFallbackWarning
from pandas.lazy.backends.grouped import ints_as_64_bits
from pandas.lazy.physical.groupby import (
    coded as physical_groupby_coded,
    gates as physical_groupby_gates,
    keys as physical_groupby_keys,
    reduce as physical_groupby_reduce,
)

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
def threads(request, monkeypatch):
    # the parallel key paths start at 100,000 rows; run them on small frames
    monkeypatch.setattr(physical_groupby_gates, "PARALLEL_FACTORIZE_MIN_ROWS", 16)
    monkeypatch.setattr(physical_groupby_gates, "PARALLEL_GROUPBY_MIN_ROWS", 16)
    with pd.option_context("compute.lazy.threads", request.param):
        yield request.param


def _hits(n=3000, seed=0, text="str"):
    rng = np.random.default_rng(seed)
    urls = np.array(
        [f"http://example.com/some/long/path/page-{i:05d}?x={i % 7}" for i in range(97)]
        + ["", "a", "http://example.com/some/long/path/page-00000?x=1"],
        dtype=object,
    )
    frame = pd.DataFrame(
        {
            # ids far beyond 2**53, where a float sum is not exact
            "watch": rng.integers(2**61, 2**62, n),
            "user": rng.choice(rng.integers(-(2**62), 2**62, 300), n),
            "ip": rng.choice(rng.integers(-(2**31), 2**31, 200), n).astype(np.int32),
            "region": rng.integers(0, 40, n).astype(np.int16),
            "width": rng.integers(0, 2000, n).astype(np.int16),
            "refresh": rng.integers(0, 2, n).astype(np.int8),
            "url": rng.choice(urls, n),
            "phrase": rng.choice(np.array(["", "", "", "cat", "dog"], dtype=object), n),
        }
    )
    for name in ("url", "phrase"):
        frame[name] = frame[name].astype(text)
    return frame


def _sorted(result, by):
    return result.sort_values(by, kind="stable").reset_index(drop=True)


def _group_by_fallbacks(query, mode):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = query.collect(**mode)
    reasons = [
        str(w.message)
        for w in caught
        if issubclass(w.category, LazyFallbackWarning) and "group-by" in str(w.message)
    ]
    return result, reasons


class TestCountAndMeanOfLargeValues:
    def test_count_of_a_large_valued_column_stays_in_the_engine(self, threads):
        frame = _hits()
        query = (
            frame.lazy()
            .group_by("region")
            .agg(
                col("watch").count().alias("n"),
                col("width").mean().alias("mean"),
                col("refresh").sum().alias("refreshes"),
            )
        )
        result, reasons = _group_by_fallbacks(query, {"use_physical_planner": True})
        assert reasons == []
        expected = frame.groupby("region", as_index=False, sort=False).agg(
            n=("watch", "count"), mean=("width", "mean"), refreshes=("refresh", "sum")
        )
        tm.assert_frame_equal(
            _sorted(result, "region"), _sorted(expected, "region"), check_dtype=False
        )

    def test_mean_of_large_values(self, mode, threads):
        frame = _hits()
        result = (
            frame.lazy()
            .group_by("region")
            .agg(col("watch").mean().alias("mean"), col("watch").count().alias("n"))
            .collect(**mode)
        )
        expected = frame.groupby("region", as_index=False, sort=False).agg(
            mean=("watch", "mean"), n=("watch", "count")
        )
        tm.assert_frame_equal(
            _sorted(result, "region"),
            _sorted(expected, "region"),
            check_dtype=False,
            rtol=1e-12,
        )

    def test_sum_of_large_values_is_exact(self, mode, threads):
        frame = _hits()
        frame["watch"] = frame["watch"] // 2**12  # sums fit int64, not float64
        result = (
            frame.lazy()
            .group_by("region")
            .agg(col("watch").sum().alias("total"))
            .collect(**mode)
        )
        expected = frame.groupby("region", as_index=False, sort=False).agg(
            total=("watch", "sum")
        )
        tm.assert_frame_equal(
            _sorted(result, "region"), _sorted(expected, "region"), check_dtype=False
        )


KEYS = [
    ["watch", "ip"],
    ["user", "phrase"],
    ["user", "region", "phrase"],
    ["ip", "url"],
    ["url", "phrase"],
    ["region", "url"],
    ["url"],
    ["user"],
    ["ip"],
]


class TestWideKeys:
    @pytest.mark.parametrize("keys", KEYS, ids=["+".join(k) for k in KEYS])
    @pytest.mark.parametrize("text", ["str", "string[pyarrow]"])
    def test_group_by_matches_eager(self, keys, text, mode, threads):
        frame = _hits(text=text)
        result = (
            frame.lazy()
            .group_by(*keys)
            .agg(
                col("width").count().alias("n"),
                col("width").sum().alias("total"),
                col("refresh").mean().alias("share"),
                col("width").max().alias("widest"),
            )
            .collect(**mode)
        )
        expected = frame.groupby(keys, as_index=False, sort=False).agg(
            n=("width", "count"),
            total=("width", "sum"),
            share=("refresh", "mean"),
            widest=("width", "max"),
        )
        assert len(result) == len(expected)
        tm.assert_frame_equal(
            _sorted(result, keys), _sorted(expected, keys), check_dtype=False
        )

    def test_groups_come_in_order_of_first_appearance(self, threads):
        frame = _hits()
        result = (
            frame.lazy()
            .group_by("user", "url")
            .agg(col("width").count().alias("n"))
            .collect(use_physical_planner=True)
        )
        expected = frame.groupby(["user", "url"], as_index=False, sort=False).agg(
            n=("width", "count")
        )
        tm.assert_frame_equal(result, expected, check_dtype=False)

    @pytest.mark.parametrize("seed", range(8))
    def test_key_tuple_codes(self, seed, threads):
        frame = _hits(n=2000, seed=seed)
        keys = [
            frame["user"].to_numpy(),
            frame["ip"].to_numpy(),
            pa.array(frame["url"].to_numpy(dtype=object), type=pa.string()),
        ]
        codes = physical_groupby_keys._hashed_key_tuple_codes(keys, len(frame))
        if threads == 1:
            assert codes is None
            return
        assert codes is not None
        expected = frame.groupby(["user", "ip", "url"], sort=False).ngroup()
        tm.assert_numpy_array_equal(codes[0], expected.to_numpy(dtype=np.int64))
        assert codes[1] == expected.max() + 1

    def test_small_keys_keep_the_direct_path(self, threads):
        frame = _hits()
        keys = [frame["region"].to_numpy(), frame["refresh"].to_numpy()]
        assert physical_groupby_keys._hashed_key_tuple_codes(keys, len(frame)) is None

    def test_text_key_with_nulls(self, mode, threads):
        frame = _hits(text="string[pyarrow]")
        frame.loc[::7, "url"] = None
        result = (
            frame.lazy()
            .group_by("user", "url")
            .agg(col("width").sum().alias("total"))
            .collect(**mode)
        )
        expected = frame.groupby(["user", "url"], as_index=False, sort=False).agg(
            total=("width", "sum")
        )
        tm.assert_frame_equal(
            _sorted(result, ["user", "url"]),
            _sorted(expected, ["user", "url"]),
            check_dtype=False,
        )


class TestSourceKeyUnique:
    @pytest.mark.parametrize("duplicate", [False, True])
    def test_scattered_ids(self, duplicate, threads):
        rng = np.random.default_rng(5)
        ids = rng.permutation(np.arange(5000, dtype=np.int64)) * 2**40
        if duplicate:
            ids[-1] = ids[17]
        frame = pd.DataFrame({"id": ids})
        # the fixture lowers the size gate, so this column counts as large:
        # scattered ids of a large column are not hashed, only "not known"
        assert physical_groupby_reduce._source_key_unique(frame, "id") is False

    @pytest.mark.parametrize("duplicate", [False, True])
    def test_scattered_ids_of_a_small_source(self, duplicate):
        rng = np.random.default_rng(5)
        ids = rng.permutation(np.arange(5000, dtype=np.int64)) * 2**40
        if duplicate:
            ids[-1] = ids[17]
        frame = pd.DataFrame({"id": ids})
        assert physical_groupby_reduce._source_key_unique(frame, "id") is not duplicate


class TestTextHash:
    def test_equal_texts_hash_alike_and_others_apart(self):
        from pandas._libs.lazy_groupby import hash_string_col

        # every length around the 8-byte word, shared prefixes and suffixes
        texts = sorted(
            {"x" * k for k in range(40)}
            | {"x" * k + "y" for k in range(40)}
            | {"y" + "x" * k for k in range(40)}
            | {"ab" * k + "\x00" for k in range(20)}
            | {"", "\x00", "\x00\x00", "ü", "üü", "日本語のテキスト"}
        )
        rows = texts + texts[::-1]
        arr = pa.array(rows, type=pa.string())
        offsets, data = physical_groupby_keys._hash_str_buffers(arr)
        n = len(rows)
        first = np.empty(n, dtype=np.uint64)
        second = np.empty(n, dtype=np.uint64)
        hash_string_col(offsets, data, first, second, True, 0, n)
        for acc in (first, second):
            tm.assert_numpy_array_equal(acc[: len(texts)], acc[len(texts) :][::-1])
            assert len(np.unique(acc[: len(texts)])) == len(texts)


class TestLiteralContains:
    @pytest.mark.parametrize(
        "needle", ["page-0001", ".", "?x=", "a.*b", "(", "\\", "", "ü", "[x]", "$"]
    )
    @pytest.mark.parametrize("text", ["str", "string[pyarrow]"])
    def test_matches_eager(self, needle, text, mode):
        frame = _hits(n=600, text=text)
        frame.loc[::9, "url"] = frame.loc[::9, "url"] + "a.*b(\\ü[x]$"
        result = (
            frame.lazy()
            .filter(col("url").str.contains(needle, regex=False))
            .select("url", "width")
            .collect(**mode)
        )
        keep = frame["url"].str.contains(needle, regex=False)
        expected = frame.loc[keep, ["url", "width"]].reset_index(drop=True)
        tm.assert_frame_equal(result.reset_index(drop=True), expected)


class TestDistinctCounts:
    @pytest.mark.parametrize("column", ["user", "ip", "watch", "url", "phrase"])
    def test_whole_frame(self, column, mode):
        frame = _hits(n=6000)  # past the size where the hash table takes over
        result = frame.lazy().agg(col(column).n_unique().alias("n")).collect(**mode)
        assert result["n"].tolist() == [frame[column].nunique()]

    def test_floats_with_missing_values(self, mode):
        rng = np.random.default_rng(2)
        values = rng.choice(np.array([np.nan, 0.0, -0.0, 1.5, 2.5]), 6000)
        frame = pd.DataFrame({"v": values})
        result = frame.lazy().agg(col("v").n_unique().alias("n")).collect(**mode)
        assert result["n"].tolist() == [frame["v"].nunique()]


class TestSourceColumns:
    def test_a_query_reads_only_the_columns_it_uses(self):
        frame = _hits(n=200)
        query = frame.lazy().filter(col("region") > 5).select("width")
        plan = query.explain()
        assert "DataFrameSource(columns=['region', 'width']" in plan.replace(
            "['width', 'region']", "['region', 'width']"
        )

    def test_results_do_not_change(self, mode):
        frame = _hits(n=200)
        result = frame.lazy().filter(col("region") > 5).select("width").collect(**mode)
        expected = frame.loc[frame["region"] > 5, ["width"]].reset_index(drop=True)
        tm.assert_frame_equal(result.reset_index(drop=True), expected)

    def test_a_count_of_rows_needs_no_column(self, mode):
        frame = _hits(n=200)
        result = frame.lazy().agg(col("width").count().alias("n")).collect(**mode)
        assert result["n"].tolist() == [200]

    def test_the_source_frame_is_not_changed(self, mode):
        frame = _hits(n=200)
        before = frame.copy()
        frame.lazy().select("width").with_columns(
            (col("width") + 1).alias("width")
        ).collect(**mode)
        tm.assert_frame_equal(frame, before)


class TestTextAggregatesAmongNumbers:
    """The min, max or distinct count of a text column, or the mean of a
    text length, in a group-by whose other columns are NumPy."""

    @pytest.mark.parametrize("keys", [["region"], ["user", "region"], ["phrase"]])
    @pytest.mark.parametrize("text", ["str", "string[pyarrow]"])
    @pytest.mark.parametrize("missing", [False, True])
    def test_matches_the_default_evaluator(self, keys, text, missing, mode, threads):
        frame = _hits(text=text)
        if missing:
            frame.loc[::6, "url"] = None
            frame.loc[frame["region"] == 3, "url"] = None
        query = (
            frame.lazy()
            .filter(col("width") > 100)
            .group_by(*keys)
            .agg(
                col("url").min().alias("first"),
                col("url").max().alias("last"),
                col("url").n_unique().alias("urls"),
                col("url").str.len().mean().alias("length"),
                col("width").count().alias("n"),
                col("width").sum().alias("total"),
            )
        )
        result = _sorted(query.collect(**mode), keys)
        expected = _sorted(
            query.collect(optimize=False, use_physical_planner=False), keys
        )
        tm.assert_frame_equal(result, expected)

    def test_stays_in_the_engine(self, threads):
        frame = _hits()
        query = (
            frame.lazy()
            .group_by("region")
            .agg(
                col("url").min().alias("first"),
                col("url").n_unique().alias("urls"),
                col("url").str.len().mean().alias("length"),
                col("width").count().alias("n"),
            )
        )
        result, reasons = _group_by_fallbacks(query, {"use_physical_planner": True})
        assert reasons == []
        expected = frame.groupby("region", as_index=False, sort=False).agg(
            first=("url", "min"), urls=("url", "nunique"), n=("width", "count")
        )
        tm.assert_frame_equal(
            _sorted(result[["region", "first", "urls", "n"]], "region"),
            _sorted(expected, "region"),
            check_dtype=False,
        )


class TestOnePiece:
    def test_single_chunk_is_not_copied(self):
        from pandas.lazy.backends.convert import in_one_piece

        arr = pa.array(["a", "bb", "ccc"], type=pa.large_string())
        got = in_one_piece(pa.chunked_array([arr]))
        assert got.buffers()[2].address == arr.buffers()[2].address
        assert got.to_pylist() == ["a", "bb", "ccc"]

    @pytest.mark.parametrize(
        "chunks",
        [
            [["a", "bb"], ["ccc"]],
            [[], ["a"], []],
            [],
        ],
    )
    def test_several_chunks_are_combined(self, chunks):
        from pandas.lazy.backends.convert import in_one_piece

        chunked = pa.chunked_array(
            [pa.array(c, type=pa.string()) for c in chunks], type=pa.string()
        )
        got = in_one_piece(chunked)
        assert isinstance(got, pa.Array)
        assert got.to_pylist() == [x for c in chunks for x in c]

    def test_sliced_chunk_keeps_its_rows(self):
        from pandas.lazy.backends.convert import in_one_piece

        arr = pa.array(["a", "bb", "ccc", "dddd"], type=pa.string()).slice(1, 2)
        got = in_one_piece(pa.chunked_array([arr]))
        assert got.to_pylist() == ["bb", "ccc"]


class TestCodesAtRows:
    def test_writes_the_listed_rows_only(self):
        from pandas._libs.lazy_groupby import codes_at_rows

        records = np.zeros((5, 3), dtype=np.uint64)
        records[:, 2] = [4, 0, 2, 1, 3]
        of_records = np.array([9, 1, 0, 1, 9], dtype=np.int64)
        of_groups = np.array([70, 80], dtype=np.int64)
        codes = np.array([10, 20, 30, 40, 50], dtype=np.int64)
        codes_at_rows(records, 1, 4, of_records, of_groups, codes)
        expected = np.array([80, 80, 70, 40, 50], dtype=np.int64)
        tm.assert_numpy_array_equal(codes, expected)
        codes_at_rows(records, 2, 2, of_records, of_groups, codes)
        tm.assert_numpy_array_equal(codes, expected)


def _one_row_frame(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    gaps = rng.normal(size=n)
    gaps[::7] = np.nan
    return pd.DataFrame(
        {
            "watch": rng.permutation(np.arange(2**61, 2**61 + n)),
            "ip": rng.integers(-(2**31), 2**31, n).astype(np.int32),
            "refresh": rng.integers(0, 2, n).astype(np.int8),
            "width": rng.integers(-2000, 2000, n).astype(np.int16),
            "big": rng.integers(2**62, 2**63, n, dtype=np.uint64),
            "gaps": gaps,
            "narrow": gaps.astype(np.float32),
            "flag": rng.integers(0, 2, n).astype(bool),
        }
    )


class TestOneRowGroups:
    """A unique key gives every row its own group: counts and sums are the
    rows' own values, with no bincount."""

    VALUES = ["refresh", "width", "big", "gaps", "narrow", "flag"]

    @pytest.fixture
    def taken(self, monkeypatch):
        calls = []
        original = physical_groupby_reduce._one_row_totals

        def spy(*args):
            calls.append(1)
            return original(*args)

        monkeypatch.setattr(physical_groupby_coded, "_one_row_totals", spy)
        return calls

    @pytest.mark.parametrize("value", VALUES)
    @pytest.mark.parametrize("keys", [["watch"], ["watch", "ip"]])
    def test_matches_eager(self, value, keys, threads, taken):
        frame = _one_row_frame()
        aggs = [
            col(value).count().alias("n"),
            col(value).sum().alias("total"),
            col(value).max().alias("top"),
        ]
        named = {
            "n": (value, "count"),
            "total": (value, "sum"),
            "top": (value, "max"),
        }
        if value != "big":
            aggs.append(col(value).mean().alias("avg"))
            named["avg"] = (value, "mean")
        result = (
            frame.lazy().group_by(*keys).agg(*aggs).collect(use_physical_planner=True)
        )
        expected = frame.groupby(keys, as_index=False, sort=False).agg(**named)
        # a grouped integer sum is 64 bits wide (EAGER_DIFFERENCES.md)
        # (eager's sum of one bool is a bool)
        expected["total"] = expected["total"].astype(
            "int64"
            if frame[value].dtype == bool
            else ints_as_64_bits(frame[value]).dtype
        )
        tm.assert_frame_equal(result, expected)

    def test_taken_for_a_unique_key(self, threads, taken):
        frame = _one_row_frame()
        frame.lazy().group_by("watch", "ip").agg(col("width").sum().alias("t")).collect(
            use_physical_planner=True
        )
        if threads > 1:
            assert taken

    def test_not_taken_for_repeated_keys(self, threads, taken):
        frame = _one_row_frame()
        frame["watch"] = frame["watch"] % 5
        frame.lazy().group_by("watch").agg(col("width").sum().alias("t")).collect(
            use_physical_planner=True
        )
        assert not taken

    def test_totals_directly(self):
        values = {
            "i": np.array([3, -2, 7], dtype=np.int8),
            "f": np.array([1.5, np.nan, 2.0]),
            "b": np.array([True, False, True]),
        }
        counts, sums, wide, floats = physical_groupby_reduce._one_row_totals(
            values, {"i", "f", "b"}, {"i", "f", "b"}
        )
        tm.assert_numpy_array_equal(counts["f"], np.array([1, 0, 1]))
        tm.assert_numpy_array_equal(counts["i"], np.array([1, 1, 1]))
        tm.assert_numpy_array_equal(sums["i"], values["i"].astype(np.int64))
        tm.assert_numpy_array_equal(sums["f"], np.array([1.5, 0.0, 2.0]))
        tm.assert_numpy_array_equal(sums["b"], np.array([1, 0, 1]))
        assert not floats


class TestDenseGroups:
    """As many groups as rows per chunk: the bincounts run side by side,
    one per column, instead of splitting each by rows."""

    def test_dense_rule(self):
        assert physical_groupby_reduce._groups_dense(1000, 4000, 4)
        assert not physical_groupby_reduce._groups_dense(10, 4000, 4)

    @pytest.mark.parametrize("n_groups", [1, 7, 500, 1999])
    def test_bincount_many_matches_numpy(self, n_groups, threads):
        rng = np.random.default_rng(n_groups)
        g = rng.integers(0, n_groups, 2000)
        w = rng.normal(size=2000)
        got = physical_groupby_reduce._bincount_many([(g, None), (g, w)], n_groups)
        tm.assert_numpy_array_equal(got[0], np.bincount(g, minlength=n_groups))
        tm.assert_almost_equal(got[1], np.bincount(g, w, minlength=n_groups))
        tm.assert_almost_equal(
            physical_groupby_reduce._bincount(g, n_groups, w),
            np.bincount(g, w, minlength=n_groups),
        )

    @pytest.mark.parametrize("nbins", [3, 1500])
    def test_first_positions(self, nbins, threads):
        rng = np.random.default_rng(nbins)
        idx = rng.integers(0, nbins, 2000)
        got = physical_groupby_reduce._first_positions(idx, nbins)
        present = np.unique(idx)
        expected = np.array([np.flatnonzero(idx == b)[0] for b in present])
        tm.assert_numpy_array_equal(got[present], expected)


class TestParallelPartition:
    @pytest.mark.parametrize("n", [5, 2000, 20_011])
    @pytest.mark.parametrize("n_buckets", [1, 2, 16, 64])
    def test_matches_the_serial_partition(self, n, n_buckets, threads):
        from pandas._libs.lazy_groupby import partition_by_key

        keys = np.random.default_rng(n).integers(0, 2**63, n, dtype=np.uint64)
        keys[::3] = keys[0]  # repeated keys keep their row order
        records, off = physical_groupby_keys._hashes_by_bucket(keys, ~keys, n_buckets)
        expected_perm, expected_off = partition_by_key(keys, n_buckets)
        perm = records[:, 2].astype(np.int64)
        tm.assert_numpy_array_equal(perm, expected_perm)
        tm.assert_numpy_array_equal(off, expected_off)
        tm.assert_numpy_array_equal(records[:, 0], keys[perm])
        tm.assert_numpy_array_equal(records[:, 1], ~keys[perm])


class TestDistinctCountOfWideValues:
    """Distinct wide ids per group count raw (group, value) pairs split by
    pair hash across the threads (no value codes first)."""

    @pytest.fixture
    def low(self, monkeypatch):
        monkeypatch.setattr(physical_groupby_reduce, "_PARALLEL_NUNIQUE_MIN_ROWS", 16)

    @pytest.mark.parametrize("seed", range(4))
    @pytest.mark.parametrize("skew", [False, True])
    def test_matches_eager(self, seed, skew, threads, low, mode):
        rng = np.random.default_rng(seed)
        n = 3000
        region = rng.integers(0, 40, n)
        if skew:
            region[: n * 3 // 4] = 7  # one group holds most rows
        frame = pd.DataFrame(
            {
                "region": rng.permutation(region),
                "user": rng.choice(rng.integers(-(2**62), 2**62, 500), n),
                "big": rng.choice(
                    rng.integers(2**63, 2**64 - 1, 300, dtype=np.uint64), n
                ),
            }
        )
        result = (
            frame.lazy()
            .group_by("region")
            .agg(
                col("user").n_unique().alias("u"),
                col("big").n_unique().alias("b"),
                col("user").count().alias("n"),
            )
            .collect(**mode)
        )
        expected = frame.groupby("region", as_index=False, sort=False).agg(
            u=("user", "nunique"), b=("big", "nunique"), n=("user", "count")
        )
        tm.assert_frame_equal(result, expected, check_dtype=False)

    @pytest.mark.parametrize("seed", range(3))
    def test_floats_by_their_bits(self, seed, threads, low, mode):
        # a float column counts -0.0 and 0.0 once and skips NaN (it took a
        # value factorize: 2M rows 330 ms)
        rng = np.random.default_rng(seed)
        n = 3000
        values = rng.choice(
            np.r_[rng.normal(size=400), [0.0, -0.0, np.nan, np.inf, -np.inf]], n
        )
        frame = pd.DataFrame({"g": rng.integers(0, 30, n), "v": values})
        frame.loc[frame["g"] == 3, "v"] = np.nan  # a group with no value
        result = (
            frame.lazy()
            .group_by("g")
            .agg(col("v").n_unique().alias("u"))
            .collect(**mode)
        )
        expected = frame.groupby("g", as_index=False, sort=False).agg(
            u=("v", "nunique")
        )
        tm.assert_frame_equal(result, expected, check_dtype=False)

    def test_rows_masked_out(self, threads):
        gid = np.array([0, 1, 0, 1, 0, -1, 2], dtype=np.int64)
        vals = np.array([5, 5, 5, 6, 2**62, 9, 1], dtype=np.int64)
        keep = (gid >= 0).view(np.uint8)
        got = physical_groupby_reduce._bucketed_pairs_nunique(gid, vals, keep, 3, 3)
        tm.assert_numpy_array_equal(got, np.array([2, 2, 1]))
        with pytest.raises(IndexError, match="group out of range"):
            physical_groupby_reduce._bucketed_pairs_nunique(gid, vals, None, 3, 2)


class TestFactorizeRanks:
    @pytest.mark.parametrize("n", [0, 1, 7, 5000])
    def test_parallel_factorize_matches_pandas(self, n, threads):
        keys = np.random.default_rng(n).integers(0, max(n // 3, 1), n)
        codes, n_keys = physical_groupby_keys._parallel_factorize(keys)
        expected, uniques = pd.factorize(keys)
        tm.assert_numpy_array_equal(codes, expected.astype(np.int64))
        assert n_keys == len(uniques)

    @pytest.mark.parametrize(
        "runs",
        [
            [[0, 4, 9], [], [1, 2, 10], [3]],
            [[5], [0, 1, 2, 3, 4]],
            [[], []],
            [[2, 7, 8, 30], [0, 31], [9, 10, 11]],
        ],
    )
    def test_merge_ranks_of_run(self, runs):
        from pandas._libs.lazy_groupby import merge_ranks_of_run

        rows = np.array([r for run in runs for r in run], dtype=np.int64)
        bounds = np.cumsum([0] + [len(r) for r in runs]).astype(np.int64)
        ranks = np.empty(len(rows), dtype=np.int64)
        for run in range(len(runs)):
            merge_ranks_of_run(rows, bounds, ranks, run)
        tm.assert_numpy_array_equal(ranks, np.argsort(np.argsort(rows)))

    def test_unordered_parallel_factorize_is_dense(self, monkeypatch):
        monkeypatch.setattr(physical_groupby_keys, "thread_count", lambda: 3)
        rng = np.random.default_rng(6)
        keys = rng.integers(0, 10**12, 3_000) % 401 * 10**9
        codes, n_keys = physical_groupby_keys._parallel_factorize(keys, ordered=False)
        expected, uniques = pd.factorize(keys)
        assert n_keys == len(uniques)
        assert sorted(np.unique(codes)) == list(range(n_keys))
        # one code a key: the same partition of the rows
        pairs = set(zip(codes.tolist(), expected.tolist(), strict=True))
        assert len(pairs) == n_keys

    def test_parallel_factorize_keeps_first_rows_and_sizes(self, monkeypatch):
        monkeypatch.setattr(physical_groupby_keys, "thread_count", lambda: 3)
        rng = np.random.default_rng(5)
        keys = rng.integers(0, 10**12, 3_000) % 997 * 10**9
        codes, n_keys = physical_groupby_keys._parallel_factorize(keys)
        rows = np.arange(len(keys))
        first = np.full(n_keys, len(keys))
        np.minimum.at(first, codes, rows)
        tm.assert_numpy_array_equal(
            physical_groupby_keys.known_first_rows(codes), first
        )
        tm.assert_numpy_array_equal(
            physical_groupby_keys.known_group_sizes(codes),
            np.bincount(codes, minlength=n_keys),
        )
        # kept facts cannot go stale: the codes are read-only
        assert not codes.flags.writeable
        assert physical_groupby_keys.known_group_sizes(codes.copy()) is None


class TestSortedKeyAfterFilter:
    """A sorted key's groups over the rows a filter keeps: renumbered by
    rank, keys read at each run's start."""

    @pytest.mark.parametrize("keep_share", [0.0, 0.01, 0.5, 1.0])
    def test_matches_eager(self, keep_share, threads, mode):
        rng = np.random.default_rng(3)
        n = 5000
        frame = pd.DataFrame(
            {
                "counter": np.sort(rng.integers(0, 2000, n)),
                "url": rng.choice(["", "a", "bé", "http://x/y"], n),
                "w": rng.integers(0, 9, n),
                "u": rng.random(n),
            }
        )
        query = (
            frame.lazy()
            .filter((col("u") < keep_share) & (col("url") != ""))
            .group_by("counter")
            .agg(
                col("url").str.len().mean().alias("l"),
                col("w").sum().alias("s"),
                col("w").count().alias("c"),
            )
        )
        result = query.collect(**mode)
        kept = frame[(frame["u"] < keep_share) & (frame["url"] != "")]
        expected = (
            kept.assign(l=kept["url"].str.len())
            .groupby("counter", as_index=False, sort=False)
            .agg(l=("l", "mean"), s=("w", "sum"), c=("w", "count"))
        )
        tm.assert_frame_equal(
            result.reset_index(drop=True),
            expected.reset_index(drop=True),
            check_dtype=False,
            check_index_type=False,
        )

    def test_renumbering(self):
        gid = np.array([0, 0, 1, 1, 2, 3, 3, 4], dtype=np.int64)
        masked = np.array([-1, 0, -1, -1, 2, 3, -1, 4], dtype=np.int64)
        out, k, first = physical_groupby_reduce._reorder_selected_in_order(
            gid, masked, 5
        )
        tm.assert_numpy_array_equal(out, np.array([-1, 0, -1, -1, 1, 2, -1, 3]))
        assert k == 4
        # each group's first row that was not dropped
        tm.assert_numpy_array_equal(first, np.array([1, 4, 5, 7]))


class TestKeysComputedFromAKey:
    """``k + 1``, ``1 + k`` and ``k - 3`` of an integer key are determined by
    it: the group-by groups by ``k`` alone and reads the others at each
    group's first row."""

    @pytest.mark.parametrize("dtype", ["int32", "int64", "Int64", "int64[pyarrow]"])
    def test_matches_eager(self, dtype, mode):
        rng = np.random.default_rng(1)
        ip = pd.array(rng.integers(-50, 50, 3000), dtype=dtype)
        if dtype in ("Int64", "int64[pyarrow]"):
            ip[::13] = pd.NA
        frame = pd.DataFrame({"ip": ip, "x": rng.integers(0, 5, 3000)})
        result = (
            frame.lazy()
            .with_columns(
                (col("ip") - 1).alias("ip1"),
                (1 + col("ip")).alias("ip2"),
                (col("ip") + 3).alias("ip3"),
            )
            .group_by("ip", "ip1", "ip2", "ip3")
            .agg(col("x").count().alias("c"), col("x").sum().alias("s"))
            .collect(**mode)
        )
        eager = frame.assign(
            ip1=frame["ip"] - 1, ip2=1 + frame["ip"], ip3=frame["ip"] + 3
        )
        expected = eager.groupby(
            ["ip", "ip1", "ip2", "ip3"], as_index=False, sort=False
        ).agg(c=("x", "count"), s=("x", "sum"))
        tm.assert_frame_equal(result, expected, check_dtype=False)

    def test_planned_as_dependent(self):
        from pandas.lazy.optimize.fd import dependent_group_keys

        frame = pd.DataFrame({"ip": np.arange(10), "f": np.arange(10.0)})
        lazy = frame.lazy().with_columns(
            (col("ip") - 1).alias("ip1"),
            (col("f") - 1).alias("f1"),
            (col("ip") * 2).alias("ip2"),
        )
        plan = lazy._plan
        assert dependent_group_keys(plan, ["ip", "ip1"]) == (("ip1",), ())
        # a float column and a product are left alone
        assert dependent_group_keys(plan, ["f", "f1"]) is None
        assert dependent_group_keys(plan, ["ip", "ip2"]) is None


class TestCharLengths:
    VALUES = [
        "",
        "a",
        "héllo",
        "日本語テキスト",
        None,
        "x" * 17 + "é" * 9,
        "🙂🙂abc",
        "abcdefgh",
        "é" * 600,
        "aé" * 300,
    ]

    @pytest.mark.parametrize("large", [False, True])
    @pytest.mark.parametrize("piece", ["whole", "sliced", "chunked"])
    def test_matches_arrow(self, large, piece):
        import pyarrow.compute as pc

        from pandas.lazy.backends.arrow.core import _char_lengths

        arr = pa.array(self.VALUES * 50, type=pa.large_string() if large else None)
        if piece == "sliced":
            arr = arr.slice(3, 300)
        elif piece == "chunked":
            arr = pa.chunked_array([arr.slice(0, 7), arr.slice(7)])
        got = _char_lengths(arr)
        assert got.equals(pc.utf8_length(arr))

    @pytest.mark.parametrize("dtype", ["str", "string[pyarrow]"])
    def test_query_matches_eager(self, dtype, mode):
        frame = pd.DataFrame({"s": pd.array(self.VALUES * 3, dtype=dtype)})
        result = frame.lazy().select(col("s").str.len().alias("n")).collect(**mode)
        expected = frame["s"].str.len().rename("n").to_frame()
        tm.assert_frame_equal(result, expected, check_dtype=False)
