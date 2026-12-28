"""Kernels of the coded group-by (pandas/_libs/lazy_groupby.pyx) against
NumPy / pandas: early-exit sort check, offset key codes, first rows of
ordered codes, int64 grouped sums, and the hash sets that grow with the
distinct values (ClickBench q10 / q16 / q28)."""

import numpy as np
import pyarrow as pa
import pytest

from pandas._libs import (
    lazy_groupby as lg,
    lazy_string as ls,
)

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col
from pandas.lazy.physical.groupby import (
    aggregate as G,
    coded as G_coded,
    gates as G_gates,
    keys as G_keys,
    reduce as G_reduce,
    top_groups as G_top,
)

INT_DTYPES = ["int64", "int32", "int16", "int8", "uint32", "uint16", "uint8"]


@pytest.mark.parametrize("dtype", INT_DTYPES)
def test_nondecreasing(dtype):
    rng = np.random.default_rng(0)
    a = np.sort(rng.integers(0, 100, 50)).astype(dtype)
    assert lg.nondecreasing(a)
    assert not lg.nondecreasing(a[::-1])
    assert not lg.nondecreasing(a[:1])  # one row: not "sorted" (as before)
    b = a.copy()
    b[-1] = 0
    assert lg.nondecreasing(b) == bool((b[1:] >= b[:-1]).all())
    assert G_keys._is_sorted(a[::2])  # strided


@pytest.mark.parametrize("dtype", INT_DTYPES)
def test_first_appearance_offset_codes(dtype):
    rng = np.random.default_rng(1)
    hi = min(np.iinfo(dtype).max, 1000)
    lo = max(np.iinfo(dtype).min, -1000)
    keys = rng.integers(lo, hi, 5000).astype(dtype)
    kmin = int(keys.min())
    codes, n, firsts = lg.first_appearance_offset_codes(
        keys, kmin, int(keys.max()) - kmin + 1
    )
    expected, uniques = pd.factorize(keys, sort=False)
    tm.assert_numpy_array_equal(codes, expected.astype(np.int64))
    assert n == len(uniques)
    _, first_rows = np.unique(expected, return_index=True)
    tm.assert_numpy_array_equal(firsts, first_rows.astype(np.int64))
    with pytest.raises(ValueError, match="outside"):
        lg.first_appearance_offset_codes(keys, kmin + 1, int(keys.max()) - kmin)


def test_key_codes_take_offset_path():
    rng = np.random.default_rng(2)
    keys = rng.integers(0, 200_000, 300_000).astype(np.int32)
    codes, n = G_keys._first_appearance_key_codes(keys, True)
    expected, uniques = pd.factorize(keys, sort=False)
    tm.assert_numpy_array_equal(codes, expected.astype(np.int64))
    assert n == len(uniques)


def test_first_rows_in_order():
    codes = np.array([0, -1, 1, 0, 2, 1, 3], dtype=np.int64)
    out = np.empty(4, dtype=np.int64)
    assert lg.first_rows_in_order(codes, out) == 4
    tm.assert_numpy_array_equal(out, np.array([0, 2, 4, 6]))
    # out of order: refused
    assert lg.first_rows_in_order(np.array([1, 0], dtype=np.int64), out[:2]) == -1
    # a group that never shows up: fewer found
    assert lg.first_rows_in_order(np.array([0, 0], dtype=np.int64), out[:2]) == 1


def test_first_rows_of_ordered_codes_falls_back():
    gid = np.array([1, 0, 1, -1, 2], dtype=np.int64)  # not in first order
    valid = gid >= 0
    reps = G_keys._first_rows_of_ordered_codes(gid, valid, False, 3)
    tm.assert_numpy_array_equal(reps, np.array([1, 0, 4]))


@pytest.mark.parametrize("dtype", [*INT_DTYPES, "bool"])
def test_grouped_int_sum(dtype):
    rng = np.random.default_rng(3)
    codes = rng.integers(0, 37, 10_000).astype(np.int64)
    if dtype == "bool":
        values = rng.integers(0, 2, 10_000).astype(bool)
        view = values.view(np.uint8)
    else:
        info = np.iinfo(dtype)
        values = rng.integers(info.min, info.max, 10_000, endpoint=True).astype(dtype)
        view = values
    out = np.zeros(37, dtype=np.int64)
    lg.grouped_int_sum(codes, view, 100, 9_000, out)
    expected = np.zeros(37, dtype=np.int64)
    np.add.at(expected, codes[100:9_000], values[100:9_000].astype(np.int64))
    tm.assert_numpy_array_equal(out, expected)
    counts = np.zeros(37, dtype=np.int64)
    lg.grouped_row_count(codes, 0, 10_000, counts)
    tm.assert_numpy_array_equal(counts, np.bincount(codes, minlength=37))


def test_grouped_float_sum():
    rng = np.random.default_rng(4)
    codes = rng.integers(0, 40, 10_000)
    values = rng.normal(size=10_000) * 10.0 ** rng.integers(-9, 9, 10_000)
    values[:3] = [np.nan, np.inf, -0.0]
    out = np.zeros(41)
    lg.grouped_float_sum(codes, values, 0, 10_000, out, np.zeros(len(out)))
    # (the same bits as eager's, which also makes up for rounding)
    expected = pd.Series(values).groupby(codes).sum(skipna=False).to_numpy()
    tm.assert_numpy_array_equal(out, np.append(expected, 0.0))
    with pytest.raises(ValueError, match="outside"):
        lg.grouped_float_sum(
            np.array([0, -1]), np.ones(2), 0, 2, out, np.zeros(len(out))
        )
    with pytest.raises(ValueError, match="fit"):
        lg.grouped_float_sum(
            np.array([0, 1]), np.ones(2), 0, 3, out, np.zeros(len(out))
        )


def test_grouped_int_sum_refuses_bad_codes():
    out = np.zeros(2, dtype=np.int64)
    with pytest.raises(ValueError, match="outside"):
        lg.grouped_int_sum(np.array([0, 2]), np.array([1, 1]), 0, 2, out)
    with pytest.raises(ValueError, match="outside"):
        lg.grouped_row_count(np.array([-1]), 0, 1, out)


@pytest.mark.parametrize("n_distinct", [3, 5_000, 200_000])
def test_parallel_factorize_tables_grow(n_distinct):
    # far more distinct keys than the first table holds: it grows
    rng = np.random.default_rng(4)
    pool = rng.integers(-(2**62), 2**62, n_distinct)
    keys = pool[rng.integers(0, n_distinct, 400_000)]
    with pd.option_context("compute.lazy.threads", 4):
        codes, n = G_keys._parallel_factorize(keys)
    expected, uniques = pd.factorize(keys, sort=False)
    tm.assert_numpy_array_equal(codes, expected.astype(np.int64))
    assert n == len(uniques)


@pytest.mark.parametrize("bits", [1, 6])
@pytest.mark.parametrize("n_distinct", [10, 50_000])
def test_pairs_nunique_sets_grow(n_distinct, bits, monkeypatch):
    # (one bucket bit: two buckets of many pairs, whose sets grow)
    monkeypatch.setattr(G_reduce, "_PAIR_BUCKET_BITS", bits)
    rng = np.random.default_rng(5)
    gid = rng.integers(0, 50, 300_000).astype(np.int64)
    vals = rng.integers(-(2**62), 2**62, n_distinct)[
        rng.integers(0, n_distinct, 300_000)
    ]
    keep = rng.random(300_000) < 0.8
    total = G_reduce._bucketed_pairs_nunique(gid, vals, keep.view(np.uint8), 50, 3)
    expected = (
        pd.DataFrame({"g": gid[keep], "v": vals[keep]})
        .groupby("g")["v"]
        .nunique()
        .reindex(range(50), fill_value=0)
        .to_numpy()
    )
    tm.assert_numpy_array_equal(total, expected.astype(np.int64))


@pytest.mark.parametrize("threads", [1, 4])
def test_group_by_through_new_paths_matches_eager(threads):
    # int32 key over a wide range (offset codes), int16 sums in int64,
    # mean, count, and a distinct count of wide ids
    rng = np.random.default_rng(6)
    n = 600_000
    df = pd.DataFrame(
        {
            "k": rng.integers(0, 100_000, n).astype(np.int32),
            "a": rng.integers(-30_000, 30_000, n).astype(np.int16),
            "b": rng.integers(0, 2, n).astype(bool),
            "u": rng.integers(-(2**62), 2**62, 5_000)[rng.integers(0, 5_000, n)],
        }
    )
    with pd.option_context("compute.lazy.threads", threads):
        got = (
            df.lazy()
            .group_by("k")
            .agg(
                col("a").sum().alias("s"),
                col("a").mean().alias("m"),
                col("b").sum().alias("t"),
                col("a").count().alias("c"),
                col("u").n_unique().alias("d"),
            )
            .collect(use_physical_planner=True)
        )
    g = df.groupby("k", sort=False)
    expected = pd.DataFrame(
        {
            "k": g.size().index.to_numpy(),
            "s": g["a"].sum().to_numpy(),
            "m": g["a"].mean().to_numpy(),
            "t": g["b"].sum().to_numpy(),
            "c": g["a"].count().to_numpy(),
            "d": g["u"].nunique().to_numpy(),
        }
    )
    tm.assert_frame_equal(
        got.reset_index(drop=True), expected, check_dtype=False, check_exact=False
    )


def test_filtered_group_by_on_sorted_key_matches_eager():
    # a dense deferred filter before a group-by on a sorted key (q28)
    rng = np.random.default_rng(7)
    n = 600_000
    df = pd.DataFrame(
        {
            "k": np.sort(rng.integers(0, 3_000, n)),
            "s": pd.array(
                rng.choice(["", "ab", "ééé", "xyz"], n), dtype="string[pyarrow]"
            ),
        }
    )
    with pd.option_context("compute.lazy.threads", 4):
        got = (
            df.lazy()
            .filter(col("s") != "")
            .group_by("k")
            .agg(col("s").str.len().mean().alias("l"), col("k").count().alias("c"))
            .collect(use_physical_planner=True)
        )
    kept = df[df["s"] != ""]
    g = kept.groupby("k", sort=False)
    expected = pd.DataFrame(
        {
            "k": g.size().index.to_numpy(),
            "l": g["s"].apply(lambda x: x.str.len().mean()).to_numpy(),
            "c": g.size().to_numpy(),
        }
    )
    tm.assert_frame_equal(got.reset_index(drop=True), expected, check_dtype=False)


def test_hash_string_col_rows_matches_whole_column():
    import pyarrow as pa

    words = ["", "a", "hello", "a much longer string than eight bytes", "é"]
    arr = pa.array([words[i % 5] for i in range(50)], pa.large_string())
    offsets = np.frombuffer(arr.buffers()[1], np.int64)[: len(arr) + 1].copy()
    data = np.frombuffer(arr.buffers()[2], np.uint8)
    acc = np.empty(50, np.uint64)
    acc2 = np.empty(50, np.uint64)
    lg.hash_string_col(offsets, data, acc, acc2, True, 0, 50)
    rows = np.array([3, 7, 8, 49], dtype=np.int64)
    got = np.empty(4, np.uint64)
    got2 = np.empty(4, np.uint64)
    lg.hash_string_col_rows(offsets, data, rows, got, got2, True, 0, 4)
    tm.assert_numpy_array_equal(got, acc[rows])
    tm.assert_numpy_array_equal(got2, acc2[rows])
    with pytest.raises(IndexError):
        lg.hash_string_col_rows(offsets, data, np.array([50]), got, got2, True, 0, 1)


def _text_frame(n, seed, storage="pyarrow"):
    rng = np.random.default_rng(seed)
    urls = np.array(
        [f"https://example.com/page/{i}/" + "x" * (i % 40) for i in range(5_000)]
    )
    return pd.DataFrame(
        {
            "c": rng.integers(0, 10, n),
            "u": pd.array(urls[rng.integers(0, 5_000, n)], dtype=f"string[{storage}]"),
            "t": rng.integers(0, 4, n).astype(np.int16),
            "v": rng.integers(0, 100, n),
        }
    )


@pytest.mark.parametrize("keys", [["u"], ["t", "u"], ["u", "t"]])
def test_sparse_filter_before_text_group_by_matches_eager(keys):
    # a filter keeping ~20% of the rows, then a group-by on a text key:
    # the kept strings are hashed in place (q37 / q38)
    df = _text_frame(600_000, 8)
    with pd.option_context("compute.lazy.threads", 4):
        got = (
            df.lazy()
            .filter((col("c") < 2) & (col("u") != ""))
            .group_by(*keys)
            .agg(col("v").sum().alias("s"), col("v").count().alias("n"))
            .collect(use_physical_planner=True)
        )
    kept = df[(df["c"] < 2) & (df["u"] != "")]
    expected = (
        kept.groupby(keys, sort=False)
        .agg(s=("v", "sum"), n=("v", "count"))
        .reset_index()
    )
    tm.assert_frame_equal(got.reset_index(drop=True), expected, check_dtype=False)


@pytest.mark.parametrize("arrow_value", [False, True])
def test_sparse_filter_text_key_every_value_kind_matches_eager(arrow_value):
    # the kept rows' ids number those rows only and NumPy values are
    # gathered to them; text values (Arrow) take ids for every row
    df = _text_frame(600_000, 12)
    rng = np.random.default_rng(12)
    df["f"] = rng.random(len(df))
    df.loc[::7, "f"] = np.nan
    if arrow_value:
        df["a"] = pd.array(rng.integers(0, 9, len(df)), dtype="int64[pyarrow]")
        words = np.array(["ant", "bee", "cat", "dog"])
        df["w"] = pd.array(words[rng.integers(0, 4, len(df))], dtype="str")
    aggs = [
        col("v").sum().alias("s"),
        col("f").mean().alias("m"),
        col("f").max().alias("hi"),
        col("v").first().alias("first"),
        col("v").last().alias("last"),
        col("t").n_unique().alias("nu"),
        col("f").count().alias("n"),
    ]
    named = {
        "s": ("v", "sum"),
        "m": ("f", "mean"),
        "hi": ("f", "max"),
        "first": ("v", "first"),
        "last": ("v", "last"),
        "nu": ("t", "nunique"),
        "n": ("f", "count"),
    }
    if arrow_value:
        aggs += [col("a").sum().alias("as"), col("w").min().alias("w")]
        named["as"] = ("a", "sum")
        named["w"] = ("w", "min")
    with pd.option_context("compute.lazy.threads", 4):
        got = (
            df.lazy()
            .filter((col("c") < 3) & (col("u") != ""))
            .group_by("u")
            .agg(*aggs)
            .collect(use_physical_planner=True)
        )
    kept = df[(df["c"] < 3) & (df["u"] != "")]
    expected = kept.groupby("u", sort=False).agg(**named).reset_index()
    tm.assert_frame_equal(got.reset_index(drop=True), expected, check_dtype=False)


def test_sparse_filter_text_key_with_missing_value_matches_eager():
    df = _text_frame(600_000, 9)
    df.loc[5, "u"] = pd.NA
    with pd.option_context("compute.lazy.threads", 4):
        got = (
            df.lazy()
            .filter(col("c") < 2)
            .group_by("u")
            .agg(col("v").count().alias("n"))
            .collect(use_physical_planner=True)
        )
    expected = (
        df[df["c"] < 2].groupby("u", sort=False).agg(n=("v", "count")).reset_index()
    )
    tm.assert_frame_equal(got.reset_index(drop=True), expected, check_dtype=False)


def test_sparse_selection_only_for_plain_columns_and_text_keys(monkeypatch):
    # the kept strings are hashed in place only for a text key reached
    # through plain columns; a computed column keeps the gathering path
    seen = []
    real = G_keys._selected_text_key_codes

    def spy(keys, selection, ordered):
        found = real(keys, selection, ordered)
        seen.append(found is not None)
        return found

    monkeypatch.setattr(G_coded, "_selected_text_key_codes", spy)
    df = _text_frame(600_000, 10)
    lf = df.lazy().filter(col("c") < 2)
    cases = {
        "text key": (lf.group_by("u").agg(col("v").sum().alias("s")), [True]),
        "int key": (lf.group_by("t").agg(col("v").sum().alias("s")), []),
        "computed": (
            lf.with_columns((col("v") * 2).alias("w"))
            .group_by("u")
            .agg(col("w").sum().alias("s")),
            [],
        ),
    }
    with pd.option_context("compute.lazy.threads", 4):
        for name, (query, want) in cases.items():
            seen.clear()
            query.collect(use_physical_planner=True)
            assert seen == want, name


@pytest.mark.parametrize("words", ["short", "long"])
@pytest.mark.parametrize("cut", [1, 3])  # ~2% or ~30% of the rows kept
def test_sparse_filter_short_text_or_few_rows_gathers(monkeypatch, words, cut):
    # short text, or few rows kept: the coded group-by declines the mask
    # and the kept rows are gathered (q12's SearchPhrase, q39's 2%)
    seen = []
    real = G_keys._selected_text_key_codes

    def spy(keys, selection, ordered):
        found = real(keys, selection, ordered)
        seen.append(found is not None)
        return found

    monkeypatch.setattr(G_coded, "_selected_text_key_codes", spy)
    rng = np.random.default_rng(11)
    n = 600_000
    vocab = (
        np.array(["", "ab", "cd", "efg"])
        if words == "short"
        else np.array([f"https://example.com/{i}/" + "y" * 30 for i in range(400)])
    )
    df = pd.DataFrame(
        {
            "c": rng.integers(0, 100, n),
            "s": pd.array(
                vocab[rng.integers(0, len(vocab), n)], dtype="string[pyarrow]"
            ),
            "v": rng.integers(0, 9, n),
        }
    )
    pred = col("c") < (2 if cut == 1 else 30)
    with pd.option_context("compute.lazy.threads", 4):
        got = (
            df.lazy()
            .filter(pred)
            .group_by("s")
            .agg(col("v").sum().alias("t"))
            .collect(use_physical_planner=True)
        )
    kept = df[df["c"] < (2 if cut == 1 else 30)]
    expected = kept.groupby("s", sort=False).agg(t=("v", "sum")).reset_index()
    tm.assert_frame_equal(got.reset_index(drop=True), expected, check_dtype=False)
    assert seen in ([], [False], [True])
    assert (seen == [True]) == (words == "long" and cut == 3)


@pytest.mark.parametrize(
    "dtype", ["str", "string[pyarrow]", pd.ArrowDtype(pa.string())]
)
@pytest.mark.parametrize("filtered", [False, True])
@pytest.mark.parametrize(
    "aggs",
    [
        ("count", "min", "max"),
        ("len_mean", "len_count", "count"),
        ("sum", "mean", "count"),
        ("first", "last"),
    ],
)
def test_all_arrow_text_key_group_by_on_codes(monkeypatch, dtype, filtered, aggs):
    # an all-Arrow group-by on a text key goes through the coded group-by
    # (ClickBench q29 as captured: acero's hash group-by took 240 ms), with
    # the same answer as the default evaluator
    monkeypatch.setattr(G_gates, "PARALLEL_GROUPBY_MIN_ROWS", 0)
    coded = []
    original = G._coded_grouped_arrays

    def spy(*args, **kwargs):
        found = original(*args, **kwargs)
        coded.append(found is not None)
        return found

    monkeypatch.setattr(G, "_coded_grouped_arrays", spy)
    rng = np.random.default_rng(3)
    n = 400
    text = pd.array(
        [None if i % 37 == 0 else f"u{i % 23}/{i}" for i in range(n)], dtype=dtype
    )
    df = pd.DataFrame(
        {
            "k": pd.array(
                [None if i % 41 == 0 else f"h{i % 17}" for i in range(n)], dtype=dtype
            ),
            "t": text,
            "v": pd.array(rng.integers(0, 9, n), dtype="int64[pyarrow]"),
        }
    )
    exprs = {
        "count": col("t").count(),
        "min": col("t").min(),
        "max": col("t").max(),
        "len_mean": col("t").str.len().mean(),
        "len_count": col("t").str.len().count(),
        "sum": col("v").sum(),
        "mean": col("v").mean(),
        "first": col("v").first(),
        "last": col("v").last(),
    }
    q = df.lazy()
    if filtered:
        q = q.filter(col("v") > 2)
    q = q.group_by("k").agg(*(exprs[a].alias(a) for a in aggs))
    got = q.collect(use_physical_planner=True)
    if "count" in aggs[:1] or "len_mean" in aggs:
        # q29's shapes; others (an Arrow number's sum, first, last) may be
        # declined, and acero answers
        assert coded == [True]
    tm.assert_frame_equal(got, q.collect(use_physical_planner=False))


@pytest.mark.parametrize(
    "dtype",
    [
        "int8[pyarrow]",
        "int32[pyarrow]",
        "int64[pyarrow]",
        "uint64[pyarrow]",
        "float[pyarrow]",
        "double[pyarrow]",
    ],
)
@pytest.mark.parametrize("with_missing", [False, True])
@pytest.mark.parametrize("beside", [False, True])
def test_sum_of_arrow_numbers_beside_numpy(dtype, with_missing, beside):
    # the grouped sum of an Arrow number column with a NumPy key (or a NumPy
    # column aggregated beside it) went to eager pandas as a fallback, so
    # strict mode raised (ClickBench q28 / q29 on distributed workers)
    n = 300
    values = [
        None if with_missing and (i % 5 == 0 or i % 7 == 6) else i % 11
        for i in range(n)
    ]
    df = pd.DataFrame(
        {
            "k": np.arange(n) % 7,
            "v": pd.array(values, dtype=dtype),
            "w": np.arange(n) * 0.5,
        }
    )
    aggs = [col("v").sum().alias("s"), col("v").mean().alias("m")]
    if beside:
        aggs.append(col("w").min().alias("w"))
    q = df.lazy().group_by("k").agg(*aggs)
    got = q.collect(use_physical_planner=True, strict=True)
    tm.assert_frame_equal(got, q.collect(use_physical_planner=False))


@pytest.mark.parametrize("n_parts", [1, 3, 4])
def test_values_nunique_raw_part_counts_every_value_once(n_parts):
    rng = np.random.default_rng(5)
    lowest = np.iinfo(np.int64).min
    vals = rng.integers(-(2**62), 2**62, 50_000)
    vals[rng.integers(0, len(vals), 2000)] = vals[:2000]  # repeats
    vals[[3, 17]] = lowest  # the table's free mark, counted aside
    keep = (rng.random(len(vals)) < 0.7).astype(np.uint8)
    keep[3] = 1
    got = sum(
        lg.values_nunique_raw_part(vals, None, p, n_parts) for p in range(n_parts)
    )
    assert got == len(np.unique(vals))
    got = sum(
        lg.values_nunique_raw_part(vals, keep, p, n_parts) for p in range(n_parts)
    )
    assert got == len(np.unique(vals[keep.astype(bool)]))
    with pytest.raises(ValueError, match="part outside"):
        lg.values_nunique_raw_part(vals, None, n_parts, n_parts)


@pytest.mark.parametrize("n_parts", [1, 4])
def test_hash_pairs_distinct_part_counts_every_pair_once(n_parts):
    rng = np.random.default_rng(6)
    acc = rng.integers(0, 2**63, 20_000, dtype=np.uint64) * np.uint64(2)
    acc2 = rng.integers(0, 2**63, 20_000, dtype=np.uint64)
    acc[:500], acc2[:500] = acc[500:1000], acc2[500:1000]  # repeated pairs
    acc2[1000:1100] = acc2[1100:1200]  # same second word, other first
    acc[2000:2003] = 0  # stored as 1 (free mark)
    got = sum(
        lg.hash_pairs_distinct_part(acc, acc2, p, n_parts) for p in range(n_parts)
    )
    assert got == len(set(zip(acc.tolist(), acc2.tolist(), strict=True)))


def test_text_distinct_count_from_row_hashes(monkeypatch):
    monkeypatch.setattr(G_gates, "PARALLEL_FACTORIZE_MIN_ROWS", 10)
    rng = np.random.default_rng(7)
    words = np.array(["", "a", "ab", "é", "日本語", "x" * 40, "b"])
    text = pa.array(rng.choice(words, 5000).tolist(), type=pa.large_string())
    assert G_keys.hashed_text_distinct_count(text) == len(set(text.to_pylist()))
    chunked = pa.chunked_array([text[:2000], text[2000:]])
    assert G_keys.hashed_text_distinct_count(chunked) == len(set(text.to_pylist()))
    # a missing value is left to the other paths
    with_null = pa.array(["a", None] * 10, type=pa.large_string())
    assert G_keys.hashed_text_distinct_count(with_null) is None


@pytest.mark.parametrize("largest", [True, False])
def test_top_k_positions(largest):
    rng = np.random.default_rng(11)
    for _ in range(300):
        n = int(rng.integers(1, 80))
        values = rng.integers(-3, 4, n).astype(np.int64)
        firsts = rng.permutation(1000)[:n].astype(np.int64)
        k = int(rng.integers(0, n + 1))
        got = lg.top_k_positions(values, firsts, k, largest)
        # by value, ties by first row
        order = np.lexsort((firsts, -values if largest else values))
        assert sorted(got.tolist()) == sorted(order[:k].tolist())
    with pytest.raises(ValueError, match="do not fit"):
        lg.top_k_positions(np.arange(3, dtype=np.int64), np.arange(3), 4, True)
    with pytest.raises(ValueError, match="do not fit"):
        lg.top_k_positions(np.arange(3, dtype=np.int64), np.arange(2), 1, True)


@pytest.mark.parametrize("wide", [True, False])
def test_top_groups_of_unnumbered_groups(monkeypatch, wide):
    # a top-k or limit right above the group-by: groups as the hash buckets
    # number them, ties broken by first row, as the reference evaluator
    monkeypatch.setattr(G_gates, "PARALLEL_FACTORIZE_MIN_ROWS", 0)
    monkeypatch.setattr(G_gates, "PARALLEL_GROUPBY_MIN_ROWS", 0)
    rng = np.random.default_rng(13)
    n = 4_000
    keys = rng.integers(0, 600, n)
    frame = pd.DataFrame(
        {
            # a wide int range: hashed, not addressed directly
            "a": keys * (10**12 if wide else 1),
            "b": pd.array([f"text {v % 7}" * 3 for v in keys], dtype="str"),
            "x": rng.integers(0, 9, n),
            "y": np.where(rng.random(n) < 0.2, np.nan, rng.random(n)),
        }
    )
    unnumbered = []
    real = G_coded.top_group_rows
    monkeypatch.setattr(
        G_coded,
        "top_group_rows",
        lambda *a: unnumbered.append(1) or real(*a),
    )
    kept_first = []
    real_first = G_coded._top_groups_first
    monkeypatch.setattr(
        G_coded,
        "_top_groups_first",
        lambda *a: kept_first.append(r := real_first(*a)) or r,
    )
    lf = frame.lazy()
    queries = {
        "desc": lambda g: g.sort("n", descending=True).head(25),
        "asc": lambda g: g.sort("n").head(25),
        "limit": lambda g: g.head(30),
        "all": lambda g: g.sort("n", descending=True).head(10_000),
    }
    for by in (["a"], ["a", "b"]):
        grouped = lf.group_by(*by).agg(
            col("x").count().alias("n"),
            col("x").sum().alias("s"),
            # (the other aggregates over the kept groups' rows only)
            col("y").mean().alias("m"),
            col("y").count().alias("c"),
            col("x").max().alias("hi"),
        )
        for name, shape in queries.items():
            query = shape(grouped)
            with pd.option_context("compute.lazy.threads", 4):
                got = query.collect()
            expected = query.collect(use_physical_planner=False)
            tm.assert_frame_equal(got, expected, check_dtype=False, obj=name)
    assert unnumbered
    assert any(r is not None for r in kept_first)


@pytest.mark.parametrize("storage", ["numpy", "arrow"])
@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("parallel", [False, True])
def test_top_groups_with_ties_by_key(monkeypatch, storage, missing, parallel):
    # ties of a top-k go by the group keys: only groups that can be in the
    # result are built, whatever the types of the keys
    monkeypatch.setattr(G_top, "_KEYS_A_THREAD", 8)
    if parallel:
        monkeypatch.setattr(G_gates, "PARALLEL_FACTORIZE_MIN_ROWS", 0)
        monkeypatch.setattr(G_gates, "PARALLEL_GROUPBY_MIN_ROWS", 0)
    rng = np.random.default_rng(17)
    n = 3_000
    keys = rng.integers(0, 900, n)
    texts = np.array(["", "a", "ab", "b\0", "b", "\u00e9", "\U0001f600", "zz" * 9])
    frame = pd.DataFrame(
        {
            "i": (keys % 11 - 5) * 10**12,
            "s": pd.array(texts[keys % 8], dtype="str"),
            "t": pd.array([f"{v:03d}" for v in keys], dtype="str"),
            "d": pd.Timestamp("2020-01-01") + pd.to_timedelta(keys % 13, unit="D"),
            "f": keys % 5 - 2.5,
            "one": 7,
            "x": rng.integers(0, 3, n),
            "y": rng.integers(-2, 3, n) / 4,
        }
    )
    if missing:
        frame.loc[keys % 10 == 0, "s"] = None
        frame.loc[keys % 7 == 0, ["d", "f"]] = None
    if storage == "arrow":
        frame = frame.convert_dtypes(dtype_backend="pyarrow")
    kept = []
    real = G_coded.top_group_rows

    def counted(values, reps, *rest):
        rows = real(values, reps, *rest)
        kept.append((len(rows), len(reps)))
        return rows

    monkeypatch.setattr(G_coded, "top_group_rows", counted)
    lf = frame.lazy()
    for by in (["t"], ["i", "s"], ["one", "t", "i"], ["d", "s"], ["f", "t"]):
        grouped = lf.group_by(*by).agg(
            col("x").count().alias("n"),
            col("x").sum().alias("total"),
            col("y").sum().alias("sum"),
        )
        for value in ("n", "sum"):
            for descending in (True, False):
                order = [descending] + [False] * len(by)
                for k in (1, 10, 5_000):
                    top = grouped.sort(value, *by, descending=order).head(k)
                    # through steps that pick and rename
                    renamed = (
                        grouped.select(
                            *(col(b).alias(b + "2") for b in reversed(by)),
                            col(value).alias("v"),
                        )
                        .sort("v", *(b + "2" for b in by), descending=order)
                        .head(k)
                    )
                    for query in (top, renamed):
                        with pd.option_context("compute.lazy.threads", 4):
                            got = query.collect()
                        expected = query.collect(use_physical_planner=False)
                        tm.assert_frame_equal(got, expected, check_dtype=False)
    # (Acero groups a small Arrow table)
    if parallel or storage == "numpy":
        assert any(rows == 10 < groups for rows, groups in kept)


@pytest.mark.parametrize("n", [0, 1, 5, 500])
def test_first_texts(n):
    rng = np.random.default_rng(n)
    words = [b"", b"a", b"a\0", b"ab", b"b", b"\xc3\xa9", b"long" * 5]
    held = [words[i] for i in rng.integers(0, len(words), 50)]
    offsets = np.cumsum([0, *map(len, held)], dtype=np.int64)
    data = np.frombuffer(b"".join(held), dtype=np.uint8)
    rows = rng.integers(-1, 50, n)
    texts = [held[r] if r >= 0 else b"" for r in rows]
    for k in (0, 1, 3, n, n + 2):
        got = ls.first_texts(offsets, data, rows, k)
        assert len(set(got.tolist())) == min(k, n)
        assert sorted(texts[i] for i in got) == sorted(texts)[:k]
    side = np.empty(n, dtype=np.int8)
    ls.compare_texts(offsets, data, rows, 7, side)
    assert side.tolist() == [(t > held[7]) - (t < held[7]) for t in texts]
    with pytest.raises(ValueError, match="do not fit"):
        ls.first_texts(offsets, data, np.array([50]), 1)
    with pytest.raises(ValueError, match="do not fit"):
        ls.compare_texts(offsets, data, rows, 50, side)


@pytest.mark.parametrize("n_keys", [1, 700, 5_000, 300_000])
def test_bucket_factorize_tables_grow(n_keys):
    # the group table and the first rows / sizes grow with the groups:
    # few, a growth or two, and more groups than the first table holds
    rng = np.random.default_rng(n_keys)
    n = 400_000
    keys = rng.integers(0, n_keys, n).astype(np.uint64)
    h1 = keys * np.uint64(0x9E3779B97F4A7C15)
    h2 = keys ^ np.uint64(0x5555)
    perm = rng.permutation(n).astype(np.int64)
    lo, hi = 1_000, n - 1_000
    codes = np.full(n, -1, dtype=np.int64)
    records = np.column_stack([h1[perm], h2[perm], perm.view(np.uint64)])
    ng, reps, sizes = lg.bucket_factorize(np.ascontiguousarray(records), lo, hi, codes)
    rows = perm[lo:hi]
    got = codes[lo:hi]
    expected, uniques = pd.factorize(keys[rows])
    assert ng == len(uniques)
    # local codes number the groups in order of first appearance in the
    # bucket, as factorize does
    tm.assert_numpy_array_equal(got, expected.astype(np.int64))
    tm.assert_numpy_array_equal(keys[reps], uniques)
    tm.assert_numpy_array_equal(sizes, np.bincount(got, minlength=ng))
    assert (codes[:lo] == -1).all() and (codes[hi:] == -1).all()


def _nullable_frame(n=3_000, seed=21):
    rng = np.random.default_rng(seed)
    missing = rng.random(n) < 0.1
    ints = rng.integers(-500, 500, n)
    floats = rng.normal(size=n)
    return pd.DataFrame(
        {
            "k": rng.integers(0, 40, n),
            "ka": pd.array(rng.integers(0, 40, n), dtype="int64[pyarrow]"),
            "m": pd.array(ints, dtype="Int64").copy(),
            "ai": pd.array(np.where(missing, None, ints), dtype="int64[pyarrow]"),
            "af": pd.array(np.where(missing, None, floats), dtype="double[pyarrow]"),
            "full": pd.array(ints, dtype="int64[pyarrow]"),
            "a32": pd.array(floats.astype(np.float32), dtype="float[pyarrow]"),
            "at": pd.array(
                np.where(missing, None, rng.choice(["x", "yy", "zzz"], n)),
                dtype="string[pyarrow]",
            ),
        }
    ).assign(m=lambda d: d["m"].mask(missing))


NULLABLE_AGGREGATES = {
    "min": lambda c: c.min(),
    "max": lambda c: c.max(),
    "first": lambda c: c.first(),
    "last": lambda c: c.last(),
    "n_unique": lambda c: c.n_unique(),
    "std": lambda c: c.std(),
    "std0": lambda c: c.std(ddof=0),
    "var2": lambda c: c.var(ddof=2),
    "median": lambda c: c.median(),
    "quantile": lambda c: c.quantile(0.3),
}


@pytest.mark.parametrize("agg", list(NULLABLE_AGGREGATES))
@pytest.mark.parametrize("value", ["m", "ai", "af", "full", "a32", "at"])
@pytest.mark.parametrize("key", ["k", "ka"])
@pytest.mark.parametrize("filtered", [False, True])
def test_aggregates_of_nullable_and_arrow_columns(agg, value, key, filtered):
    # min / max / first / last / statistics of a masked or Arrow column
    # (and a std's ddof) were the whole group-by handed to eager pandas
    from pandas.lazy.backends.convert import conversion_ledger

    if value == "at" and agg not in ("min", "max", "first", "last", "n_unique"):
        pytest.skip("no statistic of text")
    df = _nullable_frame()
    query = df.lazy()
    if filtered:
        query = query.filter(col("k") % 3 != 0)
    query = query.group_by(key).agg(NULLABLE_AGGREGATES[agg](col(value)).alias("r"))
    with conversion_ledger() as ledger:
        got = query.collect()
    expected = query.collect(use_physical_planner=False)
    tm.assert_frame_equal(got, expected, check_exact=False, rtol=1e-12)
    if not (value == "a32" and agg not in ("min", "max", "first", "last")):
        assert ledger.fallbacks == []


@pytest.mark.parametrize(
    "values",
    [
        # integers past 2**53 beside a missing value
        pd.array([2**60 + 1, None, 3, 2**60 + 3, 5, None], dtype="int64[pyarrow]"),
        # NaN beside a missing value
        pd.array([1.5, None, np.nan, 2.5, 0.0, 1.0], dtype="double[pyarrow]"),
        # every value missing
        pd.array([None] * 6, dtype="int64[pyarrow]"),
    ],
    ids=["big", "nan", "none"],
)
@pytest.mark.parametrize("agg", ["min", "max", "first", "last", "median", "std"])
def test_aggregates_of_arrow_columns_numpy_cannot_hold(values, agg):
    # values float64 cannot hold exactly: another path, same values
    df = pd.DataFrame({"k": [1, 2, 1, 2, 1, 2], "v": values})
    query = df.lazy().group_by("k").agg(NULLABLE_AGGREGATES[agg](col("v")).alias("r"))
    tm.assert_frame_equal(query.collect(), query.collect(use_physical_planner=False))


def test_two_ddofs_of_one_column():
    df = _nullable_frame(n=200)
    query = (
        df.lazy()
        .group_by("k")
        .agg(
            col("af").std().alias("s1"),
            col("af").std(ddof=0).alias("s0"),
            col("m").var(ddof=0).alias("v0"),
        )
    )
    tm.assert_frame_equal(
        query.collect(),
        query.collect(use_physical_planner=False),
        check_exact=False,
        rtol=1e-12,
    )


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
@pytest.mark.parametrize("keys", [["t"], ["t", "f"]])
def test_time_of_day_keys_on_all_threads(monkeypatch, unit, keys):
    monkeypatch.setattr(G_gates, "PARALLEL_GROUPBY_MIN_ROWS", 100)
    small = unit in ("s", "ms")
    whole = pa.array(np.arange(3000) % 700, pa.int32() if small else pa.int64())
    times = whole.cast(pa.time32(unit) if small else pa.time64(unit))
    df = pd.DataFrame(
        {
            "t": pd.array(times, dtype=pd.ArrowDtype(times.type)),
            "f": pd.array(np.arange(3000) % 4 / 2, dtype="double[pyarrow]"),
            "v": pd.array(np.arange(3000), dtype="int64[pyarrow]"),
        }
    )
    query = df.lazy().group_by(*keys).agg(col("v").sum().alias("s"))
    expected = df.groupby(keys, sort=False)["v"].sum().reset_index(name="s")
    tm.assert_frame_equal(query.collect(), expected)


@pytest.mark.parametrize("keys", [[], ["a"], ["a", "b"], ["b"]])
def test_distinct_values_of_a_column_without_a_type(keys):
    # Arrow's grouped count_distinct counts the missing value of such a column
    df = pd.DataFrame(
        {
            "a": [1, 1, 2, 2],
            "b": pd.array(["x", "x", "y", "z"], dtype="string[pyarrow]"),
            "v": pd.array(pa.nulls(4), dtype=pd.ArrowDtype(pa.null())),
        }
    )
    aggs = [col("v").n_unique().alias("n"), col("v").count().alias("c")]
    frame = df.lazy()
    query = frame.group_by(*keys).agg(*aggs) if keys else frame.agg(*aggs)
    result = query.collect()
    assert len(result) == (len(df[keys].drop_duplicates()) if keys else 1)
    assert (result["n"] == 0).all()
    assert (result["c"] == 0).all()


def test_a_count_of_nan_beside_missing_values(monkeypatch):
    # NaN in an Arrow column is a missing value, also where others are null
    monkeypatch.setattr(G_gates, "PARALLEL_GROUPBY_MIN_ROWS", 0)
    values = pa.array([1.0, np.nan, None, 2.0, np.nan, 3.0], from_pandas=False)
    frame = pd.DataFrame(
        {
            "t": pd.array(["a", "a", "a", "b", "b", "b"], dtype="string[pyarrow]"),
        }
    )
    frame["x"] = pd.arrays.ArrowExtensionArray(values)
    query = frame.lazy().group_by("t").agg(col("x").count().alias("n"))
    assert query.collect()["n"].tolist() == [1, 2]


def test_group_by_above_a_join_through_picked_columns():
    # only the keys and values are gathered from the joined rows, also where a
    # projection of plain columns is in between
    rng = np.random.default_rng(5)
    n = 4_000
    left = pd.DataFrame({"k": rng.integers(0, 300, n), "v": rng.integers(0, 50, n)})
    right = pd.DataFrame({"r": np.arange(300), "x": 1.5})
    right["name"] = pd.array([f"n{i % 17}" for i in range(300)], dtype="str")
    joined = left.lazy().join(right.lazy(), left_on="k", right_on="r")
    count = col("v").n_unique().alias("n")
    for rows, fused in (
        (joined, True),
        (joined.select("name", "v"), True),
        (joined.select("name", (col("v") + col("x")).alias("v")), False),
    ):
        query = rows.group_by("name").agg(count).sort("name")
        assert ("PhysicalFusedJoinAgg" in query.explain(physical=True)) == fused
        tm.assert_frame_equal(
            query.collect(),
            query.collect(use_physical_planner=False),
            check_dtype=False,
        )


@pytest.mark.parametrize("n", [6, 60_000])
@pytest.mark.parametrize("groups", [3, 6])
def test_whole_numbers_beside_floats_add_up_exactly(n, groups, monkeypatch):
    # (their total was rounded to a float from 2**53 on)
    monkeypatch.setattr(G_gates, "PARALLEL_GROUPBY_MIN_ROWS", 1_000)
    rows = np.arange(n)
    df = pd.DataFrame({"g": rows % groups, "i": 2**56 // n + rows, "x": 0.5})
    for by in ("g", [col("g"), (col("g") + 1).alias("h")]):
        by = [by] if isinstance(by, str) else by
        found = (
            df.lazy()
            .group_by(*by)
            .agg(col("i").sum().alias("i"), col("x").sum().alias("x"))
        )
        expected = [sum(df["i"][df["g"] == g].tolist()) for g in range(groups)]
        assert found.collect().sort_values("g")["i"].tolist() == expected
