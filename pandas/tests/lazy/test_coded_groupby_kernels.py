"""Kernels of the coded group-by (pandas/_libs/lazy_groupby.pyx) against
NumPy / pandas: early-exit sort check, offset key codes, first rows of
ordered codes, int64 grouped sums, and the hash sets that grow with the
distinct values (ClickBench q10 / q16 / q28)."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas._libs import lazy_groupby as lg
from pandas.lazy import col
from pandas.lazy.physical import groupby as G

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
    assert G._is_sorted(a[::2])  # strided


@pytest.mark.parametrize("dtype", INT_DTYPES)
def test_first_appearance_offset_codes(dtype):
    rng = np.random.default_rng(1)
    hi = min(np.iinfo(dtype).max, 1000)
    lo = max(np.iinfo(dtype).min, -1000)
    keys = rng.integers(lo, hi, 5000).astype(dtype)
    kmin = int(keys.min())
    codes, n = lg.first_appearance_offset_codes(keys, kmin, int(keys.max()) - kmin + 1)
    expected, uniques = pd.factorize(keys, sort=False)
    tm.assert_numpy_array_equal(codes, expected.astype(np.int64))
    assert n == len(uniques)


def test_key_codes_take_offset_path():
    rng = np.random.default_rng(2)
    keys = rng.integers(0, 200_000, 300_000).astype(np.int32)
    codes, n = G._first_appearance_key_codes(keys, True)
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
    reps = G._first_rows_of_ordered_codes(gid, valid, False, 3)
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
        codes, n = G._parallel_factorize(keys)
    expected, uniques = pd.factorize(keys, sort=False)
    tm.assert_numpy_array_equal(codes, expected.astype(np.int64))
    assert n == len(uniques)


@pytest.mark.parametrize("n_distinct", [10, 50_000])
def test_pairs_nunique_sets_grow(n_distinct):
    rng = np.random.default_rng(5)
    gid = rng.integers(0, 50, 300_000).astype(np.int64)
    vals = rng.integers(-(2**62), 2**62, n_distinct)[
        rng.integers(0, n_distinct, 300_000)
    ]
    keep = rng.random(300_000) < 0.8
    total = np.zeros(50, dtype=np.int64)
    for part in range(3):
        out = np.zeros(50, dtype=np.int64)
        lg.pairs_nunique_raw_part(gid, vals, keep.view(np.uint8), part, 3, out)
        total += out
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
