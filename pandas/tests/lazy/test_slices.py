"""Steps cut into slices or ranges for several threads, against plain NumPy
(``backends/numpy/slices.py`` and what is built like it)."""

import numpy as np
import pytest

from pandas._libs.lazy_fused_agg import mask_rows

import pandas as pd
from pandas import DataFrame
import pandas._testing as tm
from pandas.lazy import (
    col,
    threads,
)
from pandas.lazy.backends import convert
from pandas.lazy.backends.numpy import (
    grouped_window,
    slices,
)
from pandas.lazy.physical.groupby import (
    gates,
    keys as group_keys,
    reduce as group_reduce,
)
from pandas.lazy.physical.join import pairs

pa = pytest.importorskip("pyarrow")


@pytest.fixture(autouse=True)
def _threads(monkeypatch):
    monkeypatch.setattr(threads, "SLICED_MIN_ROWS", 10)
    monkeypatch.setattr(threads, "SLICE_ROWS", 64)
    monkeypatch.setattr(gates, "PARALLEL_FACTORIZE_MIN_ROWS", 10)
    monkeypatch.setattr(gates, "PARALLEL_GROUPBY_MIN_ROWS", 10)
    with pd.option_context("compute.lazy.threads", 4):
        yield


@pytest.fixture(params=[0, 1, 9, 63, 64, 1000])
def n(request):
    return request.param


@pytest.fixture
def rng():
    return np.random.default_rng(11)


@pytest.mark.parametrize("dtype", ["i1", "i2", "i4", "i8", "u1", "u2", "u4", "u8"])
@pytest.mark.parametrize("n", [1, 64, 65, 1000])
def test_min_max(dtype, n):
    ends = np.iinfo(dtype)
    values = np.ones(n, dtype)
    values[-1] = ends.max
    assert slices.min_max(values) == (1 if n > 1 else ends.max, ends.max)
    values[n // 2] = ends.min
    assert slices.min_max(values) == (ends.min, ends.max if n > 1 else ends.min)
    assert slices.min_max(np.arange(n) >= n) == (0, 0)


def test_are_rows_of(n):
    rows = np.arange(n)[::-1]
    assert slices.are_rows_of(rows, n)
    assert slices.are_rows_of(rows, n - 1) == (n == 0)
    assert slices.are_rows_of(rows - 1, n) == (n == 0)


def test_columns(n, rng):
    values = rng.integers(-5, 50, n)
    tm.assert_numpy_array_equal(slices.row_numbers(n), np.arange(n))
    assert slices.any_missing(values) == bool((values < 0).any())
    assert not slices.any_missing(abs(values))
    tm.assert_numpy_array_equal(slices.as_int64(values.astype("int8"), 3), values - 3)
    assert slices.as_int64(values) is values
    table = rng.random(60)
    tm.assert_numpy_array_equal(slices.taken(table, values), table[values])
    places, out = rng.permutation(n), np.empty(n)
    slices.put(out, places, np.arange(n, dtype=float))
    tm.assert_numpy_array_equal(places[out.astype(np.int64)], np.arange(n))


@pytest.mark.parametrize(
    "lengths", [[0], [5], [0, 0], [3, 0, 700, 1], [64, 64, 64], [1] * 200]
)
def test_joined(lengths, rng):
    parts = [rng.random(length) for length in lengths]
    tm.assert_numpy_array_equal(slices.joined(parts), np.concatenate(parts))
    mixed = [*parts, np.arange(4)]
    tm.assert_numpy_array_equal(slices.joined(mixed), np.concatenate(mixed))
    others = [np.arange(5, dtype=np.int32), np.arange(9, dtype=np.uint8)]
    tm.assert_numpy_array_equal(slices.joined(others), np.concatenate(others))
    others = [np.array(["2020-01-01"], "M8[D]"), np.array(["2020-01-02"], "M8[s]")]
    tm.assert_numpy_array_equal(slices.joined(others), np.concatenate(others))


@pytest.mark.parametrize("with_missing", [True, False])
@pytest.mark.parametrize("start", [0, 3])
def test_arrow_booleans(n, rng, start, with_missing):
    values = rng.random(n) < 0.4
    out = convert.arrow_booleans(values)
    out.validate(full=True)
    assert out.equals(pa.array(values))
    arr = pa.array(values, mask=rng.random(n) < 0.2 if with_missing else None)
    expected = np.array([value is True for value in arr.to_pylist()], dtype=bool)
    tm.assert_numpy_array_equal(
        convert.selection_to_numpy(arr.slice(start)), expected[start:]
    )


@pytest.mark.parametrize(
    "value, other",
    [
        (np.nan, "ints"),
        ("ints", 0),
        ("ints", "floats"),
        (1.5, np.nan),
        ("times", np.datetime64("NaT", "s")),
        ("objects", None),
        (True, False),
    ],
)
def test_where(n, rng, value, other):
    ints = rng.integers(0, 9, n)
    columns = {
        "ints": ints,
        "floats": rng.random(n),
        "times": ints.astype("M8[s]"),
        "objects": ints.astype(object),
    }
    value, other = (columns.get(v, v) if type(v) is str else v for v in (value, other))
    condition = rng.random(n) < 0.4
    result = slices.where(condition, value, other)
    tm.assert_numpy_array_equal(result, np.where(condition, value, other))


@pytest.mark.parametrize("with_missing", [False, True])
def test_mixed_radix(n, rng, with_missing):
    low = -1 if with_missing else 0
    a, b, c = (rng.integers(low, k, n) for k in (3, 100, 7))
    codes, missing = slices.mixed_radix([(a, 3), (b.astype("int8"), 100), (c, 7)], n)
    is_missing = (a < 0) | (b < 0) | (c < 0)
    expected = np.where(is_missing, -1, (a * 100 + b) * 7 + c)
    tm.assert_numpy_array_equal(codes, expected)
    assert missing == bool(is_missing.any())


@pytest.mark.parametrize("share", [0, 0.5, 1])
def test_with_unmatched(n, rng, share):
    # each left row 0 to 3 times
    times = np.where(rng.random(n) < share, rng.integers(0, 4, n), 1)
    left = np.repeat(np.arange(n), times)
    right = rng.integers(0, 99, len(left))
    of_left, of_right = pairs.with_unmatched(left, right, n)
    if of_left is None:
        of_left = np.arange(n)
    frame = DataFrame({"left": np.arange(n)}).merge(
        DataFrame({"left": left, "right": right}), on="left", how="left"
    )
    tm.assert_numpy_array_equal(of_left, frame["left"].to_numpy(np.int64))
    expected = frame["right"].fillna(-1).to_numpy(np.int64)
    tm.assert_numpy_array_equal(of_right, expected)


@pytest.mark.parametrize("dtype", ["int64", "int32", "float64", "bool", None])
def test_sums_by_group_ranges(rng, dtype):
    groups = rng.integers(0, 500, 5000)
    weights = None if dtype is None else rng.integers(0, 2, 5000).astype(dtype)
    (result,) = group_reduce._added_by_group_ranges([(groups, weights)], 501, 4)
    expected = np.bincount(groups, weights, minlength=501)
    tm.assert_numpy_array_equal(result, expected.astype(result.dtype))


@pytest.mark.parametrize("dtype", ["int64", "int32", "uint16"])
@pytest.mark.parametrize("with_missing", [False, True])
def test_order_of_first_appearance(monkeypatch, rng, dtype, with_missing):
    monkeypatch.setattr(threads, "usable_cores", lambda: 4)
    values = rng.integers(0 if dtype == "uint16" else -40, 60, 5000).astype(dtype)
    least = 5 if with_missing else int(values.min())
    found = group_keys._ordered_on_threads(values, least, 60 - least)
    assert found is not None
    codes, k = found
    kept = pd.Series(values.astype(float)).where(values >= least)
    expected, uniques = pd.factorize(kept)
    tm.assert_numpy_array_equal(codes, expected.astype(np.int64))
    assert k == len(uniques)
    firsts = group_keys.known_first_rows(codes)
    if with_missing:
        assert firsts is None
    else:
        tm.assert_numpy_array_equal(firsts, np.flatnonzero(~kept.duplicated()))


@pytest.mark.parametrize("kind", ["runs", "runs in any order", "mixed", "one group"])
def test_by_whole_groups(rng, kind):
    n_groups = 1 if kind == "one group" else 60
    labels = np.repeat(np.arange(n_groups), rng.integers(20, 90, n_groups))
    if kind == "runs in any order":
        labels = rng.permutation(n_groups)[labels]
    elif kind == "mixed":
        labels = np.concatenate([labels, labels])
    spans = grouped_window._by_whole_groups(labels, n_groups, lambda lo, hi: (lo, hi))
    assert [at for lo, hi in spans for at in range(lo, hi)] == [*range(len(labels))]
    seen = [set(labels[lo:hi].tolist()) for lo, hi in spans]
    assert sum(map(len, seen)) == n_groups
    assert (len(spans) > 1) == kind.startswith("runs")


@pytest.mark.parametrize("ordered", [False, True])
@pytest.mark.parametrize("filled", [False, True])
def test_text_keys_with_missing_values(rng, ordered, filled):
    words = np.array([f"a longer text {i}" for i in range(40)], dtype=object)
    values = words[rng.integers(0, 40, 2000)]
    missing = rng.random(2000) < 0.2
    # (a missing row may have a text that no other row has)
    text = pa.array(np.where(missing, "of no row" if filled else "", values))
    _, *buffers = text.buffers()
    mask = pa.array(~missing).buffers()[1]
    arr = pa.Array.from_buffers(text.type, len(text), [mask, *buffers])
    found = group_keys._hashed_string_key_codes(arr, ordered, 0)
    assert found is not None
    codes, k = found
    tm.assert_numpy_array_equal(codes < 0, missing)
    assert codes.max() < k
    of_code = DataFrame({"code": codes, "value": values})[~missing].drop_duplicates()
    assert of_code["code"].is_unique
    assert len(of_code) == 40
    if ordered:
        assert of_code["code"].tolist() == [*range(40)]

    keys = pd.Series(arr, dtype="str" if not filled else pd.ArrowDtype(pa.string()))
    df = DataFrame({"k": keys, "v": np.arange(2000)})
    result = df.lazy().group_by("k").agg(col("v").sum().alias("v")).collect()
    expected = df.groupby("k", as_index=False, sort=False)["v"].sum()
    result = result.dropna(subset=["k"]).sort_values("k", ignore_index=True)
    expected = expected.sort_values("k", ignore_index=True)
    tm.assert_frame_equal(result, expected, check_dtype=False)


@pytest.mark.parametrize("start", [0, 5, 64])
def test_mask_rows_writes_only_its_share(start):
    # dropped rows are passed over 64 and 8 at a time, from both ends
    rng = np.random.default_rng(3)
    for rows in ([], [70], [start], [199], range(80, 160), rng.integers(0, 200, 50)):
        mask = np.zeros(200, dtype=np.uint8)
        mask[list(rows)] = 1
        for stop in (199, 200):
            expected = start + np.flatnonzero(mask[start:stop])
            out = np.full(len(expected) + 3, -1, dtype=np.intp)
            assert mask_rows(mask, start, stop, out, 1) == len(expected)
            assert out[0] == -1
            assert (out[len(expected) + 1 :] == -1).all()
            tm.assert_numpy_array_equal(out[1 : len(expected) + 1], expected)
            if len(expected):
                with pytest.raises(ValueError, match="no room"):
                    mask_rows(mask, start, stop, out[: len(expected) - 1].copy(), 0)


@pytest.mark.parametrize("ordered", [True, False])
@pytest.mark.parametrize("counted", [True, False])
@pytest.mark.parametrize("run", [1, 7])
def test_group_sizes_of_wide_keys_in_runs(ordered, counted, run):
    # runs of equal keys are numbered once; the groups' sizes count their rows
    rng = np.random.default_rng(run)
    of_runs = rng.integers(-(2**62), 2**62, 90)[rng.integers(0, 90, 400)]
    keys = np.repeat(of_runs, rng.integers(1, run + 1, 400))
    codes, n_groups = group_keys._parallel_factorize(keys, ordered, counted)
    expected, uniques = pd.factorize(keys)
    assert n_groups == len(uniques)
    firsts = group_keys.known_first_rows(codes)
    sizes = group_keys.known_group_sizes(codes)
    order = np.argsort(firsts)
    if ordered:
        tm.assert_numpy_array_equal(order, np.arange(n_groups))
    tm.assert_numpy_array_equal(keys[firsts[order]], uniques)
    tm.assert_numpy_array_equal(sizes[order], np.bincount(expected))
    if len(codes):
        tm.assert_numpy_array_equal(keys[firsts[codes]], keys)
    else:
        assert counted


@pytest.mark.parametrize("filtered", [False, True])
@pytest.mark.parametrize("text", [False, True])
def test_top_groups_by_count_need_no_ids(filtered, text, monkeypatch):
    monkeypatch.setattr(gates, "PARALLEL_FACTORIZE_MIN_ROWS", 10)
    rng = np.random.default_rng(4)
    ids = rng.integers(-(2**62), 2**62, 300)[(rng.random(3000) ** 3 * 300).astype(int)]
    keys = ids
    if text:
        keys = pd.array([f"https://example.com/{i:030d}" for i in ids], dtype="str")
    df = DataFrame({"k": keys, "v": np.arange(3000), "f": rng.integers(0, 4, 3000)})
    lf, kept = df.lazy(), df
    if filtered:
        lf, kept = lf.filter(col("f") != 2), df[df["f"] != 2]
    result = (
        lf.group_by("k")
        .agg(col("v").count().alias("n"))
        .sort("n", descending=True)
        .limit(9)
        .collect()
    )
    expected = (
        kept.groupby("k", sort=False)
        .agg(n=("v", "count"))
        .reset_index()
        .sort_values("n", ascending=False, kind="stable")
        .head(9)
        .reset_index(drop=True)
    )
    tm.assert_frame_equal(result.reset_index(drop=True), expected)
