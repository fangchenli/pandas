"""
Tests for the Swiss tables: each function on its own, how the tables grow,
and that the option compute.use_swisstable does not change any result
"""

import numpy as np
import pytest

from pandas._libs import swisstable

import pandas as pd
import pandas._testing as tm
from pandas.core import algorithms as algos


class TestIsmember:
    """Test ismember_*() standalone functions for membership testing"""

    def test_int64_basic(self):
        """Test basic ismember functionality"""
        arr = np.array([1, 2, 3, 4, 5], dtype=np.int64)
        values = np.array([2, 4], dtype=np.int64)

        result = swisstable.ismember_int64(arr, values)

        expected = np.array([False, True, False, True, False])
        tm.assert_numpy_array_equal(result, expected)

    def test_int64_no_matches(self):
        """Test ismember with no matches"""
        arr = np.array([1, 2, 3], dtype=np.int64)
        values = np.array([10, 20, 30], dtype=np.int64)

        result = swisstable.ismember_int64(arr, values)

        tm.assert_numpy_array_equal(result, np.array([False, False, False]))

    def test_int64_all_matches(self):
        """Test ismember with all matches"""
        arr = np.array([1, 2, 3], dtype=np.int64)
        values = np.array([1, 2, 3, 4, 5], dtype=np.int64)

        result = swisstable.ismember_int64(arr, values)

        tm.assert_numpy_array_equal(result, np.array([True, True, True]))

    def test_int64_empty_values(self):
        """Test ismember with empty values array"""
        arr = np.array([1, 2, 3], dtype=np.int64)
        values = np.array([], dtype=np.int64)

        result = swisstable.ismember_int64(arr, values)

        tm.assert_numpy_array_equal(result, np.array([False, False, False]))

    def test_int64_empty_arr(self):
        """Test ismember with empty arr array"""
        arr = np.array([], dtype=np.int64)
        values = np.array([1, 2, 3], dtype=np.int64)

        result = swisstable.ismember_int64(arr, values)

        assert len(result) == 0

    def test_int64_duplicates_in_values(self):
        """Test ismember with duplicates in values"""
        arr = np.array([1, 2, 3, 4], dtype=np.int64)
        values = np.array([2, 2, 2, 4, 4], dtype=np.int64)

        result = swisstable.ismember_int64(arr, values)

        tm.assert_numpy_array_equal(result, np.array([False, True, False, True]))

    def test_float64_basic(self):
        """Test ismember for float64"""
        arr = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        values = np.array([2.0, 4.0], dtype=np.float64)

        result = swisstable.ismember_float64(arr, values)

        tm.assert_numpy_array_equal(result, np.array([False, True, False]))

    def test_float64_with_nan(self):
        """Test ismember with NaN values"""
        arr = np.array([1.0, np.nan, 2.0, np.nan], dtype=np.float64)
        values = np.array([np.nan, 2.0], dtype=np.float64)

        result = swisstable.ismember_float64(arr, values)

        tm.assert_numpy_array_equal(result, np.array([False, True, True, True]))

    def test_all_types(self):
        """Test ismember for all numeric types"""
        test_cases = [
            (swisstable.ismember_int64, np.int64),
            (swisstable.ismember_uint64, np.uint64),
            (swisstable.ismember_int32, np.int32),
            (swisstable.ismember_uint32, np.uint32),
            (swisstable.ismember_int16, np.int16),
            (swisstable.ismember_uint16, np.uint16),
            (swisstable.ismember_int8, np.int8),
            (swisstable.ismember_uint8, np.uint8),
            (swisstable.ismember_float64, np.float64),
            (swisstable.ismember_float32, np.float32),
        ]

        for ismember_fn, dtype in test_cases:
            arr = np.array([1, 2, 3, 4, 5], dtype=dtype)
            values = np.array([2, 4], dtype=dtype)
            result = ismember_fn(arr, values)
            expected = np.array([False, True, False, True, False])
            tm.assert_numpy_array_equal(result, expected, err_msg=f"Failed for {dtype}")

    def test_large_scale(self):
        """Test ismember with large arrays (performance-oriented)"""
        rng = np.random.default_rng(42)
        arr = rng.integers(0, 100000, size=100000, dtype=np.int64)
        values = rng.integers(0, 100000, size=1000, dtype=np.int64)

        result = swisstable.ismember_int64(arr, values)

        # Verify result type and shape
        assert result.dtype == np.bool_
        assert result.shape == arr.shape

        # Verify correctness with Python set (slow but correct)
        value_set = set(values)
        expected = np.array([x in value_set for x in arr])
        tm.assert_numpy_array_equal(result, expected)


class TestUnique:
    """Test unique() method for getting unique values"""

    def test_int64_basic(self):
        """Test basic unique functionality"""
        table = swisstable.SwissInt64Map()
        values = np.array([3, 1, 2, 1, 3, 4, 2], dtype=np.int64)
        uniques = table.unique(values)

        # Should preserve order of first occurrence
        tm.assert_numpy_array_equal(uniques, np.array([3, 1, 2, 4], dtype=np.int64))

    def test_int64_with_inverse(self):
        """Test unique with return_inverse"""
        table = swisstable.SwissInt64Map()
        values = np.array([3, 1, 2, 1, 3, 4, 2], dtype=np.int64)
        uniques, labels = table.unique(values, return_inverse=True)

        tm.assert_numpy_array_equal(uniques, np.array([3, 1, 2, 4], dtype=np.int64))
        expected_labels = np.array([0, 1, 2, 1, 0, 3, 2], dtype=np.intp)
        tm.assert_numpy_array_equal(labels, expected_labels)

    def test_int64_all_unique(self):
        """Test unique with no duplicates"""
        table = swisstable.SwissInt64Map()
        values = np.array([1, 2, 3, 4, 5], dtype=np.int64)
        uniques = table.unique(values)

        tm.assert_numpy_array_equal(uniques, values)

    def test_int64_all_same(self):
        """Test unique with all same values"""
        table = swisstable.SwissInt64Map()
        values = np.array([42, 42, 42, 42], dtype=np.int64)
        uniques = table.unique(values)

        tm.assert_numpy_array_equal(uniques, np.array([42], dtype=np.int64))

    def test_int64_empty(self):
        """Test unique with empty array"""
        table = swisstable.SwissInt64Map()
        values = np.array([], dtype=np.int64)
        uniques = table.unique(values)

        assert len(uniques) == 0

    def test_float64_with_nan(self):
        """Test unique with NaN values"""
        table = swisstable.SwissFloat64Map()
        values = np.array([1.0, np.nan, 2.0, np.nan, 1.0], dtype=np.float64)
        uniques = table.unique(values)

        # NaN appears once, in first position
        assert len(uniques) == 3
        assert uniques[0] == 1.0
        assert np.isnan(uniques[1])
        assert uniques[2] == 2.0


class TestFactorize:
    """Test factorize() method for categorical encoding"""

    def test_int64_basic(self):
        """Test basic factorize functionality"""
        table = swisstable.SwissInt64Map()
        values = np.array([10, 20, 10, 30, 20], dtype=np.int64)
        uniques, labels = table.factorize(values)

        tm.assert_numpy_array_equal(uniques, np.array([10, 20, 30], dtype=np.int64))
        tm.assert_numpy_array_equal(labels, np.array([0, 1, 0, 2, 1], dtype=np.intp))

    def test_int64_single_value(self):
        """Test factorize with single unique value"""
        table = swisstable.SwissInt64Map()
        values = np.array([42, 42, 42], dtype=np.int64)
        uniques, labels = table.factorize(values)

        tm.assert_numpy_array_equal(uniques, np.array([42], dtype=np.int64))
        tm.assert_numpy_array_equal(labels, np.array([0, 0, 0], dtype=np.intp))

    def test_float64_with_nan_ignore(self):
        """Test factorize with NaN values (ignore_na=True)"""
        table = swisstable.SwissFloat64Map()
        values = np.array([1.0, np.nan, 2.0, np.nan, 1.0], dtype=np.float64)
        uniques, labels = table.factorize(values, na_sentinel=-1)

        tm.assert_numpy_array_equal(uniques, np.array([1.0, 2.0], dtype=np.float64))
        tm.assert_numpy_array_equal(labels, np.array([0, -1, 1, -1, 0], dtype=np.intp))


class TestValueCount:
    """Test value_count_*() standalone functions"""

    def test_int64_basic(self):
        """Test basic value_count functionality"""
        values = np.array([1, 2, 1, 3, 2, 1], dtype=np.int64)
        keys, counts, na_pos = swisstable.value_count_int64(values)

        # Order should be by first occurrence
        tm.assert_numpy_array_equal(keys, np.array([1, 2, 3], dtype=np.int64))
        tm.assert_numpy_array_equal(counts, np.array([3, 2, 1], dtype=np.int64))

    def test_int64_all_same(self):
        """Test value_count with all same values"""
        values = np.array([42, 42, 42, 42, 42], dtype=np.int64)
        keys, counts, na_pos = swisstable.value_count_int64(values)

        tm.assert_numpy_array_equal(keys, np.array([42], dtype=np.int64))
        tm.assert_numpy_array_equal(counts, np.array([5], dtype=np.int64))

    def test_int64_all_unique(self):
        """Test value_count with all unique values"""
        values = np.array([1, 2, 3, 4, 5], dtype=np.int64)
        keys, counts, na_pos = swisstable.value_count_int64(values)

        tm.assert_numpy_array_equal(keys, np.array([1, 2, 3, 4, 5], dtype=np.int64))
        tm.assert_numpy_array_equal(counts, np.array([1, 1, 1, 1, 1], dtype=np.int64))

    def test_float64_with_nan_dropna_true(self):
        """Test value_count with NaN values (dropna=True)"""
        values = np.array([1.0, np.nan, 1.0, np.nan, 2.0], dtype=np.float64)
        keys, counts, na_pos = swisstable.value_count_float64(values, dropna=True)

        tm.assert_numpy_array_equal(keys, np.array([1.0, 2.0], dtype=np.float64))
        tm.assert_numpy_array_equal(counts, np.array([2, 1], dtype=np.int64))

    def test_float64_with_nan_dropna_false(self):
        """Test value_count with NaN values (dropna=False)"""
        values = np.array([1.0, np.nan, 1.0, np.nan, 2.0], dtype=np.float64)
        keys, counts, na_pos = swisstable.value_count_float64(values, dropna=False)

        expected = np.array([1.0, np.nan, 2.0], dtype=np.float64)
        tm.assert_numpy_array_equal(keys, expected)
        tm.assert_numpy_array_equal(counts, np.array([2, 2, 1], dtype=np.int64))
        # only for masked values
        assert na_pos == -1

    @pytest.mark.parametrize("dropna", [True, False])
    def test_mask(self, dropna):
        # the values under the mask do not matter, and NaN is not missing
        values = np.array([1.0, 7.0, np.nan, 1.0, 1.0], dtype=np.float64)
        mask = np.array([False, True, False, False, True])
        keys, counts, na_pos = swisstable.value_count_float64(values, dropna, mask)

        if dropna:
            expected_keys, expected_counts = [1.0, np.nan], [2, 1]
        else:
            expected_keys, expected_counts = [1.0, 7.0, np.nan], [2, 2, 1]
        tm.assert_numpy_array_equal(keys, np.array(expected_keys))
        tm.assert_numpy_array_equal(counts, np.array(expected_counts, dtype=np.int64))
        assert na_pos == (-1 if dropna else 1)


class TestDuplicated:
    """Test duplicated_*() standalone functions"""

    def test_int64_keep_first(self):
        """Test duplicated with keep='first'"""
        values = np.array([1, 2, 1, 3, 2], dtype=np.int64)
        result = swisstable.duplicated_int64(values, keep="first")

        tm.assert_numpy_array_equal(result, np.array([False, False, True, False, True]))

    def test_int64_keep_last(self):
        """Test duplicated with keep='last'"""
        values = np.array([1, 2, 1, 3, 2], dtype=np.int64)
        result = swisstable.duplicated_int64(values, keep="last")

        tm.assert_numpy_array_equal(result, np.array([True, True, False, False, False]))

    def test_int64_keep_false(self):
        """Test duplicated with keep=False (mark all duplicates)"""
        values = np.array([1, 2, 1, 3, 2], dtype=np.int64)
        result = swisstable.duplicated_int64(values, keep=False)

        tm.assert_numpy_array_equal(result, np.array([True, True, True, False, True]))

    def test_int64_no_duplicates(self):
        """Test duplicated with no duplicates"""
        values = np.array([1, 2, 3, 4, 5], dtype=np.int64)
        result = swisstable.duplicated_int64(values, keep="first")

        expected = np.array([False, False, False, False, False])
        tm.assert_numpy_array_equal(result, expected)

    def test_int64_all_duplicates(self):
        """Test duplicated with all same values"""
        values = np.array([42, 42, 42], dtype=np.int64)
        result = swisstable.duplicated_int64(values, keep="first")

        tm.assert_numpy_array_equal(result, np.array([False, True, True]))

    def test_float64_with_nan_keep_first(self):
        """Test duplicated with NaN values (keep='first')"""
        values = np.array([1.0, np.nan, 1.0, np.nan], dtype=np.float64)
        result = swisstable.duplicated_float64(values, keep="first")

        tm.assert_numpy_array_equal(result, np.array([False, False, True, True]))

    def test_float64_with_nan_keep_false(self):
        """Test duplicated with NaN values (keep=False)"""
        values = np.array([1.0, np.nan, 1.0, np.nan], dtype=np.float64)
        result = swisstable.duplicated_float64(values, keep=False)

        tm.assert_numpy_array_equal(result, np.array([True, True, True, True]))

    def test_keep_numpy_false(self):
        values = np.array([1, 2, 1], dtype=np.int64)
        result = swisstable.duplicated_int64(values, keep=np.False_)
        tm.assert_numpy_array_equal(result, np.array([True, False, True]))

    def test_invalid_keep_value(self):
        """Test duplicated with invalid keep value"""
        values = np.array([1, 2, 3], dtype=np.int64)
        with pytest.raises(ValueError, match="keep must be either"):
            swisstable.duplicated_int64(values, keep="invalid")


INTS = ["int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"]
DTYPES = [*INTS, "float32", "float64", "complex64", "complex128"]


def _map_class(dtype):
    name = dtype.replace("uint", "UInt") if dtype[0] == "u" else dtype.capitalize()
    return getattr(swisstable, f"Swiss{name}Map")


class TestGrowth:
    @pytest.mark.parametrize("n", [26, 27, 32, 53, 64, 105, 1000])
    def test_no_key_lost_when_growing(self, n):
        # keys whose probe wrapped around the end were overwritten on rehash
        # (times 20, or the integers would cover a small range and need no table)
        table = swisstable.SwissInt64Map()
        values = np.arange(n, dtype=np.int64) * 20
        uniques, codes = table.factorize(np.tile(values, 2))
        assert len(table) == n
        tm.assert_numpy_array_equal(uniques, values)
        tm.assert_numpy_array_equal(codes, np.tile(np.arange(n), 2))

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_sized_for_all_values(self, dtype):
        step = 20 if np.dtype(dtype).itemsize >= 4 else 1
        values = (np.arange(100) * step).astype(dtype)
        table = _map_class(dtype)(len(values))
        capacity = table.capacity
        table.unique(values)
        assert len(table) == len(values)
        assert table.capacity == capacity

    @pytest.mark.parametrize("size_hint", [-1, 0, 1, 2**62])
    def test_size_hint(self, size_hint):
        # the arrays of a table are capped, whatever the hint
        table = swisstable.SwissInt64Map(size_hint)
        assert table.capacity <= 2**21
        values = np.arange(50, dtype=np.int64) * 20
        tm.assert_numpy_array_equal(table.unique(values), values)

    @pytest.mark.parametrize("dtype", ["int64", "uint32", "float64", "complex128"])
    @pytest.mark.parametrize("n", [32_000, 32_768, 60_000])
    def test_spreads_out_when_many_distinct(self, dtype, n):
        # a table with room for many values only uses a part of it at first
        # (times 20, or the integers would cover a small range and need no table)
        values = np.tile(np.arange(n) * 20, 3).astype(dtype)
        table = _map_class(dtype)(len(values))
        capacity = table.capacity
        uniques, codes = table.factorize(values)
        assert (table.capacity > capacity) == (n >= 32_768)
        tm.assert_numpy_array_equal(uniques, values[:n])
        tm.assert_numpy_array_equal(codes, np.tile(np.arange(n), 3))

        duplicated = getattr(swisstable, f"duplicated_{dtype}")
        result = duplicated(values)
        tm.assert_numpy_array_equal(result, np.arange(3 * n) >= n)
        result = duplicated(values, keep="last")
        tm.assert_numpy_array_equal(result, np.arange(3 * n) < 2 * n)
        assert duplicated(values, keep=False).all()

    @pytest.mark.parametrize("n_late, grows", [(40_000, False), (400_000, True)])
    def test_keeps_capacity_while_few_new_values(self, n_late, grows):
        # hardly any of the first values are new, so the table looks large enough
        distinct = np.arange(n_late, dtype=np.int64) * 1000
        values = np.concatenate([np.tile(distinct[:32_000], 30), distinct])
        table = swisstable.SwissInt64Map(len(values))
        uniques = table.unique(values)
        assert (table.capacity > 2**17) == grows
        assert len(table) == n_late
        tm.assert_numpy_array_equal(uniques, distinct)
        result = swisstable.duplicated_int64(values)
        first = np.r_[np.arange(32_000), np.arange(30 * 32_000 + 32_000, len(values))]
        tm.assert_numpy_array_equal(np.flatnonzero(~result), first)

    @pytest.mark.parametrize("repeats", [1, 2, 10])
    def test_spreads_out_when_estimate_is_wrong(self, repeats):
        # sorted values look as if there were few distinct ones
        distinct = np.arange(200_000, dtype=np.int64) * 50
        values = np.repeat(distinct, repeats)
        mask = np.arange(len(values)) % 4 == 0
        table = swisstable.SwissInt64Map(len(values))
        uniques, codes = table.factorize(values)
        tm.assert_numpy_array_equal(uniques, distinct)
        tm.assert_numpy_array_equal(uniques[codes], values)

        table = swisstable.SwissInt64Map(len(values))
        uniques, codes = table.factorize(values, mask=mask)
        tm.assert_numpy_array_equal(uniques, np.unique(values[~mask]))
        tm.assert_numpy_array_equal(uniques[codes[~mask]], values[~mask])
        assert (codes[mask] == -1).all()

    @pytest.mark.parametrize(
        "factor", [1, 8, -5, 2**20, 2**32 + 1, 2**35, 832_040, 1_134_903_170, 10**13]
    )
    def test_keys_with_common_factor(self, factor):
        # such keys can share many bits of the hash
        values = np.arange(50_000, dtype=np.int64) * factor
        uniques, codes = swisstable.SwissInt64Map().factorize(np.tile(values, 2))
        tm.assert_numpy_array_equal(uniques, values)
        tm.assert_numpy_array_equal(codes, np.tile(np.arange(50_000), 2))
        result = swisstable.ismember_int64(values, values[::3])
        tm.assert_numpy_array_equal(result, np.arange(50_000) % 3 == 0)


@pytest.mark.parametrize("step", [1, 20])
@pytest.mark.parametrize("method", ["unique", "factorize"])
def test_map_is_used_once(method, step):
    # with or without the array for a small range, the map counts its keys
    # and takes no second call
    table = swisstable.SwissInt64Map()
    values = np.array([2, 1, 2], dtype=np.int64) * step
    getattr(table, method)(values)
    assert len(table) == 2
    with pytest.raises(ValueError, match="only be used once"):
        getattr(table, method)(values)


def test_range_tables_are_internal():
    # nothing checks their keys against the range, so Python cannot reach them
    assert not [name for name in dir(swisstable) if "range" in name.lower()]


@pytest.mark.parametrize("step", [1, 20])
def test_mask_of_another_length(step):
    values = np.arange(10, dtype=np.int64) * step
    msg = "mask and values differ in length"
    for mask in [np.zeros(3, dtype=bool), np.zeros(11, dtype=bool)]:
        with pytest.raises(ValueError, match=msg):
            swisstable.SwissInt64Map().factorize(values, mask=mask)
        with pytest.raises(ValueError, match=msg):
            swisstable.SwissInt64Map().unique(values, mask=mask)
        with pytest.raises(ValueError, match=msg):
            swisstable.duplicated_int64(values, mask=mask.view(np.uint8))
        with pytest.raises(ValueError, match=msg):
            swisstable.value_count_int64(values, True, mask=mask.view(np.uint8))


@pytest.mark.parametrize("dtype", ["int8", "uint8", "int16", "uint16"])
def test_every_small_integer(dtype):
    info = np.iinfo(dtype)
    values = np.arange(info.min, info.max + 1).astype(dtype)[::-1]
    table = _map_class(dtype)()
    uniques, codes = table.factorize(np.tile(values, 2))
    assert len(table) == len(values)
    tm.assert_numpy_array_equal(uniques, values)
    tm.assert_numpy_array_equal(codes, np.tile(np.arange(len(values)), 2))

    result = getattr(swisstable, f"ismember_{dtype}")(values, values[::3])
    tm.assert_numpy_array_equal(result, np.arange(len(values)) % 3 == 0)


def _value_counts(values, dropna, mask=None):
    keys, counts, na_pos = algos.value_counts_arraylike(values, dropna, mask=mask)
    return np.asarray(keys), counts, np.array(na_pos)


@pytest.mark.parametrize("dtype", [*DTYPES, "M8[ns]", "m8[ns]"])
class TestMatchesKhash:
    """The option must not change any result."""

    @pytest.fixture(params=["contiguous", "strided", "reversed", "scattered"])
    def values(self, dtype, request):
        # Integers that cover a small range get an array instead of a hash table
        step = 100_003 if request.param == "scattered" else 1
        if np.dtype(dtype).itemsize < 4:
            step = 1
        values = (np.arange(90) % 40 * step).astype(dtype)
        if values.dtype.kind in "fcmM":
            values[::7] = "NaT" if values.dtype.kind in "mM" else np.nan
        if request.param == "strided":
            return np.repeat(values, 2)[::2]
        return values[::-1] if request.param == "reversed" else values

    @pytest.fixture(
        params=[
            lambda x: algos.factorize_array(x),
            lambda x: algos.factorize_array(x, use_na_sentinel=False),
            lambda x: algos.factorize_array(x, size_hint=1),
            lambda x: algos.factorize_array(x, size_hint=-1),
            lambda x: algos.factorize_array(x, mask=np.arange(len(x)) % 5 == 0),
            lambda x: algos.factorize_array(
                x, use_na_sentinel=False, mask=np.arange(len(x)) % 5 == 0
            ),
            algos.unique,
            algos.duplicated,
            lambda x: algos.duplicated(x, keep="last"),
            lambda x: algos.duplicated(x, keep=False),
            lambda x: algos.isin(x, x[:30]),
            lambda x: algos.isin(x[:30], x[20:]),
            lambda x: _value_counts(x, True),
            lambda x: _value_counts(x, False),
            lambda x: _value_counts(x, True, np.arange(len(x)) % 5 == 0),
            lambda x: _value_counts(x, False, np.arange(len(x)) % 5 == 0),
        ]
    )
    def func(self, request):
        return request.param

    def test_matches_khash(self, values, func):
        with pd.option_context("compute.use_swisstable", False):
            expected = func(values)
        with pd.option_context("compute.use_swisstable", True):
            result = func(values)
        if not isinstance(expected, tuple):
            result, expected = (result,), (expected,)
        for left, right in zip(result, expected, strict=True):
            tm.assert_numpy_array_equal(left, right)


@pytest.mark.parametrize("dtype", INTS)
def test_factorize_na_value(dtype):
    values = np.array([3, 1, 3, 2], dtype=dtype)
    uniques, codes = _map_class(dtype)().factorize(values, na_value=3)
    tm.assert_numpy_array_equal(codes, np.array([-1, 0, -1, 1], dtype=np.intp))
    tm.assert_numpy_array_equal(uniques, np.array([1, 2], dtype=dtype))


@pytest.mark.parametrize("dtype", DTYPES)
def test_unique_inverse_mask(dtype):
    values = np.array([3, 1, 3, 2, 1], dtype=dtype)
    mask = np.array([0, 1, 0, 0, 1], dtype=np.uint8)
    uniques, labels, result_mask = _map_class(dtype)().unique(
        values, return_inverse=True, mask=mask
    )
    tm.assert_numpy_array_equal(labels, np.array([0, 1, 0, 2, 1], dtype=np.intp))
    tm.assert_numpy_array_equal(result_mask, np.array([0, 1, 0], dtype=np.uint8))
    tm.assert_numpy_array_equal(uniques, np.array([3, 1, 2], dtype=dtype))


@pytest.mark.parametrize("dtype", ["int32", "uint32", "int64", "uint64"])
@pytest.mark.parametrize("end", ["min", "max", "both"])
@pytest.mark.parametrize("width", [1, 19, 40, 41])
@pytest.mark.parametrize("layout", ["contiguous", "strided", "reversed"])
def test_range_of_integers(dtype, end, width, layout):
    # An array is used for ranges of up to 4 times the number of values,
    # also for values with a stride, such as a column of a 2D array
    info = np.iinfo(dtype)
    values = np.arange(10, dtype=dtype) * 7 % width
    values[1] = width - 1
    if end == "min":
        values += info.min
    elif end == "max":
        values = info.max - values
    else:
        values[3:5] = info.min, info.max
    arr = np.array([info.min, info.max, values[0], values[1], 5], dtype=dtype)
    if layout == "strided":
        values = np.stack([values, values[::-1]], axis=1)[:, 0]
    elif layout == "reversed":
        values = values[::-1]

    for func in (
        algos.factorize_array,
        algos.unique,
        algos.duplicated,
        lambda x: algos.duplicated(x, keep="last"),
        lambda x: algos.duplicated(x, keep=False),
        lambda x: _value_counts(x, True),
        lambda x: algos.isin(arr, x),
    ):
        with pd.option_context("compute.use_swisstable", False):
            expected = func(values)
        with pd.option_context("compute.use_swisstable", True):
            result = func(values)
        if not isinstance(expected, tuple):
            result, expected = (result,), (expected,)
        for left, right in zip(result, expected, strict=True):
            tm.assert_numpy_array_equal(left, right)


@pytest.mark.parametrize("dtype", ["int64", "uint64"])
def test_range_of_integers_far_values(dtype):
    # Values 2**32 away from the range must not be found where size_t has 32 bits
    values = np.array([3, 4, 5, 6], dtype=dtype)
    arr = np.array([5, 5 + 2**32, 4 + 2**33, 3 + 2**62, 2**32, 7], dtype=dtype)
    expected = np.array([True, False, False, False, False, False])
    for option in (False, True):
        with pd.option_context("compute.use_swisstable", option):
            tm.assert_numpy_array_equal(algos.isin(arr, values), expected)


def spread_values(dtype, n):
    """n distinct values too far apart for a range table, 0 and NaN included"""
    rng = np.random.default_rng(1)
    bits = 23 if dtype in ("float32", "complex64") else 31
    values = np.unique(rng.integers(0, 2**bits, 2 * n + 10))
    values = rng.permutation(values)[:n].astype(dtype)
    values[0] = 0
    if values.dtype.kind in "fc" and n > 1:
        values[1] = np.nan
    return values


HASHED = [
    "int64", "uint64", "int32", "uint32",
    "float64", "float32", "complex128", "complex64",
]  # fmt: skip


@pytest.mark.parametrize("dtype", HASHED)
@pytest.mark.parametrize("n", [1, 13, 14, 100, 5000, 20_000])
@pytest.mark.parametrize("n_arr", [10, 1000, 150_000])
def test_ismember_sparse_table(dtype, n, n_arr):
    # With enough lookups the table is sparse, see swiss_sparse_capacity
    pool = spread_values(dtype, 2 * n)
    is_in = np.zeros(2 * n, dtype=bool)
    is_in[np.random.default_rng(2).permutation(2 * n)[:n]] = True
    indexer = np.random.default_rng(3).integers(0, 2 * n, n_arr)

    ismember = getattr(swisstable, f"ismember_{dtype}")
    result = ismember(pool[indexer], pool[is_in])

    tm.assert_numpy_array_equal(result, is_in[indexer])


@pytest.mark.parametrize("dtype", HASHED)
def test_ismember_sparse_table_absent_zero(dtype):
    # The keys of empty slots are 0, which must not be found
    values = spread_values(dtype, 100)[2:]
    arr = np.zeros(10_000, dtype=dtype)

    result = getattr(swisstable, f"ismember_{dtype}")(arr, values)

    assert not result.any()


@pytest.mark.parametrize("dtype", HASHED)
@pytest.mark.parametrize("n", [1, 1000, 32_768, 32_769, 60_000, 150_000])
@pytest.mark.parametrize("masked", [False, True])
def test_value_count_after_growth(dtype, n, masked):
    # Counts are read from the slots of the keys, which change with the capacity
    pool = spread_values(dtype, n)
    indexer = np.concatenate([np.arange(n), np.arange(0, n, 3), np.arange(0, n, 7)])
    expected = np.bincount(indexer)
    mask = None
    if masked:
        mask = np.zeros(len(indexer), dtype=np.uint8)
        mask[n:] = 1
        expected[:] = 1

    value_count = getattr(swisstable, f"value_count_{dtype}")
    keys, counts, na_pos = value_count(pool[indexer], dropna=False, mask=mask)

    if masked:
        assert na_pos == n
        assert counts[n] == len(indexer) - n
        keys, counts = keys[:n], counts[:n]
    tm.assert_numpy_array_equal(keys, pool)
    tm.assert_numpy_array_equal(counts, expected.astype(np.int64))


@pytest.mark.parametrize("dtype", HASHED)
@pytest.mark.parametrize("repeats", [1, 3, 40])
def test_new_keys_between_repeats(dtype, repeats):
    # Values are inserted in runs as long as the room that is left: with
    # repeats between the new keys the runs get short before the table grows
    n = 3000
    pool = spread_values(dtype, n + 2)[2:]  # without the NaN
    indexer = np.repeat(np.arange(n), repeats)
    indexer[1::2] = indexer[1::2] // 2
    values = pool[indexer]
    first = np.unique(indexer, return_index=True)[1]
    order = np.argsort(first)
    expected_uniques = pool[np.unique(indexer)[order]]
    expected_codes = np.argsort(order)[np.searchsorted(np.unique(indexer), indexer)]

    name = dtype.replace("uint", "UInt") if dtype[0] == "u" else dtype.capitalize()
    new_map = getattr(swisstable, f"Swiss{name}Map")

    # No size hint: the table starts empty and grows many times
    uniques, codes = new_map().factorize(values)
    tm.assert_numpy_array_equal(uniques, expected_uniques)
    tm.assert_numpy_array_equal(codes, expected_codes.astype(np.intp))
    tm.assert_numpy_array_equal(new_map().unique(values), expected_uniques)

    is_duplicate = np.ones(len(values), dtype=bool)
    is_duplicate[np.sort(first)] = False
    duplicated = getattr(swisstable, f"duplicated_{dtype}")
    tm.assert_numpy_array_equal(duplicated(values), is_duplicate)

    value_count = getattr(swisstable, f"value_count_{dtype}")
    keys, counts, _ = value_count(values, dropna=False)
    tm.assert_numpy_array_equal(keys, expected_uniques)
    tm.assert_numpy_array_equal(counts, np.bincount(expected_codes).astype(np.int64))


class TestMatch:
    """match_*(): where each element of arr is in unique values"""

    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("n", [0, 1, 50, 100, 40_000])
    def test_positions(self, dtype, n):
        # 0 and NaN are the first two of spread_values
        values = spread_values(dtype, n + 2)[2:]
        if np.dtype(dtype).itemsize < 4:
            values = np.unique(values)
        n = len(values)
        arr = np.concatenate([values[::-3], np.zeros(2, dtype=dtype), values[:5]])
        expected = np.concatenate(
            [np.arange(n)[::-3], [-1, -1], np.arange(n)[:5]]
        ).astype(np.intp)
        if n and (values == 0).any():
            expected[expected == -1] = np.flatnonzero(values == 0)[0]

        match = getattr(swisstable, f"match_{dtype}")
        tm.assert_numpy_array_equal(match(arr, values), expected)
        # Strides in either argument
        tm.assert_numpy_array_equal(
            match(np.repeat(arr, 2)[::2], np.repeat(values, 2)[::2]), expected
        )

    @pytest.mark.parametrize("dtype", INTS)
    def test_range_of_integers(self, dtype):
        # A small range gets an array; arr may be anywhere outside of it
        info = np.iinfo(dtype)
        values = np.arange(100, 0, -1, dtype=dtype)
        arr = np.array([info.min, 0, 1, 100, 101, info.max], dtype=dtype)
        expected = np.array([-1, -1, 99, 0, -1, -1], dtype=np.intp)
        result = getattr(swisstable, f"match_{dtype}")(arr, values)
        tm.assert_numpy_array_equal(result, expected)

    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("n", [3, 40_000])
    def test_none_if_not_unique(self, dtype, n):
        values = spread_values(dtype, n + 2)[2:]
        match = getattr(swisstable, f"match_{dtype}")
        assert match(values, np.append(values, values[0])) is None
        if values.dtype.kind in "fc":
            with_nan = np.concatenate([values, np.array([np.nan], dtype=dtype)])
            assert match(values, with_nan) is None


def _merge(left, right, **kwargs):
    return left.merge(right, on="key", **kwargs)


@pytest.mark.parametrize(
    "dtype", [*DTYPES, "bool", "Int64", "Float32", "boolean", "M8[ns]"]
)
@pytest.mark.parametrize("unique", [True, False])
@pytest.mark.parametrize("step", [1, 100_003])
@pytest.mark.parametrize("how", ["inner", "left", "right", "outer"])
@pytest.mark.parametrize("sort", [True, False])
def test_merge_matches_khash(dtype, unique, step, how, sort):
    n = 2 if "bool" in dtype else 120
    left_key = pd.Series((np.arange(300) * 7 % n * step) % 127)
    right_key = pd.Series((np.arange(n if unique else 2 * n)[::-1] * step) % 127)
    if unique:
        right_key = right_key.drop_duplicates()
    if dtype not in INTS and dtype != "bool":
        left_key = left_key.astype("float64" if dtype != "M8[ns]" else dtype)
        left_key[::11] = None if dtype != "complex128" else np.nan
        if not unique:
            right_key = right_key.astype(left_key.dtype)
            right_key[::9] = None if dtype != "complex128" else np.nan
    left = pd.DataFrame({"key": left_key.astype(dtype), "a": np.arange(300)})
    right = pd.DataFrame({"key": right_key.astype(dtype), "b": 1.5})

    with pd.option_context("compute.use_swisstable", False):
        expected = _merge(left, right, how=how, sort=sort)
    with pd.option_context("compute.use_swisstable", True):
        result = _merge(left, right, how=how, sort=sort)
    tm.assert_frame_equal(result, expected)


@pytest.mark.parametrize("sort", [True, False])
@pytest.mark.parametrize("dropna", [True, False])
@pytest.mark.parametrize("step", [1, 100_003])
def test_groupby_several_keys_matches_khash(sort, dropna, step):
    n = 500
    df = pd.DataFrame(
        {
            "a": np.arange(n)[::-1] * 7 % 13 * step,
            "b": (np.arange(n) * 5 % 11).astype("float64"),
            "c": np.arange(n) % 3,
            "v": np.arange(n, dtype="float64"),
        }
    )
    df.loc[::17, "b"] = np.nan

    def func():
        return df.groupby(["a", "b", "c"], sort=sort, dropna=dropna)["v"].sum()

    with pd.option_context("compute.use_swisstable", False):
        expected = func()
    with pd.option_context("compute.use_swisstable", True):
        result = func()
    tm.assert_series_equal(result, expected)


@pytest.mark.parametrize(
    "dtype", [*DTYPES, "bool", "Int64", "Float64", "boolean", "M8[ns]"]
)
@pytest.mark.parametrize("dropna", [True, False])
@pytest.mark.parametrize("values", [[], [3, 1, 3, 1, 2], [1, None, None, 1, 0, 0]])
def test_mode_matches_khash(dtype, dropna, values):
    if None in values and (dtype in INTS or dtype == "bool"):
        values = [0 if value is None else value for value in values]
    ser = pd.Series(values, dtype="float64" if dtype != "M8[ns]" else dtype)
    ser = ser.astype(dtype)
    with pd.option_context("compute.use_swisstable", False):
        expected = ser.mode(dropna=dropna)
    with pd.option_context("compute.use_swisstable", True):
        result = ser.mode(dropna=dropna)
    tm.assert_series_equal(result, expected)


def _locations_class(dtype):
    return getattr(swisstable, _map_class(dtype).__name__[:-3] + "Locations")


class TestLocations:
    """Swiss*Locations: the table of an index engine"""

    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("n", [0, 1, 100, 40_000])
    def test_lookup(self, dtype, n):
        # NaN and 0 are the first two of spread_values
        values = spread_values(dtype, n + 2)[1:]
        if np.dtype(dtype).itemsize < 4:
            values = np.unique(values)
        n = len(values)
        table = _locations_class(dtype)(n)
        assert table.sizeof() == 0
        table.map_locations(values)
        assert len(table) == n
        assert table.sizeof() > 0

        target = np.concatenate([values[::-3], values[:5]])
        expected = np.concatenate([np.arange(n)[::-3], np.arange(n)[:5]])
        result = table.lookup(target)
        tm.assert_numpy_array_equal(result, expected.astype(np.intp))
        # Strides
        result = table.lookup(np.repeat(target, 2)[::2])
        tm.assert_numpy_array_equal(result, expected.astype(np.intp))

        if n and np.dtype(dtype).itemsize >= 4:
            assert table.get_item(values[n // 2]) == n // 2
            absent = np.array([3], dtype=dtype)
            tm.assert_numpy_array_equal(table.lookup(absent), np.array([-1]))
            with pytest.raises(KeyError, match="3"):
                table.get_item(absent[0])
        with pytest.raises(NotImplementedError, match="^$"):
            table.get_na()
        with pytest.raises(ValueError, match="only be called once"):
            table.map_locations(values)

    @pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
    def test_nan_is_a_key(self, dtype):
        values = np.array([1.5, np.nan, 3], dtype=dtype)
        table = _locations_class(dtype)()
        table.map_locations(values)
        assert len(table) == 3
        assert table.get_item(np.nan) == 1
        tm.assert_numpy_array_equal(
            table.lookup(values[::-1]), np.array([2, 1, 0], dtype=np.intp)
        )

    @pytest.mark.parametrize("dtype", INTS)
    def test_range_of_integers(self, dtype):
        # A small range gets an array; lookups may be anywhere outside of it
        info = np.iinfo(dtype)
        values = np.arange(100, 0, -1, dtype=dtype)
        table = _locations_class(dtype)(len(values))
        table.map_locations(values)
        target = np.array([info.min, 0, 1, 100, 101, info.max], dtype=dtype)
        expected = np.array([-1, -1, 99, 0, -1, -1], dtype=np.intp)
        tm.assert_numpy_array_equal(table.lookup(target), expected)
        assert table.get_item(100) == 0
        for key in [info.min, 0, 101, info.max]:
            with pytest.raises(KeyError, match=str(key)):
                table.get_item(key)

    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("step", [1, 100_003])
    def test_repeated_values(self, dtype, step):
        if np.dtype(dtype).itemsize < 4:
            step = 1
        values = (np.arange(90) % 40 * step).astype(dtype)
        table = _locations_class(dtype)(len(values))
        table.map_locations(values)
        assert len(table) == 40

    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("step", [1, 100_003])
    def test_mask(self, dtype, step):
        if np.dtype(dtype).itemsize < 4:
            step = 1
        values = (np.arange(50) * step).astype(dtype)
        mask = np.zeros(50, dtype=bool)
        table = _locations_class(dtype)(50, uses_mask=True)
        with pytest.raises(ValueError, match="differ in length"):
            _locations_class(dtype)(50, uses_mask=True).map_locations(values, mask[:3])
        mask[7] = True
        table.map_locations(values, mask)
        assert len(table) == 50
        assert table.get_na() == 7
        target_mask = np.array([False, True, False])
        result = table.lookup(values[[7, 3, 9]], target_mask)
        # The value under the mask of the index is not a key
        tm.assert_numpy_array_equal(result, np.array([-1, 7, 9], dtype=np.intp))
        with pytest.raises(ValueError, match="differ in length"):
            table.lookup(values, target_mask)

        without_na = _locations_class(dtype)(50, uses_mask=True)
        without_na.map_locations(values, np.zeros(50, dtype=bool))
        with pytest.raises(KeyError, match="NA"):
            without_na.get_na()
        result = without_na.lookup(values[[7, 3, 9]], target_mask)
        tm.assert_numpy_array_equal(result, np.array([7, -1, 9], dtype=np.intp))


@pytest.mark.parametrize(
    "dtype", [*DTYPES, "Int64", "Float32", "UInt8", "M8[ns]", "m8[ns]"]
)
@pytest.mark.parametrize("step", [1, 100_003])
@pytest.mark.parametrize("unique", [True, False])
def test_index_matches_khash(dtype, step, unique):
    if dtype.lower().endswith(("int8", "int16")):
        step = 1
    values = pd.Series(np.arange(60)[::-1] % (60 if unique else 40) * step)
    target = pd.Series([step, 7 * step, 3, 59 * step, 10**4])
    if dtype not in INTS:
        values = values.astype("float64" if dtype[0] not in "mM" else dtype)
        values[13] = np.nan if dtype.startswith("complex") else None
        target = target.astype(values.dtype)
        target[1] = values[13]
    if dtype.lower().endswith("int8"):
        target[4] = 101

    def func():
        # A new index each time: its engine keeps the table
        index = pd.Index(values.astype(dtype))
        other = pd.Index(target.astype(dtype))
        ser = pd.Series(np.arange(len(index)), index=index)
        key = index[5]
        result = [
            index.is_unique,
            index.get_indexer_for(other),
            index.get_loc(key),
            key in index,
            other[4] in index,
            index.isin(other),
            index.intersection(other),
            ser.reindex(other) if unique else ser.loc[[key]],
            ser.loc[key],
            index._engine.sizeof() > 0,
        ]
        for key in [other[4], 2.5, "a", None]:
            try:
                result.append(index.get_loc(key))
            except KeyError as err:
                result.append(str(err))
        return result

    with pd.option_context("compute.use_swisstable", False):
        expected = func()
    with pd.option_context("compute.use_swisstable", True):
        result = func()
    for left, right in zip(result, expected, strict=True):
        tm.assert_equal(left, right)
