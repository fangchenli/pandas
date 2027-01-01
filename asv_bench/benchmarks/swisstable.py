"""
Hash table operations with the option ``compute.use_swisstable`` on.

The same operations with khash, the default, are in algorithms.py,
hash_functions.py and series_methods.py.
"""

import numpy as np

import pandas as pd
from pandas import (
    DataFrame,
    Index,
    Series,
)


def _keys(dtype, n_distinct, keys):
    if dtype == "float64":
        return np.random.default_rng(0).standard_normal(n_distinct)
    # With "range" the integers are consecutive and get an array, with
    # "spread" they are far apart and get a Swiss table
    step = 1 if keys == "range" else 100_003
    return np.arange(n_distinct, dtype=dtype) * step


class SwissTable:
    params = [
        ["int64", "uint32", "float64"],
        ["range", "spread"],
        [1_000, 100_000],
        ["factorize", "unique", "duplicated", "value_counts", "mode"],
    ]
    param_names = ["dtype", "keys", "n_distinct", "method"]

    def setup(self, dtype, keys, n_distinct, method):
        if dtype == "float64" and keys == "range":
            raise NotImplementedError
        N = 10**6
        distinct = _keys(dtype, n_distinct, keys)
        rng = np.random.default_rng(1)
        self.ser = Series(distinct[rng.integers(0, n_distinct, N)])
        self.method = getattr(self.ser, method)
        pd.set_option("compute.use_swisstable", True)

    def teardown(self, dtype, keys, n_distinct, method):
        pd.reset_option("compute.use_swisstable")

    def time_method(self, dtype, keys, n_distinct, method):
        self.method()


class SwissTableIsin:
    params = [
        ["int64", "uint32", "float64"],
        ["range", "spread"],
        [100, 10_000, 1_000_000],
        ["half", "none"],
    ]
    param_names = ["dtype", "keys", "n_values", "found"]

    def setup(self, dtype, keys, n_values, found):
        if dtype == "float64" and keys == "range":
            raise NotImplementedError
        N = 10**6
        distinct = _keys(dtype, 2 * n_values, keys)
        rng = np.random.default_rng(1)
        self.values = distinct[:n_values]
        if found == "half":
            self.ser = Series(distinct[rng.integers(0, 2 * n_values, N)])
        else:
            self.ser = Series(distinct[rng.integers(n_values, 2 * n_values, N)])
        pd.set_option("compute.use_swisstable", True)

    def teardown(self, dtype, keys, n_values, found):
        pd.reset_option("compute.use_swisstable")

    def time_isin(self, dtype, keys, n_values, found):
        self.ser.isin(self.values)


class SwissTableMerge:
    params = [
        ["int64", "float64"],
        ["inner", "left", "outer"],
        [False, True],
    ]
    param_names = ["dtype", "how", "sort"]

    def setup(self, dtype, how, sort):
        N = 10**6
        distinct = _keys(dtype, 100_000, "spread")
        rng = np.random.default_rng(1)
        self.left = DataFrame({"key": distinct[rng.integers(0, 100_000, N)], "a": 1.0})
        self.right = DataFrame({"key": rng.permutation(distinct), "b": 2.0})
        self.right_repeated = DataFrame(
            {"key": distinct[rng.integers(0, 100_000, 100_000)], "b": 2.0}
        )
        pd.set_option("compute.use_swisstable", True)

    def teardown(self, dtype, how, sort):
        pd.reset_option("compute.use_swisstable")

    def time_merge_unique_right(self, dtype, how, sort):
        self.left.merge(self.right, on="key", how=how, sort=sort)

    def time_merge_repeated_right(self, dtype, how, sort):
        self.left.merge(self.right_repeated, on="key", how=how, sort=sort)


class SwissTableGroupbyTwoKeys:
    params = [[1_000, 500_000], [True, False]]
    param_names = ["n_groups", "sort"]

    def setup(self, n_groups, sort):
        N = 10**6
        rng = np.random.default_rng(1)
        per_key = int(n_groups**0.5)
        self.df = DataFrame(
            {
                "a": rng.integers(0, per_key, N) * 100_003,
                "b": rng.integers(0, per_key, N) * 100_003,
                "v": 1.0,
            }
        )
        pd.set_option("compute.use_swisstable", True)

    def teardown(self, n_groups, sort):
        pd.reset_option("compute.use_swisstable")

    def time_groupby_sum(self, n_groups, sort):
        self.df.groupby(["a", "b"], sort=sort)["v"].sum()


class SwissTableIndex:
    params = [
        ["int64", "float64"],
        ["range", "spread"],
        [1_000, 1_000_000],
    ]
    param_names = ["dtype", "keys", "n_targets"]

    def setup(self, dtype, keys, n_targets):
        if dtype == "float64" and keys == "range":
            raise NotImplementedError
        N = 10**6
        rng = np.random.default_rng(1)
        self.labels = rng.permutation(_keys(dtype, N, keys))
        self.index = Index(self.labels)
        self.targets = self.labels[rng.integers(0, N, n_targets)]
        pd.set_option("compute.use_swisstable", True)
        # Builds the lookup table of the index that is reused
        self.index.get_indexer(self.targets[:1])

    def teardown(self, dtype, keys, n_targets):
        pd.reset_option("compute.use_swisstable")

    def time_get_indexer_new_index(self, dtype, keys, n_targets):
        Index(self.labels).get_indexer(self.targets)

    def time_get_indexer(self, dtype, keys, n_targets):
        self.index.get_indexer(self.targets)
