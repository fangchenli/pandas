"""
Hash table operations with the option ``compute.use_swisstable`` on.

The same operations with khash, the default, are in algorithms.py,
hash_functions.py and series_methods.py.
"""

import numpy as np

import pandas as pd
from pandas import Series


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
        ["factorize", "unique", "duplicated", "value_counts"],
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
