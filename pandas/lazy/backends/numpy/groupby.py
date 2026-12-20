"""
NumPy GroupBy kernel implementations.

This module contains groupby aggregation operations.
"""

from __future__ import annotations

from typing import (
    Any,
    Literal,
)

import numpy as np

from pandas.lazy.backends import register_kernel

# Factorization and Grouping Utilities
# =============================================================================


@register_kernel("factorize", "numpy")
def factorize(arr: np.ndarray, sort: bool = False) -> tuple[np.ndarray, Any, int]:
    """
    Factorize a numpy array to integer codes.

    Uses pandas' Cython-based factorize for fast hash table lookups.

    Parameters
    ----------
    arr : np.ndarray
        Input array to factorize.
    sort : bool, default False
        Whether to sort the unique values.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, int]
        - codes: Integer codes as numpy array
        - uniques: Unique values as numpy array
        - n_uniques: Number of unique values
    """
    from pandas.core.algorithms import factorize as pd_factorize

    codes, uniques = pd_factorize(arr, sort=sort)
    return codes, uniques, len(uniques)


@register_kernel("get_group_index", "numpy")
def get_group_index(
    labels: list[np.ndarray],
    shape: tuple[int, ...],
    sort: bool = False,
    xnull: bool = True,
) -> np.ndarray:
    """
    Create a single group index from multiple label arrays.

    Combines multiple factorized arrays into a single compound index.
    Uses pandas' Cython implementation for speed.

    Parameters
    ----------
    labels : list[np.ndarray]
        List of integer label arrays (from factorize).
    shape : tuple[int, ...]
        Number of unique values in each label array.
    sort : bool, default False
        Whether to sort the resulting index.
    xnull : bool, default True
        Whether to exclude null labels.

    Returns
    -------
    np.ndarray
        Single integer array representing compound group index.
    """
    from pandas.core.sorting import get_group_index as pd_get_group_index

    return pd_get_group_index(labels=labels, shape=shape, sort=sort, xnull=xnull)


@register_kernel("duplicated", "numpy")
def duplicated(
    values: np.ndarray, keep: Literal["first", "last", False] = "first"
) -> np.ndarray:
    """
    Find duplicate values in an array.

    Uses pandas' Cython hash table for fast duplicate detection.

    Parameters
    ----------
    values : np.ndarray
        Input array to check for duplicates.
    keep : {'first', 'last', False}, default 'first'
        - 'first': Mark duplicates as True except for the first occurrence.
        - 'last': Mark duplicates as True except for the last occurrence.
        - False: Mark all duplicates as True.

    Returns
    -------
    np.ndarray
        Boolean array where True indicates a duplicate value.
    """
    from pandas.core.algorithms import duplicated as pd_duplicated

    return pd_duplicated(values, keep=keep)


# GroupBy / Aggregation Operations
# =============================================================================


def _numpy_groupby_aggregate(
    keys: np.ndarray,
    values: np.ndarray,
    agg_func: str,
    **kwargs: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Internal helper for grouped aggregation using numpy.

    Uses factorize to create group indices and then aggregates with numpy
    functions. For better performance on large datasets, consider pandas
    cython-based groupby or other optimized implementations.

    Parameters
    ----------
    keys : np.ndarray
        Array to group by.
    values : np.ndarray
        Array to aggregate.
    agg_func : str
        Aggregation function name.
    **kwargs
        Additional arguments for specific aggregations (e.g., ddof for std/var).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (unique_keys, aggregated_values)
    """
    # Get unique keys and indices using the factorize kernel
    codes, unique_keys, n_groups = factorize(keys)

    # pandas semantics: rows with missing group keys are dropped
    # (groupby dropna=True). factorize encodes missing keys as -1, which
    # would otherwise be interpreted as the last group by np.add.at etc.
    valid = codes >= 0
    if not valid.all():
        codes = codes[valid]
        values = values[valid]

    # pandas skipna semantics: float NaN values are missing and excluded
    # from every aggregation (sum/mean/count/min/max/std/var/first/last).
    if np.issubdtype(values.dtype, np.floating):
        nan_mask = np.isnan(values)
        if nan_mask.any():
            codes = codes[~nan_mask]
            values = values[~nan_mask]

    # Aggregation functions mapping
    result: np.ndarray
    if agg_func == "sum":
        # Use bincount for numeric sum (very fast)
        if np.issubdtype(values.dtype, np.floating):
            result = np.bincount(codes, weights=values, minlength=n_groups)
        else:
            # For integers, accumulate
            result = np.zeros(n_groups, dtype=values.dtype)
            np.add.at(result, codes, values)

    elif agg_func == "count":
        result = np.bincount(codes, minlength=n_groups)

    elif agg_func == "mean":
        sums = np.bincount(codes, weights=values.astype(float), minlength=n_groups)
        counts = np.bincount(codes, minlength=n_groups)
        # Empty groups divide 0/0 -> NaN (intended); silence the warning.
        with np.errstate(invalid="ignore", divide="ignore"):
            result = sums / counts

    elif agg_func == "min":
        result = np.empty(n_groups, dtype=values.dtype)
        result[:] = (
            np.iinfo(values.dtype).max
            if np.issubdtype(values.dtype, np.integer)
            else np.inf
        )
        np.minimum.at(result, codes, values)

    elif agg_func == "max":
        result = np.empty(n_groups, dtype=values.dtype)
        result[:] = (
            np.iinfo(values.dtype).min
            if np.issubdtype(values.dtype, np.integer)
            else -np.inf
        )
        np.maximum.at(result, codes, values)

    elif agg_func == "first":
        result = np.empty(n_groups, dtype=values.dtype)
        seen = np.zeros(n_groups, dtype=bool)
        for i, (code, val) in enumerate(zip(codes, values, strict=False)):
            if not seen[code]:
                result[code] = val
                seen[code] = True

    elif agg_func == "last":
        result = np.empty(n_groups, dtype=values.dtype)
        for code, val in zip(codes, values, strict=False):
            result[code] = val

    elif agg_func == "std":
        ddof = kwargs.get("ddof", 1)
        # Two-pass algorithm for numerical stability. Empty/single-element
        # groups divide by zero/negative -> NaN (intended); silence the warning.
        sums = np.bincount(codes, weights=values.astype(float), minlength=n_groups)
        counts = np.bincount(codes, minlength=n_groups)
        with np.errstate(invalid="ignore", divide="ignore"):
            means = sums / counts
            sq_devs = (values - means[codes]) ** 2
            sum_sq_devs = np.bincount(codes, weights=sq_devs, minlength=n_groups)
            result = np.sqrt(sum_sq_devs / (counts - ddof))

    elif agg_func == "var":
        ddof = kwargs.get("ddof", 1)
        sums = np.bincount(codes, weights=values.astype(float), minlength=n_groups)
        counts = np.bincount(codes, minlength=n_groups)
        with np.errstate(invalid="ignore", divide="ignore"):
            means = sums / counts
            sq_devs = (values - means[codes]) ** 2
            sum_sq_devs = np.bincount(codes, weights=sq_devs, minlength=n_groups)
            result = sum_sq_devs / (counts - ddof)

    elif agg_func == "median":
        # Exact per-group median. Arrow has no exact hash_median kernel (only
        # approximate t-digest), so this NumPy path computes it via pandas'
        # Cython grouped median; empty/all-NaN groups yield NaN.
        import pandas as pd

        medians = pd.Series(values).groupby(codes, sort=True).median()
        result = medians.reindex(np.arange(n_groups)).to_numpy()

    elif agg_func == "prod":
        result = np.ones(n_groups, dtype=values.dtype)
        np.multiply.at(result, codes, values)

    elif agg_func == "any":
        result = np.zeros(n_groups, dtype=bool)
        np.logical_or.at(result, codes, values.astype(bool))

    elif agg_func == "all":
        result = np.ones(n_groups, dtype=bool)
        np.logical_and.at(result, codes, values.astype(bool))

    elif agg_func in ("nunique", "n_unique"):
        # Vectorized count distinct per group using pandas-style hash approach:
        # 1. Factorize values to get unique value codes
        # 2. Create compound (group, value) index using get_group_index
        # 3. Find duplicates using hash table (duplicated)
        # 4. Count unique values per group with bincount
        #
        # This is ~18x faster than lexsort-based approach for large datasets
        value_codes, _, n_values = factorize(values)

        # Create compound index: unique integer for each (group, value) pair
        group_index = get_group_index([codes, value_codes], (n_groups, n_values))

        # Find duplicates using Cython hash table (much faster than sort)
        mask = duplicated(group_index)

        # Count unique values per group (only count first occurrence of each pair)
        result = np.bincount(codes[~mask], minlength=n_groups).astype(np.int64)

    else:
        raise NotImplementedError(f"Aggregation function '{agg_func}' not implemented")

    # A group whose every value was dropped as NaN has no rows here (only
    # possible for float data). For value-based aggregates it must be NaN, not
    # the min/max init sentinel, the std/var 0/-ddof artifact, or the
    # uninitialized np.empty memory used by first/last.
    if agg_func in ("min", "max", "std", "var", "first", "last") and np.issubdtype(
        values.dtype, np.floating
    ):
        empty = np.bincount(codes, minlength=n_groups) == 0
        if empty.any():
            result = np.asarray(result, dtype=float)
            result[empty] = np.nan

    return unique_keys, result


# =============================================================================
