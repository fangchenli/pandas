"""
Rank within partitions (``col(v).rank().over(keys)``), a group at a time.

Eager pandas sorts all rows by group and value (``lexsort``) and walks them
in Cython. Here the rows are put next to those of their group first (a
counting sort on the group codes) and each group is sorted alone, on the
engine's threads (``rank_groups`` in ``lazy_rows.pyx``). A value stands as an
integer in the same order, so one sort serves every type.

The rules are eager's ``groupby(keys).rank(method, ascending,
na_option="keep")``: a row with a missing value, or a missing key, ranks
as missing; ``0.0`` and ``-0.0`` are one key and one value.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas.lazy.backends.arrow.chunks import one_chunk
from pandas.lazy.backends.numpy.grouped_window import partition_codes
from pandas.lazy.threads import (
    on_engine_thread,
    shared_pool,
    thread_count,
)

if TYPE_CHECKING:
    from pandas.lazy.backends.types import ArrayLike

# (in the order of the kernel's numbers for them)
RANK_METHODS = ("min", "max", "average", "dense")
_SIGN = np.uint64(1 << 63)
_PARALLEL_MIN_ROWS = 1 << 18


def _key_codes(arr: ArrayLike) -> tuple[np.ndarray, int] | None:
    """Dense int64 codes of one partition key, -1 where it is missing."""
    import pandas as pd

    if isinstance(arr, np.ndarray):
        if arr.dtype.kind not in "iufbmM":
            return None
        codes, uniques = pd.factorize(arr)  # -0.0 is 0.0, NaN / NaT are -1
        return codes.astype(np.int64, copy=False), len(uniques)
    if not isinstance(arr, (pa.Array, pa.ChunkedArray)):
        return None
    t = arr.type
    if not (
        pa.types.is_integer(t)
        or pa.types.is_floating(t)
        or pa.types.is_boolean(t)
        or pa.types.is_temporal(t)
        or pa.types.is_string(t)
        or pa.types.is_large_string(t)
    ):
        return None
    if pa.types.is_floating(t):
        arr = pc.add(arr, 0.0)  # Arrow hashes by bits: -0.0 + 0.0 is 0.0
        nan = pc.is_nan(arr)
        if pc.any(nan).as_py():
            arr = pc.if_else(nan, pa.scalar(None, type=t), arr)
    encoded = pc.dictionary_encode(arr)
    chunks = encoded.chunks if isinstance(encoded, pa.ChunkedArray) else [encoded]
    if not chunks:
        return np.empty(0, dtype=np.int64), 0
    # chunk dictionaries extend one memo table: indices are global codes
    codes = np.concatenate(
        [
            np.asarray(c.indices.fill_null(-1).to_numpy(zero_copy_only=False))
            for c in chunks
        ]
    ).astype(np.int64, copy=False)
    return codes, len(chunks[-1].dictionary)


def _order_keys(arr: ArrayLike) -> tuple[np.ndarray, np.ndarray | None] | None:
    """(uint64 integers in the order of the values, equal where they are;
    the valid mask, None when no value is missing)."""
    valid = None
    if isinstance(arr, (pa.Array, pa.ChunkedArray)):
        t = arr.type
        if not (
            pa.types.is_integer(t)
            or pa.types.is_floating(t)
            or pa.types.is_boolean(t)
            or pa.types.is_temporal(t)
        ):
            return None
        if isinstance(arr, pa.ChunkedArray):
            arr = one_chunk(arr)
        if arr.null_count:
            valid = np.asarray(arr.is_valid().to_numpy(zero_copy_only=False))
        if pa.types.is_temporal(t):
            arr = arr.cast(pa.int64()) if t.bit_width == 64 else arr.cast(pa.int32())
        if valid is not None:
            zero = pa.scalar(False if pa.types.is_boolean(arr.type) else 0, arr.type)
            arr = arr.fill_null(zero)
        values = np.asarray(arr.to_numpy(zero_copy_only=False))
        if values.dtype.kind == "f":
            # a NaN that is not missing ranks last, all with one another
            values = np.where(np.isnan(values), np.nan, values)
    elif isinstance(arr, np.ndarray) and arr.dtype.kind in "iufbmM":
        values = arr
        if arr.dtype.kind == "f":
            missing = np.isnan(arr)
        elif arr.dtype.kind in "mM":
            missing = np.isnat(arr)
            values = arr.view(np.int64)
        else:
            missing = None
        if missing is not None and missing.any():
            valid = ~missing
    else:
        return None
    if values.dtype.kind == "f":
        # the bits of a float order as integers do, but for the sign:
        # below zero they are turned over, above it the sign is set
        bits = (values.astype(np.float64, copy=False) + 0.0).view(np.int64)
        flip = (bits >> 63).view(np.uint64) | _SIGN
        return bits.view(np.uint64) ^ flip, valid
    if values.dtype.kind in "ub":
        return values.astype(np.uint64, copy=False), valid
    return values.astype(np.int64, copy=False).view(np.uint64) ^ _SIGN, valid


def _group_codes(keys: list[ArrayLike]) -> tuple[np.ndarray, int] | None:
    """The group of each row (-1 when a key is missing) and the number of
    codes there are; None for a key type not covered."""
    if all(isinstance(key, np.ndarray) for key in keys):
        found = partition_codes(keys)
        if found is not None:
            return found[0].view(np.int64), found[1]
    group = np.zeros(len(keys[0]), dtype=np.int64)
    missing = np.zeros(len(group), dtype=bool)
    span = 1
    for key in keys:
        coded = _key_codes(key)
        if coded is None:
            return None
        codes, k = coded
        missing |= codes < 0
        if span * max(k, 1) >= 1 << 40:
            return None
        group = group * max(k, 1) + np.maximum(codes, 0)
        span *= max(k, 1)
    group[missing] = -1
    if span > max(4 * len(group), 1 << 16):
        import pandas as pd

        codes, uniques = pd.factorize(group)
        span = len(uniques)
        group = np.where(missing, -1, codes)
    return group, span


def grouped_rank(
    values: ArrayLike,
    keys: list[ArrayLike],
    method: str = "min",
    ascending: bool = True,
) -> np.ndarray | None:
    """1-based float64 ranks of ``values`` within the groups of ``keys``
    (NaN where the value or a key is missing); None for a column type
    this does not cover."""
    from pandas._libs.lazy_rows import rank_groups

    if method not in RANK_METHODS:
        return None
    ordered = _order_keys(values)
    if ordered is None:
        return None
    order, valid = ordered
    n = len(order)
    out = np.full(n, np.nan)
    if not n:
        return out
    grouped = _group_codes(keys)
    if grouped is None:
        return None
    codes, n_groups = grouped
    if valid is not None:
        codes = np.where(valid, codes, -1)
    if not ascending:
        order = ~order
    kind = RANK_METHODS.index(method)
    order = np.ascontiguousarray(order)
    codes = np.ascontiguousarray(codes)
    n_tasks = 1
    if n >= _PARALLEL_MIN_ROWS and not on_engine_thread():
        n_tasks = min(thread_count(), n_groups)
    bounds = np.linspace(0, n_groups, n_tasks + 1).astype(np.int64)
    list(
        shared_pool("lazy-rank").map(
            lambda lo, hi: rank_groups(codes, order, kind, lo, hi, out),
            bounds[:-1].tolist(),
            bounds[1:].tolist(),
        )
    )
    return out
