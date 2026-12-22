"""
Rank within partitions (``col(v).rank().over(keys)``) in one sort.

Eager pandas sorts the rows by group and value (``lexsort``) and walks
them in Cython; the pandas evaluator does the same through ``groupby``.
Here the value is replaced by its dense code among the distinct values
(``np.unique``), so group and value pack into one int64 and a single
unstable sort orders the rows: ties need no stable order, since every
method below reads a whole run of equal (group, value) rows at once.
2M rows in 100,000 groups: 640 ms in eager, about 230 here.

The rules are eager's ``groupby(keys).rank(method, ascending,
na_option="keep")``: a row with a missing value, or a missing key, ranks
as missing; ``0.0`` and ``-0.0`` are one key and one value.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

if TYPE_CHECKING:
    from pandas.lazy.backends.types import ArrayLike

RANK_METHODS = ("min", "max", "average", "dense")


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


def _value_codes(arr: ArrayLike) -> tuple[np.ndarray, np.ndarray] | None:
    """(dense codes of the values in ascending order, valid mask)."""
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
            arr = arr.combine_chunks() if arr.num_chunks != 1 else arr.chunk(0)
        valid = np.asarray(arr.is_valid().to_numpy(zero_copy_only=False))
        if pa.types.is_temporal(t):
            arr = arr.cast(pa.int64()) if t.bit_width == 64 else arr.cast(pa.int32())
        zero = pa.scalar(False if pa.types.is_boolean(arr.type) else 0, arr.type)
        values = np.asarray(arr.fill_null(zero).to_numpy(zero_copy_only=False))
    elif isinstance(arr, np.ndarray) and arr.dtype.kind in "iufbmM":
        values = arr.view(np.int64) if arr.dtype.kind in "mM" else arr
        if arr.dtype.kind == "f":
            valid = ~np.isnan(arr)
        elif arr.dtype.kind in "mM":
            valid = ~np.isnat(arr)
        else:
            valid = np.ones(len(arr), dtype=bool)
    else:
        return None
    if values.dtype.kind == "f":
        values = values + 0.0  # -0.0 is 0.0
    kept = values if valid.all() else values[valid]
    _, inverse = np.unique(kept, return_inverse=True)
    codes = np.full(len(values), -1, dtype=np.int64)
    codes[valid] = inverse.reshape(-1)
    return codes, valid


def grouped_rank(
    values: ArrayLike,
    keys: list[ArrayLike],
    method: str = "min",
    ascending: bool = True,
) -> np.ndarray | None:
    """1-based float64 ranks of ``values`` within the groups of ``keys``
    (NaN where the value or a key is missing); None for a column type
    this does not cover."""
    if method not in RANK_METHODS:
        return None
    coded = _value_codes(values)
    if coded is None:
        return None
    vcodes, valid = coded
    n = len(vcodes)
    group = np.zeros(n, dtype=np.int64)
    span = 1
    for key in keys:
        found = _key_codes(key)
        if found is None:
            return None
        codes, k = found
        valid &= codes >= 0
        if span * max(k, 1) >= 1 << 40:
            return None
        group = group * max(k, 1) + np.maximum(codes, 0)
        span *= max(k, 1)
    n_values = int(vcodes.max()) + 1 if n and valid.any() else 1
    if not ascending:
        vcodes = n_values - 1 - vcodes
    if span * n_values >= 1 << 62:
        return None
    rows = np.flatnonzero(valid)
    composite = group[rows] * n_values + vcodes[rows]
    order = np.argsort(composite)
    rows = rows[order]
    sorted_key = composite[order]
    sorted_group = group[rows]
    m = len(rows)
    out = np.full(n, np.nan)
    if not m:
        return out
    new_run = np.empty(m, dtype=bool)
    new_run[0] = True
    np.not_equal(sorted_key[1:], sorted_key[:-1], out=new_run[1:])
    new_group = np.empty(m, dtype=bool)
    new_group[0] = True
    np.not_equal(sorted_group[1:], sorted_group[:-1], out=new_group[1:])
    run_id = np.cumsum(new_run) - 1
    position = np.arange(m)
    group_first = np.maximum.accumulate(np.where(new_group, position, 0))
    if method == "dense":
        first_run = run_id[group_first]
        ranks = (run_id - first_run + 1).astype(np.float64)
    else:
        run_first = np.flatnonzero(new_run)
        run_last = np.append(run_first[1:], m) - 1
        low = run_first[run_id] - group_first + 1
        high = run_last[run_id] - group_first + 1
        if method == "min":
            ranks = low.astype(np.float64)
        elif method == "max":
            ranks = high.astype(np.float64)
        else:
            ranks = (low + high) / 2.0
    out[rows] = ranks
    return out
