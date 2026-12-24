"""
NumPy Join kernel implementations.

This module contains join operations (inner, left, right, outer, cross).

Uses vectorized factorize-based composite key creation for performance.
"""

from __future__ import annotations

import threading
from typing import (
    TYPE_CHECKING,
    Any,
    overload,
)

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas.lazy import engine_entry
from pandas.lazy.backends import (
    KernelUnavailable,
    dispatch_kernel,
    register_kernel,
)
from pandas.lazy.backends.convert import selection_to_arrow
from pandas.lazy.threads import (
    LazyPool,
    shared_pool,
    thread_count,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Sequence,
    )

    from pandas._typing import AnyArrayLike
    from pandas.api.extensions import ExtensionArray
    from pandas.lazy.backends.types import ArrayLike


# Join Operations
# =============================================================================


def _create_composite_key_vectorized(arrays: list[np.ndarray]) -> np.ndarray:
    """
    Create composite key codes from multiple arrays using vectorized factorize.

    This is O(n) per column with no Python loops over rows.

    Parameters
    ----------
    arrays : list[np.ndarray]
        Arrays to combine into composite keys.

    Returns
    -------
    np.ndarray
        Integer array of composite key codes.
    """
    if len(arrays) == 0:
        return np.array([], dtype=np.int64)

    n = len(arrays[0])
    if n == 0:
        return np.array([], dtype=np.int64)

    if len(arrays) == 1:
        # Single key - just factorize it
        codes, _, _ = dispatch_kernel("factorize", "numpy", arrays[0])
        return codes.astype(np.int64)

    # Multiple keys - create composite codes using factorize
    # Similar to groupby: code0 + code1*n0 + code2*n0*n1 + ...
    all_codes = []
    multipliers = []
    current_multiplier = 1

    for arr in arrays:
        codes, uniques, _ = dispatch_kernel("factorize", "numpy", arr)
        all_codes.append(codes)
        multipliers.append(current_multiplier)
        current_multiplier *= len(uniques) + 1  # +1 for potential -1 codes (NA)

    # Create composite codes vectorized
    composite = np.zeros(n, dtype=np.int64)
    for codes, mult in zip(all_codes, multipliers, strict=False):
        # Handle -1 codes (NA values) by shifting to positive
        shifted_codes = (codes + 1).astype(np.int64)
        composite += shifted_codes * mult

    return composite


def _key_for_indexer(arr: ArrayLike) -> np.ndarray | ExtensionArray:
    """
    Normalize a key column for pandas' join-indexer machinery.

    pandas' _factorize_keys handles NumPy arrays and ExtensionArrays;
    raw PyArrow arrays are wrapped zero-copy as ArrowExtensionArray so
    only the *key* columns ever interact with pandas — payload columns
    are gathered in their native format afterwards.
    """
    if isinstance(arr, (pa.Array, pa.ChunkedArray)):
        import pandas as pd

        chunked = pa.chunked_array([arr]) if isinstance(arr, pa.Array) else arr
        return pd.arrays.ArrowExtensionArray(chunked)
    return arr


def _get_join_indexers(
    left_keys: list[np.ndarray | ExtensionArray],
    right_keys: list[np.ndarray | ExtensionArray],
    join_type: str,
    *,
    n_left: int,
    n_right: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute (left_indices, right_indices) via pandas' Cython hash join.

    -1 in an indexer means "no match" (missing row). pandas may return
    None for an indexer to mean "all rows in original order"; that is
    normalized to an explicit arange here.
    """
    from pandas.core.reshape.merge import get_join_indexers

    left_idx, right_idx = get_join_indexers(
        left_keys,
        right_keys,
        sort=False,
        how=join_type,  # type: ignore[arg-type]
    )
    if left_idx is None:
        left_idx = np.arange(n_left, dtype=np.intp)
    if right_idx is None:
        right_idx = np.arange(n_right, dtype=np.intp)
    return left_idx, right_idx


@register_kernel("hash_join", "numpy")
def numpy_hash_join(
    left_arrays: dict[str, np.ndarray],
    right_arrays: dict[str, np.ndarray],
    *,
    keys: list[str] | None = None,
    left_keys: list[str] | None = None,
    right_keys: list[str] | None = None,
    join_type: str = "inner",
    left_suffix: str = "",
    right_suffix: str = "_right",
) -> dict[str, np.ndarray]:
    """
    Perform a hash join between two sets of NumPy arrays.

    Uses vectorized factorize-based key matching for performance.

    Parameters
    ----------
    left_arrays : dict[str, np.ndarray]
        Left table as dict of column name to array.
    right_arrays : dict[str, np.ndarray]
        Right table as dict of column name to array.
    keys : list[str] or None
        Column names to join on (used for both tables).
    left_keys : list[str] or None
        Column names from left table to join on.
    right_keys : list[str] or None
        Column names from right table to join on.
    join_type : str, default "inner"
        Type of join: "inner", "left", "right", "outer".
    left_suffix : str, default ""
        Suffix to add to left column names for disambiguation.
    right_suffix : str, default "_right"
        Suffix to add to right column names for disambiguation.

    Returns
    -------
    dict[str, np.ndarray]
        Result of the join operation.
    """
    # Determine keys
    if keys is not None:
        left_key_cols = keys
        right_key_cols = keys
    else:
        left_key_cols = left_keys or []
        right_key_cols = right_keys or []

    # Compute join indexers with pandas' Cython merge machinery — the
    # same code path eager pd.merge uses. This replaced a pure-NumPy
    # factorize/searchsorted implementation that was ~6x slower at
    # 1M x 100K rows, and it makes row-order and NaN-key semantics match
    # the eager evaluator by construction.
    left_indices, right_indices = _get_join_indexers(
        [_key_for_indexer(left_arrays[k]) for k in left_key_cols],
        [_key_for_indexer(right_arrays[k]) for k in right_key_cols],
        join_type,
        n_left=len(next(iter(left_arrays.values()))) if left_arrays else 0,
        n_right=len(next(iter(right_arrays.values()))) if right_arrays else 0,
    )

    # Build result arrays
    result = {}

    # Determine column name handling
    left_cols = set(left_arrays.keys())
    right_cols = set(right_arrays.keys())
    common_cols = left_cols & right_cols - set(left_key_cols)

    # Add left columns
    for col, arr in left_arrays.items():
        out_col = col
        if col in common_cols:
            out_col = col + left_suffix

        if col in left_key_cols:
            # Key column - coalesce from left and right for outer join
            result_arr = _take_key_column_coalesced(
                arr,
                left_indices,
                right_arrays.get(col, None) if col in right_key_cols else None,
                right_indices,
            )
            result[col] = result_arr
        else:
            # Non-key column from left
            result_arr = _take_with_missing(arr, left_indices)
            result[out_col] = result_arr

    # Add right columns (excluding key columns)
    for col, arr in right_arrays.items():
        if col in right_key_cols:
            continue  # Skip key columns (already included from left)

        out_col = col
        if col in common_cols:
            out_col = col + right_suffix

        result_arr = _take_with_missing(arr, right_indices)
        result[out_col] = result_arr

    return result


def _take_key_column_coalesced(
    left_arr: np.ndarray,
    left_indices: np.ndarray,
    right_arr: np.ndarray | None,
    right_indices: np.ndarray,
) -> np.ndarray:
    """
    Take key column values, coalescing from right when left is missing.

    This is vectorized - no Python loops.
    """

    left_is_arrow = isinstance(left_arr, (pa.Array, pa.ChunkedArray))
    right_is_arrow = isinstance(right_arr, (pa.Array, pa.ChunkedArray))
    if left_is_arrow or right_is_arrow:
        if right_arr is None or not (np.asarray(left_indices) < 0).any():
            # every row has a left key (inner/left joins): nothing to coalesce
            return _take_with_missing(left_arr, left_indices)
        if not (left_is_arrow and right_is_arrow):
            raise KernelUnavailable("join key coalesce across NumPy/Arrow keys")
        # coalesce in Arrow: left value, else the right value
        taken_left: Any = _take_with_missing(left_arr, left_indices)
        taken_right: Any = _take_with_missing(right_arr, right_indices)
        if taken_right.type != taken_left.type:
            raise KernelUnavailable("join key coalesce across Arrow types")
        return pc.coalesce(taken_left, taken_right)

    n = len(left_indices)
    if n == 0:
        return np.array([], dtype=left_arr.dtype)

    # Start with left values where available
    left_valid = left_indices >= 0
    right_valid = right_indices >= 0

    # Check if we have any missing values
    all_left_valid = left_valid.all()
    if all_left_valid:
        # No missing values - simple take, preserve dtype
        return left_arr[left_indices]

    # Has missing values - need to handle NaN/None
    if np.issubdtype(left_arr.dtype, np.floating):
        result = np.full(n, np.nan, dtype=left_arr.dtype)
    elif np.issubdtype(left_arr.dtype, np.integer):
        # Need float to handle NaN
        result = np.full(n, np.nan, dtype=np.float64)
    else:
        result = np.empty(n, dtype=object)
        result[:] = None

    # Fill from left where valid
    result[left_valid] = left_arr[left_indices[left_valid]]

    # Fill from right where left is missing but right is valid
    if right_arr is not None:
        need_right = ~left_valid & right_valid
        result[need_right] = right_arr[right_indices[need_right]]

    return result


def _take_with_missing(arr: ArrayLike, indices: np.ndarray) -> ArrayLike:
    """
    Take elements from array, handling -1 as missing.

    Arrow arrays are gathered natively with pc.take (missing indices
    become nulls) so payload columns never round-trip through NumPy
    object arrays.

    Parameters
    ----------
    arr : np.ndarray, pa.Array, or pa.ChunkedArray
        Source array.
    indices : np.ndarray
        Indices to take (-1 means missing).

    Returns
    -------
    Array of the same backend with NaN/None/null for missing values.
    """
    if isinstance(arr, (pa.Array, pa.ChunkedArray)):
        # -1 indices become nulls via the mask; Arrow take maps null
        # indices to null output values

        pa_indices = selection_to_arrow(pa.array(indices, mask=indices < 0))
        return pc.take(arr, pa_indices)

    mask = indices >= 0
    has_missing = not mask.all()

    if not has_missing:
        # No missing values - simple take, preserve dtype
        return arr[indices]

    # Has missing values - need to handle NaN/None
    if np.issubdtype(arr.dtype, np.floating):
        result = np.empty(len(indices), dtype=arr.dtype)
        result[mask] = arr[indices[mask]]
        result[~mask] = np.nan
    elif np.issubdtype(arr.dtype, np.integer):
        # Convert to float to handle NaN
        result = np.empty(len(indices), dtype=np.float64)
        result[mask] = arr[indices[mask]]
        result[~mask] = np.nan
    else:
        # Object dtype
        result = np.empty(len(indices), dtype=object)
        result[mask] = arr[indices[mask]]
        result[~mask] = None

    return result


# =============================================================================
# Semi and Anti Joins
# =============================================================================


@register_kernel("ismember", "numpy")
def ismember(
    left_arr: np.ndarray,
    right_arr: np.ndarray,
) -> np.ndarray:
    """
    Return boolean mask indicating which left elements exist in right.

    Uses pandas' Cython hashtable.ismember for O(1) lookup per element.
    Falls back to np.isin for unsupported dtypes.

    Parameters
    ----------
    left_arr : np.ndarray
        Values to check membership for.
    right_arr : np.ndarray
        Values to check membership against.

    Returns
    -------
    np.ndarray[bool]
        Boolean mask of same length as left_arr.
    """
    from pandas._libs import hashtable as htable

    if len(left_arr) == 0:
        return np.array([], dtype=np.bool_)

    if len(right_arr) == 0:
        return np.zeros(len(left_arr), dtype=np.bool_)

    # Ensure contiguous arrays
    left_arr = np.ascontiguousarray(left_arr)
    right_arr = np.ascontiguousarray(right_arr)

    # htable.ismember supports: int8/16/32/64, uint8/16/32/64,
    # float32/64, complex64/128, object
    if left_arr.dtype != right_arr.dtype and all(
        arr.dtype.kind in "iufb" for arr in (left_arr, right_arr)
    ):
        # as a merge compares them: an int64 key that an outer join gave
        # missing values is float64
        common = np.result_type(left_arr, right_arr)
        left_arr, right_arr = left_arr.astype(common), right_arr.astype(common)
    elif left_arr.dtype.kind in "mM" and left_arr.dtype.kind == right_arr.dtype.kind:
        # (as integers, for the table, and since NaT is not equal to NaT)
        common = np.result_type(left_arr, right_arr)
        left_arr = left_arr.astype(common, copy=False).view("i8")
        right_arr = right_arr.astype(common, copy=False).view("i8")
    try:
        return htable.ismember(left_arr, right_arr)
    except TypeError:
        # Fallback for unsupported dtypes (e.g., strings in some cases)
        return np.isin(left_arr, right_arr)


# Keep the old name as an alias for internal use
_ismember_mask = ismember


def _semi_join_single_key(
    left_arr: np.ndarray,
    right_arr: np.ndarray,
) -> np.ndarray:
    """
    Semi join on a single key column using ismember.

    Returns indices of left rows that have a match in right.
    """
    mask = _ismember_mask(left_arr, right_arr)
    return np.where(mask)[0].astype(np.intp)


def _anti_join_single_key(
    left_arr: np.ndarray,
    right_arr: np.ndarray,
) -> np.ndarray:
    """
    Anti join on a single key column using ismember.

    Returns indices of left rows that have NO match in right.
    """
    mask = _ismember_mask(left_arr, right_arr)
    return np.where(~mask)[0].astype(np.intp)


def _semi_join_composite_key(
    left_key_arrays: list[np.ndarray],
    right_key_arrays: list[np.ndarray],
) -> np.ndarray:
    """
    Semi join on composite (multi-column) keys.

    Creates composite key codes via factorize, then uses ismember.
    """
    if not left_key_arrays or not right_key_arrays:
        return np.array([], dtype=np.intp)

    n_left = len(left_key_arrays[0])
    if n_left == 0:
        return np.array([], dtype=np.intp)

    n_right = len(right_key_arrays[0])
    if n_right == 0:
        return np.array([], dtype=np.intp)

    # Concatenate and factorize to get consistent codes
    combined_arrays = []
    for left_arr, right_arr in zip(left_key_arrays, right_key_arrays, strict=False):
        combined_arrays.append(np.concatenate([left_arr, right_arr]))

    combined_codes = _create_composite_key_vectorized(combined_arrays)
    left_codes = combined_codes[:n_left]
    right_codes = combined_codes[n_left:]

    # Use ismember on the codes (int64)
    mask = _ismember_mask(left_codes, right_codes)
    return np.where(mask)[0].astype(np.intp)


def _anti_join_composite_key(
    left_key_arrays: list[np.ndarray],
    right_key_arrays: list[np.ndarray],
) -> np.ndarray:
    """
    Anti join on composite (multi-column) keys.

    Creates composite key codes via factorize, then uses ismember.
    """
    if not left_key_arrays:
        return np.array([], dtype=np.intp)

    n_left = len(left_key_arrays[0])
    if n_left == 0:
        return np.array([], dtype=np.intp)

    if not right_key_arrays or len(right_key_arrays[0]) == 0:
        # No right keys - all left rows don't match
        return np.arange(n_left, dtype=np.intp)

    # Concatenate and factorize to get consistent codes
    combined_arrays = []
    for left_arr, right_arr in zip(left_key_arrays, right_key_arrays, strict=False):
        combined_arrays.append(np.concatenate([left_arr, right_arr]))

    combined_codes = _create_composite_key_vectorized(combined_arrays)
    left_codes = combined_codes[:n_left]
    right_codes = combined_codes[len(left_key_arrays[0]) :]

    # Use ismember on the codes (int64)
    mask = _ismember_mask(left_codes, right_codes)
    return np.where(~mask)[0].astype(np.intp)


@register_kernel("semi_join", "numpy")
def numpy_semi_join(
    left_arrays: dict[str, np.ndarray],
    right_arrays: dict[str, np.ndarray],
    *,
    keys: list[str] | None = None,
    left_keys: list[str] | None = None,
    right_keys: list[str] | None = None,
) -> dict[str, np.ndarray]:
    """
    Perform a left semi join - return left rows that exist in right.

    Semi join is useful for filtering (EXISTS subquery equivalent).
    Only returns columns from the left table.

    Uses pandas' Cython hashtable for O(n+m) performance.

    Parameters
    ----------
    left_arrays : dict[str, np.ndarray]
        Left table as dict of column name to array.
    right_arrays : dict[str, np.ndarray]
        Right table as dict of column name to array.
    keys : list[str] or None
        Column names to join on (used for both tables).
    left_keys : list[str] or None
        Column names from left table to join on.
    right_keys : list[str] or None
        Column names from right table to join on.

    Returns
    -------
    dict[str, np.ndarray]
        Left rows that have a match in right.
    """
    # Determine keys
    if keys is not None:
        left_key_cols = keys
        right_key_cols = keys
    else:
        left_key_cols = left_keys or []
        right_key_cols = right_keys or []

    # Get key arrays
    left_key_arrays = [left_arrays[k] for k in left_key_cols]
    right_key_arrays = [right_arrays[k] for k in right_key_cols]

    # Choose optimal path based on number of keys
    if len(left_key_cols) == 1:
        # Single key - use direct ismember (fastest path)
        left_indices = _semi_join_single_key(left_key_arrays[0], right_key_arrays[0])
    else:
        # Multiple keys - use composite key approach
        left_indices = _semi_join_composite_key(left_key_arrays, right_key_arrays)

    # Build result - only left columns
    result = {}
    for col, arr in left_arrays.items():
        result[col] = arr[left_indices]

    return result


@register_kernel("anti_join", "numpy")
def numpy_anti_join(
    left_arrays: dict[str, np.ndarray],
    right_arrays: dict[str, np.ndarray],
    *,
    keys: list[str] | None = None,
    left_keys: list[str] | None = None,
    right_keys: list[str] | None = None,
) -> dict[str, np.ndarray]:
    """
    Perform a left anti join - return left rows that do NOT exist in right.

    Anti join is useful for filtering (NOT EXISTS subquery equivalent).
    Only returns columns from the left table.

    Uses pandas' Cython hashtable for O(n+m) performance.

    Parameters
    ----------
    left_arrays : dict[str, np.ndarray]
        Left table as dict of column name to array.
    right_arrays : dict[str, np.ndarray]
        Right table as dict of column name to array.
    keys : list[str] or None
        Column names to join on (used for both tables).
    left_keys : list[str] or None
        Column names from left table to join on.
    right_keys : list[str] or None
        Column names from right table to join on.

    Returns
    -------
    dict[str, np.ndarray]
        Left rows that have no match in right.
    """
    # Determine keys
    if keys is not None:
        left_key_cols = keys
        right_key_cols = keys
    else:
        left_key_cols = left_keys or []
        right_key_cols = right_keys or []

    # Get key arrays
    left_key_arrays = [left_arrays[k] for k in left_key_cols]
    right_key_arrays = [right_arrays[k] for k in right_key_cols]

    # Choose optimal path based on number of keys
    if len(left_key_cols) == 1:
        # Single key - use direct ismember (fastest path)
        left_indices = _anti_join_single_key(left_key_arrays[0], right_key_arrays[0])
    else:
        # Multiple keys - use composite key approach
        left_indices = _anti_join_composite_key(left_key_arrays, right_key_arrays)

    # Build result - only left columns
    result = {}
    for col, arr in left_arrays.items():
        result[col] = arr[left_indices]

    return result


# =============================================================================


# =============================================================================
# Cython single-pass hash join driver (pandas._libs.lazy_join)
# =============================================================================

# Probe rows below this run single-threaded (thread-pool overhead dominates).
PARALLEL_JOIN_MIN_ROWS = 500_000


# Direct-address joins: a build side with unique keys whose range is at most
# this many slots per build row (or under the floor) is joined through a
# position array instead of a hash table. TPC-H primary keys are dense, so
# every PK-FK join qualifies.
_DENSE_JOIN_SLOTS_PER_ROW = 32
_DENSE_JOIN_MIN_SLOTS = 1 << 22
_DENSE_JOIN_MAX_SLOTS = 1 << 28
_BAIL = object()


def join_pool() -> LazyPool:
    """One persistent pool for the join kernels' chunk tasks (all leaf
    tasks: nothing waits on this pool from inside it). A pool per call
    cost ~1 ms of thread start-up for each build and probe."""
    return shared_pool("lazy-join")


# Position arrays are scratch: built, probed and dropped inside one join.
# A fresh array is page-faulted in on every join (24 MB for TPC-H order
# keys at SF-1: ~5 ms of kernel time; 240 MB at SF-10: 58K faults and
# 0.2-0.5 s of kernel time over the threads), so a few are kept for the
# next join, up to _POS_SCRATCH_MAX_BYTES together.
_POS_SCRATCH: list[Any] = []
_POS_SCRATCH_LOCK = threading.Lock()
_POS_SCRATCH_MAX_SLOTS = 1 << 26  # 256 MB of int32 each
_POS_SCRATCH_MAX_BYTES = 1 << 29


# A position array this short is cheap to allocate and stays out of the pool
# (it would otherwise take a long buffer a later, longer build needs).
_POS_SCRATCH_MIN_SLOTS = 1 << 18
_POS_SCRATCH_KEEP = 4


def take_pos(span: int) -> np.ndarray:
    if span >= _POS_SCRATCH_MIN_SLOTS:
        with _POS_SCRATCH_LOCK:
            fits = [i for i, buf in enumerate(_POS_SCRATCH) if len(buf) >= span]
            if fits:
                # the shortest that fits: a query's joins build several
                # tables at once
                best = min(fits, key=lambda i: len(_POS_SCRATCH[i]))
                return _POS_SCRATCH.pop(best)
    return np.empty(span, dtype=np.int32)


def give_pos(buf: np.ndarray) -> None:
    if len(buf) > _POS_SCRATCH_MAX_SLOTS or len(buf) < _POS_SCRATCH_MIN_SLOTS:
        return
    with _POS_SCRATCH_LOCK:
        _POS_SCRATCH.append(buf)
        # the shortest go first: over the count, then over the bytes
        _POS_SCRATCH.sort(key=len, reverse=True)
        del _POS_SCRATCH[_POS_SCRATCH_KEEP:]
        while len(_POS_SCRATCH) > 1 and (
            sum(b.nbytes for b in _POS_SCRATCH) > _POS_SCRATCH_MAX_BYTES
        ):
            _POS_SCRATCH.pop()


def _dense_build(keys: np.ndarray, kmin: int, pos: np.ndarray) -> bool:
    """Fill ``pos[key - kmin] = row`` (-1 = absent) for a build side whose
    keys all lie in ``[kmin, kmin + len(pos))``; False on a repeated key.
    Large builds are split by slot range across threads (each thread fills
    and scatters only its own slots; a serial build of 1.3M keys into a
    6M-slot array is ~5 ms)."""

    from pandas._libs.lazy_join import dense_build_range_i8

    span = len(pos)
    n_threads = thread_count()
    if len(keys) < PARALLEL_JOIN_MIN_ROWS or n_threads == 1:
        return not dense_build_range_i8(keys, kmin, 0, span, pos)

    bounds = np.linspace(0, span, n_threads + 1).astype(np.int64)
    ranges = [
        (int(bounds[i]), int(bounds[i + 1]))
        for i in range(n_threads)
        if bounds[i] < bounds[i + 1]
    ]
    ex = join_pool()
    dups = list(
        ex.map(lambda r: dense_build_range_i8(keys, kmin, r[0], r[1], pos), ranges)
    )
    return not any(dups)


def dense_unique_join(
    left_keys: np.ndarray, right_keys: np.ndarray, max_hit_fraction: float | None
) -> Any:
    """Inner join through a key -> row position array, or ``None``.

    Applies when the build (right) keys are unique and span a small range.
    Build is one fused scatter with duplicate detection and the probe one
    fused bounds-check-and-load pass per chunk (``pandas._libs.lazy_join``
    dense kernels, ``nogil``), run on threads, so output stays
    left-row-major exactly like the hash kernel. Returns ``_BAIL`` when
    the sampled hit rate exceeds ``max_hit_fraction``.
    """
    n_right = len(right_keys)
    kmin = int(right_keys.min())
    kmax = int(right_keys.max())
    span = kmax - kmin + 1
    limit = min(
        _DENSE_JOIN_MAX_SLOTS,
        max(_DENSE_JOIN_MIN_SLOTS, _DENSE_JOIN_SLOTS_PER_ROW * n_right),
    )
    if span > limit or n_right >= 2**31 - 1:
        return None
    scratch = take_pos(span)
    try:
        pos = scratch[:span]
        if not _dense_build(
            np.ascontiguousarray(right_keys, dtype=np.int64), kmin, pos
        ):
            return None  # duplicate build keys: CSR hash table handles fan-out
        return _dense_probe(left_keys, pos, kmin, max_hit_fraction)
    finally:
        give_pos(scratch)


def _dense_probe(
    left_keys: np.ndarray, pos: np.ndarray, kmin: int, max_hit_fraction: float | None
) -> Any:
    """Probe ``left_keys`` against a built position array (see
    ``dense_unique_join``)."""
    from pandas._libs.lazy_join import (
        dense_probe_chunk,
        dense_probe_count,
    )

    left_keys = np.ascontiguousarray(left_keys, dtype=np.int64)

    def probe(lo: Any, hi: Any) -> tuple[np.ndarray, np.ndarray]:
        out_l = np.empty(hi - lo, dtype=np.int64)
        out_r = np.empty(hi - lo, dtype=np.int64)
        n = dense_probe_chunk(left_keys, lo, hi, pos, kmin, out_l, out_r)
        return out_l[:n], out_r[:n]

    n_left = len(left_keys)
    if max_hit_fraction is not None and n_left > 200_000:
        step = max(1, n_left // 65_536)
        samp = np.ascontiguousarray(left_keys[::step])
        est = dense_probe_count(samp, pos, kmin) / len(samp)
        if est > max_hit_fraction:
            return _BAIL

    n_threads = thread_count()
    if n_left < PARALLEL_JOIN_MIN_ROWS or n_threads == 1:
        return probe(0, n_left)

    bounds = np.linspace(0, n_left, n_threads + 1).astype(np.int64)
    spans = [
        (int(bounds[i]), int(bounds[i + 1]))
        for i in range(n_threads)
        if bounds[i] < bounds[i + 1]
    ]
    ex = join_pool()
    parts = list(ex.map(lambda s: probe(*s), spans))
    return _parallel_concat_pairs(parts, ex)


def _parallel_concat_pairs(
    parts: list[tuple[np.ndarray, np.ndarray]], ex: LazyPool
) -> tuple[np.ndarray, np.ndarray]:
    """``(concat(lefts), concat(rights))`` of per-chunk ``(left, right)``
    index pairs, each chunk copied into its slice on ``ex``'s threads (a
    serial concatenate of two multi-million-row outputs costs 3-5 ms)."""
    sizes = [len(p[0]) for p in parts]
    offs = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    out_l = np.empty(int(offs[-1]), dtype=np.int64)
    out_r = np.empty(int(offs[-1]), dtype=np.int64)

    def copy(i: int) -> None:
        lo, hi = int(offs[i]), int(offs[i + 1])
        out_l[lo:hi] = parts[i][0]
        out_r[lo:hi] = parts[i][1]

    list(ex.map(copy, range(len(parts))))
    return out_l, out_r


# A probe side this many times the build side is first screened against a
# byte table over the build keys' range, and only the hits are probed: a
# hash probe that misses costs ~25 ns, a table lookup under 1 (q12: 1.5M
# orders against the 31K lineitem rows a filter kept, 15 ms -> 3).
_PRESCREEN_RATIO = 8
_PRESCREEN_MIN_ROWS = 200_000
_PRESCREEN_MAX_SPAN = 1 << 27
_PRESCREEN_MAX_HIT = 0.25


def members_in_pandas(
    left: Sequence[AnyArrayLike], right: Sequence[AnyArrayLike]
) -> np.ndarray:
    """Which rows of the key columns ``left`` are among those of ``right``,
    by eager pandas. Missing keys match each other, as in ``pd.merge``."""
    import pandas as pd

    if len(left) > 1:
        return pd.MultiIndex.from_arrays(left).isin(pd.MultiIndex.from_arrays(right))
    asked, present = (pd.Series(keys[0], copy=False) for keys in (left, right))
    member = np.array(asked.isin(present), dtype=bool)
    # (``isin`` of a nullable integer finds no missing value)
    if present.isna().any():
        member |= np.asarray(asked.isna(), dtype=bool)
    return member


class KeyMembers:
    """The integer keys of a table as a byte per value between the least
    and the greatest: whether a key is there is one read. The keys can be
    marked piece by piece (``mark``), and probed as often as wanted."""

    def __init__(self, low: int, span: int) -> None:
        self.low = low
        # whether a missing key was among them (noted by who marks them)
        self.missing = False
        self.table = np.zeros(span, dtype=np.uint8)

    @classmethod
    def of(cls, present: np.ndarray, max_span: int) -> KeyMembers | None:
        """Those of ``present`` (NumPy integers, at least one); None when
        they are more than ``max_span`` apart."""
        low, high = int(present.min()), int(present.max())
        if high - low + 1 > max_span or high > np.iinfo(np.int64).max:
            # (uint64 keys past the int64 range: the kernel reads int64)
            return None
        members = cls(low, high - low + 1)
        members.table[present - low] = 1
        return members

    def mark(self, keys: np.ndarray) -> None:
        """Add ``keys``, all of them inside the range."""
        from pandas._libs.lazy_morsel import member_build_range

        keys = np.ascontiguousarray(keys, dtype=np.int64)
        # (threads that meet in a slot both write a 1)
        by_slices(
            len(keys),
            lambda lo, hi: member_build_range(
                keys[lo:hi], self.low, 0, len(self.table), self.table, False
            ),
        )

    def keys(self) -> np.ndarray:
        """Each key there once, in order."""
        return np.flatnonzero(self.table) + self.low

    @property
    def outside(self) -> int:
        """A value that is not in the range."""
        if self.low > np.iinfo(np.int64).min:
            return self.low - 1
        return self.low + len(self.table)

    def few_among(self, keys: np.ndarray, share: float) -> bool:
        """Whether at most ``share`` of a sample of ``keys`` are there."""
        sample = keys[:: max(len(keys) // 4096, 1)].astype(np.int64) - self.low
        inside = sample[(sample >= 0) & (sample < len(self.table))]
        return bool(np.count_nonzero(self.table[inside]) <= share * len(sample))

    def mask(self, keys: np.ndarray) -> np.ndarray:
        """Bool mask of the ``keys`` rows whose value is there."""
        from pandas._libs.lazy_join import dense_member_chunk

        keys = np.ascontiguousarray(keys, dtype=np.int64)
        out = np.empty(len(keys), dtype=np.uint8)
        by_slices(
            len(keys),
            lambda lo, hi: dense_member_chunk(keys, lo, hi, self.low, self.table, out),
        )
        return out.view(bool)


def by_slices(n: int, run: Callable[[int, int], object]) -> None:
    """``run(lo, hi)`` over ``n`` rows, a slice for each thread."""
    step = max(-(-n // thread_count()), 1)
    list(join_pool().map(lambda lo: run(lo, min(lo + step, n)), range(0, n, step)))


def key_member_mask(
    keys: np.ndarray,
    present: np.ndarray,
    max_span: int,
    max_hit: float | None = None,
) -> np.ndarray | None:
    """Bool mask of the ``keys`` rows whose value occurs in ``present``
    (both NumPy integers), through a byte table over ``present``'s range.
    None when that range is wider than ``max_span``, or a sample of
    ``keys`` hits more often than ``max_hit``."""

    if not len(present):
        return np.zeros(len(keys), dtype=bool)
    members = KeyMembers.of(present, max_span)
    if members is None:
        return None
    if (
        max_hit is not None
        and len(keys) > 65_536
        and not members.few_among(keys, max_hit)
    ):
        return None
    return members.mask(keys)


_SORTED_PROBE_MIN_ROWS = 20_000
_INCREASING_CHUNK_ROWS = 1_000_000


def _strictly_increasing(keys: np.ndarray) -> bool:
    """Whether each of the contiguous int64 ``keys`` exceeds the one before
    it, checked in row chunks side by side."""
    from pandas._libs.lazy_groupby import strictly_increasing

    n = len(keys)
    n_chunks = min(thread_count(), n // _INCREASING_CHUNK_ROWS)
    if n_chunks < 2:
        return bool(strictly_increasing(keys, 0, n))
    step = (n + n_chunks - 1) // n_chunks
    checks = join_pool().map(
        lambda lo: strictly_increasing(keys, lo, min(n, lo + step + 1)),
        range(0, n - 1, step),
    )
    return all(list(checks))


def _sorted_unique_join(
    left_keys: np.ndarray, right_keys: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """Inner join indexers when the (much larger) left keys are strictly
    increasing, as a primary key usually is: each right key is looked up by
    binary search, so the left side is read once (the order check) and no
    table over it is built. None when the left keys are not in that order.

    TPC-H q12 at SF-10 (15M orders, 311K kept lineitems): the byte table
    over the order keys' range and the probe of its hits took 44 ms on one
    core."""
    if not (
        left_keys.dtype == np.int64
        and right_keys.dtype == np.int64
        and left_keys.flags.c_contiguous
        and _strictly_increasing(left_keys)
    ):
        return None
    n_left, n_right = len(left_keys), len(right_keys)
    step = n_right

    def search(lo: int) -> np.ndarray:
        return left_keys.searchsorted(right_keys[lo : lo + step])

    if n_right >= _SORTED_PROBE_MIN_ROWS and thread_count() > 1:
        step = max(-(-n_right // thread_count()), 1)
        pos = np.concatenate(list(join_pool().map(search, range(0, n_right, step))))
    else:
        pos = search(0)
    np.minimum(pos, n_left - 1, out=pos)
    hit = left_keys[pos] == right_keys
    if hit.all():
        right_idx = np.arange(n_right, dtype=np.int64)
    else:
        right_idx = np.flatnonzero(hit)
        pos = pos[right_idx]
    if len(pos) > 1 and not bool((pos[1:] >= pos[:-1]).all()):
        # left-row-major, a left row's matches in right order
        order = np.argsort(pos, kind="stable")
        pos = pos[order]
        right_idx = right_idx[order]
    return pos, right_idx


@overload
def inner_join_indexers_i8(
    left_keys: np.ndarray,
    right_keys: np.ndarray,
    max_hit_fraction: None = None,
    info: dict[Any, Any] | None = None,
    _prescreen: bool = True,
) -> tuple[np.ndarray, np.ndarray]: ...


@overload
def inner_join_indexers_i8(
    left_keys: np.ndarray,
    right_keys: np.ndarray,
    max_hit_fraction: float | None,
    info: dict[Any, Any] | None = None,
    _prescreen: bool = True,
) -> tuple[np.ndarray, np.ndarray] | None: ...


def inner_join_indexers_i8(
    left_keys: np.ndarray,
    right_keys: np.ndarray,
    max_hit_fraction: float | None = None,
    info: dict[Any, Any] | None = None,
    _prescreen: bool = True,
) -> tuple[np.ndarray, np.ndarray] | None:
    """``(left_idx, right_idx)`` for an inner join on int64 keys.

    ``info``, when given, gets ``right_unique=True`` if the right keys were
    found unique (each left row then appears at most once in the output).

    Exactly ``pd.merge``'s inner row order: the Cython kernel builds a
    CSR-grouped hash table on the RIGHT side and probes the LEFT in row
    order, so the output is left-row-major with right matches in right
    order by construction (no reordering pass).

    The probe (count + fill) is embarrassingly parallel: ``nogil`` chunk
    kernels driven by a thread pool above ``PARALLEL_JOIN_MIN_ROWS`` probe
    rows — the same no-OpenMP pattern as the radix sort driver in core.py.
    """
    from pandas._libs.lazy_join import (
        build_join_table_i8,
        probe_count_chunk,
    )

    n_left = len(left_keys)
    if n_left == 0 or len(right_keys) == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty

    dense = dense_unique_join(left_keys, right_keys, max_hit_fraction)
    if dense is not None:
        if info is not None and dense is not _BAIL:
            info["right_unique"] = True
        return None if dense is _BAIL else dense

    if (
        _prescreen
        and n_left >= _PRESCREEN_MIN_ROWS
        and n_left >= _PRESCREEN_RATIO * len(right_keys)
        and left_keys.dtype.kind in "iu"
        and right_keys.dtype.kind in "iu"
    ):
        found = _sorted_unique_join(left_keys, right_keys)
        if found is not None:
            if max_hit_fraction is not None and len(found[0]) > (
                max_hit_fraction * n_left
            ):
                return None
            return found
        member = key_member_mask(
            left_keys,
            right_keys,
            min(_PRESCREEN_MAX_SPAN, 8 * n_left),
            _PRESCREEN_MAX_HIT,
        )
        if member is not None:
            # probe the hits only; they stay in left row order
            hits = np.flatnonzero(member)
            if max_hit_fraction is not None and len(hits) > max_hit_fraction * n_left:
                return None
            if not len(hits):
                empty = np.empty(0, dtype=np.int64)
                return empty, empty
            # (every one of these rows has a match: no second screen)
            sub_left, right_idx = inner_join_indexers_i8(
                np.ascontiguousarray(left_keys[hits]),
                right_keys,
                info=info,
                _prescreen=False,
            )
            return hits[sub_left], right_idx

    if (
        len(right_keys) >= _SHARED_BUILD_MIN_KEYS
        and thread_count() >= 2
        and left_keys.dtype == np.int64
        and right_keys.dtype == np.int64
        and left_keys.flags.c_contiguous
        and right_keys.flags.c_contiguous
    ):
        return _shared_build_join(left_keys, right_keys, max_hit_fraction, info)

    slot_key, slot_gid, counts, offsets, group_rows = build_join_table_i8(right_keys)

    if max_hit_fraction is not None and n_left > 200_000:
        # Sampled selectivity pre-screen: the caller only wants this path for
        # *selective* joins (high-hit shapes lose to pd.merge's consolidated
        # block gather on wide intermediates). A strided sample of the probe
        # estimates output/probe cheaply; bail before paying the full probe.
        step = max(1, n_left // 65_536)
        samp = np.ascontiguousarray(left_keys[::step])
        est = probe_count_chunk(samp, 0, len(samp), slot_key, slot_gid, counts) / len(
            samp
        )
        if est > max_hit_fraction:
            return None

    if len(counts) == len(right_keys):
        # unique build keys (a primary key): one probe pass, no count pass
        if info is not None:
            info["right_unique"] = True
        return _probe_unique_table(left_keys, slot_key)
    return _probe_table(left_keys, (slot_key, slot_gid, counts, offsets, group_rows))


def _probe_spans(n_left: int) -> list[tuple[int, int]]:
    """The probe rows as one span per thread, or one span when the probe
    is too short to split."""
    n_threads = thread_count()
    if n_left < PARALLEL_JOIN_MIN_ROWS or n_threads == 1:
        return [(0, n_left)]
    bounds = np.linspace(0, n_left, n_threads + 1).astype(np.int64)
    return [
        (int(bounds[i]), int(bounds[i + 1]))
        for i in range(n_threads)
        if bounds[i] < bounds[i + 1]
    ]


# The most matches a row that buffers are cut for before a probe: a table of
# few keys has many rows for each, which the probing rows may not hit at all
# (then only the count is needed first).
_MOST_ASSUMED = 16.0


def pairs_in_order(
    probe: Callable[..., int], n_left: int, matches_per_row: float
) -> tuple[np.ndarray, np.ndarray]:
    """The matches of ``n_left`` rows as (left rows, right rows), left rows
    in order. ``probe(lo, n, out_left, out_place, out_right)`` writes those
    of rows ``lo:lo + n`` and returns how many, or minus how many where the
    buffers are too short; they are first cut for ``matches_per_row``."""

    def matches(lo: int, hi: int) -> tuple[np.ndarray, np.ndarray]:
        cap = int((hi - lo) * min(matches_per_row, _MOST_ASSUMED)) + 16
        while True:
            out_l = np.empty(cap, dtype=np.intp)
            out_r = np.empty(cap, dtype=np.intp)
            # (the row's place within the span is not needed: the kernels
            # write the right row after it, over it)
            m = probe(lo, hi - lo, out_l, out_r, out_r)
            if m >= 0:
                return out_l[:m], out_r[:m]
            cap = -m

    spans = _probe_spans(n_left)
    if len(spans) == 1:
        return matches(*spans[0])
    ex = join_pool()
    return _parallel_concat_pairs(list(ex.map(lambda sp: matches(*sp), spans)), ex)


def _probe_unique_table(
    left_keys: np.ndarray, slot_key: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Probe a table of unique build keys: each probe row matches at most
    once, so every span fills its own outputs in one pass."""
    from pandas._libs.lazy_join import probe_unique_chunk

    lk = np.ascontiguousarray(left_keys, dtype=np.int64)

    def probe_unique(lo: int, hi: int) -> tuple[np.ndarray, np.ndarray]:
        out_l = np.empty(hi - lo, dtype=np.int64)
        out_r = np.empty(hi - lo, dtype=np.int64)
        n = probe_unique_chunk(lk, lo, hi, slot_key, out_l, out_r)
        return out_l[:n], out_r[:n]

    spans = _probe_spans(len(left_keys))
    if len(spans) == 1 and spans[0] == (0, len(left_keys)):
        return probe_unique(0, len(left_keys))
    ex = join_pool()
    parts = list(ex.map(lambda sp: probe_unique(*sp), spans))
    return _parallel_concat_pairs(parts, ex)


def _probe_table(
    left_keys: np.ndarray, table: tuple[np.ndarray, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """Probe ``build_join_table_i8``'s table in two passes: count the
    matches of each span, then fill the outputs at the spans' offsets."""
    from pandas._libs.lazy_join import (
        probe_count_chunk,
        probe_fill_chunk,
    )

    slot_key, slot_gid, counts, offsets, group_rows = table
    spans = _probe_spans(len(left_keys))

    def count(span: tuple[int, int]) -> int:
        return probe_count_chunk(
            left_keys, span[0], span[1], slot_key, slot_gid, counts
        )

    serial = len(spans) == 1
    chunk_counts = [count(spans[0])] if serial else list(join_pool().map(count, spans))
    starts = np.concatenate(([0], np.cumsum(chunk_counts)))
    out_left = np.empty(int(starts[-1]), dtype=np.int64)
    out_right = np.empty(int(starts[-1]), dtype=np.int64)

    def fill(job: tuple[tuple[int, int], int]) -> None:
        (lo, hi), start = job
        probe_fill_chunk(
            left_keys,
            lo,
            hi,
            slot_key,
            slot_gid,
            counts,
            offsets,
            group_rows,
            out_left,
            out_right,
            start,
        )

    jobs = list(zip(spans, (int(s) for s in starts[:-1]), strict=True))
    if serial:
        fill(jobs[0])
    else:
        list(join_pool().map(fill, jobs))
    return out_left, out_right


# A build side of this many keys is hashed across the threads (the morsel
# joins' table: q4 at SF-10 builds 570K filtered orders, 8.5 ms on one core).
_SHARED_BUILD_MIN_KEYS = 100_000


def _shared_build_join(
    left_keys: np.ndarray,
    right_keys: np.ndarray,
    max_hit_fraction: float | None,
    info: Any,
) -> tuple[np.ndarray, np.ndarray] | None:
    """``inner_join_indexers_i8`` past its shortcuts, on the hash table the
    morsel joins build across threads. Same output: left rows in order,
    a left row's matches in right order."""
    from pandas._libs import lazy_morsel as lm

    n_left = len(left_keys)
    slots, counts, offsets, group_rows = engine_entry.hash_build(right_keys)
    unique = counts is None
    none = np.empty(0, dtype=np.intp)

    def probe(lo: int, n: int, *out: np.ndarray) -> int:
        if unique:
            return lm.probe_unique(left_keys, None, lo, n, slots, *out)
        return lm.probe_multi(
            left_keys, None, lo, n, slots, counts, offsets, group_rows, *out
        )

    if max_hit_fraction is not None and n_left > 200_000:
        # the sampled selectivity pre-screen of the caller above
        step = max(1, n_left // 65_536)
        samp = np.ascontiguousarray(left_keys[::step])
        if unique:
            est = lm.probe_unique(
                samp,
                None,
                0,
                len(samp),
                slots,
                np.empty(len(samp), dtype=np.intp),
                np.empty(len(samp), dtype=np.intp),
                np.empty(len(samp), dtype=np.intp),
            )
        else:
            est = abs(
                lm.probe_multi(
                    samp,
                    None,
                    0,
                    len(samp),
                    slots,
                    counts,
                    offsets,
                    group_rows,
                    none,
                    none,
                    none,
                )
            )
        if est / len(samp) > max_hit_fraction:
            return None

    if unique and info is not None:
        info["right_unique"] = True
    per_row = 1.0 if unique else len(right_keys) / len(counts)
    return pairs_in_order(probe, n_left, per_row)


def partitioned_join_gather(
    left_keys: np.ndarray,
    right_keys: np.ndarray,
    right_payload_rm: np.ndarray,
    n_buckets: int = 16,
    preserve_order: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Fused partitioned parallel inner join + row-major payload gather.

    For an inner join on a single ``int64`` key with a **unique build (right)
    side** (TPC-H fact→dim joins): radix-partition both sides by key hash, then
    per partition build a cache-resident hash table on the right keys, probe the
    left keys, and ``memcpy`` the matched right row's payload directly into the
    output (fused — no intermediate index array). Beats Polars on wide payloads
    at SF-3 scale in the unordered mode (see ``JOIN_KERNEL_REBUILD_PROBE.md``).

    ``right_payload_rm`` is the right (dim) payload as a **row-major** block of
    shape ``(n_right, P)`` float64 (so each match is one contiguous copy).
    Returns ``(out_payload_rm, out_left_rows)``: the gathered payload as a
    row-major ``(K, P)`` block and the matched left row indices.

    ``preserve_order=True`` returns rows in exact ``pd.merge`` (left-row) order
    via an O(N) position map (valid under the unique-build assumption); the
    ``False`` fast core returns partition order.

    The unique-build assumption is NOT checked here (the engine gates on it /
    falls back); a non-unique build produces wrong counts.
    """

    from pandas._libs.lazy_join import (
        join_gather_bucket_rm,
        partition_by_bucket,
    )

    n_left = len(left_keys)
    p_cols = right_payload_rm.shape[1]
    if n_left == 0 or len(right_keys) == 0:
        return np.empty((0, p_cols), dtype=np.float64), np.empty(0, dtype=np.int64)

    lks, lrs, lb = partition_by_bucket(left_keys, n_buckets)
    rks, rrs, rb = partition_by_bucket(right_keys, n_buckets)

    def _bucket(b: Any) -> tuple[np.ndarray, np.ndarray] | None:
        cap = int(lb[b + 1] - lb[b])
        if cap == 0 or rb[b + 1] == rb[b]:
            return None
        out = np.empty((cap, p_cols), dtype=np.float64)
        out_lrow = np.empty(cap, dtype=np.int64)
        cnt = join_gather_bucket_rm(
            lks,
            lrs,
            int(lb[b]),
            int(lb[b + 1]),
            rks,
            rrs,
            int(rb[b]),
            int(rb[b + 1]),
            right_payload_rm,
            out,
            out_lrow,
        )
        if cnt == 0:
            return None
        return out[:cnt], out_lrow[:cnt]

    if n_left < PARALLEL_JOIN_MIN_ROWS:
        parts = [r for r in map(_bucket, range(n_buckets)) if r is not None]
    else:
        n_workers = min(8, n_buckets)
        with LazyPool(n_workers) as ex:
            parts = [r for r in ex.map(_bucket, range(n_buckets)) if r is not None]

    if not parts:
        return np.empty((0, p_cols), dtype=np.float64), np.empty(0, dtype=np.int64)
    out = np.concatenate([p[0] for p in parts], axis=0)
    out_lrow = np.concatenate([p[1] for p in parts])
    if preserve_order:
        # O(N) stable position map: unique build ⇒ left rows unique in the
        # output, so ordering by left row reproduces pd.merge inner order.
        pos = np.full(n_left, -1, dtype=np.int64)
        pos[out_lrow] = np.arange(len(out_lrow))
        order = pos[pos >= 0]
        out = out[order]
        out_lrow = out_lrow[order]
    return out, out_lrow
