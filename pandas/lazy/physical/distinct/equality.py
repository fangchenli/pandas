"""Columns as numbers that are equal where the values are, for a distinct."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas._libs.lazy_groupby import dense_first_rows

from pandas.lazy.backends.arrow.chunks import one_chunk
from pandas.lazy.backends.convert import (
    missing_values,
    selection_to_numpy,
)
from pandas.lazy.backends.ledger import copied_to_numpy
from pandas.lazy.backends.numpy.distinct import equality_values
from pandas.lazy.backends.numpy.objects import factorized
from pandas.lazy.backends.numpy.slices import (
    by_slices,
    min_max,
)
from pandas.lazy.backends.types import is_text_type
from pandas.lazy.physical.sort.order import dictionary_codes

if TYPE_CHECKING:
    from pandas.lazy.backends.types import ArrayLike


def equality_columns(arr: ArrayLike) -> list[np.ndarray]:
    """Int64 columns on which two rows agree where they hold one value of
    ``arr`` (every missing value is one): the values themselves where they
    fit, else equality codes."""
    if isinstance(arr, np.ndarray):
        values = equality_values(arr)
        if values is not None:
            return [values]
    elif (
        pa.types.is_integer(arr.type)
        or pa.types.is_floating(arr.type)
        or pa.types.is_boolean(arr.type)
        or (pa.types.is_temporal(arr.type) and arr.type.bit_width == 64)
    ):
        arr = one_chunk(arr)
        nulls = missing_values(arr)
        missing = [] if nulls is None else [nulls.astype(np.int64)]
        if pa.types.is_temporal(arr.type):
            arr = arr.view(pa.int64())
        if missing:
            zero = pa.scalar(False if pa.types.is_boolean(arr.type) else 0, arr.type)
            arr = arr.fill_null(zero)
        values = equality_values(copied_to_numpy(arr, "key"))
        if values is not None:
            return [values, *missing]
    codes = _distinct_codes(arr)
    return [np.ascontiguousarray(codes.astype(np.int64, copy=False))]


def _distinct_codes(arr: ArrayLike) -> np.ndarray:
    """Equality codes of one column, computed in its storage (nulls coded)."""
    if isinstance(arr, np.ndarray):
        codes, values = factorized(arr)
        return _with_missing_as_value(codes, len(values))
    if pa.types.is_dictionary(arr.type):
        # dictionary_encode leaves a dictionary column as is (per-chunk
        # indices): unify the chunks, and code null as its own value
        return _with_missing_as_value(*dictionary_codes(arr))
    if is_text_type(arr.type):
        from pandas.lazy.physical.groupby.keys import text_codes

        found = text_codes(arr)
        if found is not None:
            return _with_missing_as_value(*found)
    if pa.types.is_floating(arr.type):
        # Arrow hashes floats by bits: -0.0 + 0.0 is 0.0, one value
        arr = pc.add(arr, 0.0)
    encoded = pc.dictionary_encode(arr, null_encoding="encode")
    if isinstance(encoded, pa.ChunkedArray):
        # chunk dictionaries extend one memo table, so indices are global
        return np.concatenate(
            [selection_to_numpy(c.indices) for c in encoded.chunks]
            or [np.array([], dtype=np.int32)]
        )
    return selection_to_numpy(encoded.indices)


def _with_missing_as_value(codes: np.ndarray, k: int) -> np.ndarray:
    """``codes`` below ``k``, that of a missing value too (it is -1)."""

    def rows(lo: int, hi: int) -> np.ndarray:
        part = codes[lo:hi]
        return part if part.dtype.kind == "u" else np.where(part < 0, k, part)

    return by_slices(len(codes), np.int64, rows)


def first_rows_of_numbers(arr: np.ndarray) -> np.ndarray | None:
    """Ascending first-occurrence row indices of a NumPy int column, or None.

    A sorted column (lineitem's ``l_orderkey`` after a filter, TPC-H q4's
    EXISTS as ``distinct``) takes its run starts; a dense range takes one
    reversed scatter into a key-sized table. Both skip hashing and the
    index sort.
    """
    if arr.dtype.kind not in "iu" or arr.dtype == np.dtype("uint64") or len(arr) < 2:
        return None
    n = len(arr)
    # an unsorted column usually shows it within the first rows
    head = arr[:1025]
    if (head[1:] >= head[:-1]).all() and (arr[1:] >= arr[:-1]).all():
        idx = np.empty(n, dtype=bool)
        idx[0] = True
        np.not_equal(arr[1:], arr[:-1], out=idx[1:])
        return np.flatnonzero(idx)
    lo, hi = min_max(arr)
    span = hi - lo + 1
    if span > max(4 * n, 1 << 20):
        return None
    keys = np.ascontiguousarray(arr, dtype=np.int64)
    return dense_first_rows(keys, lo, span)
