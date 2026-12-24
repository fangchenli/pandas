"""
String columns as int64 codes and a dictionary, for operators that group or
join by a string gathered for many rows: its codes are cheaper to move and to
compare. (``text_codes.py`` has the codes of columns that are only carried along.)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa

from pandas.lazy.backends.arrow.codes import column_codes
from pandas.lazy.backends.convert import selection_to_numpy
from pandas.lazy.physical.gather import take_all_columns

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

    from pandas.lazy.backends.types import (
        ArrayDict,
        ArrayLike,
    )


# Coding pays once a key is gathered for at least this many joined rows.
CODE_KEYS_MIN_ROWS = 10_000


def string_codes(arr: ArrayLike) -> tuple[np.ndarray, pa.Array] | None:
    """(int64 codes, dictionary) of a single-chunk Arrow string array, a
    null coded -1; None for anything else."""
    cached = _cached_string_codes(arr)
    if cached is not None:
        return cached
    if isinstance(arr, pa.ChunkedArray):
        if arr.num_chunks != 1:
            return None
        arr = arr.chunk(0)
    if not isinstance(arr, pa.Array) or not (
        pa.types.is_string(arr.type) or pa.types.is_large_string(arr.type)
    ):
        return None
    encoded = pa.compute.dictionary_encode(arr)
    codes = selection_to_numpy(encoded.indices.fill_null(-1))
    return codes.astype(np.int64, copy=False), encoded.dictionary


def gathered_string_codes(
    arr: ArrayLike, idx: np.ndarray
) -> tuple[tuple[np.ndarray, np.ndarray], Callable[..., Any], pa.Array] | None:
    """``string_codes(arr)`` at the rows ``idx``, as ``(gather job, finish,
    dictionary)``: the job is an ``(array, idx)`` pair for
    ``parallel_take_many`` and ``finish`` turns what it gathered into the
    int64 codes. A column with kept one-byte codes is gathered as bytes
    and widened after, where widening the whole column first wrote eight
    bytes for every row of the base (q16 at SF-10: 2M part rows, 7 ms on
    one core in each run). None when the column cannot be coded."""

    coded = column_codes(arr)
    if coded is not None:
        has_null = coded.has_null

        def widen(taken: np.ndarray) -> np.ndarray:
            codes = taken.astype(np.int64)
            if has_null:
                codes[taken == 255] = -1
            return codes

        return (coded.codes, idx), widen, coded.dictionary
    res = string_codes(arr)
    if res is None:
        return None
    return (res[0], idx), (lambda taken: taken), res[1]


def _cached_string_codes(arr: ArrayLike) -> tuple[np.ndarray, pa.Array] | None:
    """``string_codes`` from the column's kept one-byte codes, when it has
    them (``backends.arrow.codes``); None otherwise."""

    coded = column_codes(arr)
    if coded is None:
        return None
    codes = coded.codes.astype(np.int64)
    if coded.has_null:
        codes[coded.codes == 255] = -1
    return codes, coded.dictionary


def decode_group_keys(result: ArrayDict, dictionaries: ArrayDict) -> ArrayDict:
    """Replace coded group keys by their strings. A group whose code is -1
    had a null key, which a group-by drops."""
    keep = None
    for name in dictionaries:
        valid = np.asarray(result[name]) >= 0
        if not valid.all():
            keep = valid if keep is None else keep & valid
    if keep is not None:
        result = take_all_columns(result, np.flatnonzero(keep))
    out = dict(result)
    for name, dictionary in dictionaries.items():
        codes = np.asarray(out[name]).astype(np.int64, copy=False)
        out[name] = dictionary.take(pa.array(codes))
    return out
