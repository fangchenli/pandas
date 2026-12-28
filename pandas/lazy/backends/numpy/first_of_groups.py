"""
The rows that can be among the first ``k`` of their group, found without a sort.

What stands below the sort of ``ROW_NUMBER() ... <= k`` (``optimize/first_rows.py``):
the filter above the sort still decides, so a row too many does no harm.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas.lazy import threads
from pandas.lazy.backends.numpy.grouped_rank import (
    group_codes,
    order_keys,
)
from pandas.lazy.backends.numpy.slices import (
    by_slices,
    nonzero_rows,
    taken,
    where,
)
from pandas.lazy.backends.types import is_arrow
from pandas.lazy.threads import in_parts

if TYPE_CHECKING:
    from pandas.lazy.backends.types import ArrayLike

# Fewer rows are sorted in less time than it takes to look for the first ones.
FIRST_MIN_ROWS = 20_000
# No use if the groups have fewer rows than this many times ``k``.
FIRST_MIN_TIMES = 2


def first_of_groups(
    values: ArrayLike,
    keys: list[ArrayLike],
    k: int,
    *,
    descending: bool,
    missing_first: bool,
) -> np.ndarray:
    """Whether each row may be among the first ``k`` of the group of its ``keys`` when
    they are sorted by ``values``; ties with the last of them are, and all rows if this
    does not cover a type or would leave most of them."""
    from pandas._libs.lazy_rows import first_of_groups as find

    n = len(values)
    out = np.ones(n, dtype=np.bool_)
    if n < FIRST_MIN_ROWS or k < 1 or not keys:
        return out
    if is_arrow(values) and _holds_nan(values):
        return out
    ordered = order_keys(values)
    grouped = None if ordered is None else group_codes(keys)
    if ordered is None or grouped is None:
        return out
    (order, valid), (codes, n_groups) = ordered, grouped
    if n_groups * k * FIRST_MIN_TIMES > n:
        return out
    if descending:
        upwards = order
        order = by_slices(n, np.uint64, lambda lo, hi: ~upwards[lo:hi])
    if valid is not None:
        order = where(valid, order, np.uint64(0 if missing_first else 2**64 - 1))
    codes, order = np.ascontiguousarray(codes), np.ascontiguousarray(order)

    def of_part(lo: int, hi: int) -> None:
        find(codes[lo:hi], order[lo:hi], k, n_groups, out.view(np.uint8)[lo:hi])

    if len(in_parts(n, of_part, threads.SLICED_MIN_ROWS)) > 1:
        # (the first ones of a group are among those of each part)
        rows = nonzero_rows(out)
        kept = np.empty(len(rows), dtype=np.uint8)
        find(taken(codes, rows), taken(order, rows), k, n_groups, kept)
        out[rows] = kept
    return out


def _holds_nan(values: pa.Array | pa.ChunkedArray) -> bool:
    return pa.types.is_floating(values.type) and bool(pc.any(pc.is_nan(values)).as_py())
