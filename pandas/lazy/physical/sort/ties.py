"""
Rows that tie in a sort, where its input came in another order than eager's
(engine/decisions.py): they have to be the same row, or the plan is run again in order
(``TiesSeen``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas.lazy.backends.arrow.chunks import one_chunk
from pandas.lazy.backends.convert import (
    array_to_pandas,
    selection_to_numpy,
)
from pandas.lazy.backends.ledger import copied_to_numpy
from pandas.lazy.backends.types import (
    is_arrow,
    n_rows,
)
from pandas.lazy.physical.base import TiesSeen
from pandas.lazy.physical.gather import take_all_columns
from pandas.lazy.physical.sort.order import sort_keys

if TYPE_CHECKING:
    from pandas.lazy.backends.types import (
        ArrayDict,
        ArrayLike,
    )
    from pandas.lazy.expr import Expr
    from pandas.lazy.physical.sort.sort import PhysicalSort
    from pandas.lazy.physical.sort.top_k import PhysicalTopK
    from pandas.lazy.types import Schema

# Rows that tie are compared for these first
_FEW_TIES = 16


def checks_ties(node: PhysicalSort | PhysicalTopK) -> bool:
    """Whether a sort has to check its rows for ties: the order of its
    input was not kept (a join chain decided so), or a group-by or join
    below dropped its order as it ran."""
    return node.check_ties or any(a.order_dropped.seen for a in node.tie_sources)


def check_tied(arrays: ArrayDict, tied: np.ndarray) -> None:
    """Raise ``TiesSeen`` if two rows that tie differ in any column: then someone sees
    which comes first. ``tied`` is for each row whether it ties with the next."""
    rows = np.flatnonzero(tied)
    # (a few first: most often the first two differ)
    for some in (rows[:_FEW_TIES], rows[_FEW_TIES:]):
        if len(some) and not _same_rows(arrays, some, some + 1):
            raise TiesSeen


def _same_rows(arrays: ArrayDict, rows: np.ndarray, others: np.ndarray) -> bool:
    """Whether each of ``rows`` is the same as that of ``others``, to the sign of a
    zero (missing values are the same; Python objects are not compared)."""
    a, b = (take_all_columns(arrays, some, late=False) for some in (rows, others))
    return all(_same_values(a[name], b[name]) for name in a)


def _same_values(a: ArrayLike, b: ArrayLike) -> bool:
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        if a.dtype.kind == "f":
            missing = np.isnan(a)
            same = (a == b) & (np.signbit(a) == np.signbit(b))
            return bool((same | (missing & np.isnan(b))).all())
        if a.dtype.kind in "mM":
            a, b = a.view(np.int64), b.view(np.int64)
        return a.dtype.kind in "iubUS" and bool((a == b).all())
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return False
    a, b = one_chunk(a), one_chunk(b)
    if pa.types.is_floating(a.type):
        # (NaN is not missing here)
        return a.is_null().equals(b.is_null()) and _same_values(
            copied_to_numpy(a, "key"), copied_to_numpy(b, "key")
        )
    return a.equals(b)


def tied_rows(arrays: ArrayDict, by: tuple[Expr, ...], schema: Schema) -> np.ndarray:
    """For each row of sorted ``arrays`` but the last whether the next has equal sort
    keys (missing values equal to each other)."""
    import pandas as pd

    n = n_rows(arrays)
    if n < 2:
        return np.zeros(0, dtype=bool)
    same = np.ones(n - 1, dtype=bool)
    for key in sort_keys(arrays, by, schema, ranks=True):
        if is_arrow(key) and not (
            pa.types.is_floating(key.type)
            or pa.types.is_nested(key.type)
            or pa.types.is_dictionary(key.type)
        ):
            key = one_chunk(key)
            equal: ArrayLike = selection_to_numpy(pc.equal(key[1:], key[:-1]))
            if key.null_count:
                missing = selection_to_numpy(key.is_null())
                equal |= missing[1:] & missing[:-1]
            same &= equal
            if not same.any():
                break
            continue
        values = key if isinstance(key, np.ndarray) else array_to_pandas(key)
        missing = np.asarray(pd.isna(values), dtype=bool)
        equal = values[1:] == values[:-1]
        if not (isinstance(equal, np.ndarray) and equal.dtype == bool):
            # missing values compare as missing
            equal = np.asarray(
                pd.array(np.asarray(equal, dtype=object), dtype="boolean").fillna(
                    False
                ),
                dtype=bool,
            )
        same &= equal | (missing[1:] & missing[:-1])
        if not same.any():
            break
    return same
