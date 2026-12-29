"""Orders, ranks and the first rows of a column held in Arrow."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.compute as pc

from pandas.lazy.backends import (
    KernelUnavailable,
    register_kernel,
)
from pandas.lazy.backends.arrow.chunks import (
    one_chunk,
    unsliced,
)
from pandas.lazy.backends.arrow.text_sort import text_order

if TYPE_CHECKING:
    from pandas.lazy.backends.types import PyArrowArray


@register_kernel("sort_indices", "arrow")
def arrow_sort_indices(arr: PyArrowArray, descending: bool = False) -> PyArrowArray:
    """The rows in the order of ``arr``, as a stable sort gives them, missing values
    last."""
    rows = text_order(arr, descending)
    if rows is not None:
        return pa.array(rows)
    return row_numbers(
        pc.array_sort_indices(arr, order="descending" if descending else "ascending")
    )


def row_numbers(rows: PyArrowArray) -> PyArrowArray:
    """The unsigned row numbers of an Arrow sort as signed ones: NumPy before 2.1 takes
    no rows by unsigned ones."""
    return one_chunk(rows).view(pa.int64())


@register_kernel("rank", "arrow")
def arrow_rank(
    arr: PyArrowArray,
    *,
    method: str = "min",
    ascending: bool = True,
) -> PyArrowArray:
    """Rank each element as eager ``Series.rank`` ranks an Arrow column."""
    from pandas.compat import pa_version_under25p0

    if pa.types.is_dictionary(arr.type):
        # eager ranks a categorical by its category order
        raise KernelUnavailable("dictionary rank")
    if isinstance(arr, pa.ChunkedArray):
        arr = unsliced(arr)
    order = "ascending" if ascending else "descending"

    def ranked(tiebreaker: str) -> PyArrowArray:
        if pa_version_under25p0:
            return pc.rank(
                arr, sort_keys=order, null_placement="at_end", tiebreaker=tiebreaker
            )
        return pc.rank(arr, sort_keys=[("", order, "at_end")], tiebreaker=tiebreaker)

    if method == "average":
        # Arrow has no average tiebreaker: the mean of the min and max ranks
        ranks = pc.divide(
            pc.add(ranked("min").cast(pa.float64()), ranked("max").cast(pa.float64())),
            2.0,
        )
    else:
        ranks = ranked(method)
    if arr.null_count:
        ranks = pc.if_else(pc.is_null(arr), pa.scalar(None, type=ranks.type), ranks)
    return ranks


@register_kernel("dense_rank", "arrow")
def arrow_dense_rank(arr: PyArrowArray) -> PyArrowArray:
    """Dense rank (no gaps) as eager ``Series.rank(method="dense")``."""
    return arrow_rank(arr, method="dense")


@register_kernel("top_k", "arrow")
def arrow_top_k(arr: PyArrowArray, k: int, descending: bool = False) -> PyArrowArray:
    """The first ``k`` rows of ``arrow_sort_indices``."""
    order = "descending" if descending else "ascending"
    return pc.array_sort_indices(arr, order=order)[:k]
