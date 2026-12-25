"""``pd.cut`` with given edges, for code that is not run."""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

import pandas as pd
from pandas.lazy.capture.numbered import holds_numbers
from pandas.lazy.capture.rows import (
    REFUSALS,
    Unsupported,
    reason,
)
from pandas.lazy.capture.unrun import (
    NeedsRows,
    Unknown,
)
from pandas.lazy.expr import (
    lit,
    when,
)

if TYPE_CHECKING:
    from pandas.lazy.capture.series import CaptureSeries


def cut_unrun(
    x: CaptureSeries,
    bins: Any,
    right: bool = True,
    labels: Any = None,
    retbins: bool = False,
    include_lowest: bool = False,
    **options: Any,
) -> Any:
    """The bins as text, such as ``(0, 10]``, which sorts by the order of the bins.

    Numbers as labels, and the numbers of the bins, are numbers.
    """
    if not np.iterable(bins) or isinstance(bins, pd.IntervalIndex):
        raise NeedsRows("the edges that pandas.cut finds")
    if any(isinstance(edge, Unknown) for edge in bins):
        raise NeedsRows("pandas.cut at edges that only the database knows")
    # eager says what the labels are, and what is wrong with the arguments
    options |= {"right": right, "labels": labels, "include_lowest": include_lowest}
    like, edges = pd.cut(pd.Series([0.0]), bins, retbins=True, **options)
    try:
        value = x._plan()[1]
        if not holds_numbers(x._dtype()):
            raise Unsupported("bins of a column that is not numbers")
        names, dtype = _names_of(like, len(edges) - 1)
        out: Any = None
        for at, name in enumerate(names):
            low, high = lit(edges[at].item()), lit(edges[at + 1].item())
            if right:
                above = value >= low if include_lowest and at == 0 else value > low
                inside = above & (value <= high)
            else:
                inside = (value >= low) & (value < high)
            out = (when if out is None else out.when)(inside).then(lit(name))
        expr = out.otherwise(lit(None))
        binned = x._with(expr if dtype is None else expr.cast(dtype), x.name)
    except REFUSALS as err:
        raise NeedsRows(f"pandas.cut is not written as SQL: {reason(err)}") from None
    return (binned, edges) if retbins else binned


def _names_of(like: pd.Series, n: int) -> tuple[list[Any], Any]:
    """What the bins are called, and the type of those names if they have an order
    of their own."""
    if not isinstance(like.dtype, pd.CategoricalDtype):
        return list(range(n)), None
    categories = like.dtype.categories
    if len(categories) != n:
        raise Unsupported("two bins with one label")
    if pd.api.types.is_numeric_dtype(categories.dtype):
        if not categories.is_monotonic_increasing:
            raise Unsupported("numbers as labels in another order")
        return categories.tolist(), None
    if isinstance(categories.dtype, pd.IntervalDtype):
        categories = categories.astype("str")
    if categories.dtype != "str":
        raise Unsupported("labels that are not text or numbers")
    ordered = like.dtype.ordered
    return categories.tolist(), pd.CategoricalDtype(categories, ordered=ordered)
