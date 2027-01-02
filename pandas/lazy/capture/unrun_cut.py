"""``pd.cut`` with given edges and ``pd.qcut``, for code that is not run."""

from __future__ import annotations

import functools
import operator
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
from pandas.lazy.capture.values import literal
from pandas.lazy.expr import (
    lit,
    when,
)

if TYPE_CHECKING:
    from pandas.lazy.capture.series import CaptureSeries
    from pandas.lazy.expr import Expr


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
        raise NeedsRows("pandas.cut at edges that only the rows can tell")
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
            lowest = include_lowest and at == 0
            inside = _between(value, edges[at], edges[at + 1], right, lowest)
            out = (when if out is None else out.when)(inside).then(lit(name))
        expr = out.otherwise(lit(None))
        binned = x._with(expr if dtype is None else expr.cast(dtype), x.name)
    except REFUSALS as err:
        raise NeedsRows(f"pandas.cut has no plan: {reason(err)}") from None
    return (binned, edges) if retbins else binned


def qcut_unrun(
    x: CaptureSeries,
    q: Any,
    labels: Any = None,
    retbins: bool = False,
    precision: int = 3,
    duplicates: str = "raise",
) -> Any:
    """Bins at quantiles, by their number or by labels that the code gives.

    If two quantiles are equal, the query raises as eager does; the SQL does not.
    """
    if labels is None:
        raise NeedsRows("the names of the bins of pandas.qcut (pass labels=)")
    if retbins or duplicates != "raise":
        raise NeedsRows("the edges that pandas.qcut finds")
    if isinstance(q, int):
        if q < 1:
            raise ValueError("`q` should be a positive integer.")
        places = np.linspace(0, 1, q + 1)
        # (as eager does it)
        inexact = q * places != np.arange(q + 1)
        places = np.where(inexact, np.nextafter(places, 1), places)
    else:
        places = np.asarray(q, dtype="float64")
    # eager says what the labels are, and what is wrong with the arguments
    like = pd.cut(pd.Series([0.0]), places, labels=labels, include_lowest=True)
    try:
        value = x._plan()[1]
        if not holds_numbers(x._dtype()):
            raise Unsupported("bins of a column that is not numbers")
        names, dtype = _names_of(like, len(places) - 1)
        found = [x.quantile(place) for place in places.tolist()]
        totals = [edge.ir.value for edge in found]
        for total in totals:
            total.edges = totals
        edges = [edge.expr for edge in found]
        out: Any = when(value < edges[0]).then(lit(None))
        for name, edge in zip(names, edges[1:], strict=True):
            out = out.when(value <= edge).then(lit(name))
        expr = out.otherwise(lit(None))
        return x._with(expr if dtype is None else expr.cast(dtype), x.name)
    except REFUSALS as err:
        raise NeedsRows(f"pandas.qcut has no plan: {reason(err)}") from None


def _between(value: Expr, low: Any, high: Any, right: bool, lowest: bool) -> Expr:
    """Whether a value is in a bin. SQL has no infinity to compare with."""
    tests = []
    if low != -np.inf:
        edge = lit(low.item())
        tests.append(value > edge if right and not lowest else value >= edge)
    if high != np.inf:
        edge = lit(high.item())
        tests.append(value <= edge if right else value < edge)
    if not tests:
        return value.is_not_null()
    return functools.reduce(operator.and_, tests)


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
