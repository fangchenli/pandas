"""Tables of totals, and frames laid out in another way, for code that is not run."""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
    cast,
)

import numpy as np

import pandas as pd
from pandas import DataFrame
from pandas.lazy.capture import kinds
from pandas.lazy.capture.columns import col
from pandas.lazy.capture.reductions import reduce_by
from pandas.lazy.capture.rows import (
    INDEX_PREFIX,
    RowIndex,
    Rows,
    Unsupported,
    as_output,
    stored_names,
)
from pandas.lazy.capture.unrun import (
    NotWritten,
    TableOfTotals,
)
from pandas.lazy.capture.values import (
    DESCRIBED,
    QUANTILES,
    dtype_of,
    holds_numbers,
    numbers_of,
)
from pandas.lazy.expr import (
    Expr,
    lit,
)
from pandas.lazy.frame import concat
from pandas.lazy.ir import Call

if TYPE_CHECKING:
    from collections.abc import Hashable

    from pandas.lazy.capture.frame import CaptureFrame
    from pandas.lazy.capture.series import CaptureSeries


def summary(frame: CaptureFrame, names: list[Any]) -> TableOfTotals:
    """``agg`` with several names: a row for each."""
    rows, columns = frame._plan()
    if len(set(names)) < len(names):
        raise Unsupported("an aggregate asked for twice")
    return TableOfTotals(
        names,
        {
            label: [
                rows.unknown(reduce_by(rows, expr, QUANTILES.get(name, name)))
                for name in names
            ]
            for label, expr in columns.items()
        },
    )


def described(frame: CaptureFrame, percentiles: Any = None) -> TableOfTotals:
    """``describe``: eager says for which columns, and in which order."""
    rows, columns = frame._plan()
    stored = {
        label: dtype_of(rows, expr).to_pandas_dtype() for label, expr in columns.items()
    }
    like = DataFrame({label: _none_of(dtype) for label, dtype in stored.items()})
    names = like.describe(percentiles=percentiles)
    asked: dict[Any, Any] = {name: name for name in DESCRIBED}
    if percentiles is not None:
        places = np.unique(np.asarray(percentiles, dtype=float)).tolist()
        labels = pd.Series([0.0]).describe(percentiles=percentiles).index[4:-1]
        asked = {name: name for name in DESCRIBED if name not in QUANTILES}
        asked |= dict(zip(labels, places, strict=True))
    if not {*names.index} <= {*asked}:
        raise Unsupported("describe of text")
    lines: dict[Hashable, list[object]] = {}
    for label in names.columns:
        lines[label] = [NotWritten("describe of a column of times")] * len(names)
        if holds_numbers(dtype_of(rows, columns[label])):
            one = summary(
                kinds.frame(frame._session, rows, {label: columns[label]}),
                [*asked.values()],
            )
            by_name = dict(zip(asked, one.columns[label], strict=True))
            lines[label] = [by_name[name] for name in names.index]
    return TableOfTotals(names.index.tolist(), lines)


def _none_of(dtype: Any) -> pd.Series:
    return pd.Series([], dtype=dtype)


def correlations(frame: CaptureFrame, columns: dict[Hashable, Expr]) -> TableOfTotals:
    rows, _ = frame._plan()
    exprs = [*numbers_of(rows, columns).values()]

    def between(i: int, j: int) -> object:
        pair = exprs[min(i, j)]._ir, exprs[max(i, j)]._ir
        return rows.unknown(Expr(Call("corr", pair, is_aggregate=True)))

    places = range(len(exprs))
    return TableOfTotals(
        [*columns],
        {label: [between(i, j) for i in places] for j, label in enumerate(columns)},
    )


def stacked(frame: CaptureFrame) -> CaptureSeries:
    """``stack``: the columns of each row one below the other."""
    rows, columns = frame._plan()
    types = [dtype_of(rows, expr).to_pandas_dtype() for expr in columns.values()]
    numbers = all(holds_numbers(dtype_of(rows, expr)) for expr in columns.values())
    if any(dtype != types[0] for dtype in types) and not numbers:
        raise Unsupported("stack of columns of several types")
    if not all(isinstance(label, str) for label in columns):
        raise Unsupported("stack of columns that have no names")
    base, index = rows.with_labels()
    if not index.columns:
        raise Unsupported("stack of rows without labels")
    names = stored_names(columns)
    exprs = [as_output(expr, names[label]) for label, expr in columns.items()]
    row = "row"
    while row in names.values():
        row += "_"
    levels = [col(name) for name in index.columns]
    numbered = (
        rows._with_flags(base, columns.values())
        .select(*levels, *exprs)
        .with_row_index(row)
    )
    label_of = f"{INDEX_PREFIX}{len(index.columns)}"
    parts = [
        numbered.select(
            *levels,
            lit(cast("str", label)).cast("str").alias(label_of),
            col(names[label]).cast("float64").alias("value")
            if numbers and len({*types}) > 1
            else col(names[label]).alias("value"),
            col(row).alias("row"),
            lit(at).alias("column"),
        )
        for at, label in enumerate(columns)
    ]
    out = concat(parts).sort("row", "column")
    made = RowIndex(
        "columns",
        (*index.names, frame._columns_name),
        (*index.columns, label_of),
    )
    return kinds.series(frame._session, None, Rows(out, out, made), col("value"))
