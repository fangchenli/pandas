"""``resample`` in code that is not run: a row for each bin, also without rows."""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
    cast,
)

from pandas.lazy.capture import kinds
from pandas.lazy.capture.columns import col
from pandas.lazy.capture.rows import (
    RowIndex,
    Rows,
    Unsupported,
)
from pandas.lazy.capture.values import (
    dtype_of,
    holds_numbers,
)
from pandas.lazy.expr import (
    lit,
)
from pandas.lazy.frame import LazyDataFrame
from pandas.lazy.sql_writer.all_bins import AllBins

if TYPE_CHECKING:
    from collections.abc import Hashable

    from pandas.lazy.capture.frame import CaptureFrame
    from pandas.lazy.capture.time_bins import TimeBins


def with_every_bin(
    cells: CaptureFrame, bins: TimeBins, funcs: dict[Hashable, str]
) -> CaptureFrame:
    """The cells, whose last index level is their bin, and the bins without any.

    ``funcs``: the columns that are kept -> what makes a bin of its cells. The
    bins are those between the first and the last cell of each group.
    """
    rows, columns = cells._plan()
    *by, time = rows.index.columns
    levels = (*by, time)
    exprs = {f"v{i}": columns[label] for i, label in enumerate(funcs)}
    there = rows.labelled.select(
        *levels, *(expr.alias(name) for name, expr in exprs.items())
    )
    start, step = bins.step_of(col(time))
    ends = (start.min().alias("first_bin"), start.max().alias("last_bin"))
    limits = there.group_by(*by).agg(*ends) if by else there.agg(*ends)
    plan = AllBins(limits._plan, "first_bin", "last_bin", time, step)
    every = LazyDataFrame(plan, plan.resolve_schema())
    every = every.select(*by, bins.label_of(col(time)).alias(time))
    out = every.join(there, on=[*levels], how="left").sort(*levels)
    out = out.select(*levels, *exprs)
    values = {}
    for name, (label, func) in zip(exprs, funcs.items(), strict=True):
        values[label] = col(name)
        if func == "sum":  # of nothing
            dtype = dtype_of(rows, exprs[name])
            if not holds_numbers(dtype):
                raise Unsupported("bins of time with sums of other values")
            zero = lit(0).cast(cast("Any", dtype.to_pandas_dtype()))
            values[label] = col(name).fill_null(zero)
    index = RowIndex("columns", rows.index.names, levels)
    return kinds.frame(cells._session, Rows(out, out, index), values)
