"""``SELECT unnest(generate_series(first, last, step))``, where the ends are values of
each row: the row comes once for each value of its series.

How many rows that gives is only known when the statement runs, so the rest of it
sees a source of rows that are computed then.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from sqlglot import exp

from pandas import (
    DataFrame,
    Timedelta,
)
from pandas.lazy.expr import col
from pandas.lazy.frame import LazyDataFrame
from pandas.lazy.sql_frontend.binder import parts_of
from pandas.lazy.sql_frontend.errors import (
    SQLError,
    only,
    unsupported,
)
from pandas.lazy.sql_frontend.intervals import Interval
from pandas.lazy.sql_frontend.kinds import (
    NULL,
    Val,
)
from pandas.lazy.sql_frontend.recursion import (
    RowsWhenRun,
    SourceWhenRun,
    collected,
)
from pandas.lazy.sql_frontend.zones import zone_of
from pandas.lazy.types import (
    LazyDtype,
    Schema,
)

if TYPE_CHECKING:
    from pandas.lazy.sql_frontend.values import Values

_DAYS_OF_EVERY_MONTH = 28


def series_in(node: exp.Expr) -> list[exp.Expr]:
    """The series that a bound expression makes rows of."""
    return [
        part
        for part in parts_of(node)
        if isinstance(part, (exp.Explode, exp.ExplodingGenerateSeries))
    ]


def add_series(values: Values, node: exp.Expr) -> None:
    """Make the rows of ``values`` those of the series ``node``, known to it."""
    series = node
    if isinstance(node, exp.Explode):
        only(node, "this")
        series = node.this
    if not isinstance(series, (exp.GenerateSeries, exp.ExplodingGenerateSeries)):
        raise unsupported(node, "UNNEST of something else than a series")
    only(series, "start", "end", "step", "is_end_exclusive")
    ends = [values.column(series.args[name]) for name in ("start", "end")]
    if NULL in (values.value(series.args["start"]), values.value(series.args["end"])):
        raise unsupported(node, "a series from or to NULL")
    kinds = {values.kind(end) for end in ends}
    step: int | Interval = 1
    if series.args.get("step") is not None:
        step = values.constant(series.args["step"], "the step", (int, Interval))
    if kinds <= {"time", "date"} and isinstance(step, Interval):
        if any(zone_of(values, end) is not None for end in ends):
            raise unsupported(node, "a series of times with a zone")
        if step.length <= Timedelta(0) or (step.months and step.rest):
            raise unsupported(node, "this step")
        exprs, dtype = [values.moment(end) for end in ends], "datetime64[us]"
    elif kinds == {"int"} and isinstance(step, int) and step:
        exprs, dtype = [end.expr for end in ends], "int64"
    else:
        raise unsupported(node, f"a series from {' to '.join(sorted(kinds))}")
    names = values.names
    first, last = (names.fresh(end, True) for end in ("first", "last"))
    name = names.fresh("series", False)
    frame = values.relation.frame
    kept = frame.columns
    rows = _RowsOfSeries(
        frame.with_columns(
            *(expr.alias(end) for expr, end in zip(exprs, (first, last), strict=True))
        ),
        first,
        last,
        name,
        step,
        bool(series.args.get("is_end_exclusive")),
    )
    fields = {column: frame.schema[column] for column in kept}
    source = SourceWhenRun(
        rows, Schema({**fields, name: LazyDtype.from_pandas_dtype(np.dtype(dtype))})
    )
    values.relation.frame = LazyDataFrame(source, source.resolve_schema())
    values.known[node] = Val(col(name), False)


@dataclass
class _RowsOfSeries(RowsWhenRun):
    """The rows of ``frame``, without the columns ``first`` and ``last``, once for each
    value from one to the other, which is the column ``name``."""

    frame: LazyDataFrame
    first: str
    last: str
    name: str
    step: int | Interval
    without_end: bool

    def _run(self) -> DataFrame:
        found = collected(self.frame).dropna(subset=[self.first, self.last])
        held = "datetime64[us]" if isinstance(self.step, Interval) else "int64"
        start, end = (found[name].to_numpy(held) for name in (self.first, self.last))
        at, series = _series(start, end, self.step, self.without_end)
        rows = found.drop(columns=[self.first, self.last]).take(at)
        return rows.assign(**{self.name: series}).reset_index(drop=True)


def _series(
    start: np.ndarray, end: np.ndarray, step: int | Interval, without_end: bool
) -> tuple[np.ndarray, np.ndarray]:
    """The number of the row and the value, for each value of the series of all rows."""
    by: int | np.timedelta64
    if isinstance(step, Interval) and step.months:
        month, last = (x.astype("datetime64[M]") for x in (start, end))
        rest = start - month
        if (rest >= np.timedelta64(_DAYS_OF_EVERY_MONTH, "D")).any():
            raise SQLError("a series of months from the end of a month")
        by = np.timedelta64(step.months, "M")
        count = (last - month) // by + 1
    else:
        rest = None
        by = step.rest.to_timedelta64() if isinstance(step, Interval) else step
        month = start
        count = (end - start) // by + 1
    count = np.maximum(count, 0)
    at = np.repeat(np.arange(len(start)), count)
    nth = np.arange(len(at)) - np.repeat(np.cumsum(count) - count, count)
    series = month[at] + nth * by
    if rest is not None:
        series = series.astype("datetime64[us]") + rest[at]
    there = np.ones(len(at), dtype=bool)
    if rest is not None:
        # (the last month may have the end before the day)
        there = series <= end[at]
    if without_end:
        there &= series != end[at]
    return at[there], series[there]
