"""
The rolling time window both evaluators hand to pandas.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Literal,
    TypeAlias,
)

import numpy as np

from pandas.api.indexers import BaseIndexer
from pandas.lazy.naming import fresh_name

if TYPE_CHECKING:
    from pandas._typing import (
        DtypeObj,
        npt,
    )

    from pandas import DataFrame
    from pandas.lazy.backends.types import AggSpec

Side: TypeAlias = Literal["left", "right"]
RollingClosed: TypeAlias = Literal["right", "left", "both", "neither"]

# the statistics of a window, as pandas names them
ROLLING_FUNCTIONS = frozenset(
    {"sum", "mean", "min", "max", "count", "std", "var", "median"}
)


@dataclass(frozen=True)
class TimeRollingSpec:
    """A window of ``period`` ending at each row's time (``index_column``,
    sorted; within each ``by`` group when given), and the statistics taken
    over the rows in it: ``(output name, input column, function)`` each.

    Without a ``period``, the columns ``between`` hold the first and the last
    time of each row's window (None, or a missing value: no such end), and the
    rows can be in any order."""

    index_column: str
    period: str | None
    aggregates: tuple[AggSpec, ...]
    by: tuple[str, ...] = ()
    closed: RollingClosed = "right"
    between: tuple[str | None, str | None] | None = None

    @property
    def length(self) -> str:
        """The size of the window, as the plan shows it."""
        if self.between is None:
            return f"period={self.period}"
        start, end = self.between
        return f"between={start} and {end}"


class _Windows(BaseIndexer):
    """Windows whose first row, and the row after their last, are known."""

    start: npt.NDArray[np.int64]
    stop: npt.NDArray[np.int64]

    def get_window_bounds(
        self,
        num_values: int = 0,
        min_periods: int | None = None,
        center: bool | None = None,
        closed: str | None = None,
        step: int | None = None,
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
        return self.start, self.stop


def _is_sorted(values: npt.NDArray[np.int64]) -> bool:
    return bool((values[1:] >= values[:-1]).all())


def _windows_between(
    df: DataFrame, spec: TimeRollingSpec, between: tuple[str | None, str | None]
) -> dict[str, DataFrame]:
    """Each function of ``spec`` for its input columns, over the rows of the same
    ``by`` values whose time is between the two of a row."""
    from pandas import (
        DatetimeIndex,
    )

    ends = [None if name is None else DatetimeIndex(df[name]) for name in between]
    times = DatetimeIndex(df[spec.index_column])
    if times.hasnans:
        raise ValueError(f"rolling: {spec.index_column!r} has missing values")
    units = ["s", "ms", "us", "ns"]
    unit = max((x.unit for x in (times, *ends) if x is not None), key=units.index)
    moments = times.as_unit(unit).asi8
    group = np.zeros(1, dtype=np.int64)
    if spec.by:
        group = df.groupby(list(spec.by), sort=False, dropna=False).ngroup().to_numpy()
    # each row's group and time as one number; a window is a run of the rows in the
    # order of these. Every time of a group is above ``before`` and below ``after``.
    before, after = int(moments.min(initial=0)) - 1, int(moments.max(initial=0)) + 1
    width = after - before + 1
    ranks = None
    if int(group.max(initial=0) + 1) * width >= 2**63:
        ranks = np.unique(moments)
        before, after, width = -1, len(ranks), len(ranks) + 2
    group = group * width - before

    def keys_of(times: npt.NDArray[np.int64], side: Side) -> npt.NDArray[np.int64]:
        """The keys of the rows at ``times``, or if there are none of ones between
        those before and after them. ``side``: what comes at a time itself."""
        if ranks is None:
            return group + np.clip(times, before, after)
        places = np.searchsorted(ranks, times)
        if side == "right":
            # (the place of the last time before one that is not there)
            places -= ranks[np.minimum(places, len(ranks) - 1)] != times
        return group + places

    keys = keys_of(moments, "left")
    order = None if _is_sorted(keys) else np.argsort(keys, kind="stable")
    in_order = keys if order is None else keys[order]

    def position(
        end: DatetimeIndex | None, side: Side, open_end: int
    ) -> npt.NDArray[np.int64]:
        if end is None:
            found = np.broadcast_to(group + open_end, len(df))
        else:
            found = keys_of(end.as_unit(unit).asi8, side)
            if end.hasnans:
                found = np.where(end.isna(), group + open_end, found)
        return np.searchsorted(in_order, found, side=side)

    first = position(
        ends[0], "left" if spec.closed in ("left", "both") else "right", before
    )
    stop = position(
        ends[1], "right" if spec.closed in ("right", "both") else "left", after
    )
    stop = np.maximum(first, stop)
    # (pandas' minimum and maximum need windows that end later and later)
    asked = None
    if not (_is_sorted(first) and _is_sorted(stop)):
        asked = np.lexsort((first, stop))
        first, stop = first[asked], stop[asked]
        back = np.empty_like(asked)
        back[asked] = np.arange(len(asked))
    windows = _Windows(start=first, stop=stop)
    computed: dict[str, DataFrame] = {}
    for func in dict.fromkeys(func for *_, func in spec.aggregates):
        inputs = dict.fromkeys(c for _, c, f in spec.aggregates if f == func)
        values = df[list(inputs)]
        if order is not None:
            values = values.take(order).reset_index(drop=True)
        result = getattr(values.rolling(windows, min_periods=1), func)()
        if asked is not None:
            result = result.take(back).reset_index(drop=True)
        computed[func] = result
    return computed


def rolling_in_pandas(
    df: DataFrame, spec: TimeRollingSpec, dtypes: dict[str, DtypeObj]
) -> DataFrame:
    """One row per row of ``df``, in its order: the ``by`` columns, the
    time, and each statistic over the row's window, in its planned type
    (``dtypes``: float64 in the input column's storage; ``Series.rolling``
    returns NumPy float64 whatever goes in)."""
    from pandas import (
        DataFrame,
        RangeIndex,
    )

    df = df.reset_index(drop=True)
    columns = {name: df[name] for name in (*spec.by, spec.index_column)}
    if spec.between is not None:
        computed = _windows_between(df, spec, spec.between)
        for name, column, func in spec.aggregates:
            columns[name] = computed[func][column].astype(dtypes[name])
        return DataFrame(columns)
    assert spec.period is not None
    inputs = list(dict.fromkeys(column for _, column, _ in spec.aggregates))
    labels = {}
    if spec.by:
        # (eager's groups leave out their keys: a copy of one that is read as well)
        for column in inputs:
            if column in spec.by:
                labels[column] = fresh_name(f"{column}_values", df.columns)
                df[labels[column]] = df[column]
        inputs = [labels.get(column, column) for column in inputs]
        windows = df.groupby(list(spec.by), sort=False)[
            [spec.index_column, *inputs]
        ].rolling(spec.period, on=spec.index_column, closed=spec.closed)
    else:
        windows = df[[spec.index_column, *inputs]].rolling(
            spec.period, on=spec.index_column, closed=spec.closed
        )
    computed = {}
    for name, column, func in spec.aggregates:
        if func not in computed:
            result = getattr(windows, func)()
            if spec.by:
                # grouped rows come group by group: back to the input order
                result = result.droplevel(list(range(len(spec.by)))).sort_index()
            computed[func] = result
        values = computed[func][labels.get(column, column)]
        planned = dtypes[name]
        columns[name] = values if values.dtype == planned else values.astype(planned)
    out = DataFrame(columns)
    out.index = RangeIndex(len(out))
    return out
