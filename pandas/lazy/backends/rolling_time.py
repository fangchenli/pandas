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

from pandas.lazy.naming import fresh_name

if TYPE_CHECKING:
    from pandas._typing import DtypeObj

    from pandas import DataFrame
    from pandas.lazy.backends.types import AggSpec

RollingClosed: TypeAlias = Literal["right", "left", "both", "neither"]

# the statistics of a window, as pandas names them
ROLLING_FUNCTIONS = frozenset(
    {"sum", "mean", "min", "max", "count", "std", "var", "median"}
)


@dataclass(frozen=True)
class TimeRollingSpec:
    """A window of ``period`` ending at each row's time (``index_column``,
    sorted; within each ``by`` group when given), and the statistics taken
    over the rows in it: ``(output name, input column, function)`` each."""

    index_column: str
    period: str
    aggregates: tuple[AggSpec, ...]
    by: tuple[str, ...] = ()
    closed: RollingClosed = "right"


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
    computed: dict[str, DataFrame] = {}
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
