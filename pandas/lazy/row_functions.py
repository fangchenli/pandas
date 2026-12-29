"""Functions of each value: roots, logarithms, and the starts of months.

Arrow columns are computed by Arrow, others by NumPy.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pyarrow.compute as pc

from pandas.core.dtypes.dtypes import (
    ArrowDtype,
    DatetimeTZDtype,
)

from pandas import (
    Series,
    Timedelta,
)
from pandas.lazy.backends.arrow.core import arrow_nan_to_null

if TYPE_CHECKING:
    from collections.abc import Callable

    import pyarrow as pa

_OF_ARROW = {
    "sqrt": pc.sqrt,
    "exp": pc.exp,
    "log": pc.ln,
    "log2": pc.log2,
    "log10": pc.log10,
    "log1p": pc.log1p,
    "floor": pc.floor,
    "ceil": pc.ceil,
}


def _by_arrow(
    values: Series, func: Callable[[pa.ChunkedArray], pa.ChunkedArray]
) -> Series:
    array = values.array
    result = arrow_nan_to_null(func(array._pa_array))  # type: ignore[attr-defined]
    out = type(array)(result)  # type: ignore[call-arg]
    return Series(out, index=values.index, name=values.name)


def number_function(name: str, values: Series) -> Series:
    whole = values.dtype.kind in "iub"
    if whole and name in ("floor", "ceil"):
        return values
    if isinstance(values.dtype, ArrowDtype):
        if whole:
            values = values.astype("double[pyarrow]")
        return _by_arrow(values, _OF_ARROW[name])
    if whole:
        # (NumPy's result for a short integer would be a short float)
        masked = not isinstance(values.dtype, np.dtype)
        values = values.astype("Float64" if masked else "float64")
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        return getattr(np, name)(values)


def round_away(values: Series, decimals: int) -> Series:
    """To a number of decimals, halves away from zero."""
    if values.dtype.kind != "f":
        arrow, plain = isinstance(values.dtype, ArrowDtype), values.dtype
        masked = "Float64" if not isinstance(plain, np.dtype) else "float64"
        values = values.astype("double[pyarrow]" if arrow else masked)
    scale = 10.0 ** abs(decimals)
    size = values.abs() * scale if decimals > 0 else values.abs() / scale
    whole = number_function("floor", size)
    whole = whole.mask((size - whole >= 0.5).fillna(False).astype(bool), whole + 1)
    size = whole / scale if decimals > 0 else whole * scale
    return size.mask((values < 0).fillna(False).astype(bool), -size)


def truncate(values: Series, unit: str) -> Series:
    """The start of the month, quarter or year of each time."""
    if isinstance(values.dtype, ArrowDtype):
        return _by_arrow(values, lambda array: pc.floor_temporal(array, unit=unit))
    return _on_the_wall(values, lambda times: _truncated(times, unit))


def month_end(values: Series) -> Series:
    """The start of the last day of the month of each time."""
    day = Timedelta(days=1)
    if isinstance(values.dtype, ArrowDtype):
        following = _by_arrow(
            values,
            lambda array: pc.ceil_temporal(
                array, unit="month", ceil_is_strictly_greater=True
            ),
        )
        return following - day
    return _on_the_wall(
        values,
        lambda times: (
            (times.astype("M8[M]") + np.timedelta64(1, "M")).astype("M8[D]")
            - np.timedelta64(1, "D")
        ),
    )


def _truncated(times: np.ndarray, unit: str) -> np.ndarray:
    if unit == "year":
        return times.astype("M8[Y]")
    months = times.astype("M8[M]")
    if unit == "quarter":
        after = months.view("int64") % 3
        return months - np.where(np.isnat(months), 0, after).astype("m8[M]")
    return months


def _on_the_wall(values: Series, func: Callable[[np.ndarray], np.ndarray]) -> Series:
    """``func`` of the times that the clocks of the zone show."""
    zone = values.dtype.tz if isinstance(values.dtype, DatetimeTZDtype) else None
    times = values.dt.tz_localize(None) if zone is not None else values
    array = times.to_numpy()
    out = Series(func(array).astype(array.dtype), index=values.index, name=values.name)
    return out if zone is None else out.dt.tz_localize(zone)
