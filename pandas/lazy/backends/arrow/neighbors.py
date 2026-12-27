"""Kernels that read the rows before or after, for a column held in Arrow. (Arrow has no
differences or interpolation: eager pandas computes them.)"""

from typing import Any

import pyarrow as pa
import pyarrow.compute as pc

from pandas.lazy.backends import (
    KernelUnavailable,
    register_kernel,
)
from pandas.lazy.backends.arrow.chunks import unsliced
from pandas.lazy.backends.types import PyArrowArray


@register_kernel("shift", "arrow")
def arrow_shift(
    arr: PyArrowArray, periods: int = 1, fill_value: Any = None
) -> PyArrowArray:
    """Shift array values by specified number of periods."""
    # Arrow-native: slice and pad with nulls (or fill_value). Ints keep their
    # type (nulls, not a float NaN cast) and the column never leaves Arrow.
    if isinstance(arr, pa.ChunkedArray):
        arr = unsliced(arr)
    n = len(arr)
    k = min(abs(periods), n)
    if fill_value is None:
        pad = pa.nulls(k, type=arr.type)
    else:
        fill = pa.scalar(fill_value)
        if fill.type != arr.type:
            fill = fill.cast(arr.type)
        pad = pa.repeat(fill, k)
    if periods >= 0:
        return pa.concat_arrays([pad, arr.slice(0, n - k)])
    return pa.concat_arrays([arr.slice(k), pad])


@register_kernel("lag", "arrow")
def arrow_lag(
    arr: PyArrowArray, periods: int = 1, fill_value: Any = None
) -> PyArrowArray:
    """The values ``periods`` rows before."""
    return arrow_shift(arr, abs(periods), fill_value)


@register_kernel("lead", "arrow")
def arrow_lead(
    arr: PyArrowArray, periods: int = 1, fill_value: Any = None
) -> PyArrowArray:
    """The values ``periods`` rows after."""
    return arrow_shift(arr, -abs(periods), fill_value)


@register_kernel("ffill", "arrow")
def arrow_ffill(arr: PyArrowArray, limit: int | None = None) -> PyArrowArray:
    """Forward fill missing values."""
    # PyArrow has fill_null_forward
    if limit is None:
        return pc.fill_null_forward(arr)

    # A limited fill has no Arrow kernel; eager pandas handles it.
    raise KernelUnavailable("ffill with limit")


@register_kernel("bfill", "arrow")
def arrow_bfill(arr: PyArrowArray, limit: int | None = None) -> PyArrowArray:
    """Backward fill missing values."""
    # PyArrow has fill_null_backward
    if limit is None:
        return pc.fill_null_backward(arr)

    # A limited fill has no Arrow kernel; eager pandas handles it.
    raise KernelUnavailable("bfill with limit")
