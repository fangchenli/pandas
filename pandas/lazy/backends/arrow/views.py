"""
Arrow columns read where they lie.

The buffer of values of an Arrow array of numbers or times is laid out as a NumPy array
is, so a kernel written for NumPy columns can read it: no copy, about a microsecond.
Only missing values are kept elsewhere, and several chunks are several buffers, so a
column with either has no view.
"""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    cast,
)

import numpy as np
import pyarrow as pa

from pandas.core.dtypes.dtypes import ArrowDtype

from pandas.core.arrays import NumpyExtensionArray

from pandas.lazy.backends.types import is_arrow

if TYPE_CHECKING:
    from pandas.api.extensions import ExtensionArray


def viewed_dtype(kind: pa.DataType | None) -> np.dtype | None:
    """The dtype that the values of an Arrow type have in memory. None for types other
    than integers, float32, float64 and times without a zone."""
    if kind is None:
        return None
    if pa.types.is_integer(kind) or kind in (pa.float32(), pa.float64()):
        return np.dtype(kind.to_pandas_dtype())
    if pa.types.is_timestamp(kind) and kind.tz is None:
        return np.dtype(f"M8[{kind.unit}]")
    return None


def number_view(values: object) -> np.ndarray | None:
    """The values of an Arrow column in place, or None if that would take a copy or lose
    a missing value."""
    if not is_arrow(values) or viewed_dtype(values.type) is None or values.null_count:
        return None
    if isinstance(values, pa.ChunkedArray):
        if values.num_chunks != 1:
            return None
        values = values.chunk(0)
    return cast("pa.Array", values).to_numpy(zero_copy_only=True)


def whole_numbers(values: ExtensionArray) -> np.ndarray | None:
    """The integers of a column of a frame in place, or None for other columns, and for
    Arrow ones with missing values or in several chunks."""
    if isinstance(values.dtype, ArrowDtype):
        found = number_view(values._pa_array)  # type: ignore[attr-defined]
    else:
        found = values.to_numpy() if isinstance(values, NumpyExtensionArray) else None
    return found if found is not None and found.dtype.kind in "iu" else None
