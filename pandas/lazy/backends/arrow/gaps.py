"""
Missing values of Arrow columns of numbers, without a call of Arrow for each step.

Arrow's kernels go over the bits that tell which values are there one by one. Here the
values are copied, or left where they are, and only the bits are gone over, 64 at a
time.
"""

from __future__ import annotations

from bisect import bisect_right
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas._libs.lazy_pieces import fill_missing

from pandas.compat import pa_version_under25p0

from pandas.lazy.backends.arrow.chunks import unsliced
from pandas.lazy.backends.convert import arrow_values
from pandas.lazy.backends.ledger import counted_in_numpy
from pandas.lazy.backends.numpy.slices import (
    by_slices,
    in_slices,
    min_max,
)
from pandas.lazy.backends.types import (
    is_arrow,
    is_text_type,
)

if TYPE_CHECKING:
    from pandas.lazy.backends.ledger import CopyOf
    from pandas.lazy.backends.types import (
        ArrayLike,
        PyArrowArray,
    )

# The types whose missing values ``fill_missing`` writes over
_FILLED = (pa.float64(), pa.float32(), pa.int64())


def _chunks(arr: PyArrowArray) -> list[pa.Array]:
    return arr.chunks if isinstance(arr, pa.ChunkedArray) else [arr]


def _copied(arr: PyArrowArray, dtype: np.dtype, gap: float) -> np.ndarray:
    """The numbers of ``arr`` as ``dtype``, ``gap`` for a missing one."""
    chunks = [chunk for chunk in _chunks(arr) if len(chunk)]
    starts = np.cumsum([0, *map(len, chunks)]).tolist()
    out = np.empty(len(arr), dtype=dtype)

    def copy(lo: int, hi: int) -> None:
        # (a thread copies its share of all chunks)
        first = bisect_right(starts, lo) - 1
        for chunk, start in zip(chunks[first:], starts[first:], strict=False):
            if start >= hi:
                break
            a, b = max(lo, start), min(hi, start + len(chunk))
            place = out[a:b]
            place[:] = arrow_values(chunk)[a - start : b - start]
            if chunk.null_count:
                bits = np.frombuffer(chunk.buffers()[0], np.uint8)
                fill_missing(bits, chunk.offset + a - start, place, gap)

    if len(out):
        in_slices(len(out), copy)
    return out


def floats_with_nan(arr: PyArrowArray, what: CopyOf = "values") -> np.ndarray:
    """What ``to_numpy`` gives for a column of integers, float32 or float64: its own
    numbers if none is missing, in place if they are in one chunk, and otherwise floats
    with NaN for a missing one."""
    dtype = np.dtype(arr.type.to_pandas_dtype())
    start = perf_counter()
    if not arr.null_count:
        chunks = _chunks(arr)
        if len(chunks) == 1:
            return counted_in_numpy(arrow_values(chunks[0]), what, copied=False)
        return counted_in_numpy(_copied(arr, dtype, 0), what, copied=True, since=start)
    if dtype != np.float32:
        dtype = np.dtype(np.float64)
    return counted_in_numpy(_copied(arr, dtype, np.nan), what, copied=True, since=start)


def nan_as_missing(values: np.ndarray) -> pa.Array:
    """Floats as an Arrow array in the same memory, a missing value for NaN."""
    there = by_slices(len(values), bool, lambda lo, hi: values[lo:hi] == values[lo:hi])
    return present(values, there)


def present(values: np.ndarray, there: np.ndarray) -> pa.Array:
    """Numbers as an Arrow array in the same memory, a missing value where ``there`` is
    false."""
    kind = pa.from_numpy_dtype(values.dtype)
    values = np.ascontiguousarray(values)
    n = len(values)
    gaps = n - int(np.count_nonzero(there))
    bits = pa.py_buffer(np.packbits(there, bitorder="little")) if gaps else None
    buffers = [bits, pa.py_buffer(values)]
    return pa.Array.from_buffers(kind, n, buffers, null_count=gaps)


def filled(arr: PyArrowArray, value: object) -> PyArrowArray | None:
    """``arr`` with the number ``value`` for each missing one. None for other types than
    float64, float32 and int64, and for a number that the type does not hold."""
    if arr.type not in _FILLED or isinstance(value, (bool, np.bool_)):
        return None
    whole = arr.type == pa.int64()
    if not isinstance(
        value, (int, np.integer) if whole else (int, float, np.integer, np.floating)
    ):
        return None
    dtype = np.dtype(arr.type.to_pandas_dtype())
    if whole:
        if not -(2**63) <= int(value) < 2**63:
            return None
    elif not abs(value) <= 2**53:  # type: ignore[operator]
        # (NaN, or a number that the type may round or not hold: Arrow decides)
        return None
    whole_column = pa.array(_copied(arr, dtype, value))  # type: ignore[arg-type]
    if isinstance(arr, pa.ChunkedArray):
        return pa.chunked_array([whole_column])
    return whole_column


def has_nan(arr: PyArrowArray) -> bool:
    """Whether there may be NaN among the floats of ``arr``. (Where a value is missing
    any number may be.)"""
    return any(bool(np.isnan(arrow_values(chunk)).any()) for chunk in _chunks(arr))


def outer_ends(arr: PyArrowArray) -> tuple[int, int]:
    """Two integers with all those of ``arr`` between them. (Where a value is missing
    any number may be.)"""
    ends = [min_max(arrow_values(chunk)) for chunk in _chunks(arr) if len(chunk)]
    return min(low for low, _ in ends), max(high for _, high in ends)


def value_where(condition: pa.Array, value: PyArrowArray) -> pa.Array | None:
    """``value`` where ``condition`` is true, and missing elsewhere: with the values of
    ``value`` left where they are. None for other types than numbers, times and texts,
    and for several chunks. No condition is missing."""
    if isinstance(value, pa.ChunkedArray):
        if value.num_chunks != 1:
            return None
        value = value.chunk(0)
    kind = value.type
    if pa.types.is_string(kind) or pa.types.is_large_string(kind):
        width = 4 if pa.types.is_string(kind) else 8
    elif pa.types.is_boolean(kind) or not pa.types.is_primitive(kind):
        return None
    else:
        width = kind.bit_width // 8
    n = len(value)
    if not n or value.buffers()[1] is None:
        return None
    if value.null_count:
        condition = pc.and_(condition, value.is_valid())
    # one offset holds for the bits and for the values
    if value.offset < condition.offset:
        condition = pa.concat_arrays([condition])
        if condition.offset > value.offset:
            return None
    bits = condition.buffers()[1]
    values, *texts = value.buffers()[1:]
    values = values.slice((value.offset - condition.offset) * width)
    return pa.Array.from_buffers(
        kind,
        n,
        [bits, values, *texts],
        null_count=n - condition.true_count,
        offset=condition.offset,
    )


def if_else(
    condition: ArrayLike,
    value: PyArrowArray | pa.Scalar,
    otherwise: PyArrowArray | pa.Scalar,
) -> PyArrowArray:
    """``pc.if_else``, also right for texts before Arrow 24. There it reads wrong texts
    from a slice, and from pieces that do not begin at the same rows (GH#64320)."""
    if pa_version_under25p0 and (
        is_text_type(value.type) or is_text_type(otherwise.type)
    ):
        condition, value, otherwise = (
            unsliced(x) if is_arrow(x) else x for x in (condition, value, otherwise)
        )
    return pc.if_else(condition, value, otherwise)
