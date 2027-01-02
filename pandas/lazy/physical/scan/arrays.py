"""Columns of a file as the engine's arrays, in the types that eager pandas reads."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa

from pandas._libs.tslibs import iNaT

from pandas.lazy.backends.arrow.chunks import one_chunk
from pandas.lazy.backends.arrow.core import arrow_nan_to_null
from pandas.lazy.backends.convert import (
    concat_parts,
    eager_source_columns,
    record_conversion,
)
from pandas.lazy.backends.ledger import copied_to_numpy
from pandas.lazy.backends.types import (
    INDEX_COL_NAME,
    ArrayDict,
    is_arrow,
    is_text_type,
)
from pandas.lazy.physical.base import (
    ExecutionContext,
    PhysicalPlan,
    empty_schema_arrays,
)
from pandas.lazy.physical.join.composite import SelectedArrays

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pandas.lazy.backends.types import ArrayLike
    from pandas.lazy.types import (
        LazyDtype,
        Schema,
    )


def masked_arrow_type(dt: LazyDtype) -> pa.DataType | None:
    """The Arrow type a masked (Int/UInt/Float/boolean) column is stored as."""
    if (
        dt.na_semantics != "na"
        or dt.arrow_type is not None
        or dt.numpy_dtype is None
        or np.dtype(dt.numpy_dtype).kind not in "biuf"
    ):
        return None
    return pa.from_numpy_dtype(np.dtype(dt.numpy_dtype))


def plain_dtype(kind: pa.DataType, dt: LazyDtype | None) -> np.dtype | None:
    """The dtype of a number or naive timestamp column of the Arrow type ``kind``
    that eager reads as NumPy: that of the values in the file, or ``float64`` for
    whole numbers of which some are missing. None for another column."""
    if dt is None or dt.numpy_dtype is None or dt.arrow_type is not None:
        return None
    if dt.na_semantics == "na" or not (
        pa.types.is_integer(kind)
        or pa.types.is_floating(kind)
        or (pa.types.is_timestamp(kind) and kind.tz is None)
    ):
        return None
    dtype = np.dtype(dt.numpy_dtype)
    if pa.types.is_timestamp(kind):
        return dtype if dtype == np.dtype(f"M8[{kind.unit}]") else None
    if np.dtype(kind.to_pandas_dtype()) == dtype or (
        pa.types.is_integer(kind) and dtype == np.float64
    ):
        return dtype
    return None


def _in_place(column: pa.ChunkedArray, dtype: np.dtype) -> np.ndarray | None:
    """The values of a number or timestamp column where they lie; None if they are
    in pieces, of another type than ``dtype`` or some are missing, and for memory that
    must not be written to (kernels take writable arrays)."""
    if column.num_chunks != 1 or column.null_count:
        return None
    chunk = column.chunk(0)
    values = chunk.buffers()[1]
    if _value_dtype(chunk.type) != dtype or values is None or not values.is_mutable:
        return None
    return np.frombuffer(values, dtype, len(chunk), chunk.offset * dtype.itemsize)


def _value_dtype(kind: pa.DataType) -> np.dtype:
    """The dtype of the values of a number or timestamp column as Arrow holds them."""
    if pa.types.is_timestamp(kind):
        return np.dtype(f"M8[{kind.unit}]")
    return np.dtype(kind.to_pandas_dtype())


def _read_directly(column: pa.ChunkedArray, dt: LazyDtype | None) -> ArrayLike | None:
    """A scanned column of numbers, timestamps, booleans or texts as eager pandas
    would read it, without the way through a DataFrame; None for another column."""
    kind = column.type
    dtype = plain_dtype(kind, dt)
    if dtype is not None:
        values = _in_place(column, dtype)
        if values is None:
            values = np.empty(len(column), dtype)
            if not put_values(column, values, 0):
                return None
            record_conversion("source", "arrow->numpy", len(column))
        return values
    if dt is None:
        return None
    if dt.arrow_type == pa.date32():
        # (optimize/held_in_arrow.py)
        return column.cast(pa.date32())
    if dt.arrow_type is not None and pa.types.is_decimal(dt.arrow_type):
        return column.cast(dt.arrow_type)
    if dt.arrow_type == pa.large_string() and is_text_type(kind):
        return column.cast(pa.large_string())
    return None


def scanned_arrays(
    batch: pa.RecordBatch,
    dtype_backend: str | None,
    row_offset: int,
    columns: list[str] | None = None,
    schema: Schema | None = None,
    index: bool = True,
) -> ArrayDict:
    """One scanned Arrow batch as engine arrays, in eager pandas' dtypes.

    The source boundary is where each column's storage is set, exactly as
    ``read_parquet``/``read_csv`` would set it; nothing downstream converts.
    The row index is a NumPy ``int64`` range, as eager's ``RangeIndex``
    (not made with ``index=False`` when a column carries the row count).
    """
    if columns is not None:
        names = [c for c in columns if c in batch.schema.names]
        if names != batch.schema.names:
            batch = batch.select(names)
    # a masked column (Int64, Float64, boolean) is stored in Arrow: the
    # scanned column already is that storage, so it is kept as read rather
    # than converted to the masked array and back
    # (its NaNs are missing values, as ``FloatingArray`` reads them)
    direct = {
        name: arrow_nan_to_null(batch.column(name))
        for name in batch.schema.names
        if schema is not None
        and name in schema
        and masked_arrow_type(schema[name]) == batch.schema.field(name).type
    }
    if dtype_backend is None and schema is not None:
        for name in batch.schema.names:
            if name not in direct and name in schema:
                column = batch.column(name)
                if isinstance(column, pa.Array):
                    column = pa.chunked_array([column])
                found = _read_directly(column, schema[name])
                if found is not None:
                    direct[name] = found
    if direct:
        rest = [n for n in batch.schema.names if n not in direct]
        converted = (
            eager_source_columns(batch.select(rest), dtype_backend) if rest else {}
        )
        arrays = {
            n: direct[n] if n in direct else converted[n] for n in batch.schema.names
        }
    else:
        arrays = eager_source_columns(batch, dtype_backend)
    if schema is not None:
        # eager reads the whole file: an int/bool batch without nulls takes
        # the file-wide float64/object dtype when the column has nulls
        for name, arr in arrays.items():
            dt = schema[name] if name in schema else None
            target = dt.numpy_dtype if dt is not None else None
            if not isinstance(arr, np.ndarray) or target is None:
                continue
            if (arr.dtype.kind in "iu" and target.kind == "f") or (
                arr.dtype.kind == "b" and target.kind == "O"
            ):
                arrays[name] = arr.astype(target)
    if index or not arrays:
        arrays[INDEX_COL_NAME] = np.arange(
            row_offset, row_offset + batch.num_rows, dtype=np.int64
        )
    return arrays


def cut(
    arrays: ArrayDict, mask: np.ndarray, keep: list[str] | None
) -> ArrayDict | None:
    """The columns ``keep`` (all: None) of ``arrays`` at the rows of
    ``mask`` (a NumPy column by the mask, an Arrow one by Arrow's filter);
    None when it keeps none."""
    kept = int(np.count_nonzero(mask))
    if kept == 0:
        return None
    if keep is not None:
        arrays = {name: arrays[name] for name in keep}
    if kept == len(mask):
        return arrays
    arrow_mask = None
    for name, arr in arrays.items():
        if isinstance(arr, np.ndarray):
            arrays[name] = arr[mask]
        else:
            if arrow_mask is None:
                arrow_mask = pa.array(mask)
            arrays[name] = arr.filter(arrow_mask)
    return arrays


def index_if_read(arrays: ArrayDict, context: ExecutionContext) -> ArrayDict:
    """A file scan's (fresh) arrays without their row index when nothing
    reads it (``ExecutionContext.source_index_read``) and a data column
    carries the row count."""
    if not context.source_index_read and INDEX_COL_NAME in arrays and len(arrays) > 1:
        # (in place: a dict of late columns would gather them if copied)
        del arrays[INDEX_COL_NAME]
    return arrays


def through_operators(
    operators: Sequence[PhysicalPlan], arrays: ArrayDict, context: ExecutionContext
) -> ArrayDict:
    """A batch run through ``operators``, which work row by row."""
    from pandas.lazy.physical.base import PrecomputedInput
    from pandas.lazy.physical.children import with_inputs

    for op in operators:
        child = op.children()[0]
        arrays = with_inputs(
            op, [PrecomputedInput(arrays=arrays, schema=child.output_schema)]
        ).execute(context)
        if isinstance(arrays, SelectedArrays):
            # (a filter below a join only marks its rows, for a table read whole)
            arrays = arrays.materialize()
    return arrays


def concat_scanned(batches: list[ArrayDict]) -> ArrayDict:
    """Batches of a file as one, each column in its own storage and in one piece."""
    result: ArrayDict = {}
    for name in dict.fromkeys(name for batch in batches for name in batch):
        merged = concat_parts([b[name] for b in batches if name in b], "scan_concat")
        result[name] = one_chunk(merged) if is_arrow(merged) else merged
    return result


def empty_scanned(schema: Schema) -> ArrayDict:
    """Zero-row arrays in each column's schema storage."""

    arrays = empty_schema_arrays(schema)
    arrays[INDEX_COL_NAME] = np.array([], dtype=np.int64)
    return arrays


def put_values(column: pa.ChunkedArray, out: np.ndarray, start: int) -> bool:
    """Write a column of ``plain_dtype`` to ``out`` from the row ``start``, a missing
    value as NaN or NaT. False if a missing one has no such value."""
    if column.null_count and out.dtype.kind in "iu":
        return False
    held = _value_dtype(column.type)
    for chunk in column.chunks:
        n, (valid, values) = len(chunk), chunk.buffers()
        place = out[start : start + n]
        if values is not None:
            place[:] = np.frombuffer(values, held, n, chunk.offset * held.itemsize)
        if chunk.null_count:
            _fill_missing(chunk, valid, place)
        start += n
    return True


def _fill_missing(chunk: pa.Array, valid: pa.Buffer | None, place: np.ndarray) -> None:
    """Write NaN or NaT to ``place`` where a value of ``chunk`` is missing."""
    from pandas._libs.lazy_pieces import fill_missing

    if place.dtype.kind == "M":
        place = place.view(np.int64)
    missing = iNaT if place.dtype == np.int64 else np.nan
    if valid is None or place.dtype == np.float16:
        place[copied_to_numpy(chunk.is_null(), "mask")] = missing
    else:
        fill_missing(np.frombuffer(valid, np.uint8), chunk.offset, place, missing)


# The share of the machine's memory the columns of a scan may take to be
# read in one piece (see ``PhysicalParquetScan.reads_whole``)
_WHOLE_READ_MEMORY_SHARE = 0.25


def whole_read_budget() -> int | None:
    """Bytes a scan read in one piece may decode to; None when the machine's
    memory is not known."""
    try:
        total = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, ValueError, OSError):
        return None
    return int(total * _WHOLE_READ_MEMORY_SHARE) if total > 0 else None


# Row groups read for a sample of a column at most, and the values from each
SAMPLED_GROUPS = 64
