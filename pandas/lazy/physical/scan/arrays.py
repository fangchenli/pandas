"""Columns of a file as the engine's arrays, in the types that eager pandas reads."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa

from pandas._libs.tslibs import iNaT

from pandas.lazy.backends.array_eval import arrow_nan_to_null
from pandas.lazy.backends.arrow.chunks import one_chunk
from pandas.lazy.backends.convert import (
    concat_parts,
    eager_source_columns,
)
from pandas.lazy.backends.types import (
    INDEX_COL_NAME,
    ArrayDict,
    is_arrow,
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
    that eager reads as NumPy of the same layout; None for another column."""
    if dt is None or dt.numpy_dtype is None or dt.arrow_type is not None:
        return None
    if dt.na_semantics == "na" or not (
        pa.types.is_integer(kind)
        or pa.types.is_floating(kind)
        or (pa.types.is_timestamp(kind) and kind.tz is None)
    ):
        return None
    dtype = np.dtype(dt.numpy_dtype)
    if np.dtype(kind.to_pandas_dtype()).newbyteorder("=") != dtype and not (
        pa.types.is_timestamp(kind) and dtype == np.dtype(f"M8[{kind.unit}]")
    ):
        return None
    return dtype


def _plain_values(
    column: pa.Array | pa.ChunkedArray, dt: LazyDtype | None
) -> np.ndarray | None:
    """The values of a scanned number or naive timestamp column that eager
    reads as NumPy of the same layout, where they lie if they are in one piece;
    None for another column, one with missing values, or memory that must not be
    written to (kernels take writable arrays)."""
    dtype = plain_dtype(column.type, dt)
    if dtype is None or column.null_count:
        return None
    column = one_chunk(column)
    values = column.buffers()[1]
    if values is None or not values.is_mutable:
        return None
    n = len(column)
    return np.frombuffer(values, dtype, n, column.offset * dtype.itemsize)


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
            dt = schema.fields.get(name)
            plain: ArrayLike | None = _plain_values(batch.column(name), dt)
            if dt is not None and dt.arrow_type == pa.date32():
                # (optimize/arrow_dates.py)
                plain = batch.column(name).cast(pa.date32())
            if plain is not None:
                direct[name] = plain
    if direct:
        rest = [n for n in batch.schema.names if n not in direct]
        converted = eager_source_columns(batch.select(rest), dtype_backend)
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
    for chunk in column.chunks:
        n, values = len(chunk), chunk.buffers()[1]
        place = out[start : start + n]
        if values is not None:
            offset = chunk.offset * out.dtype.itemsize
            place[:] = np.frombuffer(values, out.dtype, n, offset)
        if chunk.null_count:
            missing = chunk.is_null().to_numpy(zero_copy_only=False)
            if out.dtype.kind == "f":
                place[missing] = np.nan
            else:
                place.view(np.int64)[missing] = iNaT
        start += n
    return True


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
