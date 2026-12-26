"""Physical plan — scans operators (split from physical.py)."""

from __future__ import annotations

from collections import deque
from contextlib import closing
from dataclasses import (
    dataclass,
    field,
    replace,
)
import glob as glob_module
import itertools
import os
from typing import (
    TYPE_CHECKING,
    Any,
    TypeVar,
    cast,
)

import numpy as np
import pyarrow as pa
from pyarrow import csv
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from pandas._config import is_nan_na

from pandas._libs.tslibs import iNaT

from pandas.lazy.backends.array_eval import (
    ArrayEvaluator,
    arrow_nan_to_null,
)
from pandas.lazy.backends.arrow.chunks import (
    joined_as_large,
    one_chunk,
)
from pandas.lazy.backends.arrow.coded_text import texts_of
from pandas.lazy.backends.arrow.groupby import distinct_rows
from pandas.lazy.backends.convert import (
    column_array,
    concat_parts,
    csv_convert_options,
    eager_csv_nulls,
    eager_source_columns,
    extract_array,
    selection_mask,
    selection_to_arrow,
    selection_to_numpy,
)
from pandas.lazy.backends.csv_reader import (
    ColumnType,
    CSVReader,
    OtherTypes,
    SourceKey,
    column_names,
    source_files,
)
from pandas.lazy.backends.parquet_files import (
    footer,
    kept,
)
from pandas.lazy.backends.types import (
    INDEX_COL_NAME,
    ArrayDict,
    index_col_name,
)
from pandas.lazy.csv_pieces import (
    ColumnHasNulls,
    columns_with_nulls,
)
from pandas.lazy.expr import Expr
from pandas.lazy.expr_props import (
    child_nodes,
    split_conjuncts,
)
from pandas.lazy.ir import (
    Call,
    FieldRef,
    Literal as IRLiteral,
)
from pandas.lazy.optimize.utils import get_referenced_columns
from pandas.lazy.parquet_pieces import (
    has_view_types,
    resolve_paths,
    without_view_types,
)
from pandas.lazy.physical import parquet_late
from pandas.lazy.physical.base import (
    ExecutionContext,
    PhysicalPlan,
    empty_schema_arrays,
    get_ordered_columns,
)
from pandas.lazy.physical.join.composite import SelectedArrays
from pandas.lazy.physical.late import (
    raw_items,
    with_late,
)
from pandas.lazy.physical.parquet_filter import (
    FilterFirst,
    coded_columns,
    joined,
)
from pandas.lazy.threads import (
    READ_PREFIX,
    LazyPool,
    arrow_use_threads,
    shared_pool,
    thread_count,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
        Sequence,
    )

    from pandas import DataFrame
    from pandas.lazy.backends.types import ArrayLike
    from pandas.lazy.csv_pieces import CSVPieces
    from pandas.lazy.ir import IRNode
    from pandas.lazy.parquet_pieces import ParquetPieces
    from pandas.lazy.physical.range_parts import KeySample
    from pandas.lazy.physical.shared_reads import SharedRead
    from pandas.lazy.types import (
        LazyDtype,
        Schema,
    )


# =============================================================================
# Scan Nodes (Data Sources)
# =============================================================================

# Comparisons pushed into the Arrow dataset filter
_ARROW_COMPARISONS = {
    "greater": pc.greater,
    "greater_equal": pc.greater_equal,
    "less": pc.less,
    "less_equal": pc.less_equal,
    "equal": pc.equal,
    "not_equal": pc.not_equal,
}


def _masked_arrow_type(dt: LazyDtype) -> pa.DataType | None:
    """The Arrow type a masked (Int/UInt/Float/boolean) column is stored as."""
    if (
        dt.na_semantics != "na"
        or dt.arrow_type is not None
        or dt.numpy_dtype is None
        or np.dtype(dt.numpy_dtype).kind not in "biuf"
    ):
        return None
    return pa.from_numpy_dtype(np.dtype(dt.numpy_dtype))


def _plain_dtype(kind: pa.DataType, dt: LazyDtype | None) -> np.dtype | None:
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
    dtype = _plain_dtype(column.type, dt)
    if dtype is None or column.null_count:
        return None
    column = one_chunk(column)
    values = column.buffers()[1]
    if values is None or not values.is_mutable:
        return None
    n = len(column)
    return np.frombuffer(values, dtype, n, column.offset * dtype.itemsize)


def _scanned_arrays(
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
        and _masked_arrow_type(schema[name]) == batch.schema.field(name).type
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


# Rows of each batch Arrow's scanner decodes for a scan read whole without
# a filter: the batches are joined anyway, and small ones cost (20M URLs:
# 0.79 s in batches of 64K rows, 0.49 s in batches of 1M). With a filter,
# the batches read ahead are held before it: TPC-H q19 at SF-10 took
# 2.4 GB at the peak in batches of 1M rows, 1.3 GB in the usual ones.
_WHOLE_BATCH_ROWS = 1 << 20

# Rows of the row groups one task reads and tests when a scan read whole
# tests its predicate itself: smaller ones cost more to hand out and join
# than they gain (TPC-H orders at SF-10: 122 groups of 123K rows).
_TASK_ROWS = 1 << 19


def _cut(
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


def searches_text(ir: IRNode) -> bool:
    """Whether a predicate looks for a substring, which the engine's
    kernels test much faster than Arrow's filter
    (``pc.match_substring``)."""
    if isinstance(ir, Call) and ir.function == "str_contains":
        return True
    return any(searches_text(c) for c in child_nodes(ir) or ())


def _index_if_read(arrays: ArrayDict, context: ExecutionContext) -> ArrayDict:
    """A file scan's (fresh) arrays without their row index when nothing
    reads it (``ExecutionContext.source_index_read``) and a data column
    carries the row count."""
    if not context.source_index_read and INDEX_COL_NAME in arrays and len(arrays) > 1:
        # (in place: a dict of late columns would gather them if copied)
        del arrays[INDEX_COL_NAME]
    return arrays


# Tasks read beyond one per thread, so that a thread that finishes before
# the task the batches wait on starts another
_READ_AHEAD = 2

# With more files than these, one is closed after each task
_FILES_KEPT_OPEN = 32

# A read of a file's row groups: (file fragment, row group ids, the number
# in the whole scan of each row group's first row).
_Task = tuple["ds.ParquetFileFragment", list[int], list[int]]


def _read_in_order(
    tasks: list[_Task],
    read_task: Callable[[pq.ParquetFile, _Task, bool], ArrayDict | None],
    coded: Callable[[_Task], list[str] | None],
) -> Iterator[ArrayDict]:
    """``read_task`` of the open file and row groups of each task, in order
    (None results left out); up to a thread per core read side by side, each
    decoding its own row groups. With fewer tasks than cores each is told
    (its last argument) to decode its columns side by side too. ``coded``:
    the text columns of a task's file to read as dictionary codes."""
    metadata: dict[str, pq.FileMetaData] = {}
    for fragment, _, _ in tasks:
        if fragment.path not in metadata:
            metadata[fragment.path] = fragment.metadata

    # Files that no thread reads at the moment. (Opening one takes 1 to 3 ms, a
    # tenth of reading a task; one reader serves one thread at a time.)
    idle: dict[tuple[str, tuple[str, ...]], list[pq.ParquetFile]] = {}

    def read(task: _Task) -> ArrayDict | None:
        fragment = task[0]
        names = coded(task) or []
        files = idle.setdefault((fragment.path, tuple(names)), [])
        try:
            file = files.pop()
        except IndexError:
            file = pq.ParquetFile(
                fragment.path,
                filesystem=fragment.filesystem,
                metadata=metadata[fragment.path],
                read_dictionary=names,
                pre_buffer=False,
            )
        arrays = read_task(file, task, few)
        if len(metadata) <= _FILES_KEPT_OPEN:
            files.append(file)
        return arrays

    width = max(thread_count(), 1)
    few = len(tasks) < width and arrow_use_threads()
    # (with cores to spare, the kernels may use them too)
    prefix = "lazy-scan-read" if few else READ_PREFIX
    with LazyPool(max_workers=width, thread_name_prefix=prefix) as pool:
        pending: deque[Any] = deque()
        it = iter(tasks)
        for task in itertools.islice(it, width + _READ_AHEAD):
            pending.append(pool.submit(read, task))
        while pending:
            arrays = pending.popleft().result()
            nxt = next(it, None)
            if nxt is not None:
                pending.append(pool.submit(read, nxt))
            if arrays is not None:
                yield arrays


def _arrow_mask(table: pa.Table, test: pc.Expression, predicate: Expr) -> np.ndarray:
    """The rows of ``table`` that ``predicate`` keeps, tested as the Arrow
    filter ``test``, as a mask."""
    read = table.select(sorted(get_referenced_columns(predicate)))
    numbered = read.append_column(_ROW_NUMBER, pa.array(np.arange(table.num_rows)))
    mask = np.zeros(table.num_rows, dtype=bool)
    mask[numbered.filter(test).column(_ROW_NUMBER).to_numpy()] = True
    return mask


def _narrowed(mask: np.ndarray, among: np.ndarray | None) -> np.ndarray:
    return mask if among is None else np.logical_and(mask, among)


def _row_numbers(task: _Task) -> np.ndarray:
    """The number in the whole scan of each row of a task's row groups."""
    fragment, groups, firsts = task
    sizes = {g.id: g.num_rows for g in fragment.row_groups}
    return np.concatenate(
        [
            np.arange(f, f + sizes[g], dtype=np.int64)
            for g, f in zip(groups, firsts, strict=True)
        ]
    )


def _in_one_piece(arrays: ArrayDict) -> ArrayDict:
    """``arrays`` without chunks."""
    for name, arr in arrays.items():
        if isinstance(arr, pa.ChunkedArray):
            arrays[name] = one_chunk(arr)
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


def _concat_scanned(batches: list[ArrayDict]) -> ArrayDict:
    """Concatenate scanned batches column by column, each in its own format."""
    result: ArrayDict = {}
    for col_name in get_ordered_columns(batches):
        parts = [batch[col_name] for batch in batches if col_name in batch]
        if not parts:
            continue
        # concat_parts keeps each storage, promotes differing types, and
        # sends batches in different storage (a masked column flips between
        # NumPy and Arrow by row group) to eager as a recorded fallback
        merged = concat_parts(parts, "scan_concat")
        if isinstance(merged, pa.ChunkedArray):
            merged = one_chunk(merged)
        result[col_name] = merged
    return result


def _empty_scanned(schema: Schema) -> ArrayDict:
    """Zero-row arrays in each column's schema storage."""

    arrays = empty_schema_arrays(schema)
    arrays[INDEX_COL_NAME] = np.array([], dtype=np.int64)
    return arrays


# Rows of the row groups that a thread decodes at once for ``_read_numbers``: more
# do not stay in its cache. (Below as many rows as the second, there is little to
# gain.)
_PLACED_ROWS = 1 << 18
_PLACED_MIN_ROWS = 1 << 20


def _placed_tasks(
    fragments: list[ds.ParquetFileFragment],
) -> tuple[list[_Task], int]:
    """All row groups in tasks of ``_PLACED_ROWS`` or a little more, each with the
    number of its first row, and how many rows there are."""
    tasks: list[_Task] = []
    n = 0
    for fragment in fragments:
        groups: list[int] = []
        start = n
        for group in fragment.row_groups:
            groups.append(group.id)
            n += group.num_rows
            if n - start >= _PLACED_ROWS:
                tasks.append((fragment, groups, [start]))
                groups, start = [], n
        if groups:
            tasks.append((fragment, groups, [start]))
    return tasks, n


def _put_values(column: pa.ChunkedArray, out: np.ndarray, start: int) -> bool:
    """Write a column of ``_plain_dtype`` to ``out`` from the row ``start``, a missing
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


_Rows = TypeVar("_Rows", pa.Table, pa.RecordBatch)

# The row-number column added to find the positions of matching rows
_ROW_NUMBER = "__lazy_scan_row__"

# The share of the machine's memory the columns of a scan may take to be
# read in one piece (see ``PhysicalParquetScan.reads_whole``)
_WHOLE_READ_MEMORY_SHARE = 0.25


def _whole_read_budget() -> int | None:
    """Bytes a scan read in one piece may decode to; None when the machine's
    memory is not known."""
    try:
        total = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, ValueError, OSError):
        return None
    return int(total * _WHOLE_READ_MEMORY_SHARE) if total > 0 else None


def _decoded_size(
    metadata: pq.FileMetaData,
    columns: tuple[str, ...] | None,
    row_groups: list[int] | None = None,
) -> int:
    """About the bytes the ``columns`` of one Parquet file decode to: the
    first row group's uncompressed size for them, scaled to the rows of the
    file, or of those ``row_groups`` of it."""
    if metadata.num_row_groups == 0 or metadata.num_rows == 0:
        return 0
    n_rows = metadata.num_rows
    if row_groups is not None:
        n_rows = sum(metadata.row_group(g).num_rows for g in row_groups)
    group = metadata.row_group(0)
    if columns is None:
        size = group.total_byte_size
    else:
        wanted = set(columns)
        size = 0
        for i in range(group.num_columns):
            chunk = group.column(i)
            if chunk.path_in_schema.split(".")[0] in wanted:
                size += chunk.total_uncompressed_size
    return int(size * n_rows / max(group.num_rows, 1))


# Row groups read for a sample of a column at most, and the values from each
_SAMPLED_GROUPS = 64
_SAMPLED_ROWS = 1 << 12


@dataclass
class PhysicalScan(PhysicalPlan):
    """
    Physical scan of a DataFrame source.

    This is a leaf node that reads from an in-memory DataFrame.
    Extracts arrays from DataFrame and stores index as special columns.
    """

    df: DataFrame
    schema: Schema
    # the columns to read (None: all), set by column pruning
    columns: tuple[str, ...] | None = None

    def execute(self, context: ExecutionContext) -> ArrayDict:
        import pandas as pd

        arrays: ArrayDict = {}

        # Extract data columns, from their blocks (no Series a column)
        df = self.df
        if self.columns is None:
            for i, col in enumerate(df.columns):
                arrays[col] = column_array(df._get_column_array(i))
        else:
            get_loc = df.columns.get_loc
            for col in self.columns:
                # (one position: the source's labels are unique)
                at = cast("int", get_loc(col))
                arrays[col] = column_array(df._get_column_array(at))

        # Always extract source index as special column(s)
        # This is needed for:
        # 1. reset_index() to work (adds index as column)
        # 2. Filters/joins to track row correspondence
        # Whether the index is reconstructed at the end depends on preserve_index
        # OR whether there's an explicit set_index() in the plan (which marks
        # the context as having a user-specified index).
        if isinstance(self.df.index, pd.MultiIndex):
            context.index_is_multi = True
            context.index_names = list(self.df.index.names)
            if arrays and not context.source_index_read:
                return arrays
            for i in range(self.df.index.nlevels):
                col_name = index_col_name(i)
                arrays[col_name] = extract_array(self.df.index._get_level_values(i))
        else:
            context.index_is_multi = False
            context.index_names = [self.df.index.name]  # type: ignore[list-item]
            if arrays and not context.source_index_read:
                # nothing reads the index (and a data column carries the
                # row count): it is not built
                return arrays
            arrays[index_col_name()] = extract_array(self.df.index)

        return arrays

    def children(self) -> list[PhysicalPlan]:
        return []

    @property
    def output_schema(self) -> Schema:
        return self.schema


@dataclass
class PhysicalParquetScan(PhysicalPlan):
    """
    Physical scan of Parquet file(s).

    Supports predicate and projection pushdown to minimize I/O.
    Uses PyArrow for efficient Parquet reading.

    Streaming Execution
    -------------------
    This operator supports streaming execution via `execute_batches()`.
    When a `limit` is set, it enables early termination - only reading
    enough row groups to satisfy the limit. This can provide significant
    speedups for `head()` operations on large files.

    Parameters
    ----------
    path : str
        Path to Parquet file(s). Supports local paths, globs, and URLs.
    schema : Schema
        Output schema (after column pruning if applicable).
    columns : tuple[str, ...] | None
        Columns to read. None means all columns.
    predicate : Expr | None
        Filter predicate to push down to Parquet reader.
    limit : int | None
        Maximum number of rows to return. Enables early termination
        during streaming execution.
    """

    path: str
    schema: Schema
    columns: tuple[str, ...] | None = None
    predicate: Expr | None = None
    limit: int | None = None
    # As read_parquet's: None (eager defaults), "numpy_nullable" or "pyarrow"
    dtype_backend: str | None = None
    # Set by the planner when a top-k above keeps few of the scanned rows:
    # the columns the predicate does not read may then be read late
    top_k_above: bool = False
    # The row groups to read; None reads all of ``path``
    pieces: ParquetPieces | None = None
    # Rows per batch when a group-by takes the batches as they are read
    # (set by the pipeline engine, physical/groupby/stream.py): such a scan
    # is never read in one piece. None reads context.batch_size rows.
    stream_rows: int | None = None
    # The dataset once opened (``dataset``), shared by the copies of the
    # node made in one query: opening one lists the files and reads their
    # footers, ~5 ms, and a query asked 3 or 4 times.
    opened: dict[tuple[str, int], ds.Dataset] = field(
        default_factory=dict, compare=False, repr=False
    )
    # Row-wise operators run on each batch on the thread that read it, for
    # a scan whose batches a group-by takes (set by the pipeline engine)
    batch_ops: tuple[PhysicalPlan, ...] = field(default=(), compare=False, repr=False)
    # Text columns that ``stream_rows`` batches hold as Arrow dictionaries,
    # with the type of their values (set by the pipeline engine for a sort
    # that carries them or a distinct, physical/text_codes.py)
    coded: dict[str, pa.DataType] = field(
        default_factory=dict, compare=False, repr=False
    )
    # The read that other scans of the query use too (set by the planner)
    shared: SharedRead | None = field(default=None, compare=False, repr=False)

    @property
    def supports_streaming(self) -> bool:
        return True

    def dataset(self) -> ds.Dataset:
        """What is scanned, as an Arrow dataset."""
        # (by what it reads: a copy with other pieces opens its own)
        key = (str(self.path), id(self.pieces))
        dataset = self.opened.get(key)
        if dataset is None:
            dataset = self.opened[key] = self._open()
        return dataset

    def _open(self) -> ds.Dataset:
        if self.pieces is not None:
            return self.pieces.dataset()
        paths = resolve_paths(self.path)

        def opened() -> ds.Dataset:
            dataset = ds.dataset(paths, format="parquet")
            if has_view_types(dataset.schema):
                # read view columns as plain large strings (see without_view_types)
                schema = without_view_types(dataset.schema)
                dataset = ds.dataset(paths, format="parquet", schema=schema)
            return dataset

        return kept("dataset", [paths] if isinstance(paths, str) else paths, opened)

    def codable(self, names: set[str], limit: int | None) -> dict[str, pa.DataType]:
        """The text columns of ``names`` to read as codes, by their type in
        the engine: every file stores them as dictionaries, and those, of all
        row groups together, take about ``limit`` bytes at most (None: any)."""
        dataset = self.dataset()
        if (
            not names
            or self.pieces is not None
            or not isinstance(dataset, ds.FileSystemDataset)
        ):
            return {}
        sizes = dict.fromkeys(sorted(names), 0)
        for fragment in dataset.get_fragments():
            sizes = {
                name: sizes[name] + size
                for name, size in coded_columns(
                    fragment.metadata,
                    fragment.physical_schema,
                    list(sizes),
                    many_values=limit is None,
                ).items()
            }
        few = [name for name, size in sizes.items() if limit is None or size <= limit]
        if not few:
            return {}
        empty = dataset.schema.empty_table().select(few)
        arrays = _scanned_arrays(
            empty, self.dtype_backend, 0, schema=self.schema, index=False
        )
        return {
            name: arr.type
            for name, arr in arrays.items()
            if isinstance(arr, (pa.Array, pa.ChunkedArray))
            and (pa.types.is_string(arr.type) or pa.types.is_large_string(arr.type))
        }

    def group_sample(
        self, keys: list[str], rows: int, place: float = 0.0
    ) -> tuple[pa.Table, int] | None:
        """The groups of ``keys`` among the first ``rows`` rows of a row group, and
        how many rows these are. The ``place`` is 0 for the first row group and 1
        for the last. None when a key is not a column of the file, or there is
        nothing to sample."""
        dataset = self.dataset()
        if (
            not set(keys) <= set(dataset.schema.names)
            or self.pieces is not None
            or not isinstance(dataset, ds.FileSystemDataset)
        ):
            return None
        if place:
            found = self.matching_groups()
            if not found:
                return None
            fragment, group, _ = found[int(place * (len(found) - 1))]
        else:
            fragment = next(iter(dataset.get_fragments()), None)
            if fragment is None or not fragment.row_groups:
                return None
            group = fragment.row_groups[0].id
        try:
            file = pq.ParquetFile(
                fragment.path,
                filesystem=fragment.filesystem,
                metadata=fragment.metadata,
            )
            # (the first batch only: its pages, not the whole row group)
            batch = next(file.iter_batches(rows, [group], keys, use_threads=False))
            # (Arrow joins no categories of two groups' samples: it takes the codes
            # that it leaves unset for missing values as places)
            plain = [
                pa.field(
                    f.name,
                    f.type.value_type if pa.types.is_dictionary(f.type) else f.type,
                )
                for f in batch.schema
            ]
            sample = pa.Table.from_batches([batch]).cast(pa.schema(plain))
            groups = distinct_rows(sample.select(keys))
        except (pa.ArrowException, OSError, StopIteration):
            return None
        return groups, batch.num_rows

    def _limit_readers(self) -> Iterator[tuple[pq.ParquetFile, list[int] | None]]:
        """The files opened one after the other, each with the row groups to
        read (None: all)."""
        if self.pieces is not None:
            for piece in self.pieces.files:
                file = pq.ParquetFile(piece.file, filesystem=self.pieces.filesystem)
                yield file, list(piece.row_groups)
            return
        paths = resolve_paths(self.path)
        for path in [paths] if isinstance(paths, str) else paths:
            yield pq.ParquetFile(path, metadata=footer(path)), None

    def decoded_size(self) -> int:
        """About the bytes the scanned columns decode to (before the
        predicate)."""
        return sum(
            self._fragment_size(fragment, self.columns)
            for fragment in self.dataset().get_fragments()
        )

    def _row_groups(self) -> Iterator[tuple[pq.FileMetaData, list[int]]]:
        """Each file's footer with the row groups of it that are scanned."""
        for fragment in self.dataset().get_fragments():
            yield fragment.metadata, [info.id for info in fragment.row_groups]

    def row_count(self) -> int | None:
        """The rows the scan gives; None when a predicate or limit makes
        that unknown before it runs."""
        if self.predicate is not None or self.limit is not None:
            return None
        return self.file_rows()

    def matching_groups(self) -> list[tuple[ds.ParquetFileFragment, int, int]]:
        """The row groups that may have rows the predicate keeps, by their
        statistics: the file, the number in it and the rows of each."""
        dataset = self.dataset()
        test = self._pruning_filter()
        return [
            (fragment, info.id, info.num_rows)
            for fragment in dataset.get_fragments()
            for info in (
                fragment
                if test is None
                else fragment.subset(filter=test, schema=dataset.schema)
            ).row_groups
            if info.num_rows
        ]

    def sample_rows(
        self, groups: Sequence[tuple[ds.ParquetFileFragment, int, int]], rows: int
    ) -> tuple[ArrayDict, int] | None:
        """The first ``rows`` rows of each of the row groups, without those that
        the predicate drops, and how many were read. None when none is left, or
        the files differ."""
        schema = self.dataset().schema
        names = list(self.columns) if self.columns else schema.names
        tested = set()
        if self.predicate is not None:
            tested = get_referenced_columns(self.predicate)
        read = [*names, *sorted(tested - set(names))]
        parts: list[pa.Table] = []
        n_read = 0
        for fragment, group, _ in groups:
            if not fragment.physical_schema.equals(schema):
                return None
            file = pq.ParquetFile(
                fragment.path,
                filesystem=fragment.filesystem,
                metadata=fragment.metadata,
            )
            # (the first batch only: its pages, not the whole row group)
            batches = file.iter_batches(rows, [group], read, use_threads=False)
            table = pa.Table.from_batches([next(batches)]).select(read)
            n_read += table.num_rows
            if self.predicate is not None:
                kept = self._test_table(table, self.predicate, None)
                if kept.dtype == np.bool_:
                    kept = np.flatnonzero(kept)
                table = table.take(pa.array(kept))
            parts.append(table.select(names))
        sample = pa.concat_tables(parts) if parts else None
        if sample is None or not sample.num_rows:
            return None
        return self._engine_arrays(sample.combine_chunks(), None), n_read

    def sample(self, column: str) -> list[KeySample]:
        """Values of ``column`` from up to ``_SAMPLED_GROUPS`` row groups spread
        over the files, evenly spaced in each, with the bytes of scanned rows
        that each value stands for (before the predicate)."""
        dataset = self.dataset()
        found = [
            (fragment, info)
            for fragment in dataset.get_fragments()
            for info in fragment.row_groups
            if info.num_rows
        ]
        every = max(-(-len(found) // _SAMPLED_GROUPS), 1)
        width = self.held_size(1 << 20) / (1 << 20)

        def values(at: int) -> KeySample:
            fragment, info = found[at]
            table = fragment.subset(row_group_ids=[info.id]).to_table(
                schema=dataset.schema, columns=[column], use_threads=False
            )
            step = max(info.num_rows // _SAMPLED_ROWS, 1)
            picked = table.column(0).take(pa.array(np.arange(0, info.num_rows, step)))
            return picked, width * every * info.num_rows / len(picked)

        pool = shared_pool("lazy-sample")
        return list(pool.map(values, range(0, len(found), every)))

    def can_read_again(self, writes_to: str | None) -> bool:
        """Whether the files can be read a second time at the same cost, and not
        be other files then, as when the query writes to ``writes_to``."""
        if writes_to == "" or "://" in self.path:
            return False
        if writes_to is None or not os.path.exists(writes_to):
            return True
        paths = resolve_paths(self.path)
        written = os.path.realpath(writes_to)
        return not any(
            written.startswith(os.path.realpath(path))
            or os.path.samefile(path, writes_to)
            for path in ([paths] if isinstance(paths, str) else paths)
        )

    def file_rows(self) -> int:
        """The rows scanned, before the predicate and limit."""
        return sum(
            metadata.row_group(g).num_rows
            for metadata, groups in self._row_groups()
            for g in groups
        )

    def held_size(self, n_rows: int) -> int:
        """About the bytes ``n_rows`` rows of the scanned columns take in
        memory: numbers and times at their type's width, others as
        ``decoded_size`` (which counts a dictionary-coded column at its
        codes' width, a tenth of what TPC-H l_quantity takes)."""
        wide, others = 0, []
        for field_ in self.dataset().schema:
            if self.columns is not None and field_.name not in self.columns:
                continue
            if pa.types.is_primitive(field_.type):
                wide += max(field_.type.bit_width // 8, 1)
            else:
                others.append(field_.name)
        size = wide * n_rows
        if others:
            size += sum(
                self._fragment_size(fragment, tuple(others))
                for fragment in self.dataset().get_fragments()
            )
        return size

    def key_range(self, column: str) -> tuple[int, int] | None:
        """An integer column's smallest and largest value, from the row
        groups' statistics; None when one has none."""
        low, high = [], []
        for metadata, groups in self._row_groups():
            if not groups:
                continue
            first = metadata.row_group(groups[0])
            index = next(
                (
                    i
                    for i in range(first.num_columns)
                    if first.column(i).path_in_schema == column
                ),
                None,
            )
            if index is None:
                return None
            kind = metadata.schema.column(index).logical_type.type
            if kind not in ("NONE", "INT"):
                # (reading a date of another age would raise)
                return None
            for g in groups:
                stats = metadata.row_group(g).column(index).statistics
                if stats is None or not stats.has_min_max:
                    return None
                low.append(stats.min)
                high.append(stats.max)
        if not low or not isinstance(low[0], int):
            return None
        return min(low), max(high)

    def _fragment_size(
        self, fragment: ds.ParquetFileFragment, columns: tuple[str, ...] | None
    ) -> int:
        """About the bytes that ``columns`` of one file's rows decode to."""
        read = None
        if self.pieces is not None:
            read = [info.id for info in fragment.row_groups]
        return _decoded_size(fragment.metadata, columns, read)

    def _execute_small_limit_batches(
        self, context: ExecutionContext
    ) -> Iterator[ArrayDict]:
        """Direct ParquetFile streaming for small unfiltered limits.

        Reads files in order with iter_batches, stopping as soon as the
        limit is satisfied - no Dataset scanner, no fragment readahead.
        """

        columns = list(self.columns) if self.columns else None
        remaining = self.limit
        assert remaining is not None
        row_offset = 0

        if remaining <= 0:
            return
        for pf, row_groups in self._limit_readers():
            for batch in pf.iter_batches(
                batch_size=max(remaining, 1024),
                row_groups=row_groups,
                columns=columns,
            ):
                if batch.num_rows > remaining:
                    batch = batch.slice(0, remaining)
                arrays = _scanned_arrays(
                    batch, self.dtype_backend, row_offset, schema=self.schema
                )
                context.index_is_multi = False
                context.index_names = [None]
                yield arrays
                row_offset += batch.num_rows
                remaining -= batch.num_rows
                if remaining <= 0:
                    return

    def execute_batches(self, context: ExecutionContext) -> Iterator[ArrayDict]:
        """
        Stream batches from Parquet file(s).

        Uses PyArrow's Dataset API for efficient batch iteration with
        predicate pushdown. Supports early termination when a limit
        is set.

        Yields
        ------
        ArrayDict
            Batches of data from the Parquet file(s).
        """

        if context.source_index_read and self.predicate is not None:
            yield from self._numbered_batches(context)
            return
        if (
            not context.stop_early
            and not context.streaming_enabled
            and self.stream_rows is None
            and self.reads_whole()
        ):
            yield self._read_or_share(context)
            return

        # Handles a single file, a list of files or a directory
        dataset = self.dataset()

        # Small unfiltered limits bypass the Dataset scanner entirely:
        # the scanner pays ~50 ms of fixed startup on a multi-file
        # dataset (fragment readahead opens and pre-decodes across all
        # files) regardless of batch size, while ParquetFile.iter_batches
        # reads the first 1,000 rows of the first file in ~6 ms. Streams
        # files in order, stopping at the limit.
        if (
            self.predicate is None
            and self.limit is not None
            and self.limit <= context.batch_size
        ):
            yield from self._execute_small_limit_batches(context)
            return

        scanner, fallback_predicate = self._dataset_scanner(
            dataset, self.stream_rows or context.batch_size
        )
        if self.batch_ops:
            yield from self._batches_through_ops(dataset, context)
            return
        if self.stream_rows is not None and self.limit is None:
            groups = self._row_group_batches(dataset, self.stream_rows)
            if groups is not None:
                yield from self._converted_row_groups(groups, context)
                return

        rows_yielded = 0
        row_offset = 0  # Track row offset for index generation

        for batch in scanner.to_batches():
            batch_len = batch.num_rows
            if batch_len == 0:
                continue

            if fallback_predicate is not None:
                batch = self._keep_matching(batch, fallback_predicate)
                batch_len = batch.num_rows
                if batch_len == 0:
                    continue

            # Check limit for early termination
            if self.limit is not None:
                remaining = self.limit - rows_yielded
                if remaining <= 0:
                    return
                if batch_len > remaining:
                    # Slice the batch to exact limit
                    batch = batch.slice(0, remaining)
                    batch_len = remaining

            arrays = _scanned_arrays(
                batch, self.dtype_backend, row_offset, schema=self.schema
            )
            context.index_is_multi = False
            context.index_names = [None]

            yield arrays

            rows_yielded += batch_len
            row_offset += batch_len

            # Early termination check
            if self.limit is not None and rows_yielded >= self.limit:
                return

    def execute(self, context: ExecutionContext) -> ArrayDict:
        """
        Execute and return all data at once.

        For non-streaming execution or when downstream operators need
        all data. Materializes batches from execute_batches() into
        a single ArrayDict.
        """

        if context.source_index_read and self.predicate is not None:
            batches = list(self._numbered_batches(context))
        elif not context.stop_early and self.reads_whole():
            return self._read_or_share(context)
        else:
            batches = list(self.execute_batches(context))

        if not batches:
            return _empty_scanned(self.schema)

        if len(batches) == 1:
            return _index_if_read(batches[0], context)

        return _index_if_read(_concat_scanned(batches), context)

    def _dataset_scanner(
        self, dataset: ds.Dataset, batch_size: int
    ) -> tuple[ds.Scanner, IRNode | None]:
        """The Arrow scanner of this scan, and the predicate it could not
        take (to be applied to what it yields)."""
        filter_expr = None
        if self.predicate is not None:
            filter_expr = self._build_arrow_filters(self.predicate)
        scanner = dataset.scanner(
            columns=list(self.columns) if self.columns else None,
            filter=filter_expr,
            batch_size=batch_size,
            use_threads=arrow_use_threads(),
        )
        # Pushdown is BEST-EFFORT: _build_arrow_filters returns None for
        # predicates Arrow dataset expressions can't represent (e.g. regex
        # contains). The Filter node was already removed from the plan by
        # the optimizer, so when conversion fails the predicate MUST be
        # applied to the scanned rows: silently dropping it returned every
        # row (TPC-H q16/q13 through scans gave wrong results).
        left_over = (
            self.predicate._ir
            if self.predicate is not None and filter_expr is None
            else None
        )
        return scanner, left_over

    def _converted_row_groups(
        self, groups: Iterator[ArrayDict], context: ExecutionContext
    ) -> Iterator[ArrayDict]:
        """``_row_group_batches``, each numbered on from the one before
        (the row index)."""
        row_offset = 0
        for arrays in groups:
            n = len(next(iter(arrays.values())))
            if INDEX_COL_NAME in arrays:
                # numbered by place in the file (``_numbered_batches``)
                pass
            elif context.source_index_read or not arrays:
                arrays[INDEX_COL_NAME] = np.arange(
                    row_offset, row_offset + n, dtype=np.int64
                )
            row_offset += n
            context.index_is_multi = False
            context.index_names = [None]
            yield arrays

    def _read_rows(
        self,
        file: pq.ParquetFile,
        groups: list[int],
        columns: list[str],
        numbers: np.ndarray | None,
        use_threads: bool,
    ) -> ArrayDict | None:
        """All rows of the row groups as engine arrays, with ``numbers`` as
        the row index if given; None when they hold none."""
        table = file.read_row_groups(groups, columns=columns, use_threads=use_threads)
        if table.num_rows == 0:
            return None
        return self._engine_arrays(table, numbers)

    def _read_kept_rows(
        self,
        file: pq.ParquetFile,
        groups: list[int],
        first: FilterFirst,
        numbers: np.ndarray | None,
        use_threads: bool,
    ) -> ArrayDict | None:
        """The rows of the row groups that the predicate keeps, as engine
        arrays (as ``_read_rows``); its columns are read and tested first."""
        found = first.read(file, groups, self._test_table, use_threads)
        if found is None:
            return None
        table, rows = found
        return self._engine_arrays(table, None if numbers is None else numbers[rows])

    def _engine_arrays(self, table: pa.Table, numbers: np.ndarray | None) -> ArrayDict:
        """A row-group batch as engine arrays, with ``numbers`` as the row
        index if given, else none."""
        names = table.column_names
        codes = {name: table.column(name) for name in self.coded if name in names}
        if codes:
            table = table.drop_columns(list(codes))
        arrays = _scanned_arrays(
            table, self.dtype_backend, 0, schema=self.schema, index=False
        )
        arrays.pop(INDEX_COL_NAME, None)
        if codes:
            arrays = {n: codes[n] if n in codes else arrays[n] for n in names}
        if numbers is not None:
            # each row numbered by its place in the file
            arrays[INDEX_COL_NAME] = numbers
        return arrays

    def _test_table(
        self, table: pa.Table, predicate: Expr, among: np.ndarray | None
    ) -> np.ndarray:
        """The rows of ``table`` that ``predicate`` keeps among those of the
        mask ``among`` (all: None), as a mask or as their positions; tested
        on the columns as eager reads them."""
        from pandas.lazy.physical.fused import kept_rows

        parts = split_conjuncts(predicate._ir)
        if self.dtype_backend is None and any(
            pa.types.is_date(kind) for kind in table.schema.types
        ):
            # eager reads a date as a Python object: Arrow's filter tests
            # the days in place
            by_arrow: list[IRNode] = []
            left: list[IRNode] = []
            for part in parts:
                read = get_referenced_columns(Expr(part))
                dates = any(pa.types.is_date(table.field(c).type) for c in read)
                (by_arrow if dates else left).append(part)
            days = joined(by_arrow) if by_arrow else None
            test = None if days is None else self._build_arrow_filters(days)
            if days is None or test is None:
                left = parts
            else:
                among = _narrowed(_arrow_mask(table, test, days), among)
            if not left:
                assert among is not None
                return among
            if len(left) < len(parts):
                predicate = joined(left)
                table = table.select(sorted(get_referenced_columns(predicate)))
        arrays = _scanned_arrays(
            table, self.dtype_backend, 0, schema=self.schema, index=False
        )
        try:
            rows = kept_rows(arrays, predicate._ir, self.schema, among)
            if rows is not None:
                return rows
            mask = self._mask(arrays, table.num_rows, predicate)
        except TypeError:
            # a comparison eager refuses on the converted column that
            # Arrow's filter takes, as the dataset scanner applied it
            test = self._build_arrow_filters(predicate)
            if test is None:
                raise
            mask = _arrow_mask(table, test, predicate)
        return _narrowed(mask, among)

    def _mask(
        self, arrays: ArrayDict, n: int, predicate: Expr | None = None
    ) -> np.ndarray:
        """``predicate`` (the scan's: None) tested on converted columns, as
        a NumPy mask."""
        predicate = self.predicate if predicate is None else predicate
        assert predicate is not None
        mask = ArrayEvaluator(arrays, schema=self.schema).evaluate(predicate._ir)
        if not isinstance(mask, (np.ndarray, pa.Array, pa.ChunkedArray)):
            mask = selection_mask(mask, n)
        if isinstance(mask, (pa.Array, pa.ChunkedArray)):
            mask = selection_to_numpy(pc.fill_null(mask, False))
        return np.asarray(mask, dtype=bool)

    def _numbered_batches(self, context: ExecutionContext) -> Iterator[ArrayDict]:
        """The scan's batches with the row index read: eager reads the
        file and then filters, so each kept row is numbered by its place in
        the file, not among the kept rows. The row groups are read and
        tested on all cores, each row numbered from its row group's first;
        where they cannot be (a limit, a partitioned dataset), the file is
        read without the predicate, which is then tested on each batch."""
        assert self.predicate is not None
        dataset = self.dataset()
        if self.limit is None:
            groups = self._row_group_batches(
                dataset, self.stream_rows or _TASK_ROWS, numbered=True
            )
            if groups is not None:
                yield from self._converted_row_groups(groups, context)
                return
        keep = list(self.columns) if self.columns else None
        columns = None
        if keep is not None:
            tested = sorted(get_referenced_columns(self.predicate))
            columns = (*keep, *(c for c in tested if c not in keep))
        plain = replace(self, predicate=None, limit=None, columns=columns)
        left = self.limit
        for arrays in plain.execute_batches(context):
            if left is not None and left <= 0:
                return
            n = len(arrays[INDEX_COL_NAME])
            cut = _cut(
                arrays,
                self._mask(arrays, n),
                None if keep is None else [*keep, INDEX_COL_NAME],
            )
            if cut is None:
                continue
            if left is not None:
                rows = len(cut[INDEX_COL_NAME])
                if rows > left:
                    cut = {name: arr[:left] for name, arr in cut.items()}
                left -= rows
            yield cut

    def _batches_through_ops(
        self, dataset: ds.Dataset, context: ExecutionContext
    ) -> Iterator[ArrayDict]:
        """The batches run through ``batch_ops``: on the reading threads
        where the row groups are read as tasks, else as they come."""

        def through(arrays: ArrayDict | None) -> ArrayDict | None:
            if arrays is None:
                return None
            return through_operators(self.batch_ops, arrays, context)

        plain = replace(self, batch_ops=())
        if self.stream_rows is not None and self.limit is None:
            groups = plain._row_group_batches(dataset, self.stream_rows, then=through)
            if groups is not None:
                yield from groups
                return
        for arrays in plain.execute_batches(context):
            out = through(arrays)
            if out is not None:
                yield out

    def _row_group_batches(
        self,
        dataset: ds.Dataset,
        rows: int,
        numbered: bool = False,
        then: Callable[[ArrayDict | None], ArrayDict | None] | None = None,
    ) -> Iterator[ArrayDict] | None:
        """The rows of the scan as batches of whole row groups of about
        ``rows`` rows, in order, each read and cut to the rows the
        predicate keeps on one thread, a few side by side; None when the
        files are not plain Parquet files holding every column read.

        For a group-by that takes the batches as they come. The dataset
        scanner reads ahead as fast as it decodes, so when the batches are
        used more slowly than they are read it holds much of the file: on
        TPC-H SF-10 q1, 4.1 GB at the peak against 1.1 GB this way, which
        holds the batches being read and two more. Row groups the
        predicate rules out by their statistics are skipped as the scanner
        skips them; the batches hold the columns the predicate reads, for
        the caller to test it on each."""
        if self.pieces is not None or not isinstance(dataset, ds.FileSystemDataset):
            return None
        partitioning = getattr(dataset, "partitioning", None)
        if partitioning is not None and partitioning.schema.names:
            return None
        columns = list(self.columns) if self.columns else list(dataset.schema.names)
        # (a categorical's categories are the values of every row group)
        filter_expr = (
            None
            if any(
                pa.types.is_dictionary(dataset.schema.field(c).type)
                for c in columns
                if c in dataset.schema.names
            )
            else self._pruning_filter()
        )
        needed = list(columns)
        if self.predicate is not None:
            for name in sorted(get_referenced_columns(self.predicate)):
                if name not in needed:
                    needed.append(name)
        fragments = list(dataset.get_fragments())
        if not all(set(needed) <= set(f.physical_schema.names) for f in fragments):
            return None
        if any(has_view_types(f.physical_schema) for f in fragments):
            return None  # (read cast, see ``_open``)
        # (row groups to read of each file, with the number of their first row)
        found: list[tuple[ds.ParquetFileFragment, list[tuple[int, int, int]]]] = []
        file_start = 0
        for fragment in fragments:
            kept = {g.id for g in fragment.row_groups}
            if filter_expr is not None:
                kept = {
                    g.id
                    for piece in fragment.split_by_row_group(filter_expr)
                    for g in piece.row_groups
                }
            groups = []
            for g in fragment.row_groups:
                if g.id in kept:
                    groups.append((g.id, g.num_rows, file_start))
                file_start += g.num_rows
            found.append((fragment, groups))
        if sum(n for _, groups in found for _, n, _ in groups) < rows * thread_count():
            # too few rows for a task a core: a row group is a task
            rows = 1
        tasks: list[_Task] = []
        for fragment, groups in found:
            chunk: list[int] = []
            firsts: list[int] = []
            n = 0
            for g, size, first in groups:
                chunk.append(g)
                firsts.append(first)
                n += size
                if n >= rows:
                    tasks.append((fragment, chunk, firsts))
                    chunk, firsts, n = [], [], 0
            if chunk:
                tasks.append((fragment, chunk, firsts))
        filters: dict[str, FilterFirst] = {}
        if self.predicate is not None:
            for fragment in fragments:
                filters[fragment.path] = FilterFirst.of(
                    fragment.metadata,
                    fragment.physical_schema,
                    columns,
                    self.predicate,
                    frozenset(self.coded),
                )

        def read(
            file: pq.ParquetFile, task: _Task, use_threads: bool
        ) -> ArrayDict | None:
            numbers = _row_numbers(task) if numbered else None
            first = filters.get(task[0].path)
            arrays = (
                self._read_rows(file, task[1], needed, numbers, use_threads)
                if first is None
                else self._read_kept_rows(file, task[1], first, numbers, use_threads)
            )
            return arrays if then is None else then(arrays)

        return _read_in_order(
            tasks,
            read,
            lambda task: [
                *(filters[task[0].path].coded if filters else ()),
                *self.coded,
            ],
        )

    def _keep_matching(self, rows: _Rows, predicate: IRNode) -> _Rows:
        """The rows of an Arrow batch or table that ``predicate`` keeps."""
        return rows.filter(selection_to_arrow(self._matching_mask(rows, predicate)))

    def _matching_mask(self, rows: _Rows, predicate: IRNode) -> ArrayLike:
        """The mask of the rows of an Arrow batch or table that
        ``predicate`` keeps."""
        assert self.predicate is not None
        # evaluate on the columns as eager reads them, so a missing
        # value compares as eager's NaN/NaT does, not as Arrow null
        cols0 = _scanned_arrays(
            rows,
            self.dtype_backend,
            0,
            columns=sorted(get_referenced_columns(self.predicate)),
            schema=self.schema,
        )
        mask = ArrayEvaluator(cols0, schema=self.schema).evaluate(predicate)
        if not isinstance(mask, (np.ndarray, pa.Array, pa.ChunkedArray)):
            mask = selection_mask(mask, rows.num_rows)
        return mask

    def reads_whole(self) -> bool:
        """Whether the scan is read in one piece: Arrow decodes the row
        groups and columns on all cores, and the result is converted once.

        Not with a limit, where reading batch by batch stops early, and not
        when the columns read would take more than a share of the machine's
        memory, where batches let a filter above shrink them as they come."""
        if self.limit is not None:
            return False
        budget = _whole_read_budget()
        if budget is None:
            return True
        dataset = self.dataset()
        size = 0
        for fragment in dataset.get_fragments():
            size += self._fragment_size(fragment, self.columns)
            if size > budget:
                return False
        return True

    def _read_or_share(self, context: ExecutionContext) -> ArrayDict:
        """The scan read in one piece, by this scan or another one of the query."""
        if (
            self.shared is None
            or context.source_index_read
            or not self.shared.fits(context)
        ):
            return _index_if_read(self._read_whole(context), context)
        arrays = self.shared.arrays(context)
        context.index_is_multi = False
        context.index_names = [None]
        return with_late({n: a for n, a in raw_items(arrays) if n in self.schema.names})

    def _read_whole(self, context: ExecutionContext) -> ArrayDict:
        dataset = self.dataset()
        context.index_is_multi = False
        context.index_names = [None]
        first = self._read_filtered_first(dataset)
        if first is not None:
            return first
        if self.predicate is not None:
            # the row groups are read and tested on all cores, the
            # predicate's columns first
            groups = self._row_group_batches(dataset, _TASK_ROWS)
            if groups is not None:
                parts = list(self._converted_row_groups(groups, context))
                if not parts:
                    return _empty_scanned(self.schema)
                return _concat_scanned(parts)
        placed: ArrayDict = {}
        if self.predicate is None:
            placed = {**self._read_numbers(dataset), **self._read_few_texts(dataset)}
        if placed:
            names = list(self.columns) if self.columns else dataset.schema.names
            rest = tuple(name for name in names if name not in placed)
            if rest:
                placed |= replace(self, columns=rest)._read_whole(context)
            arrays = {name: placed[name] for name in names}
            if context.source_index_read:
                n = len(next(iter(placed.values())))
                arrays[INDEX_COL_NAME] = np.arange(n, dtype=np.int64)
            return arrays
        scanner, left_over = self._dataset_scanner(
            dataset,
            context.batch_size
            if self.predicate is not None
            else max(context.batch_size, _WHOLE_BATCH_ROWS),
        )
        table = scanner.to_table()
        if left_over is not None and table.num_rows:
            table = self._keep_matching(table, left_over)
        if table.num_rows == 0:
            return _empty_scanned(self.schema)
        if self.dtype_backend is None:
            # (eager's strings have 64-bit offsets: joined and cast in one go)
            for i, column in enumerate(table.columns):
                if pa.types.is_string(column.type):
                    joined = joined_as_large(column)
                    if joined is not None:
                        table = table.set_column(i, table.field(i).name, joined)
        arrays = _scanned_arrays(
            table,
            self.dtype_backend,
            0,
            schema=self.schema,
            index=context.source_index_read,
        )
        for name, arr in arrays.items():
            if isinstance(arr, pa.ChunkedArray):
                arrays[name] = one_chunk(arr)
        return arrays

    def _read_numbers(self, dataset: ds.Dataset) -> ArrayDict:
        """The number and timestamp columns that eager reads as NumPy, all row
        groups. Each thread decodes some rows and writes them to their place in
        the result: the decoded columns are never held whole beside it, and are
        copied while they are in the cache. Empty where that is not done: small
        files, or a column without any."""
        if (
            self.pieces is not None
            or self.dtype_backend is not None
            or not isinstance(dataset, ds.FileSystemDataset)
        ):
            return {}
        fragments = list(dataset.get_fragments())
        schemas = [fragment.physical_schema for fragment in fragments]
        out: ArrayDict = {}
        kinds = {}
        for name in self.columns or dataset.schema.names:
            at = dataset.schema.get_field_index(name)
            kind = None if at < 0 else dataset.schema.field(at).type
            dtype = None
            if kind is not None and name in self.schema:
                dtype = _plain_dtype(kind, self.schema[name])
            if dtype is not None and all(
                schema.get_field_index(name) >= 0 and schema.field(name).type == kind
                for schema in schemas
            ):
                kinds[name] = dtype
        if not kinds:
            return {}
        tasks, n = _placed_tasks(fragments)
        if n < _PLACED_MIN_ROWS:
            return {}
        out = {name: np.empty(n, dtype) for name, dtype in kinds.items()}
        names = list(kinds)
        failed: list[str] = []

        def read(file: pq.ParquetFile, task: _Task, use_threads: bool) -> None:
            _, groups, (start,) = task
            if failed:
                return
            table = file.read_row_groups(groups, names, use_threads=use_threads)
            for name, column in zip(table.column_names, table.columns, strict=True):
                if not _put_values(column, out[name], start):
                    failed.append(name)

        for _ in _read_in_order(tasks, read, lambda task: None):
            pass
        # (missing integers that the file's statistics do not tell of)
        return {} if failed else out

    def _read_few_texts(self, dataset: ds.Dataset) -> ArrayDict:
        """The text columns of few different texts, all row groups. Arrow reads the
        codes that the file has, in a tenth of the time it takes to make them into
        texts, and ``texts_of`` writes the texts side by side."""
        rows = self.file_rows()
        if (
            rows < _PLACED_MIN_ROWS
            or self.pieces is not None
            or self.dtype_backend is not None
            or not isinstance(dataset, ds.FileSystemDataset)
        ):
            return {}
        # (Arrow hashes each text of a dictionary: with more than about a byte a row
        # of them, that takes as long as reading the texts)
        columns = set(self.columns or dataset.schema.names)
        names = [
            name
            for name, kind in self.codable(columns, limit=rows).items()
            if pa.types.is_large_string(kind)
        ]
        if not names:
            return {}

        def read(file: pq.ParquetFile, task: _Task, use_threads: bool) -> ArrayDict:
            table = file.read_row_groups(task[1], names, use_threads=use_threads)
            return dict(zip(table.column_names, table.columns, strict=True))

        tasks, _ = _placed_tasks(list(dataset.get_fragments()))
        chunks: dict[str, list[pa.DictionaryArray]] = {name: [] for name in names}
        for part in _read_in_order(tasks, read, lambda task: names):
            for name in names:
                chunks[name] += part[name].chunks  # type: ignore[union-attr]
        return {name: texts_of(chunks.pop(name)) for name in names}

    def _read_filtered_first(self, dataset: ds.Dataset) -> ArrayDict | None:
        """The scan read as the predicate's columns first and the other
        columns late, for the rows a top-k above keeps only
        (physical/parquet_late.py). None when that does not pay: no
        predicate, no top-k above, or narrow other columns.

        Without a top-k above, all matching rows are read in the end, and
        the row groups without a match are already skipped by the filtered
        read through their statistics: reading the predicate's columns
        first only adds a pass."""
        from pandas import get_option

        if (
            self.predicate is None
            or not self.top_k_above
            or not get_option("compute.lazy.late_gather")
        ):
            return None
        names = list(self.columns) if self.columns else dataset.schema.names
        tested = sorted(get_referenced_columns(self.predicate))
        rest = [n for n in names if n not in tested]
        if not rest or any(n not in dataset.schema.names for n in tested):
            return None
        fragments = list(dataset.get_fragments())
        width = sum(self._fragment_size(f, tuple(rest)) for f in fragments)
        tested_width = sum(self._fragment_size(f, tuple(tested)) for f in fragments)
        if width < parquet_late.LATE_MIN_WIDTH * max(tested_width, 1):
            return None
        table = dataset.to_table(columns=tested, use_threads=arrow_use_threads())
        file_rows = parquet_late.ParquetRows.of(dataset, self._convert_read)
        if table.num_rows != file_rows.num_rows:
            return None
        filter_expr = (
            None
            if searches_text(self.predicate._ir)
            else self._build_arrow_filters(self.predicate)
        )
        if filter_expr is not None:
            numbered = table.append_column(
                _ROW_NUMBER, pa.array(np.arange(table.num_rows, dtype=np.int64))
            )
            rows = (
                numbered.filter(filter_expr)
                .column(_ROW_NUMBER)
                .to_numpy()
                .astype(np.intp, copy=False)
            )
        else:
            rows = np.flatnonzero(
                selection_to_numpy(self._matching_mask(table, self.predicate._ir))
            )
        if len(rows) == 0:
            return _empty_scanned(self.schema)
        tested_out = [n for n in names if n in tested]
        arrays: dict[str, Any] = {}
        if tested_out:
            arrays.update(
                self._convert_read(
                    parquet_late.take_sorted(table.select(tested_out), rows),
                    tested_out,
                )
            )
            arrays.pop(INDEX_COL_NAME, None)
        for name in rest:
            arrays[name] = parquet_late.ParquetLateColumn(file_rows, rows, name)
        out = {name: arrays[name] for name in names}
        out[INDEX_COL_NAME] = np.arange(len(rows), dtype=np.int64)
        return with_late(out)

    def _convert_read(self, table: pa.Table, names: list[str]) -> ArrayDict:
        """Columns of a read Arrow table as the scan converts them."""
        arrays = _scanned_arrays(table, self.dtype_backend, 0, names, self.schema)
        for name, arr in arrays.items():
            if isinstance(arr, pa.ChunkedArray):
                arrays[name] = one_chunk(arr)
        return arrays

    def _build_arrow_filters(self, predicate: Expr) -> Any:
        """
        Convert a lazy predicate to a PyArrow dataset filter expression.

        Returns None if the predicate cannot be pushed down. A predicate
        that reads no column (``lit(1) > 5`` once a constant column is
        substituted into it) is not pushed: Arrow would fold it to a
        scalar, which a scanner does not take as a filter.
        """
        if self._reads_view_types():
            return None
        expr = self._ir_to_arrow_expr(predicate._ir)
        return expr if isinstance(expr, pc.Expression) else None

    def _pruning_filter(self) -> pc.Expression | None:
        """The conditions of the predicate that Arrow's filter can express,
        to rule row groups out by their statistics; None for none."""
        if self.predicate is None:
            return None
        found = None
        for part in split_conjuncts(self.predicate._ir):
            test = self._build_arrow_filters(Expr(part))
            if test is not None:
                found = test if found is None else found & test
        return found

    def pieces_that_can_match(self) -> ParquetPieces:
        """``pieces`` without the row groups in which, by their statistics, no
        row passes the predicate. The Arrow scanner skips the same ones."""
        assert self.pieces is not None
        if self.predicate is None or self.limit is not None:
            return self.pieces
        tests = [
            test
            for part in split_conjuncts(self.predicate._ir)
            if (test := self._build_arrow_filters(Expr(part))) is not None
        ]
        if not tests:
            return self.pieces
        files = []
        fragments = self.pieces.dataset().get_fragments()
        for piece, fragment in zip(self.pieces.files, fragments, strict=True):
            keep = set(piece.row_groups)
            for test in tests:
                kept = fragment.subset(filter=test, schema=self.pieces.schema)
                keep &= {group.id for group in kept.row_groups}
            groups = [
                (group, rows)
                for group, rows in zip(piece.row_groups, piece.rows, strict=True)
                if group in keep
            ]
            if groups:
                ids, counts = zip(*groups, strict=True)
                files.append(replace(piece, row_groups=ids, rows=counts))
        return replace(self.pieces, files=tuple(files))

    def _reads_view_types(self) -> bool:
        """Whether the file stores a string or binary *view* column (as
        tpchgen-cli 4 writes text). Arrow's dataset filter tests the stored
        type, for which it has no kernel (``array_filter`` of
        ``string_view``) whichever column the predicate reads, so such a
        scan filters after reading."""
        cached = getattr(self, "_view_types", None)
        if cached is None:
            if self.pieces is not None:
                cached = has_view_types(self.pieces.schema)
            else:
                paths = resolve_paths(self.path)
                cached = kept(
                    "view types",
                    [paths] if isinstance(paths, str) else paths,
                    lambda: has_view_types(ds.dataset(paths, format="parquet").schema),
                )
            object.__setattr__(self, "_view_types", cached)
        return cached

    def _nan_semantics(self, name: str) -> bool:
        """Whether eager reads column ``name`` with NaN-like missing values.

        A NumPy float, datetime, object or ``str`` column holds NaN/NaT, which
        compares False (and ``!=`` True) and so drops out of a filter only
        where the comparison is False. The Arrow filter sees those rows as
        null instead. A masked or Arrow column compares as Kleene null, which
        a pandas boolean filter also treats as False, so Arrow's semantics are
        eager's there.
        """
        if self.dtype_backend is not None:
            return False
        dt = self.schema.fields.get(name)
        return dt is None or dt.na_semantics == "nan"

    def _is_categorical(self, ir: IRNode) -> bool:
        """Whether ``ir`` is a column read as an Arrow dictionary."""
        dt = self.schema.fields.get(ir.name) if isinstance(ir, FieldRef) else None
        return (
            dt is not None
            and dt.arrow_type is not None
            and pa.types.is_dictionary(dt.arrow_type)
        )

    def _nan_fields(self, ir: Call) -> list[str]:
        """The NaN-semantics columns a leaf predicate's arguments reference."""
        return [
            a.name
            for a in ir.args
            if isinstance(a, FieldRef) and self._nan_semantics(a.name)
        ]

    def _masked_float_fields(self, ir: Call) -> list[str]:
        """The masked float columns (``Float64``) a leaf predicate's
        arguments reference, unless a NaN is kept apart from a missing
        value (``future.distinguish_nan_and_na``)."""
        if not is_nan_na():
            return []
        out = []
        for arg in ir.args:
            dt = self.schema.fields.get(arg.name) if isinstance(arg, FieldRef) else None
            kind = None if dt is None else _masked_arrow_type(dt)
            if kind is not None and pa.types.is_floating(kind):
                out.append(cast("FieldRef", arg).name)
        return out

    def _is_float(self, name: str) -> bool:
        dt = self.schema.fields.get(name)
        return (
            dt is not None
            and dt.numpy_dtype is not None
            and np.dtype(dt.numpy_dtype).kind == "f"
        )

    def _ir_to_arrow_expr(self, ir: IRNode, negated: bool = False) -> Any:
        """Convert an IR predicate to a PyArrow compute expression.

        The filter keeps rows where the expression is True, so null acts as
        False. For a column with eager NaN semantics (see ``_nan_semantics``)
        that matches eager under an even number of inversions, because AND/OR
        are monotone; there the raw comparison is kept, which lets Arrow prune
        row groups by their statistics. ``!=`` is True for a missing value in
        eager, and under an inversion a leaf must be False rather than null
        before it is inverted, so those leaves are rewritten.
        """
        if isinstance(ir, FieldRef):
            return pc.field(ir.name)

        if isinstance(ir, IRLiteral):
            return ir.value

        if not isinstance(ir, Call):
            return None

        func = ir.function
        if func in _ARROW_COMPARISONS and len(ir.args) == 2:
            left = self._ir_to_arrow_expr(ir.args[0])
            right = self._ir_to_arrow_expr(ir.args[1])
            if left is None or right is None:
                return None
            if not isinstance(left, pc.Expression) and not isinstance(
                right, pc.Expression
            ):
                return None
            if not isinstance(left, pc.Expression):
                left = pc.scalar(left)  # (Arrow looks at the first one only)
            expr = _ARROW_COMPARISONS[func](left, right)
            nan_fields = self._nan_fields(ir)
            if nan_fields and func == "not_equal":
                for name in nan_fields:
                    expr = pc.or_kleene(
                        expr, pc.is_null(pc.field(name), nan_is_null=True)
                    )
                return expr
            if negated or func == "not_equal":
                # a NaN in a masked float column is a missing value: the
                # comparison is null there, not True
                for name in self._masked_float_fields(ir):
                    expr = pc.if_else(
                        pc.is_nan(pc.field(name)), pa.scalar(None, pa.bool_()), expr
                    )
            return self._two_valued(expr, ir, negated)

        if func in ("and_", "or_") and len(ir.args) == 2:
            left = self._ir_to_arrow_expr(ir.args[0], negated)
            right = self._ir_to_arrow_expr(ir.args[1], negated)
            if left is None or right is None:
                return None
            combine = pc.and_kleene if func == "and_" else pc.or_kleene
            return combine(left, right)

        if func == "invert" and len(ir.args) == 1:
            arg = self._ir_to_arrow_expr(ir.args[0], not negated)
            return None if arg is None else pc.invert(arg)

        if func in ("is_null", "is_not_null") and len(ir.args) == 1:
            arg = self._ir_to_arrow_expr(ir.args[0])
            if arg is None:
                return None
            target = ir.args[0]
            # eager's isna counts a float NaN as missing; Arrow keeps NaN valid
            nan_is_null = (
                isinstance(target, FieldRef)
                and self._nan_semantics(target.name)
                and self._is_float(target.name)
            ) or bool(self._masked_float_fields(ir))
            expr = pc.is_null(arg, nan_is_null=nan_is_null)
            return pc.invert(expr) if func == "is_not_null" else expr

        if func == "isin" and len(ir.args) >= 1:
            col = self._ir_to_arrow_expr(ir.args[0])
            # Values can be in args[1] or kwargs["values"]
            values: Any = ir.args[1] if len(ir.args) > 1 else ir.kwargs.get("values")
            if col is None or values is None:
                return None
            try:
                if isinstance(values, (list, tuple)):
                    value_set = pa.array(values)
                else:
                    value_set = pa.array(list(values))
            except (TypeError, pa.ArrowInvalid):
                # Cannot convert values to Arrow, fall back
                return None
            return self._two_valued(pc.is_in(col, value_set=value_set), ir, negated)

        if func in ("str_startswith", "str_endswith", "str_contains"):
            if not ir.args:
                return None
            col = self._ir_to_arrow_expr(ir.args[0])
            key = {
                "str_startswith": "prefix",
                "str_endswith": "suffix",
                "str_contains": "pattern",
            }[func]
            arg = ir.args[1] if len(ir.args) > 1 else ir.kwargs.get(key)
            # Extract value if it's a Literal
            value = arg.value if isinstance(arg, IRLiteral) else arg
            if col is None or not isinstance(value, str):
                return None
            if self._is_categorical(ir.args[0]):
                return None  # Arrow has no text kernel for a dictionary
            if func == "str_startswith":
                expr = pc.starts_with(col, value)
            elif func == "str_endswith":
                expr = pc.ends_with(col, value)
            else:
                # Expr.str.contains defaults to REGEX semantics (pandas
                # str.contains), but pc.match_substring is LITERAL — a
                # regex pattern pushed as a literal silently filters
                # everything out (TPC-H q16's 'Customer.*Complaints'
                # matched 0 rows through a scan). Push down only when
                # the match is literal-safe; otherwise leave the filter
                # in-engine where the regex kernel evaluates it.
                regex = ir.kwargs.get("regex", True)
                if regex and set(".^$*+?{}[]\\|()") & set(value):
                    return None
                expr = pc.match_substring(col, value)
            return self._two_valued(expr, ir, negated)

        # Cannot convert this expression
        return None

    def _two_valued(self, expr: Any, ir: Call, negated: bool) -> Any:
        """``expr`` with a missing value as False where eager has no null.

        Only needed under an inversion: elsewhere a null result is already
        dropped by the filter, as eager's False would be.
        """
        if negated and self._nan_fields(ir):
            return pc.coalesce(expr, False)
        return expr

    def children(self) -> list[PhysicalPlan]:
        return []

    @property
    def output_schema(self) -> Schema:
        return self.schema


# A text of a CSV file is given as codes with at most so many values for each row
_CODED_VALUES = 0.25


@dataclass
class PhysicalCSVScan(PhysicalPlan):
    """
    Physical scan of CSV file(s).

    Supports projection pushdown to minimize I/O. Predicates are applied
    after reading since CSV doesn't support native predicate pushdown.

    Read by eager pandas' parser, a part of the file per thread
    (backends/csv_reader.py), or by Arrow's where only that can: compressed and
    remote files.

    Parameters
    ----------
    path : str
        Path to CSV file(s). Supports local paths and globs.
    schema : Schema
        Output schema (after column pruning if applicable).
    columns : tuple[str, ...] | None
        Columns to read. None means all columns.
    predicate : Expr | None
        Filter predicate to apply after reading.
    limit : int | None
        Maximum number of rows to return. Enables early termination.
    sep : str
        Delimiter/separator character.
    header : bool
        Whether the file has a header row.
    skip_rows : int
        Number of rows to skip at the start.
    n_rows : int | None
        Maximum number of rows to read from source.
    pieces : CSVPieces | None
        The parts of the files to read instead of all of ``path``.
    key : SourceKey | None
        What is read, and how.
    types : dict of str to ColumnType, or None
        The types of all columns that the query is planned with; None if only Arrow
        can read the files.
    again : bool
        Whether the query runs again, after rows that these types did not fit.
    batch_ops : tuple of PhysicalPlan
        Operators that work row by row, run on each batch on the thread that read it.
    coded : dict of str to pyarrow.DataType
        Text columns to give as dictionary codes, by the type of their values.
    """

    path: str
    schema: Schema
    columns: tuple[str, ...] | None = None
    predicate: Expr | None = None
    limit: int | None = None
    sep: str = ","
    header: bool = True
    skip_rows: int = 0
    n_rows: int | None = None
    dtype_backend: str | None = None
    pieces: CSVPieces | None = None
    key: SourceKey | None = None
    types: dict[str, ColumnType] | None = None
    again: bool = False
    batch_ops: tuple[PhysicalPlan, ...] = ()
    coded: dict[str, pa.DataType] = field(default_factory=dict)

    @property
    def supports_streaming(self) -> bool:
        return True

    def _resolve_paths(self) -> str | list[str]:
        """Resolve path, expanding glob patterns if needed."""
        path = self.path
        if "*" in path and "://" not in path:
            files = sorted(glob_module.glob(path))
            if not files:
                raise FileNotFoundError(f"No files found matching pattern: {path}")
            return files
        return path

    def execute_batches(self, context: ExecutionContext) -> Iterator[ArrayDict]:
        """
        Stream batches from CSV file(s).

        Supports early termination when a limit is set.

        Yields
        ------
        ArrayDict
            Batches of data from the CSV file(s).
        """
        reader = self._reader()
        if reader is not None:
            yield from self._parsed_batches(reader, context)
            return
        for arrays in self._arrow_batches(context):
            yield through_operators(self.batch_ops, arrays, context)

    def _arrow_batches(self, context: ExecutionContext) -> Iterator[ArrayDict]:
        """The rows as Arrow reads them."""
        if self.pieces is not None:
            yield from self._piece_batches(self.pieces, context)
            return
        if (
            not context.stop_early
            and not context.streaming_enabled
            and self.reads_whole()
        ):
            yield _index_if_read(self._read_whole(context), context)
            return

        # Resolve file paths
        paths = self._resolve_paths()
        if isinstance(paths, str):
            paths = [paths]

        # Configure CSV read options
        read_options = csv.ReadOptions(
            skip_rows=self.skip_rows,
            autogenerate_column_names=not self.header,
            block_size=context.batch_size * 1024,  # Approximate bytes per batch
        )
        parse_options = csv.ParseOptions(delimiter=self.sep)

        rows_yielded = 0
        row_offset = 0

        for file_path in paths:
            # Create streaming reader
            reader = csv.open_csv(
                file_path,
                read_options=read_options,
                parse_options=parse_options,
                convert_options=self._convert_options(),
            )

            for batch in reader:
                batch_len = batch.num_rows
                if batch_len == 0:
                    continue

                # Apply n_rows limit from source
                if self.n_rows is not None:
                    remaining = self.n_rows - rows_yielded
                    if remaining <= 0:
                        return
                    if batch_len > remaining:
                        batch = batch.slice(0, remaining)
                        batch_len = remaining

                # Check limit for early termination
                if self.limit is not None:
                    remaining = self.limit - rows_yielded
                    if remaining <= 0:
                        return
                    if batch_len > remaining:
                        batch = batch.slice(0, remaining)
                        batch_len = remaining

                arrays = _scanned_arrays(
                    eager_csv_nulls(batch, self.dtype_backend),
                    self.dtype_backend,
                    row_offset,
                    columns=list(self.columns) if self.columns else None,
                    schema=self.schema,
                )
                context.index_is_multi = False
                context.index_names = [None]

                yield arrays

                rows_yielded += batch_len
                row_offset += batch_len

                # Early termination check
                if self.limit is not None and rows_yielded >= self.limit:
                    return
                if self.n_rows is not None and rows_yielded >= self.n_rows:
                    return

    def _reader(self) -> CSVReader | None:
        """The reader of the files; None where Arrow has to read them."""
        if self.types is None or self.key is None or self.pieces is not None:
            return None
        files = source_files(self.key)
        names = {file: column_names(self.key.format, file) for file in files}
        columns = list(self.columns) if self.columns else list(self.types)
        if not files or any(
            found is None
            or len(set(found)) < len(found)
            or not set(columns) <= set(found)
            for found in names.values()
        ):
            return None
        types = {name: self.types[name] for name in columns}
        return CSVReader(self.key, files, names, types, self.again)  # type: ignore[arg-type]

    def _parsed_batches(
        self, reader: CSVReader, context: ExecutionContext
    ) -> Iterator[ArrayDict]:
        """The rows of ``reader``, a batch for each part of a file."""

        def finished(columns: ArrayDict) -> tuple[int, ArrayDict]:
            n = len(next(iter(columns.values())))
            arrays = self._engine_arrays(columns)
            if n and self.batch_ops:
                arrays = through_operators(self.batch_ops, arrays, context)
            return n, arrays

        left = min(
            (n for n in (self.limit, self.n_rows) if n is not None), default=None
        )
        if left is not None and left <= 0:
            return
        row_offset = 0
        few = left is not None or context.stop_early
        with closing(reader.batches(finished, few)) as batches:
            for n, arrays in batches:
                if left is not None and n > left:
                    n = left
                    arrays = {name: arr[:n] for name, arr in arrays.items()}
                if not n:
                    continue
                if context.source_index_read or not arrays:
                    arrays[INDEX_COL_NAME] = np.arange(
                        row_offset, row_offset + n, dtype=np.int64
                    )
                row_offset += n
                context.index_is_multi = False
                context.index_names = [None]
                yield arrays
                if left is not None:
                    left -= n
                    if not left:
                        return

    def _engine_arrays(self, columns: ArrayDict) -> ArrayDict:
        """What the reader gave, in the types of the schema."""
        fields = self.schema.fields
        arrays: ArrayDict = {}
        others: dict[str, pa.Array] = {}
        for name, values in columns.items():
            arrays[name] = values
            if isinstance(values, np.ndarray):
                if fields[name].numpy_dtype != values.dtype:
                    # (bools of a column that has missing values)
                    arrays[name] = values.astype(fields[name].numpy_dtype)
            elif name in self.coded:
                arrays[name] = pc.dictionary_encode(values)
            elif fields[name].arrow_type != values.type or self.dtype_backend:
                others[name] = values
        if others:
            batch = pa.RecordBatch.from_pydict(others)
            arrays.update(
                _scanned_arrays(
                    eager_csv_nulls(batch, self.dtype_backend),
                    self.dtype_backend,
                    0,
                    schema=self.schema,
                    index=False,
                )
            )
        return arrays

    def in_batches(self) -> bool:
        """Whether all rows of the files come from the parser, part by part."""
        return self.limit is None and self.n_rows is None and self._reader() is not None

    def widths(self) -> tuple[float, dict[str, float]]:
        """The bytes of a line, and those of each column's value in memory, on average
        over the first block."""
        assert self.key is not None
        format, files = self.key.format, source_files(self.key)[:1]

        def measure() -> tuple[float, dict[str, float]]:
            n_read, block = format.first_rows(files[0])
            n = max(block.num_rows, 1)
            names = block.schema.names
            sizes = {
                name: column.nbytes / n
                for name, column in zip(names, block.columns, strict=True)
            }
            return max(n_read / n, 1), sizes

        return kept(f"widths {format}", files, measure)

    def file_rows(self) -> int:
        """About the rows of the files, judged by the first block."""
        assert self.key is not None
        size = sum(map(os.path.getsize, source_files(self.key)))
        return int(size / self.widths()[0])

    def decoded_size(self) -> int:
        """About the bytes the scanned columns take in memory, judged by the first
        block; 0 where Arrow reads the files."""
        if self._reader() is None:
            return 0
        widths = self.widths()[1]
        row = sum(widths[name] for name in self.columns or widths)
        return int(row * self.file_rows())

    def sampled(self, then: Callable[[ArrayDict], ArrayLike]) -> list[ArrayLike]:
        """``then`` of the rows of a few places spread over the files. (A place inside
        of quotes gives other rows, or is left out.)"""
        reader = self._reader()
        assert reader is not None

        def read(part: Any) -> ArrayLike | None:
            try:
                return then(self._engine_arrays(reader.rows(part)))
            except (OtherTypes, ValueError):
                return None

        pool = shared_pool("lazy-sample")
        found = pool.map(read, reader.places(_SAMPLED_GROUPS))
        return [values for values in found if values is not None and len(values)]

    def codable(self, names: set[str], limit: int | None) -> dict[str, pa.DataType]:
        """The text columns of ``names`` to give as codes, by their type in the engine:
        those whose values repeat in the first block. With a ``limit`` for the size of
        their dictionaries none, as the file does not tell it."""
        if limit is not None or self.types is None or self.key is None:
            return {}
        texts = [name for name in self.schema.names if name in names]
        texts = [name for name in texts if self.types[name].type == pa.string()]
        if not texts or self._reader() is None:
            return {}
        file = source_files(self.key)[0]
        _, block = self.key.format.first_rows(file, tuple(texts))
        coded = [
            name
            for name in texts
            if pa.types.is_string(block.column(name).type)
            and pc.count_distinct(block.column(name)).as_py()
            <= _CODED_VALUES * block.num_rows
        ]
        empty = _scanned_arrays(
            block.select(coded).slice(0, 0),
            self.dtype_backend,
            0,
            schema=self.schema,
            index=False,
        )
        return {name: empty[name].type for name in coded}  # type: ignore[union-attr]

    def _convert_options(self) -> csv.ConvertOptions:
        """read_csv's conversion, parsing only the columns the plan reads."""
        options = csv_convert_options()
        if self.columns:
            options.include_columns = list(self.columns)
        return options

    def reads_whole(self) -> bool:
        """Whether Arrow reads the files in one piece: it parses blocks of
        a file on all cores (``csv.read_csv``), where the streaming reader
        parses one block at a time on one, and the result is converted
        once (a 230 MB file, a group-by of two columns: 1,170 ms -> 250).

        Not with a limit or a row cap, where reading block by block stops
        early, nor for parts of files (a distributed read), nor when the
        files are larger than a share of the machine's memory."""
        if self.limit is not None or self.n_rows is not None or self.pieces:
            return False
        paths = self._resolve_paths()
        if isinstance(paths, str):
            if "://" in paths:
                return False
            paths = [paths]
        budget = _whole_read_budget()
        if budget is None:
            return True
        try:
            size = sum(os.path.getsize(p) for p in paths)
        except OSError:
            return False
        return size <= budget

    def _read_whole(self, context: ExecutionContext) -> ArrayDict:
        paths = self._resolve_paths()
        if isinstance(paths, str):
            paths = [paths]
        read_options = csv.ReadOptions(
            skip_rows=self.skip_rows, autogenerate_column_names=not self.header
        )
        parse_options = csv.ParseOptions(delimiter=self.sep)
        tables = [
            csv.read_csv(
                path,
                read_options=read_options,
                parse_options=parse_options,
                convert_options=self._convert_options(),
            )
            for path in paths
        ]
        context.index_is_multi = False
        context.index_names = [None]
        table = (
            tables[0]
            if len(tables) == 1
            else pa.concat_tables(tables, promote_options="permissive")
        )
        if table.num_rows == 0:
            return _empty_scanned(self.schema)
        arrays = _scanned_arrays(
            eager_csv_nulls(table, self.dtype_backend),
            self.dtype_backend,
            0,
            columns=list(self.columns) if self.columns else None,
            schema=self.schema,
        )
        return _in_one_piece(arrays)

    def _piece_batches(
        self, pieces: CSVPieces, context: ExecutionContext
    ) -> Iterator[ArrayDict]:
        """The rows of ``pieces``. The query was planned with a type for each
        column, which a missing value in one of integers would change."""
        without = frozenset(
            name
            for name in self.schema.names
            if self.dtype_backend is None
            and (dtype := self.schema[name].numpy_dtype) is not None
            and np.dtype(dtype).kind in "iub"
        )
        row_offset = 0
        for file, batch in pieces.batches(self.columns):
            if missing := columns_with_nulls(batch) & without:
                raise ColumnHasNulls(
                    f"missing values in {sorted(missing)} of {file}, "
                    "which the start of the source does not have",
                    self.path,
                    missing,
                )
            if batch.num_rows:
                arrays = _scanned_arrays(
                    eager_csv_nulls(batch, self.dtype_backend),
                    self.dtype_backend,
                    row_offset,
                    columns=list(self.columns) if self.columns else None,
                    schema=self.schema,
                )
                yield _in_one_piece(arrays)
                context.index_is_multi = False
                context.index_names = [None]
                row_offset += batch.num_rows

    def execute(self, context: ExecutionContext) -> ArrayDict:
        """
        Execute and return all data at once.

        For non-streaming execution or when downstream operators need
        all data. Materializes batches from execute_batches() into
        a single ArrayDict.
        """

        if (
            self.pieces is None
            and self.types is None
            and not context.stop_early
            and self.reads_whole()
        ):
            return self._read_whole(context)

        # Collect all batches
        batches = list(self.execute_batches(context))

        if not batches:
            return _empty_scanned(self.schema)

        if len(batches) == 1:
            return batches[0]

        return _concat_scanned(batches)

    def children(self) -> list[PhysicalPlan]:
        return []

    @property
    def output_schema(self) -> Schema:
        return self.schema
