"""
Logical plan nodes for lazy pandas.

These nodes represent the structure of a query before optimization
and physical planning.
"""

from __future__ import annotations

from contextlib import nullcontext
import copy
from dataclasses import (
    dataclass,
    field,
    replace,
)
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    TypeAlias,
)
import weakref

import numpy as np

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Hashable,
        Iterable,
        Mapping,
    )

    from pandas._typing import DtypeObj

    from pandas import DataFrame
    from pandas.lazy.backends.asof import AsofSpec
    from pandas.lazy.backends.rolling_time import TimeRollingSpec
    from pandas.lazy.csv_pieces import CSVPieces
    from pandas.lazy.optimize.cardinality import ColumnStats
    from pandas.lazy.optimize.utils import JoinColumnMapping
    from pandas.lazy.parquet_pieces import ParquetPieces

import datetime
import glob
import math
import os
import zlib

import pyarrow as pa
from pyarrow import csv
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from pandas._config import (
    get_option,
    is_nan_na,
    using_string_dtype,
)

from pandas.errors import MergeError

from pandas.core.dtypes.dtypes import (
    ArrowDtype,
    BaseMaskedDtype,
)

from pandas.lazy.backends.convert import (
    csv_convert_options,
    eager_csv_nulls,
    eager_source_frame,
)
from pandas.lazy.backends.csv_reader import (
    ColumnType,
    SourceKey,
    first_types,
    known_types,
)
from pandas.lazy.backends.parquet_files import (
    arrow_schema as arrow_schema_of,
    distinct_texts,
    footer,
    has_missing,
    kept,
    read_footers,
)
from pandas.lazy.backends.types import (
    INDEX_COL_PREFIX,
    is_index_col,
)
from pandas.lazy.csv_pieces import CSVFormat
from pandas.lazy.expr import (
    Expr,
    extract_output_name,
)
from pandas.lazy.files import (
    arrow_input,
    csv_files_at,
    file_size,
    files_at,
    is_pattern,
    is_url,
    starts_of,
)
from pandas.lazy.ir import (
    Alias,
    Cast,
    FieldRef,
)
from pandas.lazy.naming import renamed_column
from pandas.lazy.type_inference import (
    float_in_storage,
    grouped_aggregates,
    infer_expr_dtype,
    may_miss_by_value,
)
from pandas.lazy.types import (
    LazyDtype,
    ObjectKind,
    Schema,
    column_names,
)
from pandas.lazy.walk import each_node


def _fresh_range_index_fields(data_names: set[str]) -> dict[str, LazyDtype]:
    """Index metadata for an operator that emits a fresh default RangeIndex.

    Aggregate and Join produce a brand-new positional index, which a later
    ``reset_index()`` materializes as a leading integer column (matching
    eager pandas). The column is named ``"index"`` unless that name is already
    taken by a data column, in which case pandas falls back to ``"level_0"``.
    """
    name = "index" if "index" not in data_names else "level_0"
    return {name: LazyDtype("numeric", np.dtype("int64"), None, False)}


def _unify_concat_dtypes(dtypes: list[LazyDtype]) -> LazyDtype:
    """Combine the dtypes of one column across the inputs of a vertical concat.

    The result is the common dtype ``pd.concat`` picks (``find_common_type``):
    int + float is float64, a NumPy and an Arrow dtype give the Arrow common
    type, masked + Arrow and numeric + string give object. It is nullable if
    any input is, so optimizer rewrites that depend on non-nullability do not
    fire on a column that concat can fill with NaN.
    """
    from pandas.core.dtypes.cast import find_common_type

    if any(d.object_in_eager for d in dtypes):
        # objects beside booleans are objects in eager
        plain = [replace(d, object_in_eager=False) for d in dtypes]
        out = _unify_concat_dtypes(plain)
        masked = out.is_boolean() and out.arrow_type is None
        return replace(out, object_in_eager=True) if masked else out
    first = dtypes[0]
    nullable = any(d.nullable for d in dtypes)
    if any(d.objects != first.objects for d in dtypes):
        return _unify_concat_dtypes([replace(d, objects=None) for d in dtypes])

    def _npdt(d: LazyDtype) -> Any:
        # ``numpy_dtype`` may be a numpy scalar *type* (from Arrow's
        # to_pandas_dtype) rather than a np.dtype; normalize it.
        return np.dtype(d.numpy_dtype) if d.numpy_dtype is not None else None

    # Identical concrete dtype across all inputs: only nullability can change.
    if all(
        d.category == first.category
        and _npdt(d) == _npdt(first)
        and d.arrow_type == first.arrow_type
        and d.na_semantics == first.na_semantics
        and d.categorical == first.categorical
        for d in dtypes[1:]
    ):
        return first.with_nullable(nullable)

    # Categoricals whose categories differ concat to the common type of
    # their values (two categoricals of strings give ``str``); a dictionary
    # column whose categories the schema does not know gives object.
    if any(
        d.arrow_type is not None and pa.types.is_dictionary(d.arrow_type)
        for d in dtypes
    ):
        values = [
            d.categorical.categories.dtype
            if d.categorical is not None
            else d.to_pandas_dtype()
            for d in dtypes
        ]
        common = find_common_type(values)
        if common == np.dtype("object"):
            return LazyDtype("object", np.dtype("object"), None, True)
        # a categorical can hold a missing value whatever its categories
        return LazyDtype.from_pandas_dtype(common).after_introducing_nulls()

    common = find_common_type([d.to_pandas_dtype() for d in dtypes])
    return LazyDtype.from_pandas_dtype(common, has_nulls=nullable)


# What reading a file's metadata or a sample of it for a size estimate may
# raise (a missing or unreadable file, a malformed footer or gzip stream,
# statistics of mixed types): the estimate is then unknown, never an error of the query.
_ESTIMATE_ERRORS = (
    OSError,
    ValueError,
    TypeError,
    EOFError,
    zlib.error,
    pa.ArrowException,
)


class LogicalPlan:
    """
    Base class for logical plan nodes, which are dataclasses.
    """

    # the names of the fields that hold other nodes
    _inputs: tuple[str, ...] = ()
    # the one that holds the only input
    _only_input: str | None = None
    _cached_schema: Schema | None = None
    # what was found out with a schema, and holds as long as that is the schema
    _cached_hidden: tuple[Schema, bool] | None = None
    # (in a tuple, as None is an answer)
    _cached_rows: tuple[int | None] | None = None
    # (optimize/filtered_keys.py) by a column and a range of its values
    _cached_in_range: dict[tuple[str, float, float], int | None] | None = None
    # of a join: the schemas of both sides, and where its columns come from
    _cached_origins: tuple[Schema, Schema, JoinColumnMapping] | None = None

    def __init_subclass__(cls) -> None:
        kinds = cls.__annotations__.items()
        cls._inputs = tuple(name for name, kind in kinds if "LogicalPlan" in str(kind))
        cls._only_input = "input" if cls._inputs == ("input",) else None

    def resolve_schema(self) -> Schema:
        """
        Resolve output schema for this plan node.

        Results are cached to avoid repeated computation during
        physical planning.
        """
        if self._cached_schema is not None:
            return self._cached_schema
        self._cached_schema = self._resolve_schema_impl()
        return self._cached_schema

    def invalidate_schema_cache(self) -> None:
        """Clear cached schemas on this node and all descendants.

        A ``DataFrameSource`` schema is derived from a live, user-held
        DataFrame whose dtypes can change after the plan is built (an int
        column gains a NaN and becomes float). Clearing the cache before
        optimization guarantees nullability-dependent rewrites see the current
        dtypes rather than a stale snapshot captured at construction time.
        """
        for node in each_node(self):
            node._cached_schema = None

    def refresh_schema_cache(self, seen: dict[int, bool] | None = None) -> bool:
        """Read the frames under this plan again, and clear the cached
        schemas that a changed frame makes stale; True if one changed.

        The cheap form of ``invalidate_schema_cache`` run before every
        optimization: a source whose frame still has the same column types
        keeps the schemas cached above it (re-deriving the schema of a
        105-column ``df.lazy()`` on every query cost ~0.4 ms). ``seen``
        holds each node's answer, so a node several parents share is read
        once.
        """
        seen = {} if seen is None else seen
        known = seen.get(id(self))
        if known is not None:
            return known
        changed = False
        for child in self.children():
            # every child, not up to the first change
            changed = child.refresh_schema_cache(seen) or changed
        if changed:
            self._cached_schema = None
        # (a frame may have other rows and values, whatever its types)
        self._cached_rows = None
        self._cached_in_range = None
        seen[id(self)] = changed
        return changed

    def _resolve_schema_impl(self) -> Schema:
        """Actual schema resolution - override in subclasses."""
        raise NotImplementedError(
            f"{type(self).__name__} must implement _resolve_schema_impl()"
        )

    def may_hide_missing(self) -> bool:
        """Whether a column that the schema gives as NumPy integers or bools, which
        have no missing values, may turn out to have some: one read from a file, or
        a division by a column with zeros. Such a column is float64 or object then."""
        schema = self.resolve_schema()
        known = self._cached_hidden
        if known is None or known[0] is not schema:
            known = self._cached_hidden = schema, self._may_hide_missing()
        return known[1]

    def _may_hide_missing(self) -> bool:
        return any(child.may_hide_missing() for child in self.children())

    def children(self) -> list[LogicalPlan]:
        """The plans this one reads."""
        if self._only_input is not None:
            return [getattr(self, self._only_input)]
        below: list[LogicalPlan] = []
        for name in self._inputs:
            value = getattr(self, name)
            if isinstance(value, tuple):
                below.extend(value)
            else:
                below.append(value)
        return below

    def estimate_row_count(self) -> int | None:
        """
        Estimate the number of rows this plan node will produce.

        Used by the physical planner for optimization decisions such as:
        - Join build/probe side selection (build on smaller side)
        - Choosing between algorithms (hash vs sort-merge join)
        - Parallel execution decisions

        Returns
        -------
        int or None
            Estimated row count, or None if unknown.

        Notes
        -----
        These are rough estimates for optimization purposes.
        Actual row counts may differ significantly, especially
        after filters with unknown selectivity.
        """
        if self._cached_rows is None:
            self._cached_rows = (self._estimate_row_count_impl(),)
        return self._cached_rows[0]

    def _estimate_row_count_impl(self) -> int | None:
        """Override in subclasses to provide row count estimates."""
        # Default: unknown
        return None

    def column_statistics(self, name: str) -> ColumnStats | None:
        """Best-effort `ColumnStats` for a source column, or None.

        Sources compute statistics (sampled for in-memory frames, metadata for
        Parquet); row-preserving operators that pass a column through unchanged
        delegate to their input, so a `Filter`'s selectivity estimate can size
        a predicate by the underlying column's real distribution. Operators
        that transform or aggregate a column return None for it. Used only by
        the cardinality model, which always has a constant fallback.
        """
        children = self.children()
        if len(children) == 1:
            return children[0].column_statistics(name)
        return None


# Sampled column statistics, kept across lazy queries on the same DataFrame:
# every ``df.lazy()`` builds a fresh DataFrameSource, so a per-source cache
# alone recomputed them (an NDV sample per join/group key, 15-65 ms per TPC-H
# query) on every collect. Keyed by the frame's id and dropped when the frame
# is garbage collected; each entry also records the column's length and dtype
# and is recomputed when either changes. An in-place value edit is not
# detected, which is acceptable because the statistics only feed cardinality
# estimates (plan choice), never results.
_FRAME_STATS: dict[int, tuple[weakref.ref[Any], dict[Any, Any]]] = {}


def _frame_column_stats(df: DataFrame, name: str) -> ColumnStats:
    from pandas.lazy.optimize.cardinality import compute_column_stats

    return kept_of_frame(df, name, (name,), lambda: compute_column_stats(df[name]))


def kept_of_frame[T](
    df: DataFrame, what: Hashable, columns: tuple[str, ...], make: Callable[[], T]
) -> T:
    """What ``make`` gives for ``columns`` of ``df``, or gave for an earlier query."""
    key = id(df)
    entry = _FRAME_STATS.get(key)
    if entry is None or entry[0]() is not df:
        entry = (weakref.ref(df), {})
        _FRAME_STATS[key] = entry
        weakref.finalize(df, _FRAME_STATS.pop, key, None)
    names = column_names(df.columns)
    dtypes = [df._get_column_array(names.index(name)).dtype for name in columns]
    fingerprint = (len(df), *dtypes)
    cached = entry[1].get(what)
    if cached is not None and cached[0] == fingerprint:
        return cached[1]
    value = make()
    entry[1][what] = (fingerprint, value)
    return value


def _in_native_byte_order(df: DataFrame) -> DataFrame:
    """``df`` with its NumPy columns of the other byte order (``>i8`` on a
    little-endian machine) in the machine's own, the same values.

    pandas' take and group-by kernels refuse a big-endian buffer
    (``ValueError: Big-endian buffer not supported``), so a filter of such a
    frame failed in the default evaluator. Every evaluator now reads the
    column in native order. Returns ``df`` itself when nothing changes.
    """
    # (by block: a wide frame has few, and ``df.dtypes`` builds a Series, 20 us)
    if all(
        not isinstance(block.dtype, np.dtype) or block.dtype.isnative
        for block in df._mgr.blocks
    ):
        return df
    swapped = {
        name: dtype.newbyteorder("=")
        for name, dtype in df.dtypes.items()
        if isinstance(dtype, np.dtype) and not dtype.isnative
    }
    return df.astype(swapped)


@dataclass
class DataFrameSource(LogicalPlan):
    """Source node wrapping an eager DataFrame.

    ``columns`` narrows it to those columns of ``df`` (in the frame's
    order); None is all of them. Column pruning sets it, so that a filter
    over a wide frame does not gather columns nothing reads.
    """

    df: DataFrame
    columns: tuple[str, ...] | None = None
    # what ``to_query`` calls it, if the caller gives it no name
    table: str | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        # Duplicate labels make column lookup return a DataFrame instead of a
        # Series, which otherwise crashes deep in execution with a cryptic
        # AttributeError. Fail clearly at plan construction instead.
        if self.df.columns.has_duplicates:
            dups = self.df.columns[self.df.columns.duplicated()].unique().tolist()
            raise NotImplementedError(
                "lazy pandas does not support DataFrames with duplicate column "
                f"labels: {dups}. Rename or drop the duplicates before going lazy."
            )
        # The engine reserves the "__index" prefix for internal index columns
        # (see backends.types.is_index_col). A user column in that namespace
        # would be overwritten by the real index during scanning and stripped
        # from the output as engine metadata, silently losing data. Reject it
        # clearly at construction instead.

        # "__lazy_selection__" is the key under which operators hand a
        # deferred filter along with the columns (physical.base.SELECTION_COL)
        reserved = [
            c
            for c in column_names(self.df.columns)
            if c.startswith(INDEX_COL_PREFIX) or c == "__lazy_selection__"
        ]
        if reserved:
            raise NotImplementedError(
                f"lazy pandas reserves the {INDEX_COL_PREFIX!r} column-name "
                f"prefix and the name '__lazy_selection__' for internal use; "
                f"rename these columns before going lazy: {reserved}."
            )
        self.df = _in_native_byte_order(self.df)
        self._cached_schema = None
        self._stats_cache: dict[str, ColumnStats] = {}
        # the whole frame's schema, shared with narrowed copies (projection
        # pushdown makes one per query: 105 columns cost ~0.5 ms each time);
        # read again from the frame before each optimization
        self._frame_schema: list[Schema] = []
        # the frame schema this node's cached schema was cut from
        self._read_from: Schema | None = None

    def invalidate_schema_cache(self) -> None:
        # the frame may have changed: its narrowed copies read it again too
        super().invalidate_schema_cache()
        self._frame_schema.clear()

    def refresh_schema_cache(self, seen: dict[int, bool] | None = None) -> bool:
        seen = {} if seen is None else seen
        known = seen.get(id(self))
        if known is not None:
            return known
        self._cached_rows = None
        current = Schema.from_dataframe(self.df)
        changed = self._read_from is None or self._read_from != current
        if changed:
            # (the list is shared: narrowed copies compare their own
            # ``_read_from``, so each clears its cache)
            self._frame_schema[:] = [current]
            self._cached_schema = None
            self._read_from = None
        seen[id(self)] = changed
        return changed

    def _resolve_schema_impl(self) -> Schema:
        if not self._frame_schema:
            self._frame_schema.append(Schema.from_dataframe(self.df))
        schema = self._frame_schema[0]
        self._read_from = schema
        columns = self.columns
        if columns is None:
            return schema
        return schema.derive(
            columns,
            lambda: Schema(
                {name: schema.fields[name] for name in columns},
                index_fields=schema.index_fields,
            ),
        )

    def narrowed(self, columns: tuple[str, ...]) -> DataFrameSource:
        """This source with only ``columns``, sharing its statistics."""
        # a copy, not a new source: the frame was checked when this one
        # was made (column pruning narrows the source of every query)
        source = copy.copy(self)
        source.columns = columns
        source._cached_schema = None
        return source  # (statistics and the frame's schema shared)

    def frame(self) -> DataFrame:
        """The frame this source stands for (a narrowed one selects)."""
        if self.columns is None:
            return self.df
        return self.df.loc[:, list(self.columns)]

    def _estimate_row_count_impl(self) -> int | None:
        return len(self.df)

    def column_statistics(self, name: str) -> ColumnStats | None:
        if name not in self.df.columns:
            return None
        if name not in self._stats_cache:
            self._stats_cache[name] = _frame_column_stats(self.df, name)
        return self._stats_cache[name]

    def __repr__(self) -> str:
        cols = list(self.df.columns if self.columns is None else self.columns)
        return f"DataFrameSource(columns={cols}, rows={len(self.df)})"


ONE_ROW = "__one_row"


def one_row_source() -> DataFrameSource:
    """A table of one row and nothing of interest, for values that are of no table."""
    from pandas import DataFrame

    return DataFrameSource(DataFrame({ONE_ROW: [0]}))


def is_one_row_source(node: LogicalPlan) -> bool:
    return isinstance(node, DataFrameSource) and ONE_ROW in node.df.columns


def with_table_name(plan: LogicalPlan, name: str) -> LogicalPlan:
    """``plan``, if it only reads a table, with that one's name for ``to_query``."""
    if isinstance(plan, Project) and all(
        isinstance(e._ir, FieldRef) for e in plan.exprs
    ):
        return with_inputs(plan, lambda node: with_table_name(node, name))
    if (
        isinstance(plan, (DataFrameSource, ParquetSource, CSVSource))
        and plan.table is None
    ):
        plan = copy.copy(plan)
        plan.table = name
    return plan


def _eager_scan_schema(
    arrow_schema: pa.Schema,
    dtype_backend: str | None,
    null_columns: frozenset[str] = frozenset(),
) -> Schema:
    """The lazy schema of a file scan: the dtypes eager pandas would read.

    Storage decides inside the engine, so the source sets each column's
    storage exactly as ``read_parquet``/``read_csv(engine="pyarrow")`` would.
    Eager reads the whole file at once, so a NumPy int/bool column with a null
    anywhere (``null_columns``, from the file's statistics) is float64/object
    in every batch.
    """

    frame = eager_source_frame(arrow_schema.empty_table(), dtype_backend)
    fields = {}
    for name, dtype in zip(frame.columns, frame.dtypes.tolist(), strict=True):
        if name in null_columns and isinstance(dtype, np.dtype):
            if dtype.kind in "iu":
                dtype = np.dtype("float64")
            elif dtype.kind == "b":
                dtype = np.dtype("object")
        field = LazyDtype.from_pandas_dtype(dtype)
        if field.categorical is not None and field.arrow_type is not None:
            # the categories are in the data, which is not read here
            field = replace(field, categorical=None)
        if dtype == object and name in arrow_schema.names:
            field = replace(field, objects=_kind_of_objects(arrow_schema.field(name)))
        fields[name] = field
    return Schema(fields)


def _kind_of_objects(column: pa.Field) -> ObjectKind | None:
    """What Python objects pandas makes of the values of a file's column."""
    if pa.types.is_decimal(column.type):
        return "decimal"
    return "date" if pa.types.is_date(column.type) else None


def _csv_types_schema(
    types: dict[str, ColumnType], dtype_backend: str | None
) -> Schema:
    """The lazy schema of a CSV file with columns of these types."""
    schema = pa.schema([(name, type_.type) for name, type_ in types.items()])
    missing = frozenset(name for name, type_ in types.items() if type_.missing)
    return _eager_scan_schema(
        eager_csv_nulls(schema, dtype_backend), dtype_backend, missing
    )


def _with_missing(dtype: LazyDtype) -> LazyDtype:
    """What eager pandas makes of NumPy integers or bools with a missing value."""
    wide = np.dtype("object" if dtype.is_boolean() else "float64")
    return LazyDtype.from_pandas_dtype(wide)


def _whole_numbers_and_bools(schema: Schema) -> set[str]:
    """The columns given as NumPy integers or bools without a missing value."""
    return {
        name
        for name, dtype in schema.fields.items()
        if dtype.arrow_type is None
        and not dtype.nullable
        and dtype.numpy_dtype is not None
        and dtype.numpy_dtype.kind in "iub"
    }


def _holds_objects(schema: Schema, name: str) -> bool:
    return name in schema and schema[name].to_pandas_dtype() == np.dtype(object)


def _held_in_arrow(schema: Schema, types: Mapping[str, pa.DataType]) -> Schema:
    held = {name: LazyDtype.from_arrow_type(kind) for name, kind in types.items()}
    return Schema({**schema.fields, **held}, index_fields=schema.index_fields)


def _parquet_date_columns(files: list[str]) -> frozenset[str]:
    """The columns that are dates in every one of ``files``."""
    schemas = [arrow_schema_of(path) for path in files]
    return frozenset(
        name
        for name in schemas[0].names
        if all(
            schema.get_all_field_indices(name)
            and schema.field(name).type == pa.date32()
            for schema in schemas
        )
    )


def _parquet_decimal_columns(files: list[str]) -> dict[str, pa.DataType]:
    """The columns that are decimals of one type in every one of ``files``."""
    schemas = [arrow_schema_of(path) for path in files]
    return {
        name: kind
        for name, kind in zip(schemas[0].names, schemas[0].types, strict=True)
        if pa.types.is_decimal128(kind)
        and kind.scale >= 0
        and all(
            schema.get_all_field_indices(name) and schema.field(name).type == kind
            for schema in schemas
        )
    }


def _parquet_decimal_extremes(files: list[str]) -> dict[str, tuple[int, int]]:
    """The smallest and the largest value of decimal columns of ``files``, as whole
    numbers of the last place, by the statistics of the footers (no data is read).
    Without the columns of which a row group does not tell."""
    names = set(_parquet_decimal_columns(files))
    found: dict[str, tuple[int, int]] = {}
    unknown = set()
    for path in files:
        meta = footer(path)
        at = {
            meta.schema.column(c).path: c
            for c in range(meta.num_columns)
            if meta.schema.column(c).path in names
        }
        for rg in range(meta.num_row_groups):
            group = meta.row_group(rg)
            for name, c in at.items():
                column = group.column(c)
                told = column.statistics
                if told is None or not told.has_min_max:
                    if told is None or told.null_count != column.num_values:
                        unknown.add(name)
                    continue
                low, high = (_whole_number(v) for v in (told.min_raw, told.max_raw))
                if name in found:
                    low, high = min(low, found[name][0]), max(high, found[name][1])
                found[name] = low, high
    return {name: found[name] for name in found if name not in unknown}


def _whole_number(stored: object) -> int:
    """A decimal of a footer's statistics as Parquet stores it."""
    if isinstance(stored, bytes):
        return int.from_bytes(stored, "big", signed=True)
    assert isinstance(stored, int)
    return stored


def _parquet_null_columns(files: list[str]) -> tuple[frozenset[str], frozenset[str]]:
    """Columns with a null in any row group, and columns of which a file does not
    tell, from the Parquet footers (no data is read)."""
    names: set[str] = set()
    unknown: set[str] = set()
    for path in files:
        meta = footer(path)
        optional = [
            meta.schema.column(c).max_definition_level > 0
            for c in range(meta.num_columns)
        ]
        for rg in range(meta.num_row_groups):
            group = meta.row_group(rg)
            for c in range(group.num_columns):
                column = group.column(c)
                stats = column.statistics
                if stats is not None and stats.has_null_count:
                    if stats.null_count:
                        names.add(column.path_in_schema)
                elif optional[c] and group.num_rows:
                    unknown.add(column.path_in_schema)
    return frozenset(names), frozenset(unknown)


# Row groups count as ranges of a column while they overlap by at most this much.
_RANGES_OVERLAP = 1.1


_SECONDS = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9}


def _parquet_statistics(
    footers: Iterable[tuple[pq.FileMetaData, Iterable[int]]],
) -> dict[str, ColumnStats]:
    """Each column's statistics over the given row groups of files."""
    from pandas.lazy.optimize.cardinality import (
        ColumnStats,
        as_number,
    )

    # Per column: running min/max (times in seconds), the summed widths of the row
    # groups' ranges, summed null_count, and flags for whether every chunk
    # supplied each statistic.
    acc: dict[str, dict[str, Any]] = {}
    total_rows = 0
    try:
        for md, row_groups in footers:
            # (a file has durations as numbers of their unit)
            units = {
                f.name: _SECONDS[f.type.unit]
                for f in md.schema.to_arrow_schema()
                if pa.types.is_duration(f.type)
            }
            for rg_i in row_groups:
                rg = md.row_group(rg_i)
                total_rows += rg.num_rows
                for j in range(md.num_columns):
                    cc = rg.column(j)
                    st = cc.statistics
                    a = acc.setdefault(
                        cc.path_in_schema,
                        {
                            "min": None,
                            "max": None,
                            "widths": 0,
                            "ranges": 0,
                            "nulls": 0,
                            "has_nulls": True,
                            "step": 1,
                        },
                    )
                    if st is not None and st.has_min_max:
                        lo, hi = st.min, st.max
                        step = 1 if type(lo) is int else None
                        if type(lo) is datetime.date:
                            step = 86_400
                        if step != 1:
                            lo, hi = as_number(lo), as_number(hi)
                        elif cc.path_in_schema in units:
                            unit, step = units[cc.path_in_schema], None
                            lo, hi = lo * unit, hi * unit
                        if lo is not None and hi is not None:
                            a["min"] = lo if a["min"] is None else min(a["min"], lo)
                            a["max"] = hi if a["max"] is None else max(a["max"], hi)
                            a["widths"] += hi - lo
                            a["ranges"] += 1
                            a["step"] = step
                    if st is not None and st.has_null_count:
                        a["nulls"] += st.null_count
                    else:
                        a["has_nulls"] = False
    except _ESTIMATE_ERRORS:
        return {}

    result: dict[str, ColumnStats] = {}
    for nm, a in acc.items():
        ndv = None
        if a["ranges"] and a["step"]:
            # Whole numbers or days in a range narrower than the table is long: about
            # as many values as the range has. A file does not tell more.
            span = int(a["max"] - a["min"]) // a["step"] + 1
            ndv = span if span <= total_rows else None
        result[nm] = ColumnStats(
            row_count=total_rows,
            ndv=ndv,
            min_val=(float(a["min"]) if a["min"] is not None else None),
            max_val=(float(a["max"]) if a["max"] is not None else None),
            null_count=(a["nulls"] if a["has_nulls"] else None),
            approximate=False,
            # (the widths of overlapping ranges add up to more than the whole)
            in_ranges=a["ranges"] > 1
            and a["widths"] <= _RANGES_OVERLAP * (a["max"] - a["min"]),
        )
    return result


def _check_text_is_utf8(schema: pa.Schema, first: pa.RecordBatch | None) -> None:
    """Raise as ``read_csv`` does for text that is not UTF-8. (Arrow reads such a
    column as bytes, which no text compares equal to.)"""
    for i, column in enumerate(schema):
        kind = column.type
        if not (pa.types.is_binary(kind) or pa.types.is_large_binary(kind)):
            continue
        for value in [] if first is None else first.column(i).to_pylist():
            if value is not None:
                value.decode("utf-8")
        raise ValueError(
            f"lazy: the text of CSV column {column.name!r} is not UTF-8; save the "
            "file as UTF-8 first"
        )


def _no_name_twice(schema: pa.Schema, path: str, reader: str) -> None:
    """Raise if the file at ``path`` has two columns of one name."""
    names = schema.names
    if len(set(names)) < len(names):
        twice = sorted({name for name in names if names.count(name) > 1})
        raise ValueError(
            f"{path} has more than one column named {twice}; lazy pandas does "
            "not support duplicate column names. Rename them in the file, or "
            f"read it with pandas.{reader}"
        )


@dataclass
class ParquetSource(LogicalPlan):
    """
    Source node for reading Parquet files lazily.

    Supports predicate and projection pushdown to minimize I/O.
    The actual reading happens during physical execution.

    Parameters
    ----------
    path : str
        Path to Parquet file or directory. Supports:
        - Local paths: "/path/to/data.parquet"
        - Glob patterns: "/path/to/*.parquet"
        - URLs of files, folders and globs: "s3://bucket/data.parquet",
          "abfss://container@account.dfs.core.windows.net/data/*.parquet"
    columns : tuple[str, ...] | None
        Columns to read. None means all columns.
        Set by ProjectionPruning optimization pass.
    predicate : Expr | None
        Filter predicate to push down to Parquet reader.
        Set by PredicatePushdown optimization pass.
    """

    path: str
    columns: tuple[str, ...] | None = None
    predicate: Expr | None = None
    # Row limit pushed into the scan (head over scan). Enables early
    # read termination and the direct small-limit ParquetFile path.
    # Set by the LimitPushdown optimization pass.
    limit: int | None = None
    # Storage of the scanned columns, as read_parquet's ``dtype_backend``:
    # None gives eager's default dtypes (NumPy numerics, Arrow-backed str).
    dtype_backend: str | None = None
    # The row groups to read; None reads all of ``path``. The schema is the
    # whole source's either way, because a column's type depends on whether
    # any file has a null in it (``part``).
    pieces: ParquetPieces | None = None
    # what ``to_query`` calls it, if the caller gives it no name
    table: str | None = field(default=None, compare=False)

    # Cached schema from Parquet metadata
    _parquet_schema: Schema | None = None
    # The columns of which the metadata do not tell whether a value is missing
    _unknown: frozenset[str] = frozenset()

    def _resolve_schema_impl(self) -> Schema:

        if self._parquet_schema is not None:
            schema = self._parquet_schema
        else:
            # Read schema from Parquet metadata (no data read)
            schema = self._read_parquet_schema()
            # Cache it for future use
            object.__setattr__(self, "_parquet_schema", schema)

        # If columns are specified, filter schema
        if self.columns is not None:
            return Schema({c: schema[c] for c in self.columns if c in schema})
        return schema

    def file_schema(self) -> Schema:
        """The types of all columns of the file, read or not."""
        self.resolve_schema()
        assert self._parquet_schema is not None
        return self._parquet_schema

    def _may_hide_missing(self) -> bool:
        columns = _whole_numbers_and_bools(self.resolve_schema())
        return not columns.isdisjoint(self._unknown)

    def with_missing_found(self) -> ParquetSource:
        """This source with the types of the columns it reads known: those that
        ``may_hide_missing`` is about are read first. (All batches of a column must
        have one type, whatever they hold.)"""
        from pandas.lazy.optimize.utils import get_referenced_columns

        schema = self.file_schema()
        read = set(schema.names if self.columns is None else self.columns)
        if self.predicate is not None:
            read |= get_referenced_columns(self.predicate)
        unsure = read & self._unknown & _whole_numbers_and_bools(schema)
        if not unsure:
            return self
        files = self._files()
        fields = dict(schema.fields)
        for name in unsure:
            if has_missing(files, name):
                fields[name] = _with_missing(fields[name])
        return replace(
            self, _parquet_schema=Schema(fields), _unknown=self._unknown - unsure
        )

    def date_columns(self) -> frozenset[str]:
        """The columns that hold dates in each file and are read as objects."""
        if self.dtype_backend is not None or self.pieces is not None:
            return frozenset()
        schema = self.resolve_schema()
        files = self._files()
        if not files:
            return frozenset()
        names = kept("dates", files, lambda: _parquet_date_columns(files))
        return frozenset(name for name in names if _holds_objects(schema, name))

    def decimal_columns(self) -> dict[str, pa.DataType]:
        """The columns that hold decimals of one type in each file and are read as
        objects, with that type."""
        if self.dtype_backend is not None or self.pieces is not None:
            return {}
        schema = self.resolve_schema()
        files = self._files()
        if not files:
            return {}
        kinds = kept("decimals", files, lambda: _parquet_decimal_columns(files))
        return {n: kind for n, kind in kinds.items() if _holds_objects(schema, n)}

    def decimal_extremes(self) -> dict[str, tuple[int, int]]:
        """The smallest and largest value of ``decimal_columns`` as whole numbers of
        the last place, where the footers tell."""
        files = self._files()
        if not files:
            return {}
        return kept("decimal extremes", files, lambda: _parquet_decimal_extremes(files))

    def held_in_arrow(self, types: Mapping[str, pa.DataType]) -> ParquetSource:
        """This source with the dates or decimals of some of its columns left in
        Arrow, in ``types``."""
        schema = _held_in_arrow(self.file_schema(), types)
        return replace(self, _parquet_schema=schema)

    def _files(self) -> list[str]:
        if is_url(self.path):
            files = files_at(self.path)
            read_footers(files)
            return files
        if is_pattern(self.path):
            # in the order of their names, whatever order the folder lists them in
            return sorted(glob.glob(self.path))
        if os.path.isdir(self.path):
            return list(ds.dataset(self.path, format="parquet").files)
        return [self.path]

    def part(self, pieces: ParquetPieces) -> ParquetSource:
        """This source restricted to some of its row groups."""
        self.resolve_schema()
        return replace(self, pieces=pieces)

    def _read_parquet_schema(self) -> Schema:
        """Read schema from Parquet file metadata without reading data."""
        path = self.path
        files = self._files()
        if is_url(path) or is_pattern(path):
            # Glob pattern: all matching files share a schema; read the first.
            if not files:
                raise FileNotFoundError(f"No files match pattern: {path}")
            arrow_schema = arrow_schema_of(files[0])
        elif os.path.isdir(path):
            # Directory of parquet files: ParquetFile rejects directories, so
            # use the directory-aware Dataset API (matching physical scanning).
            arrow_schema = ds.dataset(path, format="parquet").schema
        else:
            arrow_schema = arrow_schema_of(path)

        _no_name_twice(arrow_schema, path, "read_parquet")
        null_columns: frozenset[str] = frozenset()
        if self.dtype_backend is None:
            null_columns, self._unknown = kept(
                "nulls", files, lambda: _parquet_null_columns(files)
            )

        def fields() -> dict[str, LazyDtype]:
            schema = _eager_scan_schema(arrow_schema, self.dtype_backend, null_columns)
            # An unnamed index that pandas stored (``__index_level_0__``) is no
            # column of the scan: the engine numbers the rows itself, and leaves
            # out columns of such names (a projection that listed it failed over
            # a join).
            return {n: t for n, t in schema.fields.items() if not is_index_col(n)}

        # (3 ms for the 105 columns of ClickBench, as long as the rest of planning)
        options = (using_string_dtype(), get_option("mode.string_storage"), is_nan_na())
        return Schema(
            dict(kept(f"types {self.dtype_backend} {options}", files, fields))
        )

    def _estimate_row_count_impl(self) -> int | None:
        """Estimate row count from Parquet metadata."""
        try:
            path = self.path
            if self.pieces is None and (is_url(path) or is_pattern(path)):
                files = self._files()
                if not files:
                    return None
                # Sum row counts from all files
                total = 0
                for f in files:
                    total += footer(f).num_rows
                return total

            if self.pieces is not None:
                row_count = self.pieces.num_rows
            elif os.path.isdir(path):
                # Directory: ParquetFile rejects it; count via the Dataset API.
                row_count = ds.dataset(path, format="parquet").count_rows()
            else:
                row_count = footer(path).num_rows

            # Apply predicate-aware selectivity to the pushed-down filter,
            # refined by row-group statistics where available (min/max for
            # ranges, null fraction for is_null); see optimize/cardinality.py.
            if self.predicate is not None:
                from pandas.lazy.optimize.cardinality import estimate_selectivity

                sel = estimate_selectivity(self.predicate._ir, self.column_statistics)
                row_count = max(1, int(row_count * sel))

            return row_count
        except _ESTIMATE_ERRORS:
            return None

    def column_statistics(self, name: str) -> ColumnStats | None:
        """`ColumnStats` from Parquet row-group metadata, or None.

        Min/max and null counts are aggregated across all row groups (and
        files of a glob or a folder) from the footers. ``ndv`` is the width of the
        range of whole numbers where that is no more than the rows, for texts about
        the number that a row group lists, else None: equality predicates then fall
        back to the constant model.
        """
        cache = getattr(self, "_col_stats_cache", None)
        if cache is None:
            cache = self._read_column_statistics()
            object.__setattr__(self, "_col_stats_cache", cache)
        stats = cache.get(name)
        if stats is None or stats.ndv is not None or self.pieces is not None:
            return stats
        try:
            found = distinct_texts(self._files(), name)
        except _ESTIMATE_ERRORS:
            return stats
        if found is None:
            return stats
        from pandas.lazy.optimize.cardinality import distinct_of_sample

        ndv = distinct_of_sample(*found, stats.row_count or found[1])
        return replace(stats, ndv=max(1, ndv), approximate=True)

    def _read_column_statistics(self) -> dict[str, ColumnStats]:
        if self.pieces is not None:
            return _parquet_statistics(self.pieces.metadata())
        files = self._files()
        return kept(
            "statistics",
            files,
            lambda: _parquet_statistics(
                (md, range(md.num_row_groups)) for md in map(footer, files)
            ),
        )

    def __repr__(self) -> str:
        parts = [f"path={self.path!r}"]
        if self.pieces is not None:
            n = sum(len(piece.row_groups) for piece in self.pieces.files)
            parts.append(f"row_groups={n}")
        if self.columns is not None:
            parts.append(f"columns={list(self.columns)}")
        if self.predicate is not None:
            parts.append(f"predicate={self.predicate!r}")
        return f"ParquetSource({', '.join(parts)})"


@dataclass
class CSVSource(LogicalPlan):
    """
    Source node for reading CSV files lazily.

    Supports projection pushdown to minimize I/O. Predicate pushdown
    is also supported but filtering happens after reading (CSV doesn't
    have native pushdown like Parquet row group filtering).

    Parameters
    ----------
    path : str
        Path to CSV file or directory. Supports:
        - Local paths: "/path/to/data.csv"
        - Glob patterns: "/path/to/*.csv"
        - Compressed files: "/path/to/data.csv.gz"
        - URLs of files, folders and globs
    columns : tuple[str, ...] | None
        Columns to read. None means all columns.
        Set by ProjectionPruning optimization pass.
    predicate : Expr | None
        Filter predicate to apply after reading.
        Set by PredicatePushdown optimization pass.
    sep : str
        Delimiter/separator character.
    header : bool
        Whether the file has a header row.
    skip_rows : int
        Number of rows to skip at the start.
    n_rows : int | None
        Maximum number of rows to read. None means all rows.
    """

    path: str
    columns: tuple[str, ...] | None = None
    predicate: Expr | None = None
    sep: str = ","
    header: bool = True
    skip_rows: int = 0
    n_rows: int | None = None
    # Storage of the scanned columns, as read_csv's ``dtype_backend``.
    dtype_backend: str | None = None
    # The parts of the files to read; None reads all of ``path``.
    pieces: CSVPieces | None = None
    # what ``to_query`` calls it, if the caller gives it no name
    table: str | None = field(default=None, compare=False)

    # Cached schema from CSV header/inference
    _csv_schema: Schema | None = None
    # What it was made from: the types of all columns in the order of the file. None
    # if only Arrow can read the file.
    _types: dict[str, ColumnType] | None = None
    # Whether later rows have contradicted types that the query was planned with
    _again: bool = False

    def _resolve_schema_impl(self) -> Schema:

        if self._csv_schema is not None:
            schema = self._csv_schema
        else:
            # Read schema from CSV header/first rows
            schema = self._read_csv_schema()
            # Cache it for future use
            object.__setattr__(self, "_csv_schema", schema)

        # If columns are specified, filter schema
        if self.columns is not None:
            return Schema({c: schema[c] for c in self.columns if c in schema})
        return schema

    def _may_hide_missing(self) -> bool:
        # (only the first rows were read)
        return bool(_whole_numbers_and_bools(self.resolve_schema()))

    def part(self, pieces: CSVPieces) -> CSVSource:
        """This source restricted to some parts of its files, with the types
        that ``pieces`` knows if only Arrow can read them."""
        self.resolve_schema()
        if self._types is not None:
            return replace(self, pieces=pieces)
        arrow_schema = eager_csv_nulls(pieces.first, self.dtype_backend)
        schema = _eager_scan_schema(
            arrow_schema, self.dtype_backend, pieces.null_columns
        )
        return replace(self, pieces=pieces, _csv_schema=schema)

    def key(self) -> SourceKey:
        """What is read, and how, apart from the columns."""
        # (the size of Arrow's blocks)
        csv_format = CSVFormat(self.sep, self.header, self.skip_rows, 1 << 20)
        return SourceKey(self.path, csv_format, self.dtype_backend)

    def with_types(self, types: dict[str, ColumnType], again: bool = True) -> CSVSource:
        """This source with other types for some of its columns."""
        if self._types is None or not types:
            return self
        types = {**self._types, **types}
        return replace(
            self,
            _types=types,
            _csv_schema=_csv_types_schema(types, self.dtype_backend),
            _again=again,
        )

    def with_missing_found(self) -> CSVSource:
        """This source with the types that an earlier query found in later rows."""
        if self._types is None or self._again:
            return self
        known = known_types(self.key())
        new = {k: known[k] for k in known.keys() & self._types.keys()}
        if all(self._types[k] == v for k, v in new.items()):
            return self
        return self.with_types(new, again=False)

    def date_columns(self) -> frozenset[str]:
        """The columns that hold dates and are read as objects."""
        schema = self.resolve_schema()
        if self.dtype_backend is not None or self._types is None:
            return frozenset()
        return frozenset(
            name
            for name, (kind, _) in self._types.items()
            if kind == pa.date32() and _holds_objects(schema, name)
        )

    def decimal_columns(self) -> dict[str, pa.DataType]:
        """None: a number of a CSV file is a float."""
        return {}

    def held_in_arrow(self, types: Mapping[str, pa.DataType]) -> CSVSource:
        """This source with the dates of some of its columns left in Arrow."""
        self.resolve_schema()
        assert self._csv_schema is not None
        return replace(self, _csv_schema=_held_in_arrow(self._csv_schema, types))

    def _read_csv_schema(self) -> Schema:
        """Read schema from CSV file by scanning first rows."""
        types = first_types(self.key())
        if types is not None:
            object.__setattr__(self, "_types", types)
            return _csv_types_schema(types, self.dtype_backend)
        # Handle glob patterns
        path = self.path
        # the first file the scan reads (it reads them sorted)
        path = csv_files_at(path)[0]

        # Configure CSV read options
        read_options = csv.ReadOptions(
            skip_rows=self.skip_rows,
            autogenerate_column_names=not self.header,
        )
        parse_options = csv.ParseOptions(delimiter=self.sep)

        # Read a small sample to infer schema (just read first batch)
        # Using block_size to limit how much data we read
        try:
            reader = csv.open_csv(
                arrow_input(path),
                read_options=read_options,
                parse_options=parse_options,
                convert_options=csv_convert_options(),
            )
            # Get schema from reader
            arrow_schema = reader.schema
            # (one of two columns of a name was dropped)
            _no_name_twice(arrow_schema, path, "read_csv")
            # an integer column with a missing value in the first block is
            # read as float64 (as read_csv reads it)
            try:
                first = reader.read_next_batch()
            except StopIteration:
                first = None
        except pa.ArrowInvalid as e:
            raise ValueError(f"Cannot read CSV schema from {path}: {e}") from e
        _check_text_is_utf8(arrow_schema, first)

        from pandas.lazy.csv_pieces import columns_with_nulls

        null_columns = (
            columns_with_nulls(first)
            if first is not None and self.dtype_backend is None
            else frozenset()
        )
        arrow_schema = eager_csv_nulls(arrow_schema, self.dtype_backend)
        return _eager_scan_schema(arrow_schema, self.dtype_backend, null_columns)

    def _estimate_row_count_impl(self) -> int | None:
        """
        Estimate row count from CSV file.

        CSV files don't have row count metadata like Parquet, so we estimate
        based on file size and average row length from a sample.
        """
        try:
            files = csv_files_at(self.path)
            rows = kept("csv rows", files, lambda: _csv_rows(files))
        except _ESTIMATE_ERRORS:
            return None
        if rows is None:
            return None
        if self.header:
            rows -= len(files)
        # Apply selectivity estimate if predicate is present
        if self.predicate is not None:
            rows *= 0.3
        return max(1, int(rows))

    def __repr__(self) -> str:
        parts = [f"path={self.path!r}"]
        if self.columns is not None:
            parts.append(f"columns={list(self.columns)}")
        if self.predicate is not None:
            parts.append(f"predicate={self.predicate!r}")
        if self.sep != ",":
            parts.append(f"sep={self.sep!r}")
        return f"CSVSource({', '.join(parts)})"


# Of more files than these, some tell how long a line is
_SAMPLED_FILES = 8
_SAMPLED_BYTES = 1 << 16
# A guess, where the size of the text is not known
_COMPRESSED_TO = 5


def _csv_rows(files: list[str]) -> float | None:
    """About how many lines CSV files have, by their sizes and the first lines of some
    of them."""
    step = max(len(files) / _SAMPLED_FILES, 1)
    sampled = [files[int(i * step)] for i in range(min(len(files), _SAMPLED_FILES))]
    n_bytes = lines = 0
    for file, start in zip(sampled, starts_of(sampled, _SAMPLED_BYTES), strict=True):
        if file.endswith(".gz"):
            start = zlib.decompressobj(wbits=31).decompress(start, _SAMPLED_BYTES)
        n_bytes += len(start)
        lines += start.count(b"\n")
    if not lines:
        return None
    size = sum(
        file_size(file) * (_COMPRESSED_TO if file.endswith(".gz") else 1)
        for file in files
    )
    return size * lines / n_bytes


def _may_miss_by_value(exprs: tuple[Expr, ...], plan: LogicalPlan) -> bool:
    """Whether an integer of ``exprs`` over ``plan`` may turn out to be missing."""
    schema = plan.resolve_schema()
    return any(may_miss_by_value(e._ir, schema) for e in exprs)


def is_number_cast(cast: Cast, plan: LogicalPlan) -> bool:
    """Whether ``cast`` makes 64-bit floats of a column of numbers."""
    if not isinstance(cast.arg, FieldRef) or str(cast.target_dtype) != "float64":
        return False
    return plan.resolve_schema()[cast.arg.name].is_numeric()


@dataclass
class Project(LogicalPlan):
    """Projection (column selection/computation)."""

    input: LogicalPlan
    exprs: tuple[Expr, ...]

    def _resolve_schema_impl(self) -> Schema:

        schema = self.input.resolve_schema()
        return schema.derive(self.exprs, lambda: Schema.from_exprs(self.exprs, schema))

    def _may_hide_missing(self) -> bool:
        return super()._may_hide_missing() or _may_miss_by_value(self.exprs, self.input)

    def _estimate_row_count_impl(self) -> int | None:
        # Projection doesn't change row count
        return self.input.estimate_row_count()

    def column_statistics(self, name: str) -> ColumnStats | None:
        # those of a column as it is or cast to float, and of a few ways to compute
        # one; else the distribution is not known
        for expr in self.exprs:
            try:
                out_name = extract_output_name(expr)
            except ValueError:
                continue
            if out_name != name:
                continue
            from pandas.lazy.optimize.cardinality import computed_statistics

            node = expr._ir.arg if isinstance(expr._ir, Alias) else expr._ir
            if isinstance(node, Cast) and is_number_cast(node, self.input):
                node = node.arg  # (the values are the same)
            return computed_statistics(node, self.input.column_statistics)
        return None

    def __repr__(self) -> str:

        try:
            names = [extract_output_name(e) for e in self.exprs]
        except ValueError:
            names = [repr(e) for e in self.exprs]
        return f"Project({names})"


@dataclass
class Filter(LogicalPlan):
    """Row filtering by predicate."""

    input: LogicalPlan
    predicate: Expr

    def _resolve_schema_impl(self) -> Schema:
        return self.input.resolve_schema()

    def _estimate_row_count_impl(self) -> int | None:
        # Predicate-aware selectivity: equality is sized by 1/NDV, ranges by
        # min/max interpolation (from the underlying column's statistics when
        # available), AND/OR/NOT compose, with System R constants as the
        # fallback. Feeds join build-side selection downstream, so a filtered
        # side is sized by its predicate and the column's real distribution
        # rather than a flat 30%.
        input_count = self.input.estimate_row_count()
        if input_count is None:
            return None
        from pandas.lazy.optimize.cardinality import estimate_selectivity

        sel = estimate_selectivity(self.predicate._ir, self.input.column_statistics)
        return max(1, int(input_count * sel))

    def __repr__(self) -> str:
        return f"Filter({self.predicate!r})"


@dataclass
class Aggregate(LogicalPlan):
    """Aggregation with optional grouping."""

    input: LogicalPlan
    group_by: tuple[Expr, ...]  # Grouping columns (empty for global agg)
    agg_exprs: tuple[Expr, ...]  # Aggregation expressions

    def _resolve_schema_impl(self) -> Schema:
        schema = self.input.resolve_schema()
        parts = *self.group_by, None, *self.agg_exprs
        return schema.derive(parts, lambda: self._schema_over(schema))

    def _schema_over(self, input_schema: Schema) -> Schema:
        columns: dict[str, LazyDtype] = {}

        def _add(name: str, dtype: LazyDtype) -> None:
            # Group keys and aggregate outputs share one namespace. A plain
            # dict would let a duplicate silently overwrite an earlier column
            # (the logical schema then under-reports, eager emits duplicate
            # labels, and physical execution raises a cryptic Arrow duplicate-
            # field error). Reject it up front instead.
            if name in columns:
                raise ValueError(
                    f"Duplicate output column name {name!r} in aggregation; "
                    "group keys and aggregate outputs must be uniquely named "
                    "(use .alias() to rename one)."
                )
            columns[name] = dtype

        # Add group-by columns first
        for expr in self.group_by:
            name = extract_output_name(expr)
            _add(name, infer_expr_dtype(expr._ir, input_schema))

        # Add aggregation result columns (typed per group, as eager's
        # groupby.agg, when there are keys)
        with grouped_aggregates() if self.group_by else nullcontext():
            for expr in self.agg_exprs:
                name = extract_output_name(expr)
                _add(name, infer_expr_dtype(expr._ir, input_schema))

        # The aggregate output carries a fresh RangeIndex; model it so a
        # later reset_index() reports the leading column like eager pandas.
        return Schema(columns, index_fields=_fresh_range_index_fields(set(columns)))

    def _may_hide_missing(self) -> bool:
        return super()._may_hide_missing() or _may_miss_by_value(
            (*self.group_by, *self.agg_exprs), self.input
        )

    def _estimate_row_count_impl(self) -> int | None:
        # For global aggregation, result is 1 row
        if len(self.group_by) == 0:
            return 1

        input_count = self.input.estimate_row_count()
        return None if input_count is None else self.groups_among(input_count)

    def groups_among(self, input_count: int) -> int:
        """The estimated groups of so many rows of its input."""
        # one row for each combination of keys: as many as there are, if the keys
        # have nothing to do with each other and the rows fall anywhere
        places = 1.0
        for key in self.group_by:
            pair = renamed_column(key)
            st = pair and self.input.column_statistics(pair[1])
            if not st or not st.ndv:
                # not known: about the square root of the rows
                return max(1, min(input_count, int(math.sqrt(input_count) * 10)))
            places *= st.ndv
        if len(self.group_by) > 1:
            places *= -math.expm1(-input_count / places)
        return max(1, min(input_count, int(places)))

    def column_statistics(self, name: str) -> ColumnStats | None:
        """The values of a key, each about as often; None for an aggregate."""
        for key in self.group_by:
            pair = renamed_column(key)
            if pair is not None and pair[0] == name:
                stats = self.input.column_statistics(pair[1])
                rows = self.estimate_row_count()
                if stats is None or rows is None:
                    return None
                return replace(
                    stats,
                    row_count=rows,
                    ndv=stats.ndv and min(stats.ndv, rows),
                    null_count=None if stats.null_count else stats.null_count,
                    histogram=None,
                    in_ranges=False,
                )
        return None

    def __repr__(self) -> str:

        try:
            group_names = [extract_output_name(e) for e in self.group_by]
            agg_names = [extract_output_name(e) for e in self.agg_exprs]
        except ValueError:
            group_names = [repr(e) for e in self.group_by]
            agg_names = [repr(e) for e in self.agg_exprs]
        return f"Aggregate(group_by={group_names}, aggs={agg_names})"


@dataclass
class Sort(LogicalPlan):
    """Sort rows by expressions."""

    input: LogicalPlan
    by: tuple[Expr, ...]  # Sort keys
    descending: tuple[bool, ...]  # Descending flags for each key
    # Whether rows that tie may come in any order, as in SQL. Otherwise they keep
    # that of the input.
    any_ties: bool = False

    def _resolve_schema_impl(self) -> Schema:
        return self.input.resolve_schema()

    def _estimate_row_count_impl(self) -> int | None:
        # Sort doesn't change row count
        return self.input.estimate_row_count()

    def __repr__(self) -> str:

        try:
            names = [extract_output_name(e) for e in self.by]
        except ValueError:
            names = [repr(e) for e in self.by]
        dirs = ["desc" if d else "asc" for d in self.descending]
        parts = [f"{n}:{d}" for n, d in zip(names, dirs, strict=False)]
        return f"Sort({parts})"


@dataclass
class Limit(LogicalPlan):
    """Limit the number of rows."""

    input: LogicalPlan
    n: int
    offset: int = 0  # For skip/offset functionality

    def _resolve_schema_impl(self) -> Schema:
        return self.input.resolve_schema()

    def _estimate_row_count_impl(self) -> int | None:
        # Limit returns at most n rows (minus offset)
        input_count = self.input.estimate_row_count()
        if input_count is None:
            return self.n  # Best estimate is the limit itself
        return min(self.n, max(0, input_count - self.offset))

    def __repr__(self) -> str:
        if self.offset > 0:
            return f"Limit(n={self.n}, offset={self.offset})"
        return f"Limit(n={self.n})"


@dataclass
class Distinct(LogicalPlan):
    """Remove duplicate rows."""

    input: LogicalPlan
    subset: tuple[str, ...] | None = None  # Columns to consider for uniqueness

    def _resolve_schema_impl(self) -> Schema:
        return self.input.resolve_schema()

    def _estimate_row_count_impl(self) -> int | None:
        # Distinct reduces rows, use sqrt heuristic similar to Aggregate
        input_count = self.input.estimate_row_count()
        if input_count is None:
            return None
        return max(1, int(math.sqrt(input_count) * 10))

    def __repr__(self) -> str:
        if self.subset:
            return f"Distinct(subset={list(self.subset)})"
        return "Distinct()"


@dataclass
class GroupByHead(LogicalPlan):
    """Keep the first ``n`` rows of each group (group-wise head).

    Combined with a preceding ``sort`` this expresses "top-k rows per group"
    (e.g. the largest two values per key) as plain rows, without list columns
    or an explode operator.
    """

    input: LogicalPlan
    group_by: tuple[Expr, ...]
    n: int

    def _resolve_schema_impl(self) -> Schema:
        return self.input.resolve_schema()

    def _estimate_row_count_impl(self) -> int | None:
        # At most n rows per group; bounded by the input row count.
        return self.input.estimate_row_count()

    def __repr__(self) -> str:
        return f"GroupByHead(n={self.n})"


@dataclass
class TopK(LogicalPlan):
    """
    Get top K rows by sort criteria.

    This is an optimization of Sort followed by Limit that can use
    more efficient algorithms (e.g., heap-based selection) instead of
    fully sorting all data.
    """

    input: LogicalPlan
    k: int  # Number of rows to return
    by: tuple[Expr, ...]  # Sort keys
    descending: tuple[bool, ...]  # Descending flags for each key
    any_ties: bool = False  # As in Sort: any of the rows that tie may be kept

    def _resolve_schema_impl(self) -> Schema:
        return self.input.resolve_schema()

    def _estimate_row_count_impl(self) -> int | None:
        # TopK returns exactly k rows (or fewer if input is smaller)
        input_count = self.input.estimate_row_count()
        if input_count is None:
            return self.k
        return min(self.k, input_count)

    def __repr__(self) -> str:

        try:
            names = [extract_output_name(e) for e in self.by]
        except ValueError:
            names = [repr(e) for e in self.by]
        dirs = ["desc" if d else "asc" for d in self.descending]
        parts = [f"{n}:{d}" for n, d in zip(names, dirs, strict=False)]
        return f"TopK(k={self.k}, by={parts})"


JoinHow: TypeAlias = Literal["inner", "left", "right", "outer", "cross", "semi", "anti"]


def _merged_key_dtype(left: LazyDtype, right: LazyDtype) -> LazyDtype:
    """The type of a key that both sides of a join have: the left's, but in the finer
    unit if both are pandas times or durations that differ in it, as in ``pd.merge``,
    and that of the values if the sides do not have the same categories."""
    from pandas import DatetimeTZDtype

    if left.categorical != right.categorical:
        return _unify_concat_dtypes([left, right])
    if left.arrow_type is not None or right.arrow_type is not None:
        return left
    zoned = left.pandas_dtype, right.pandas_dtype
    if all(isinstance(dtype, DatetimeTZDtype) for dtype in zoned):
        units = ("s", "ms", "us", "ns")
        finer = max(zoned, key=lambda dtype: units.index(dtype.unit))
        if zoned[0].tz != zoned[1].tz or finer.unit == zoned[0].unit:
            return left
        return LazyDtype.from_pandas_dtype(finer)
    a, b = left.numpy_dtype, right.numpy_dtype
    if any(zoned) or a is None or b is None or a == b:
        return left
    if a.kind != b.kind or a.kind not in "mM":
        return left
    return replace(left, numpy_dtype=np.promote_types(a, b))


def number_type_of_both(left: LazyDtype, right: LazyDtype) -> DtypeObj | None:
    """The type that holds the values of two columns of numbers or booleans that differ
    in type; None if they do not, or are of something else. It holds missing values as
    Arrow's or the masked types do if either column does, or as the left's floats do."""
    types = left.to_pandas_dtype(), right.to_pandas_dtype()
    numbers = [
        t if isinstance(t, np.dtype) else t.numpy_dtype
        for t in types
        if isinstance(t, (np.dtype, BaseMaskedDtype, ArrowDtype))
    ]
    if types[0] == types[1] or len(numbers) < 2:
        return None
    if any(number.kind not in "biuf" for number in numbers):
        return None
    common = np.promote_types(*numbers)
    if common == types[0]:
        if common.kind == "f" or isinstance(types[1], np.dtype):
            return common
    for side in types:  # (the left's kind if both are of one)
        if isinstance(side, ArrowDtype):
            return ArrowDtype(pa.from_numpy_dtype(common))
        if isinstance(side, BaseMaskedDtype):
            return BaseMaskedDtype.from_numpy_dtype(common)
    return common


def join_key_pairs(
    on: tuple[str, ...] | None,
    left_on: tuple[str, ...] | None,
    right_on: tuple[str, ...] | None,
) -> list[tuple[str, str]]:
    """The columns a join compares, as (left, right); none for a cross join."""
    if on is not None:
        return [(name, name) for name in on]
    return list(zip(left_on or (), right_on or (), strict=True))


def join_merged_keys(join: Join) -> tuple[str, ...]:
    """The join keys that come out as one column: every ``on`` key, and
    each ``left_on``/``right_on`` pair with one name on both sides."""
    return tuple(left for left, right in join.key_pairs() if left == right)


def _add_joined(columns: dict[str, LazyDtype], name: str, dtype: LazyDtype) -> None:
    """Add a column of a join's result. As in pandas it is an error if it has the
    name of another one, which would be lost."""
    if name in columns:
        raise MergeError(
            f"Passing 'suffixes' which cause duplicate columns "
            f"{{'{name}'}} is not allowed."
        )
    columns[name] = dtype


@dataclass
class Join(LogicalPlan):
    """Join two DataFrames."""

    left: LogicalPlan
    right: LogicalPlan
    on: tuple[str, ...] | None = None  # Columns to join on (same name in both)
    left_on: tuple[str, ...] | None = None  # Left join columns
    right_on: tuple[str, ...] | None = None  # Right join columns
    how: JoinHow = "inner"
    suffix: tuple[str, str] = ("_x", "_y")  # Suffixes for overlapping columns
    # The rows of the result may come in any order, as they may in SQL
    any_order: bool = False
    # Rows of a semi join without a match are dropped again above, so it may keep them
    # all where few have none
    may_keep_more: bool = False

    def key_pairs(self) -> list[tuple[str, str]]:
        return join_key_pairs(self.on, self.left_on, self.right_on)

    def _resolve_schema_impl(self) -> Schema:
        left, right = self.left.resolve_schema(), self.right.resolve_schema()
        parts = right, self.on, self.left_on, self.right_on, self.how, self.suffix
        return left.derive(parts, lambda: self._schema_over(left, right))

    def _schema_over(self, left_schema: Schema, right_schema: Schema) -> Schema:

        if self.how in ("semi", "anti"):
            # only the left rows that (do not) match, with their columns
            return Schema(
                dict(left_schema.fields),
                index_fields=_fresh_range_index_fields(set(left_schema.names)),
            )
        left_names = left_schema.names
        right_names = right_schema.names
        left_set = set(left_names)
        right_set = set(right_names)
        columns: dict[str, LazyDtype] = {}

        # An ``on`` key collapses to a single output column, and so does a
        # ``left_on``/``right_on`` pair with the same name on both sides
        # (pandas.merge). Other ``left_on``/``right_on`` keys are both kept
        # and suffixed like any other overlap.
        merged_keys = set(join_merged_keys(self))

        # pandas suffixes every column present on both sides except the
        # collapsed ``on`` keys. Deriving the overlap from the real column
        # sets (not from left_on alone) fixes the asymmetric
        # left_on/right_on case where a right data column shares a name with
        # a left key.
        overlap = (left_set & right_set) - merged_keys

        # An outer-family join fills the non-preserved side with NaN/NA for
        # unmatched rows, so those columns become nullable. Keeping this
        # truthful stops the optimizer from rewriting ``right_col -
        # right_col -> 0`` on a left join and dropping the introduced nulls.
        left_becomes_nullable = self.how in ("right", "outer")
        right_becomes_nullable = self.how in ("left", "outer")

        # Add all left columns
        for name in left_names:
            dtype = left_schema[name]
            if name in merged_keys:
                # a collapsed key holds the key of whichever side has the
                # row: no join leaves it missing
                other = right_schema[name]
                if self.how == "right" and number_type_of_both(dtype, other):
                    dtype = other  # (every value is one of the right side)
                else:
                    dtype = _merged_key_dtype(dtype, other)
            elif left_becomes_nullable:
                dtype = dtype.after_introducing_nulls()
            _add_joined(
                columns, name + self.suffix[0] if name in overlap else name, dtype
            )

        # Add right columns (the collapsed ``on`` keys already came from left)
        for name in right_names:
            if name in merged_keys:
                continue
            dtype = right_schema[name]
            if right_becomes_nullable:
                dtype = dtype.after_introducing_nulls()
            _add_joined(
                columns, name + self.suffix[1] if name in overlap else name, dtype
            )

        # A join produces a fresh RangeIndex; model it so a later
        # reset_index() reports the leading column like eager pandas.
        return Schema(columns, index_fields=_fresh_range_index_fields(set(columns)))

    def _estimate_row_count_impl(self) -> int | None:
        """
        Estimate join cardinality based on join type.

        These are rough estimates for optimization purposes:
        - Inner: min(left, right) * selectivity factor
        - Left/Right: preserves one side, may expand for many-to-many
        - Outer: max(left, right) * expansion factor
        - Cross: left * right
        - Semi/Anti: subset of left
        """
        left_count = self.left.estimate_row_count()
        right_count = self.right.estimate_row_count()

        if left_count is None and right_count is None:
            return None

        # Use available estimates, default to 10000 for unknown
        left_count = left_count or 10000
        right_count = right_count or 10000

        if self.how == "cross":
            # Cross join: Cartesian product
            return left_count * right_count

        if self.how == "inner":
            # Inner join: typically reduces result size
            # Heuristic: selectivity based on smaller table
            return min(left_count, right_count)

        if self.how == "left":
            # Left join: at least left_count rows
            # May have more if one-to-many relationship
            return left_count

        if self.how == "right":
            # Right join: at least right_count rows
            return right_count

        if self.how == "outer":
            # Full outer: at most sum of both sides (no matches)
            # More typically: max of both sides
            return max(left_count, right_count)

        if self.how == "semi":
            # Semi join: at most left_count rows
            # Typically filters down to matched rows
            return min(left_count, right_count)

        if self.how == "anti":
            # Anti join: at most left_count rows (unmatched)
            # Heuristic: assume most left rows don't match
            return max(1, int(left_count * 0.7))

        # Default: use left count
        return left_count

    def column_statistics(self, name: str) -> ColumnStats | None:
        """Those of the column in the input it comes from. (A join leaves some of the
        values or repeats them.)"""
        if self.how in ("semi", "anti"):
            return self.left.column_statistics(name)
        from pandas.lazy.optimize.utils import build_join_column_mapping

        origin = build_join_column_mapping(self)
        if name in origin.left_columns:
            stats = self.left.column_statistics(origin.left_columns[name])
            filled = self.how in ("right", "outer")
        elif name in origin.right_columns:
            stats = self.right.column_statistics(origin.right_columns[name])
            filled = self.how in ("left", "outer")
        else:
            return None
        if stats is not None and filled:
            # (rows without a match have a missing value)
            stats = replace(stats, null_count=None)
        return stats

    def __repr__(self) -> str:
        if self.on:
            return f"Join(on={list(self.on)}, how={self.how!r})"
        elif self.left_on and self.right_on:
            left = list(self.left_on)
            right = list(self.right_on)
            return f"Join(left_on={left}, right_on={right}, how={self.how!r})"
        return f"Join(how={self.how!r})"


@dataclass
class AsofJoin(LogicalPlan):
    """Join each left row to the nearest right row by an ordered key
    (see ``AsofSpec``). One output row per left row, in the left order."""

    left: LogicalPlan
    right: LogicalPlan
    spec: AsofSpec

    def _resolve_schema_impl(self) -> Schema:

        spec = self.spec
        left_schema = self.left.resolve_schema()
        right_schema = self.right.resolve_schema()
        merged = spec.merged_right_columns()
        overlap = (set(left_schema.names) & set(right_schema.names)) - merged
        columns: dict[str, LazyDtype] = {}

        for name in left_schema.names:
            _add_joined(
                columns,
                name + spec.suffix[0] if name in overlap else name,
                left_schema[name],
            )
        for name in right_schema.names:
            if name in merged:
                continue
            # a left row without a match has no right values
            dtype = right_schema[name].after_introducing_nulls()
            _add_joined(
                columns, name + spec.suffix[1] if name in overlap else name, dtype
            )
        return Schema(columns, index_fields=_fresh_range_index_fields(set(columns)))

    def _estimate_row_count_impl(self) -> int | None:
        return self.left.estimate_row_count()

    def __repr__(self) -> str:
        spec = self.spec
        by = f", by={list(spec.left_by)}" if spec.left_by else ""
        return (
            f"AsofJoin({spec.left_on} ~ {spec.right_on}{by}, strategy={spec.strategy})"
        )


@dataclass
class TimeRolling(LogicalPlan):
    """Statistics over a time window of each row (see
    ``TimeRollingSpec``). One output row per input row, in the input order:
    the ``by`` columns, the time column, the statistics."""

    input: LogicalPlan
    spec: TimeRollingSpec

    def _resolve_schema_impl(self) -> Schema:
        spec = self.spec
        schema = self.input.resolve_schema()
        columns = {name: schema[name] for name in (*spec.by, spec.index_column)}
        for name, column, _ in spec.aggregates:
            columns[name] = float_in_storage(schema[column])
        return Schema(columns, index_fields=_fresh_range_index_fields(set(columns)))

    def _estimate_row_count_impl(self) -> int | None:
        return self.input.estimate_row_count()

    def __repr__(self) -> str:
        spec = self.spec
        by = f", by={list(spec.by)}" if spec.by else ""
        return f"TimeRolling({spec.index_column}, {spec.length}{by})"


@dataclass
class AllBins(LogicalPlan):
    """Each bin between the first and the last one of each row of ``input``.

    ``input`` has the bins in its columns ``first`` and ``last``. Those become one,
    ``time``, and the row is there once for each of its values. ``step`` says how far
    apart they are: a number and a unit, such as ``(15, "MINUTE")``. A row without
    bins has none. ``lowering`` has the rows of it.
    """

    input: LogicalPlan
    first: str
    last: str
    time: str
    step: tuple[int, str]

    def _resolve_schema_impl(self) -> Schema:
        schema = self.input.resolve_schema()
        ends = (self.first, self.last)
        columns = {name: schema[name] for name in schema.names if name not in ends}
        return Schema({**columns, self.time: schema[self.first]})

    def _estimate_row_count_impl(self) -> int | None:
        return None

    def __repr__(self) -> str:
        number, unit = self.step
        return f"AllBins({self.first} to {self.last} by {number} {unit})"


@dataclass
class SetIndex(LogicalPlan):
    """
    Set column(s) as the DataFrame index.

    This operation always sets the specified column(s) as the index when
    executed. The ``preserve_index`` parameter in ``.collect()`` controls
    whether the *source DataFrame's original index* is preserved through
    other operations (like Filter, Join, etc.), not whether SetIndex takes
    effect.

    Parameters
    ----------
    input : LogicalPlan
        Input plan node.
    keys : tuple[str, ...]
        Column name(s) to use as index.
    drop : bool, default True
        If True, delete columns to be used as the new index.
    """

    input: LogicalPlan
    keys: tuple[str, ...]
    drop: bool = True

    def _resolve_schema_impl(self) -> Schema:

        input_schema = self.input.resolve_schema()

        # Reject unknown keys instead of silently ignoring them: eager
        # execution raises KeyError, so a filtering comprehension here would
        # make physical execution return the frame unchanged and diverge.
        missing = [k for k in self.keys if k not in input_schema.fields]
        if missing:
            raise KeyError(f"None of {missing} are in the columns")

        # The key columns become the (new) index, replacing any prior index.
        index_fields = {k: input_schema.fields[k] for k in self.keys}
        if self.drop:
            # Key columns move out of the visible columns into the index.
            new_fields = {
                k: v for k, v in input_schema.fields.items() if k not in self.keys
            }
            return Schema(new_fields, index_fields=index_fields)
        # drop=False: keys stay as columns AND become the index.
        return Schema(dict(input_schema.fields), index_fields=index_fields)

    def _estimate_row_count_impl(self) -> int | None:
        # SetIndex doesn't change row count
        return self.input.estimate_row_count()

    def __repr__(self) -> str:
        return f"SetIndex(keys={list(self.keys)}, drop={self.drop})"


@dataclass
class ResetIndex(LogicalPlan):
    """
    Reset the index to default RangeIndex.

    This operation always resets the index when executed. The ``preserve_index``
    parameter in ``.collect()`` controls whether the *source DataFrame's original
    index* is preserved through other operations, not whether ResetIndex takes
    effect.

    Parameters
    ----------
    input : LogicalPlan
        Input plan node.
    drop : bool, default False
        If False, insert index into DataFrame columns.
        If True, discard the index entirely.
    """

    input: LogicalPlan
    drop: bool = False

    def _resolve_schema_impl(self) -> Schema:

        input_schema = self.input.resolve_schema()

        if self.drop:
            # Index is discarded; visible columns unchanged, no index remains.
            return Schema(dict(input_schema.fields))

        # drop=False: materialize the index as leading columns, then clear it.
        # An index name that collides with an existing data column cannot be
        # inserted; pandas raises here, and silently coalescing them (the old
        # setdefault) let physical execution overwrite the index array with the
        # data column and lose the index values. Match pandas.
        new_fields: dict[str, LazyDtype] = {}
        for name, dtype in input_schema.index_fields.items():
            if name in input_schema.fields:
                raise ValueError(f"cannot insert {name}, already exists")
            new_fields[name] = dtype
        new_fields.update(input_schema.fields)
        return Schema(new_fields)

    def _estimate_row_count_impl(self) -> int | None:
        # ResetIndex doesn't change row count
        return self.input.estimate_row_count()

    def __repr__(self) -> str:
        return f"ResetIndex(drop={self.drop})"


@dataclass
class Concat(LogicalPlan):
    """
    Concatenate multiple DataFrames vertically (union all).

    All inputs must have compatible schemas (same column names and types).
    This is a lazy operation - the concatenation happens at execution time.

    Parameters
    ----------
    inputs : tuple[LogicalPlan, ...]
        Tuple of plan nodes to concatenate.

    Examples
    --------
    >>> from pandas.lazy import concat, scan
    >>> lf1 = scan("data/part1.parquet")
    >>> lf2 = scan("data/part2.parquet")
    >>> combined = concat([lf1, lf2])
    >>> result = combined.filter(col("value") > 100).collect()
    """

    inputs: tuple[LogicalPlan, ...]

    def __post_init__(self) -> None:
        if len(self.inputs) == 0:
            raise ValueError("Concat requires at least one input")
        # Validate that all inputs have compatible schemas (same column
        # names). Without this check, eager and physical execution produce
        # different (and both wrong) results for mismatched inputs.
        first_names = self.inputs[0].resolve_schema().fields.keys()
        for i, inp in enumerate(self.inputs[1:], start=1):
            names = inp.resolve_schema().fields.keys()
            if names != first_names:
                missing = sorted(first_names - names)
                extra = sorted(names - first_names)
                parts = []
                if missing:
                    parts.append(f"missing {missing}")
                if extra:
                    parts.append(f"unexpected {extra}")
                raise ValueError(
                    f"concat input {i} has incompatible columns "
                    f"({', '.join(parts)}); all inputs must have the same "
                    f"column names as input 0: {sorted(first_names)}"
                )

    def _resolve_schema_impl(self) -> Schema:
        # Union the per-column dtypes across all inputs rather than trusting
        # input 0. Concatenating an int64 column with a float64 column yields a
        # float column that can hold NaN; reporting input 0's non-nullable int
        # would let the optimizer rewrite ``x - x -> 0`` and lose those NaNs.
        base, *others = (inp.resolve_schema() for inp in self.inputs)
        return base.derive(tuple(others), lambda: self._schema_over([base, *others]))

    @staticmethod
    def _schema_over(schemas: list[Schema]) -> Schema:
        base = schemas[0]
        fields: dict[str, LazyDtype] = {}
        for name in base.names:
            fields[name] = _unify_concat_dtypes([s[name] for s in schemas])
        # All inputs share column names (validated in __post_init__); the row
        # index metadata follows input 0, matching physical execution.
        return Schema(fields, index_fields=dict(base.index_fields))

    def _estimate_row_count_impl(self) -> int | None:
        total = 0
        for inp in self.inputs:
            count = inp.estimate_row_count()
            if count is None:
                return None
            total += count
        return total

    def column_statistics(self, name: str) -> ColumnStats | None:
        """The range of all inputs, and the most distinct values that one has: often
        they are keys of the same table."""
        from pandas.lazy.optimize.cardinality import ColumnStats

        parts = [inp.column_statistics(name) for inp in self.inputs]
        found = [part for part in parts if part is not None]
        if len(found) < len(parts):
            return None

        def total(values: list[int | None]) -> int | None:
            known = [value for value in values if value is not None]
            return sum(known) if len(known) == len(values) else None

        distinct = [part.ndv for part in found if part.ndv is not None]
        lows = [part.min_val for part in found if part.min_val is not None]
        highs = [part.max_val for part in found if part.max_val is not None]
        return ColumnStats(
            row_count=total([part.row_count for part in found]),
            ndv=max(distinct) if len(distinct) == len(found) else None,
            min_val=min(lows) if len(lows) == len(found) else None,
            max_val=max(highs) if len(highs) == len(found) else None,
            null_count=total([part.null_count for part in found]),
            approximate=True,
        )

    def __repr__(self) -> str:
        return f"Concat(inputs={len(self.inputs)})"


def _with[PlanT: LogicalPlan](node: PlanT, values: dict[str, Any]) -> PlanT:
    """
    ``dataclasses.replace``, which took a tenth of the planning: every pass makes
    most nodes again.
    """
    new = object.__new__(type(node))
    # (only the fields: the rest was found out about the old node)
    for name in type(node).__dataclass_fields__:  # type: ignore[attr-defined]
        setattr(new, name, values[name] if name in values else getattr(node, name))
    if isinstance(new, Concat):
        new.__post_init__()
    return new


def with_fields[PlanT: LogicalPlan](node: PlanT, **values: object) -> PlanT:
    """``node`` with other ``values`` of its fields; ``node`` itself if it has them."""
    changed = {k: value for k, value in values.items() if getattr(node, k) is not value}
    return _with(node, changed) if changed else node


def with_inputs[PlanT: LogicalPlan](
    node: PlanT, visit: Callable[[LogicalPlan], LogicalPlan]
) -> PlanT:
    """``node`` over the result of ``visit`` for each of its inputs; ``node`` itself
    when none changed."""
    changed: dict[str, Any] = {}
    # (most nodes: planning passes them by the thousand)
    if (name := node._only_input) is not None:
        old = getattr(node, name)
        new = visit(old)
        return node if new is old else _with(node, {name: new})
    for name in node._inputs:
        value = getattr(node, name)
        if not isinstance(value, tuple):
            if (new := visit(value)) is not value:
                changed[name] = new
            continue
        items = tuple(map(visit, value))
        if any(a is not b for a, b in zip(items, value, strict=True)):
            changed[name] = items
    return _with(node, changed) if changed else node
