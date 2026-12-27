"""
Format conversion utilities for lazy pandas backend execution.

This module provides utilities for:
- Detecting array formats (Arrow vs NumPy)
- Converting between formats
- Extracting arrays from pandas objects
- Verifying chunk alignment (debug mode)
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import (
    dataclass,
    field,
)
import datetime
import decimal
import json
import sys
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    TypeGuard,
    cast,
)
import warnings

import numpy as np
import pyarrow as pa
from pyarrow import csv
import pyarrow.compute as pc

from pandas._libs.missing import NA
from pandas._libs.tslibs import NaT
from pandas.errors import PerformanceWarning

from pandas.core.dtypes.generic import ABCSeries
from pandas.core.dtypes.missing import isna

from pandas.lazy.backends.types import (
    INDEX_COL_NAME,
    index_col_name,
    is_index_col,
)
from pandas.lazy.threads import thread_count
from pandas.lazy.types import arrow_zone_type

if TYPE_CHECKING:
    from collections.abc import (
        Hashable,
        Iterable,
        Iterator,
        Mapping,
    )

    from pandas._typing import DtypeObj

    import pandas as pd
    from pandas import CategoricalDtype
    from pandas.api.extensions import (
        ExtensionArray,
        ExtensionDtype,
    )
    from pandas.core.arrays import DatetimeArray
    from pandas.lazy.backends.types import (
        ArrayDict,
        ArrayLike,
        PyArrowArray,
    )
    from pandas.lazy.types import (
        LazyDtype,
        Schema,
    )


# =============================================================================
# Conversion Ledger
# =============================================================================
#
# Storage decides: a column runs on the kernels of the format it is stored in
# (NumPy or Arrow) for its whole life inside the engine. The engine never
# routes *data* to the other format. Two kinds of crossing remain, and both
# go through this module so they can be audited:
#
# - ``data``: a column's values change format. Allowed only at the source
#   boundary (a file scan producing the dtypes eager pandas would) and
#   counted everywhere else as a defect.
# - ``source``: a file scan turns Arrow batches into the dtypes eager pandas
#   gives them (``read_parquet``/``read_csv``). The one place a column's
#   format is chosen; allowed, and recorded so it can be measured.
# - ``spill``: a NumPy column written to a spill file and restored to NumPy
#   on reload (a serialization boundary; storage is unchanged).
# - ``output``: at collect, a column computed in one format is returned in
#   the dtype eager pandas gives it (e.g. an Arrow ``str`` comparison is a
#   NumPy ``bool`` in eager pandas). Recorded so it can be measured.
# - ``selection``: a derived selection vector (boolean mask or take indices)
#   is reformatted so it can be applied to a column of the other format. A
#   mixed frame (an Arrow ``str`` key next to NumPy floats) needs this; it
#   never changes any column's storage.

ConversionKind = Literal["data", "selection", "output", "source", "spill"]


@dataclass(frozen=True)
class ConversionEvent:
    kind: ConversionKind
    direction: Literal["numpy->arrow", "arrow->numpy"]
    length: int
    site: str


# Why an operation was handed to eager pandas:
#
# - ``coercion``: its inputs are in different storage (NumPy and Arrow). The
#   engine has no mixed-storage kernels by design; resolving such an
#   operation needs a deterministic coercion rule (which format, which
#   dtype), the job of a unified type system. Until then pandas' own
#   semantics decide. These are *required* resolutions, not gaps.
# - ``coverage``: every input shares one storage but that storage has no
#   kernel for the operation. A kernel gap to close.
#
# Converting a column to reach a faster kernel of the other format is never
# allowed: that is a ``data`` conversion, which the test suite fails on.
FallbackKind = Literal["coercion", "coverage"]


@dataclass(frozen=True)
class FallbackEvent:
    op: str
    reason: str
    kind: FallbackKind


@dataclass(eq=False)  # identity: nested ledgers must not compare equal
class ConversionLedger:
    """Conversions recorded while a :func:`conversion_ledger` is active."""

    raise_on_data: bool = False
    raise_on_fallback: bool = False
    events: list[ConversionEvent] = field(default_factory=list)
    # every expression/operator handed to eager pandas
    fallback_events: list[FallbackEvent] = field(default_factory=list)

    @property
    def fallbacks(self) -> list[tuple[str, str]]:
        """(operation, reason) of every eager fallback."""
        return [(e.op, e.reason) for e in self.fallback_events]

    @property
    def coercions(self) -> list[FallbackEvent]:
        """Fallbacks forced by mixed NumPy/Arrow inputs."""
        return [e for e in self.fallback_events if e.kind == "coercion"]

    @property
    def coverage_gaps(self) -> list[FallbackEvent]:
        """Fallbacks for a missing kernel in the inputs' own storage."""
        return [e for e in self.fallback_events if e.kind == "coverage"]

    @property
    def data(self) -> list[ConversionEvent]:
        return [e for e in self.events if e.kind == "data"]

    @property
    def output(self) -> list[ConversionEvent]:
        return [e for e in self.events if e.kind == "output"]

    @property
    def selection(self) -> list[ConversionEvent]:
        return [e for e in self.events if e.kind == "selection"]


# Ledgers open around the running query, innermost last. A context variable:
# each thread (and each asyncio task) that collects has its own, and the
# engine's pools run their tasks in a copy of the submitting context
# (pandas.lazy.threads.LazyPool), so a worker reports to the ledgers of the
# query it works for and to no other.
_LEDGERS: ContextVar[tuple[ConversionLedger, ...]] = ContextVar(
    "pandas_lazy_ledgers", default=()
)


class DataConversionError(AssertionError):
    """A column's values crossed NumPy <-> Arrow under a strict ledger."""


class StrictModeError(RuntimeError):
    """``collect(strict=True)`` needed an eager fallback or a data conversion."""


@contextmanager
def conversion_ledger(
    *, raise_on_data: bool = False, raise_on_fallback: bool = False
) -> Iterator[ConversionLedger]:
    """
    Record every NumPy <-> Arrow crossing the engine makes.

    Parameters
    ----------
    raise_on_data : bool, default False
        Raise :class:`DataConversionError` at the first data conversion
        instead of only recording it.
    raise_on_fallback : bool, default False
        Raise :class:`StrictModeError` at the first operation handed to eager
        pandas instead of warning.
    """
    ledger = ConversionLedger(
        raise_on_data=raise_on_data, raise_on_fallback=raise_on_fallback
    )
    token = _LEDGERS.set((*_LEDGERS.get(), ledger))
    try:
        yield ledger
    finally:
        _LEDGERS.reset(token)


def record_conversion(
    kind: ConversionKind,
    direction: Literal["numpy->arrow", "arrow->numpy"],
    length: int,
) -> None:
    ledgers = _LEDGERS.get()
    if not ledgers:
        return
    # Caller of the public helper (skip record_conversion and the helper itself).
    frame = sys._getframe(2)
    site = f"{frame.f_code.co_filename}:{frame.f_lineno}"
    event = ConversionEvent(kind, direction, length, site)
    for ledger in ledgers:
        ledger.events.append(event)
        if kind == "data" and ledger.raise_on_data:
            raise DataConversionError(f"{direction} data conversion at {site}")


class LazyFallbackWarning(PerformanceWarning):
    """
    An operation had no kernel for its inputs' storage and ran in eager pandas.

    Storage decides which kernels run; the engine never converts a column to
    reach a kernel of the other format. When the inputs' own format has no
    kernel, or an operation mixes NumPy and Arrow inputs, eager pandas
    evaluates it instead (pandas' semantics then decide the result format).
    """


def active_ledgers() -> tuple[ConversionLedger, ...]:
    """The ledgers open around the running query, innermost last."""
    return _LEDGERS.get()


def fallback_warnings() -> bool:
    """Whether a hand-off to eager pandas warns
    (``compute.lazy.fallback_warnings``; off by default)."""
    from pandas._config import get_option

    return bool(get_option("compute.lazy.fallback_warnings"))


def record_fallback(op: str, reason: str, kind: FallbackKind = "coverage") -> None:
    """Record an operation handed to eager pandas in the open ledgers;
    raise under ``strict``, warn when ``compute.lazy.fallback_warnings`` is
    on.

    ``kind`` is ``"coercion"`` when the inputs' storage differs (see
    ``FallbackKind``), ``"coverage"`` when their one storage lacks a kernel.
    """
    event = FallbackEvent(op, reason, kind)
    ledgers = _LEDGERS.get()
    for ledger in ledgers:
        ledger.fallback_events.append(event)
    message = f"lazy: {op!r} evaluated by eager pandas ({reason})"
    if any(ledger.raise_on_fallback for ledger in ledgers):
        raise StrictModeError(message)
    if not fallback_warnings():
        return
    warnings.warn(
        message,
        LazyFallbackWarning,
        stacklevel=3,
    )


def _arrow_common_type(types: list[pa.DataType]) -> pa.DataType | None:
    """The Arrow type ``pd.concat`` gives parts of these types, or None when
    eager pandas would not keep the result in Arrow (e.g. int + string is
    object)."""
    from pandas.core.dtypes.cast import find_common_type

    import pandas as pd

    if all(pa.types.is_string(t) or pa.types.is_large_string(t) for t in types):
        return pa.large_string()
    try:
        common = find_common_type([pd.ArrowDtype(t) for t in types])
    except (TypeError, ValueError, NotImplementedError):
        return None
    return common.pyarrow_dtype if isinstance(common, pd.ArrowDtype) else None


# Bytes from which NumPy parts are joined on several threads: most of the
# time goes to the output's fresh pages (900 MB of them: 0.35 s on one core)
_PARALLEL_JOIN_MIN_BYTES = 1 << 24


def _copied(values: Any) -> Any:
    """``values.copy()``, a large NumPy array on several threads."""
    if type(values) is not np.ndarray or values.nbytes < _PARALLEL_JOIN_MIN_BYTES:
        return values.copy()
    return _numpy_joined(np.array_split(values, max(thread_count(), 1)))


def _alone_in_memory(columns: Mapping[str, object]) -> set[str]:
    """The NumPy columns that can be handed out as they are: writable, with no other
    column in their memory, and at least half of the memory that they keep."""
    from pandas.core.arrays.arrow import ArrowExtensionArray

    found: list[tuple[int, int, str]] = []
    fit = set()
    for name, values in columns.items():
        if isinstance(values, np.ndarray):
            low, high = np.lib.array_utils.byte_bounds(values)
            found.append((low, high, name))
            owner = values
            while isinstance(owner.base, np.ndarray):
                owner = owner.base
            held = owner.nbytes
            if owner.base is not None:
                held = getattr(owner.base, "nbytes", getattr(owner.base, "size", 0))
            if values.flags.writeable and held <= 2 * values.nbytes:
                fit.add(name)
        elif isinstance(values, ArrowExtensionArray):
            found.extend(
                (buffer.address, buffer.address + buffer.size, name)
                for chunk in values._pa_array.chunks
                for buffer in chunk.buffers()
                if buffer is not None
            )
        else:
            return set()  # (memory that is not known here)
    found.sort()
    end, last = -1, ""
    for low, high, name in found:
        if low < end and name != last:
            fit -= {name, last}
        if high > end:
            end, last = high, name
    return fit


def _memory_of(values: object) -> list[tuple[int, int]] | None:
    """The memory that writing to ``values`` changes, as (first, end) addresses; None
    if it is not known or read-only. (Writing to an Arrow array makes a new one.)"""
    from pandas.core.arrays import BaseMaskedArray
    from pandas.core.arrays._mixins import NDArrayBackedExtensionArray
    from pandas.core.arrays.arrow import ArrowExtensionArray

    if isinstance(values, ABCSeries):
        values = values.array
    if isinstance(values, ArrowExtensionArray):
        return []
    if isinstance(values, NDArrayBackedExtensionArray):
        parts = [values._ndarray]
    elif isinstance(values, BaseMaskedArray):
        parts = [values._data, values._mask]
    elif isinstance(values, np.ndarray):
        parts = [values]
    else:
        return None
    if not all(part.flags.writeable for part in parts):
        return None
    return [np.lib.array_utils.byte_bounds(part) for part in parts if part.size]


def _in_memory_of_others(
    columns: Mapping[str, object], sources: Iterable[pd.DataFrame]
) -> set[str]:
    """The columns to copy so that each can be written to without a change to another
    one, or to ``sources``."""
    copied = set()
    found: list[tuple[int, int, str | None]] = [
        (low, high, None)
        for df in sources
        for block in df._mgr.blocks
        for low, high in _memory_of(block.values) or ()
    ]
    for name, values in columns.items():
        memory = _memory_of(values)
        if memory is None:
            copied.add(name)
        else:
            found.extend((low, high, name) for low, high in memory)
    found.sort(key=lambda part: part[:2])
    end = -1
    last: str | None = None
    for low, high, owner in found:
        if low < end:
            if owner is None:
                if last is not None:
                    copied.add(last)
            elif owner != last:
                copied.add(owner)
        if high > end:
            end, last = high, owner
    return copied


def _numpy_joined(parts: list[np.ndarray]) -> np.ndarray:
    """``np.concatenate``, large parts of one type on several threads."""
    from pandas.lazy.threads import (
        elementwise_pool,
        on_elementwise_thread,
    )

    dtype = parts[0].dtype
    if (
        len(parts) < 2
        or dtype.hasobject
        or any(p.dtype != dtype or p.ndim != 1 for p in parts)
        or sum(p.nbytes for p in parts) < _PARALLEL_JOIN_MIN_BYTES
        or on_elementwise_thread()
    ):
        return np.concatenate(parts)
    ends = np.cumsum([len(p) for p in parts])
    out = np.empty(int(ends[-1]), dtype=dtype)

    def copy(part: np.ndarray, end: int) -> None:
        out[end - len(part) : end] = part

    list(elementwise_pool().map(copy, parts, ends.tolist()))
    return out


def concat_parts(parts: list[ArrayLike], op: str = "concat") -> ArrayLike:
    """Concatenate one column's parts, keeping their storage.

    All-Arrow parts become one ChunkedArray (no copy when the types agree;
    differing types are cast to the common type ``pd.concat`` picks),
    all-NumPy parts ``np.concatenate``. Parts in different storage, or Arrow
    parts with no Arrow common type, are concatenated by eager pandas
    (``pd.concat``, a recorded fallback), which picks the same result dtype
    eager would.
    """
    is_arrow = [isinstance(p, (pa.Array, pa.ChunkedArray)) for p in parts]
    reason = "parts in mixed NumPy/Arrow storage"
    if all(is_arrow):
        chunks: list[pa.Array] = []
        for p in parts:
            chunks.extend(p.chunks if isinstance(p, pa.ChunkedArray) else [p])
        # the parts' own types: a part with no chunks still has one
        types = list(
            {p.type: None for p in parts if isinstance(p, (pa.Array, pa.ChunkedArray))}
        )
        if len(types) <= 1:
            return pa.chunked_array(chunks, type=types[0] if types else None)
        target = _arrow_common_type(types)
        if target is not None:
            try:
                return pa.chunked_array(
                    [c if c.type == target else c.cast(target) for c in chunks],
                    type=target,
                )
            except (pa.ArrowInvalid, pa.ArrowNotImplementedError, pa.ArrowTypeError):
                pass
        reason = "Arrow parts with no common Arrow type"
    elif not any(is_arrow):
        return _numpy_joined(cast("list[np.ndarray]", parts))
    import pandas as pd

    record_fallback(op, reason, "coverage" if all(is_arrow) else "coercion")
    combined = pd.concat(
        [series_of_array(array_to_pandas(p)) for p in parts],
        ignore_index=True,
    )
    return extract_array(combined)


def csv_convert_options() -> Any:
    """The pyarrow CSV conversion ``read_csv(engine="pyarrow")`` uses: pandas'
    default NA strings, and an empty string field is missing."""
    from pandas._libs.parsers import STR_NA_VALUES

    return csv.ConvertOptions(
        null_values=sorted(STR_NA_VALUES), strings_can_be_null=True
    )


def eager_csv_nulls(
    table: Any, dtype_backend: Any = None
) -> pa.RecordBatch | pa.Schema:
    """Cast all-null CSV columns to float64, as ``read_csv(engine="pyarrow")``
    does for the default backend. Takes and returns a schema, a table or a
    batch."""
    if dtype_backend is not None:
        return table
    schema = table if isinstance(table, pa.Schema) else table.schema
    if not any(pa.types.is_null(t) for t in schema.types):
        return table
    for i, arrow_field in enumerate(schema):
        if pa.types.is_null(arrow_field.type):
            schema = schema.set(i, arrow_field.with_type(pa.float64()))
    return schema if isinstance(table, pa.Schema) else table.cast(schema)


def eager_source_frame(table: Any, dtype_backend: str | None = None) -> pd.DataFrame:
    """
    An Arrow table/batch from a file scan, in the dtypes eager pandas reads.

    Uses the same conversion as ``read_parquet``/``read_csv``
    (``pandas.io._util.arrow_table_to_pandas``): NumPy numerics, pandas'
    Arrow-backed ``str``, and ``ArrowDtype`` throughout for
    ``dtype_backend="pyarrow"``. pandas metadata still restores stored dtypes
    (e.g. ``ArrowDtype`` columns) but not the index: every scanned column
    stays a column, since the engine tracks its own row index.
    """
    from pandas._libs import lib

    from pandas.io._util import arrow_table_to_pandas

    if isinstance(table, pa.RecordBatch):
        table = pa.Table.from_batches([table])
    metadata = table.schema.metadata or {}
    if b"pandas" in metadata:
        pandas_meta = json.loads(metadata[b"pandas"])
        if pandas_meta.get("index_columns"):
            pandas_meta["index_columns"] = []
            metadata = {**metadata, b"pandas": json.dumps(pandas_meta).encode()}
            table = table.replace_schema_metadata(metadata)
    backend: Any = lib.no_default if dtype_backend is None else dtype_backend
    frame = arrow_table_to_pandas(table, dtype_backend=backend)
    if list(frame.columns) != table.column_names and len(frame.columns) == len(
        table.column_names
    ):
        # an unnamed index (``__index_level_0__``) has a null name in the
        # pandas metadata, which would label its column NaN
        frame.columns = table.column_names
    return frame


def _one_dictionary_type(arr: pa.DictionaryArray, kind: pa.DataType) -> pa.Array:
    """``arr``, one batch of a categorical column stored as ``kind``, in the type that
    all batches of the column have. (pandas takes the smallest codes that hold a
    batch's categories, and no categories have no type.)"""
    indices, values = arr.indices, arr.dictionary
    if pa.types.is_null(values.type) and pa.types.is_dictionary(kind):
        text = pa.types.is_string(kind.value_type)
        values = pa.array([], pa.large_string() if text else kind.value_type)
    if indices.type != pa.int32():
        indices = indices.cast(pa.int32())
    return pa.DictionaryArray.from_arrays(indices, values, ordered=arr.type.ordered)


def eager_source_columns(
    table: pa.RecordBatch, dtype_backend: str | None = None
) -> ArrayDict:
    """Scanned Arrow columns as engine arrays in eager's dtypes (``source``)."""
    df = eager_source_frame(table, dtype_backend)
    out = {name: extract_array(df[name]) for name in df.columns}
    for name, arr in out.items():
        if isinstance(arr, pa.DictionaryArray):
            out[name] = _one_dictionary_type(arr, table.schema.field(name).type)
    if table.num_rows and any(isinstance(a, np.ndarray) for a in out.values()):
        # only a scan that yields NumPy columns crosses formats
        record_conversion("source", "arrow->numpy", table.num_rows)
    return out


def series_of_array(arr: np.ndarray | ExtensionArray) -> pd.Series:
    """``arr`` as a Series of its own dtype. (``pd.Series`` alone turns an object
    array of datetimes into ``datetime64``, and one of texts into ``str``.)"""
    import pandas as pd

    held = object if arr.dtype == object else None
    return pd.Series(arr, dtype=held, copy=False)


def frame_of_arrays(columns: Mapping[str, np.ndarray | ExtensionArray]) -> pd.DataFrame:
    """The columns as a DataFrame, every one with the dtype of its array."""
    import pandas as pd

    return pd.DataFrame(
        {
            name: series_of_array(arr) if arr.dtype == object else arr
            for name, arr in columns.items()
        },
        copy=False,
    )


def array_to_pandas(
    arr: ArrayLike, dtype: LazyDtype | None = None
) -> np.ndarray | ExtensionArray:
    """
    Wrap an engine array as a pandas array without changing its storage.

    NumPy stays NumPy; Arrow stays Arrow (string/large_string as pandas'
    default ``str`` dtype, everything else as ``ArrowExtensionArray``). No
    values are copied or converted.

    Dictionary arrays are the engine's form of a pandas ``Categorical``
    (``extract_array`` maps one to the other), so they wrap back as the
    ``Categorical`` eager would hold: the codes, plus the (small)
    dictionary as categories.

    With ``dtype`` (the column's declared dtype), a column the storage does
    not identify is wrapped as eager holds it: a ``large_string`` may be
    ``string`` or ``ArrowDtype`` rather than ``str``, and a masked column
    (stored in Arrow) becomes its masked array again (a copy of the values).
    """
    if (
        dtype is not None
        and dtype.pandas_dtype is not None
        and isinstance(arr, np.ndarray)
        and arr.dtype == object
    ):
        import pandas as pd

        return pd.array(arr, dtype=dtype.pandas_dtype)
    if dtype is not None and is_zoned_timestamp(arr):
        zoned = _as_zoned_times(arr, dtype)
        if zoned is not None:
            return zoned
    if dtype is not None and dtype.na_semantics != "nan":
        wrapped = _wrap_declared(arr, dtype)
        if wrapped is not None:
            return wrapped
    if isinstance(arr, np.ndarray):
        return arr
    if isinstance(arr, pa.Array):
        arr = pa.chunked_array([arr])
    if isinstance(arr, pa.ChunkedArray):
        import pandas as pd

        if pa.types.is_dictionary(arr.type):
            combined = arr.unify_dictionaries().combine_chunks()
            if isinstance(combined, pa.ChunkedArray):
                combined = combined.combine_chunks()
            codes = combined.indices.fill_null(-1).to_numpy(zero_copy_only=False)
            return pd.Categorical.from_codes(
                codes,
                categories=pd.Index(combined.dictionary.to_pandas()),
                ordered=arr.type.ordered,
            )
        if pa.types.is_string(arr.type) or pa.types.is_large_string(arr.type):
            from pandas.core.arrays.string_arrow import ArrowStringArray

            return ArrowStringArray(arr).astype(pd.StringDtype(na_value=np.nan))
        return pd.arrays.ArrowExtensionArray(arr)
    return arr


def is_zoned_timestamp(arr: ArrayLike) -> TypeGuard[pa.Array | pa.ChunkedArray]:
    """Whether ``arr`` holds Arrow timestamps with a zone."""
    return (
        isinstance(arr, (pa.Array, pa.ChunkedArray))
        and pa.types.is_timestamp(arr.type)
        and arr.type.tz is not None
    )


def _as_zoned_times(
    arr: pa.Array | pa.ChunkedArray, dtype: LazyDtype
) -> ExtensionArray | None:
    """Arrow timestamps as pandas times with a zone, if ``dtype`` is their type."""
    import pandas as pd

    if not isinstance(dtype.pandas_dtype, pd.DatetimeTZDtype):
        return None
    return dtype.pandas_dtype.__from_arrow__(arr)


def _masked_array(
    arr: pa.ChunkedArray, dtype: np.dtype | ExtensionDtype
) -> ExtensionArray | np.ndarray:
    """``arr`` as masked ``dtype``. (For integers with a missing value,
    ``ArrowExtensionArray.astype`` can round those above 2**53.)"""
    import pandas as pd

    if pa.types.is_integer(arr.type) and getattr(dtype, "kind", "") in ("i", "u"):
        return dtype.__from_arrow__(arr)  # type: ignore[union-attr]
    return pd.arrays.ArrowExtensionArray(arr).astype(dtype)


def _wrap_declared(
    arr: ArrayLike, dtype: LazyDtype
) -> ExtensionArray | np.ndarray | None:
    """``arr`` as a pandas array of ``dtype`` (``string``, masked or
    ``ArrowDtype``), or None when the storage does not fit it."""
    import pandas as pd

    if isinstance(arr, (pa.Array, pa.ChunkedArray)):
        chunked = pa.chunked_array([arr]) if isinstance(arr, pa.Array) else arr
        t = chunked.type
        if dtype.na_semantics == "arrow":
            return pd.arrays.ArrowExtensionArray(chunked)
        if dtype.is_string() and (pa.types.is_string(t) or pa.types.is_large_string(t)):
            from pandas.core.arrays.string_arrow import ArrowStringArray

            values = ArrowStringArray(chunked)
            if dtype.arrow_type is None:
                return values.astype(dtype.to_pandas_dtype())
            return values
        if (
            pa.types.is_integer(t) or pa.types.is_floating(t) or pa.types.is_boolean(t)
        ) and (dtype.is_numeric() or dtype.is_boolean()):
            return _masked_array(chunked, dtype.to_pandas_dtype())
    elif dtype.is_string() and isinstance(arr, np.ndarray) and arr.dtype == object:
        return pd.array(arr, dtype=dtype.to_pandas_dtype())
    return None


def scalar_column(
    value: Any, length: int, dtype: LazyDtype | None
) -> ExtensionArray | None:
    """A scalar repeated over ``length`` rows as a column of the planned
    masked or Arrow dtype; None when the plan has a NumPy dtype, ``str`` or
    none, or the value does not fit it.

    A whole-column aggregate keeps its column's storage: a reduction hands
    back a Python or NumPy scalar, which alone would make a NumPy column.
    """
    if dtype is None:
        return None
    import pandas as pd

    if dtype.categorical is not None:
        category = pd.Categorical([value], dtype=dtype.categorical)
        return category.take(np.zeros(length, dtype=np.intp))
    if dtype.pandas_dtype is not None or dtype.na_semantics == "nan":
        return None

    if isinstance(value, pa.Scalar):
        value = value.as_py()
    try:
        one = pd.array([value], dtype=dtype.to_pandas_dtype())
    except (TypeError, ValueError, OverflowError, pa.ArrowInvalid):
        return None
    return one.take(np.zeros(length, dtype=np.intp))


def planned_numpy_scalar(value: object, dtype: LazyDtype | None) -> object:
    """A Python number as a NumPy scalar of the planned NumPy number dtype,
    or ``value`` unchanged.

    A reduction may hand back a Python float whatever the column's width
    (``Series.min`` of float32 does with Bottleneck installed), which alone
    would broadcast as a float64 column where the plan says float32. An
    integer that the planned type cannot hold, or a float for an integer
    plan, is left as it is.
    """
    if dtype is None or dtype.arrow_type is not None or dtype.numpy_dtype is None:
        return value
    target = np.dtype(dtype.numpy_dtype)
    if target.kind in "mM" and value is NaT:
        # (no unit of its own: it would broadcast as nanoseconds)
        return np.array("NaT", dtype=target)[()]
    if isinstance(value, (bool, np.generic)) or not isinstance(value, (int, float)):
        return value
    if target.kind not in "iuf":
        return value
    if target.kind == "f":
        # rounded to the planned width, as the physical engine's kernels do
        return target.type(value)
    if isinstance(value, float) or not (
        np.iinfo(target).min <= value <= np.iinfo(target).max
    ):
        return value
    return target.type(value)


def _for_arrow(value: object, arrow_type: pa.DataType) -> object:
    """A scalar as Arrow takes it for ``arrow_type``: None for any missing value, a
    duration in the type's unit, a number for a decimal and the other way round."""
    types = pa.types
    if isna(value):
        # (NaN is a number of its own in Arrow: inf - inf)
        number = isinstance(value, float) and types.is_floating(arrow_type)
        return value if number else None
    if types.is_duration(arrow_type):
        if isinstance(value, datetime.timedelta):
            return np.timedelta64(value, arrow_type.unit)
        if isinstance(value, np.timedelta64):
            return value.astype(f"m8[{arrow_type.unit}]")
    if types.is_floating(arrow_type) and isinstance(value, decimal.Decimal):
        return float(value)
    if types.is_decimal(arrow_type) and isinstance(value, float):
        # (cut to the digits of the type, as a cast in eager)
        return pa.scalar(value).cast(arrow_type, safe=False).as_py()
    return value


def broadcast_scalar(
    value: Any, length: int, dtype: LazyDtype | None = None
) -> ArrayLike:
    """A scalar result (a whole-column aggregate) repeated over ``length``
    rows.

    The column has the planned dtype: Arrow for an Arrow plan (the output
    contract makes a masked column of it for a masked one), the declared
    NumPy dtype otherwise (an ``int8`` min, a ``float32`` sum; a kernel may
    hand back a Python scalar).
    """
    from pandas.api.extensions import ExtensionArray

    if isinstance(value, ExtensionArray):
        # already a column (a masked window result): every caller tests
        # only for NumPy / Arrow arrays, and np.full would read it through
        # float64, rounding ints past 2**53 and losing its type
        return value
    if isinstance(value, pa.Scalar):
        value = value.as_py()
    missing = np.ndim(value) == 0 and bool(isna(value))
    if (
        dtype is not None
        and dtype.arrow_type is not None
        and dtype.na_semantics != "nan"
    ):
        value = _for_arrow(value, dtype.arrow_type)
        # a whole-column aggregate keeps its column's storage (the output
        # contract turns the Arrow array into the planned dtype)
        try:
            return pa.repeat(pa.scalar(value, type=dtype.arrow_type), length)
        except (TypeError, ValueError, OverflowError, pa.ArrowInvalid):
            pass
    if (
        dtype is not None
        and dtype.arrow_type is not None
        and (
            pa.types.is_string(dtype.arrow_type)
            or pa.types.is_large_string(dtype.arrow_type)
        )
        and (value is None or isinstance(value, str))
    ):
        # text (``str`` too, Arrow underneath): a NumPy column of it would
        # be parsed back into Arrow string by string
        return pa.repeat(pa.scalar(value, type=dtype.arrow_type), length)
    if (
        dtype is not None
        and dtype.category == "string"
        and dtype.arrow_type is None
        and dtype.numpy_dtype is None
        and (missing or isinstance(value, str))
    ):
        # a text literal planned as ``str`` (Arrow underneath): a NumPy
        # column of it would be parsed back into Arrow string by string
        # (64 ms a million rows, against 1 ms)
        text = None if missing else value
        return pa.repeat(pa.scalar(text, type=pa.large_string()), length)
    if missing and dtype is not None and dtype.na_semantics == "na":
        # a masked column (Arrow in the engine): a NumPy one would hold objects
        if dtype.arrow_type is None and dtype.numpy_dtype is not None:
            return pa.nulls(length, pa.from_numpy_dtype(dtype.numpy_dtype))
    if dtype is not None and dtype.arrow_type is not None:
        # an Arrow kernel's datetime/duration scalar is a Python object;
        # eager broadcasts a Timestamp/Timedelta into a datetime64 column
        unit: Any = getattr(dtype.arrow_type, "unit", "us")
        if (
            pa.types.is_timestamp(dtype.arrow_type)
            and dtype.arrow_type.tz is None
            and isinstance(value, datetime.datetime)
        ):
            return np.full(length, np.datetime64(value, unit))
        if pa.types.is_duration(dtype.arrow_type) and isinstance(
            value, datetime.timedelta
        ):
            return np.full(length, np.timedelta64(value, unit))
    if (
        dtype is not None
        and dtype.arrow_type is None
        and dtype.na_semantics == "nan"
        and dtype.numpy_dtype is not None
        and np.dtype(dtype.numpy_dtype).kind in ("fmM" if missing else "biufmM")
    ):
        if missing:  # (of no values; integers and booleans have no such value)
            value = "NaT" if np.dtype(dtype.numpy_dtype).kind in "mM" else np.nan
        try:
            # (a Timestamp's own value: NumPy would read it in microseconds)
            value = getattr(value, "asm8", value)
            return np.full(length, value, dtype=np.dtype(dtype.numpy_dtype))
        except (TypeError, ValueError, OverflowError):
            pass
    return np.full(length, value)


def in_one_piece(chunked: pa.ChunkedArray) -> pa.Array:
    """``chunked`` as one array. ``combine_chunks`` copies even a single
    chunk (38 ms for two million URLs), so one unsliced chunk is handed
    over as it is."""
    if chunked.num_chunks == 1:
        only = chunked.chunk(0)
        if only.offset == 0:
            return only
    return chunked.combine_chunks()


def is_arrow_number(arr: object) -> TypeGuard[PyArrowArray]:
    """Whether a column is int64 or double in Arrow."""
    return isinstance(arr, (pa.Array, pa.ChunkedArray)) and (
        arr.type in (pa.int64(), pa.float64())
    )


def arrow_values(chunk: pa.Array) -> np.ndarray:
    """An Arrow number array's values in place, any number where one is missing."""
    dtype = np.dtype(chunk.type.to_pandas_dtype())
    data = chunk.buffers()[1]
    if data is None:
        return np.empty(0, dtype=dtype)
    return np.frombuffer(data, dtype, len(chunk), chunk.offset * dtype.itemsize)


def valid_bits(chunk: pa.Array) -> tuple[np.ndarray | None, int]:
    """The bits of an Arrow array's rows that are not missing (None: all rows) and
    the place of the first row's."""
    if not chunk.null_count:
        return None, 0
    return np.frombuffer(chunk.buffers()[0], np.uint8), chunk.offset


def unpacked_bits(bits: np.ndarray, start: int, n: int) -> np.ndarray:
    """``n`` of Arrow's bits from ``start`` on, a byte of 0 or 1 for each."""
    first = start >> 3
    part = bits[first : (start + n + 7) >> 3]
    return np.unpackbits(part, bitorder="little")[start - (first << 3) :][:n]


def _true_rows(mask: PyArrowArray) -> np.ndarray:
    """An Arrow boolean column as a NumPy one, False where it is missing. (Arrow
    writes one row at a time.)"""
    out = np.empty(len(mask), dtype=np.uint8)
    at = 0
    for chunk in mask.chunks if isinstance(mask, pa.ChunkedArray) else [mask]:
        n = len(chunk)
        part = out[at : at + n]
        at += n
        if chunk.null_count == n:
            part[:] = 0
            continue
        values = np.frombuffer(chunk.buffers()[1], np.uint8)
        part[:] = unpacked_bits(values, chunk.offset, n)
        valid, offset = valid_bits(chunk)
        if valid is not None:
            part &= unpacked_bits(valid, offset, n)
    return out.view(bool)


def selection_to_numpy(sel: ArrayLike) -> np.ndarray:
    """
    A selection vector (boolean mask or take indices) as a NumPy array.

    Missing values of a boolean mask, in Arrow or in an array of objects, are
    treated as False (filter semantics).
    """
    if isinstance(sel, np.ndarray):
        if sel.dtype == object and sel.ndim:
            return np.where(isna(sel), False, sel).astype(bool)
        return sel
    if isinstance(sel, (pa.Array, pa.ChunkedArray)):
        record_conversion("selection", "arrow->numpy", len(sel))
        if pa.types.is_boolean(sel.type):
            return _true_rows(sel)
        return sel.to_numpy(zero_copy_only=False)
    return np.asarray(sel)


def selection_mask(value: object, n_rows: int) -> np.ndarray:
    """
    A filter predicate's value as a selection vector over ``n_rows`` rows.

    A predicate that reads no column (``lit(1) > 5``, often left behind
    when the optimizer substitutes a constant column into a filter)
    evaluates to one scalar: it keeps every row or none, and a missing
    value keeps none.
    """
    if isinstance(value, (np.ndarray, pa.Array, pa.ChunkedArray)):
        out = selection_to_numpy(value)
        if out.ndim:
            return out
        value = out.item()
    elif isinstance(value, pa.Scalar):
        value = value.as_py()
    keep = value is not None and value is not NA and bool(value)
    if isinstance(value, float) and value != value:
        keep = False
    return np.full(n_rows, keep, dtype=bool)


def selection_to_arrow(sel: ArrayLike) -> pa.Array:
    """A selection vector (boolean mask or take indices) as an Arrow array."""
    if isinstance(sel, pa.ChunkedArray):
        return sel.combine_chunks() if sel.num_chunks != 1 else sel.chunk(0)
    if isinstance(sel, pa.Array):
        return sel
    sel = np.asarray(sel)
    record_conversion("selection", "numpy->arrow", len(sel))
    return pa.array(sel)


# =============================================================================
# Format Detection
# =============================================================================


def is_arrow_backed(arr: ArrayLike) -> bool:
    """
    Check if array is Arrow-backed (Array, ChunkedArray, or ArrowExtensionArray).

    Parameters
    ----------
    arr : ArrayLike
        The array to check.

    Returns
    -------
    bool
        True if Arrow-backed.
    """
    # Direct PyArrow types
    if isinstance(arr, (pa.Array, pa.ChunkedArray)):
        return True
    # Pandas ArrowExtensionArray (ArrowStringArray, ArrowDtype-backed, etc.)
    # These wrap PyArrow ChunkedArrays internally via _pa_array attribute
    if hasattr(arr, "_pa_array") and isinstance(
        getattr(arr, "_pa_array", None), pa.ChunkedArray
    ):
        return True
    return False


def is_numpy_backed(arr: ArrayLike) -> bool:
    """
    Check if array is NumPy-backed.

    Parameters
    ----------
    arr : ArrayLike
        The array to check.

    Returns
    -------
    bool
        True if NumPy-backed.
    """
    return isinstance(arr, np.ndarray)


def get_array_backend(arr: ArrayLike) -> Literal["arrow", "numpy"]:
    """
    Get the backend type of an array.

    Parameters
    ----------
    arr : ArrayLike
        The array to check.

    Returns
    -------
    {"arrow", "numpy"}
        The backend type.

    Raises
    ------
    TypeError
        If array type is not recognized.
    """
    if is_arrow_backed(arr):
        return "arrow"
    if is_numpy_backed(arr):
        return "numpy"
    raise TypeError(f"Unknown array type: {type(arr)}")


# =============================================================================
# Array Extraction
# =============================================================================


def needs_room_for_missing(actual: DtypeObj, dtype: LazyDtype) -> bool:
    """Whether a column on the side of a join that can come up empty is
    not in its planned type yet (``LazyDtype.after_introducing_nulls``).

    The join kernels and ``pandas.merge`` leave a NumPy integer or bool
    column as it is when every row found a match and widen it when one did
    not. The plan cannot know which, so the column is always the widened
    one: float64 for integers, masked ``boolean`` for bools.
    """
    if not isinstance(actual, np.dtype):
        return False
    planned = dtype.to_pandas_dtype()
    if actual.kind in "iu":
        return planned == np.float64
    return actual.kind in "bO" and str(planned) == "boolean"


def with_room_for_missing(arr: ArrayLike, dtype: LazyDtype | None) -> ArrayLike:
    """``arr`` in its planned type when ``needs_room_for_missing``."""
    if (
        dtype is None
        or not isinstance(arr, np.ndarray)
        or not needs_room_for_missing(arr.dtype, dtype)
    ):
        return arr
    if arr.dtype.kind in "iu":
        return arr.astype(np.float64)
    from pandas import Series

    return extract_array(Series(arr, copy=False).astype("boolean"))


def column_array(arr: np.ndarray | ExtensionArray) -> ArrayLike:
    """The engine's array of a column's values as pandas stores them (a
    Series' ``.array``, or ``DataFrame._get_column_array``)."""
    # Arrow-backed arrays use _pa_array (ChunkedArray)
    if hasattr(arr, "_pa_array"):
        return arr._pa_array
    # Categorical -> Arrow dictionary, zero-copy on the codes.
    # Without this branch categoricals fell through to np.asarray,
    # materializing an object array of values on EVERY query
    # (322 ms for a 10M groupby key); acero hash-aggregates
    # dictionary keys at ~13 ms - faster than grouping raw strings.
    import pandas as pd

    if isinstance(arr, pd.Categorical):
        codes = arr.codes
        mask = codes == -1
        indices = pa.array(codes, mask=mask if mask.any() else None)
        dictionary = pa.array(arr.categories)
        return pa.DictionaryArray.from_arrays(indices, dictionary, ordered=arr.ordered)
    # ArrowExtensionArray may store data in _ndarray (ChunkedArray)
    if hasattr(arr, "_ndarray") and isinstance(
        arr._ndarray, (pa.Array, pa.ChunkedArray)
    ):
        return arr._ndarray
    # Other ExtensionArrays - try to get underlying
    # Do NOT extract _data from masked arrays (IntegerArray, etc.): it is
    # the raw backing array without the null mask (handled below).
    if (
        hasattr(arr, "_data")
        and isinstance(arr._data, (np.ndarray, pa.Array, pa.ChunkedArray))
        and not hasattr(arr, "_mask")  # Skip masked arrays
    ):
        return arr._data
    # Masked arrays are stored in Arrow: the values buffer is shared and
    # the mask becomes the validity bitmap. Arrow kernels then have
    # eager's NA semantics (a NumPy float with NaN compares two-valued:
    # ``NaN != 1`` is True, ``NA != 1`` is NA), the integers stay exact
    # (np.asarray widens int64 with nulls to float64), and the storage
    # is decided by the dtype, not by whether a chunk has nulls.
    if getattr(arr, "_mask", None) is not None:
        return pa.array(arr)
    if isinstance(arr.dtype, pd.DatetimeTZDtype):
        return _zoned_times(cast("DatetimeArray", arr))
    # NumPy-backed - convert to ndarray
    return np.asarray(arr)


def _zoned_times(arr: DatetimeArray) -> ArrayLike:
    """Times with a zone as an Arrow timestamp that names it; as ``Timestamp`` objects
    if Arrow has no name for the zone (an offset with seconds, the local zone)."""
    kind = arrow_zone_type(arr.dtype)
    return np.asarray(arr) if kind is None else arrow_times(arr._ndarray, kind)


def arrow_times(times: np.ndarray, kind: pa.TimestampType) -> pa.Array:
    """datetime64 as Arrow timestamps of ``kind`` (of the same unit), in the same
    memory if no time is missing. (``pa.array`` always copies, on one core.)"""
    ticks = np.ascontiguousarray(times).view(np.int64)
    if not len(ticks) or ticks.min() == np.iinfo(np.int64).min:
        return pa.array(times, type=kind)
    return pa.Array.from_buffers(kind, len(ticks), [None, pa.py_buffer(ticks)])


def extract_array(obj: Any) -> ArrayLike:
    """
    Extract underlying array from pandas object.

    Handles:
    - pandas Series with ArrowExtensionArray
    - ArrowExtensionArray directly
    - NumPy arrays
    - PyArrow arrays (pass through)

    Parameters
    ----------
    obj : Series, ExtensionArray, or array
        The object to extract from.

    Returns
    -------
    ArrayLike
        The underlying array.
    """
    # pandas Series
    if hasattr(obj, "array"):
        return column_array(obj.array)

    # ArrowExtensionArray directly
    if hasattr(obj, "_pa_array"):
        return obj._pa_array
    if hasattr(obj, "_ndarray") and isinstance(
        obj._ndarray, (pa.Array, pa.ChunkedArray)
    ):
        return obj._ndarray

    # Already an array type
    if isinstance(obj, (np.ndarray, pa.Array, pa.ChunkedArray)):
        return obj

    # A bare ExtensionArray (eager's lag/lead returns a masked array) follows
    # the Series rules, so masked int64 keeps its exact integers in Arrow.
    from pandas.api.extensions import ExtensionArray

    if isinstance(obj, ExtensionArray):
        return column_array(obj)

    # Try numpy conversion as last resort
    return np.asarray(obj)


# =============================================================================
# Format Conversion
# =============================================================================


def to_arrow(arr: ArrayLike) -> PyArrowArray:
    """
    Convert array to Arrow format.

    Parameters
    ----------
    arr : ArrayLike
        The array to convert.

    Returns
    -------
    PyArrowArray
        Arrow array (Array or ChunkedArray).
    """
    # Direct PyArrow types - return as-is
    if isinstance(arr, (pa.Array, pa.ChunkedArray)):
        return arr
    # Pandas ArrowExtensionArray - extract underlying PyArrow ChunkedArray
    if hasattr(arr, "_pa_array") and isinstance(
        getattr(arr, "_pa_array", None), pa.ChunkedArray
    ):
        return arr._pa_array
    # NumPy to Arrow. from_pandas=True maps float NaN to null, matching
    # pandas semantics where NaN means missing.
    record_conversion("data", "numpy->arrow", len(arr))
    return pa.array(arr, from_pandas=True)


def mask_nan_to_null(arr: PyArrowArray) -> PyArrowArray:
    """
    Replace floating-point NaN values with null.

    pandas treats NaN as missing data (``isna``/``skipna`` semantics),
    while Arrow treats NaN as an ordinary float value and only skips
    *nulls* in aggregations. Arrow kernels that must match pandas
    aggregation semantics call this on floating-point inputs first.

    Parameters
    ----------
    arr : PyArrowArray
        The array to sanitize. Non-floating arrays are returned as-is.

    Returns
    -------
    PyArrowArray
        Array with NaN replaced by null.
    """
    if not pa.types.is_floating(arr.type):
        return arr
    # is_nan returns null for null inputs; treat those as "not NaN" so
    # existing nulls pass through unchanged.
    nan_mask = pc.fill_null(pc.is_nan(arr), False)
    if not pc.any(nan_mask).as_py():
        return arr
    return pc.if_else(nan_mask, pa.scalar(None, type=arr.type), arr)


def to_numpy(arr: ArrayLike) -> np.ndarray:
    """
    Convert array to NumPy format.

    Parameters
    ----------
    arr : ArrayLike
        The array to convert.

    Returns
    -------
    np.ndarray
        NumPy array.
    """
    if is_numpy_backed(arr):
        return arr
    # Pandas ArrowExtensionArray - extract and convert
    if hasattr(arr, "_pa_array") and isinstance(
        getattr(arr, "_pa_array", None), pa.ChunkedArray
    ):
        arr = arr._pa_array
    record_conversion("data", "arrow->numpy", len(arr))
    return arr.to_numpy(zero_copy_only=False)  # type: ignore[union-attr]


def ensure_backend(arr: ArrayLike, backend: Literal["arrow", "numpy"]) -> ArrayLike:
    """
    Ensure array is in the specified backend format.

    Parameters
    ----------
    arr : ArrayLike
        The array to convert if needed.
    backend : {"arrow", "numpy"}
        Target backend.

    Returns
    -------
    ArrayLike
        Array in the target format.
    """
    if backend == "arrow":
        return to_arrow(arr)
    return to_numpy(arr)


# =============================================================================
# ArrayDict to DataFrame Conversion
# =============================================================================


# One unified per-column conversion path for every backend mix.
#
# Two earlier designs were rejected for cause:
# - pa.Table.to_pandas(types_mapper) for all-Arrow outputs: pyarrow's
#   table_to_dataframe constructs DataFrame(BlockManager), which is
#   deprecated in pandas (Pandas4Warning, soon an error) and varies by
#   installed pyarrow build (broke CI while passing locally).
# - arr.to_pandas() per Arrow column: round-tripped pass-through
#   string columns through object arrays, which the DataFrame
#   constructor re-inferred back to Arrow - two full copies of data
#   no operation ever touched (~320 ms at 10M rows).
#
# The extension-array wraps below are zero-copy and never enter
# pyarrow's pandas_compat.


def _arrow_to_str(chunked: pa.ChunkedArray) -> ExtensionArray:
    """Arrow string chunked array -> pandas default ``str`` dtype.

    Zero-copy: stays in Arrow storage, only the na_value semantics
    change (na_value=NaN is the default ``str``; ArrowStringArray's
    default is ``string`` with na_value=pd.NA).
    """
    import pandas as pd
    from pandas.core.arrays.string_arrow import ArrowStringArray

    try:
        return ArrowStringArray(chunked).astype(pd.StringDtype(na_value=np.nan))
    except (TypeError, ValueError):
        return chunked.to_pandas().astype("str")


def _legacy_pandas_array(
    arr: ArrayLike, use_arrow_dtype: bool
) -> np.ndarray | ExtensionArray | pd.Series:
    """Legacy representation for internal round-trips (schema=None)."""
    import pandas as pd

    if isinstance(arr, (pa.Array, pa.ChunkedArray)):
        if not use_arrow_dtype:
            return arr.to_pandas()
        chunked = pa.chunked_array([arr]) if isinstance(arr, pa.Array) else arr
        if pa.types.is_dictionary(chunked.type):
            combined = in_one_piece(chunked)
            return pd.Categorical.from_codes(
                np.asarray(combined.indices.fill_null(-1)),
                categories=combined.dictionary.to_pylist(),
                ordered=combined.type.ordered,
            )
        if pa.types.is_string(chunked.type) or pa.types.is_large_string(chunked.type):
            try:
                from pandas.core.arrays.string_arrow import ArrowStringArray

                return ArrowStringArray(chunked)
            except (TypeError, ValueError):
                pass
        return pd.arrays.ArrowExtensionArray(chunked)

    if isinstance(arr, np.ndarray) and arr.dtype.kind == "f":
        mask = np.isnan(arr)
        if mask.any():
            return pd.array(arr, dtype=pd.Float64Dtype())
    return arr


def _masked_target(dt: LazyDtype | None) -> Any:
    """The masked ``Int*``/``UInt*``/``Float*``/``boolean`` dtype of a
    column with pandas NA semantics, or None."""
    if (
        dt is None
        or dt.na_semantics != "na"
        or dt.arrow_type is not None
        or not (dt.is_boolean() or dt.is_numeric())
        or dt.numpy_dtype is None
    ):
        return None
    return dt.to_pandas_dtype()


def _arrow_string_contract(
    chunked: pa.ChunkedArray, dt: LazyDtype | None
) -> ExtensionArray | pd.Series:
    """An Arrow string result as the string dtype the schema declares:
    ``str``, ``string`` or ``ArrowDtype`` (zero-copy, except
    ``string[python]``, which holds Python objects)."""
    import pandas as pd

    if (
        dt is not None
        and dt.category == "object"
        and dt.arrow_type is None
        and dt.numpy_dtype == np.dtype("object")
    ):
        # an object column of strings that a kernel carried as Arrow (a
        # join, a string function): eager keeps the object dtype and None
        record_conversion("output", "arrow->numpy", len(chunked))
        values = chunked.to_numpy(zero_copy_only=False)
        return pd.Series(values.astype(object, copy=False), dtype=object, copy=False)
    if dt is None or not dt.is_string() or dt.na_semantics == "nan":
        return _arrow_to_str(chunked)
    if dt.na_semantics == "arrow":
        if dt.arrow_type is not None and chunked.type != dt.arrow_type:
            # a kernel widened the offsets (a join key); the column is
            # declared ``string``
            chunked = chunked.cast(dt.arrow_type)
        return pd.arrays.ArrowExtensionArray(chunked)
    from pandas.core.arrays.string_arrow import ArrowStringArray

    values = ArrowStringArray(chunked)
    if dt.arrow_type is None:
        record_conversion("output", "arrow->numpy", len(chunked))
        return values.astype(dt.to_pandas_dtype())
    return values


def _integers_overflow(values: np.ndarray, dtype: np.dtype) -> bool:
    """Whether integer ``values`` hold one that integer ``dtype`` cannot
    (``astype`` would wrap it silently)."""
    if values.dtype.kind not in "iu" or dtype.kind not in "iu" or not len(values):
        return False
    info = np.iinfo(dtype)
    return bool(values.min() < info.min or values.max() > info.max)


def _wide_masked_integers(
    values: np.ndarray, target: ExtensionDtype
) -> ExtensionArray | None:
    """``values`` as masked 64-bit integers when they are integers that the
    declared masked integer dtype ``target`` cannot hold: eager gives a
    grouped sum 64 bits when it outgrows its column's width. None for
    anything else."""
    import pandas as pd

    if getattr(target, "kind", None) not in ("i", "u"):
        return None
    wide = "UInt64" if target.kind == "u" else "Int64"
    try:
        return pd.array(values, dtype=wide)
    except (TypeError, ValueError):
        return None


def _contract_pandas_array(arr: ArrayLike, dt: LazyDtype | None) -> Any:
    """Enforce the output dtype contract for a user-facing column."""
    if (
        dt is not None
        and isinstance(arr, (pa.Array, pa.ChunkedArray))
        and pa.types.is_dictionary(arr.type)
        and not (dt.arrow_type is not None and pa.types.is_dictionary(dt.arrow_type))
        and dt.category != "object"
    ):
        # categoricals that the plan made one plain column of (a concat of
        # different categories): the values themselves. A plan of object
        # is a categorical whose categories it could not name (a cast to
        # "category"), which stays one.
        arr = arr.cast(arr.type.value_type)
    result = _contract_by_storage(arr, dt)
    if dt is not None and dt.categorical is not None:
        return as_planned_categorical(result, dt.categorical)
    if dt is not None and len(result) == 0:
        result = _empty_as_planned(result, dt)
    return result


def _empty_as_planned(
    result: np.ndarray | ExtensionArray | pd.Series, dt: LazyDtype
) -> np.ndarray | ExtensionArray | pd.Series:
    """A column with no rows in its planned type. A value computed from
    no rows (the ``min`` of an empty integer column is NaN) can change a
    type only through its values; with no rows the plan's type is exact."""
    import pandas as pd

    try:
        target = dt.to_pandas_dtype()
    except (TypeError, ValueError):
        return result
    have = getattr(result, "dtype", None)
    if have == target:
        return result
    if isinstance(have, pd.StringDtype) and isinstance(target, pd.StringDtype):
        if (have.na_value is pd.NA) == (target.na_value is pd.NA):
            return result  # stored as it would be with rows
    if isinstance(have, pd.CategoricalDtype) and dt.categorical is None:
        # (planned as object: a file's categories are not known then)
        return result
    try:
        return (
            pd.array([], dtype=target)
            if not isinstance(target, np.dtype)
            else np.array([], dtype=target)
        )
    except (TypeError, ValueError):
        return result


def as_planned_categorical(
    values: np.ndarray | ExtensionArray | pd.Series, dtype: CategoricalDtype
) -> np.ndarray | ExtensionArray | pd.Series:
    """A categorical result with the categories, and their order, of the
    column it came from. A kernel hands back a dictionary of its own (the
    values in the order it met them) or, for a whole-column ``first`` or
    ``min``, a bare value."""
    import pandas as pd

    have = getattr(values, "dtype", None)
    # (two unordered categorical dtypes are equal whatever the order of
    # their categories)
    if have == dtype and have.categories.equals(dtype.categories):
        return values
    column = pd.Series(values, copy=False)
    if isinstance(column.dtype, pd.CategoricalDtype):
        # ``astype`` to an equal dtype is a no-op
        column = column.cat.set_categories(dtype.categories, ordered=dtype.ordered)
        return column.array
    return column.astype(dtype).array


def _contract_by_storage(
    arr: ArrayLike, dt: LazyDtype | None
) -> np.ndarray | ExtensionArray | pd.Series:
    import pandas as pd

    # Restore pandas masked nullable dtypes (Int64/Float64/boolean) when
    # the column has NA semantics. The eager path preserves them;
    # converting to NumPy would turn pd.NA into NaN and silently change
    # dtype (e.g. Int64 -> float64), which is data loss.
    if (
        dt is not None
        and dt.pandas_dtype is not None
        and isinstance(arr, np.ndarray)
        and arr.dtype == object
    ):
        # periods, intervals or times with a zone, carried as Python objects:
        # back to their own dtype
        try:
            return pd.array(arr, dtype=dt.pandas_dtype)
        except (TypeError, ValueError):
            pass
    if dt is not None and is_zoned_timestamp(arr):
        zoned = _as_zoned_times(arr, dt)
        if zoned is not None:
            return zoned
    target = _masked_target(dt)
    if target is not None:
        masked = _contract_masked(arr, target)
        if masked is not None:
            return masked
    if isinstance(arr, (pa.Array, pa.ChunkedArray)):
        return _contract_arrow(arr, dt)
    return _contract_numpy(arr, dt)


def date_objects(dates: pa.ChunkedArray) -> np.ndarray:
    """``date32`` values as ``datetime.date`` objects, None where missing."""
    from pandas._libs.lazy_rows import put_objects

    days = pc.min_max(dates.cast(pa.int32()))
    low, high = days["min"].as_py(), days["max"].as_py()
    if low is None:
        return np.full(len(dates), None, dtype=object)
    out = np.empty(len(dates), dtype=object)
    if high - low > max(len(dates), 1000):
        out[:] = dates.to_pylist()
        return out
    # one object for each day of the range, and None after them
    table = np.empty(high - low + 2, dtype=object)
    table[:-1] = np.arange(low, high + 1).astype("M8[D]").astype(object)
    start = 0
    for chunk in dates.chunks:
        places = chunk.view(pa.int32())
        if places.null_count:
            places = places.fill_null(high + 1)
        put_objects(places.to_numpy(), low, table, out, start)
        start += len(chunk)
    return out


def _contract_masked(
    arr: ArrayLike, target: ExtensionDtype
) -> ExtensionArray | np.ndarray | None:
    """``arr`` as the masked dtype ``target``; None when the values do not
    fit it (the caller then applies the rules of the array's own type)."""
    import pandas as pd

    if isinstance(arr, (pa.Array, pa.ChunkedArray)):
        chunked = pa.chunked_array([arr]) if isinstance(arr, pa.Array) else arr
        if pa.types.is_string(chunked.type) or pa.types.is_large_string(chunked.type):
            record_conversion("output", "arrow->numpy", len(chunked))
            values = chunked.to_pandas()
        else:
            # Build the masked array straight from Arrow. to_numpy()
            # would widen an int64/uint64+null column to float64 and
            # lose integer precision above 2**53.
            try:
                return _masked_array(chunked, target)
            except OverflowError:
                # an integer divided by a masked zero is inf: eager's
                # result is Float64 where the plan said an integer
                if not pa.types.is_floating(chunked.type):
                    raise
                return pd.arrays.ArrowExtensionArray(chunked).astype("Float64")
            except (TypeError, ValueError):
                record_conversion("output", "arrow->numpy", len(chunked))
                values = chunked.to_numpy(zero_copy_only=False)
    else:
        values = arr
    try:
        return pd.array(values, dtype=target)
    except (TypeError, ValueError):
        wide = _wide_masked_integers(values, target)
        if wide is not None:
            return wide
        # otherwise fall through to the standard branches
    return None


def _contract_arrow(
    arr: PyArrowArray, dt: LazyDtype | None
) -> np.ndarray | ExtensionArray | pd.Series:
    """The contract for an Arrow result whose plan is not a masked dtype."""
    import pandas as pd

    chunked = pa.chunked_array([arr]) if isinstance(arr, pa.Array) else arr
    atype = chunked.type
    if (
        pa.types.is_dictionary(atype)
        and dt is not None
        and dt.category == "object"
        and dt.arrow_type is not None
        and pa.types.is_dictionary(dt.arrow_type)
    ):
        # an ArrowDtype(dictionary) column (e.g. dtype_backend=
        # "pyarrow"); a pandas Categorical maps to a "string" or
        # "numeric" category with a dictionary arrow type
        return pd.arrays.ArrowExtensionArray(chunked)
    if pa.types.is_dictionary(atype):
        combined = in_one_piece(chunked)
        return pd.Categorical.from_codes(
            np.asarray(combined.indices.fill_null(-1)),
            categories=combined.dictionary.to_pylist(),
            ordered=combined.type.ordered,
        )
    if pa.types.is_string(atype) or pa.types.is_large_string(atype):
        return _arrow_string_contract(chunked, dt)
    # Genuine Arrow/extension input column: preserve zero-copy.
    if dt is not None and dt.arrow_type is not None:
        if pa.types.is_float64(atype) and pa.types.is_float32(dt.arrow_type):
            # a float32 column's mean, computed in float64
            chunked = chunked.cast(dt.arrow_type)
        return pd.arrays.ArrowExtensionArray(chunked)
    if (
        dt is not None
        and dt.category == "object"
        and dt.numpy_dtype == np.dtype("object")
        and (pa.types.is_integer(atype) or pa.types.is_floating(atype))
    ):
        # An object column eager builds from masked/Arrow parts (e.g.
        # concat of Int64 with int64[pyarrow]) holds the values with
        # pd.NA; to_numpy would make it float64.
        record_conversion("output", "arrow->numpy", len(chunked))
        return pd.arrays.ArrowExtensionArray(chunked).astype(object)
    if pa.types.is_date32(atype):
        # (optimize/arrow_dates.py)
        record_conversion("output", "arrow->numpy", len(chunked))
        return date_objects(chunked)
    # Otherwise the Arrow backing is an internal kernel artifact
    # (acero groupby/join); return the NumPy dtype eager would.
    # Int columns with nulls widen to float64 (eager semantics);
    # to_numpy(zero_copy_only=False) does exactly that.
    record_conversion("output", "arrow->numpy", len(chunked))
    np_arr = chunked.to_numpy(zero_copy_only=False)
    if (
        dt is not None
        and dt.numpy_dtype is not None
        and chunked.null_count == 0
        and np_arr.dtype != dt.numpy_dtype
    ):
        if _integers_overflow(np_arr, np.dtype(dt.numpy_dtype)):
            return np_arr  # a grouped sum too large for the column's width
        try:
            np_arr = np_arr.astype(dt.numpy_dtype, copy=False)
        except (TypeError, ValueError):
            pass
    return np_arr


def _contract_numpy(
    arr: ArrayLike, dt: LazyDtype | None
) -> np.ndarray | ExtensionArray | pd.Series:
    """The contract for a NumPy (or object) result."""
    import pandas as pd

    # NumPy / object arrays.
    if dt is not None and dt.is_string():
        if not (isinstance(arr, np.ndarray) and arr.dtype.kind == "U"):
            try:
                return pd.array(arr, dtype=dt.to_pandas_dtype())
            except (TypeError, ValueError):
                pass
    if isinstance(arr, np.ndarray) and arr.dtype == object:
        # the frame constructor infers ``str`` from an object array of
        # strings (turning None into NaN), even wrapped in an extension
        # array; eager keeps the object column. An object Series is kept.
        return pd.Series(arr, dtype=object, copy=False)
    if (
        isinstance(arr, np.ndarray)
        and arr.dtype == np.float64
        and dt is not None
        and dt.arrow_type is None
        and dt.numpy_dtype == np.dtype("float32")
    ):
        # a float32 column's mean or deviation, computed in float64
        return arr.astype(np.float32)
    if (
        isinstance(arr, np.ndarray)
        and dt is not None
        and dt.arrow_type is not None
        and (
            (arr.dtype.kind in "iu" and pa.types.is_integer(dt.arrow_type))
            or (arr.dtype.kind == "b" and pa.types.is_boolean(dt.arrow_type))
        )
    ):
        # counts or truth values computed in NumPy for a column the plan
        # types as Arrow (a window count over an Arrow string column, any /
        # all of an Arrow duration)
        return pd.arrays.ArrowExtensionArray(pa.array(arr, type=dt.arrow_type))
    if (
        isinstance(arr, np.ndarray)
        and arr.dtype.kind == "f"
        and dt is not None
        and dt.arrow_type is not None
        and pa.types.is_floating(dt.arrow_type)
    ):
        # a rolling statistic computed in NumPy for an Arrow column: NaN
        # (a short window) is a missing value
        return pd.arrays.ArrowExtensionArray(
            pa.array(arr, type=dt.arrow_type, from_pandas=True)
        )
    # Other NumPy numeric/bool/float pass through unchanged: float nulls
    # stay np.nan (matching eager). Masked dtypes were restored at the top.
    return arr


def _restore_index(
    df: pd.DataFrame,
    index_cols: ArrayDict,
    index_names: list[str | None] | None,
    index_is_multi: bool,
) -> None:
    """Set ``df.index`` from the stored index columns (a RangeIndex when
    there is none)."""
    import pandas as pd

    if index_cols:
        # Convert index arrays to pandas-compatible format
        def to_pandas_index_array(arr: ArrayLike) -> np.ndarray | pd.Series:
            if isinstance(arr, (pa.Array, pa.ChunkedArray)):
                return arr.to_pandas()
            return arr

        if index_is_multi:
            # Reconstruct MultiIndex from multiple index columns
            levels = []
            names = index_names if index_names else []
            for i in range(len(names) if names else 0):
                col_name = index_col_name(i)
                if col_name in index_cols:
                    levels.append(to_pandas_index_array(index_cols[col_name]))
            if levels:
                df.index = pd.MultiIndex.from_arrays(levels, names=names)
            else:
                df.index = pd.RangeIndex(len(df))
        else:
            # Reconstruct single Index
            idx_arr = index_cols.get(INDEX_COL_NAME)
            if idx_arr is not None:
                idx_name = index_names[0] if index_names else None
                df.index = pd.Index(to_pandas_index_array(idx_arr), name=idx_name)
                # The Arrow round-trip carries index values but no frequency
                # metadata, so a regular DatetimeIndex/TimedeltaIndex comes back
                # with freq=None. Restore it by inference (a no-op for
                # irregular indexes, where infer_freq returns None).
                if (
                    isinstance(df.index, (pd.DatetimeIndex, pd.TimedeltaIndex))
                    and df.index.freq is None
                ):
                    try:
                        # infer_freq emits a future-behavior (string vs offset)
                        # warning that is irrelevant here — we only need to set
                        # a consistent freq back on the index.
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            inferred = pd.infer_freq(df.index)
                        if inferred is not None:
                            df.index.freq = inferred
                    except (ValueError, TypeError):
                        pass
            else:
                df.index = pd.RangeIndex(len(df))
    else:
        # No index reconstruction - use fresh RangeIndex (Polars-style behavior)
        df.index = pd.RangeIndex(len(df))


def arrays_to_dataframe(
    arrays: ArrayDict,
    index_names: list[str | None] | None = None,
    index_is_multi: bool = False,
    preserve_index: bool = False,
    use_arrow_dtype: bool = True,
    schema: Schema | None = None,
    materialized_output: bool = False,
    own_memory: bool = False,
    sources: Iterable[pd.DataFrame] = (),
) -> pd.DataFrame:
    """
    Convert ArrayDict back to pandas DataFrame with proper index.

    This is the final step of physical execution - converting the
    intermediate array representation back to a user-facing DataFrame.

    Parameters
    ----------
    arrays : ArrayDict
        Dictionary mapping column names to arrays.
        Index columns are stored as "__index__" or "__index_N__".
    index_names : list of str or None, optional
        Names for the index level(s). If None, no names are set.
    index_is_multi : bool, default False
        Whether the index is a MultiIndex.
    preserve_index : bool, default False
        If True, reconstruct the DataFrame index from stored index columns.
        If False (default), use a fresh RangeIndex (Polars-style behavior).

        Note: The caller (execute_physical_plan) sets this to True if either:
        1. User passed preserve_index=True to collect(), OR
        2. User explicitly called set_index() (which sets context.user_set_index)

        This ensures that explicit set_index() calls always work regardless
        of the preserve_index parameter passed to collect().
    use_arrow_dtype : bool, default True
        If True and all columns are Arrow-backed, use Arrow-backed pandas
        dtypes (pd.ArrowDtype) for near-zero-copy conversion. This is much
        faster (~15-18x) but returns columns with Arrow dtypes instead of NumPy.
    schema : Schema or None, default None
        When provided (user-facing output paths only), the **output dtype
        contract** is enforced per column so the physical engine returns the
        same dtypes the eager path would. Internal round-trips (join's
        pd.merge bridge, spill) pass ``None`` and keep the legacy
        representation. See the contract notes below.
    materialized_output : bool, default False
        If True, the caller guarantees every column array is freshly
        materialized by the engine (no view aliases user data), so the
        DataFrame is built with ``copy=False`` to skip block consolidation.
        Set only for pipeline-breaker roots (sort/groupby/join/distinct/
        topk). Leave False for projections, which may pass input columns
        through as views.
    own_memory : bool, default False
        If True, no column aliases user data, but two of them may share memory, as
        may a column and one of the query that is left out: only these are copied.
    sources : iterable of DataFrame, default ()
        The frames the query reads. With ``materialized_output``, the columns that an
        operator handed through (a left join that keeps all rows as they are) are
        found by their memory and copied.

    Returns
    -------
    DataFrame
        The reconstructed DataFrame with proper index.

    Output Dtype Contract (``schema`` provided)
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    The physical engine is an optimization of the eager engine and must
    return matching dtypes regardless of which kernels (NumPy or Arrow) ran
    internally:

    - **numeric/boolean** → NumPy dtype (e.g. ``int64``, ``float64``); float
      nulls stay ``np.nan`` (not nullable ``Float64``), and integer columns
      that acquire nulls widen to ``float64`` — exactly as eager pandas does.
      A column whose schema declares genuine Arrow storage (``arrow_type``
      set, e.g. ``pd.ArrowDtype`` inputs) is preserved as an
      ``ArrowExtensionArray`` instead.
    - **string** → the declared string dtype: ``str``, ``string`` (pyarrow
      or python storage) or ``ArrowDtype``, by ``LazyDtype.na_semantics``.
      The Arrow-backed ones wrap the Arrow buffers zero-copy.
    - **categorical** (Arrow dictionary) → ``Categorical``.

    Masked ``Int*``/``UInt*``/``Float*``/``boolean`` (``na_semantics`` "na")
    are restored from their Arrow storage. Genuine ``pd.ArrowDtype`` columns
    are preserved.

    Notes
    -----
    Zero-Copy Conversion with Arrow-Backed Dtypes
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    When ``use_arrow_dtype=True``, Arrow columns are wrapped per column
    into pandas extension arrays without copying:

    1. string/large_string columns become ``ArrowStringArray`` — pandas'
       default Arrow-backed ``str`` dtype, matching the eager path
    2. other Arrow columns become ``ArrowExtensionArray`` (``ArrowDtype``),
       which stores a reference to the ``ChunkedArray`` in ``_pa_array``
    3. the underlying Arrow memory buffers are shared, not copied
    4. NumPy columns pass through untouched (floats containing NaN are
       converted to nullable ``Float64`` for ``pd.NA`` semantics)

    ``pa.Table.to_pandas`` is deliberately NOT used here: pyarrow's
    ``table_to_dataframe`` constructs ``DataFrame(BlockManager)``, which
    is deprecated in pandas and varies by installed pyarrow build.

    With ``use_arrow_dtype=False``, Arrow columns are converted per column
    via ``arr.to_pandas()`` (copies into NumPy-backed arrays).

    References
    ~~~~~~~~~~
    - Apache Arrow Python Pandas Integration:
      https://arrow.apache.org/docs/python/pandas.html
    - pandas PyArrow Functionality:
      https://pandas.pydata.org/docs/user_guide/pyarrow.html
    """
    import pandas as pd

    # Separate index columns from data columns
    data_cols = {name: arr for name, arr in arrays.items() if not is_index_col(name)}
    index_cols = {name: arr for name, arr in arrays.items() if is_index_col(name)}

    if not data_cols:
        # Empty DataFrame
        return pd.DataFrame()

    if schema is not None:
        pandas_data = {
            name: _contract_pandas_array(arr, schema[name] if name in schema else None)
            for name, arr in data_cols.items()
        }
    else:
        pandas_data = {
            name: _legacy_pandas_array(arr, use_arrow_dtype)
            for name, arr in data_cols.items()
        }
    # copy=False skips block consolidation (pandas otherwise stacks same-dtype
    # columns into one 2D block, copying ~N*ncols*8 bytes - measured at 12-20 ms
    # for a few float64 columns at 10M rows, more than the kernels that produced
    # them). ``materialized_output`` is set by the caller only for pipeline
    # breakers (sort/groupby/join/distinct/topk) whose every output column comes
    # from a fresh take/aggregate, so nothing needs copying there.
    #
    # Otherwise a passthrough column (e.g. with_columns keeping an input
    # column) may be a *view* of user data, so mutable columns are copied one
    # by one. Arrow-backed columns are not: their buffers are immutable
    # (ArrowExtensionArray.__setitem__ replaces ``_pa_array`` rather than
    # writing into it), so sharing them with the input is safe and keeps
    # untouched Arrow columns zero-copy. (Object columns arrive as a Series
    # wrapping a bare ndarray, which Copy-on-Write does not tie to the input,
    # so they are copied too.)
    if not materialized_output:
        from pandas.core.arrays.arrow import ArrowExtensionArray

        alone = _alone_in_memory(pandas_data) if own_memory else set()
        for name, values in pandas_data.items():
            if name not in alone and not isinstance(values, ArrowExtensionArray):
                pandas_data[name] = _copied(values)
    else:
        for name in _in_memory_of_others(pandas_data, sources):
            pandas_data[name] = _copied(pandas_data[name])
    df = _frame_of_columns(pandas_data)

    if preserve_index and index_cols:
        # the caller sets preserve_index when the user asked for it in
        # collect() or called set_index()
        _restore_index(df, index_cols, index_names, index_is_multi)
    else:
        # a fresh RangeIndex (Polars-style behavior)
        df.index = pd.RangeIndex(len(df))

    return df


# The column Index of each result's names (an Index's values are
# immutable, so results with the same names share them): inferring the
# dtype of a few names costs as much as building the rest of a small result.
_COLUMN_INDEXES: dict[tuple[tuple[Hashable, ...], bool], pd.Index] = {}
_COLUMN_INDEXES_MAX = 512


def _column_index(names: tuple[Hashable, ...]) -> pd.Index:
    """``DataFrame(dict)``'s column Index of ``names``."""
    from pandas._config import using_string_dtype

    import pandas as pd
    from pandas.core.indexes.base import maybe_sequence_to_range

    if not all(type(name) is str for name in names):
        # (1, 1.0 and True are one key of a dict, not one Index)
        return pd.Index(maybe_sequence_to_range(list(names)))
    key = (names, using_string_dtype())
    found = _COLUMN_INDEXES.get(key)
    if found is None:
        found = pd.Index(maybe_sequence_to_range(list(names)))
        if len(_COLUMN_INDEXES) >= _COLUMN_INDEXES_MAX:
            _COLUMN_INDEXES.clear()
        _COLUMN_INDEXES[key] = found
    # a view of its own: a result's ``columns.name`` is set on its Index
    return found._view()


def _frame_of_columns(
    columns: dict[str, np.ndarray | ExtensionArray | pd.Series],
) -> pd.DataFrame:
    """``pd.DataFrame(columns, copy=False)`` with a RangeIndex, built from its
    blocks when every column is already a 1-D array of a block's kind and of
    one length: no Series a column and no re-checking (2,000 rows by five
    columns: 115 -> 25 us)."""
    import pandas as pd
    from pandas.api.extensions import ExtensionArray
    from pandas.core.construction import extract_array as as_block_array
    from pandas.core.internals.construction import arrays_to_mgr

    arrays = [as_block_array(v, extract_numpy=True) for v in columns.values()]
    n = len(arrays[0])
    if not all(
        (
            isinstance(arr, ExtensionArray)
            or (isinstance(arr, np.ndarray) and arr.dtype.kind in "biufcmM")
        )
        and arr.ndim == 1
        and len(arr) == n
        for arr in arrays
    ):
        frame = pd.DataFrame(columns, copy=False)
        frame.index = pd.RangeIndex(len(frame))
        return frame
    mgr = arrays_to_mgr(
        arrays,
        _column_index(tuple(columns)),
        pd.RangeIndex(n),
        verify_integrity=False,
        consolidate=False,
    )
    return pd.DataFrame._from_mgr(mgr, axes=mgr.axes)


def dataframe_to_arrays(df: pd.DataFrame) -> tuple[ArrayDict, list[str | None], bool]:
    """
    Convert DataFrame to ArrayDict, extracting index.

    This is the inverse of arrays_to_dataframe, useful for testing.

    Parameters
    ----------
    df : DataFrame
        The DataFrame to convert.

    Returns
    -------
    tuple
        (arrays, index_names, index_is_multi)
    """
    import pandas as pd

    arrays: ArrayDict = {}

    # Extract data columns
    for col in df.columns:
        arrays[col] = extract_array(df[col])

    # Extract index
    if isinstance(df.index, pd.MultiIndex):
        index_is_multi = True
        index_names = list(df.index.names)
        for i in range(df.index.nlevels):
            col_name = index_col_name(i)
            arrays[col_name] = df.index._get_level_values(i).to_numpy()
    else:
        index_is_multi = False
        index_names = [df.index.name]
        arrays[index_col_name()] = df.index.to_numpy()

    return arrays, index_names, index_is_multi
