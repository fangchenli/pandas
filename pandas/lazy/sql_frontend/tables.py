"""The tables a query reads: frames that the caller names, and files."""

from __future__ import annotations

import datetime
from functools import partial
import os
from typing import (
    TYPE_CHECKING,
)

import numpy as np
import pyarrow as pa

from pandas._libs.lib import infer_dtype
from pandas._libs.tslibs import iNaT

from pandas.core.dtypes.missing import isna

from pandas.core.arrays import (
    DatetimeArray,
    TimedeltaArray,
)
from pandas.lazy.backends.parquet_files import arrow_schema as arrow_schema_of
from pandas.lazy.expr import col
from pandas.lazy.naming import renamed_column
from pandas.lazy.optimize.constant_folding import selects_whole_frame
from pandas.lazy.plan import (
    DataFrameSource,
    LogicalPlan,
    ParquetSource,
    Project,
)
from pandas.lazy.scan import scan
from pandas.lazy.sql_frontend.errors import SQLError
from pandas.lazy.sql_frontend.names import (
    Column,
    Relation,
    Table,
)
from pandas.lazy.threads import (
    elementwise_pool,
    thread_count,
)
from pandas.lazy.types import column_names

# from this many rows on, a column is looked at on all threads
_MANY_ROWS = 500_000
# and its first rows by themselves
_FIRST_ROWS = 2_000

if TYPE_CHECKING:
    from collections.abc import Callable

    from pandas._typing import ArrayLike

    from pandas import DataFrame
    from pandas.lazy.frame import LazyDataFrame
    from pandas.lazy.sql_frontend.binder import Statement
    from pandas.lazy.sql_frontend.names import Names

# what an object column is read as, by what it holds
_OBJECT_TYPES = {
    "string": "str",
    "mixed-integer": "str",
    "boolean": "boolean",
    "integer": "Int64",
    "floating": "float64",
    "mixed-integer-float": "float64",
    "decimal": "float64",
    "datetime": "datetime64[us]",
}
_FILE_ENDINGS = (".parquet", ".pq", ".csv")


def check_table(table: object, name: str) -> None:
    from pandas import DataFrame
    from pandas.lazy.frame import LazyDataFrame

    if not isinstance(table, (DataFrame, LazyDataFrame)):
        raise TypeError(
            f"table {name!r} must be a DataFrame or a LazyDataFrame, "
            f"got {type(table).__name__}"
        )


def as_lazy(table: DataFrame | LazyDataFrame) -> LazyDataFrame:
    from pandas.lazy.frame import LazyDataFrame

    if isinstance(table, LazyDataFrame):
        return table
    source = DataFrameSource(table)
    return LazyDataFrame(source, source.resolve_schema())


def find_table(
    statement: Statement, name: str, quoted: bool
) -> tuple[LazyDataFrame, str]:
    """The table called ``name``, a frame of the caller, else a file; and the name
    that stands for it however the query writes it."""
    tables, frames = statement.tables, statement.frames
    if name not in tables and not quoted:
        alike = [key for key in tables if key.lower() == name.lower()]
        if len(alike) == 1:
            name = alike[0]
    if name in tables:
        if name not in frames:
            frames[name] = typed(as_lazy(tables[name]))
        return frames[name], name
    if name.lower().endswith(_FILE_ENDINGS) or os.path.isdir(name):
        return typed(scan(name)), name
    known = ", ".join(map(repr, tables)) or "none"
    raise SQLError(f"no table {name!r}; the tables given are: {known}")


def table_relation(
    frame: LazyDataFrame,
    names: Names,
    alias: str,
    origin: str | None = None,
    is_read: Callable[[str], bool] | None = None,
) -> Relation:
    """``frame`` as a table of the query, each column under a name of its own.
    ``origin``: the name that every use of this table has in common. ``is_read``:
    whether the query reads a column; the others are left out of the rows."""
    everything, plan = frame.columns, frame._plan
    labels = everything if is_read is None else list(filter(is_read, everything))
    # (one column, for the number of rows)
    labels = labels or everything[:1]
    physical = [
        names.fresh(label, partial(may_miss, plan, label, names.looked_at), table=alias)
        for label in labels
    ]
    for label, name in zip(labels, physical, strict=True):
        held = _held(frame, label)
        if held is not None:
            names.held[name] = held
    if len(labels) < len(everything):
        frame = _narrowed(frame, labels)
    if physical != labels:
        frame = frame.select(
            *(col(a).alias(b) for a, b in zip(labels, physical, strict=True))
        )
    known = dict(zip(labels, physical, strict=True))
    columns = [Column(alias, label, known.get(label, label)) for label in everything]
    if origin is None:
        return Relation(frame, columns)
    table = Table(origin, dict(zip(physical, labels, strict=True)))
    return Relation(frame, columns, tables=[table], is_whole=True)


def _narrowed(frame: LazyDataFrame, labels: list[str]) -> LazyDataFrame:
    """The columns ``labels`` of ``frame``."""
    from pandas.lazy.frame import LazyDataFrame

    plan = frame._plan
    if isinstance(plan, Project) and selects_whole_frame(plan):
        plan = plan.input
    if isinstance(plan, DataFrameSource):
        source = plan.narrowed(tuple(labels))
        return LazyDataFrame(source, source.resolve_schema())
    return frame.select(*labels)


def _behind(plan: LogicalPlan, name: str) -> tuple[LogicalPlan, str]:
    """The plan node that makes column ``name``, below those that only select it,
    and the name that the column has there."""
    while isinstance(plan, Project):
        pairs = (renamed_column(expr) for expr in plan.exprs)
        source = next((old for new, old in filter(None, pairs) if new == name), None)
        if source is None:
            break
        plan, name = plan.input, source
    return plan, name


def _source_of_objects(plan: LogicalPlan, name: str) -> tuple[LogicalPlan, str]:
    """The table that the objects in column ``name`` come from, below steps that pass
    them on, and the name of the column there."""
    while True:
        plan, name = _behind(plan, name)
        from_plans = [
            child
            for child in plan.children()
            if (dtype := child.resolve_schema().fields.get(name)) is not None
            and dtype.category == "object"
        ]
        if len(from_plans) != 1 or isinstance(plan, Project):
            return plan, name
        plan = from_plans[0]


def _frame_column(plan: DataFrameSource, name: str) -> ArrayLike:
    return plan.df._get_column_array(column_names(plan.df.columns).index(name))


def typed(frame: LazyDataFrame) -> LazyDataFrame:
    """``frame`` with a type for its object columns of text, or of booleans or numbers,
    which pandas has no other place for when some are missing."""
    from pandas import Series

    casts = []
    for label, dtype in frame.schema.fields.items():
        if dtype.category != "object":
            continue
        plan, name = _source_of_objects(frame._plan, label)
        target = None
        if isinstance(plan, DataFrameSource):
            values = _frame_column(plan, name)
            first = next((v for v in values[:100] if v is not None), None)
            if type(first) is datetime.date:
                continue
            some = Series(values[:100]).dropna()
            if len(some) and type(some.iloc[0]) is datetime.date:
                continue
            kind = infer_dtype(values, skipna=True)
            target = _OBJECT_TYPES.get(kind)
            if kind == "mixed" and any(type(value) is str for value in values):
                target = "str"  # as DuckDB reads text among other values
        elif isinstance(plan, ParquetSource):
            if pa.types.is_boolean(arrow_schema_of(plan._files()[0]).field(name).type):
                target = "boolean"
        if target is not None:
            casts.append(col(label).cast(target).alias(label))
    return frame.with_columns(*casts) if casts else frame


def _held(frame: LazyDataFrame, label: str) -> str | None:
    """What a column of Python or NumPy objects holds: "nested" for lists, structs
    and maps, "date" for dates, None for the rest and other columns."""
    dtype = frame.schema[label]
    if dtype.arrow_type is not None or dtype.category != "object":
        return None
    plan, name = _source_of_objects(frame._plan, label)
    if isinstance(plan, ParquetSource):
        stored = arrow_schema_of(plan._files()[0]).field(name).type
        if pa.types.is_nested(stored):
            return "nested"
        return "date" if pa.types.is_date(stored) else None
    if not isinstance(plan, DataFrameSource):
        return None
    known = (value for value in _frame_column(plan, name) if value is not None)
    first = next(known, None)
    if isinstance(first, (list, tuple, dict, np.ndarray)):
        return "nested"
    return "date" if type(first) is datetime.date else None


def _has_missing(array: ArrayLike) -> bool:
    if isinstance(array, np.ndarray):
        plain = array
        if plain.dtype.kind in "iub":
            return False
    elif isinstance(array, (DatetimeArray, TimedeltaArray)):
        plain = array.asi8
    else:
        return bool(array._hasna)
    # (a column with missing values mostly has one early)
    if isna(array[:_FIRST_ROWS]).any():
        return True
    if len(plain) <= _FIRST_ROWS:
        return False
    if plain.dtype.kind not in "fi":
        return bool(isna(array).any())
    # The smallest value tells, without a mask: NaN is the least of floats that
    # hold one, and NaT is the least whole number.
    n_parts = thread_count() if len(plain) >= _MANY_ROWS else 1
    size = -(-len(plain) // n_parts)
    parts = [plain[at : at + size] for at in range(0, len(plain), size)]
    least = elementwise_pool().map(np.min, parts) if n_parts > 1 else [np.min(plain)]
    if plain.dtype.kind == "f":
        return any(np.isnan(value) for value in least)
    return any(value == iNaT for value in least)


def may_miss(
    plan: LogicalPlan, name: str, looked_at: dict[tuple[int, str], bool]
) -> bool:
    """Whether column ``name`` of ``plan`` may hold a missing value.

    A frame in memory is looked at (about 1 ms for a million rows, and only for
    a column where it matters); a file answers from its footer.
    """
    from pandas import ArrowDtype

    plan, name = _behind(plan, name)
    if isinstance(plan, DataFrameSource):
        array = _frame_column(plan, name)
        if isinstance(array.dtype, ArrowDtype) and array.dtype.kind == "f":
            # (a NaN counts as missing in the engine, and not in ``isna``)
            return True
        key = id(plan), name
        if key not in looked_at:
            looked_at[key] = _has_missing(array)
        return looked_at[key]
    dtype = plan.resolve_schema()[name]
    if isinstance(plan, ParquetSource):
        stats = plan.column_statistics(name)
        no_nulls = stats is not None and stats.null_count == 0
        # (a footer does not count the NaN of a float column)
        is_float = (
            dtype.numpy_dtype is not None and np.dtype(dtype.numpy_dtype).kind == "f"
        )
        return not no_nulls or is_float
    whole = (
        dtype.numpy_dtype is not None
        and np.dtype(dtype.numpy_dtype).kind in "iub"
        and not dtype.nullable
    )
    return not whole or plan.may_hide_missing()
