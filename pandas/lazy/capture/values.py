"""What captured code may hold: labels, plain values and column types."""

from __future__ import annotations

import datetime
from decimal import Decimal
import functools
from typing import (
    TYPE_CHECKING,
    cast,
)

import numpy as np
import pyarrow as pa

from pandas._libs.lib import no_default

from pandas.core.dtypes.dtypes import BaseMaskedDtype

from pandas import (
    NA,
    ArrowDtype,
    CategoricalDtype,
    DataFrame,
    DatetimeTZDtype,
    Int64Dtype,
    RangeIndex,
    Series,
    StringDtype,
    Timedelta,
    Timestamp,
    isna,
)
from pandas.api.types import (
    is_number,
    pandas_dtype,
)
from pandas.lazy.capture.columns import col
from pandas.lazy.capture.labels import (
    table,
    types_of,
)
from pandas.lazy.capture.numbered import (
    can_be_numbered,
    holds_numbers,
    is_numbered,
    needs_numbers,
    real_dtype,
)
from pandas.lazy.capture.rows import (
    Unsupported,
    as_output,
    planned_dtype,
)
from pandas.lazy.capture.unrun import (
    UNRUN,
    NeedsRows,
    Unknown,
)
from pandas.lazy.expr import (
    lit,
    when,
)
from pandas.lazy.type_inference import (
    infer_expr_dtype,
    kind_of_object,
)
from pandas.lazy.types import LazyDtype

if TYPE_CHECKING:
    from collections.abc import Hashable
    from typing import Any

    from pandas._typing import DtypeObj

    from pandas import Index
    from pandas.lazy.capture.rows import Rows
    from pandas.lazy.expr import Expr
    from pandas.lazy.frame import LazyDataFrame
    from pandas.lazy.types import Schema


_SCALARS = (
    bool,
    int,
    float,
    str,
    np.generic,
    datetime.date,  # a datetime too
    datetime.timedelta,
    Decimal,
)


class MissingColumn(KeyError):
    """A column that does not exist, raised on the line that names it."""


def is_scalar(value: object) -> bool:
    if isinstance(value, Unknown):
        return True
    return isinstance(value, _SCALARS) and not isna(value)


def literal(value: object) -> Expr:
    if not is_scalar(value):
        raise Unsupported(f"value of type {type(value).__name__}")
    return value.expr if isinstance(value, Unknown) else lit(value)


def count_dtype(dtype: Any) -> Any:
    """How eager stores a count of rows of a column of type ``dtype``."""
    if isinstance(dtype, ArrowDtype):
        return ArrowDtype(pa.int64())
    if isinstance(dtype, BaseMaskedDtype) or (
        isinstance(dtype, StringDtype) and dtype.na_value is NA
    ):
        return Int64Dtype()
    return np.dtype("int64")


def share_dtype(count: Any) -> Any:
    """How a share of the rows is stored where a count is stored as ``count``."""
    if isinstance(count, ArrowDtype):
        return ArrowDtype(pa.float64())
    return pandas_dtype("float64" if isinstance(count, np.dtype) else "Float64")


def check_sort_kind(kind: object) -> None:
    """Every sort is stable here, whichever algorithm eager would use."""
    if kind not in ("quicksort", "mergesort", "heapsort", "stable"):
        raise Unsupported("an unknown kind of sort")


def may_miss(dtype: LazyDtype) -> bool:
    """Whether a column may have missing values: a plan does not say for all."""
    kind = getattr(dtype.numpy_dtype, "kind", "O")
    return dtype.nullable or (kind in "mMO" and not dtype.is_string())


def is_whole(dtype: LazyDtype) -> bool:
    """Whether values are NumPy integers, which cannot be missing."""
    stored = dtype.to_pandas_dtype()
    return isinstance(stored, np.dtype) and stored.kind in "iu"


def is_a_name(value: object) -> bool:
    """Whether a plan's frame can keep ``value`` as the name of its columns."""
    return value is None or is_label(value)


def name_of(columns: Index) -> Hashable:
    """The name of the columns; those of several levels have no plan anyway."""
    return columns.name if columns.nlevels == 1 else None


def check_number(dtype: LazyDtype, value: object) -> None:
    if not holds_numbers(dtype) or not (is_scalar(value) and is_number(value)):
        raise Unsupported("something that is not a number")


def stored_type(dtype: LazyDtype) -> DtypeObj:
    """``dtype`` as eager has it. ``astype("category")`` in code that is not run has
    categories that only the rows know."""
    kind = dtype.arrow_type
    if UNRUN.get() and dtype.categorical is None and kind is not None:
        if pa.types.is_dictionary(kind):
            raise NeedsRows("the categories of a column")
    return real_dtype(dtype.to_pandas_dtype())


def dtype_of(rows: Rows, expr: Expr) -> LazyDtype:
    """The type of ``expr`` as eager pandas has it. A True/False column that a
    step gave gaps (a left join, a shift) is one of objects there, and a masked
    boolean in the plan (``is_object_boolean``): as for any column of objects,
    only what is written for it is planned."""
    dtype = planned_dtype(rows, expr)
    return _OBJECTS.with_nullable(dtype.nullable) if dtype.object_in_eager else dtype


def is_object_boolean(rows: Rows, expr: Expr) -> bool:
    """Whether ``expr`` is True, False and NaN in a column of objects in eager
    pandas, which a comparison with a missing value tells apart from a masked
    boolean: it is False there (``!=``: True)."""
    return planned_dtype(rows, expr).object_in_eager


_OBJECTS = LazyDtype.from_pandas_dtype(np.dtype(object))


def stored_as(expr: Expr, dtype: Any, schema: Schema) -> Expr:
    """``expr`` as values of ``dtype``, as it is if it has that type: the
    planner knows a column that was only picked, or a count, for what it is."""
    planned = infer_expr_dtype(expr._ir, schema).to_pandas_dtype()
    return expr if planned == dtype else expr.cast(dtype)


def as_names(value: object) -> list[Hashable]:
    """``by=`` style arguments: a label or a list of labels."""
    items = value if isinstance(value, list) else [value]
    if not items or not all(is_label(item) for item in items):
        raise Unsupported("labels that are not strings or integers")
    return cast("list[Hashable]", items)


def level_numbers(rows: Rows, level: Any) -> list[int]:
    """The positions of the levels of the index that ``level`` names."""
    names: list[Hashable] = [None]
    if rows.index.kind == "columns":
        names = [*rows.index.names]
    if level is None:
        return [*range(len(names))]
    items = level if isinstance(level, (list, tuple)) else [level]
    return sorted({level_number(names, item) for item in items})


def level_number(names: list[Hashable], level: object) -> int:
    """The position among ``names`` of a level given by name or position."""
    if type(level) in (int, str) and names.count(level) == 1:
        return names.index(level)
    if type(level) is int and level not in names and -len(names) <= level < len(names):
        return level % len(names)
    raise Unsupported("a level that is not in the index")


def is_label(value: object) -> bool:
    return isinstance(value, (str, int, np.integer)) and not isinstance(value, bool)


def fits(dtype: LazyDtype, value: object) -> bool:
    """Whether a column of this type holds ``value`` as it is."""
    if not is_scalar(value) or is_numbered(dtype.to_pandas_dtype()):
        return False
    if isinstance(value, Unknown):
        same = value.dtype.to_pandas_dtype() == dtype.to_pandas_dtype()
        if same and dtype.objects is not None:
            return value.dtype.objects == dtype.objects
        return same or (
            getattr(dtype.numpy_dtype, "kind", "") == "f" and value.dtype.is_numeric()
        )
    if isinstance(value, (bool, np.bool_)):
        return dtype.is_boolean()
    if isinstance(value, str):
        return dtype.is_string()
    if dtype.objects is not None:
        whole = dtype.objects == "decimal" and type(value) is int
        return whole or kind_of_object(value) == dtype.objects
    if not isinstance(value, (int, float, np.integer, np.floating)):
        return False
    kind = getattr(dtype.numpy_dtype, "kind", None)
    if kind == "f":
        return isinstance(value, (float, np.floating)) or abs(int(value)) < 2**53
    return dtype.is_numeric() and (
        isinstance(value, (int, np.integer)) and abs(int(value)) < 2**31
    )


def can_store(dtype: LazyDtype, value: object) -> bool:
    """``fits``, for a value to write: a categorical takes its categories only."""
    stored = dtype.to_pandas_dtype()
    if isinstance(stored, CategoricalDtype) and value not in stored.categories:
        return False
    return fits(dtype, value)


def stored_literal(dtype: LazyDtype, value: object) -> Expr:
    """``value`` for a column of this type that ``can_store`` it: 0 beside decimals is
    a Decimal, where eager has an int of the same value in the column of objects."""
    if dtype.objects == "decimal" and type(value) is int:
        value = Decimal(value)
    return literal(value)


def refuse_numbered(dtype: LazyDtype) -> None:
    if is_numbered(dtype.to_pandas_dtype()):
        raise Unsupported("a value beside categories of another type")


def is_missing(value: object) -> bool:
    return value is None or value is NA or (isinstance(value, float) and value != value)


def missing_value(stored: Any) -> Expr:
    """No value; NaN keeps the engine in its fast code for NumPy floats. To
    Arrow's floats it would be a number."""
    of_numpy = isinstance(stored, np.dtype) and stored.kind == "f"
    return lit(np.nan) if of_numpy else lit(None)


def may_equal(dtype: LazyDtype, value: object) -> bool:
    """Whether a value may be in a column of numbers or text.

    Raises if a plan would not compare them as eager does.
    """
    refuse_numbered(dtype)
    if fits(dtype, value):
        return True
    if isinstance(value, str) or (
        dtype.is_string() and is_scalar(value) and is_number(value)
    ):
        return False
    raise Unsupported("a value of another type than the column")


def replacements(old: Any, new: Any) -> list[tuple[object, object]]:
    """The arguments of ``replace`` as pairs."""
    if type(old) is dict and new is no_default:
        pairs = list(old.items())
    elif new is no_default:
        raise Unsupported("no value to put in")
    elif isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        pairs = list(zip(old, new, strict=True))
    else:
        pairs = [(item, new) for item in (old if isinstance(old, list) else [old])]
    if not pairs or not all(
        is_missing(item) or is_scalar(item) for pair in pairs for item in pair
    ):
        raise Unsupported("something other than single values")
    if any(isinstance(item, (bool, np.bool_)) for pair in pairs for item in pair):
        raise Unsupported("true or false, which equal 1 and 0")
    return pairs


def numbers_only(rows: Rows, columns: dict[Hashable, Expr]) -> dict[Hashable, Expr]:
    """The columns that ``numeric_only=True`` leaves."""
    dtypes = {label: dtype_of(rows, expr) for label, expr in columns.items()}
    return {
        label: expr
        for label, expr in columns.items()
        if holds_numbers(dtypes[label]) or dtypes[label].is_boolean()
    }


def sample_frame(dtypes: dict[Hashable, LazyDtype]) -> DataFrame:
    """Two rows of columns of these types: eager says what totals of them are."""
    if not all(
        holds_numbers(dtype)
        or dtype.is_boolean()
        or (dtype.is_datetime() and len(dtypes) == 1)
        for dtype in dtypes.values()
    ):
        raise Unsupported("columns that are not numbers")
    columns = [_sample(dtype.to_pandas_dtype()) for dtype in dtypes.values()]
    return table(columns, dtypes, RangeIndex(2))


@functools.lru_cache(maxsize=64)
def _sample(dtype: DtypeObj) -> Series:
    return Series([1, 0]).astype(dtype)


DESCRIBED = ["count", "mean", "std", "min", "25%", "50%", "75%", "max"]


QUANTILES = {"25%": 0.25, "50%": 0.5, "75%": 0.75}


_PLAIN_KINDS = "biufMmO"


def check_stored(df: DataFrame) -> None:
    """Refuse column types the engine is not known to read right."""
    for dtype in types_of(df):
        check_type(dtype)


def check_type(dtype: DtypeObj) -> None:
    if isinstance(dtype, np.dtype):
        if dtype.kind not in _PLAIN_KINDS or not dtype.isnative:
            raise Unsupported(f"a column of type {dtype.str}")
        if dtype.kind == "f" and dtype.itemsize not in (4, 8):
            raise Unsupported(f"a column of type {dtype}")
    elif needs_numbers(dtype):
        if not can_be_numbered(dtype):
            raise Unsupported("a categorical of no categories, or of many")
    elif not isinstance(
        dtype,
        (
            *(StringDtype, BaseMaskedDtype, ArrowDtype),
            *(CategoricalDtype, DatetimeTZDtype),
        ),
    ):
        raise Unsupported(f"a column of type {dtype}")


def first_and_length(key: slice, owner: Any) -> tuple[int, int | None]:
    """The rows of a slice by position."""
    start, stop = 0 if key.start is None else key.start, key.stop
    if key.step not in (None, 1) or not all(
        type(bound) is int for bound in (start, 0 if stop is None else stop)
    ):
        raise Unsupported("a slice of labels, or with a step")
    if start < 0 or (stop is not None and stop < 0):
        start, stop, _ = key.indices(len(owner))
    return start, None if stop is None else max(stop - start, 0)


def labels_of(value: Any) -> list[Hashable]:
    """The labels that an argument of ``pivot_table`` names."""
    if value is None:
        return []
    labels = value if type(value) is list else [value]
    if not all(is_label(label) for label in labels):
        raise Unsupported("something that is not a label")
    return labels


def numbers_of(rows: Rows, columns: dict[Hashable, Expr]) -> dict[Hashable, Expr]:
    """``columns`` as numbers, with true and false as 1 and 0."""
    out = {}
    for label, expr in columns.items():
        dtype = dtype_of(rows, expr)
        if dtype.to_pandas_dtype() == np.bool_:
            expr = expr.cast(np.dtype("float64"))
        elif not holds_numbers(dtype):
            raise Unsupported("a column that is not numbers")
        out[label] = expr
    return out


def as_list(value: Any) -> list[Any]:
    return list(value) if isinstance(value, list) else [value]


def masked_dtype(dtype: np.dtype) -> Any:
    """The type with a mask that holds the same integers or booleans."""
    return pandas_dtype(
        "boolean"
        if dtype.kind == "b"
        else str(dtype).replace("i", "I", 1)
        if dtype.kind == "i"
        else str(dtype).replace("ui", "UI", 1)
    )


def split_missing(rows: Rows, keys: dict[str, Expr]) -> dict[str, Expr]:
    """``keys`` with those that may be missing as a flag and a filled value."""
    out: dict[str, Expr] = {}
    for name, expr in keys.items():
        lazy = dtype_of(rows, expr)
        dtype = lazy.to_pandas_dtype()
        if not may_miss(lazy):
            out[name] = expr
            continue
        kind = getattr(dtype, "kind", "O")
        filler: Any
        if isinstance(dtype, CategoricalDtype) and len(dtype.categories):
            filler = dtype.categories[0]  # nothing else can be stored
        elif lazy.is_string() and dtype != object:
            filler = ""
        elif kind == "M":
            filler = Timestamp(0, tz=getattr(dtype, "tz", None))
        elif kind == "m":
            filler = Timedelta(0)
        elif kind == "b":
            filler = False
        elif kind in "iu" or (kind == "f" and not isinstance(dtype, ArrowDtype)):
            filler = 0
        else:
            # Arrow's floats have both NaN and missing values
            raise Unsupported("dropna=False with keys that may be missing")
        out[f"{_MISSING}{name}"] = expr.is_null()
        out[name] = expr.fill_null(filler)
    return out


def count_rows(rows: Rows, by: dict[str, Expr]) -> LazyDataFrame:
    """How many rows have each combination of the values ``by``, as ``count``."""
    # not a count of a key, which may be long text
    keys = rows.reading(by.values()).select(
        *(as_output(expr, name) for name, expr in by.items()), lit(1).alias("one")
    )
    return keys.group_by(*by).agg(col("one").count().alias("count"))


def with_every_category(
    counts: LazyDataFrame, name: str, dtype: CategoricalDtype
) -> LazyDataFrame:
    """The counts of each category in the order of the type, also of none."""
    level = DataFrame({name: Series(dtype.categories, dtype=dtype)})
    out = level.lazy().join(counts, on=name, how="left").sort(name)  # type: ignore[no-untyped-call]
    count = col("count").fill_null(0).cast(np.dtype("int64"))
    return out.select(col(name), count.alias("count"))


def join_missing(
    ldf: LazyDataFrame, keys: dict[str, Expr], rows: Rows, stored: dict[str, Expr]
) -> LazyDataFrame:
    """Undo ``split_missing`` on the columns of a result."""
    out = []
    for name in ldf.columns:
        if name.startswith(_MISSING):
            continue
        expr = col(name)
        if f"{_MISSING}{name}" in keys:
            dtype = dtype_of(rows, stored[name]).to_pandas_dtype()
            missing = when(col(f"{_MISSING}{name}")).then(missing_value(dtype))
            expr = missing.otherwise(expr).cast(dtype).alias(name)
        out.append(expr)
    return ldf.select(*out)


# a flag for a missing key has the name of the key after this
_MISSING = "no "


FLOAT64 = np.dtype("float64")


# entries of a dict given to ``Series.map`` that become one expression
MAX_MAPPED = 32


# values given to ``Series.isin`` that are compared, not joined
MAX_LISTED = 32
