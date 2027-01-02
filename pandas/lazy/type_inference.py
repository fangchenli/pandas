"""
Type inference over IR expression nodes.

This module sits *above* both :mod:`pandas.lazy.types` (the type lattice:
``LazyDtype`` / ``Schema``) and :mod:`pandas.lazy.ir` (the expression nodes),
and depends on both. Keeping it separate is what lets ``types`` stay a
dependency-free foundation: ``ir`` refers to ``types`` for annotations, and the
inference dispatch that needs to know about concrete IR node classes lives here
instead of inside ``types`` — so there is no ``types`` <-> ``ir`` import cycle.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from datetime import date
from decimal import Decimal
import functools
from typing import (
    TYPE_CHECKING,
    Any,
)
import weakref

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas._libs import (
    NaT,
    missing as libmissing,
)

from pandas.lazy.backends import domain
from pandas.lazy.backends.grouped import ELEMENT_INTERPOLATIONS
from pandas.lazy.expr_props import child_nodes
from pandas.lazy.ir import (
    Alias,
    Call,
    Cast,
    FieldRef,
    IRNode,
    Literal,
    unaliased,
)
from pandas.lazy.types import (
    LazyDtype,
    ObjectKind,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )
    from datetime import tzinfo

    from pandas._typing import (
        Dtype,
        TimeUnit,
    )

    from pandas.lazy.types import Schema


# Whether aggregates are being typed per group (a group-by or window) rather
# than over the whole column (a ``select``). Eager gives different dtypes: a
# grouped aggregate of a masked column is masked (``Int64``, ``Float64``),
# while a whole-column one is a NumPy scalar broadcast as NumPy.
_GROUPED = ContextVar("lazy_grouped_aggregates", default=False)


@contextmanager
def grouped_aggregates() -> Iterator[None]:
    """Type the aggregates inferred in this block as grouped ones."""
    token = _GROUPED.set(True)
    try:
        yield
    finally:
        _GROUPED.reset(token)


def _scalar_agg_dtype(grouped: LazyDtype) -> LazyDtype:
    """The dtype of a whole-column aggregate: the grouped aggregate's, so a
    masked or Arrow column gives a masked or Arrow one. (Eager reduces to
    a Python or NumPy scalar and the column made of it is a NumPy one.)"""
    return grouped


# A schema keeps the types of so many calls over its columns. The helpers below
# (``_arrow_operand``, ``_na_operand``, ``_operand_dtypes``) each infer a node's
# operands again, so without it the work doubles or triples per level of nesting
# (TPC-H q19's predicate: 6,300 inferences and 9 ms for 28 calls), and the
# optimizer asks again after each pass.
_CALLS_MAX = 4096


def infer_expr_dtype(node: IRNode, schema: Schema) -> LazyDtype:
    """Infer output dtype of an IR node."""
    if isinstance(node, Alias):
        node = unaliased(node)
    if isinstance(node, FieldRef):
        return schema[node.name]
    if not isinstance(node, Call):
        return _infer_expr_dtype(node, schema)
    known = schema.call_dtypes
    key = id(node), _GROUPED.get()
    found = known.get(key)
    # (another call may have got the id of one that is gone)
    if found is not None and found[0]() is node:
        return found[1]
    dtype = _infer_call_dtype(node, schema)
    if len(known) >= _CALLS_MAX:
        known.clear()
    known[key] = weakref.ref(node), dtype
    return dtype


def _infer_expr_dtype(node: IRNode, schema: Schema) -> LazyDtype:
    if isinstance(node, Literal):
        if node.dtype:
            return node.dtype
        # Infer from Python value
        if isinstance(node.value, bool):
            return LazyDtype("boolean", np.dtype("bool"), None, False)
        elif isinstance(node.value, int):
            return LazyDtype("numeric", np.dtype("int64"), None, False)
        elif isinstance(node.value, float):
            return LazyDtype("numeric", np.dtype("float64"), None, False)
        elif isinstance(node.value, str):
            return LazyDtype("string", None, None, False)
        elif isinstance(node.value, (np.datetime64, np.timedelta64)):
            return LazyDtype.from_pandas_dtype(node.value.dtype)
        else:
            import pandas as pd

            if isinstance(node.value, pd.Timestamp) and node.value.tz is None:
                return LazyDtype(
                    "datetime", np.dtype(f"M8[{node.value.unit}]"), None, False
                )
            if isinstance(node.value, pd.Timestamp) and node.value.tz is not None:
                zoned = pd.DatetimeTZDtype(node.value.unit, node.value.tz)
                return LazyDtype.from_pandas_dtype(zoned)
            if isinstance(node.value, pd.Timedelta):
                return LazyDtype(
                    "object", np.dtype(f"m8[{node.value.unit}]"), None, False
                )
            return replace(_OBJECT, nullable=False, objects=kind_of_object(node.value))

    elif isinstance(node, Cast):
        target = _cast_target(node.target_dtype)
        if target.nullable or _is_numpy_number(target, "biu"):
            return target
        # a missing value stays missing, as a text or a time
        source = infer_expr_dtype(node.arg, schema)
        may_miss = source.nullable or source.category == "object"
        if _is_numpy_number(target, "mM"):
            may_miss = may_miss or source.is_string()
        else:
            # (columns of times are not marked)
            may_miss = may_miss or _is_numpy_number(source, "mM")
        return target.with_nullable(True) if may_miss else target

    else:
        return LazyDtype("object", np.dtype("object"), None, True)


def is_value_dependent(node: IRNode, schema: Schema) -> bool:
    """
    True if a value in one row can make ``node`` raise, or change the type of
    the whole result: a cast of a text or of a missing value to integers, NumPy
    integers divided by zero.

    Such an expression must not see a row that an earlier filter or join drops.
    """
    if isinstance(node, Cast):
        source, target = (
            infer_expr_dtype(node.arg, schema),
            _cast_target(node.target_dtype),
        )
        if not (target.is_string() or _cast_takes_any_value(source, target)):
            return True
    elif isinstance(node, Call):
        if node.function in ("floor_divide", "modulo", "power"):
            if _depends_on_second_operand(node, schema):
                return True
    children = child_nodes(node)
    return children is None or any(is_value_dependent(c, schema) for c in children)


_NUMBERS_OF_TEXT = (
    "str_len",
    "str_len_bytes",
    "str_find",
    "str_rfind",
    "str_count",
)


def may_miss_by_value(node: IRNode, schema: Schema) -> bool:
    """
    True if ``node`` divides NumPy integers by a column (or by 0): it is planned as
    an integer, and float64 with a missing value once a row has 0 // 0 or x % 0. So is
    a number read off a time or a text, which may be missing (the plan does not look),
    or computed over the rows of an equal key, which may be missing too.
    """
    nodes = [node]
    while nodes:
        part = nodes.pop()
        if isinstance(part, Call) and _call_may_miss(part, schema):
            return True
        children = child_nodes(part)
        if children is None:
            return True
        nodes += children
    return False


def _call_may_miss(call: Call, schema: Schema) -> bool:
    if call.function in ("floor_divide", "modulo"):
        return _depends_on_second_operand(call, schema) or _reads_a_time(call, schema)
    if call.function.startswith("dt_"):
        return _reads_a_time(call, schema)
    if call.function in _NUMBERS_OF_TEXT:
        result = infer_expr_dtype(call, schema)
        return _is_numpy_number(result, "iu") and not result.nullable
    if call.function == "window":
        # (a row whose key is missing belongs to no partition)
        for key in call.kwargs.get("partition_by") or ():
            of_key = infer_expr_dtype(key, schema)
            if of_key.nullable or not _is_numpy_number(of_key, "biu"):
                return _is_numpy_number(infer_expr_dtype(call, schema), "biu")
    return False


def _reads_a_time(node: Call, schema: Schema) -> bool:
    from pandas import DatetimeTZDtype

    first = infer_expr_dtype(node.args[0], schema)
    return _is_numpy_number(first, "mM") or isinstance(
        first.pandas_dtype, DatetimeTZDtype
    )


def _is_numpy_number(dtype: LazyDtype, kinds: str) -> bool:
    return (
        dtype.arrow_type is None
        and dtype.numpy_dtype is not None
        and np.dtype(dtype.numpy_dtype).kind in kinds
    )


def _cast_takes_any_value(source: LazyDtype, target: LazyDtype) -> bool:
    if _is_numpy_number(source, "biu") and not source.nullable:
        return _is_numpy_number(target, "biuf")
    return _is_numpy_number(source, "f") and _is_numpy_number(target, "f")


def _depends_on_second_operand(node: Call, schema: Schema) -> bool:
    """Whether a zero divisor or a negative exponent matters: for integers,
    unless the operand is a literal that is neither."""
    second = node.args[1]
    if isinstance(second, Literal) and isinstance(second.value, (int, float)):
        if second.value > 0 or (second.value and node.function != "power"):
            return False
    result = infer_expr_dtype(node, schema)
    if node.function == "power":
        return not _is_numpy_number(result, "f")
    # a masked integer divided by zero is 0, an Arrow one is missing
    return _is_numpy_number(result, "biu") and not result.nullable


def _cast_target(target: LazyDtype | Dtype) -> LazyDtype:
    """The dtype a cast names: a LazyDtype, a pandas dtype, or what eager
    ``astype`` takes for one (``"string"``, ``int``, ``"int64[pyarrow]"``)."""
    if isinstance(target, LazyDtype):
        return target
    if isinstance(target, str):
        # a name always resolves alike; pandas_dtype of one costs ~10 us, and a
        # plan of many casts is inferred many times (ClickBench q30: 90 casts,
        # ~700 a plan)
        return _named_cast_target(target)
    return _resolve_cast_target(target)


@functools.lru_cache(maxsize=256)
def _named_cast_target(target: str) -> LazyDtype:
    return _resolve_cast_target(target)


def _resolve_cast_target(target: Dtype) -> LazyDtype:
    from pandas.core.dtypes.common import pandas_dtype

    from pandas import CategoricalDtype

    try:
        dtype = pandas_dtype(target)
    except TypeError:
        return LazyDtype("object", np.dtype("object"), None, True)
    if isinstance(dtype, CategoricalDtype) and dtype.categories is None:
        # ``"category"``: the categories would be whatever values the
        # column holds, which no plan can name
        return LazyDtype("object", np.dtype("object"), None, True)
    return LazyDtype.from_pandas_dtype(dtype)


def _arrow_operand(node: Call, schema: Schema, temporal: bool = False) -> bool:
    """Whether any non-literal operand is a genuine ArrowDtype (non-string).

    Storage decides: an operation over an ``ArrowDtype`` column runs in Arrow
    and, like eager pandas, returns an ``ArrowDtype`` result. String columns
    are excluded: pandas' default ``str`` returns NumPy bools/ints from its
    comparisons and predicates. With ``temporal``, ArrowDtype timestamp,
    duration and date operands count too.
    """
    for arg in node.args:
        if isinstance(arg, Literal):
            continue
        at = infer_expr_dtype(arg, schema).arrow_type
        if at is None or pa.types.is_dictionary(at):
            continue
        if pa.types.is_integer(at) or pa.types.is_floating(at):
            return True
        if pa.types.is_boolean(at) or pa.types.is_decimal(at):
            return True
        if temporal and (
            pa.types.is_timestamp(at)
            or pa.types.is_duration(at)
            or pa.types.is_date(at)
        ):
            return True
    return False


def _is_arrow_string(dtype: LazyDtype) -> bool:
    """An ArrowDtype string column (``string`` or ``large_string``)."""
    return dtype.is_string() and dtype.na_semantics == "arrow"


def _operand_dtypes(node: Call, schema: Schema) -> list[LazyDtype]:
    return [
        infer_expr_dtype(arg, schema)
        for arg in node.args
        if not isinstance(arg, Literal)
    ]


def _arrow_string_operand(node: Call, schema: Schema) -> bool:
    """Whether a non-literal operand is an ArrowDtype string column, or a
    ``string[pyarrow]`` one (whose comparisons are ``bool[pyarrow]`` in
    eager, unlike its predicates)."""
    return any(
        _is_arrow_string(d)
        or (d.is_string() and d.na_semantics == "na" and d.arrow_type is not None)
        for d in _operand_dtypes(node, schema)
    )


def _na_operand(node: Call, schema: Schema) -> bool:
    """Whether a non-literal operand has pandas NA semantics (masked or
    ``string``): eager's result is then masked too."""
    return any(d.na_semantics == "na" for d in _operand_dtypes(node, schema))


def _masked_bool() -> LazyDtype:
    """Eager's ``boolean``."""
    return LazyDtype("boolean", np.dtype("bool"), None, True, "na")


def _unified_value_dtype(dtypes: list[LazyDtype]) -> LazyDtype | None:
    """The common dtype of numeric/boolean values that eager would combine
    (``where``/``fillna``): NumPy promotion, ArrowDtype when any value is Arrow, a
    nullable type when any is one. None when the values are not all NumPy-typed
    numerics/booleans."""
    if not dtypes or any(
        d.category not in ("numeric", "boolean") or d.numpy_dtype is None
        for d in dtypes
    ):
        return None
    arrow = any(
        d.arrow_type is not None and not pa.types.is_dictionary(d.arrow_type)
        for d in dtypes
    )
    np_dtype = np.result_type(*(d.numpy_dtype for d in dtypes))
    category = "boolean" if np_dtype.kind == "b" else "numeric"
    return LazyDtype(
        category,
        np_dtype,
        pa.from_numpy_dtype(np_dtype) if arrow else None,
        True,
        "na" if not arrow and any(d.na_semantics == "na" for d in dtypes) else None,
    )


def _numpy_arith_dtype(
    args: tuple[IRNode, ...], dtypes: list[LazyDtype]
) -> np.dtype | None:
    """NumPy's result dtype for arithmetic on NumPy/masked numeric operands.

    A Python int/float literal is weak (NEP 50): ``int8 * 2`` stays int8 and
    ``float32 + 1.5`` float32, which masked arrays follow as well. None when
    an operand is not a NumPy bool/int/float (temporal, object, string).
    """
    strong = []
    weak = []
    for arg, d in zip(args, dtypes, strict=False):
        if (
            isinstance(arg, Literal)
            and arg.dtype is None
            and isinstance(arg.value, (int, float))
            and not isinstance(arg.value, bool)
        ):
            weak.append(arg.value)
        elif (
            d.category in ("numeric", "boolean")
            and d.numpy_dtype is not None
            and np.dtype(d.numpy_dtype).kind in "biuf"
        ):
            strong.append(np.dtype(d.numpy_dtype))
        else:
            return None
    if not strong:
        return None
    return np.result_type(*strong, *weak)


def _temporal_kind(dt: LazyDtype) -> str | None:
    """``"M"`` (datetime), ``"m"`` (timedelta) or None."""
    at = dt.arrow_type
    if at is not None:
        if pa.types.is_timestamp(at) or pa.types.is_date(at):
            return "M"
        if pa.types.is_duration(at):
            return "m"
        return None
    if dt.numpy_dtype is not None and dt.numpy_dtype.kind in "mM":
        return dt.numpy_dtype.kind
    return "M" if dt.category == "datetime" else None


def _temporal_unit(dt: LazyDtype) -> TimeUnit:
    at = dt.arrow_type
    if at is not None and hasattr(at, "unit") and at.unit in ("s", "ms", "us", "ns"):
        return at.unit
    if dt.numpy_dtype is not None and dt.numpy_dtype.kind in "mM":
        return np.datetime_data(dt.numpy_dtype)[0]  # type: ignore[return-value]
    if _is_zoned(dt):
        return dt.pandas_dtype.unit
    return "ns"


_UNIT_RANK = {"s": 0, "ms": 1, "us": 2, "ns": 3}


def _with_unit(dt: LazyDtype, unit: TimeUnit) -> LazyDtype:
    """The type of times or durations ``dt`` in ``unit``."""
    import pandas as pd

    if _temporal_unit(dt) == unit:
        return dt
    if _is_zoned(dt):
        return replace(dt, pandas_dtype=pd.DatetimeTZDtype(unit, dt.pandas_dtype.tz))
    if dt.arrow_type is not None:
        if pa.types.is_timestamp(dt.arrow_type):
            return replace(dt, arrow_type=pa.timestamp(unit, dt.arrow_type.tz))
        if pa.types.is_duration(dt.arrow_type):
            return replace(dt, arrow_type=pa.duration(unit))
        return dt
    if dt.numpy_dtype is None:
        return dt
    return replace(dt, numpy_dtype=np.dtype(f"{dt.numpy_dtype.kind}8[{unit}]"))


def _unit_of_values(result: LazyDtype, nodes: list[IRNode], schema: Schema) -> TimeUnit:
    """The unit of times taken from ``nodes``: the finest of the columns, or of a
    constant that has a fraction of it."""
    finest = _temporal_unit(result)
    for node in nodes:
        unit = _temporal_unit(infer_expr_dtype(node, schema))
        if _UNIT_RANK[unit] <= _UNIT_RANK[finest]:
            continue
        value: Any = node.value if isinstance(node, Literal) else None
        if not hasattr(value, "as_unit") or value.as_unit(finest) != value:
            finest = unit
    return finest


def _temporal_arith_dtype(func: str, dtypes: list[LazyDtype]) -> LazyDtype | None:
    """Result dtype of ``+ - * //`` with a datetime/timedelta operand, as eager
    pandas gives it (Arrow when any operand is Arrow-backed); None when no
    operand is temporal."""
    kinds = [_temporal_kind(d) for d in dtypes]
    if not any(kinds):
        return None
    if func == "subtract" and kinds.count("M") == 2:
        kind = "m"
    elif "M" in kinds:
        kind = "M"
    else:
        kind = "m"
    temporal = [d for d, k in zip(dtypes, kinds, strict=True) if k]
    if func == "floor_divide" and kinds == ["m", "m"]:
        # how many times one duration fits in the other: a number (int64,
        # float64 where a NaT may be; Arrow: double), as eager gives it
        if any(d.arrow_type is not None for d in dtypes):
            return LazyDtype("numeric", None, pa.float64(), True)
        if any(d.nullable for d in dtypes):
            return _NULLABLE_FLOAT
        return LazyDtype("numeric", np.dtype("int64"), None, False)
    unit = max((_temporal_unit(d) for d in temporal), key=_UNIT_RANK.__getitem__)
    arrow = any(d.arrow_type is not None for d in dtypes)
    nullable = any(d.nullable for d in dtypes) or arrow
    if kind == "M":
        tz = next(
            (
                d.arrow_type.tz
                for d in temporal
                if d.arrow_type is not None and pa.types.is_timestamp(d.arrow_type)
            ),
            None,
        )
        if arrow:
            return LazyDtype("datetime", None, pa.timestamp(unit, tz), True)
        datetimes = [d for d in temporal if _temporal_kind(d) == "M"]
        return LazyDtype("datetime", datetimes[0].numpy_dtype, None, nullable)
    if arrow:
        return LazyDtype("object", np.dtype("object"), pa.duration(unit), True)
    return LazyDtype("object", np.dtype(f"m8[{unit}]"), None, nullable)


def zone_of_type(dtype: LazyDtype | None) -> tzinfo | str | None:
    """The zone of a type of times, NumPy or Arrow; None for all other types."""
    if dtype is None:
        return None
    if _is_zoned(dtype):
        return dtype.pandas_dtype.tz
    if dtype.arrow_type is not None and pa.types.is_timestamp(dtype.arrow_type):
        return dtype.arrow_type.tz
    return None


def _is_zoned(dtype: LazyDtype) -> bool:
    """Whether ``dtype`` is a timezone-aware pandas datetime."""
    import pandas as pd

    return isinstance(dtype.pandas_dtype, pd.DatetimeTZDtype)


def _zoned_arith_dtype(func: str, dtypes: list[LazyDtype]) -> LazyDtype | None:
    """Result dtype of ``+`` / ``-`` with a timezone-aware datetime
    operand: the difference of two is a timedelta, anything else keeps the
    zoned dtype, in the finer unit. None when no operand is zoned."""
    zoned = [d for d in dtypes if _is_zoned(d)]
    if not zoned or func not in ("add", "subtract"):
        return None
    units = [_temporal_unit(d) for d in dtypes if _temporal_kind(d) or _is_zoned(d)]
    unit = max(units, key=_UNIT_RANK.__getitem__)
    if func == "subtract" and len(zoned) == 2:
        return LazyDtype("object", np.dtype(f"m8[{unit}]"), None, True)
    return _with_unit(zoned[0], unit)


_RANK_FUNCS = frozenset({"rank", "dense_rank"})


def _rank_storage(dtype: LazyDtype) -> str:
    """How eager ranks a column of ``dtype``: "arrow", "masked" or "numpy".

    ``str`` and a categorical rank to float64; ``string[pyarrow]`` ranks to
    Float64 and ``string[python]`` to float64 (handled by the caller).
    """
    if dtype.na_semantics == "arrow":
        return "arrow"
    if dtype.na_semantics == "na" and not dtype.is_string():
        return "masked"
    return "numpy"


_OBJECT = LazyDtype("object", np.dtype("object"), None, True)
_NUMPY_BOOL = LazyDtype("boolean", np.dtype("bool"), None, False)
_NULLABLE_FLOAT = LazyDtype("numeric", np.dtype("float64"), None, True)

_COMPARISONS = frozenset(
    {"equal", "not_equal", "less", "less_equal", "greater", "greater_equal"}
)


def _first_arg(node: Call, schema: Schema) -> LazyDtype | None:
    return infer_expr_dtype(node.args[0], schema) if node.args else None


# any / all of text: eager answers for ``str`` and object columns (Python
# truth of a string), for a masked string only when grouped, and raises for
# an Arrow one
TEXT_TRUTH_MESSAGE = "{function}: a text column has no truth value"


def _dtype_isin(node: Call, schema: Schema) -> LazyDtype:
    """isin: a boolean mask in the column's storage (``bool[pyarrow]`` for
    an Arrow column, ``boolean`` for a masked one, NumPy otherwise). Eager
    gives a NumPy mask for an Arrow column and for a masked string one."""
    dtypes = _operand_dtypes(node, schema)
    if not dtypes:
        return _NUMPY_BOOL
    column = dtypes[0]
    if column.na_semantics == "na":
        return _masked_bool()
    if column.na_semantics == "arrow":
        return LazyDtype("boolean", np.dtype("bool"), pa.bool_(), True)
    return _NUMPY_BOOL


def _dtype_numpy_bool(node: Call, schema: Schema) -> LazyDtype:
    # isin: a NumPy boolean mask whatever the operand's storage (eager
    # ``Series.isin``); is_null / is_not_null likewise
    return _NUMPY_BOOL


def operand_kind(dtype: LazyDtype) -> str:
    """The operand kind of a column type (see ``backends.domain``)."""

    if dtype.is_string():
        return domain.TEXT
    if dtype.arrow_type is not None:
        return domain.arrow_kind(dtype.arrow_type)
    if dtype.numpy_dtype is None:
        return domain.OTHER
    return domain._NUMPY_KINDS.get(np.dtype(dtype.numpy_dtype).kind, domain.OTHER)


def _dtype_comparison(node: Call, schema: Schema) -> LazyDtype:
    """Comparisons and logical operators."""
    comparison = node.function in _COMPARISONS
    if node.function == "invert" and node.args:
        operand = infer_expr_dtype(node.args[0], schema)
        if operand_kind(operand) == "int":
            # ``~`` of integers flips their bits
            return operand
    # an ArrowDtype timestamp compared with a NumPy datetime is
    # bool[pyarrow] in eager, as for numerics
    if _arrow_operand(node, schema, temporal=comparison) or (
        comparison and _arrow_string_operand(node, schema)
    ):
        return LazyDtype("boolean", np.dtype("bool"), pa.bool_(), True)
    if _na_operand(node, schema):
        return _masked_bool()
    return _NUMPY_BOOL


def _dtype_of_operand_or_float(node: Call, schema: Schema) -> LazyDtype:
    """negate, abs and the cumulative functions keep their operand's type."""
    return _first_arg(node, schema) or _NULLABLE_FLOAT


def _beside_a_value(node: Call, schema: Schema) -> Call:
    """``node`` with a missing constant beside a nullable, Arrow or text column
    replaced by the column: the result is missing, in the type of one with values."""
    from pandas import NA

    for i, arg in enumerate(node.args):
        if isinstance(arg, Literal) and (arg.value is None or arg.value is NA):
            other = node.args[1 - i] if len(node.args) == 2 else arg
            dtype = infer_expr_dtype(other, schema)
            if dtype.na_semantics in ("na", "arrow") or dtype.is_string():
                return replace(node, args=(other, other))
    return node


def _dtype_divide(node: Call, schema: Schema) -> LazyDtype:
    """Division always returns float."""
    node = _beside_a_value(node, schema)
    if _arrow_operand(node, schema):
        return LazyDtype("numeric", np.dtype("float64"), pa.float64(), True)
    dtypes = [infer_expr_dtype(a, schema) for a in node.args]
    if any(d.arrow_type is None and d.numpy_dtype == object for d in dtypes):
        # Python objects divide to objects (decimals to a Decimal)
        return _OBJECT
    # float32 / 2 stays float32 (NEP 50); ints divide to float64
    np_dt = _numpy_arith_dtype(node.args, dtypes)
    width = np_dt if np_dt is not None and np_dt.kind == "f" else np.dtype("float64")
    return LazyDtype(
        "numeric", width, None, True, "na" if _na_operand(node, schema) else None
    )


def _dtype_arithmetic(node: Call, schema: Schema) -> LazyDtype | None:
    """Arithmetic operators that keep the wider operand type."""
    if not node.args:
        return None
    node = _beside_a_value(node, schema)
    left_dtype = infer_expr_dtype(node.args[0], schema)
    right_dtype = (
        infer_expr_dtype(node.args[1], schema) if len(node.args) > 1 else left_dtype
    )
    zoned = _zoned_arith_dtype(node.function, [left_dtype, right_dtype])
    if zoned is not None:
        return zoned
    temporal = _temporal_arith_dtype(node.function, [left_dtype, right_dtype])
    if temporal is not None:
        return temporal
    if node.function in ("add", "multiply"):
        # text joined to text, or repeated: the column's own string dtype
        for operand, arg in zip((left_dtype, right_dtype), node.args, strict=False):
            if operand.is_string() and not isinstance(arg, Literal):
                return operand
        if (
            node.function == "multiply"
            and any(
                isinstance(a, Literal) and isinstance(a.value, str) for a in node.args
            )
            and _arrow_operand(node, schema)
        ):
            # an Arrow integer column times a text literal
            return LazyDtype("string", None, pa.string(), True, "arrow")

    decimals = _decimal_arith_dtype(node, [left_dtype, right_dtype])
    if decimals is not None:
        return decimals
    if any(
        d.arrow_type is None and d.numpy_dtype == np.dtype("object")
        for d in (left_dtype, right_dtype)
    ):
        # eager arithmetic on an object column stays object
        return _OBJECT
    arrow = _arrow_operand(node, schema)
    if not arrow:
        np_dtype = _numpy_arith_dtype(node.args, [left_dtype, right_dtype])
        if np_dtype is not None:
            nullable = (
                np_dtype.kind == "f" or left_dtype.nullable or right_dtype.nullable
            )
            category = "boolean" if np_dtype.kind == "b" else "numeric"
            return LazyDtype(
                category,
                np_dtype,
                None,
                nullable,
                "na" if _na_operand(node, schema) else None,
            )
    # If either is float, result is float
    if any(
        d.numpy_dtype is not None and np.issubdtype(d.numpy_dtype, np.floating)
        for d in (left_dtype, right_dtype)
    ):
        return LazyDtype(
            "numeric", np.dtype("float64"), pa.float64() if arrow else None, True
        )

    # Both are integer-like
    nullable = left_dtype.nullable or right_dtype.nullable or arrow
    return LazyDtype(
        "numeric", np.dtype("int64"), pa.int64() if arrow else None, nullable
    )


def _decimal_arith_dtype(node: Call, dtypes: list[LazyDtype]) -> LazyDtype | None:
    """The type of a sum, difference or product with an Arrow decimal: Arrow's, which
    has the digits of any result. None for other operands."""
    if node.function not in ("add", "subtract", "multiply") or len(node.args) != 2:
        return None
    kinds = []
    for arg, dtype in zip(node.args, dtypes, strict=True):
        if isinstance(arg, Literal):
            if type(arg.value) is not int and not isinstance(arg.value, Decimal):
                return None
            try:
                kinds.append(pa.scalar(arg.value).type)
            except (pa.ArrowInvalid, OverflowError):
                return None
        elif dtype.arrow_type is None:
            return None
        else:
            kinds.append(dtype.arrow_type)
    of = [dtype for dtype in dtypes if _is_arrow_decimal(dtype)]
    if not of or not all(
        pa.types.is_decimal(k) or pa.types.is_integer(k) for k in kinds
    ):
        return None
    try:
        result = pc.call_function(node.function, [pa.nulls(0, k) for k in kinds]).type
    except (pa.ArrowInvalid, pa.ArrowNotImplementedError):
        return None  # (more digits than a decimal has: the run raises)
    return replace(of[0], arrow_type=result, nullable=True, objects=None)


def _is_arrow_decimal(dtype: LazyDtype) -> bool:
    return dtype.arrow_type is not None and pa.types.is_decimal(dtype.arrow_type)


def _dtype_string_to_string(node: Call, schema: Schema) -> LazyDtype:
    """String functions that return strings: the column's own string dtype;
    a categorical's (or an object column's) is object, as eager's
    element-wise methods give."""
    inner = _first_arg(node, schema)
    if inner is None or (
        inner.arrow_type is not None and pa.types.is_dictionary(inner.arrow_type)
    ):
        return _OBJECT
    if inner.is_string():
        return replace(inner, nullable=True)
    if inner.arrow_type is None and inner.numpy_dtype == np.dtype("object"):
        return _OBJECT
    return LazyDtype("string", None, None, True)


def _dtype_part_of_text(node: Call, schema: Schema) -> LazyDtype | None:
    """``str.get`` of a text or categorical column (not one of lists)."""
    inner = _first_arg(node, schema)
    if inner is None or not (
        inner.is_string()
        or (inner.arrow_type is not None and pa.types.is_dictionary(inner.arrow_type))
    ):
        return None
    return _dtype_string_to_string(node, schema)


# String functions that return non-strings. An ArrowDtype string gives
# Arrow results with nulls kept; ``string`` gives masked results
# (boolean / Int64); a ``str`` (or object) column gives NumPy results:
# predicates False for a missing value, and numbers float64 when the
# column has missing values, else int64.


def _dtype_string_to_int(node: Call, schema: Schema) -> LazyDtype:
    inner = _first_arg(node, schema)
    if inner is not None and _is_arrow_string(inner):
        int_type = (
            pa.int32()
            if node.function in {"str_len", "str_len_bytes", "str_count"}
            and pa.types.is_string(inner.arrow_type)
            else pa.int64()
        )
        return LazyDtype(
            "numeric", np.dtype(int_type.to_pandas_dtype()), int_type, True
        )
    if inner is not None and inner.na_semantics == "na":
        return LazyDtype("numeric", np.dtype("int64"), None, True, "na")
    if inner is None or inner.nullable:
        return _NULLABLE_FLOAT
    return LazyDtype("numeric", np.dtype("int64"), None, False)


def _dtype_string_to_bool(node: Call, schema: Schema) -> LazyDtype:
    inner = _first_arg(node, schema)
    if inner is not None and inner.category == "object":
        # an object column's missing rows stay missing
        return _OBJECT
    if inner is not None and _is_arrow_string(inner):
        return LazyDtype("boolean", np.dtype("bool"), pa.bool_(), True)
    if inner is not None and inner.na_semantics == "na":
        return _masked_bool()
    return _NUMPY_BOOL


def _dtype_of_logarithm(node: Call, schema: Schema) -> LazyDtype:
    """Roots, logarithms: floats as wide as they were, and float64 of others."""
    inner = _dtype_from_first_argument(node, schema)
    if inner.numpy_dtype is not None and inner.numpy_dtype.kind == "f":
        return replace(inner, nullable=True)
    return _dtype_divide(node, schema)


def _dtype_rounded_time(node: Call, schema: Schema) -> LazyDtype:
    """floor, ceil, round, normalize: the type of the times, and timestamps for
    ``datetime.date`` objects."""
    inner = _dtype_from_first_argument(node, schema)
    if inner.arrow_type is None and inner.numpy_dtype == np.dtype(object):
        if _is_zoned(inner):
            return inner
        return LazyDtype("datetime", np.dtype("datetime64[s]"), None, True)
    return inner


def _dtype_zone_changed(node: Call, schema: Schema) -> LazyDtype:
    """tz_convert, tz_localize: the times with the zone, in the same unit and
    storage."""
    import pandas as pd

    inner = _dtype_from_first_argument(node, schema)
    tz = node.kwargs["tz"]
    if inner.arrow_type is not None:
        times = pa.timestamp(getattr(inner.arrow_type, "unit", "us"), tz)
        return LazyDtype("datetime", None, times, True)
    unit: Any = "us"
    if _is_zoned(inner):
        unit = inner.pandas_dtype.unit
    elif inner.numpy_dtype is not None:
        unit = np.datetime_data(inner.numpy_dtype)[0]
    if tz is None:
        return LazyDtype("datetime", np.dtype(f"M8[{unit}]"), None, inner.nullable)
    zoned = LazyDtype.from_pandas_dtype(pd.DatetimeTZDtype(unit, tz))
    return zoned.with_nullable(inner.nullable)


def _dtype_datetime_component(node: Call, schema: Schema) -> LazyDtype:
    """year, month, ...: int64[pyarrow] for an Arrow timestamp, else NumPy
    int32 (float64 when the column holds NaT)."""
    inner = infer_expr_dtype(node.args[0], schema) if node.args else None
    if inner is not None and inner.arrow_type is not None:
        return LazyDtype("numeric", np.dtype("int64"), pa.int64(), True)
    times = inner is not None and (inner.category != "object" or _is_zoned(inner))
    if inner is not None and times and not inner.nullable:
        return LazyDtype("numeric", np.dtype("int32"), None, False)
    return LazyDtype("numeric", np.dtype("float64"), None, True)


def _dtype_datetime_flag(node: Call, schema: Schema) -> LazyDtype:
    inner = infer_expr_dtype(node.args[0], schema) if node.args else None
    if inner is not None and inner.arrow_type is not None:
        return LazyDtype("boolean", np.dtype("bool"), pa.bool_(), True)
    return LazyDtype("boolean", np.dtype("bool"), None, False)


def _dtype_date(node: Call, schema: Schema) -> LazyDtype:
    """dt.date: date32[pyarrow] for an Arrow timestamp, else an object
    column of ``datetime.date``."""
    inner = infer_expr_dtype(node.args[0], schema) if node.args else None
    if inner is not None and inner.arrow_type is not None:
        return LazyDtype("datetime", None, pa.date32(), True)
    return _OBJECT


def _number_kind(dtype: LazyDtype) -> str | None:
    """ "integer", "float" or None for the type of anything else."""
    kind = None if dtype.numpy_dtype is None else np.dtype(dtype.numpy_dtype).kind
    if kind is None or not dtype.is_numeric():
        return None
    return "float" if kind == "f" else "integer" if kind in "iu" else None


def _dtype_fill(node: Call, schema: Schema) -> LazyDtype:
    """fill_null and coalesce."""
    if not node.args:
        return _OBJECT
    first = infer_expr_dtype(node.args[0], schema)
    # filling from an ArrowDtype column gives an ArrowDtype result in
    # eager (``fillna(Series)`` takes the common dtype); a scalar
    # fill keeps the first argument's type
    columns = [
        infer_expr_dtype(a, schema) for a in node.args if not isinstance(a, Literal)
    ]
    if node.function == "coalesce" or (len(columns) > 1 and first.nullable):
        values = [infer_expr_dtype(a, schema) for a in node.args]
        if {_number_kind(d) for d in values} == {"integer", "float"}:
            # integers beside fractions are floats, as in ``when()``
            unified = _unified_value_dtype(values)
            if unified is not None and all(d.na_semantics == "na" for d in columns):
                unified = replace(unified, na_semantics="na")
            return unified or first
    if first.arrow_type is None and _arrow_operand(node, schema):
        unified = _unified_value_dtype(columns)
        if unified is not None:
            return unified
    # a scalar fill value of another kind is refused (eval._check_fill_value),
    # so the column keeps its type
    return first


def _dtype_window(node: Call, schema: Schema) -> LazyDtype:
    """A window function returns the type of its inner aggregation."""
    if not node.args:
        return _OBJECT
    inner_node = node.args[0]
    if (
        isinstance(inner_node, Call)
        and inner_node.function in _RANK_FUNCS
        and inner_node.args
        and node.kwargs.get("partition_by")
    ):
        # a grouped rank is float in eager, for every storage
        ranked = infer_expr_dtype(inner_node.args[0], schema)
        storage = _rank_storage(ranked)
        return LazyDtype(
            "numeric",
            np.dtype("float64"),
            pa.float64() if storage == "arrow" else None,
            True,
            "na" if storage == "masked" else None,
        )
    if isinstance(inner_node, Call) and inner_node.function in _RANK_FUNCS:
        return infer_expr_dtype(inner_node, schema)
    if isinstance(inner_node, Call) and inner_node.args:
        _refuse_category(
            inner_node.function, infer_expr_dtype(inner_node.args[0], schema)
        )
    with grouped_aggregates():
        return infer_expr_dtype(inner_node, schema)


_OF_NUMBERS = frozenset(
    {
        *("sum", "mean", "std", "var", "median", "quantile", "product"),
        *("cum_sum", "cum_mean", "cum_prod"),
    }
)


def _refuse_category(function: str, dtype: LazyDtype) -> None:
    """Raise for a window function that a categorical column has no answer for, as
    eager does: a sum, or the least of values without an order."""
    kind = dtype.categorical
    if kind is None:
        return
    if function in _OF_NUMBERS:
        raise TypeError(f"{function}: a categorical column has no such value")
    if function in ("min", "max", "cum_min", "cum_max") and not kind.ordered:
        raise TypeError(f"{function}: the categories have no order")


def _dtype_rank(node: Call, schema: Schema) -> LazyDtype | None:
    """eager Series.rank(method="min"/"dense"): an ArrowDtype column ranks
    to uint64[pyarrow] and a masked one to UInt64, string[pyarrow] to
    Float64, other columns to float64."""
    if not node.args:
        return None
    ranked = infer_expr_dtype(node.args[0], schema)
    storage = _rank_storage(ranked)
    average = node.kwargs.get("method") == "average"
    if storage == "arrow":
        if average:
            return LazyDtype("numeric", np.dtype("float64"), pa.float64(), True)
        return LazyDtype("numeric", np.dtype("uint64"), pa.uint64(), True)
    if storage == "masked":
        if average:
            return LazyDtype("numeric", np.dtype("float64"), None, True, "na")
        return LazyDtype("numeric", np.dtype("uint64"), None, True)
    if (
        ranked.is_string()
        and ranked.na_semantics == "na"
        and ranked.arrow_type is not None
    ):
        return LazyDtype("numeric", np.dtype("float64"), None, True, "na")
    return _NULLABLE_FLOAT


def _dtype_row_number(node: Call, schema: Schema) -> LazyDtype:
    return LazyDtype("numeric", np.dtype("int64"), None, False)


def _dtype_rolling(node: Call, schema: Schema) -> LazyDtype:
    """Rolling statistics are float64 in the column's storage (missing
    where a window is short). ``Series.rolling`` returns a NumPy float64
    column whatever the storage."""
    inner = _first_arg(node, schema)
    if inner is None or inner.pandas_dtype is not None or inner.is_string():
        return LazyDtype("numeric", np.dtype("float64"), None, True)
    return _in_storage("float64", pa.float64(), inner).with_nullable(True)


def _dtype_lag_lead(node: Call, schema: Schema) -> LazyDtype | None:
    if not node.args:
        return None
    inner = infer_expr_dtype(node.args[0], schema)
    np_dt = inner.numpy_dtype
    if (
        node.kwargs.get("default") is None
        and inner.is_numeric()
        and np_dt is not None
        and np.dtype(np_dt).kind in "iu"
        and not (
            inner.arrow_type is not None and pa.types.is_dictionary(inner.arrow_type)
        )
    ):
        # Eager lag/lead make an int result masked: a NumPy int keeps its
        # width (int8 -> Int8), Arrow and masked ints become Int64/UInt64.
        # A nullable int without an Arrow type is the masked output dtype.
        kind = np.dtype(np_dt).kind
        if inner.arrow_type is None and not inner.nullable:
            return LazyDtype("numeric", np.dtype(np_dt), None, True)
        return LazyDtype("numeric", np.dtype(f"{kind}8"), None, True)
    if (
        node.kwargs.get("default") is None
        and inner.is_numeric()
        and inner.arrow_type is None
        and np_dt is not None
        and np.dtype(np_dt).kind == "f"
    ):
        # eager's float lag/lead is masked: float32 -> Float32, but a
        # masked Float32 (or any Float64) -> Float64
        width = np.dtype(np_dt) if inner.na_semantics == "nan" else np.float64
        return LazyDtype("numeric", np.dtype(width), None, True, "na")
    if node.kwargs.get("default") is None:
        return _missing_in_numpy_bool(inner)
    return inner.after_introducing_nulls()


def _dtype_clip(node: Call, schema: Schema) -> LazyDtype:
    """clip: the column's type; an integer column clipped to a fractional
    bound becomes float64 in the column's storage (eager raises for a
    masked or Arrow integer column)."""
    inner = infer_expr_dtype(node.args[0], schema) if node.args else _OBJECT
    fractional = any(
        isinstance(bound, (float, np.floating)) and not float(bound).is_integer()
        for bound in (node.kwargs or {}).values()
    )
    integers = (
        inner.numpy_dtype is not None
        and inner.pandas_dtype is None
        and np.dtype(inner.numpy_dtype).kind in "iu"
    )
    if fractional and integers:
        return _in_storage("float64", pa.float64(), inner)
    return inner


def _dtype_split(node: Call, schema: Schema) -> LazyDtype:
    """str.split / rsplit: a list per row. An Arrow string column gives an
    Arrow list column, any other string column Python lists."""
    inner = infer_expr_dtype(node.args[0], schema) if node.args else _OBJECT
    if _is_arrow_string(inner):
        return LazyDtype("object", None, pa.list_(inner.arrow_type), True, "arrow")
    return _OBJECT


def _dtype_strftime(node: Call, schema: Schema) -> LazyDtype:
    """dt.strftime: text in the column's storage (an Arrow string for an
    Arrow timestamp, ``str`` otherwise)."""
    inner = infer_expr_dtype(node.args[0], schema) if node.args else _OBJECT
    if inner.arrow_type is not None:
        return LazyDtype("string", None, pa.string(), True, "arrow")
    return LazyDtype("string", None, pa.large_string(), True, "nan")


def _dtype_shift(node: Call, schema: Schema) -> LazyDtype:
    """shift, diff, pct_change.

    Positional shifts and differences introduce NaN/NA at the edges (the
    leading/trailing rows that have no neighbour), so the result is always
    nullable even when the input column is a non-nullable integer.
    Reporting non-nullable here would let the optimizer rewrite
    ``shift(x) - shift(x)`` to 0 and drop those introduced nulls.
    """
    if not node.args:
        return _OBJECT
    inner = infer_expr_dtype(node.args[0], schema)
    if inner.is_boolean() and (
        isinstance(node.kwargs.get("fill_value"), (bool, np.bool_))
        or node.kwargs.get("periods", 1) == 0
    ):
        # no gap, or a filled one: a bool column stays one
        return inner
    return _missing_in_numpy_bool(inner)


def _missing_in_numpy_bool(inner: LazyDtype) -> LazyDtype:
    """``inner`` once rows without a neighbour are missing. A NumPy bool
    column has no missing value: it becomes a masked ``boolean`` (eager
    makes it an object column of bools and NaN)."""
    if (
        inner.is_boolean()
        and inner.arrow_type is None
        and inner.na_semantics != "na"
        and inner.pandas_dtype is None
    ):
        return replace(_masked_bool(), object_in_eager=True)
    return inner.after_introducing_nulls()


def _dtype_diff(node: Call, schema: Schema) -> LazyDtype:
    """diff: the type of ``x - x.shift()``, so a datetime column gives a
    timedelta; nulls at the edges as for ``shift``."""
    if not node.args:
        return _OBJECT
    inner = infer_expr_dtype(node.args[0], schema)
    temporal = _zoned_arith_dtype("subtract", [inner, inner])
    if temporal is None:
        temporal = _temporal_arith_dtype("subtract", [inner, inner])
    # A NumPy int8 / int16 column's difference is float64, as every other
    # integer's (eager gives float32 for those two widths only).
    return _missing_in_numpy_bool(temporal or inner)


def _dtype_pct_change(node: Call, schema: Schema) -> LazyDtype:
    """pct_change is a float ratio whatever the column holds."""
    inner = _first_arg(node, schema)
    if (
        inner is not None
        and inner.numpy_dtype is not None
        and np.dtype(inner.numpy_dtype) == np.float32
    ):
        # a float32 column's ratio stays float32
        return inner.with_nullable(True)
    if inner is not None and inner.arrow_type is not None:
        return LazyDtype("numeric", np.dtype("float64"), pa.float64(), True)
    if inner is not None and inner.na_semantics == "na":
        return LazyDtype("numeric", np.dtype("float64"), None, True, "na")
    return _NULLABLE_FLOAT


def _dtype_cumulative(node: Call, schema: Schema) -> LazyDtype:
    """cum_sum / cum_prod keep the operand's type, a boolean counting as
    an integer; cum_mean is a float."""
    inner = _first_arg(node, schema)
    if inner is None:
        return _NULLABLE_FLOAT
    arrow = inner.arrow_type is not None
    if node.function == "cum_mean":
        if _temporal_kind(inner):
            return inner
        masked = not arrow and inner.na_semantics == "na"
        if arrow and pa.types.is_float32(inner.arrow_type):
            return inner
        return LazyDtype(
            "numeric",
            np.dtype("float64"),
            pa.float64() if arrow else None,
            True,
            "na" if masked else None,
        )
    if inner.is_boolean():
        return LazyDtype(
            "numeric",
            np.dtype("int64"),
            pa.int64() if arrow else None,
            inner.nullable,
            "na" if inner.nullable and not arrow else None,
        )
    kind = np.dtype(inner.numpy_dtype).kind if inner.numpy_dtype is not None else ""
    if not arrow and kind and kind in "iu" and not _temporal_kind(inner):
        # a NumPy or masked integer accumulates in 64 bits (an Arrow one
        # keeps its width)
        wide = np.dtype("uint64" if kind == "u" else "int64")
        return LazyDtype("numeric", wide, None, inner.nullable, inner.na_semantics)
    return inner


def _dtype_between(node: Call, schema: Schema) -> LazyDtype:
    """between: the type of a comparison of the column with a scalar (the
    bounds are scalars)."""
    return _dtype_comparison(Call("greater_equal", node.args[:1]), schema)


def _dtype_time(node: Call, schema: Schema) -> LazyDtype:
    """dt.time: time64[pyarrow] for an Arrow timestamp, else an object
    column of ``datetime.time``."""
    inner = _first_arg(node, schema)
    if (
        inner is not None
        and inner.arrow_type is not None
        and pa.types.is_timestamp(inner.arrow_type)
    ):
        unit = inner.arrow_type.unit
        return LazyDtype(
            "object",
            None,
            pa.time32(unit) if unit in ("s", "ms") else pa.time64(unit),
            True,
        )
    return _OBJECT


def _is_nan(node: IRNode) -> bool:
    value = node.value if isinstance(node, Literal) else None
    return isinstance(value, float) and value != value


def _dtype_case_when(node: Call, schema: Schema) -> LazyDtype:
    cases = node.kwargs.get("cases", ())
    otherwise_node = node.kwargs.get("otherwise")

    # the types of all values but the constant None, which is missing in theirs
    values = [v for _, v in cases]
    if otherwise_node:
        values.append(otherwise_node)
    known = [v for v in values if not (isinstance(v, Literal) and v.value is None)]
    value_types = [infer_expr_dtype(value_node, schema) for value_node in known]

    if not value_types:
        return _OBJECT

    first = value_types[0].categorical
    if first is not None and all(d.categorical == first for d in value_types):
        # every branch is the same categorical: so is the result
        return value_types[0].with_nullable(True)
    # numeric values are promoted together (int and float give float,
    # ArrowDtype if any value is Arrow); otherwise the first value's type
    result_dtype = _unified_value_dtype(value_types) or value_types[0]
    if result_dtype.na_semantics == "na" and any(map(_is_nan, known)):
        # (a nullable number beside the constant NaN is a float that may be NaN)
        result_dtype = LazyDtype("numeric", result_dtype.numpy_dtype, None, True)
    if all(_temporal_kind(d) or _is_zoned(d) for d in value_types):
        # (a constant takes the storage and the zone of a column)
        constant = [isinstance(node, Literal) for node in known]
        if not all(constant):
            result_dtype = value_types[constant.index(False)]
        unit = _unit_of_values(result_dtype, known, schema)
        result_dtype = _with_unit(result_dtype, unit)
    # missing where no condition holds and there is no otherwise, or where
    # the value taken may be missing
    nullable = (
        not otherwise_node
        or len(known) < len(values)
        or any(d.nullable for d in value_types)
    )
    if nullable and result_dtype.is_boolean() and result_dtype.arrow_type is None:
        # NumPy bools that are missing where no condition holds, or values of a
        # column that is one of objects in eager, are objects there
        if any(d.object_in_eager for d in value_types) or all(
            d.na_semantics == "nan" for d in value_types
        ):
            return replace(_masked_bool(), object_in_eager=True)
    return result_dtype.with_nullable(nullable)


def _in_storage(
    numpy_dtype: str, arrow_type: pa.DataType, like: LazyDtype
) -> LazyDtype:
    """A numeric dtype in the storage of ``like`` (Arrow, masked or NumPy;
    ``str`` and categorical columns count as NumPy, see
    ``LazyDtype.na_semantics``)."""
    if like.na_semantics == "arrow":
        return LazyDtype("numeric", np.dtype(numpy_dtype), arrow_type, True)
    if like.na_semantics == "na":
        return LazyDtype("numeric", np.dtype(numpy_dtype), None, True, "na")
    return LazyDtype("numeric", np.dtype(numpy_dtype), None, like.nullable)


def float_in_storage(like: LazyDtype) -> LazyDtype:
    """float64 that may be missing, in the storage of ``like``."""
    return replace(_in_storage("float64", pa.float64(), like), nullable=True)


def _dtype_truth_aggregate(node: Call, schema: Schema) -> LazyDtype:
    """``any`` / ``all``: a boolean in the column's storage (a NumPy one
    for strings and for temporal columns)."""
    arg = _operand_dtypes(node, schema)[0]
    if arg.is_string():
        raise TypeError(TEXT_TRUTH_MESSAGE.format(function=node.function))
    if _arrow_operand(node, schema, temporal=True):
        return LazyDtype("boolean", np.dtype("bool"), pa.bool_(), True)
    if arg.na_semantics == "na" and not arg.is_string():
        return _masked_bool()
    return _NUMPY_BOOL


def _dtype_aggregate(node: Call, schema: Schema) -> LazyDtype | None:
    """Aggregations; None for one this does not know and that has no
    argument."""
    return _grouped_aggregate_dtype(node, schema)


def _grouped_aggregate_dtype(node: Call, schema: Schema) -> LazyDtype | None:
    """The dtype of an aggregate in a group-by (the whole-column form is
    derived from it)."""
    function = node.function
    if function in {"n_unique", "nunique", "count_distinct"}:
        # eager nunique is NumPy int64 whatever the input storage
        return LazyDtype("numeric", np.dtype("int64"), None, False)
    if function == "count":
        return _count_dtype(node, schema)
    if function in {"mean", "std", "var"}:
        return _moment_dtype(node, schema)
    if not node.args:
        return None
    if function in {"any", "all"}:
        return _dtype_truth_aggregate(node, schema)
    # sum/min/max preserve the input's nullability: an aggregate of a
    # NumPy int column stays NumPy int64 (eager semantics), while one of
    # a masked Int64 column stays nullable — keeping ``nullable`` a
    # reliable masked-vs-NumPy signal for the output dtype contract.
    of = infer_expr_dtype(node.args[0], schema)
    kind = ""
    if of.numpy_dtype is not None and not _temporal_kind(of):
        kind = np.dtype(of.numpy_dtype).kind
    if function == "quantile" and kind and kind in "iubf":
        if node.kwargs.get("interpolation", "linear") in ELEMENT_INTERPOLATIONS:
            return of  # one of the column's own values
        # interpolated: a float64 whatever the column's width
        return _in_storage("float64", pa.float64(), of).with_nullable(True)
    if function == "median" and kind and kind in "iub":
        # the median of integers or booleans is a float
        return _in_storage("float64", pa.float64(), of).with_nullable(True)
    if function == "product" and kind and kind in "iub":
        # a product is 64 bits wide, as a sum
        wide = "uint64" if kind == "u" else "int64"
        return _in_storage(wide, pa.uint64() if kind == "u" else pa.int64(), of)
    if function == "sum":
        if of.is_boolean():
            # eager sums booleans as integers
            arrow = pa.int64() if of.arrow_type is not None else None
            of = LazyDtype("numeric", np.dtype("int64"), arrow, of.nullable)
        elif _is_arrow_decimal(of):
            # (Arrow's type: from 21 on all the digits that a decimal may have)
            summed = pc.sum(pa.nulls(0, of.arrow_type)).type
            of = replace(of, arrow_type=summed, nullable=True)
        else:
            whole = _whole_sum_dtype(of)
            if whole is not None:
                return whole
    return of if _GROUPED.get() else _scalar_agg_dtype(of)


def _count_dtype(node: Call, schema: Schema) -> LazyDtype:
    """The type of a count: int64[pyarrow] of an ArrowDtype column, Int64 of a masked
    one, grouped or over the whole column."""
    arrow = masked = False
    if node.args:
        # (temporal and string ArrowDtype counts are Arrow too, and those of times of
        # the day, binary and lists)
        dtypes = _operand_dtypes(node, schema)
        arrow = (
            _arrow_operand(node, schema, temporal=True)
            or infer_expr_dtype(node.args[0], schema).na_semantics == "arrow"
        )
        masked = not arrow and _na_operand(node, schema) and not dtypes[0].is_string()
    if masked:
        return LazyDtype("numeric", np.dtype("int64"), None, True, "na")
    return LazyDtype("numeric", np.dtype("int64"), pa.int64() if arrow else None, False)


def _moment_dtype(node: Call, schema: Schema) -> LazyDtype:
    """The type of a mean, standard deviation or variance: float64, or float32 for a
    float32 column; Float64 or Float32 for a masked one (NumPy scalars of that width
    outside a group-by)."""
    dtypes = _operand_dtypes(node, schema)
    if not dtypes and node.args:  # (of a constant)
        dtypes = [infer_expr_dtype(node.args[0], schema)]
    of = dtypes[0] if dtypes else None
    if of is not None and node.function != "var":
        temporal = _temporal_moment_dtype(node.function, of)
        if temporal is not None:
            return temporal
    grouped = _GROUPED.get()
    single = (
        of is not None
        and of.numpy_dtype is not None
        and np.dtype(of.numpy_dtype) == np.float32
    )
    if node.args and _arrow_operand(node, schema):
        # a grouped mean of a float32 Arrow column stays float32
        if single and grouped:
            return LazyDtype("numeric", np.dtype("float32"), pa.float32(), True)
        return LazyDtype("numeric", np.dtype("float64"), pa.float64(), True)
    width = np.dtype("float32") if single else np.dtype("float64")
    if node.args and _na_operand(node, schema):
        result = LazyDtype("numeric", width, None, True, "na")
        return result if grouped else _scalar_agg_dtype(result)
    return LazyDtype("numeric", width, None, True)


def _temporal_moment_dtype(function: str, of: LazyDtype) -> LazyDtype | None:
    """The type of the ``mean`` or ``std`` of dates, durations or times of day: the
    column's own, or a duration. None for another column."""
    if _is_zoned(of):
        if function == "mean":
            return of
        return LazyDtype("object", np.dtype(f"m8[{of.pandas_dtype.unit}]"), None, True)
    kind = _temporal_kind(of)
    if kind:
        spread = None
        if function == "std" and kind == "M":
            spread = _temporal_arith_dtype("subtract", [of, of])
        return (spread or of).with_nullable(True)
    if of.arrow_type is not None and pa.types.is_time(of.arrow_type):
        if function == "mean":
            return of
        unit = of.arrow_type.unit
        return LazyDtype("object", np.dtype(f"m8[{unit}]"), pa.duration(unit), True)
    return None


def _whole_sum_dtype(of: LazyDtype) -> LazyDtype | None:
    """The type of a sum of whole numbers, 64 bits whatever the column's width; None
    for another column.

    Eager's grouped sum keeps a narrow type while every group's total fits and widens
    when one does not: the type would depend on the data
    (lazy_dev/docs/EAGER_DIFFERENCES.md).
    """
    if of.arrow_type is not None:
        if not pa.types.is_integer(of.arrow_type):
            return None
        if pa.types.is_unsigned_integer(of.arrow_type):
            return LazyDtype("numeric", np.dtype("uint64"), pa.uint64(), True)
        return LazyDtype("numeric", np.dtype("int64"), pa.int64(), True)
    if of.numpy_dtype is None:
        return None
    dtype = np.dtype(of.numpy_dtype)
    if dtype.kind not in "iu":
        return None
    wide = np.dtype(f"{dtype.kind}8")
    if of.na_semantics == "na":
        return LazyDtype("numeric", wide, None, True, "na")
    return LazyDtype("numeric", wide, None, False)


def _dtype_from_first_argument(node: Call, schema: Schema) -> LazyDtype:
    """Any other call: the first argument's type, nullable if any input
    column is."""
    if not node.args:
        return _OBJECT
    arg_dtype = infer_expr_dtype(node.args[0], schema)
    nullable = any(
        infer_expr_dtype(a, schema).nullable
        for a in node.args
        if not isinstance(a, Literal)
    )
    return arg_dtype.with_nullable(nullable)


def _by_function(
    handler: Callable[..., Any], *functions: str
) -> dict[str, Callable[..., Any]]:
    return dict.fromkeys(functions, handler)


# Text whose values become categories, which no plan knows: they sort as text. (The
# type of its codes tells it from categories of which the order is lost.)
TEXT_AS_CATEGORIES = LazyDtype(
    "string", None, pa.dictionary(pa.int64(), pa.large_string()), True
)


def _dtype_of_part(node: Call, schema: Schema) -> LazyDtype:
    return infer_expr_dtype(node.args[0], schema).with_nullable(True)


# Result-dtype rule per function name. A rule returns None when the call's
# shape is not its own (an operator without arguments); the call then goes
# on to the aggregate rule and the first-argument rule.
_CALL_DTYPE_RULES = {
    "isin": _dtype_isin,
    **_by_function(_dtype_numpy_bool, "is_null", "is_not_null"),
    **_by_function(_dtype_comparison, *_COMPARISONS, "and_", "or_", "invert"),
    **_by_function(_dtype_of_operand_or_float, "negate", "abs", "cum_min", "cum_max"),
    **_by_function(_dtype_cumulative, "cum_sum", "cum_prod", "cum_mean"),
    "divide": _dtype_divide,
    **_by_function(
        _dtype_arithmetic,
        "add",
        "subtract",
        "multiply",
        "floor_divide",
        "modulo",
        "power",
    ),
    **_by_function(
        _dtype_string_to_string,
        "str_lower",
        "str_upper",
        "str_strip",
        "str_lstrip",
        "str_rstrip",
        "str_replace",
        "str_slice",
        "str_capitalize",
        "str_swapcase",
        "str_title",
        "str_normalize",
        "str_reverse",
        "str_repeat",
        "str_center",
        "str_ljust",
        "str_rjust",
        "str_pad",
        "str_zfill",
    ),
    "str_get": _dtype_part_of_text,
    **_by_function(_dtype_string_to_int, *_NUMBERS_OF_TEXT),
    **_by_function(
        _dtype_string_to_bool,
        "str_contains",
        "str_startswith",
        "str_endswith",
        "str_match",
        "str_is_alnum",
        "str_is_alpha",
        "str_is_decimal",
        "str_is_digit",
        "str_is_lower",
        "str_is_numeric",
        "str_is_space",
        "str_is_title",
        "str_is_upper",
    ),
    "between": _dtype_between,
    **_by_function(
        _dtype_datetime_component,
        "dt_year",
        "dt_month",
        "dt_day",
        "dt_hour",
        "dt_minute",
        "dt_second",
        "dt_weekday",
        "dt_dayofyear",
        "dt_quarter",
        "dt_days_in_month",
    ),
    "dt_time": _dtype_time,
    **_by_function(
        _dtype_datetime_flag,
        "dt_is_month_start",
        "dt_is_month_end",
        "dt_is_year_start",
        "dt_is_year_end",
    ),
    "dt_date": _dtype_date,
    **_by_function(
        _dtype_rounded_time, "dt_floor", "dt_ceil", "dt_round", "dt_normalize"
    ),
    **_by_function(_dtype_rounded_time, "dt_truncate", "dt_month_end"),
    **_by_function(_dtype_of_logarithm, "sqrt", "exp", "log", "log2", "log10", "log1p"),
    "round_away": _dtype_of_logarithm,
    **_by_function(_dtype_from_first_argument, "floor", "ceil"),
    **_by_function(_dtype_zone_changed, "dt_tz_convert", "dt_tz_localize"),
    **_by_function(_dtype_fill, "fill_null", "coalesce"),
    "window": _dtype_window,
    **_by_function(_dtype_rank, *_RANK_FUNCS),
    "row_number": _dtype_row_number,
    "row_index": _dtype_row_number,
    "may_be_first": _dtype_numpy_bool,
    **_by_function(
        _dtype_rolling,
        "rolling_sum",
        "rolling_mean",
        "rolling_min",
        "rolling_max",
        "rolling_std",
        "rolling_var",
        "rolling_median",
        "rolling_rank",
        "rolling_count",
        "rolling_quantile",
        "rolling_skew",
        "rolling_kurt",
        "rolling_apply",
        "rolling_cov",
        "rolling_corr",
        "rolling_argmax",
        "rolling_argmin",
    ),
    **_by_function(_dtype_lag_lead, "lag", "lead"),
    "shift": _dtype_shift,
    **_by_function(_dtype_split, "str_split", "str_rsplit"),
    "dt_strftime": _dtype_strftime,
    "clip": _dtype_clip,
    # a value of another table, which only ``sql_writer`` knows
    "lookup": lambda node, schema: node.kwargs["dtype"],
    # the place of a total in a plan that is shown (``totals.with_names``)
    "total_value": lambda node, schema: node.kwargs["dtype"],
    # functions that only ``sql_writer`` knows
    **_by_function(_dtype_of_part, "text_part", "text_group"),
    "as_category": lambda node, schema: TEXT_AS_CATEGORIES,
    "corr": lambda node, schema: _NULLABLE_FLOAT,
    "rolling_time": lambda node, schema: _NULLABLE_FLOAT,
    "round": lambda node, schema: infer_expr_dtype(node.args[0], schema),
    "diff": _dtype_diff,
    "pct_change": _dtype_pct_change,
    "case_when": _dtype_case_when,
}


def kind_of_object(value: object) -> ObjectKind | None:
    """What ``LazyDtype.objects`` says of a column of values like ``value``."""
    if isinstance(value, Decimal):
        return "decimal"
    # (a Timestamp is a date too, and compares otherwise)
    return "date" if type(value) is date else None


# Calls whose values are those of their arguments
_GIVE_ARGUMENTS = {
    *("min", "max", "first", "last", "shift", "fill_null", "coalesce"),
    *("cum_min", "cum_max", "window", "case_when"),
}
# Calls that give a Decimal for decimals, and for decimals with whole numbers
_OF_DECIMALS = {
    *("add", "subtract", "multiply", "divide", "floor_divide", "modulo", "power"),
    *("negate", "abs", "sum", "cum_sum", "cum_prod"),
}


def _objects_given_by(node: Call, schema: Schema) -> ObjectKind | None:
    """What the Python objects that ``node`` gives are, if that is known."""
    if node.function == "dt_date":
        return "date"
    if node.function not in _GIVE_ARGUMENTS and node.function not in _OF_DECIMALS:
        return None
    values = _values_of(node)
    if node.function in _GIVE_ARGUMENTS:
        # (a constant None or NaN is a missing value of any kind)
        values = (v for v in values if not _is_missing_constant(v))
    dtypes = [infer_expr_dtype(arg, schema) for arg in values]
    if node.function in _OF_DECIMALS:
        # (a whole number that can be missing is a float in NumPy)
        dtypes = [
            dtype
            for dtype in dtypes
            if not (_is_numpy_number(dtype, "iu") and not dtype.nullable)
        ]
    kinds = {dtype.objects for dtype in dtypes}
    if len(kinds) != 1:
        return None
    (kind,) = kinds
    return kind if kind == "decimal" or node.function in _GIVE_ARGUMENTS else None


def _is_missing_constant(node: IRNode) -> bool:
    if not isinstance(node, Literal):
        return False
    value = node.value
    return (
        value is None
        or value is libmissing.NA
        or value is NaT
        or (isinstance(value, float) and value != value)
    )


def _values_of(node: Call) -> Iterator[IRNode]:
    """The arguments of ``node`` of which its values are made."""
    if node.function == "case_when":
        yield from (value for _, value in node.kwargs["cases"])
        if node.kwargs.get("otherwise") is not None:
            yield node.kwargs["otherwise"]
        return
    yield from node.args
    fill = node.kwargs.get("fill_value") if node.function == "shift" else None
    if fill is not None:
        yield fill if isinstance(fill, IRNode) else Literal(fill)


def _infer_call_dtype(node: Call, schema: Schema) -> LazyDtype:
    """Infer dtype for function calls."""
    dtype = _dtype_of_call(node, schema)
    if dtype.category != "object" or dtype.arrow_type is not None:
        return dtype
    objects = _objects_given_by(node, schema)
    return dtype if dtype.objects == objects else replace(dtype, objects=objects)


def _dtype_of_call(node: Call, schema: Schema) -> LazyDtype:
    rule = _CALL_DTYPE_RULES.get(node.function)
    if rule is not None:
        result = rule(node, schema)
        if result is not None:
            return result
    if node.is_aggregate:
        aggregate = _dtype_aggregate(node, schema)
        if aggregate is not None:
            return aggregate
    return _dtype_from_first_argument(node, schema)
