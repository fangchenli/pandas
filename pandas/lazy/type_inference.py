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

from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa

from pandas.lazy.ir import (
    Alias,
    Call,
    Cast,
    FieldRef,
    Literal,
)
from pandas.lazy.types import LazyDtype

if TYPE_CHECKING:
    from pandas.lazy.ir import IRNode
    from pandas.lazy.types import Schema


def infer_expr_dtype(node: IRNode, schema: Schema) -> LazyDtype:
    """Infer output dtype of an IR node."""
    if isinstance(node, FieldRef):
        return schema[node.name]

    elif isinstance(node, Literal):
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
            if isinstance(node.value, pd.Timedelta):
                return LazyDtype(
                    "object", np.dtype(f"m8[{node.value.unit}]"), None, False
                )
            return LazyDtype("object", np.dtype("object"), None, False)

    elif isinstance(node, Call):
        return _infer_call_dtype(node, schema)

    elif isinstance(node, Cast):
        return LazyDtype.from_pandas_dtype(node.target_dtype)

    elif isinstance(node, Alias):
        return infer_expr_dtype(node.arg, schema)

    else:
        return LazyDtype("object", np.dtype("object"), None, True)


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
    """An ArrowDtype string column: Arrow ``string``. A ``large_string`` one is
    taken to be pandas' ``str``, which stores large_string too."""
    return dtype.arrow_type is not None and pa.types.is_string(dtype.arrow_type)


def _arrow_string_operand(node: Call, schema: Schema) -> bool:
    """Whether a non-literal operand is an ArrowDtype string column."""
    return any(
        not isinstance(arg, Literal) and _is_arrow_string(infer_expr_dtype(arg, schema))
        for arg in node.args
    )


def _unified_value_dtype(dtypes: list[LazyDtype]) -> LazyDtype | None:
    """The common dtype of numeric/boolean values that eager would combine
    (``where``/``fillna``): NumPy promotion, ArrowDtype when any value is
    Arrow. None when the values are not all NumPy-typed numerics/booleans."""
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
    )


def _numpy_arith_dtype(args, dtypes: list[LazyDtype]) -> np.dtype | None:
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


def _temporal_unit(dt: LazyDtype) -> str:
    at = dt.arrow_type
    if at is not None and hasattr(at, "unit") and at.unit in ("s", "ms", "us", "ns"):
        return at.unit
    if dt.numpy_dtype is not None and dt.numpy_dtype.kind in "mM":
        return np.datetime_data(dt.numpy_dtype)[0]
    return "ns"


_UNIT_RANK = {"s": 0, "ms": 1, "us": 2, "ns": 3}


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


_RANK_FUNCS = frozenset({"rank", "dense_rank"})


def _rank_storage(dtype: LazyDtype) -> str:
    """How eager ranks a column of ``dtype``: "arrow", "masked" or "numpy".

    A large_string string column is taken to be ``str``, which ranks to
    float64 (``string[pyarrow]`` ranks to Float64; the model does not tell
    them apart). A dictionary (categorical) ranks to float64.
    """
    t = dtype.arrow_type
    if t is not None:
        if pa.types.is_dictionary(t) or (
            dtype.is_string() and pa.types.is_large_string(t)
        ):
            return "numpy"
        return "arrow"
    np_dt = dtype.numpy_dtype
    if dtype.nullable and np_dt is not None and np.dtype(np_dt).kind in "iub":
        return "masked"
    return "numpy"


def _infer_call_dtype(node: Call, schema: Schema) -> LazyDtype:
    """Infer dtype for function calls."""
    # Comparison/logical -> boolean
    comparison_funcs = {
        "equal",
        "not_equal",
        "less",
        "less_equal",
        "greater",
        "greater_equal",
    }
    logical_funcs = {"and_", "or_", "invert"}

    # Membership tests return a NumPy boolean mask whatever the operand's
    # storage (eager ``Series.isin``).
    if node.function == "isin":
        return LazyDtype("boolean", np.dtype("bool"), None, False)

    if node.function in comparison_funcs | logical_funcs:
        # an ArrowDtype timestamp compared with a NumPy datetime is
        # bool[pyarrow] in eager, as for numerics
        if _arrow_operand(node, schema, temporal=node.function in comparison_funcs) or (
            node.function in comparison_funcs and _arrow_string_operand(node, schema)
        ):
            return LazyDtype("boolean", np.dtype("bool"), pa.bool_(), True)
        return LazyDtype("boolean", np.dtype("bool"), None, False)

    # Unary operators
    if node.function == "negate":
        if node.args:
            return infer_expr_dtype(node.args[0], schema)
        return LazyDtype("numeric", np.dtype("float64"), None, True)

    if node.function == "abs":
        if node.args:
            return infer_expr_dtype(node.args[0], schema)
        return LazyDtype("numeric", np.dtype("float64"), None, True)

    # Division always returns float
    if node.function == "divide":
        if _arrow_operand(node, schema):
            return LazyDtype("numeric", np.dtype("float64"), pa.float64(), True)
        return LazyDtype("numeric", np.dtype("float64"), None, True)

    # Arithmetic operators that preserve type
    arithmetic_funcs = {
        "add",
        "subtract",
        "multiply",
        "floor_divide",
        "modulo",
        "power",
    }
    if node.function in arithmetic_funcs and node.args:
        # Determine result type from operands
        # For numeric ops, use the "wider" type
        left_dtype = infer_expr_dtype(node.args[0], schema)
        right_dtype = (
            infer_expr_dtype(node.args[1], schema) if len(node.args) > 1 else left_dtype
        )
        temporal = _temporal_arith_dtype(node.function, [left_dtype, right_dtype])
        if temporal is not None:
            return temporal

        if any(
            d.arrow_type is None and d.numpy_dtype == np.dtype("object")
            for d in (left_dtype, right_dtype)
        ):
            # eager arithmetic on an object column stays object
            return LazyDtype("object", np.dtype("object"), None, True)
        arrow = _arrow_operand(node, schema)
        if not arrow:
            np_dtype = _numpy_arith_dtype(node.args, [left_dtype, right_dtype])
            if np_dtype is not None:
                nullable = (
                    np_dtype.kind == "f" or left_dtype.nullable or right_dtype.nullable
                )
                category = "boolean" if np_dtype.kind == "b" else "numeric"
                return LazyDtype(category, np_dtype, None, nullable)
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

    # is_null/is_not_null -> boolean
    if node.function in {"is_null", "is_not_null"}:
        return LazyDtype("boolean", np.dtype("bool"), None, False)

    # String functions that return strings
    if node.function in {
        "str_lower",
        "str_upper",
        "str_strip",
        "str_lstrip",
        "str_rstrip",
        "str_replace",
        "str_slice",
    }:
        return LazyDtype("string", None, None, True)

    # String functions that return non-strings. An ArrowDtype string gives
    # Arrow results with nulls kept; a ``str`` (or object) column gives NumPy
    # results: predicates False for a missing value, and numbers float64 when
    # the column has missing values, else int64. ``string[pyarrow]``
    # (boolean / Int64 in eager) is ``str`` here: the model does not tell a
    # large_string column's two dtypes apart.
    if node.function in {"str_len", "str_find", "str_rfind", "str_count"}:
        inner = infer_expr_dtype(node.args[0], schema) if node.args else None
        if inner is not None and _is_arrow_string(inner):
            int_type = (
                pa.int32() if node.function in {"str_len", "str_count"} else pa.int64()
            )
            return LazyDtype(
                "numeric", np.dtype(int_type.to_pandas_dtype()), int_type, True
            )
        if inner is None or inner.nullable:
            return LazyDtype("numeric", np.dtype("float64"), None, True)
        return LazyDtype("numeric", np.dtype("int64"), None, False)
    if node.function in {"str_contains", "str_startswith", "str_endswith"}:
        inner = infer_expr_dtype(node.args[0], schema) if node.args else None
        if inner is not None and _is_arrow_string(inner):
            return LazyDtype("boolean", np.dtype("bool"), pa.bool_(), True)
        return LazyDtype("boolean", np.dtype("bool"), None, False)

    # Datetime components -> numeric
    datetime_numeric_funcs = {
        "dt_year",
        "dt_month",
        "dt_day",
        "dt_hour",
        "dt_minute",
        "dt_second",
        "dt_weekday",
        "dt_dayofyear",
        "dt_quarter",
    }
    if node.function in datetime_numeric_funcs:
        return LazyDtype("numeric", np.dtype("int32"), None, True)

    # Datetime boolean functions
    datetime_bool_funcs = {
        "dt_is_month_start",
        "dt_is_month_end",
        "dt_is_year_start",
        "dt_is_year_end",
    }
    if node.function in datetime_bool_funcs:
        return LazyDtype("boolean", np.dtype("bool"), None, True)

    # dt_date returns date (treat as datetime for now)
    if node.function == "dt_date":
        return LazyDtype("datetime", None, None, True)

    # Null handling
    if node.function in {"fill_null", "coalesce"}:
        if node.args:
            first = infer_expr_dtype(node.args[0], schema)
            # filling from an ArrowDtype column gives an ArrowDtype result in
            # eager (``fillna(Series)`` takes the common dtype); a scalar
            # fill keeps the first argument's type
            columns = [
                infer_expr_dtype(a, schema)
                for a in node.args
                if not isinstance(a, Literal)
            ]
            if first.arrow_type is None and _arrow_operand(node, schema):
                unified = _unified_value_dtype(columns)
                if unified is not None:
                    return unified
            return first
        return LazyDtype("object", np.dtype("object"), None, True)

    # Window functions
    if node.function == "window":
        # Window function returns the same type as the inner aggregation
        if node.args:
            inner_node = node.args[0]
            if (
                isinstance(inner_node, Call)
                and inner_node.function in _RANK_FUNCS
                and inner_node.args
            ):
                # a grouped rank is float in eager, for every storage
                ranked = infer_expr_dtype(inner_node.args[0], schema)
                arrow = _rank_storage(ranked) == "arrow"
                return LazyDtype(
                    "numeric",
                    np.dtype("float64"),
                    pa.float64() if arrow else None,
                    True,
                )
            return infer_expr_dtype(inner_node, schema)
        return LazyDtype("object", np.dtype("object"), None, True)

    if node.function in _RANK_FUNCS and node.args:
        # eager Series.rank(method="min"/"dense"): an ArrowDtype column ranks
        # to uint64[pyarrow] and a masked one to UInt64, other columns to
        # float64. Masked Float64 is float64 here (not expressible).
        ranked = infer_expr_dtype(node.args[0], schema)
        storage = _rank_storage(ranked)
        if storage == "arrow":
            return LazyDtype("numeric", np.dtype("uint64"), pa.uint64(), True)
        if storage == "masked":
            return LazyDtype("numeric", np.dtype("uint64"), None, True)
        return LazyDtype("numeric", np.dtype("float64"), None, True)

    if node.function == "row_number":
        return LazyDtype("numeric", np.dtype("int64"), None, False)

    if node.function in {"lag", "lead"} and node.args:
        inner = infer_expr_dtype(node.args[0], schema)
        np_dt = inner.numpy_dtype
        if (
            node.kwargs.get("default") is None
            and inner.is_numeric()
            and np_dt is not None
            and np.dtype(np_dt).kind in "iu"
            and not (
                inner.arrow_type is not None
                and pa.types.is_dictionary(inner.arrow_type)
            )
        ):
            # Eager lag/lead make an int result masked: a NumPy int keeps its
            # width (int8 -> Int8), Arrow and masked ints become Int64/UInt64.
            # A nullable int without an Arrow type is the masked output dtype.
            kind = np.dtype(np_dt).kind
            if inner.arrow_type is None and not inner.nullable:
                return LazyDtype("numeric", np.dtype(np_dt), None, True)
            return LazyDtype("numeric", np.dtype(f"{kind}8"), None, True)
        # Masked Float64 (eager's float lag) is not expressible: float64 here.
        return inner.after_introducing_nulls()

    if node.function in {"shift", "diff", "pct_change"}:
        # Positional shifts and differences introduce NaN/NA at the edges
        # (the leading/trailing rows that have no neighbour), so the result is
        # always nullable even when the input column is a non-nullable integer.
        # Reporting non-nullable here would let the optimizer rewrite
        # ``shift(x) - shift(x)`` to 0 and drop those introduced nulls.
        if node.args:
            return infer_expr_dtype(node.args[0], schema).after_introducing_nulls()
        return LazyDtype("object", np.dtype("object"), None, True)

    if node.function in {"cum_sum", "cum_min", "cum_max", "cum_mean", "cum_prod"}:
        if node.args:
            return infer_expr_dtype(node.args[0], schema)
        return LazyDtype("numeric", np.dtype("float64"), None, True)

    # Conditional expressions (case_when)
    if node.function == "case_when":
        cases = node.kwargs.get("cases", ())
        otherwise_node = node.kwargs.get("otherwise")

        # Collect all value types from cases and otherwise
        value_types = []
        for _, value_node in cases:
            value_types.append(infer_expr_dtype(value_node, schema))
        if otherwise_node:
            value_types.append(infer_expr_dtype(otherwise_node, schema))

        if not value_types:
            return LazyDtype("object", np.dtype("object"), None, True)

        # numeric values are promoted together (int and float give float,
        # ArrowDtype if any value is Arrow); otherwise the first value's type
        result_dtype = _unified_value_dtype(value_types) or value_types[0]
        # Mark as nullable since conditions might not all match
        return LazyDtype(
            result_dtype.category,
            result_dtype.numpy_dtype,
            result_dtype.arrow_type,
            True,
        )

    # Aggregations
    if node.is_aggregate:
        if node.function in {"n_unique", "nunique", "count_distinct"}:
            # eager nunique is NumPy int64 whatever the input storage
            return LazyDtype("numeric", np.dtype("int64"), None, False)
        # temporal ArrowDtype counts are Arrow too (strings are ``str``)
        arrow_value = bool(node.args) and _arrow_operand(
            node, schema, temporal=node.function == "count"
        )
        if node.function == "count":
            # eager count of an ArrowDtype column is int64[pyarrow]
            return LazyDtype(
                "numeric", np.dtype("int64"), pa.int64() if arrow_value else None, False
            )
        elif node.function in {"mean", "std", "var"}:
            return LazyDtype(
                "numeric",
                np.dtype("float64"),
                pa.float64() if arrow_value else None,
                True,
            )
        elif node.args:
            # sum/min/max preserve the input's nullability: an aggregate of a
            # NumPy int column stays NumPy int64 (eager semantics), while one of
            # a masked Int64 column stays nullable — keeping ``nullable`` a
            # reliable masked-vs-NumPy signal for the output dtype contract.
            arg_dtype = infer_expr_dtype(node.args[0], schema)
            if node.function == "sum" and arg_dtype.is_boolean():
                # eager sums booleans as integers
                arrow = pa.int64() if arg_dtype.arrow_type is not None else None
                return LazyDtype(
                    "numeric", np.dtype("int64"), arrow, arg_dtype.nullable
                )
            return LazyDtype(
                arg_dtype.category,
                arg_dtype.numpy_dtype,
                arg_dtype.arrow_type,
                arg_dtype.nullable,
            )

    # Arithmetic: propagate from first arg, mark nullable if any input nullable
    if node.args:
        arg_dtype = infer_expr_dtype(node.args[0], schema)
        nullable = any(
            infer_expr_dtype(a, schema).nullable
            for a in node.args
            if not isinstance(a, Literal)
        )
        return LazyDtype(
            arg_dtype.category, arg_dtype.numpy_dtype, arg_dtype.arrow_type, nullable
        )

    return LazyDtype("object", np.dtype("object"), None, True)
