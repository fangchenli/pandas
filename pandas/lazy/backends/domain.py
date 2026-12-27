"""
The operands and arguments the kernels compute on.

A kernel is written for the operand types its operation is meant for: a sum
of numbers, a comparison of two values of one kind, a string function over
text. Handed anything else, a kernel does not fail the way eager pandas
does: NumPy compares a timedelta with an integer as two integers, ``~`` of
an integer column flips bits where the plan says a boolean, a rolling
window of zero rows returns something. ``outside_kernel_domain`` tells
those calls apart, by the kind of each operand, so the evaluator hands them
to eager pandas, which either computes them by its own rules or raises its
own error.

The check reads only array dtypes and the Python types of scalars; it does
not look at values.
"""

from __future__ import annotations

from datetime import (
    date,
    datetime,
    timedelta,
)
from decimal import Decimal
from typing import Any

import numpy as np
import pyarrow as pa

from pandas.lazy.backends.types import is_arrow

ARITHMETIC = frozenset(
    {"add", "subtract", "multiply", "divide", "floor_divide", "modulo", "power"}
)
COMPARISONS = frozenset(
    {"equal", "not_equal", "less", "less_equal", "greater", "greater_equal"}
)
_ROLLING_PREFIX = "rolling_"
_SHIFTS = {"shift": "periods", "diff": "periods", "pct_change": "periods"}
_WIDTH_FUNCTIONS = frozenset(
    {"str_pad", "str_zfill", "str_center", "str_ljust", "str_rjust"}
)

# kinds
BOOL, INT, FLOAT, TEXT, DATETIME, TIMEDELTA, NULL, OTHER = (
    "bool",
    "int",
    "float",
    "text",
    "datetime",
    "timedelta",
    "null",
    "other",
)
_NUMBERS = frozenset({BOOL, INT, FLOAT})
_NUMPY_KINDS = {
    "b": BOOL,
    "i": INT,
    "u": INT,
    "f": FLOAT,
    "M": DATETIME,
    "m": TIMEDELTA,
    "U": TEXT,
}


def arrow_kind(arrow_type: pa.DataType) -> str:
    types = pa.types
    if types.is_dictionary(arrow_type):
        arrow_type = arrow_type.value_type
    if types.is_boolean(arrow_type):
        return BOOL
    if types.is_integer(arrow_type):
        return INT
    if types.is_floating(arrow_type) or types.is_decimal(arrow_type):
        return FLOAT
    if types.is_string(arrow_type) or types.is_large_string(arrow_type):
        return TEXT
    if types.is_timestamp(arrow_type) or types.is_date(arrow_type):
        return DATETIME
    if types.is_duration(arrow_type):
        return TIMEDELTA
    if types.is_null(arrow_type):
        return NULL
    return OTHER


def kind_of(value: Any) -> str:
    """The kind of an evaluated operand: an array's by its dtype, a
    scalar's by its Python type."""
    if isinstance(value, np.ndarray):
        return _NUMPY_KINDS.get(value.dtype.kind, OTHER)
    if is_arrow(value):
        return arrow_kind(value.type)
    if isinstance(value, pa.Scalar):
        return arrow_kind(value.type) if value.is_valid else NULL
    if value is None:
        return NULL
    if isinstance(value, (bool, np.bool_)):
        return BOOL
    if isinstance(value, (int, np.integer)):
        return INT
    if isinstance(value, (float, np.floating, Decimal)):
        # a NaN literal stands for a missing value of any kind
        return NULL if value != value else FLOAT
    if isinstance(value, str):
        return TEXT
    if isinstance(value, (np.datetime64, datetime, date)):
        return DATETIME
    if isinstance(value, (np.timedelta64, timedelta)):
        return TIMEDELTA
    if getattr(value, "_typ", None) == "nattype" or type(value).__name__ == "NAType":
        return NULL
    return OTHER


def _group(kind: str) -> str:
    return "number" if kind in _NUMBERS else kind


def _arithmetic_in_domain(func: str, left: str, right: str) -> bool:
    if NULL in (left, right):
        return True
    if left in _NUMBERS and right in _NUMBERS:
        return True
    kinds = {left, right}
    if kinds <= {DATETIME, TIMEDELTA}:
        if func == "subtract":
            # datetime - datetime, datetime - timedelta, timedelta - timedelta
            return not (left == TIMEDELTA and right == DATETIME)
        if func == "add":
            return kinds != {DATETIME}
        return func == "divide" and kinds == {TIMEDELTA}
    if TIMEDELTA in kinds and kinds & {INT, FLOAT}:
        # a timedelta scaled by a number (not by a boolean)
        return func == "multiply" or (func == "divide" and left == TIMEDELTA)
    return False


def fill_in_domain(column: str, value: str) -> bool:
    """A fill value the column's type holds without changing type."""
    if value == NULL:
        return True
    if column == FLOAT:
        return value in (INT, FLOAT)
    return column == value


def _integer(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _rolling_in_domain(column: str, kwargs: dict[str, Any]) -> bool:
    window: Any = kwargs.get("window")
    periods = kwargs.get("min_periods")
    if column not in _NUMBERS or not _integer(window) or window < 1:
        return False
    return periods is None or (_integer(periods) and 0 <= periods <= window)


def outside_kernel_domain(func: str, args: list[Any], kwargs: Any) -> bool:
    """Whether a call's operands or arguments are not what its kernel is
    written for (see the module docstring). ``args`` are the evaluated
    arguments, ``kwargs`` the call's keyword arguments."""
    if not args:
        return False
    kwargs = kwargs or {}
    if func in COMPARISONS:
        if len(args) != 2:
            return False
        left, right = kind_of(args[0]), kind_of(args[1])
        # an object column compares by its values' own rules: the NumPy
        # kernel's, which the evaluator retries in pandas if they refuse
        return (
            NULL not in (left, right)
            and OTHER not in (left, right)
            and _group(left) != _group(right)
        )
    if func in ARITHMETIC:
        if len(args) != 2:
            return False
        return not _arithmetic_in_domain(func, kind_of(args[0]), kind_of(args[1]))
    first = kind_of(args[0])
    if func in ("and_", "or_"):
        return any(kind_of(a) not in (BOOL, NULL) for a in args)
    if func == "invert":
        return first != BOOL
    if func == "negate":
        return first not in (INT, FLOAT, TIMEDELTA)
    if func == "isin":
        values = kwargs.get("values")
        if values is None or isinstance(values, (np.ndarray, pa.Array)):
            return False
        return any(
            kind not in (NULL, first) and _group(kind) != _group(first)
            for kind in map(kind_of, values)
        ) or (first == BOOL and any(kind_of(v) != BOOL for v in values))
    if func == "fill_null":
        return len(args) == 2 and not fill_in_domain(first, kind_of(args[1]))
    if func in ("clip", "between"):
        names = ("lower", "upper") if func == "clip" else ("left", "right")
        bounds = [kind_of(kwargs.get(name)) for name in names]
        if first in (BOOL, OTHER):
            return True
        return any(
            kind != NULL and (_group(kind) != _group(first) or kind == BOOL)
            for kind in bounds
        )
    if func.startswith("dt_"):
        return first not in (DATETIME, TIMEDELTA)
    if func.startswith("str_"):
        if first != TEXT:
            return True
        if func in _WIDTH_FUNCTIONS:
            if len(args) > 1 and not _integer(args[1]):
                return True
            return kwargs.get("side", "left") not in ("left", "right", "both")
        return False
    if func.startswith(_ROLLING_PREFIX):
        return not _rolling_in_domain(first, kwargs)
    if func in _SHIFTS:
        return kwargs.get(_SHIFTS[func], 1) == 0
    return False
