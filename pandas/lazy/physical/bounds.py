"""Exact lowering of ``column <op> literal`` to a closed range of the
column's stored values.

The fused kernels test ``lo <= value <= hi`` on the raw int64 / float64
values of a column. Turning a comparison into such a range is only valid
when the range keeps exactly the rows eager pandas keeps, and that depends
on the column's dtype: which integers exist, how a Python scalar is
converted before the comparison, the unit a datetime is stored in, what
stands for a missing value. ``closed_range`` knows those rules and
returns None whenever the comparison has no exact range, in which case the
caller leaves the predicate to the ordinary evaluation.
"""

from __future__ import annotations

from typing import Any

import numpy as np

INT64_MIN = -(2**63)
INT64_MAX = 2**63 - 1
# NaT is stored as INT64_MIN and fails every ordering comparison and ==
_FIRST_DATETIME = INT64_MIN + 1

EMPTY_I64 = (0, -1)
EMPTY_F64 = (np.inf, -np.inf)

OPS = ("ge", "gt", "le", "lt", "eq")

_NS_PER_UNIT = {"s": 10**9, "ms": 10**6, "us": 10**3, "ns": 1}


def unbounded(dtype: np.dtype) -> tuple[float, float] | None:
    """The range that keeps every row a comparison can keep: all values
    of an integer column, all but NaT of a datetime column, all but NaN
    of a float column. None for a dtype the kernels do not read."""
    dtype = np.dtype(dtype)
    if dtype == np.int64:
        return (INT64_MIN, INT64_MAX)
    if dtype.kind == "M" and np.datetime_data(dtype)[0] in _NS_PER_UNIT:
        return (_FIRST_DATETIME, INT64_MAX)
    if dtype.kind == "f" and dtype.itemsize in (4, 8):
        return (-np.inf, np.inf)
    return None


def _int_range(op: str, floor: int, exact: bool) -> tuple[int, int]:
    """Integers ``x`` with ``x <op> v`` where ``floor = floor(v)`` and
    ``exact`` says whether ``v`` is that integer."""
    if op == "eq":
        return (floor, floor) if exact else EMPTY_I64
    if op == "ge":
        return (floor if exact else floor + 1, INT64_MAX)
    if op == "gt":
        return (floor + 1, INT64_MAX)
    if op == "le":
        return (INT64_MIN, floor)
    # lt
    return (INT64_MIN, floor - 1 if exact else floor)


def _clamp_i64(lo: int, hi: int, first: int) -> tuple[int, int]:
    lo = max(lo, first)
    hi = min(hi, INT64_MAX)
    if lo > hi:
        return EMPTY_I64
    return (lo, hi)


def _datetime_value(literal: Any) -> tuple[int, int] | None:
    """A naive datetime literal as (value, nanoseconds per its unit), in
    Python integers; None if it is not one, is NaT or has a time zone."""
    from pandas import (
        NaT,
        Timestamp,
    )

    if literal is NaT:
        return None
    if isinstance(literal, Timestamp):
        if literal.tz is not None:
            return None
        literal = literal.asm8
    if not isinstance(literal, np.datetime64) or np.isnat(literal):
        return None
    unit = np.datetime_data(literal.dtype)[0]
    if unit not in _NS_PER_UNIT:
        try:
            literal = literal.astype("M8[s]")
        except (OverflowError, ValueError):
            return None
        unit = "s"
    return int(literal.view("i8")), _NS_PER_UNIT[unit]


def closed_range(dtype: np.dtype, op: str, literal: Any) -> tuple[float, float] | None:
    """``(lo, hi)`` such that ``lo <= x <= hi`` holds for exactly the stored
    values ``x`` of a ``dtype`` column with ``x <op> literal`` (``op`` one
    of ``OPS``), as eager pandas evaluates it; or None if there is no such
    range or the comparison is not one the kernels should take.

    Integer columns (int64) give Python-int bounds, datetime columns
    bounds in the column's own unit, float columns float bounds. An empty
    range has ``lo > hi``.
    """
    if op not in OPS:
        return None
    dtype = np.dtype(dtype)
    full = unbounded(dtype)
    if full is None or isinstance(literal, (bool, np.bool_)):
        return None

    if dtype.kind == "i":
        if isinstance(literal, (int, np.integer)):
            if (
                isinstance(literal, np.integer)
                and np.result_type(dtype, literal.dtype) != dtype
            ):
                return None  # uint64: NumPy compares the two as float64
            floor, exact = int(literal), True
        elif isinstance(literal, (float, np.floating)):
            value = float(literal)
            if not np.isfinite(value) or abs(value) >= 2.0**53:
                # NaN keeps nothing but through no range worth a kernel;
                # +-inf is rare. From 2**53 on, NumPy's comparison (the
                # column as float64) no longer tells neighbouring integers
                # apart, which no integer range reproduces. All of these
                # are left to the ordinary path
                return None
            floor = int(np.floor(value))
            exact = floor == value
        else:
            return None
        lo, hi = _int_range(op, floor, exact)
        return _clamp_i64(lo, hi, INT64_MIN)

    if dtype.kind == "M":
        got = _datetime_value(literal)
        if got is None:
            return None
        value, ns_per = got
        col_ns = _NS_PER_UNIT[np.datetime_data(dtype)[0]]
        # the literal in the column's unit, as an exact fraction
        floor, rest = divmod(value * ns_per, col_ns)
        lo, hi = _int_range(op, floor, rest == 0)
        return _clamp_i64(lo, hi, _FIRST_DATETIME)

    # float32 / float64
    if isinstance(literal, (np.integer, np.floating)):
        # (np.float64 is a Python float too: NumPy scalars first.) A NumPy
        # scalar has a dtype of its own, and the comparison runs in the
        # common one: this column's, or float64
        common = np.result_type(dtype, literal.dtype)
        if common == np.float64:
            value = float(literal)
        elif common == dtype:
            value = float(dtype.type(literal))
        else:
            return None
    elif isinstance(literal, (int, float)):
        # a Python scalar takes the column's dtype before the comparison
        try:
            with np.errstate(over="ignore"):
                value = float(dtype.type(literal))
        except OverflowError:
            return None
    else:
        return None
    if np.isnan(value):
        return None
    if op == "eq":
        if np.isinf(value):
            return None
        return (value, value)
    if op == "ge":
        return (value, np.inf)
    if op == "le":
        return (-np.inf, value)
    if op == "gt":
        if value == np.inf:
            return EMPTY_F64
        return (float(np.nextafter(value, np.inf)), np.inf)
    if value == -np.inf:
        return EMPTY_F64
    return (-np.inf, float(np.nextafter(value, -np.inf)))


def intersect(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    """The range both ``a`` and ``b`` allow."""
    return (max(a[0], b[0]), min(a[1], b[1]))
