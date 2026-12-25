"""What a part of a query stands for: a constant or a value for each row, and the
kinds of values."""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import (
    Decimal,
    InvalidOperation,
)
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    TypeAlias,
)

import numpy as np
import pyarrow as pa

from pandas import (
    DatetimeTZDtype,
    Timedelta,
    Timestamp,
)
from pandas.lazy.expr import (
    Expr,
    lit,
    when,
)
from pandas.lazy.sql_frontend.errors import (
    SQLError,
    UnsupportedSQLError,
)

if TYPE_CHECKING:
    from pandas.lazy.sql_frontend.names import Missing
    from pandas.lazy.types import LazyDtype


@dataclass(frozen=True)
class Const:
    """A value known when the query is read. None is NULL.

    ``is_date``: a DATE, which is kept as a timestamp at midnight.
    """

    value: Any
    is_date: bool = False


@dataclass(frozen=True, eq=False)
class Val:
    """A value for each row, and whether it may be missing.

    ``may_miss`` can be a function: to find out may take a look at the whole
    column, and a filter ``x > 1`` never has to know. ``is_date``: a DATE that is
    kept as timestamps at midnight. ``unit``: whether an interval counts days, hours
    (or less), or both, which differ where the clocks change.
    """

    expr: Expr
    may_miss: Missing
    is_date: bool = False
    unit: Unit = "clock"

    @property
    def missing(self) -> bool:
        return self.may_miss if isinstance(self.may_miss, bool) else self.may_miss()


class Span(Val):
    """An interval for each row with a number of months in it. No type of column holds
    one, so it can only be added to a time: ``expr`` is an error."""

    def __init__(
        self,
        months: int | Expr,
        rest: Timedelta | Expr,
        may_miss: Missing,
        unit: Unit = "clock",
    ) -> None:
        object.__setattr__(self, "months", months)
        object.__setattr__(self, "rest", rest)
        object.__setattr__(self, "may_miss", may_miss)
        object.__setattr__(self, "is_date", False)
        object.__setattr__(self, "unit", unit)

    months: int | Expr
    rest: Timedelta | Expr

    @property
    def expr(self) -> Expr:
        raise UnsupportedSQLError(
            "an interval of months for each row, other than to add it to a time"
        )


Value: TypeAlias = Const | Val


Unit: TypeAlias = Literal["clock", "days", "both"]


@dataclass(frozen=True, eq=False)
class Truth:
    """The rows where a condition holds.

    ``exact``: an unknown row is NA, not False, so that this is the condition's
    value and not only the rows where it is true. (``is_exact`` can be a function,
    as ``Val.may_miss``.)
    """

    expr: Expr | bool
    is_exact: Missing = True

    @property
    def exact(self) -> bool:
        return self.is_exact if isinstance(self.is_exact, bool) else self.is_exact()

    def as_expr(self) -> Expr:
        return lit(self.expr) if isinstance(self.expr, bool) else self.expr


NULL = Const(None)


def any_missing(*values: Value) -> Missing:
    """Whether one of ``values`` may be missing, found out when asked."""
    asked = [v.may_miss for v in values if isinstance(v, Val)]
    if NULL in values or True in asked:
        return True
    later = [miss for miss in asked if not isinstance(miss, bool)]
    return (lambda: any(miss() for miss in later)) if later else False


def kind_of(dtype: LazyDtype) -> str:
    """What SQL sees in a column: text, int, float, bool, time, date, duration
    or other."""
    arrow = dtype.arrow_type
    if arrow is not None:
        if pa.types.is_dictionary(arrow):
            return "text" if dtype.is_string() else "other"
        if pa.types.is_nested(arrow):
            return "nested"
        if pa.types.is_date(arrow):
            return "date"
        if pa.types.is_duration(arrow):
            return "duration"
        if pa.types.is_decimal(arrow):
            return "float"
    if dtype.is_string():
        return "text"
    if dtype.is_datetime():
        return "time"
    if dtype.is_boolean():
        return "bool"
    kind = np.dtype(dtype.numpy_dtype).kind if dtype.numpy_dtype is not None else "O"
    if isinstance(dtype.pandas_dtype, DatetimeTZDtype):
        return "time"
    if dtype.pandas_dtype is not None:
        return "other"
    # (an object column: dates as files and pandas hold them, or text)
    return {"i": "int", "u": "int", "f": "float", "m": "duration", "M": "time"}.get(
        kind, "object"
    )


def zone_held(dtype: LazyDtype) -> str | None:
    """The time zone of a column of type ``dtype``."""
    given = dtype.arrow_type if dtype.arrow_type is not None else dtype.pandas_dtype
    zone = getattr(given, "tz", None)
    return None if zone is None else str(zone)


def masked_name(plain: np.dtype) -> str:
    """The masked type of a NumPy type of whole numbers or booleans."""
    if plain.kind == "b":
        return "boolean"
    return plain.name.replace("int", "Int").replace("uI", "UI")


def stored_as(like: LazyDtype, numpy: str, masked: str, arrow: str) -> str:
    """The name of a type in the storage of a column of type ``like``."""
    if like.na_semantics == "arrow":
        return arrow
    return masked if like.na_semantics == "na" else numpy


def null_like(dtype: LazyDtype | None) -> Expr:
    """NULL as a column that can stand beside one of type ``dtype``."""
    if dtype is None:
        return lit(None)
    kind = kind_of(dtype)
    if dtype.na_semantics == "nan" and kind in ("int", "float"):
        return lit(float("nan"))
    if dtype.na_semantics == "nan" and kind in ("time", "duration"):
        never = Timestamp(0, tz=zone_held(dtype)) if kind == "time" else Timedelta(0)
        return when(lit(False)).then(lit(never)).otherwise(None)
    return lit(None, dtype=dtype.after_introducing_nulls())


def unit_of(interval: Value) -> Unit:
    if isinstance(interval, Val):
        return interval.unit
    given = interval.value
    if not given.clock:
        return "days"
    return "clock" if given.clock == given.rest else "both"


def constant_for(constant: object, kind: str) -> object:
    """A constant as the kind of the column it meets: text is read as a time or
    a number, a time as a date."""
    if isinstance(constant, str) and (
        kind in ("time", "date")
        # (text has a type of its own, so this is a column of dates)
        or (kind == "object" and _A_DATE.match(constant))
    ):
        try:
            # (pandas reads '1-01-01' as a day of 2001, and '10:00' as one of today)
            if not _A_DATE.match(constant):
                raise ValueError
            constant = Timestamp(constant)
        except ValueError:
            raise SQLError(f"not a time: {constant!r}") from None
    elif isinstance(constant, str) and kind in ("int", "float"):
        try:
            number = Decimal(constant)
        except InvalidOperation:
            raise SQLError(f"not a number: {constant!r}") from None
        if not number.is_finite():
            return float(number)
        constant = int(number) if number == int(number) else number
    elif isinstance(constant, str) and kind == "bool":
        if constant.lower() not in ("true", "false", "t", "f", "1", "0"):
            raise SQLError(f"not a truth value: {constant!r}")
        constant = constant.lower() in ("true", "t", "1")
    if isinstance(constant, Timestamp) and kind in ("date", "object"):
        return constant.date()
    if type(constant) is int and kind == "object":
        # (Arrow does not compare a decimal with every whole number)
        return Decimal(constant)
    return constant


def as_time(constant: object) -> Timestamp:
    """A constant, which must be a time or read as one."""
    time = constant_for(constant, "time")
    if not isinstance(time, Timestamp):
        raise SQLError(f"not a time: {constant!r}")
    return time


_A_DATE = re.compile(r"\s*\d{4}[-/]\d{1,2}[-/]\d{1,2}")
