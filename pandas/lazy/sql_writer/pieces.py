"""Small pieces of SQL, as ``sqlglot`` nodes."""

from __future__ import annotations

import datetime
from decimal import Decimal
import math
from typing import (
    TYPE_CHECKING,
    TypeAlias,
)

import numpy as np
from sqlglot import exp

from pandas import (
    NA,
    NaT,
    Timedelta,
    Timestamp,
)
from pandas.lazy.expr_props import child_nodes
from pandas.lazy.ir import (
    Call,
    FieldRef,
    IRNode,
)
from pandas.lazy.sql_writer.errors import SQLWriteError

if TYPE_CHECKING:
    from collections.abc import (
        Iterable,
        Iterator,
    )

# what rows are sorted by: the expression, and whether it goes down
Order: TypeAlias = "list[tuple[exp.Expr, bool]]"


def fields(ir: IRNode) -> Iterator[str]:
    """The columns that ``ir`` reads, each as often as it does."""
    if isinstance(ir, FieldRef):
        yield ir.name
    for child in child_nodes(ir) or ():
        yield from fields(child)


# str.title() for DuckDB
TITLE = r"""ARRAY_TO_STRING(LIST_TRANSFORM(
    REGEXP_EXTRACT_ALL("text", '\p{L}+|\P{L}+'),
    LAMBDA w : UPPER(w[1]) || LOWER(w[2:])
), '')"""

# functions of the rows around a row
OF_THE_ORDER = frozenset(
    {
        *("row_number", "row_index", "shift", "lag", "lead", "diff"),
        *("cum_sum", "cum_min", "cum_max", "cum_mean", "ffill", "bfill"),
        *("rolling_sum", "rolling_mean", "rolling_min", "rolling_max"),
        *("rolling_count", "rolling_std", "rolling_var", "rolling_time"),
    }
)
# (a value of another table is written like a window: once, before its use)
WINDOWS = OF_THE_ORDER | {"window", "rank", "dense_rank", "lookup"}


def has_window(ir: IRNode) -> bool:
    """Whether ``ir``, for each row, reads other rows."""
    if isinstance(ir, Call) and (ir.is_aggregate or ir.function in WINDOWS):
        return True
    return any(has_window(child) for child in child_nodes(ir) or ())


def number(value: int | float | str) -> exp.Expr:
    return exp.Literal.number(value)


def string(value: str) -> exp.Expr:
    return exp.Literal.string(value)


def paren(e: exp.Expr) -> exp.Expr:
    loose = (exp.Binary, exp.Unary, exp.Between, exp.In, exp.Interval)
    return exp.Paren(this=e) if isinstance(e, loose) else e


def both(kind: type[exp.Expr], a: exp.Expr, b: exp.Expr) -> exp.Expr:
    return kind(this=paren(a), expression=paren(b))


def every(parts: Iterable[exp.Expr]) -> exp.Expr:
    """All of the tests."""
    out: exp.Expr | None = None
    for part in parts:
        part = paren(part) if isinstance(part, exp.Or) else part
        out = part if out is None else exp.And(this=out, expression=part)
    return exp.true() if out is None else out


def conjuncts(e: exp.Expr) -> list[exp.Expr]:
    if isinstance(e, exp.And):
        return conjuncts(e.this) + conjuncts(e.expression)
    return [e]


def coalesce(a: exp.Expr, *others: exp.Expr) -> exp.Expr:
    return exp.Coalesce(this=a, expressions=list(others))


def cast(e: exp.Expr, name: str) -> exp.Expr:
    return exp.Cast(this=e, to=exp.DataType.build(name, dialect="duckdb"))


def is_null(e: exp.Expr) -> exp.Expr:
    return exp.Is(this=paren(e), expression=exp.Null())


def is_given(e: exp.Expr) -> exp.Expr:
    return exp.Not(this=is_null(e))


def only_if(test: exp.Expr, value: exp.Expr) -> exp.Expr:
    """``value``, or NULL where ``test`` does not hold."""
    return exp.Case(ifs=[exp.If(this=test, true=value)])


def count_rows() -> exp.Expr:
    return exp.Count(this=exp.Star())


def ordered(e: exp.Expr, descending: bool, nulls_first: bool = False) -> exp.Expr:
    # pandas has missing values last, whichever way it sorts
    return exp.Ordered(this=e, desc=bool(descending), nulls_first=nulls_first)


def order_by(order: Order) -> exp.Expr:
    return exp.Order(expressions=[ordered(e.copy(), down) for e, down in order])


def window(
    e: exp.Expr,
    keys: Iterable[exp.Expr] = (),
    order: Order | None = None,
    rows: tuple[int | None, int] | Timedelta | None = None,
) -> exp.Expr:
    """``e`` over the rows with equal ``keys``. ``rows``: how many before the row
    (None: all) and after it (-1: all) it reads. A length: the rows before the time
    of the row, by less than that."""
    out = exp.Window(this=e, partition_by=[key.copy() for key in keys])
    if order:
        out.set("order", order_by(order))
    if isinstance(rows, Timedelta):
        least = Timedelta(microseconds=1)
        spec = exp.WindowSpec(kind="RANGE", start=constant(rows - least))
        spec.set("start_side", "PRECEDING")
        spec.set("end", constant(least))
        spec.set("end_side", "PRECEDING")
        out.set("spec", spec)
    elif rows is not None:
        before, after = rows
        spec = exp.WindowSpec(kind="ROWS")
        if before == 0:
            spec.set("start", "CURRENT ROW")
        else:
            spec.set("start", "UNBOUNDED" if before is None else number(before))
            spec.set("start_side", "PRECEDING")
        spec.set("end", "UNBOUNDED" if after else "CURRENT ROW")
        if after:
            spec.set("end_side", "FOLLOWING")
        out.set("spec", spec)
    return out


def constant(value: object) -> exp.Expr:
    """A Python or NumPy value; NULL for a missing one."""
    if value is None or value is NaT or value is NA:
        return exp.Null()
    if isinstance(value, (bool, np.bool_)):
        return exp.true() if value else exp.false()
    if isinstance(value, (int, np.integer)):
        value = int(value)
        return number(value) if value >= 0 else exp.Neg(this=number(-value))
    if isinstance(value, (float, np.floating)):
        value = float(value)
        if math.isnan(value):
            return exp.Null()
        if math.isinf(value):
            raise SQLWriteError("infinity as a constant")
        text = number(repr(abs(value)))
        return text if value >= 0 else exp.Neg(this=text)
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise SQLWriteError(f"{value} as a constant")
        text = number(format(abs(value), "f"))
        return text if value >= 0 else exp.Neg(this=text)
    if isinstance(value, str):
        return string(value)
    if isinstance(value, (datetime.timedelta, np.timedelta64)):
        length = Timedelta(value)
        if length is NaT:
            return exp.Null()
        seconds = length.total_seconds()
        if seconds % 86400 == 0:
            days = string(str(int(seconds // 86400)))
            return exp.Interval(this=days, unit=exp.Var(this="DAY"))
        digits = np.format_float_positional(seconds, trim="0")  # (not "1e-06")
        return exp.Interval(this=string(digits), unit=exp.Var(this="SECOND"))
    if isinstance(value, (datetime.date, np.datetime64)):
        time = Timestamp(value)
        if not isinstance(time, Timestamp):  # (NaT)
            return exp.Null()
        if time.tz is not None:
            raise SQLWriteError("a time with a zone")
        if time.nanosecond:
            raise SQLWriteError("a time in nanoseconds")
        if str(time.time()) == "00:00:00":
            return cast(string(str(time.date())), "DATE")
        return cast(string(str(time)), "TIMESTAMP")
    raise SQLWriteError(f"a constant of type {type(value).__name__}")
