"""SQL expressions as lazy expressions, with SQL's treatment of NULL.

A pandas column has one of three ways to hold a missing value (see
``LazyDtype.na_semantics``), and a comparison with one gives False (``!=``: True)
in a NumPy or ``str`` column but NA in a masked or Arrow one. SQL has a third
truth value, "unknown", which ``NOT`` leaves unknown. So a condition is
translated for the answer that is wanted (``Values.holds``): the rows where it
is true, or the rows where it is false, and an unknown one is in neither.
"""

from __future__ import annotations

import datetime
from functools import partial
import math
import operator
import re
from dataclasses import dataclass
from decimal import (
    Decimal,
    InvalidOperation,
    localcontext,
)
from typing import (
    TYPE_CHECKING,
    Any,
    TypeAlias,
)

import numpy as np
import pyarrow as pa
from sqlglot import exp

from pandas import (
    DateOffset,
    Timedelta,
    Timestamp,
)
from pandas.lazy.expr import (
    Expr,
    coalesce,
    col,
    lit,
    when,
)
from pandas.lazy.ir import (
    FieldRef,
    Literal,
)
from pandas.lazy.sql_frontend.errors import (
    SQLError,
    UnsupportedSQLError,
    only,
    text_of,
    unsupported,
)
from pandas.lazy.sql_frontend.intervals import (
    Interval,
    days_moved,
    make_interval,
)
from pandas.lazy.type_inference import infer_expr_dtype

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Sequence,
    )

    from pandas.lazy.sql_frontend.names import (
        Missing,
        Names,
        Relation,
    )
    from pandas.lazy.sql_frontend.subqueries import Subquery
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
    kept as timestamps at midnight.
    """

    expr: Expr
    may_miss: Missing
    is_date: bool = False

    @property
    def missing(self) -> bool:
        return self.may_miss if isinstance(self.may_miss, bool) else self.may_miss()


class Span(Val):
    """An interval for each row with a number of months in it. No type of column holds
    one, so it can only be added to a time: ``expr`` is an error."""

    def __init__(self, months: int | Expr, rest: Timedelta | Expr, may_miss: Missing):
        object.__setattr__(self, "months", months)
        object.__setattr__(self, "rest", rest)
        object.__setattr__(self, "may_miss", may_miss)

    months: int | Expr
    rest: Timedelta | Expr

    @property
    def expr(self) -> Expr:
        raise UnsupportedSQLError(
            "an interval of months for each row, other than to add it to a time"
        )


Value: TypeAlias = Const | Val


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


_COMPARE: dict[type[exp.Expr], str] = {
    exp.EQ: "eq",
    exp.NEQ: "ne",
    exp.LT: "lt",
    exp.LTE: "le",
    exp.GT: "gt",
    exp.GTE: "ge",
}
_INVERSE = {"eq": "ne", "ne": "eq", "lt": "ge", "ge": "lt", "gt": "le", "le": "gt"}
_SWAPPED = {"eq": "eq", "ne": "ne", "lt": "gt", "gt": "lt", "le": "ge", "ge": "le"}

# Nodes that are conditions: their value is a truth value
CONDITIONS = (
    *_COMPARE,
    exp.And,
    exp.Or,
    exp.Not,
    exp.Is,
    exp.In,
    exp.Between,
    exp.Like,
    exp.ILike,
    exp.Escape,
    exp.RegexpLike,
    exp.NullSafeEQ,
    exp.NullSafeNEQ,
    exp.StartsWith,
    exp.EndsWith,
    exp.Contains,
    exp.Boolean,
    exp.Exists,
)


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
    if dtype.pandas_dtype is not None:
        return "other"
    # (an object column: dates as files and pandas hold them, or text)
    return {"i": "int", "u": "int", "f": "float", "m": "duration", "M": "time"}.get(
        kind, "object"
    )


def _is_null(node: exp.Expr) -> bool:
    while type(node) is exp.Cast:
        node = node.this
    return isinstance(node, exp.Null)


def _has_zone(dtype: LazyDtype) -> bool:
    given = dtype.arrow_type if dtype.arrow_type is not None else dtype.pandas_dtype
    return getattr(given, "tz", None) is not None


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
        never = lit(Timestamp(0) if kind == "time" else Timedelta(0))
        return when(lit(False)).then(never).otherwise(None)
    return lit(None, dtype=dtype.after_introducing_nulls())


class Values:
    """Translates expressions over the rows of ``relation``.

    ``known`` maps expressions that are columns already (group keys, aggregates,
    window functions) to them.
    """

    def __init__(
        self,
        relation: Relation,
        names: Names,
        subqueries: dict[str, Subquery],
        known: dict[exp.Expr, Value] | None = None,
    ) -> None:
        self.relation = relation
        self.names = names
        self.subqueries = subqueries
        self.known = known if known is not None else {}
        # the rows that need the value being made (in a branch of a CASE), or None
        # for all: the engine computes every branch for every row
        self.reached: Expr | None = None

    # ----------------------------------------------------------------------
    # values
    # ----------------------------------------------------------------------

    def value(self, node: exp.Expr) -> Value:
        """``node`` for each row."""
        from pandas.lazy.sql_frontend.functions import (
            FUNCTIONS,
            STRICT,
        )

        if self.known and node in self.known:
            return self.known[node]
        if isinstance(node, exp.Placeholder):
            return self.subqueries[node.name].value(self)
        if isinstance(node, CONDITIONS):
            return self._truth_value(node)
        method = _VALUES.get(type(node))
        if method is not None:
            return method(self, node)
        function = FUNCTIONS.get(type(node))
        if function is not None:
            if type(node) in STRICT and any(map(_is_null, node.iter_expressions())):
                return NULL
            return function(self, node)
        if isinstance(node, exp.AggFunc):
            raise SQLError(f"an aggregate is not allowed here: {text_of(node)}")
        raise unsupported(node)

    def dtype(self, expr: Expr) -> LazyDtype:
        return infer_expr_dtype(expr._ir, self.relation.frame.schema)

    def kind(self, value: Value) -> str:
        if isinstance(value, Span):
            return "duration"
        if isinstance(value, Val):
            kind = kind_of(self.dtype(value.expr))
            if kind == "object":
                ir = value.expr._ir
                if isinstance(ir, FieldRef) and ir.name in self.names.held:
                    return self.names.held[ir.name]
                if self.names.holds_dates(value.expr):
                    return "date"
            return kind
        constant = value.value
        for types, kind in _CONSTANT_KINDS:
            if isinstance(constant, types):
                return kind
        return "null"

    def expr(self, value: Value, like: LazyDtype | None = None) -> Expr:
        """``value`` as an expression, to stand beside a column of type ``like``."""
        if isinstance(value, Val):
            return value.expr
        constant = value.value
        if constant is None:
            return null_like(like)
        if like is not None:
            constant = _constant_for(constant, kind_of(like))
        if isinstance(constant, Decimal):
            constant = float(constant)
        if isinstance(constant, Interval):
            if constant.months:
                raise UnsupportedSQLError(
                    "an interval of months beside a column, other than to add it to a "
                    "time"
                )
            constant = constant.rest
        return lit(constant)

    def column(self, node: exp.Expr) -> Val:
        """``node`` as a column, also when it is constant."""
        value = self.value(node)
        if isinstance(value, Const):
            return Val(self.expr(value), value.value is None)
        return value

    def constant(
        self, node: exp.Expr | None, what: str, types: type | tuple[type, ...]
    ) -> Any:
        """The value of an argument that must be known."""
        value = self.value(node) if node is not None else None
        if not isinstance(value, Const) or not isinstance(value.value, types):
            shown = text_of(node) if node is not None else "nothing"
            raise SQLError(f"{what} must be a constant, got {shown}")
        return value.value

    def _column_value(self, node: exp.Column) -> Value:
        name = node.name
        if name not in self.relation.names:
            raise SQLError(
                f"column {name!r} must appear in GROUP BY or be used in an aggregate"
            )
        missing = partial(self.names.may_miss, name)
        return Val(col(name), missing, name in self.names.dates)

    def _literal(self, node: exp.Literal) -> Value:
        if node.is_string:
            return Const(node.this)
        try:
            return Const(int(node.this))
        except ValueError:
            pass
        try:
            return Const(Decimal(node.this))
        except InvalidOperation:
            raise unsupported(node) from None

    def _interval(self, node: exp.Interval) -> Value:
        only(node, "this", "unit")
        amount = node.this
        text = amount.name if isinstance(amount, exp.Literal) else None
        unit = node.args.get("unit")
        if text is None and amount is not None:
            given_ = self.value(amount)
            if given_ == NULL:
                return NULL
            if isinstance(given_, Val):
                if unit is None:
                    raise unsupported(node, "an interval read from a column of text")
                return self.interval_of(given_, unit.name, node)
            text = str(self.constant(amount, "the length of an interval", (int, str)))
        if text is None:
            raise unsupported(node)
        if unit is None:
            # INTERVAL '3 months'
            number, _, unit_name = text.partition(" ")
        else:
            number, unit_name = text, unit.name
        return Const(make_interval(number, unit_name, node))

    def interval_of(self, amount: Val, unit: str, node: exp.Expr) -> Value:
        """An interval of a number of units for each row. Of a fraction the whole units
        count, except for seconds and less, as in DuckDB."""
        one = make_interval("1", unit, node)
        if self.kind(amount) != "float" or one.length <= _SECOND:
            return self._multiplied(Const(one), amount, node)
        whole = Val(_towards_zero(amount.expr), amount.may_miss)
        return self._multiplied(Const(one), whole, node, is_whole=True)

    def _multiplied(
        self, interval: Value, number: Value, node: exp.Expr, is_whole: bool = False
    ) -> Value:
        """An interval times a number, one of them for each row. ``is_whole``: the
        number has no fraction, whatever its type."""
        kind = self.kind(number)
        if kind not in ("int", "float"):
            raise SQLError(f"{text_of(node)} needs a number, not {kind}")
        times: Any = self._wide(number, node)
        if isinstance(number, Const):
            is_whole = number.value == int(number.value)
            times = int(number.value) if is_whole else float(number.value)
        is_whole = is_whole or kind == "int"
        missing = any_missing(interval, number)
        months, rest = self._parts(interval)
        if not isinstance(rest, Timedelta) or rest:
            rest = self._times_length(rest, times, is_whole, node)
        if isinstance(months, int) and not months:
            assert isinstance(rest, Expr)
            return Val(rest, missing)
        months = months * times
        if not is_whole:
            # (a fraction of a month is one of 30 days)
            whole = _towards_zero(months)
            days = self._times_length(_DAY * 30, months - whole, False, node)
            months, rest = whole, days + rest if isinstance(rest, Expr) else days
        if self.dtype(months).arrow_type is not None:
            months = months.cast("int64[pyarrow]")
        return Span(months, rest, missing)

    def _times_length(
        self,
        size: Timedelta | Expr,
        times: int | float | Expr,
        is_whole: bool,
        node: exp.Expr,
    ) -> Expr:
        if not is_whole and not isinstance(size, Timedelta):
            raise unsupported(node, "a fraction of an interval that differs by row")
        if not isinstance(times, Expr) or self.dtype(times).arrow_type is None:
            product = times * size
            assert isinstance(product, Expr)
            return product
        # Arrow has no product of a fraction and a duration
        if is_whole:
            return times.cast("int64[pyarrow]") * size
        assert isinstance(size, Timedelta)
        micros = (times * (size / _MICROSECOND) + 0.5) // 1
        return micros.cast("int64[pyarrow]") * _MICROSECOND

    def _parts(self, value: Value) -> tuple[int | Expr, Timedelta | Expr]:
        """The months of an interval, and the rest of it."""
        if isinstance(value, Span):
            return value.months, value.rest
        if isinstance(value, Val):
            return 0, value.expr
        assert isinstance(value.value, Interval)
        return value.value.months, value.value.rest

    def _negative(self, node: exp.Neg) -> Value:
        value = self.value(node.this)
        if isinstance(value, Const):
            if value.value is None:
                return value
            if isinstance(value.value, Interval):
                return Const(Interval(-value.value.months, -value.value.rest))
            self._number(value, node)
            return Const(-value.value)
        if self.kind(value) == "duration":
            return self._multiplied(value, Const(-1), node)
        return Val(-self._wide(value, node), value.may_miss)

    def _number(self, value: Value, node: exp.Expr) -> Value:
        """``value``, which must be a number."""
        kind = self.kind(value)
        if kind not in ("int", "float", "null", "object", "bool"):
            raise SQLError(f"{text_of(node)} needs a number, not {kind}")
        return value

    def _wide(self, value: Value, node: exp.Expr) -> Expr:
        """A number to compute with. Integers are 64 bits wide: a NumPy int16
        column would wrap around in the sums SQL gives the right answer for."""
        self._number(value, node)
        if isinstance(value, Const):
            return self.expr(value)
        dtype = self.dtype(value.expr)
        narrow = dtype.numpy_dtype is not None and (
            np.dtype(dtype.numpy_dtype).kind in "biu"
            and np.dtype(dtype.numpy_dtype).itemsize < 8
        )
        if not narrow or dtype.category == "object":
            return value.expr
        # (a part of a missing time is a NaN among NumPy integers)
        plain = "Int64" if value.missing else "int64"
        return value.expr.cast(stored_as(dtype, plain, "Int64", "int64[pyarrow]"))

    def as_double(self, value: Value) -> Value:
        """Fractions of 32 bits in 64, for sums that they are too short for."""
        if not isinstance(value, Val):
            return value
        dtype = self.dtype(value.expr)
        if dtype.arrow_type is not None:
            is_short = pa.types.is_float32(dtype.arrow_type)
        else:
            is_short = dtype.numpy_dtype is not None and (
                np.dtype(dtype.numpy_dtype) == np.dtype("float32")
            )
        if not is_short:
            return value
        target = stored_as(dtype, "float64", "Float64", "double[pyarrow]")
        return Val(value.expr.cast(target), value.may_miss)

    def as_float(self, value: Val) -> Val:
        dtype = self.dtype(value.expr)
        if self.kind(value) == "float":
            return value
        target = stored_as(dtype, "float64", "Float64", "double[pyarrow]")
        return Val(value.expr.cast(target), value.may_miss)

    def _arithmetic(self, node: exp.Binary) -> Value:
        only(node, "this", "expression", "typed", "safe")
        left, right = self.value(node.this), self.value(node.expression)
        kinds = self.kind(left), self.kind(right)
        if isinstance(node, (exp.Add, exp.Sub)) and (
            {"time", "date", "duration"} & set(kinds)
        ):
            return self._time_arithmetic(node, left, right)
        op = _ARITHMETIC[type(node)]
        if NULL in (left, right):
            return NULL
        if isinstance(left, Const) and isinstance(right, Const):
            if isinstance(node, exp.Mul) and "duration" in kinds:
                if kinds[0] != "duration":
                    left, right = right, left
                self._number(right, node)
                return Const(left.value.times(right.value, node))
            self._number(left, node)
            self._number(right, node)
            if float in (type(left.value), type(right.value)):
                return Const(op(float(left.value), float(right.value)))
            return Const(op(left.value, right.value))
        if isinstance(node, exp.Mul) and kinds.count("duration") == 1:
            if kinds[0] != "duration":
                left, right = right, left
            return self._multiplied(left, right, node)
        missing = any_missing(left, right)
        return Val(op(self._wide(left, node), self._wide(right, node)), missing)

    def _divide(self, node: exp.Div | exp.IntDiv | exp.Mod) -> Value:
        """``/``, and the quotient and remainder of integers, which in SQL go
        towards zero (Python's go down). A quotient of integers by zero is NULL."""
        only(node, "this", "expression", "typed", "safe")
        left, right = self.value(node.this), self.value(node.expression)
        if NULL in (left, right):
            return NULL
        kinds = {self.kind(left), self.kind(right)}
        whole = isinstance(node, (exp.IntDiv, exp.Mod)) or (
            # in some dialects 7 / 2 is 3
            bool(node.args.get("typed")) and kinds == {"int"}
        )
        if isinstance(left, Const) and isinstance(right, Const):
            self._number(left, node)
            self._number(right, node)
            if not right.value:
                if not whole and left.value:
                    return Const(math.copysign(math.inf, left.value))
                return NULL
            if not whole:
                return Const(Decimal(left.value) / Decimal(right.value))
            x, y = Decimal(left.value), Decimal(right.value)
            if not x.is_finite() or not y.is_finite():
                raise unsupported(node, "of an infinite number")
            with localcontext(prec=_MANY_DIGITS):
                result = x % y if isinstance(node, exp.Mod) else x // y
            is_whole = isinstance(node, exp.IntDiv) or kinds == {"int"}
            return Const(int(result) if is_whole else result)
        a, b = self._wide(left, node), self._wide(right, node)
        if not whole:
            # (0 / 0 is NaN, which is a missing value in pandas)
            sure = isinstance(right, Const) and bool(right.value)
            return Val(a / b, any_missing(left) if sure else True)
        missing = any_missing(left, right)
        if isinstance(right, Const):
            if not right.value:
                return NULL
            size: Expr = lit(
                abs(right.value) if kinds == {"int"} else float(abs(right.value))
            )
        else:
            missing = True
            size = abs(self.only_where(b != 0, b))
        if isinstance(node, exp.Mod):
            rest = abs(a) % size
            if len({self.dtype(expr).na_semantics for expr in (a, size)}) > 1:
                # (a masked column and an Arrow column have no ``%`` together)
                rest = abs(a) - abs(a) // size * size
            if isinstance(left, Const):
                return Val(-rest if left.value < 0 else rest, missing)
            return Val(when(a < 0).then(-rest).otherwise(rest), missing)
        quotient_ = abs(a) // size
        if isinstance(left, Const):
            negative = (b >= 0) if left.value < 0 else (b < 0)
        elif isinstance(right, Const):
            negative = (a >= 0) if right.value < 0 else (a < 0)
        else:
            negative = (a < 0) != (b < 0)
        return Val(when(negative).then(-quotient_).otherwise(quotient_), missing)

    def _time_arithmetic(
        self, node: exp.Add | exp.Sub, left: Value, right: Value
    ) -> Value:
        if NULL in (left, right):
            return NULL
        sign = 1 if isinstance(node, exp.Add) else -1
        if self.kind(left) == "duration" and self.kind(right) in ("time", "date"):
            if sign < 0:
                raise SQLError(
                    f"cannot subtract a time from a duration: {text_of(node)}"
                )
            left, right = right, left
        if self.kind(right) == "duration":
            if self.kind(left) == "duration":
                return self._sum_of_intervals(left, right, sign)
            return self.shifted(left, right, sign, node)
        if self.kind(left) == "text" or self.kind(right) == "text":
            other = "time"
            left, right = (
                Const(_constant_for(v.value, other)) if isinstance(v, Const) else v
                for v in (left, right)
            )
        dates = self._is_date(left), self._is_date(right)
        if isinstance(left, Const) and isinstance(right, Const):
            if isinstance(left.value, Timestamp) and type(right.value) is int:
                return Const(left.value + sign * Timedelta(days=right.value), dates[0])
            if sign > 0 or isinstance(left.value, int):
                raise unsupported(node)
            apart = left.value - right.value
            return Const(apart.days) if all(dates) else Const(Interval(0, apart))
        a, b = self.moment(left), self.moment(right)
        missing = any_missing(left, right)
        if all(dates) and sign < 0:
            return Val((a - b) // Timedelta(days=1), missing)
        if self.kind(right) == "int" or self.kind(left) == "int":
            if self.kind(left) == "int":
                raise unsupported(node)
            days = b * Timedelta(days=1)
            return Val(a + days if sign > 0 else a - days, missing, dates[0])
        return Val(a + b if sign > 0 else a - b, missing)

    def _is_date(self, value: Value) -> bool:
        return value.is_date or self.kind(value) == "date"

    def _sum_of_intervals(self, left: Value, right: Value, sign: int) -> Value:
        (months, rest), (more_months, more) = self._parts(left), self._parts(right)
        months = months + sign * more_months
        rest = rest + more if sign > 0 else rest - more
        if isinstance(months, int) and isinstance(rest, Timedelta):
            return Const(Interval(months, rest))
        missing = any_missing(left, right)
        if isinstance(months, int) and not months and not isinstance(rest, Timedelta):
            return Val(rest, missing)
        return Span(months, rest, missing)

    def shifted(self, value: Value, by: Value, sign: int, node: exp.Expr) -> Value:
        """A time plus or minus an interval."""
        if self.kind(value) not in _DATES | {"text"}:
            raise SQLError(f"{text_of(node)} needs a time, not {self.kind(value)}")
        months, rest = self._parts(by)
        if isinstance(value, Const):
            value = Const(as_time(value.value))
            if isinstance(months, int) and isinstance(rest, Timedelta):
                later = value.value + DateOffset(months=sign * months)
                return Const(later + sign * rest)
        elif _has_zone(self.dtype(value.expr)) and not (
            isinstance(rest, Timedelta)
            and rest % Timedelta(days=1)
            and isinstance(months, int)
            and not months
        ):
            # (a day there can have 23 or 25 hours)
            raise unsupported(node, "adding days to a time with a time zone")
        moved = self.moment(value)
        if not isinstance(months, int) or months:
            moved = moved + self._days_moved(value, sign * months) * _DAY
        if not isinstance(rest, Timedelta) or rest:
            moved = moved + rest if sign > 0 else moved - rest
        return Val(moved, any_missing(value, by))

    def _days_moved(self, value: Value, months: int | Expr) -> Expr:
        from pandas.lazy.sql_frontend.windows import named

        def keep(expr: Expr) -> Expr:
            return col(named(self, Val(expr, True), "number"))

        if isinstance(value, Const):
            time = value.value
        else:
            time = keep(self.moment(value)).dt
        days = days_moved(time.year, time.month, time.day, months, keep)
        if self.dtype(days).arrow_type is not None:
            # (the year of a missing NumPy time is a NaN, and so a float; Arrow has no
            # product of a float and a duration)
            days = days.cast("int64[pyarrow]")
        return days

    def end_of_text(self, expr: Expr) -> str:
        """The end of a text in a regular expression: Arrow's own columns go to
        RE2, the others follow Python's ``re``."""
        return r"\z" if self.dtype(expr).na_semantics == "arrow" else r"\Z"

    def moment(self, value: Value) -> Expr:
        """A time that arithmetic works on: dates kept as objects are timestamps
        at midnight."""
        if isinstance(value, Val) and self.kind(value) in ("date", "object"):
            return value.expr.dt.floor("D")
        return self.expr(value)

    def _concat(self, node: exp.DPipe) -> Value:
        left, right = self.text(node.this), self.text(node.expression)
        if NULL in (left, right):
            return NULL
        if isinstance(left, Const) and isinstance(right, Const):
            return Const(left.value + right.value)
        missing = any_missing(left, right)
        return Val(self.expr(left) + self.expr(right), missing)

    def text(self, node: exp.Expr) -> Value:
        """``node`` as text."""
        from pandas.lazy.sql_frontend.functions import as_text

        return as_text(self, self.value(node))

    def _case(self, node: exp.Case) -> Value:
        only(node, "this", "ifs", "default")
        cases = []
        for branch in node.args["ifs"]:
            condition = branch.this
            if node.this is not None:
                condition = exp.EQ(this=node.this, expression=condition)
            cases.append((condition, branch.args["true"]))
        return self.choose(cases, node.args.get("default"))

    def _if(self, node: exp.If) -> Value:
        only(node, "this", "true", "false")
        return self.choose([(node.this, node.args["true"])], node.args.get("false"))

    def choose(
        self,
        cases: list[tuple[exp.Expr, exp.Expr]],
        default: exp.Expr | None,
    ) -> Value:
        taken = []
        around, left = self.reached, self.reached
        try:
            for condition, result in cases:
                self.reached = left
                holds = self.definite(condition)
                self.reached = holds if left is None else left & holds
                taken.append((holds, self.value(result)))
                left = ~holds if left is None else left & ~holds
            self.reached = left
            otherwise = self.value(default) if default is not None else NULL
        finally:
            self.reached = around
        return self.pick(taken, otherwise)

    def where_reached(self, value: Val) -> Val:
        """``value`` for a conversion that may fail: only in the rows that need it.
        ``CASE WHEN x <> '' THEN CAST(x AS INTEGER) END`` converts no empty text."""
        if self.reached is None:
            return value
        return Val(self.only_where(self.reached, value.expr), True)

    def pick(self, cases: list[tuple[Expr, Value]], otherwise: Value) -> Value:
        """The value of the first condition that holds."""
        possible: list[tuple[Expr, Value]] = []
        for condition, value in cases:
            node = condition._ir
            if isinstance(node, Literal):
                if not node.value:
                    continue
                otherwise = value
                break
            possible.append((condition, value))
        cases = possible
        if not cases:
            return otherwise
        values = [value for _, value in cases] + [otherwise]
        if all(value == NULL for value in values):
            return NULL
        like = self.common_dtype(values)
        exprs = [
            self._in_storage_of(like, self.expr(value, like))
            for value in values
            if value != NULL
        ]
        if NULL in values:
            exprs = [self.with_room(expr) for expr in exprs]
            # (NULL in the type that they have now, not in the one of ``like``)
            types = [self.dtype(expr) for expr in exprs]
            kind = kind_of(like)
            null = null_like(next((t for t in types if kind_of(t) == kind), types[0]))
            known = iter(exprs)
            exprs = [null if value == NULL else next(known) for value in values]
        built: Any = None
        for (condition, _), expr in zip(cases, exprs[:-1], strict=True):
            built = (when if built is None else built.when)(condition).then(expr)
        result = built.otherwise(None if otherwise == NULL else exprs[-1])
        missing = any_missing(*values)
        return Val(result, missing)

    def _in_storage_of(self, like: LazyDtype, expr: Expr) -> Expr:
        """Whole numbers that stand beside fractions in another storage, as
        fractions: a masked column does not go into a NumPy one."""
        dtype = self.dtype(expr)
        if (
            isinstance(expr._ir, Literal)
            or dtype.na_semantics == like.na_semantics
            or (kind_of(dtype), kind_of(like)) != ("int", "float")
            or (like.arrow_type is not None and pa.types.is_decimal(like.arrow_type))
        ):
            return expr
        return expr.cast(stored_as(like, "float64", "Float64", "double[pyarrow]"))

    def with_room(self, expr: Expr) -> Expr:
        """``expr`` in a type that can hold a missing value: a NumPy column of whole
        numbers or of booleans becomes a masked one."""
        dtype = self.dtype(expr)
        if dtype.na_semantics != "nan" or dtype.numpy_dtype is None:
            return expr
        plain = np.dtype(dtype.numpy_dtype)
        if plain.kind in "iub":
            return expr.cast(masked_name(plain))
        return expr

    def only_where(self, condition: Expr, expr: Expr) -> Expr:
        """``expr`` where ``condition`` is true, else missing."""
        return when(condition).then(self.with_room(expr)).otherwise(None)

    def common_dtype(self, values: Sequence[Value]) -> LazyDtype:
        """The type of the first column among ``values``, else of a constant; they
        must be of one kind."""
        columns: list[Value] = [v for v in values if isinstance(v, Val)]
        given = columns or [v for v in values if v != NULL]
        kinds = {self.kind(v) for v in values if v != NULL}
        for one_kind in _ALIKE:
            if kinds <= one_kind:
                break
        else:
            if len(kinds) > 1:
                raise SQLError(f"values of different types: {', '.join(sorted(kinds))}")
        best = next(
            (v for v in given if self.kind(v) == "float"),
            next((v for v in given if self.kind(v) != "text"), given[0]),
        )
        return self.dtype(self.expr(best))

    # ----------------------------------------------------------------------
    # conditions
    # ----------------------------------------------------------------------

    def _truth_value(self, node: exp.Expr) -> Value:
        true = self.holds(node)
        if true.exact:
            if isinstance(true.expr, bool):
                return Const(true.expr)
            return Val(true.expr, self.dtype(true.expr).nullable)
        false = self.holds(node, want=False)
        if true.expr is False and false.expr is False:
            return NULL
        return Val(
            when(self._never_na(true))
            .then(True)
            .when(self._never_na(false))
            .then(False)
            .otherwise(None),
            True,
        )

    def definite(self, node: exp.Expr, want: bool = True) -> Expr:
        """The rows where ``node`` holds, False (never NA) for the others."""
        return self._never_na(self.holds(node, want))

    def _never_na(self, truth: Truth) -> Expr:
        expr = truth.as_expr()
        if not isinstance(truth.expr, bool) and self.dtype(expr).nullable:
            return expr.fill_null(False)
        return expr

    def holds(self, node: exp.Expr, want: bool = True) -> Truth:
        """The rows where ``node`` is true (``want=False``: false)."""
        if self.known and node in self.known:
            return self.truth(self.known[node], want)
        if isinstance(node, exp.Not):
            return self.holds(node.this, not want)
        if isinstance(node, (exp.And, exp.Or)):
            return self._both(node, want)
        if isinstance(node, tuple(_COMPARE)):
            return self.compare(
                _COMPARE[type(node)],
                self.value(node.this),
                self.value(node.expression),
                want,
            )
        escape = None
        if isinstance(node, exp.Escape):
            only(node, "this", "expression")
            escape = self.constant(node.expression, "ESCAPE", str)
            if len(escape) > 1 or not isinstance(node.this, (exp.Like, exp.ILike)):
                raise unsupported(node)
            node = node.this
        if node.args.get("negate"):
            want = not want
        if isinstance(node, exp.Placeholder):
            return self.subqueries[node.name].holds(self, want)
        if isinstance(node, exp.Boolean):
            return Truth(bool(node.this) is want)
        if isinstance(node, exp.Is):
            return self._is(node, want)
        if isinstance(node, (exp.NullSafeEQ, exp.NullSafeNEQ)):
            same = want is isinstance(node, exp.NullSafeEQ)
            return self.same(self.value(node.this), self.value(node.expression), same)
        if isinstance(node, exp.In):
            return self._in(node, want)
        if isinstance(node, exp.Between):
            return self._between(node, want)
        if isinstance(node, CONDITIONS):
            from pandas.lazy.sql_frontend.functions import text_test

            return text_test(self, node, want, escape)
        return self.truth(self.value(node), want)

    def truth(self, value: Value, want: bool = True) -> Truth:
        """A boolean value as a condition."""
        if isinstance(value, Const):
            if value.value is None:
                return Truth(False, is_exact=False)
            constant = _constant_for(value.value, "bool")
            if not isinstance(constant, (bool, int, float, Decimal)):
                raise SQLError(f"not a condition: {value.value!r}")
            return Truth(bool(constant) is want)
        kind = self.kind(value)
        if kind == "object":
            return Truth(value.expr == want, is_exact=lambda: not value.missing)
        if kind in ("int", "float"):
            return self.compare("ne", value, Const(0), want)
        if kind != "bool":
            raise SQLError(f"a condition must be true or false, not {kind}")
        return Truth(value.expr if want else ~value.expr)

    def _both(self, node: exp.And | exp.Or, want: bool) -> Truth:
        every = isinstance(node, exp.And) is want
        parts = [self.holds(part, want) for part in node.flatten()]
        if any(part.expr is (not every) and part.exact for part in parts):
            return Truth(not every)
        result: Expr | bool = every
        for part in parts:
            if isinstance(part.expr, bool):
                if part.expr is not every:
                    # an unknown one: false for AND, no help for OR
                    if every:
                        return Truth(False, is_exact=False)
                    continue
                if every:
                    continue
            if isinstance(result, bool):
                if not every and result is True:
                    break
                result = part.expr
            elif every:
                result = result & part.as_expr()
            else:
                result = result | part.as_expr()
        return Truth(result, lambda: all(part.exact for part in parts))

    def aligned(self, left: Value, right: Value) -> tuple[Expr, Expr]:
        """Two values as expressions that can be compared."""
        kinds = self.kind(left), self.kind(right)
        if isinstance(left, Val) and isinstance(right, Val):
            if kinds[0] != kinds[1] and {"time"} < set(kinds) <= _DATES:
                return self.moment(left), self.moment(right)
            if "text" in kinds and not set(kinds) <= {"text", "object", "other"}:
                raise SQLError(
                    f"cannot compare a column of {kinds[0]} with one of {kinds[1]}; "
                    "cast one of them"
                )
        if isinstance(left, Const) and isinstance(right, Val):
            right_, left_ = self.aligned(right, left)
            return left_, right_
        if isinstance(left, Val) and isinstance(right, Const):
            constant = right.value
            if kinds[0] == "text" and kinds[1] not in ("text", "object"):
                raise SQLError(
                    f"cannot compare a column of text with {constant!r}; "
                    "cast one of them"
                )
            if (
                kinds[0] in ("date", "object")
                and isinstance(constant, Timestamp)
                and constant != constant.normalize()
            ):
                return self.moment(left), lit(constant)
        if not any(set(kinds) <= alike for alike in _COMPARABLE):
            raise SQLError(f"cannot compare {kinds[0]} with {kinds[1]}")
        a = self.expr(left)
        return a, self.expr(right, self.dtype(a))

    def compare(self, op: str, left: Value, right: Value, want: bool = True) -> Truth:
        if NULL in (left, right):
            return Truth(False, is_exact=False)
        if not want:
            op = _INVERSE[op]
        apply: Callable[[Any, Any], Any] = getattr(operator, op)
        if isinstance(left, Const) and isinstance(right, Const):
            a, b = left.value, right.value
            if isinstance(a, Timestamp) or isinstance(b, Timestamp):
                a, b = _constant_for(a, "time"), _constant_for(b, "time")
            if isinstance(a, str) is not isinstance(b, str):
                a = _constant_for(a, self.kind(right))
                b = _constant_for(b, self.kind(left))
            if isinstance(a, Interval) and isinstance(b, Interval):
                a, b = a.length, b.length
            try:
                return Truth(bool(apply(a, b)))
            except TypeError:
                raise SQLError(f"cannot compare {a!r} with {b!r}") from None
        if isinstance(left, Const):
            # a column on the left: what the file readers and the optimizer know
            left, right, apply = right, left, getattr(operator, _SWAPPED[op])
            op = _SWAPPED[op]
        left_expr, right_expr = self.aligned(left, right)
        result = apply(left_expr, right_expr)
        columns = [
            (value, expr)
            for value, expr in ((left, left_expr), (right, right_expr))
            if isinstance(value, Val)
        ]
        # (of two storages, that of the result is not that of each side)
        mixed = len({self.dtype(expr).na_semantics for _, expr in columns}) > 1
        plain = [
            (value, expr)
            for value, expr in columns
            if mixed or not self._keeps_na(expr)
        ]
        if op == "ne":
            # (a missing value of a NumPy or str column is unequal to all others)
            for value, expr in plain:
                if value.missing:
                    result = result & expr.is_not_null()
        return Truth(result, lambda: not any(value.missing for value, _ in plain))

    def _keeps_na(self, expr: Expr) -> bool:
        """Whether a test of a missing value of ``expr`` is NA, not False."""
        return self.dtype(expr).na_semantics != "nan"

    def same(self, left: Value, right: Value, want: bool = True) -> Truth:
        """IS NOT DISTINCT FROM: equal, or both NULL."""
        if NULL in (left, right):
            other = right if left == NULL else left
            return self._null_test(other, want)
        equal = self._never_na(self.compare("eq", left, right))
        nulls = [self._null_test(value, True).expr for value in (left, right)]
        both = None
        if not any(null is False for null in nulls):
            both = nulls[0] & nulls[1]  # type: ignore[operator]
        result: Expr = equal if both is None else equal | both  # type: ignore[operator]
        return Truth(result if want else ~result)

    def _null_test(self, value: Value, want: bool) -> Truth:
        if isinstance(value, Const):
            return Truth((value.value is None) is want)
        if not value.missing:
            return Truth(not want)
        return Truth(value.expr.is_null() if want else value.expr.is_not_null())

    def _is(self, node: exp.Is, want: bool) -> Truth:
        only(node, "this", "expression", "negate")
        other = node.expression
        if isinstance(other, exp.Null):
            return self._null_test(self.value(node.this), want)
        if isinstance(other, exp.Boolean):
            # never unknown
            holds = self.definite(node.this, bool(other.this))
            return Truth(holds if want else ~holds)
        return self.same(self.value(node.this), self.value(other), want)

    def _between(self, node: exp.Between, want: bool) -> Truth:
        only(node, "this", "low", "high", "negate")
        both = exp.And(
            this=exp.GTE(this=node.this, expression=node.args["low"]),
            expression=exp.LTE(this=node.this, expression=node.args["high"]),
        )
        return self.holds(both, want)

    def _in(self, node: exp.In, want: bool) -> Truth:
        only(node, "this", "expressions", "negate")
        value = self.value(node.this)
        others = [self.value(option) for option in node.expressions]
        if not others:
            raise unsupported(node, "a list without values")
        if value == NULL:
            return Truth(False, is_exact=False)
        known = [o.value for o in others if isinstance(o, Const)]
        if isinstance(value, Const) or len(known) < len(others):
            parts: list[exp.Expr] = [
                exp.EQ(this=node.this, expression=option) for option in node.expressions
            ]
            either = parts[0]
            for part in parts[1:]:
                either = exp.Or(this=either, expression=part)
            return self.holds(either, want)
        has_null = None in known
        self.common_dtype([value, *others])
        kind = self.kind(value)
        listed = [
            float(v) if isinstance(v, Decimal) else v
            for v in (_constant_for(o, kind) for o in known if o is not None)
        ]
        if not listed:
            return Truth(False, is_exact=False)
        if len(listed) == 1 and not has_null:
            return self.compare("eq", value, Const(listed[0]), want)
        test = value.expr.isin(listed)
        if want:
            return Truth(test, lambda: not has_null and not value.missing)
        if has_null:
            return Truth(False, is_exact=False)
        if value.missing:
            return Truth(~test & value.expr.is_not_null(), is_exact=False)
        return Truth(~test)

    def coalesce(self, nodes: Sequence[exp.Expr]) -> Value:
        values = []
        around = self.reached
        try:
            for node in nodes:
                value = self.value(node)
                if value == NULL:
                    continue
                values.append(value)
                if isinstance(value, Val) and value.missing:
                    # (the next one is read where this one is missing)
                    empty = value.expr.is_null()
                    left = self.reached
                    self.reached = empty if left is None else left & empty
        finally:
            self.reached = around
        # nothing after a value that is never missing is read
        for i, value in enumerate(values):
            if isinstance(value, Const) or not value.missing:
                values = values[: i + 1]
                break
        if not values:
            return NULL
        if len(values) == 1:
            return values[0]
        like = self.common_dtype(values)
        exprs = [self.expr(value, like) for value in values]
        last = values[-1]
        return Val(coalesce(*exprs), isinstance(last, Val) and last.missing)


_DAY = Timedelta(days=1)
_SECOND = Timedelta(seconds=1)
_MICROSECOND = Timedelta(microseconds=1)
_DATES = {"time", "date", "object"}
# Kinds that one column can hold (a constant text is read as what it stands for)
_ALIKE = (
    {"int", "float", "bool"},
    {"time", "date", "object", "text"},
    {"object", "text"},
    {"object", "int", "float", "bool"},
)
_COMPARABLE = (
    {"int", "float", "bool", "object"},
    {"text", "object"},
    {"time", "date", "object", "text"},
    {"duration"},
    {"other", "text"},
    {"bool", "text"},
    {"int", "text"},
    {"float", "text"},
)

_CONSTANT_KINDS: tuple[tuple[Any, str], ...] = (
    (bool, "bool"),
    (int, "int"),
    ((float, Decimal), "float"),
    (str, "text"),
    ((Timestamp, datetime.date), "time"),
    ((Interval, Timedelta), "duration"),
)

_ARITHMETIC: dict[type[exp.Expr], Callable[[Any, Any], Any]] = {
    exp.Add: operator.add,
    exp.Sub: operator.sub,
    exp.Mul: operator.mul,
}


_A_DATE = re.compile(r"\s*\d{4}[-/]\d{1,2}[-/]\d{1,2}")
# enough for the largest integers of any database
_MANY_DIGITS = 100


def _towards_zero(x: Expr) -> Expr:
    return when(x < 0).then(-(-x // 1)).otherwise(x // 1)


def _constant_for(constant: object, kind: str) -> object:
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
    time = _constant_for(constant, "time")
    if not isinstance(time, Timestamp):
        raise SQLError(f"not a time: {constant!r}")
    return time


_VALUES: dict[type[exp.Expr], Callable[[Values, Any], Value]] = {
    exp.Column: Values._column_value,
    exp.Literal: Values._literal,
    exp.Null: lambda values, node: NULL,
    exp.Interval: Values._interval,
    exp.Neg: Values._negative,
    exp.Add: Values._arithmetic,
    exp.Sub: Values._arithmetic,
    exp.Mul: Values._arithmetic,
    exp.Div: Values._divide,
    exp.IntDiv: Values._divide,
    exp.Mod: Values._divide,
    exp.DPipe: Values._concat,
    exp.Case: Values._case,
    exp.If: Values._if,
}
