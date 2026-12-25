"""``TRY_CAST``: a conversion that gives NULL for what it cannot convert.

The engine converts a whole column or raises. So the values that can be converted are
found first, and only they are.
"""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
)

import re

import numpy as np
from sqlglot import exp

from pandas.lazy.expr import (
    coalesce,
    col,
    when,
)
from pandas.lazy.sql_frontend.errors import (
    SQLError,
    UnsupportedSQLError,
    only,
    unsupported,
)
from pandas.lazy.sql_frontend.functions import (
    FLOATS,
    INTEGERS,
    TEXTS,
    TIMES,
    cast,
    to_float,
    to_integer,
    to_nearest,
    rounded,
)
from pandas.lazy.sql_frontend.kinds import (
    NULL,
    Const,
    Val,
)

from pandas.lazy.sql_frontend.windows import named

if TYPE_CHECKING:
    from pandas.lazy.expr import Expr
    from pandas.lazy.sql_frontend.kinds import (
        Value,
    )
    from pandas.lazy.sql_frontend.values import (
        Values,
    )

_T = exp.DataType.Type
_DIGITS = r"[0-9]+(?:_[0-9]+)*"
_NUMBER = (
    rf"\s*[+-]?(?:{_DIGITS}(?:\.(?:{_DIGITS})?)?|\.{_DIGITS})"
    rf"(?:[eE][+-]?{_DIGITS})?\s*"
)
_INFINITY = r"\s*[+-]?[iI][nN][fF](?:[iI][nN][iI][tT][yY])?\s*"
_LARGEST = str(2**63 - 1)
_YES = ["true", "t", "yes", "y", "1"]
_NO = ["false", "f", "no", "n", "0"]


def _days() -> str:
    """The days that are in the calendar, with one of four separators."""
    leap = (
        r"(?:[0-9]{2}(?:0[48]|[2468][048]|[13579][26])"
        r"|(?:[02468][048]|[13579][26])00)"
    )
    written = []
    for between in ("-", "/", " ", r"\\"):
        day = between.join(["{}", "{}", "{}"])
        written += [
            day.format(
                "[0-9]{4}", "(?:0?[13578]|1[02])", "(?:0?[1-9]|[12][0-9]|3[01])"
            ),
            day.format("[0-9]{4}", "(?:0?[469]|11)", "(?:0?[1-9]|[12][0-9]|30)"),
            day.format("[0-9]{4}", "0?2", "(?:0?[1-9]|1[0-9]|2[0-8])"),
            day.format(leap, "0?2", "29"),
        ]
    return f"(?:{'|'.join(written)})"


_ZONE = r"(?:\s*(?:Z|UTC|[+-][0-9]{2}(?::?[0-9]{2})?))"
# (24:00 is let through: it is the next day in DuckDB, and an error here)
_CLOCK = (
    r"(?:(?:[01]?[0-9]|2[0-3]):[0-5]?[0-9](?::[0-5]?[0-9](?:\.[0-9]*)?)?|24:00(?::00)?)"
)
_DAY = rf"\s*{_days()}"
_MOMENT = rf"{_DAY}(?:(?:\s+|T){_CLOCK}{_ZONE}?\s*)?"

# How a time is written before it is converted
_CLEANED = (
    # without its zone, which DuckDB passes over
    (rf"(:[0-9.]+){_ZONE}\s*$", r"\1"),
    (r"^\s*([0-9]+)[/ \\]([0-9]+)[/ \\]", r"\1-\2-"),
    # no more digits than those of microseconds
    (r"(\.[0-9]{6})[0-9]+", r"\1"),
)


def try_cast(values: Values, node: exp.TryCast) -> Value:
    only(node, "this", "to", "_type", "safe")
    plain = exp.Cast(this=node.this, to=node.args["to"])
    target = node.args["to"].this
    value = values.value(node.this)
    if isinstance(value, Const):
        if target is _T.BOOLEAN and isinstance(value.value, str):
            word = value.value.lower()
            return Const(word in _YES) if word in (*_YES, *_NO) else NULL
        is_number = target in (*INTEGERS, *FLOATS, _T.DECIMAL)
        if is_number and isinstance(value.value, str):
            if not re.fullmatch(f"{_NUMBER}|{_INFINITY}", value.value):
                return NULL
        if (target is _T.DATE or target in TIMES) and isinstance(value.value, str):
            text = value.value
            if not re.fullmatch(_time_pattern(target is _T.DATE), text):
                return NULL
            for pattern, kept in _CLEANED:
                text = re.sub(pattern, kept, text)
            plain.set("this", exp.Literal.string(text.strip()))
        try:
            result = cast(values, plain)
        except UnsupportedSQLError:
            raise
        except (SQLError, ValueError, OverflowError):
            return NULL
        return result if _fits(result, node) else NULL
    kind = values.kind(value)
    if kind == "text" and values.dtype(value.expr).categorical is not None:
        value = Val(value.expr.cast("str"), value.may_miss)
    if target in INTEGERS and kind in ("text", "int", "float"):
        return _integer(values, value, INTEGERS[target], plain)
    if target is _T.DECIMAL and kind in ("text", "int", "float"):
        return _decimal(values, value, node, plain)
    if kind == "text":
        if target in FLOATS:
            return to_float(values, _number(values, value), FLOATS[target], plain)
        if target is _T.BOOLEAN:
            return _bool(value)
        if target is _T.DATE or target in TIMES:
            return _time(values, value, target is _T.DATE)
        if target not in TEXTS:
            raise unsupported(node)
    # (the rest fails for no value, or for all of them)
    return cast(values, plain)


def _fits(value: Value, node: exp.TryCast) -> bool:
    if not isinstance(value, Const) or value.value is None:
        return True
    to = node.args["to"]
    if to.this in INTEGERS:
        limits = np.iinfo(INTEGERS[to.this])
        return limits.min <= value.value <= limits.max
    if to.this is _T.DECIMAL:
        return bool(abs(value.value) < _limit(to))
    return True


def _matching(values: Values, text: Expr, pattern: str) -> Expr:
    end = values.end_of_text(text)
    return text.str.match(f"(?:{pattern}){end}").fill_null(False)


def _digits_only(text: Expr) -> Expr:
    """A number as text without what the conversion does not read."""
    return text.str.replace(r"^\s*\+|[\s_]", "", regex=True)


def _number(values: Values, value: Val) -> Val:
    """The text ``value`` as a float, NULL where it is not a number."""
    text = value.expr
    is_number = _matching(values, text, f"{_NUMBER}|{_INFINITY}")
    kept = Val(values.only_where(is_number, _digits_only(text)), True)
    number = to_float(values, kept, "float64", exp.Cast(this=exp.null()))
    assert isinstance(number, Val)
    return _column(values, number)


def _column(values: Values, value: Val) -> Val:
    """``value`` as a column: what is read many times is computed once."""
    return Val(col(named(values, value, "number")), value.may_miss)


def _integer(values: Values, value: Val, name: str, node: exp.Cast) -> Value:
    kind = values.kind(value)
    if name == "uint64":
        raise unsupported(node, "TRY_CAST to an unsigned integer of 64 bits")
    if kind == "text":
        # whole numbers of 64 bits as they are, others through a float
        text = value.expr
        digits = _digits_only(text)
        is_long = _matching(values, text, r"\s*[+-]?[1-9][0-9]{18}\s*")
        size = digits.str.replace("-", "", regex=False)
        fits = (size <= _LARGEST) | (digits == str(-(2**63)))
        is_short = _matching(values, text, r"\s*[+-]?(?:[0-9]_?){0,17}[0-9]\s*")
        is_whole = is_short | (is_long & fits.fill_null(False))
        whole = Val(values.only_where(is_whole, digits), True)
        exact = to_integer(values, whole, "int64", node)
        assert isinstance(exact, Val)
        number = rounded(values, _number(values, value), 0)
        assert isinstance(number, Val)
        number = Val(values.only_where(~is_long, number.expr), True)
        other = _within(values, number, "int64")
        nearest = to_integer(values, other, "int64", node)
        assert isinstance(nearest, Val)
        value = _column(values, Val(coalesce(exact.expr, nearest.expr), True))
    elif kind == "float":
        value = _column(values, to_nearest(values, value))
    dtype = values.dtype(value.expr).numpy_dtype
    if kind != "text" and dtype is not None and np.can_cast(dtype, name):
        return to_integer(values, value, name, node)
    return to_integer(values, _within(values, value, name), name, node)


def _within(values: Values, value: Val, integers: str) -> Val:
    """Only the numbers of a type of integers. The end is not one itself: as a float
    the largest of 64 bits is rounded to a number that is too large."""
    x, limits = value.expr, np.iinfo(integers)
    if values.kind(value) == "int":
        fits = (x >= int(limits.min)) & (x <= int(limits.max))
    else:
        fits = (x >= float(limits.min)) & (x < float(limits.max + 1))
    return Val(values.only_where(fits.fill_null(False), x), True)


def _limit(to: exp.DataType) -> int:
    """What a DECIMAL(digits, of them after the point) must be less than."""
    given = [int(size.name) for size in to.expressions] or [18, 3]
    return 10 ** (given[0] - (given[1] if len(given) > 1 else 0))


def _decimal(values: Values, value: Val, node: exp.TryCast, plain: exp.Cast) -> Value:
    if values.kind(value) == "text":
        value = _number(values, value)
    to = node.args["to"]
    digits = int(to.expressions[1].name) if len(to.expressions) > 1 else 0
    number = to_float(values, value, "float64", plain)
    result = rounded(values, number, digits if to.expressions else 3)
    assert isinstance(result, Val)
    result = _column(values, result)
    fits = (abs(result.expr) < float(_limit(to))).fill_null(False)
    return Val(values.only_where(fits, result.expr), True)


def _bool(value: Val) -> Val:
    text = value.expr.str.lower()
    is_yes, is_no = (text.isin(words).fill_null(False) for words in (_YES, _NO))
    return Val(when(is_yes | is_no).then(is_yes).otherwise(None), True)


def _time_pattern(is_date: bool) -> str:
    return rf"{_DAY}\s*|{_MOMENT}" if is_date else _MOMENT


def _time(values: Values, value: Val, is_date: bool) -> Value:
    text = value.expr
    is_time = _matching(values, text, _time_pattern(is_date))
    plain = text
    for pattern, kept in _CLEANED:
        plain = plain.str.replace(pattern, kept, regex=True)
    time = values.only_where(is_time, plain.str.strip()).cast("datetime64[us]")
    if is_date:
        return Val(time.dt.floor("D"), True, is_date=True)
    return Val(values.moment(Val(time, True)), True)
