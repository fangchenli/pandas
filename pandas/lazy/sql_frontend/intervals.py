"""Lengths of time: constants, and the arithmetic of months.

A month has no fixed length, so an interval is a number of months and a rest of a
fixed length."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import (
    Decimal,
    InvalidOperation,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

from pandas import Timedelta
from pandas.lazy.expr import (
    Expr,
    when,
)
from pandas.lazy.sql_frontend.errors import unsupported

if TYPE_CHECKING:
    from collections.abc import Callable

    from sqlglot import exp


_DAY = Timedelta(days=1)
_NOTHING = Timedelta(0)


@dataclass(frozen=True)
class Interval:
    """An INTERVAL constant.

    ``clock`` is the part of ``rest`` that was given in hours or less. The other part is
    days, which are not always 24 hours where the clocks change.
    """

    months: int
    rest: Timedelta
    clock: Timedelta = _NOTHING

    @property
    def length(self) -> Timedelta:
        """To compare by: a month is 30 days, as in other databases."""
        return self.rest + self.months * Timedelta(days=30)

    def __neg__(self) -> Interval:
        return Interval(-self.months, -self.rest, -self.clock)

    def __add__(self, other: Interval) -> Interval:
        return Interval(
            self.months + other.months,
            self.rest + other.rest,
            self.clock + other.clock,
        )

    def times(self, number: int | float | Decimal, node: exp.Expr) -> Interval:
        if self.months and number != int(number):
            raise unsupported(node, "a fraction of a month")
        rest = self.rest * float(number)
        # (half a day is 12 hours)
        days = (self.rest - self.clock) * float(number)
        whole = Timedelta(days=int(days / _DAY))
        return Interval(self.months * int(number), rest, rest - whole)


# units of a fixed length, as Timedelta names them
_UNITS: dict[str, Any] = {
    "week": "W",
    "day": "D",
    "hour": "h",
    "minute": "min",
    "second": "s",
    "millisecond": "ms",
    "microsecond": "us",
}
_MONTHS = {"month": 1, "mon": 1, "quarter": 3, "year": 12}


def make_interval(number: str, unit: str, node: exp.Expr) -> Interval:
    try:
        amount = Decimal(number)
    except InvalidOperation:
        raise unsupported(node) from None
    unit = unit.lower().rstrip("s")
    months = _MONTHS.get(unit)
    if months is not None:
        if amount != int(amount):
            raise unsupported(node, "a fraction of a month")
        return Interval(int(amount) * months, Timedelta(0))
    unit = {"min": "minute", "sec": "second"}.get(unit, unit)
    if unit not in _UNITS:
        raise unsupported(node, f"the unit {unit}")
    size = Timedelta(float(amount), unit=_UNITS[unit])
    assert isinstance(size, Timedelta)
    clock = size
    if unit in ("day", "week"):
        clock = size - Timedelta(days=int(size / _DAY))
    return Interval(0, size, clock)


def days_moved[Whole: (int, Expr)](
    year: Whole,
    month: Whole,
    day: Whole,
    months: int | Expr,
    keep: Callable[[Expr], Expr],
) -> Expr:
    """How many days later a date is after a number of months: on the same day of the
    month, or on the last one of a shorter month. ``keep`` makes a column of what is
    read many times."""
    start = year * 12 + (month - 1)
    end = months + start
    # (a constant date and a constant number of months need no engine)
    assert isinstance(end, Expr)
    end = keep(end)
    first = keep(_first_day(end))
    length = _first_day(end + 1) - first
    before = _first_day(start) if isinstance(start, int) else _first_day(keep(start))
    shorter = keep(length - day)
    return first - before + when(shorter < 0).then(shorter).otherwise(0)


def _first_day[Whole: (int, Expr)](month: Whole) -> Whole:
    """The number of the first day of a month, both counted from the year 0. Its year
    begins in March, so that a leap day is the last of a year."""
    shifted = month - 2
    year = shifted // 12
    past = shifted - year * 12
    days = year * 365 + year // 4 - year // 100 + year // 400
    return days + (past * 153 + 2) // 5
