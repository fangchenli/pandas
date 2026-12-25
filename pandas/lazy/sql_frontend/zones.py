"""Times with a time zone.

A column keeps the zone that it has: its parts, its days and its text are those of the
clocks there. Where a time without a zone meets one, it is read in the zone of the
other, and in UTC where there is none (``CAST(x AS TIMESTAMPTZ)``).
"""

from __future__ import annotations

from datetime import timezone
from typing import TYPE_CHECKING
from zoneinfo import (
    ZoneInfo,
    ZoneInfoNotFoundError,
)

from pandas import (
    Timedelta,
    Timestamp,
)
from pandas.lazy.expr import (
    Expr,
    col,
    when,
)
from pandas.lazy.sql_frontend.errors import SQLError
from pandas.lazy.sql_frontend.kinds import (
    NULL,
    Const,
    Val,
    as_time,
    zone_held,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pandas.lazy.sql_frontend.kinds import (
        Value,
    )
    from pandas.lazy.sql_frontend.values import (
        Values,
    )

UTC = "UTC"
_MINUTE = Timedelta(minutes=1)


def zone_named(name: str) -> str:
    """The name of a zone as Arrow and pandas know it."""
    if name.upper() in ("UTC", "GMT", "Z", "ZULU"):
        return UTC
    try:
        ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError, OSError):
        raise SQLError(f"unknown time zone: {name!r}") from None
    return name


def zone_of(values: Values, value: Value) -> str | None:
    """The time zone of a time, or None for a time without one and for what is no
    time."""
    if isinstance(value, Const):
        given = value.value
        if not isinstance(given, Timestamp) or given.tz is None:
            return None
        if isinstance(given.tz, timezone):
            # (a number of hours, as of the clock of this machine)
            return UTC if not given.utcoffset() else given.strftime("%:z")
        return str(given.tz)
    return zone_held(values.dtype(value.expr))


def wall_time(values: Values, value: Value) -> Value:
    """What the clocks in its zone show at a time; one without a zone as it is."""
    if zone_of(values, value) is None:
        return value
    if isinstance(value, Const):
        return Const(value.value.tz_localize(None))
    return Val(value.expr.dt.tz_localize(None), value.may_miss)


def in_utc(values: Values, value: Value) -> Value:
    """A time with a zone as one in UTC without it."""
    if isinstance(value, Const):
        return Const(value.value.tz_convert(None))
    return Val(value.expr.dt.tz_convert(None), value.may_miss)


def moved_to(values: Values, value: Value, zone: str) -> Value:
    """A time with a zone at the same moment in another zone."""
    if zone_of(values, value) in (zone, None):
        return value
    if isinstance(value, Const):
        return Const(value.value.tz_convert(zone))
    return Val(value.expr.dt.tz_convert(zone), value.may_miss)


def read_in(values: Values, value: Value, zone: str) -> Value:
    """The moment at which the clocks in ``zone`` show a time that has no zone.

    A time that they show twice is the second one, and one that they leave out is as
    long after the change as it is after the hour that is left out, as in DuckDB.
    """
    if value == NULL:
        return NULL
    if isinstance(value, Const):
        time = as_time(value.value)
        if time.tz is not None:
            return Const(time.tz_convert(zone))
        moment = time.tz_localize(zone, ambiguous=False, nonexistent="shift_backward")
        return Const(moment + (time - moment.tz_localize(None)))
    x = values.moment(value)
    if zone == UTC:
        return Val(x.dt.tz_localize(UTC), value.may_miss)
    x = _once(values, x)
    moments = x.dt.tz_localize(zone, ambiguous=False, nonexistent="shift_backward")
    moments = _once(values, moments)
    return Val(moments + (x - moments.dt.tz_localize(None)), value.may_miss)


def _once(values: Values, expr: Expr) -> Expr:
    """``expr`` as a column, for one that is read more than once."""
    from pandas.lazy.sql_frontend.windows import named

    return col(named(values, Val(expr, True), "time"))


def in_zone(values: Values, value: Value, zone: str) -> Value:
    """A time with or without a zone as one in ``zone``."""
    if zone_of(values, value) is None:
        return read_in(values, value, zone)
    return moved_to(values, value, zone)


def first_moment(values: Values, value: Value) -> Timestamp:
    """A time of the same type, to stand for a missing one."""
    return Timestamp(0, tz=zone_of(values, value))


def in_one_zone(
    values: Values, times: Sequence[Value], of_one_type: bool
) -> list[Value]:
    """Times that meet, all with a zone if one of them has one.

    ``of_one_type``: they become one column, so also the constants decide, and all get
    the same zone. Else columns without a zone stay as they are beside constants, which
    is cheaper and lets a file skip rows.
    """
    zones = {zone_of(values, value) for value in times if isinstance(value, Val)}
    column_zones = zones - {None}
    constant_zones = {
        zone_of(values, value) for value in times if isinstance(value, Const)
    } - {None}
    if not column_zones | constant_zones:
        return list(times)
    if not column_zones and not of_one_type and None in zones:
        return [
            wall_time(values, value) if isinstance(value, Const) else value
            for value in times
        ]
    first = next(
        zone
        for kind in (Val, Const)
        for value in times
        if isinstance(value, kind) and (zone := zone_of(values, value)) is not None
    )
    result = []
    for value in times:
        kind = values.kind(value)
        if value == NULL or kind not in ("time", "date", "text"):
            result.append(value)
        elif kind == "text" and isinstance(value, Val):
            result.append(value)
        else:
            result.append(in_zone(values, value, first))
    return result


def in_one_type(*sides: tuple[Values, Val]) -> list[Val]:
    """Times of two tables to join on. Those with zones that are not of the very same
    type become times in UTC."""
    times = [value for _, value in sides]
    dtypes = {values.dtype(value.expr) for values, value in sides}
    zone = next((zone for values, x in sides if (zone := zone_of(values, x))), None)
    if zone is None or len(dtypes) == 1:
        return times
    result = []
    for values, value in sides:
        has_zone = zone_of(values, value) is not None
        moment = value if has_zone else read_in(values, value, zone)
        moment = in_utc(values, moment)
        assert isinstance(moment, Val)
        result.append(moment)
    return result


def offset_text(value: Expr) -> Expr:
    """How far the clocks are ahead of UTC, as SQL writes it: +02, -03:30."""
    ahead = value.dt.tz_localize(None) - value.dt.tz_convert(None)
    minutes = ahead // _MINUTE
    size = when(minutes < 0).then(-minutes).otherwise(minutes)
    sign = when(minutes < 0).then("-").otherwise("+")
    hours, rest = (_two_digits(part) for part in (size // 60, size % 60))
    return sign + hours + when(size % 60 == 0).then("").otherwise(":" + rest)


def _two_digits(number: Expr) -> Expr:
    return number.cast("int64[pyarrow]").cast("str").str.zfill(2)
