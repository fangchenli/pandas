"""The frame of a window function: which rows of the partition it reads."""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Literal,
    NamedTuple,
    TypeAlias,
)

from sqlglot import exp

from pandas.lazy.sql_frontend.errors import (
    SQLError,
    only,
    unsupported,
)
from pandas.lazy.sql_frontend.intervals import Interval

if TYPE_CHECKING:
    from pandas.lazy.sql_frontend.values import (
        Values,
    )


# A number of rows, or a distance between two values of the order
Distance: TypeAlias = int | Interval


class Part(NamedTuple):
    """The rows on one side of the current one, by their distance from it."""

    ahead: bool
    # 0 with the rows equal to the current one, None without them
    near: Distance | None
    # None for all of them
    far: Distance | None


class Frame(NamedTuple):
    # "rows": the ends count rows; "values": they are distances in the order, and
    # an end at the current row includes the rows equal to it
    kind: Literal["rows", "values"]
    # distances from the current row, negative before it; None for no end
    start: Distance | None = None
    end: Distance | None = None

    @property
    def is_partition(self) -> bool:
        return self.start is None and self.end is None

    @property
    def has_distance(self) -> bool:
        """Whether an end is a distance in the order."""
        return self.kind == "values" and bool(self.start or self.end)

    @property
    def is_between_values(self) -> bool:
        """Whether it starts and ends, and one of the ends is such a distance."""
        return self.has_distance and self.start is not None and self.end is not None

    @property
    def has_current(self) -> bool:
        """Whether the current row is in it."""
        return (self.start is None or _size(self.start) <= 0) and (
            self.end is None or _size(self.end) >= 0
        )

    def parts(self) -> list[Part]:
        """The frame as rows up to the current one, rows from it on, or both."""
        start, end = self.start, self.end
        if end is not None and _size(end) <= 0:
            return [Part(False, -end, None if start is None else -start)]
        if start is not None and _size(start) >= 0:
            return [Part(True, start, end)]
        return [
            Part(False, 0, None if start is None else -start),
            # (the current row and its equals are in the first part)
            Part(True, 1 if self.kind == "rows" else None, end),
        ]


def _size(distance: Distance) -> int:
    return distance.length.value if isinstance(distance, Interval) else distance


def frame_of(values: Values, node: exp.Window) -> Frame:
    spec = node.args.get("spec")
    ordered = node.args.get("order") is not None
    if spec is None:
        return Frame("values", None, 0 if ordered else None)
    only(spec, "kind", "start", "start_side", "end", "end_side")
    kind = str(spec.args.get("kind")).upper()
    start = _end(values, node, kind, "start")
    end = _end(values, node, kind, "end")
    if kind != "ROWS" and not ordered:
        # (all rows are equal in no order)
        if {start, end} <= {None, 0}:
            return Frame("values")
        raise SQLError("a RANGE of values needs an ORDER BY in the window")
    frame = Frame("rows" if kind == "ROWS" else "values", start, end)
    if start is not None and end is not None and _size(start) > _size(end):
        raise SQLError("a window frame must start before it ends")
    return frame


def _end(values: Values, node: exp.Window, kind: str, which: str) -> Distance | None:
    """One end of the frame, as a distance from the current row."""
    spec = node.args["spec"]
    end, side = spec.args.get(which), spec.args.get(f"{which}_side")
    side = side.upper() if side else None
    if end is None or (isinstance(end, str) and end.upper() == "CURRENT ROW"):
        return 0
    if isinstance(end, str) and end.upper() == "UNBOUNDED":
        if side != ("PRECEDING" if which == "start" else "FOLLOWING"):
            raise SQLError(f"a window frame cannot {which} at UNBOUNDED {side}")
        return None
    if not isinstance(end, exp.Expr) or kind not in ("ROWS", "RANGE"):
        raise unsupported(node, "this window frame")
    types = int if kind == "ROWS" else (int, Interval)
    distance = values.constant(end, "the size of a window", types)
    if isinstance(distance, Interval) and distance.months * distance.rest.value < 0:
        raise unsupported(node, "a window of some months less some days")
    if not _size(distance):
        return 0
    if _size(distance) < 0:
        raise SQLError("the size of a window cannot be negative")
    return -distance if side == "PRECEDING" else distance
