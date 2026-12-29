"""Window functions of a query: the rows are sorted by partition and order once
for each window, and each function is then a lazy ``over``."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    NamedTuple,
)

from sqlglot import exp

from pandas import (
    Timedelta,
    Timestamp,
)
from pandas.lazy.expr import (
    Expr,
    col,
    lit,
    when,
)
from pandas.lazy.frame import LazyDataFrame
from pandas.lazy.ir import FieldRef
from pandas.lazy.plan import Sort
from pandas.lazy.sql_frontend.aggregates import share_of
from pandas.lazy.sql_frontend.binder import parts_of
from pandas.lazy.sql_frontend.errors import (
    SQLError,
    UnsupportedSQLError,
    only,
    text_of,
    unsupported,
)
from pandas.lazy.sql_frontend.frames import frame_of
from pandas.lazy.sql_frontend.intervals import Interval
from pandas.lazy.sql_frontend.kinds import (
    NULL,
    Const,
    Val,
    kind_of,
    stored_as,
)
from pandas.lazy.sql_frontend.zones import (
    UTC,
    first_moment,
    in_utc,
    moved_to,
    read_in,
    zone_of,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )

    from pandas.lazy.sql_frontend.frames import (
        Distance,
        Frame,
        Part,
    )
    from pandas.lazy.sql_frontend.kinds import (
        Value,
    )
    from pandas.lazy.sql_frontend.names import (
        Missing,
        Names,
    )
    from pandas.lazy.sql_frontend.values import (
        Values,
    )


class SortKey(NamedTuple):
    node: exp.Expr
    descending: bool
    nulls_first: bool


def sort_key(node: exp.Expr) -> SortKey:
    if not isinstance(node, exp.Ordered):
        return SortKey(node, False, False)
    only(node, "this", "desc", "nulls_first")
    return SortKey(
        node.this, bool(node.args.get("desc")), bool(node.args.get("nulls_first"))
    )


def in_order(
    frame: LazyDataFrame, names: list[str], descending: list[bool]
) -> LazyDataFrame:
    """``frame`` in the order of ``names``. SQL promises none for rows that tie."""
    plan = frame.sort(*names, descending=descending)._plan
    assert isinstance(plan, Sort)
    return LazyDataFrame(replace(plan, any_ties=True), frame._schema)


def add_sort_keys(
    values: Values, keys: list[tuple[Value, bool, bool]]
) -> tuple[list[str], list[bool]]:
    """Columns to sort by, for ``(value, descending, nulls first)`` each. The engine
    puts missing values last, whatever the direction."""
    names, descending = [], []
    for value, down, nulls_first in keys:
        if isinstance(value, Const):
            continue
        if values.kind(value) == "nested":
            raise UnsupportedSQLError("ORDER BY lists or structs")
        if nulls_first and value.missing:
            flag = values.names.fresh("is null", False)
            values.relation.add(value.expr.is_null().alias(flag))
            names.append(flag)
            descending.append(True)
        names.append(named(values, value, "order"))
        descending.append(down)
    return names, descending


def named(values: Values, value: Val, hint: str) -> str:
    """The name of a column of the relation that holds ``value``."""
    if isinstance(value.expr._ir, FieldRef):
        return value.expr._ir.name
    name = named_like(values.names, hint, value, value.may_miss)
    values.relation.add(value.expr.alias(name))
    return name


def named_like(names: Names, hint: str, value: Value, missing: Missing) -> str:
    """A new name for a column that holds ``value``."""
    name = names.fresh(hint, missing)
    if value.is_date:
        names.dates.add(name)
    if isinstance(value, Val):
        ir = value.expr._ir
        if isinstance(ir, FieldRef) and ir.name in names.held:
            names.held[name] = names.held[ir.name]
        elif names.holds_dates(value.expr):
            names.held[name] = "date"
    return name


def group_columns(values: Values, value: Value) -> list[str]:
    """Columns without a missing value whose groups are those of ``value``: the
    engine leaves rows with a missing key out of every group, and SQL makes a group
    of them."""
    if isinstance(value, Const):
        return []
    if values.kind(value) == "nested":
        raise UnsupportedSQLError("groups of lists or structs")
    if not value.missing:
        return [named(values, value, "key")]
    kind = values.kind(value)
    expr = value.expr
    if kind in ("object", "date", "other") or (
        kind == "text" and values.dtype(expr).categorical is not None
    ):
        expr, kind = expr.cast("str"), "text"
    fill: Any = {"text": "", "time": first_moment(values, value), "bool": False}.get(
        kind, 0
    )
    if kind == "duration":
        raise SQLError("cannot group by an interval that may be NULL")
    key = values.names.fresh("key", False)
    flag = values.names.fresh("is null", False)
    values.relation.add(
        expr.fill_null(fill).alias(key), value.expr.is_null().alias(flag)
    )
    return [key, flag]


def windows_in(node: exp.Expr) -> list[exp.Window]:
    return [part for part in parts_of(node) if isinstance(part, exp.Window)]


class Windows:
    """Adds window functions to the rows of ``values.relation``."""

    def __init__(self, values: Values) -> None:
        self.values = values
        self.names = values.names
        self._partitions: list[str] = []
        self._orders: list[str] = []
        # what the window is ordered by, and whether downwards
        self._by: list[tuple[Value, bool]] = []
        self._position: str | None = None
        self._last_peer: str | None = None

    def add(self, nodes: list[exp.Window]) -> None:
        """Each window as a column, known to ``values``."""
        by_window: dict[Any, list[exp.Window]] = {}
        for node in nodes:
            only(node, "this", "partition_by", "order", "spec", "over")
            if node not in self.values.known:
                key = (
                    tuple(node.args.get("partition_by") or ()),
                    node.args.get("order"),
                )
                by_window.setdefault(key, []).append(node)
        for (partition_by, order), group in by_window.items():
            self._open(partition_by, order)
            for node in dict.fromkeys(group):
                value = self._function(node)
                if isinstance(value, Val):
                    name = named(self.values, value, "window")
                    if self._gives_dates(node.this, value):
                        self.names.held[name] = "date"
                    self.names._missing[name] = value.missing
                    value = replace(value, expr=col(name))
                self.values.known[node] = value

    def _gives_dates(self, function: exp.Expr, value: Val) -> bool:
        """Whether a window function that gives objects gives dates: its argument."""
        if self.values.kind(value) != "object":
            return False
        while isinstance(function, (exp.Filter, exp.IgnoreNulls, exp.RespectNulls)):
            function = function.this
        return self.values.kind(self.values.value(function.this)) == "date"

    def _open(
        self, partition_by: tuple[exp.Expr, ...], order: exp.Order | None
    ) -> None:
        values = self.values
        self._partitions = [
            name
            for node in partition_by
            for name in group_columns(values, values.value(node))
        ]
        self._orders, self._by = [], []
        self._position = self._last_peer = None
        if order is None:
            return
        keys = [sort_key(node) for node in order.expressions]
        by = [(values.value(k.node), k.descending, k.nulls_first) for k in keys]
        self._by = [(value, down) for value, down, _ in by]
        self._orders = [
            name for value, *_ in by for name in group_columns(values, value)
        ]
        names, descending = add_sort_keys(values, by)
        relation = values.relation
        if self._partitions or names:
            relation.frame = in_order(
                relation.frame,
                [*self._partitions, *names],
                [False] * len(self._partitions) + descending,
            )

    # ----------------------------------------------------------------------

    def _over(
        self,
        expr: Expr,
        hint: str,
        missing: bool,
        *more: str,
        by_position: bool = False,
    ) -> Expr:
        """``expr`` over the partition (and the columns ``more``), as a column."""
        name = self.names.fresh(hint, missing)
        if by_position and not self._partitions:
            self.values.relation.add(expr.alias(name))
            return col(name)
        by: list[str | Expr] = [*self._partitions, *more]
        self.values.relation.add(expr.over(by or None).alias(name))
        return col(name)

    def _row_number(self) -> Expr:
        if self._position is None:
            any_column = self.values.relation.frame.columns[0]
            made = self._over(col(any_column).row_number(), "row number", False)
            self._position = made._ir.name  # type: ignore[attr-defined]
        return col(self._position)

    def _last_equal(self) -> Expr:
        """The number of the last row equal in the order."""
        if self._last_peer is None:
            made = self._over(self._row_number().max(), "last", False, *self._orders)
            self._last_peer = made._ir.name  # type: ignore[attr-defined]
        return col(self._last_peer)

    def _size(self) -> Expr:
        return self._over(self._row_number().max(), "size", False)

    def _at(self, value: Val, where: Expr, *more: str) -> Val:
        """``value`` of the one row of the partition ``where`` holds."""
        picked = self.values.only_where(where, value.expr)
        name = self.names.fresh("picked", True)
        self.values.relation.add(picked.alias(name))
        return Val(self._over(col(name).first(), "value", True, *more), True)

    def _function(self, node: exp.Window) -> Value:
        function = node.this
        special = _SPECIAL.get(type(function))
        if special is not None:
            if node.args.get("spec") is not None and not isinstance(
                function, (exp.FirstValue, exp.LastValue, exp.IgnoreNulls)
            ):
                raise unsupported(node, "a frame of this function")
            return special(self, node, function)
        return self._aggregate(node, function)

    # functions of the position

    def _rank(self, node: exp.Window, function: exp.Expr) -> Value:
        only(function)
        number = self._row_number()
        if isinstance(function, exp.RowNumber):
            return Val(number, False)
        if not self._orders:
            first: Expr = self._over(number.min(), "first", False)
        else:
            first = self._over(number.min(), "first", False, *self._orders)
        if isinstance(function, exp.Rank):
            return Val(first, False)
        if isinstance(function, exp.PercentRank):
            size = self._size()
            others = (size - 1).clip(1)
            return Val((first - 1) / others, False)
        # DENSE_RANK: how many rows so far were the first of their equals
        step = self.names.fresh("step", False)
        self.values.relation.add((number == first).cast("int64").alias(step))
        return Val(self._over(col(step).cum_sum(), "dense rank", False), False)

    def _cume_dist(self, node: exp.Window, function: exp.Expr) -> Value:
        only(function)
        last = self._last_equal() if self._orders else self._size()
        return Val(last / self._size(), False)

    def _ntile(self, node: exp.Window, function: exp.Ntile) -> Value:
        only(function, "this")
        count = self.values.constant(function.this, "the number of tiles", int)
        if count < 1:
            raise SQLError("NTILE needs a positive number")
        at, size = self._row_number() - 1, self._size()
        small, larger = size // count, size % count
        in_larger = larger * (small + 1)
        later = larger + (at - in_larger) // small.clip(1)
        tile = when(at < in_larger).then(at // (small + 1)).otherwise(later)
        return Val(tile + 1, False)

    def _neighbour(self, node: exp.Window, function: exp.Lag | exp.Lead) -> Value:
        only(function, "this", "offset", "default")
        steps, values = 1, self.values
        if function.args.get("offset") is not None:
            steps = values.constant(function.args["offset"], "the offset", int)
        value = values.column(function.this)
        default = function.args.get("default")
        if steps < 0:
            raise unsupported(node, "a negative offset")
        name = named(values, value, "value")
        back = isinstance(function, exp.Lag)
        moved = col(name).lag(steps) if back else col(name).lead(steps)
        result = Val(self._over(moved, "neighbour", True), True)
        if default is None or values.value(default) == NULL:
            return result
        number = self._row_number()
        there = number > steps if back else number <= self._size() - steps
        return values.pick([(there, result)], values.value(default))

    def _end(self, node: exp.Window, function: exp.Expr) -> Value:
        """FIRST_VALUE and LAST_VALUE."""
        skips = isinstance(function, exp.IgnoreNulls)
        if skips:
            function = function.this
            if not isinstance(function, (exp.FirstValue, exp.LastValue)):
                raise unsupported(node, "IGNORE NULLS of this function")
        only(function, "this")
        value = self.values.column(function.this)
        frame = frame_of(self.values, node)
        is_first = isinstance(function, exp.FirstValue)
        if skips and value.missing:
            return self._end_that_is_there(node, value, frame, is_first)
        number = self._row_number()
        by_row = frame.kind == "rows"
        if is_first:
            if by_row and frame.start == 0:
                return value
            if frame.start is None and frame.has_current:
                return self._at(value, number == 1)
        elif not frame.has_current:
            # (the frame may have no rows)
            pass
        elif frame.end is None:
            return self._at(value, number == self._size())
        elif frame.end == 0:
            if by_row:
                return value
            return self._at(value, number == self._last_equal(), *self._orders)
        raise unsupported(node, "this window frame")

    def _end_that_is_there(
        self, node: exp.Window, value: Val, frame: Frame, is_first: bool
    ) -> Val:
        """The first or last value of the frame that is not NULL."""
        number = self._row_number()
        if is_first and frame.end is None and frame.start in (0, None):
            following = self._nearest(value, ahead=True)
            if frame.start is None:
                return self._at(following, number == 1)
            if frame.kind == "rows":
                return following
        elif frame.start is None and frame.end in (0, None):
            last = self._nearest(value, ahead=False)
            if frame.end is None:
                last = self._at(last, number == self._size())
            elif frame.kind != "rows":
                last = self._at(last, number == self._last_equal(), *self._orders)
            if not is_first:
                return last
            # the first of all, once the frame has reached it
            first = self._at(self._nearest(value, ahead=True), number == 1)
            return Val(
                self.values.only_where(last.expr.is_not_null(), first.expr), True
            )
        raise unsupported(node, "IGNORE NULLS with this window frame")

    def _nearest(self, value: Val, ahead: bool) -> Val:
        """The value of each row or, where that is NULL, of the nearest row before it
        that has one, or after it (``ahead``)."""
        name = named(self.values, value, "value")
        flag = self.names.fresh("present", False)
        self.values.relation.add(
            col(name).is_not_null().cast("int64").alias(flag),
        )
        so_far = self._over(col(flag).cum_sum(), "so far", False)
        # a row with a value is in one group with the NULLs after it, or before it
        group = self.names.fresh("group", False)
        self.values.relation.add((so_far - col(flag) if ahead else so_far).alias(group))
        return Val(self._over(col(name).first(), "nearest", True, group), True)

    # aggregates

    def _aggregate(self, node: exp.Window, function: exp.Expr) -> Value:
        where = None
        if isinstance(function, exp.Filter):
            where, function = function.expression.this, function.this
        frame = frame_of(self.values, node)
        value = self._argument(node, function, where, frame)
        if isinstance(value, Const):
            return Const(0) if isinstance(function, exp.Count) else NULL
        if frame.is_partition:
            return self._whole(node, function, value)
        if frame.is_between_values or (
            # (sums and the like of an open window are exact in two parts)
            frame.has_distance
            and type(function) in _SPREADS
            and not any(isinstance(x, Val) and x.missing for x, _ in self._by)
        ):
            return self._between(node, function, value, frame.start, frame.end)
        parts = frame.parts()
        if len(parts) == 1:
            return self._part(node, function, value, frame.kind, parts[0])
        if isinstance(function, exp.Avg):
            total, count = (
                self._both(node, one, value, frame.kind, parts)
                for one in (exp.Sum(), exp.Count())
            )
            some = self.values.only_where(count.expr > 0, count.expr)
            return Val(total.expr / some, value.missing)
        return self._both(node, function, value, frame.kind, parts)

    def _both(
        self,
        node: exp.Window,
        function: exp.Expr,
        value: Val,
        kind: str,
        parts: list[Part],
    ) -> Val:
        """An aggregate of the rows before the current one and those after it."""
        if type(function) not in (exp.Sum, exp.Count, exp.Min, exp.Max):
            raise unsupported(node, "this function with this window frame")
        before, after = (
            self._part(node, function, value, kind, part) for part in parts
        )
        x, y = before.expr, after.expr
        if isinstance(function, exp.Count):
            return Val(x + y, False)
        if isinstance(function, exp.Sum):
            both = x + y
        else:
            smallest = isinstance(function, exp.Min)
            both = when(x <= y if smallest else x >= y).then(x).otherwise(y)
        # (one of them may have no rows, or only missing values)
        result = when(y.is_null()).then(x).otherwise(both)
        if before.missing:
            result = when(x.is_null()).then(y).otherwise(result)
        return Val(col(named(self.values, Val(result, True), "both")), before.missing)

    def _part(
        self, node: exp.Window, function: exp.Expr, value: Val, kind: str, part: Part
    ) -> Val:
        """An aggregate of the rows on one side of the current one."""
        if part.ahead:
            with self._backwards():
                return self._part(
                    node, function, value, kind, part._replace(ahead=False)
                )
        if kind == "rows":
            assert isinstance(part.near, int)
            assert not isinstance(part.far, Interval)
            if part.near:
                moved = self._over(value.expr.lag(part.near), "moved", True)
                value = Val(moved, True)
            before = None if part.far is None else part.far - part.near
            return self._running(node, function, value, before)
        if part.far is None and part.near == 0:
            result = self._running(node, function, value, None)
            if not self._orders:
                return result
            # rows that are equal in the order all have the value of the last of them
            at_last = self._row_number() == self._last_equal()
            last = self._at(result, at_last, *self._orders)
            if result.missing:
                return last
            return Val(_whole_again(self.values, last.expr, result.expr), False)
        if part.far == 0:
            # the rows equal to the current one
            around = self._partitions
            self._partitions = [*around, *self._orders]
            try:
                return self._whole(node, function, value)
            finally:
                self._partitions = around
        if part.far is None and part.near is None:
            # all rows before the first of those equal to the current one
            result = self._running(node, function, value, None)
            earlier = col(named(self.values, result, "running")).lag(1)
            earlier = self._over(earlier, "earlier", True)
            number = self._row_number()
            first = self._over(number.min(), "first", False, *self._orders)
            result = self._at(Val(earlier, True), number == first, *self._orders)
            if isinstance(function, exp.Count):
                return Val(result.expr.fill_null(0).cast("int64"), False)
            return result
        if part.far is None:
            assert part.near is not None
            return self._between(node, function, value, None, -part.near)
        with_equal = part.near is not None
        return self._between(node, function, value, -part.far, 0, with_equal)

    @contextmanager
    def _backwards(self) -> Iterator[None]:
        """The rows of each partition in the opposite order for a while."""
        relation = self.values.relation
        self._row_number()
        position = self._position
        assert position is not None
        state = position, self._last_peer, self._by
        relation.frame = relation.frame.sort(
            *self._partitions,
            position,
            descending=[False] * len(self._partitions) + [True],
        )
        self._position = self._last_peer = None
        self._by = [(value, not down) for value, down in self._by]
        try:
            yield
        finally:
            relation.frame = relation.frame.sort(*self._partitions, position)
            self._position, self._last_peer, self._by = state

    def _between(
        self,
        node: exp.Window,
        function: exp.Expr,
        value: Val,
        start: Distance | None,
        end: Distance | None,
        with_equal: bool = True,
    ) -> Val:
        """An aggregate of the rows whose value in the order is between two distances
        from that of the current row. ``with_equal``: also of the rows at ``end``."""
        values, relation, names = self.values, self.values.relation, self.names
        name = _ROLLING.get(type(function))
        if name is None or values.kind(value) not in ("int", "float"):
            raise unsupported(node, "this function with this window frame")
        if len(self._by) != 1:
            raise SQLError("a RANGE of values needs an ORDER BY of one value")
        order, down = self._by[0]
        if not isinstance(order, Val):
            raise unsupported(node, "a RANGE of values in the order of a constant")
        if None in (start, end) and order.missing:
            raise unsupported(node, "this window frame where the order has a NULL")
        zone = zone_of(values, order)
        moment, flag = self._moment(node, order, [d for d in (start, end) if d])
        ends = [self._moved(moment, flag, d, down, zone, node) for d in (start, end)]
        closed: Literal["both", "left", "right"] = "both"
        if not with_equal:
            closed = "right" if down else "left"
        by = [*self._partitions, *([flag] if flag else [])]
        x = named(values, value, "value")
        number, matching = names.fresh("row", False), names.fresh("row", False)
        rolled = names.fresh("window", True)
        read = dict.fromkeys((*by, moment, *(e for e in ends if e is not None), x))
        windows = (
            relation.frame.select(*read)
            .rolling(
                moment,
                between=(ends[1], ends[0]) if down else (ends[0], ends[1]),
                by=by or None,
                closed=closed,
            )
            .agg(getattr(col(x), name)().alias(rolled))
        )
        # one row for each row, in their order
        relation.add(col(moment).row_number().alias(number))
        relation.frame = relation.frame.join(
            windows.select(col(rolled), col(moment).row_number().alias(matching)),
            left_on=number,
            right_on=matching,
            how="left",
        )
        result = col(rolled)
        if isinstance(function, exp.Count):
            return Val(result.fill_null(0).cast("int64"), False)
        dtype = values.dtype(value.expr)
        if type(function) in (exp.Sum, exp.Min, exp.Max) and kind_of(dtype) == "int":
            result = result.cast(stored_as(dtype, "Int64", "Int64", "int64[pyarrow]"))
        return Val(result, True)

    def _moment(
        self, node: exp.Window, order: Val, distances: list[Distance]
    ) -> tuple[str, str | None]:
        """The column a window by value is ordered by, as a time, and a column that
        tells its missing values."""
        values = self.values
        kind = values.kind(order)
        by_time = kind in ("time", "date")
        if zone_of(values, order) is not None:
            in_order = in_utc(values, order)
            assert isinstance(in_order, Val)
            order = in_order
        if not by_time and kind not in ("int", "float"):
            raise unsupported(node, f"a RANGE of values of kind {kind}")
        if any(by_time is not isinstance(d, Interval) for d in distances):
            wanted = "an INTERVAL" if by_time else "a whole number"
            raise SQLError(f"the RANGE of this window must be {wanted}")
        flag = None
        x = values.moment(order) if by_time else order.expr
        if order.missing:
            flag = self.names.fresh("is null", False)
            values.relation.add(order.expr.is_null().alias(flag))
            x = x.fill_null(lit(Timestamp(0)) if by_time else 0)
        if not by_time:
            # whole numbers as microseconds
            if kind == "float":
                # (whole numbers with missing ones; a fraction fails when run)
                x = x.cast("Int64")
            x = x.cast("int64").cast("datetime64[us]")
        moment = self.names.fresh("moment", False)
        values.relation.add(x.alias(moment))
        return moment, flag

    def _moved(
        self,
        moment: str,
        flag: str | None,
        distance: Distance | None,
        down: bool,
        zone: str | None,
        node: exp.Window,
    ) -> str | None:
        """The column with the times at a distance from those of ``moment``, which are
        in UTC if they have a ``zone``."""
        if not distance:
            return None if distance is None else moment
        if not isinstance(distance, Interval):
            distance = Interval(0, Timedelta(microseconds=distance))
        x = col(moment)
        if distance.months or (zone is not None and distance.rest != distance.clock):
            values = self.values
            time: Value = Val(x, False)
            if zone is not None:
                time = moved_to(values, read_in(values, time, UTC), zone)
            time = values.shifted(time, Const(distance), -1 if down else 1, node)
            if zone is not None:
                time = in_utc(values, time)
            assert isinstance(time, Val)
            x = time.expr
        else:
            x = x - distance.rest if down else x + distance.rest
        if flag is not None:
            # (NULL and a distance is NULL: the window of such a row is all of them)
            x = when(col(flag)).then(col(moment)).otherwise(x)
        name = self.names.fresh("moment", False)
        self.values.relation.add(x.alias(name))
        return name

    def _argument(
        self,
        node: exp.Window,
        function: exp.Expr,
        where: exp.Expr | None,
        frame: Frame,
    ) -> Value:
        """The argument of an aggregate as a column of its own, or NULL."""
        values = self.values
        argument = function.this
        if isinstance(function, exp.Count) and (
            argument is None or isinstance(argument, exp.Star)
        ):
            argument = exp.Literal.number(1)
        if isinstance(function, exp.PercentileCont):
            only(function, "this", "expression")
        elif type(function) not in _WHOLE:
            raise unsupported(function, "as a window function")
        else:
            only(function, "this", "big_int")
        distinct = isinstance(argument, exp.Distinct)
        if distinct:
            if len(argument.expressions) != 1 or argument.args.get("on") is not None:
                raise unsupported(function, "DISTINCT of several values")
            argument = argument.expressions[0]
        value: Value = values.value(argument)
        if isinstance(function, (exp.Sum, exp.Avg)):
            value = values.as_double(value)
        if where is not None:
            value = values.pick([(values.definite(where), value)], NULL)
        if value == NULL:
            return NULL
        if isinstance(value, Const):
            value = Val(values.expr(value), False)
        kind = values.kind(value)
        if kind == "nested":
            raise unsupported(function, "of lists or structs")
        takes_all = isinstance(function, (exp.Count, exp.Min, exp.Max))
        if not takes_all and kind not in ("int", "float"):
            raise SQLError(f"{text_of(function)} cannot take a column of kind {kind}")
        if distinct and not isinstance(function, (exp.Min, exp.Max)):
            if frame.start is not None or frame.end not in (None, 0):
                raise unsupported(node, "DISTINCT with this window frame")
            # only the first row of the partition with each value counts
            keys = group_columns(values, value)
            any_column = values.relation.frame.columns[0]
            number = self._over(col(any_column).row_number(), "nth", False, *keys)
            value = Val(values.only_where(number == 1, value.expr), True)
        return replace(value, expr=col(named(values, value, "value")))

    def _whole(self, node: exp.Window, function: exp.Expr, value: Val) -> Val:
        if isinstance(function, exp.PercentileCont):
            share = share_of(self.values, function.expression)
            result = self._over(value.expr.quantile(share), "window", value.missing)
            return Val(result, value.missing)
        make = _WHOLE[type(function)]
        spread = isinstance(function, _SPREADS)
        result = self._over(make(value.expr), "window", value.missing or spread)
        if isinstance(function, exp.Count):
            return Val(result, False)
        if isinstance(function, exp.Sum) and value.missing:
            some = self._over(value.expr.count(), "count", False)
            return Val(self.values.only_where(some > 0, result), True)
        return Val(result, value.missing or spread)

    def _running(
        self,
        node: exp.Window,
        function: exp.Expr,
        value: Val,
        before: int | None,
    ) -> Val:
        """An aggregate of the rows up to the current one, of the ``before`` rows
        before it or of all."""
        relation, x = self.values.relation, value.expr

        def total(expr: Expr, hint: str) -> Expr:
            if before is None:
                return self._over(expr.cum_sum(), hint, False)
            name = self.names.fresh(hint, False)
            relation.add(expr.alias(name))
            if kind_of(self.values.dtype(expr)) == "int":
                # (exact, which floats are not)
                sums = self._over(expr.cum_sum(), hint, False)
                earlier = self._over(sums.lag(before + 1), hint, True)
                kept = sums - earlier.fill_null(0)
                return column(_whole_again(self.values, kept, expr), hint)
            return self._over(
                col(name).rolling_sum(before + 1, 1), hint, False, by_position=True
            )

        def column(expr: Expr, hint: str) -> Expr:
            name = self.names.fresh(hint, False)
            relation.add(expr.alias(name))
            return col(name)

        if value.missing:
            present = column(x.is_not_null().cast("int64"), "present")
            filled = (
                column(x.fill_null(0), "filled")
                if not isinstance(function, (exp.Count, exp.Min, exp.Max))
                else x
            )
        else:
            present = column(lit(1), "present")
            filled = x
        if isinstance(function, exp.Count):
            return Val(total(present, "count"), False)
        if isinstance(function, (exp.Sum, exp.Avg)):
            summed = total(filled, "sum")
            if isinstance(function, exp.Sum) and not value.missing:
                return Val(summed, False)
            count = total(present, "count")
            result = summed / count if isinstance(function, exp.Avg) else summed
            if not value.missing:
                return Val(result, False)
            return Val(self.values.only_where(count > 0, result), True)
        if isinstance(function, (exp.Min, exp.Max)):
            smallest = isinstance(function, exp.Min)
            kinds = ("int", "float", *(("time",) if before is None else ()))
            if kind_of(self.values.dtype(x)) not in kinds:
                raise unsupported(node, "a running extreme of a column of this type")
            if before is not None:
                size = before + 1
                moving = x.rolling_min(size, 1) if smallest else x.rolling_max(size, 1)
                result = self._over(moving, "extreme", value.missing, by_position=True)
                if not value.missing:
                    result = _whole_again(self.values, result, x)
                return Val(result, value.may_miss)
            running = x.cum_min() if smallest else x.cum_max()
            result = self._over(running, "extreme", value.missing)
            if value.missing:
                # (a missing value leaves a gap in it)
                result = self._over(result.ffill(), "extreme", True, by_position=True)
            return Val(result, value.may_miss)
        if isinstance(function, (*_SPREADS, exp.Median)) and before != 0:
            size = _EVERY_ROW if before is None else before + 1
            if isinstance(function, exp.Median):
                moving = x.rolling_median(size, 1)
            elif isinstance(function, exp.Variance):
                moving = x.rolling_var(size, 2)
            else:
                moving = x.rolling_std(size, 2)
            return Val(self._over(moving, "moving", True, by_position=True), True)
        raise unsupported(node, "this function with this window frame")


def _whole_again(values: Values, result: Expr, like: Expr) -> Expr:
    """``result``, which passed through floats, as whole numbers if ``like`` is."""
    if values.kind(Val(like, False)) == "int" and values.dtype(like).na_semantics == (
        "nan"
    ):
        return result.cast("int64")
    return result


# A window longer than any table
_EVERY_ROW = 2**40
_SPREADS = (exp.Stddev, exp.StddevSamp, exp.Variance)
_WHOLE: dict[type[exp.Expr], Callable[[Expr], Expr]] = {
    exp.Sum: Expr.sum,
    exp.Avg: Expr.mean,
    exp.Min: Expr.min,
    exp.Max: Expr.max,
    exp.Count: Expr.count,
    exp.Stddev: Expr.std,
    exp.StddevSamp: Expr.std,
    exp.Variance: Expr.var,
    exp.Median: Expr.median,
}

# The names of the statistics of ``LazyDataFrame.rolling``
_ROLLING: dict[type[exp.Expr], str] = {
    exp.Sum: "sum",
    exp.Avg: "mean",
    exp.Min: "min",
    exp.Max: "max",
    exp.Count: "count",
    exp.Stddev: "std",
    exp.StddevSamp: "std",
    exp.Variance: "var",
    exp.Median: "median",
}

_SPECIAL: dict[type[exp.Expr], Callable[..., Value]] = {
    exp.RowNumber: Windows._rank,
    exp.Rank: Windows._rank,
    exp.DenseRank: Windows._rank,
    exp.PercentRank: Windows._rank,
    exp.CumeDist: Windows._cume_dist,
    exp.Ntile: Windows._ntile,
    exp.Lag: Windows._neighbour,
    exp.Lead: Windows._neighbour,
    exp.FirstValue: Windows._end,
    exp.LastValue: Windows._end,
    exp.IgnoreNulls: Windows._end,
}
