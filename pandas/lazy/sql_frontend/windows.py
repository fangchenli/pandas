"""Window functions of a query: the rows are sorted by partition and order once
for each window, and each function is then a lazy ``over``."""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
)

from sqlglot import exp

from pandas import Timestamp
from pandas.lazy.expr import (
    Expr,
    col,
    lit,
    when,
)
from pandas.lazy.ir import FieldRef
from pandas.lazy.sql_frontend.binder import parts_of
from pandas.lazy.sql_frontend.errors import (
    SQLError,
    UnsupportedSQLError,
    only,
    text_of,
    unsupported,
)
from pandas.lazy.sql_frontend.values import (
    NULL,
    Const,
    Val,
    kind_of,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from pandas.lazy.sql_frontend.names import (
        Missing,
        Names,
    )
    from pandas.lazy.sql_frontend.values import (
        Value,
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
    fill: Any = {"text": "", "time": Timestamp(0), "bool": False}.get(kind, 0)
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


class _Frame(NamedTuple):
    """Which rows of the partition a function reads."""

    # "partition", "peers" (up to the last row equal in the order) or "rows"
    kind: str
    # for "rows": how many before the current one; None for all
    before: int | None = None


class Windows:
    """Adds window functions to the rows of ``values.relation``."""

    def __init__(self, values: Values) -> None:
        self.values = values
        self.names = values.names
        self._partitions: list[str] = []
        self._orders: list[str] = []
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
                    value = Val(col(name), value.may_miss, value.is_date)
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
        self._orders = []
        self._position = self._last_peer = None
        if order is None:
            return
        keys = [sort_key(node) for node in order.expressions]
        by = [(values.value(k.node), k.descending, k.nulls_first) for k in keys]
        self._orders = [
            name for value, *_ in by for name in group_columns(values, value)
        ]
        names, descending = add_sort_keys(values, by)
        relation = values.relation
        if self._partitions or names:
            relation.frame = relation.frame.sort(
                *self._partitions,
                *names,
                descending=[False] * len(self._partitions) + descending,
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

    def _frame(self, node: exp.Window) -> _Frame:
        spec = node.args.get("spec")
        ordered = node.args.get("order") is not None
        if spec is None:
            return _Frame("peers" if ordered else "partition")
        only(spec, "kind", "start", "start_side", "end", "end_side")
        kind, start, start_side, end, end_side = (
            part.upper() if isinstance(part, str) else part
            for part in map(
                spec.args.get, ("kind", "start", "start_side", "end", "end_side")
            )
        )
        from_first = start == "UNBOUNDED" and start_side == "PRECEDING"
        to_current = end == "CURRENT ROW" or end is None
        if from_first and end == "UNBOUNDED" and end_side == "FOLLOWING":
            return _Frame("partition")
        if from_first and to_current:
            if kind != "ROWS":
                # (whole groups of equal rows, of which it takes all)
                return _Frame("peers" if ordered else "partition")
            return _Frame("rows")
        if (
            kind == "ROWS"
            and to_current
            and start_side == "PRECEDING"
            and isinstance(start, exp.Expr)
        ):
            before = self.values.constant(start, "the size of a window", int)
            return _Frame("rows", before)
        raise unsupported(node, "this window frame")

    def _function(self, node: exp.Window) -> Value:
        function = node.this
        special = _SPECIAL.get(type(function))
        if special is not None:
            if node.args.get("spec") is not None and not isinstance(
                function, (exp.FirstValue, exp.LastValue)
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
        only(function, "this")
        value = self.values.column(function.this)
        frame = self._frame(node)
        number = self._row_number()
        if isinstance(function, exp.FirstValue):
            if frame.before is not None:
                raise unsupported(node, "this window frame")
            return self._at(value, number == 1)
        if frame.kind == "partition" or not self._orders:
            return self._at(value, number == self._size())
        if frame.kind == "rows":
            return value
        return self._at(value, number == self._last_equal(), *self._orders)

    # aggregates

    def _aggregate(self, node: exp.Window, function: exp.Expr) -> Value:
        where = None
        if isinstance(function, exp.Filter):
            where, function = function.expression.this, function.this
        frame = self._frame(node)
        value = self._argument(function, where)
        if isinstance(value, Const):
            return Const(0) if isinstance(function, exp.Count) else NULL
        if frame.kind == "partition":
            return self._whole(node, function, value)
        result = self._running(node, function, value, frame.before)
        if frame.kind == "rows" or not self._orders:
            return result
        # rows that are equal in the order all have the value of the last of them
        assert isinstance(result, Val)
        at_last = self._row_number() == self._last_equal()
        last = self._at(result, at_last, *self._orders)
        return (
            Val(last.expr, result.missing)
            if result.missing
            else Val(_whole_again(self.values, last.expr, result.expr), False)
        )

    def _argument(self, function: exp.Expr, where: exp.Expr | None) -> Value:
        """The argument of an aggregate as a column of its own, or NULL."""
        values = self.values
        argument = function.this
        if isinstance(function, exp.Count) and (
            argument is None or isinstance(argument, exp.Star)
        ):
            argument = exp.Literal.number(1)
        if type(function) not in _WHOLE:
            raise unsupported(function, "as a window function")
        only(function, "this", "big_int")
        if isinstance(argument, exp.Distinct):
            raise unsupported(function, "DISTINCT in a window function")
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
        if isinstance(function, (exp.Sum, exp.Avg)) and kind not in ("int", "float"):
            raise SQLError(f"{text_of(function)} cannot take a column of kind {kind}")
        return Val(col(named(values, value, "value")), value.may_miss, value.is_date)

    def _whole(self, node: exp.Window, function: exp.Expr, value: Val) -> Value:
        make = _WHOLE[type(function)]
        spread = isinstance(function, (exp.Stddev, exp.StddevSamp, exp.Variance))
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
    ) -> Value:
        """An aggregate of the rows up to the current one, of the ``before`` rows
        before it or of all."""
        relation, x = self.values.relation, value.expr

        def total(expr: Expr, hint: str) -> Expr:
            if before is None:
                return self._over(expr.cum_sum(), hint, False)
            name = self.names.fresh(hint, False)
            relation.add(expr.alias(name))
            summed = self._over(
                col(name).rolling_sum(before + 1, 1), hint, False, by_position=True
            )
            return _whole_again(self.values, summed, expr)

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
            if kind_of(self.values.dtype(x)) not in ("int", "float"):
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
        raise unsupported(node, "this function with this window frame")


def _whole_again(values: Values, result: Expr, like: Expr) -> Expr:
    """``result``, which passed through floats, as whole numbers if ``like`` is."""
    if values.kind(Val(like, False)) == "int" and values.dtype(like).na_semantics == (
        "nan"
    ):
        return result.cast("int64")
    return result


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
}
