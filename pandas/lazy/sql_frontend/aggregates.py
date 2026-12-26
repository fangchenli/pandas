"""Aggregates of a query."""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np
from sqlglot import exp

from pandas.lazy.expr import (
    Expr,
    col,
    lit,
    when,
)
from pandas.lazy.ir import (
    Alias,
    FieldRef,
)
from pandas.lazy.sql_frontend.binder import (
    from_the_end,
    parts_of,
)
from pandas.lazy.sql_frontend.errors import (
    SQLError,
    UnsupportedSQLError,
    only,
    text_of,
    unsupported,
)
from pandas.lazy.sql_frontend.kinds import (
    NULL,
    Const,
    Val,
    kind_of,
    masked_name,
    stored_as,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
        Sequence,
    )

    from pandas.lazy.frame import LazyDataFrame
    from pandas.lazy.sql_frontend.kinds import (
        Value,
    )
    from pandas.lazy.sql_frontend.values import (
        Values,
    )
    from pandas.lazy.types import LazyDtype

# aggregates that add numbers up
_ADDING_UP = ("sum", "mean", "std", "var", "std0", "var0")
_NUMBERS = ("int", "float", "bool", "object", "duration")

# name, the kinds it takes (None: all), the expression
_SIMPLE: dict[type[exp.Expr], tuple[str, tuple[str, ...] | None, Any]] = {
    exp.Avg: ("mean", (*_NUMBERS, "time"), Expr.mean),
    exp.Min: ("min", None, Expr.min),
    exp.Max: ("max", None, Expr.max),
    exp.Median: ("median", _NUMBERS, Expr.median),
    exp.Stddev: ("std", _NUMBERS, Expr.std),
    exp.StddevSamp: ("std", _NUMBERS, Expr.std),
    exp.Variance: ("var", _NUMBERS, Expr.var),
    exp.StddevPop: ("std0", _NUMBERS, lambda x: x.std(ddof=0)),
    exp.VariancePop: ("var0", _NUMBERS, lambda x: x.var(ddof=0)),
    exp.LogicalOr: ("any", ("bool",), Expr.any),
    exp.LogicalAnd: ("all", ("bool",), Expr.all),
}


# which of the keys a row of GROUPING SETS is grouped by
GROUPING = (exp.Grouping, exp.GroupingId)


def is_aggregate(node: exp.Expr) -> bool:
    return isinstance(
        node, (exp.AggFunc, exp.Filter, exp.WithinGroup)
    ) and not isinstance(node, GROUPING)


def aggregates_in(node: exp.Expr) -> Iterator[exp.Expr]:
    """The aggregates of a bound expression, outermost first. The function of a
    window is none, but its arguments may have some."""
    if isinstance(node, exp.Window):
        function = node.this
        inner = [function]
        while isinstance(inner[0], (exp.IgnoreNulls, exp.RespectNulls, exp.Filter)):
            # (what is around the function, and the condition of a FILTER)
            inner[:1] = [inner[0].this, inner[0].args.get("expression")]
        for part in (*inner, *(v for k, v in node.args.items() if k != "this")):
            if isinstance(part, exp.Expr):
                yield from _in_parts(part)
            elif isinstance(part, list):
                for item in part:
                    yield from aggregates_in(item)
    elif is_aggregate(node):
        yield node
    else:
        yield from _in_parts(node)


def _name_of(node: exp.Expr) -> str:
    """What an aggregate is called in the plan, such as ``sum(price, tax)``."""
    read = [part.name for part in parts_of(node) if isinstance(part, exp.Column)]
    return f"{node.key}({', '.join(dict.fromkeys(read[:4]))})"


def _in_parts(node: exp.Expr) -> Iterator[exp.Expr]:
    for part in node.iter_expressions():
        yield from aggregates_in(part)


class Aggregation:
    """Aggregates over the rows of a relation, all computed in one group-by.

    ``known`` gives for each aggregate that was added the value it has in the
    frame that ``run`` returns.
    """

    def __init__(self, values: Values, keys: Sequence[str]) -> None:
        self.values = values
        self.names = values.names
        self.keys = keys
        self.grouped = bool(keys)
        self.known: dict[exp.Expr, Value] = {}
        # results that are 0, not NULL, for no rows at all
        self.counts: set[str] = set()
        self._inputs: dict[Any, tuple[str, bool]] = {}
        self._computed: list[Expr] = []
        # columns with some values only, such as each once in a group, and the column
        # that has them all
        self._once: dict[str, tuple[str, Expr]] = {}
        self._distinct: dict[str, str] = {}
        self._leaves: dict[tuple[str, str], tuple[str, Expr]] = {}
        self._results: list[tuple[str, Expr]] = []
        # the orders that first and last rows are asked in, and the columns to sort by.
        # The rows are grouped in the first one, or in their own without any
        self._sorts: dict[exp.Order, tuple[list[str], list[bool]]] = {}
        # those of ``_once`` that go by the other orders
        self._by_order: dict[str, exp.Order] = {}

    def add(self, node: exp.Expr) -> None:
        if node in self.known:
            return
        result, missing, is_count = self._translate(node)
        name = self.names.fresh(_name_of(node), missing)
        self._results.append((name, result))
        if is_count:
            self.counts.add(name)
        is_date, held = False, None
        function = node.this if isinstance(node, exp.Filter) else node
        if type(function) in (exp.Min, exp.Max, exp.AnyValue, exp.First, exp.Last):
            argument = function.this
            if isinstance(argument, exp.Distinct):
                argument = argument.expressions[0]
            if isinstance(argument, exp.Order):
                argument = argument.this
            value = self.values.value(argument)
            is_date, held = value.is_date, self.values.kind(value)
        if is_date:
            self.names.dates.add(name)
        if held == "date":
            self.names.held[name] = held
        self.known[node] = Val(col(name), missing, is_date)

    def run(self, keys: Sequence[str]) -> LazyDataFrame:
        frame = self.values.relation.frame
        if self._computed:
            frame = frame.with_columns(*self._computed)
        for order, (names, descending) in reversed(self._sorts.items()):
            if names:
                frame = frame.sort(*names, descending=descending)
            frame = self._with_once(frame, order)
        frame = self._with_once(frame, None)
        if not self._leaves and keys:
            return frame.select(*keys).distinct()
        if not self._leaves:
            # one row, of which nothing is known but that it is there
            name = self.names.fresh("rows", False)
            self._results.append((name, self._rows()))
            if self._computed:
                frame = self.values.relation.frame.with_columns(*self._computed)
        leaves = [expr.alias(name) for name, expr in self._leaves.values()]
        frame = frame.group_by(*keys).agg(*leaves) if keys else frame.agg(*leaves)
        return frame.select(*keys, *(expr.alias(name) for name, expr in self._results))

    def _with_once(
        self, frame: LazyDataFrame, order: exp.Order | None
    ) -> LazyDataFrame:
        """The columns of ``_once`` that go by ``order``."""
        exprs = [
            expr.alias(name)
            for name, (_, expr) in self._once.items()
            if self._by_order.get(name) == order
        ]
        return frame.with_columns(*exprs) if exprs else frame

    # the parts of an aggregate

    def _input(
        self, node: exp.Expr, where: exp.Expr | None, function: str = ""
    ) -> tuple[str, bool]:
        """The column that holds an argument, and whether it may be missing."""
        adds_up = function in _ADDING_UP
        key = (node, where, adds_up)
        if key not in self._inputs:
            value = self.values.value(node)
            if adds_up:
                value = self.values.as_double(value)
            if where is not None and value != NULL:
                value = self.values.pick([(self.values.definite(where), value)], NULL)
            missing = value == NULL or (isinstance(value, Val) and value.missing)
            if isinstance(value, Val) and isinstance(value.expr._ir, FieldRef):
                self._inputs[key] = value.expr._ir.name, missing
            else:
                if value == NULL:
                    value = Const(float("nan"))
                name = self.names.fresh("input", missing)
                self._computed.append(self.values.expr(value).alias(name))
                self._inputs[key] = name, missing
        return self._inputs[key]

    def _argument(
        self, node: exp.Expr, where: exp.Expr | None, function: str
    ) -> tuple[str, bool]:
        """``_input`` for an argument that can have a DISTINCT before it."""
        if not isinstance(node, exp.Distinct):
            return self._input(node, where, function)
        only(node, "expressions")
        if len(node.expressions) != 1:
            raise unsupported(node, "several columns")
        column, missing = self._input(node.expressions[0], where, function)
        if function in ("min", "max", "any", "all", "first"):
            return column, missing
        return self._values_once(column), missing

    def _values_once(self, column: str) -> str:
        """A column with each value of ``column`` once in a group, for DISTINCT."""
        if column in self._distinct:
            return self._distinct[column]
        x = col(column)
        dtype = self._dtype(column)
        if dtype.na_semantics == "nan" and dtype.numpy_dtype is not None:
            plain = np.dtype(dtype.numpy_dtype)
            if plain.kind in "iub":
                x = x.cast(masked_name(plain))
        first = col(column).row_number().over([*self.keys, column]) == 1
        name = self.names.fresh("once", True)
        self._once[name] = column, when(first).then(x).otherwise(None)
        self._distinct[column] = name
        return name

    def _leaf(self, function: str, column: str, make: Callable[[Expr], Expr]) -> Expr:
        key = (function, column)
        if key not in self._leaves:
            held = self.names.held.get(column) or kind_of(self._dtype(column))
            if held == "nested" and function != "count":
                raise UnsupportedSQLError(f"{function} of lists or structs")
            name = self.names.fresh(function, True)
            self._leaves[key] = name, make(col(column))
        return col(self._leaves[key][0])

    def _rows(self) -> Expr:
        """COUNT(*)."""
        for name, missing in self._inputs.values():
            if not missing:
                # (no other column has to be read for it)
                return self._leaf("count", name, Expr.count)
        schema = self.values.relation.frame.schema
        for name, dtype in schema.fields.items():
            whole = dtype.arrow_type is None and dtype.numpy_dtype is not None
            if (
                whole
                and np.dtype(dtype.numpy_dtype).kind in "iub"
                and dtype.na_semantics == "nan"
                and not self.names.may_miss(name)
            ):
                return self._leaf("count", name, Expr.count)
        if "rows" not in self._inputs:
            self._inputs["rows"] = self.names.fresh("one", False), False
            self._computed.append(lit(1).alias(self._inputs["rows"][0]))
        return self._leaf("count", self._inputs["rows"][0], Expr.count)

    def _kind(self, column: str, node: exp.Expr, kinds: tuple[str, ...] | None) -> str:
        column = self._once[column][0] if column in self._once else column
        computed = {
            expr._ir.name: expr  # type: ignore[attr-defined]
            for expr in self._computed
        }
        kind = self.values.kind(Val(computed.get(column, col(column)), True))
        if kinds is not None and kind not in kinds:
            raise SQLError(f"{text_of(node)} cannot take a column of kind {kind}")
        return kind

    def _translate(
        self, node: exp.Expr, where: exp.Expr | None = None
    ) -> tuple[Expr, bool, bool]:
        """``(expression over the leaves, may be missing, is a count)``."""
        if isinstance(node, exp.Filter):
            only(node, "this", "expression")
            return self._translate(node.this, node.expression.this)
        if isinstance(node, exp.WithinGroup):
            return self._within_group(node, where)
        if isinstance(node, exp.CountIf):
            return self._count(exp.Boolean(this=True), _and(node.this, where))
        if isinstance(node, exp.Count):
            only(node, "this", "big_int")
            argument = node.this
            if argument is None or isinstance(argument, exp.Star):
                if where is None:
                    return self._rows(), False, True
                return self._count(exp.Literal.number(1), where)
            if isinstance(argument, exp.Distinct):
                return self._count_distinct(argument, where)
            return self._count(argument, where)
        if isinstance(node, exp.ApproxDistinct):
            only(node, "this")
            return self._count_distinct(exp.Distinct(expressions=[node.this]), where)
        if isinstance(node, exp.Sum):
            only(node, "this")
            return self._sum(node, where)
        if isinstance(node, exp.Corr):
            only(node, "this", "expression")
            return self._corr(node, where)
        if isinstance(node, (exp.PercentileCont, exp.PercentileDisc)):
            only(node, "this", "expression")
            return self._quantile(node, node.this, node.expression, where)
        if isinstance(node, (exp.First, exp.Last, exp.AnyValue)):
            return self._end(node, where)
        if type(node) not in _SIMPLE:
            raise unsupported(node)
        only(node, "this")
        name, kinds, make = _SIMPLE[type(node)]
        argument = node.this
        column, missing = self._argument(argument, where, name)
        kind = self._kind(column, node, kinds)
        result = self._leaf(name, column, make)
        if name in ("mean", "std", "var", "median", "std0", "var0"):
            # (a single row has no deviation)
            return result, missing or not self.grouped or name in ("std", "var"), False
        return self._guarded(result, column, missing, kind, name)

    def _end(
        self, node: exp.First | exp.Last | exp.AnyValue, where: exp.Expr | None
    ) -> tuple[Expr, bool, bool]:
        """``FIRST(x ORDER BY y)``, ``LAST`` and ``ANY_VALUE``, the first that is not
        NULL."""
        only(node, "this")
        argument, order = node.this, None
        if isinstance(argument, exp.Order):
            order = exp.Order(expressions=argument.expressions)
            argument = argument.this
            self._sort(order)
        name = "last" if isinstance(node, exp.Last) else "first"
        column, missing = self._argument(argument, where, "first")
        kind = self._kind(column, node, None)
        skips_nulls = (
            not missing
            or isinstance(node, exp.AnyValue)
            or where == exp.Not(this=exp.Is(this=argument, expression=exp.Null()))
        )
        if not skips_nulls or (order is not None and order != next(iter(self._sorts))):
            column = self._in_row(name, column, where, order, skips_nulls and missing)
            missing = True
        make = Expr.last if name == "last" else Expr.first
        return self._guarded(
            self._leaf(name, column, make), column, missing, kind, name
        )

    def _sort(self, order: exp.Order) -> None:
        from pandas.lazy.sql_frontend.windows import (
            add_sort_keys,
            sort_key,
        )

        if order not in self._sorts:
            keys = [sort_key(node) for node in order.expressions]
            by = [
                (self.values.value(k.node), k.descending, k.nulls_first) for k in keys
            ]
            self._sorts[order] = add_sort_keys(self.values, by)

    def _expr_of(self, column: str) -> Expr:
        """What ``column`` is made of, for another column made in the same step."""
        for expr in self._computed:
            ir = expr._ir
            if isinstance(ir, Alias) and ir.name == column:
                return Expr(ir.arg)
        return col(column)

    def _in_row(
        self,
        end: str,
        column: str,
        where: exp.Expr | None,
        order: exp.Order | None,
        skips_nulls: bool,
    ) -> str:
        """A column with the value of the first or last row of each group, and
        nothing in the others."""
        flag = self.names.fresh("row", False)
        chosen: Expr | None = None
        if skips_nulls:
            chosen = self._expr_of(column).is_not_null()
        elif where is not None:
            chosen = self.values.definite(where)
        by: list[str | Expr] = [*self.keys]
        if chosen is None:
            self._computed.append(lit(1).alias(flag))
        else:
            self._computed.append(chosen.cast("int64").alias(flag))
            by.append(flag)
        place = col(flag).row_number().over(by or None)
        last = col(flag).count().over(by or None)
        wanted = place == (lit(1) if end == "first" else last)
        if chosen is not None:
            wanted = (col(flag) == 1) & wanted
        name = self.names.fresh("once", True)
        self._once[name] = column, when(wanted).then(col(column)).otherwise(None)
        if order is not None:
            self._by_order[name] = order
        return name

    def _guarded(
        self, result: Expr, column: str, missing: bool, kind: str, name: str
    ) -> tuple[Expr, bool, bool]:
        """``result``, NULL for a group without a value."""
        if self.grouped and not missing:
            return result, False, False
        holds_missing = kind in ("float", "text", "time", "date", "object", "other")
        if name in ("min", "max", "first", "last") and holds_missing:
            return result, True, False
        values = self._leaf("count", column, Expr.count)
        if kind in ("int", "bool"):
            dtype = self._dtype(column)
            plain = np.dtype("int64" if name == "sum" else dtype.numpy_dtype)
            masked = masked_name(plain)
            result = result.cast(stored_as(dtype, masked, masked, f"{plain}[pyarrow]"))
        return when(values > 0).then(result).otherwise(None), True, False

    def _dtype(self, column: str) -> LazyDtype:
        column = self._once[column][0] if column in self._once else column
        for expr in self._computed:
            if expr._ir.name == column:  # type: ignore[attr-defined]
                return self.values.dtype(expr)
        return self.values.dtype(col(column))

    def _count(
        self, argument: exp.Expr, where: exp.Expr | None
    ) -> tuple[Expr, bool, bool]:
        column, missing = self._input(argument, where)
        if not missing and where is None:
            return self._rows(), False, True
        return self._leaf("count", column, Expr.count), False, True

    def _count_distinct(
        self, node: exp.Distinct, where: exp.Expr | None
    ) -> tuple[Expr, bool, bool]:
        only(node, "expressions")
        if len(node.expressions) != 1 or isinstance(node.expressions[0], exp.Tuple):
            raise unsupported(node, "several columns")
        column, _ = self._input(node.expressions[0], where)
        return self._leaf("n_unique", column, Expr.n_unique), False, True

    def _sum(self, node: exp.Sum, where: exp.Expr | None) -> tuple[Expr, bool, bool]:
        column, missing = self._argument(node.this, where, "sum")
        kind = self._kind(column, node, _NUMBERS)
        return self._guarded(
            self._leaf("sum", column, Expr.sum), column, missing, kind, "sum"
        )

    def _corr(self, node: exp.Corr, where: exp.Expr | None) -> tuple[Expr, bool, bool]:
        (x, _), (y, _) = (
            self._input(node.this, where),
            self._input(node.expression, where),
        )
        leaf = self._leaf(f"corr {y}", x, lambda expr: expr.corr(col(y)))
        return leaf, True, False

    def _within_group(
        self, node: exp.WithinGroup, where: exp.Expr | None
    ) -> tuple[Expr, bool, bool]:
        function, order = node.this, node.expression
        if (
            not isinstance(function, (exp.PercentileCont, exp.PercentileDisc))
            or len(order.expressions) != 1
        ):
            raise unsupported(node)
        ordered = order.expressions[0]
        q = function.this
        if ordered.args.get("desc"):
            q = from_the_end(q)
        return self._quantile(function, ordered.this, q, where)

    def _quantile(
        self,
        node: exp.PercentileCont | exp.PercentileDisc,
        argument: exp.Expr,
        q: exp.Expr,
        where: exp.Expr | None,
    ) -> tuple[Expr, bool, bool]:
        if isinstance(node, exp.PercentileDisc):
            raise unsupported(node)
        share = share_of(self.values, q)
        column, missing = self._input(argument, where)
        self._kind(column, node, (*_NUMBERS, "time"))
        leaf = self._leaf(f"quantile {share}", column, lambda x: x.quantile(share))
        return leaf, missing or not self.grouped, False


def share_of(values: Values, node: exp.Expr) -> float:
    """The share of a quantile, such as 0.5."""
    from decimal import Decimal

    return float(
        values.constant(node, "the share of a quantile", (int, float, Decimal))
    )


def _and(node: exp.Expr, where: exp.Expr | None) -> exp.Expr:
    return node if where is None else exp.And(this=node, expression=where)
