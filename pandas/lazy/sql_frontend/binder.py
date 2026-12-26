"""Finds what the names in a query stand for.

``Binder.bind`` gives a copy of an expression in which each column has its name in
the plan and each subquery is a placeholder, so that two expressions that mean the
same are equal (``SELECT t.a + 1 ... GROUP BY a + 1``).
"""

from __future__ import annotations

from functools import partial
from typing import (
    TYPE_CHECKING,
    Any,
)

from sqlglot import exp

from pandas.lazy.sql_frontend.errors import (
    SQLError,
    only,
    text_of,
    unsupported,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
        Mapping,
    )

    from pandas import DataFrame
    from pandas.lazy.frame import LazyDataFrame
    from pandas.lazy.sql_frontend.names import (
        Column,
        Names,
        Output,
    )
    from pandas.lazy.sql_frontend.subqueries import Subquery


class Statement:
    """What all parts of one statement share."""

    def __init__(
        self,
        tables: Mapping[str, DataFrame | LazyDataFrame],
        names: Names,
        node: exp.Expr,
    ) -> None:
        self.tables = tables
        self.names = names
        parts = parts_of(node)
        # the names that the query has in it, in lower case: of columns and all else
        self.mentioned = _names_in(parts)
        self.kinds = set(map(type, parts))
        # by the name of the placeholder
        self.subqueries: dict[str, Subquery] = {}
        # the caller's frames that were read so far, by their names
        self.frames: dict[str, LazyDataFrame] = {}
        # by the id of a bound expression: itself, its columns, its subqueries
        self._parts: dict[int, tuple[exp.Expr, set[str], list[str]]] = {}

    def _read_by(self, node: exp.Expr) -> tuple[exp.Expr, set[str], list[str]]:
        known = self._parts.get(id(node))
        if known is None:
            parts = parts_of(node)
            columns = {part.name for part in parts if isinstance(part, exp.Column)}
            inside = [part.name for part in parts if isinstance(part, exp.Placeholder)]
            # (with the node, so that no other one gets its id)
            known = self._parts[id(node)] = node, columns, inside
        return known

    def has(self, *kinds: type[exp.Expr]) -> bool:
        """Whether the query has an expression of one of ``kinds`` anywhere."""
        return any(issubclass(kind, kinds) for kind in self.kinds)

    def references(self, node: exp.Expr) -> set[str]:
        """The columns (names in the plan) that a bound expression reads, those
        that its subqueries read from around them included."""
        _, columns, inside = self._read_by(node)
        return columns.union(*(self.subqueries[name].references for name in inside))

    def subqueries_in(self, node: exp.Expr) -> list[Subquery]:
        """The subqueries of a bound expression."""
        return [self.subqueries[name] for name in self._read_by(node)[2]]

    def has_subquery(self, node: exp.Expr) -> bool:
        return bool(self._read_by(node)[2])


def parts_of(node: exp.Expr) -> list[exp.Expr]:
    """``node`` and all that is in it, as ``node.walk()``, which takes three times
    as long."""
    found = [node]
    for part in found:  # (which grows)
        for value in part.args.values():
            if isinstance(value, exp.Expr):
                found.append(value)
            elif isinstance(value, list):
                found += [item for item in value if isinstance(item, exp.Expr)]
    return found


def _names_in(parts: list[exp.Expr]) -> set[str] | None:
    """The names in a query; None if it takes columns without naming them."""
    names = set()
    for part in parts:
        if isinstance(part, exp.Join) and part.args.get("method") == "NATURAL":
            return None
        if isinstance(this := part.args.get("this"), str):
            names.add(this.lower())
    return names


def column_node(physical: str) -> exp.Column:
    return exp.column(exp.to_identifier(physical, quoted=True))


def bound_node(physical: str) -> exp.Column:
    """A column that ``Binder.bind`` leaves as it is."""
    node = column_node(physical)
    node.meta["bound"] = True
    return node


def conjuncts(node: exp.Expr) -> Iterator[exp.Expr]:
    """The conditions that a (bound) condition joins with AND."""
    if isinstance(node, exp.And):
        yield from conjuncts(node.this)
        yield from conjuncts(node.expression)
    else:
        yield node


def all_of(nodes: list[exp.Expr]) -> exp.Expr:
    result = nodes[0]
    for node in nodes[1:]:
        result = exp.And(this=result, expression=node)
    return result


def _name_in(node: exp.Expr) -> str:
    if not isinstance(node, exp.Literal):
        raise unsupported(node, "the part of a time as a column")
    return node.name


def _interval_of(unit: str, args: list[exp.Expr]) -> exp.Interval:
    return exp.Interval(this=args[0], unit=exp.var(unit))


class RoundEven(exp.Expression, exp.Func):
    """``ROUND_EVEN``, which the parser does not know."""

    arg_types = {"this": True, "decimals": False}


# Functions the parser does not know, or knows by another name
_FUNCTIONS: dict[str, Any] = {
    "mean": lambda args: exp.Avg(this=args[0]),
    "now": lambda args: exp.CurrentTimestamp(),
    "timezone": lambda args: exp.AtTimeZone(this=args[1], zone=args[0]),
    "today": lambda args: exp.CurrentDate(),
    "iff": lambda args: exp.If(
        this=args[0], true=args[1], false=args[2] if len(args) > 2 else None
    ),
    "date_part": lambda args: exp.Extract(
        this=exp.var(_name_in(args[0])), expression=args[1]
    ),
    "round_even": lambda args: RoundEven(
        this=args[0], decimals=args[1] if len(args) > 1 else None
    ),
    "prefix": lambda args: exp.StartsWith(this=args[0], expression=args[1]),
    "octet_length": lambda args: exp.ByteLength(this=args[0]),
    "strlen": lambda args: exp.ByteLength(this=args[0]),
    **{
        f"to_{unit}s": partial(_interval_of, unit)
        for unit in ("year", "quarter", "month", "week", "hour", "minute", "second")
    },
    "to_milliseconds": partial(_interval_of, "millisecond"),
    "to_microseconds": partial(_interval_of, "microsecond"),
    "suffix": lambda args: exp.EndsWith(this=args[0], expression=args[1]),
}


def from_the_end(share: exp.Expr) -> exp.Expr:
    return exp.Sub(this=exp.Literal.number(1), expression=share)


def _quantile_of(node: exp.PercentileCont) -> exp.PercentileCont:
    """QUANTILE_CONT(x, q ORDER BY x) without its order."""
    order = node.expression
    if [sort.this for sort in order.expressions] != [node.this]:
        raise unsupported(node, "in the order of something else")
    share = order.this
    if order.expressions[0].args.get("desc"):
        share = from_the_end(share)
    return exp.PercentileCont(this=node.this, expression=share)


class Binder:
    """The names that one SELECT can use."""

    def __init__(
        self,
        statement: Statement,
        ctes: Mapping[str, Output],
        outer: Binder | None = None,
    ) -> None:
        self.statement = statement
        self.ctes = ctes
        self.outer = outer
        self.columns: list[Column] = []
        # expressions of the select list, by their names
        self.aliases: dict[str, exp.Expr] = {}
        # columns of the query around this one that it reads
        self.outer_references: set[str] = set()
        self._expanding: list[str] = []
        # SELECT *
        self.selects_all = False

    def reads(self, label: str) -> bool:
        """Whether the query may read the column ``label`` of a table."""
        mentioned = self.statement.mentioned
        return self.selects_all or mentioned is None or label.lower() in mentioned

    def bind(self, node: exp.Expr) -> exp.Expr:
        if isinstance(node, exp.Paren):
            return self.bind(node.this)
        if isinstance(node, exp.Column):
            return self._column(node)
        if isinstance(node, exp.Exists):
            return self._subquery("exists", node.this)
        if isinstance(node, exp.Subquery):
            return self._subquery("scalar", node)
        if isinstance(node, exp.In) and node.args.get("query") is not None:
            only(node, "this", "query", "negate")
            inside = self._subquery("in", node.args["query"], self.bind(node.this))
            return exp.Not(this=inside) if node.args.get("negate") else inside
        if isinstance(node, (exp.EQ, exp.NEQ)) and isinstance(
            node.expression, (exp.Any, exp.All)
        ):
            is_any = isinstance(node.expression, exp.Any)
            if is_any is not isinstance(node, exp.EQ):
                raise unsupported(node)
            inside = self._subquery("in", node.expression.this, self.bind(node.this))
            return inside if is_any else exp.Not(this=inside)
        if isinstance(node, (exp.Any, exp.All, exp.Query)):
            raise unsupported(node)
        if isinstance(node, exp.Anonymous) and node.name.lower() in _FUNCTIONS:
            try:
                node = _FUNCTIONS[node.name.lower()](node.expressions)
            except IndexError:
                raise SQLError(f"too few arguments: {text_of(node)}") from None
        if isinstance(node, exp.PercentileCont) and isinstance(
            node.expression, exp.Order
        ):
            node = _quantile_of(node)
        if isinstance(node, exp.IgnoreNulls) and isinstance(node.this, exp.AnyValue):
            node = node.this
        parts: dict[str, Any] = {}
        for name, value in node.args.items():
            if isinstance(value, exp.Expr):
                value = self.bind(value)
            elif isinstance(value, list):
                value = [
                    self.bind(item) if isinstance(item, exp.Expr) else item
                    for item in value
                ]
            parts[name] = value
        return type(node)(**parts)

    def _subquery(
        self, kind: str, query: exp.Expr, operand: exp.Expr | None = None
    ) -> exp.Expr:
        from pandas.lazy.sql_frontend.subqueries import make_subquery

        while isinstance(query, exp.Subquery) and not any(
            query.args.get(part) for part in ("order", "limit", "offset", "with_")
        ):
            query = query.this
        subqueries = self.statement.subqueries
        subquery = make_subquery(kind, query, operand, self)
        name = f"subquery_{len(subqueries) + 1}"
        subqueries[name] = subquery
        return exp.Placeholder(this=name)

    def _column(self, node: exp.Column) -> exp.Expr:
        if node.meta.get("bound"):
            return column_node(node.name)
        only(node, "this", "table")
        if isinstance(node.this, exp.Star):
            raise unsupported(node)
        table = node.args.get("table")
        found = self.find(node.this, table)
        if found is not None:
            return column_node(found.physical)
        if table is None:
            aliased = self._alias(node.name)
            if aliased is not None:
                return aliased
        around = self.outer
        if around is not None:
            found = around.find(node.this, table)
            if found is not None:
                self.outer_references.add(found.physical)
                return column_node(found.physical)
            while around.outer is not None:
                around = around.outer
                if around.find(node.this, table) is not None:
                    raise unsupported(
                        node, "a column from more than one query further out"
                    )
        names = sorted({column.name for column in self.columns if not column.hidden})
        shown = ", ".join(names[:20]) + (", ..." if len(names) > 20 else "")
        raise SQLError(f"no column {text_of(node)}; there are: {shown}")

    def _alias(self, name: str) -> exp.Expr | None:
        found = self.aliases.get(name)
        if found is None:
            alike = [key for key in self.aliases if key.lower() == name.lower()]
            found = self.aliases[alike[0]] if len(alike) == 1 else None
        if found is None or name in self._expanding:
            return None
        self._expanding.append(name)
        try:
            return self.bind(found)
        finally:
            self._expanding.pop()

    def find(self, name: exp.Expr, table: exp.Expr | None = None) -> Column | None:
        """The column called ``name``; None if there is none."""
        candidates = self.columns
        if table is not None:
            candidates = self.of_table(table)
        else:
            candidates = [column for column in candidates if not column.hidden]
        text = name.name
        found = [column for column in candidates if column.name == text]
        if not found and not name.args.get("quoted"):
            lowered = text.lower()
            found = [c for c in candidates if c.name.lower() == lowered]
        if len(found) > 1:
            where = ", ".join(sorted({f"{c.table}.{c.name}" for c in found}))
            raise SQLError(f"column {text!r} is ambiguous: {where}")
        return found[0] if found else None

    def of_table(self, table: exp.Expr) -> list[Column]:
        name = table.name.lower()
        return [
            c for c in self.columns if c.table is not None and c.table.lower() == name
        ]
