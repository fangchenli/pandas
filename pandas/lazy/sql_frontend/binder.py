"""Finds what the names in a query stand for.

``Binder.bind`` gives a copy of an expression in which each column has its name in
the plan and each subquery is a placeholder, so that two expressions that mean the
same are equal (``SELECT t.a + 1 ... GROUP BY a + 1``).
"""

from __future__ import annotations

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
        self, tables: Mapping[str, DataFrame | LazyDataFrame], names: Names
    ) -> None:
        self.tables = tables
        self.names = names
        # by the name of the placeholder
        self.subqueries: dict[str, Subquery] = {}

    def references(self, node: exp.Expr) -> set[str]:
        """The columns (names in the plan) that a bound expression reads, those
        that its subqueries read from around them included."""
        found = set()
        for part in node.walk():
            if isinstance(part, exp.Column):
                found.add(part.name)
            elif isinstance(part, exp.Placeholder):
                found |= self.subqueries[part.name].references
        return found

    def has_subquery(self, node: exp.Expr) -> bool:
        return node.find(exp.Placeholder) is not None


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


# Functions the parser does not know, or knows by another name
_FUNCTIONS: dict[str, Any] = {
    "mean": lambda args: exp.Avg(this=args[0]),
    "now": lambda args: exp.CurrentTimestamp(),
    "today": lambda args: exp.CurrentDate(),
    "iff": lambda args: exp.If(
        this=args[0], true=args[1], false=args[2] if len(args) > 2 else None
    ),
    "date_part": lambda args: exp.Extract(
        this=exp.var(args[0].name), expression=args[1]
    ),
    "prefix": lambda args: exp.StartsWith(this=args[0], expression=args[1]),
    "suffix": lambda args: exp.EndsWith(this=args[0], expression=args[1]),
}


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

    def bind(self, node: exp.Expr) -> exp.Expr:
        return self._bind(node.copy())

    def _bind(self, node: exp.Expr) -> exp.Expr:
        if isinstance(node, exp.Paren):
            return self._bind(node.this)
        if isinstance(node, exp.Column):
            return self._column(node)
        if isinstance(node, exp.Exists):
            return self._subquery("exists", node.this)
        if isinstance(node, exp.Subquery):
            return self._subquery("scalar", node)
        if isinstance(node, exp.In) and node.args.get("query") is not None:
            only(node, "this", "query", "negate")
            inside = self._subquery("in", node.args["query"], self._bind(node.this))
            return exp.Not(this=inside) if node.args.get("negate") else inside
        if isinstance(node, (exp.EQ, exp.NEQ)) and isinstance(
            node.expression, (exp.Any, exp.All)
        ):
            is_any = isinstance(node.expression, exp.Any)
            if is_any is not isinstance(node, exp.EQ):
                raise unsupported(node)
            inside = self._subquery("in", node.expression.this, self._bind(node.this))
            return inside if is_any else exp.Not(this=inside)
        if isinstance(node, (exp.Any, exp.All, exp.Query)):
            raise unsupported(node)
        if isinstance(node, exp.Anonymous) and node.name.lower() in _FUNCTIONS:
            try:
                node = _FUNCTIONS[node.name.lower()](node.expressions)
            except IndexError:
                raise SQLError(f"too few arguments: {text_of(node)}") from None
        if isinstance(node, exp.IgnoreNulls) and isinstance(node.this, exp.AnyValue):
            node = node.this
        for name, value in list(node.args.items()):
            if isinstance(value, exp.Expr):
                node.set(name, self._bind(value))
            elif isinstance(value, list):
                node.set(
                    name,
                    [
                        self._bind(item) if isinstance(item, exp.Expr) else item
                        for item in value
                    ],
                )
        return node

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
