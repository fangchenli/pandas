"""Aggregates that a coarser grouping set can take from the groups of a finer one.

``GROUP BY ROLLUP (a, b)`` groups the rows by ``a, b``; the groups by ``a`` are then
made from those, of which there are far fewer than rows. A sum is the sum of the sums,
a count is the sum of the counts, and a mean is a sum divided by a count.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlglot import exp

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pandas.lazy.sql_frontend.values import (
        Values,
    )


class Partials:
    """The ``parts`` that every grouping set needs, and how the aggregates of the
    query are made of them."""

    def __init__(self) -> None:
        self.parts: list[exp.Expr] = []
        self._made_of: dict[exp.Expr, list[exp.Expr]] = {}

    @classmethod
    def of(cls, aggregates: Sequence[exp.Expr], values: Values) -> Partials | None:
        """None if one of ``aggregates`` cannot be made of parts."""
        partials = cls()
        for node in aggregates:
            parts = _parts(node, values)
            if parts is None:
                return None
            partials._made_of[node] = parts
            partials.parts += [part for part in parts if part not in partials.parts]
        return partials

    def results(self, columns: dict[exp.Expr, exp.Expr]) -> dict[exp.Expr, exp.Expr]:
        """Each aggregate of the query, where ``columns`` hold the parts."""
        return {
            node: exp.Div(this=columns[parts[0]], expression=columns[parts[1]])
            if len(parts) == 2
            else columns[parts[0]]
            for node, parts in self._made_of.items()
        }


def merged(part: exp.Expr, column: exp.Expr) -> exp.Expr:
    """The aggregate that makes a part of a coarser set from ``column``, which holds
    it for the finer one."""
    function = part.this if isinstance(part, exp.Filter) else part
    if isinstance(function, (exp.Min, exp.Max)):
        return type(function)(this=column)
    total = exp.Sum(this=column)
    if isinstance(function, exp.Count):
        # (the set of all rows has a count also where there is no group)
        whole = exp.Cast(this=total, to=exp.DataType.build("BIGINT"))
        return exp.Coalesce(this=whole, expressions=[exp.Literal.number(0)])
    return total


def _parts(node: exp.Expr, values: Values) -> list[exp.Expr] | None:
    function = node.this if isinstance(node, exp.Filter) else node
    if type(function) in (exp.Min, exp.Max, exp.Count):
        distinct = isinstance(function.this, exp.Distinct)
        return None if distinct or function.expressions else [node]
    if type(function) not in (exp.Sum, exp.Avg):
        return None
    argument = function.this
    if isinstance(argument, exp.Distinct):
        return None
    if values.kind(values.value(argument)) not in ("int", "float"):
        return None
    if isinstance(function, exp.Sum):
        return [node]
    number = exp.Cast(this=argument, to=exp.DataType.build("DOUBLE"))
    parts: list[exp.Expr] = [exp.Sum(this=number), exp.Count(this=argument)]
    if isinstance(node, exp.Filter):
        where = node.expression
        parts = [exp.Filter(this=part, expression=where) for part in parts]
    return parts
