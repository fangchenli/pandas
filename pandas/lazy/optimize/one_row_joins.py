"""
Join a table of one row after a group-by, not before it.

SQL compares the groups with the result of a scalar subquery: ``HAVING sum(x) >
(SELECT max(...))`` joins the one row of the subquery to each row and takes its
``max`` in each group, which is the value itself (TPC-DS q23). The pass groups the
rows without it and joins the row to the groups.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

from pandas.lazy.expr import Expr
from pandas.lazy.expr_props import is_row_wise
from pandas.lazy.ir import (
    Alias,
    Call,
    FieldRef,
    IRNode,
)
from pandas.lazy.optimize.base import PlanVisitor
from pandas.lazy.optimize.utils import (
    build_join_column_mapping,
    extract_output_name,
    get_referenced_columns,
    substitute_columns,
)
from pandas.lazy.plan import (
    Aggregate,
    Join,
    Project,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    from pandas.lazy.plan import LogicalPlan


class OneRowJoinsLater(PlanVisitor):
    """Move a cross join with a table of one row above the group-by."""

    def visit_aggregate(self, plan: Aggregate) -> LogicalPlan:
        visited = super().visit_aggregate(plan)
        if not isinstance(visited, Aggregate):
            return visited
        rewritten = _joined_later(visited)
        return visited if rewritten is None else rewritten


def _joined_later(plan: Aggregate) -> LogicalPlan | None:
    below = plan.input
    exprs: tuple[Expr, ...] | None = None
    if isinstance(below, Project):
        exprs, below = below.exprs, below.input
    if not isinstance(below, Join) or below.how != "cross" or not plan.group_by:
        return None
    columns = build_join_column_mapping(below)
    if _has_one_row(below.right):
        rows, row = below.left, below.right
        of_rows, of_row = columns.left_columns, columns.right_columns
    elif _has_one_row(below.left):
        rows, row = below.right, below.left
        of_rows, of_row = columns.right_columns, columns.left_columns
    else:
        return None
    if exprs is None:
        exprs = tuple(Expr(FieldRef(name)) for name in (*of_rows, *of_row))
    elif not all(is_row_wise(e._ir) for e in exprs):
        return None

    # The aggregates of the row's columns, as those columns
    values: dict[str, str] = {}
    others = []
    from_row = {
        extract_output_name(e) for e in exprs if get_referenced_columns(e) & set(of_row)
    }
    for expr in plan.agg_exprs:
        if get_referenced_columns(expr).isdisjoint(from_row):
            others.append(expr)
            continue
        column = _extreme_of(expr._ir)
        if column is None:
            return None
        values[extract_output_name(expr)] = column
    if not values or not others or _read_by(plan.group_by) & from_row:
        return None

    inputs = {extract_output_name(e): e._ir for e in exprs}

    def taken(names: Iterable[str], sources: dict[str, str]) -> list[IRNode] | None:
        found = [inputs[name] for name in names]
        if not all(get_referenced_columns(Expr(e)) <= sources.keys() for e in found):
            return None
        return [
            substitute_columns(e.arg if isinstance(e, Alias) else e, sources)
            for e in found
        ]

    read = [name for name in inputs if name in _read_by((*plan.group_by, *others))]
    below_groups = taken(read, of_rows)
    of_the_row = taken(values.values(), of_row)
    if below_groups is None or of_the_row is None:
        return None
    grouped = Aggregate(
        _project(rows, read, below_groups), plan.group_by, tuple(others)
    )
    joined = dataclasses.replace(
        below,
        left=_joined_later(grouped) or grouped,
        right=_project(row, values, of_the_row),
    )
    schema = plan.resolve_schema()
    out = Project(joined, tuple(Expr(FieldRef(name)) for name in schema.names))
    return out if out.resolve_schema() == schema else None


def _project(
    plan: LogicalPlan, names: Iterable[str], nodes: Iterable[IRNode]
) -> Project:
    pairs = zip(names, nodes, strict=True)
    return Project(plan, tuple(Expr(Alias(node, name)) for name, node in pairs))


def _read_by(exprs: Iterable[Expr]) -> set[str]:
    return {name for expr in exprs for name in get_referenced_columns(expr)}


def _extreme_of(node: IRNode) -> str | None:
    """The column of which ``node`` is the smallest or largest value."""
    if isinstance(node, Alias):
        node = node.arg
    if (
        isinstance(node, Call)
        and node.is_aggregate
        and node.function in ("min", "max")
        and not node.kwargs
        and len(node.args) == 1
        and isinstance(node.args[0], FieldRef)
    ):
        return node.args[0].name
    return None


def _has_one_row(plan: LogicalPlan) -> bool:
    while isinstance(plan, Project) and all(is_row_wise(e._ir) for e in plan.exprs):
        plan = plan.input
    if isinstance(plan, Join) and plan.how == "cross":
        return _has_one_row(plan.left) and _has_one_row(plan.right)
    return isinstance(plan, Aggregate) and not plan.group_by
