"""
Compute columns from texts of a small table before a join repeats its rows.

A SQL group-by makes two keys of a text that may be missing: the text with ``""`` for
missing ones, and whether it is missing. Computed above a join, that is done for each
of the rows that the join gives; in the small table it is done once for each text::

    Project(fill_null(i_brand), is_null(i_brand))
      Join(ss_item_sk = i_item_sk)
        sales
        items

    Project(key, flag)
      Join(ss_item_sk = i_item_sk)
        sales
        Project(i_item_sk, fill_null(i_brand) as key, is_null(i_brand) as flag)
          items

The keys are then also columns that the join takes from the table as they are, so that
the group-by gets their numbers in the table instead of the texts (TPC-DS q67).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from pandas.lazy.expr import (
    Expr,
    col,
)
from pandas.lazy.expr_props import child_nodes
from pandas.lazy.ir import (
    Alias,
    Call,
    FieldRef,
    Literal,
)
from pandas.lazy.naming import (
    extract_output_name,
    fresh_name,
)
from pandas.lazy.optimize.base import PlanVisitor
from pandas.lazy.optimize.join_reorder import rows_of_joins
from pandas.lazy.optimize.utils import (
    build_join_column_mapping,
    get_referenced_columns,
    replace_columns,
)
from pandas.lazy.plan import (
    Join,
    Project,
    with_fields,
)
from pandas.lazy.walk import (
    each_node,
    reader_counts,
)

if TYPE_CHECKING:
    from pandas.lazy.ir import IRNode
    from pandas.lazy.plan import LogicalPlan

# Rows of the join, or more, and for each row of the small table
_MIN_ROWS = 20_000
_ROWS_PER_ROW = 4

# What is computed early: nothing that fails for a row which the join drops
_FUNCTIONS = frozenset(
    {
        "coalesce",
        "fill_null",
        "is_not_null",
        "is_null",
        "str_lower",
        "str_slice",
        "str_upper",
    }
)


class ComputedEarly(PlanVisitor):
    """Columns computed from texts of a small table, below its join."""

    def optimize(self, plan: LogicalPlan) -> LogicalPlan:
        if not any(isinstance(node, Join) for node in each_node(plan)):
            return plan
        self._readers = reader_counts(plan)
        # plans that are read more than once stay as they are, to run once
        self._shared: dict[int, LogicalPlan] = {}
        self._estimates: dict[int, tuple[LogicalPlan, float]] = {}
        return super().optimize(plan)

    def visit(self, plan: LogicalPlan) -> LogicalPlan:
        visited = super().visit(plan)
        if self._readers[id(plan)] > 1:
            self._shared[id(visited)] = visited
        return visited

    def visit_project(self, plan: Project) -> LogicalPlan:
        plan = self.over_visited(plan)
        below, exprs = plan.input, list(plan.exprs)
        schema = below.resolve_schema()
        for i, expr in enumerate(exprs):
            node = expr._ir.arg if isinstance(expr._ir, Alias) else expr._ir
            if not isinstance(node, Call) or not _is_plain(node):
                continue
            read = get_referenced_columns(expr)
            if not any(schema[n].category == "string" for n in read):
                continue
            name = extract_output_name(expr)
            taken = set(plan.resolve_schema().names)
            found = self._with_column(below, node, name, taken, 0.0)
            if found is not None:
                below, computed = found
                exprs[i] = col(computed).alias(name)
        return plan if below is plan.input else Project(below, tuple(exprs))

    def _with_column(
        self, plan: LogicalPlan, node: IRNode, name: str, taken: set[str], rows: float
    ) -> tuple[LogicalPlan, str] | None:
        """``plan`` with one more column, ``node``, that is computed in a small table
        below it, and the column's name: ``name`` or, if that is ``taken``, a similar
        one. ``rows``: the most that a join above gives. None if there is no such
        table."""
        if id(plan) in self._shared:
            return None
        read = get_referenced_columns(Expr(node))
        taken = taken | set(plan.resolve_schema().names)
        if isinstance(plan, Project):
            origin = {extract_output_name(e): _column(e._ir) for e in plan.exprs}
            columns = {n: c for n, c in origin.items() if n in read and c is not None}
            if len(columns) < len(read):
                return None
            node = replace_columns(node, columns)
            found = self._with_column(plan.input, node, name, taken, rows)
            if found is None:
                return None
            below, name = found
            return Project(below, (*plan.exprs, col(name))), name
        if not isinstance(plan, Join) or plan.how not in ("inner", "left"):
            return None
        joined = self._rows(plan)
        rows = max(rows, joined)
        origins = build_join_column_mapping(plan)
        if read <= origins.left_columns.keys():
            place, side, columns_of = "left", plan.left, origins.left_columns
        elif read <= origins.right_columns.keys() and plan.how == "inner":
            place, side, columns_of = "right", plan.right, origins.right_columns
        else:
            return None
        node = replace_columns(node, {n: FieldRef(columns_of[n]) for n in read})
        taken |= set(plan.left.resolve_schema().names) | set(
            plan.right.resolve_schema().names
        )
        found = self._with_column(side, node, name, taken, rows)
        if found is None:
            if rows < max(_MIN_ROWS, self._rows(side) * _ROWS_PER_ROW):
                return None
            name = fresh_name(name, taken)
            found = _next_to_columns(side, Expr(node).alias(name)), name
        out = with_fields(plan, **{place: found[0]})
        self._estimates[id(out)] = out, joined
        return out, found[1]

    def _rows(self, plan: LogicalPlan) -> float:
        """The estimated rows of ``plan``, found once for each."""
        known = self._estimates.get(id(plan))
        if known is None:
            known = plan, rows_of_joins(plan) or math.inf
            self._estimates[id(plan)] = known
        return known[1]


def _is_plain(node: IRNode) -> bool:
    if isinstance(node, (FieldRef, Literal)):
        return True
    if not isinstance(node, Call) or node.function not in _FUNCTIONS:
        return False
    return all(map(_is_plain, child_nodes(node) or ()))


def _column(node: IRNode) -> FieldRef | None:
    node = node.arg if isinstance(node, Alias) else node
    return node if isinstance(node, FieldRef) else None


def _next_to_columns(plan: LogicalPlan, computed: Expr) -> Project:
    """The columns of ``plan`` and one ``computed`` from them."""
    if isinstance(plan, Project):
        origin = {extract_output_name(e): _column(e._ir) for e in plan.exprs}
        columns = {n: c for n, c in origin.items() if c is not None}
        if get_referenced_columns(computed) <= columns.keys():
            node = replace_columns(computed._ir, columns)
            return Project(plan.input, (*plan.exprs, Expr(node)))
    return Project(plan, (*map(col, plan.resolve_schema().names), computed))
