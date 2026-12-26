"""
Constants among the keys of a group-by.

A key that has the same value in every row makes no groups of its own: the pass
groups by the other keys and gives the constant to each group (ClickBench q35
groups by ``1, URL``). Sorts, top rows and filters of the groups stay directly
above the group-by, where the physical plan looks for them. A key is also constant
if a filter below asks for one value of it (the year of TPC-DS q78).
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

from pandas import isna
from pandas.lazy.expr import Expr
from pandas.lazy.ir import (
    Alias,
    Call,
    FieldRef,
    IRNode,
    Literal,
)
from pandas.lazy.naming import renamed_column
from pandas.lazy.optimize.base import PlanVisitor
from pandas.lazy.optimize.equal_keys import known_conditions
from pandas.lazy.optimize.key_sets import never_missing
from pandas.lazy.optimize.utils import (
    extract_output_name,
    get_referenced_columns,
)
from pandas.lazy.plan import (
    Aggregate,
    Filter,
    Project,
    Sort,
    TopK,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    from pandas.lazy.plan import LogicalPlan


def _constant(plan: LogicalPlan, name: str) -> Literal | None:
    """The value that every row of ``plan`` has in the column ``name``, if it is known
    and not missing (rows with a missing key are in no group)."""
    column = name
    source = plan
    while isinstance(source, Project):
        node = next(
            (e._ir for e in source.exprs if extract_output_name(e) == column), None
        )
        if isinstance(node, Alias):
            node = node.arg
        if isinstance(node, Literal):
            known = isinstance(node.value, (bool, int, float, str))
            return node if known and not isna(node.value) else None
        if isinstance(node, Call) and node.function == "is_null":
            (tested,) = node.args
            if isinstance(tested, FieldRef) and never_missing(
                source.input, tested.name
            ):
                return Literal(False)
        if not isinstance(node, FieldRef):
            return None
        source, column = source.input, node.name
    for part in known_conditions(source, {column: column}):
        if isinstance(part, Call) and part.function == "equal":
            for value in part.args:
                # (a zero may be -0.0, which is written otherwise)
                if isinstance(value, Literal) and value.value != 0:
                    return value
    return None


class ConstantKeyRemoval(PlanVisitor):
    """Group by the keys that are no constants."""

    def optimize(self, plan: LogicalPlan) -> LogicalPlan:
        # id of a projection above a group-by, as made here -> the projection (held,
        # so that no other plan gets its id) and the constants it adds
        self._added: dict[int, tuple[Project, frozenset[str]]] = {}
        return super().optimize(plan)

    def visit_aggregate(self, plan: Aggregate) -> LogicalPlan:
        visited = super().visit_aggregate(plan)
        if not isinstance(visited, Aggregate):
            return visited
        rewritten = self._rewrite(visited)
        return visited if rewritten is None else rewritten

    def visit_sort(self, plan: Sort) -> LogicalPlan:
        return self._below_constants(super().visit_sort(plan), plan.by)

    def visit_topk(self, plan: TopK) -> LogicalPlan:
        return self._below_constants(super().visit_topk(plan), plan.by)

    def visit_filter(self, plan: Filter) -> LogicalPlan:
        return self._below_constants(super().visit_filter(plan), [plan.predicate])

    def _below_constants(self, plan: LogicalPlan, read: Iterable[Expr]) -> LogicalPlan:
        """``plan``, a node that reads the columns of ``read``, with the constants
        added after it."""
        assert isinstance(plan, (Filter, Sort, TopK))
        above = plan.input
        added = self._added.get(id(above))
        if added is None:
            return plan
        above, constants = added
        if any(get_referenced_columns(expr) & constants for expr in read):
            return plan
        return self._project(
            dataclasses.replace(plan, input=above.input), above.exprs, constants
        )

    def _project(
        self, plan: LogicalPlan, exprs: tuple[Expr, ...], constants: frozenset[str]
    ) -> Project:
        out = Project(plan, exprs)
        self._added[id(out)] = (out, constants)
        return out

    def _rewrite(self, plan: Aggregate) -> Project | None:
        below = plan.input
        constants: dict[str, IRNode] = {}
        keys = []
        for key in plan.group_by:
            pair = renamed_column(key)
            value = None if pair is None else _constant(below, pair[1])
            if pair is not None and value is not None:
                constants[pair[0]] = value
            else:
                keys.append(key)
        if not constants or not keys:
            # (without keys there is one group, also of no rows)
            return None
        read: set[str] = set()
        for expr in (*keys, *plan.agg_exprs):
            read |= get_referenced_columns(expr)
        if isinstance(below, Project):
            source, exprs = below.input, below.exprs
        else:
            names = below.resolve_schema().names
            source, exprs = below, tuple(Expr(FieldRef(name)) for name in names)
        exprs = tuple(e for e in exprs if extract_output_name(e) in read)
        grouped = Aggregate(Project(source, exprs), tuple(keys), plan.agg_exprs)
        schema = plan.resolve_schema()
        out = self._project(
            grouped,
            tuple(
                Expr(
                    Alias(constants[name], name)
                    if name in constants
                    else FieldRef(name)
                )
                for name in schema.names
            ),
            frozenset(constants),
        )
        return out if out.resolve_schema() == schema else None
