"""
Filters on the keys of a group-by, below it.

The rows of a group have the same keys, so a condition on them keeps all or none of
the rows (TPC-DS q78 groups the sales of all years and reads those of one). A group-by
that several filters read is still made once: of the rows that any of them asks for,
and the filters stay.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

from pandas.lazy.expr import Expr
from pandas.lazy.expr_props import (
    is_cheap,
    is_row_wise,
    split_conjuncts,
)
from pandas.lazy.ir import (
    Alias,
    Call,
    IRNode,
    Literal,
)
from pandas.lazy.naming import extract_output_name
from pandas.lazy.optimize.base import PlanVisitor
from pandas.lazy.optimize.cardinality import estimate_selectivity
from pandas.lazy.optimize.constant_folding import folded
from pandas.lazy.optimize.filter_pushdown import PredicatePushdown
from pandas.lazy.optimize.predicates import (
    MOST_KEPT,
    all_of,
)
from pandas.lazy.optimize.utils import (
    get_referenced_columns,
    rewrite_predicate_through_project,
)
from pandas.lazy.plan import (
    Aggregate,
    Filter,
)
from pandas.lazy.type_inference import is_value_dependent

if TYPE_CHECKING:
    from pandas.lazy.plan import LogicalPlan

# How deep group-bys of group-bys are looked through.
_ROUNDS = 6


class GroupFilters(PlanVisitor):
    """Move conditions on the keys of a group-by below it."""

    def optimize(self, plan: LogicalPlan) -> LogicalPlan:
        # The group-bys that had their turn (held, so that no other gets the id)
        self._done: dict[int, Aggregate] = {}
        for _ in range(_ROUNDS):
            # group-by -> what to filter below it; filter -> what stays of it
            self._below: dict[int, Expr] = {}
            self._above: dict[int, list[IRNode]] = {}
            self._find(plan)
            if not self._below:
                break
            plan = super().optimize(plan)
        return plan

    def _find(self, plan: LogicalPlan) -> None:
        nodes: dict[int, LogicalPlan] = {}
        readers: dict[int, list[LogicalPlan]] = {}
        stack = [plan]
        while stack:
            node = stack.pop()
            if id(node) in nodes:
                continue
            nodes[id(node)] = node
            for child in node.children():
                readers.setdefault(id(child), []).append(node)
                stack.append(child)
        for node in nodes.values():
            if isinstance(node, Aggregate) and id(node) not in self._done:
                filters = [
                    f for f in readers.get(id(node), []) if isinstance(f, Filter)
                ]
                if (
                    node.group_by
                    and len(filters) == len(readers.get(id(node), [])) > 0
                    and all(is_row_wise(f.predicate._ir) for f in filters)
                ):
                    self._split(node, filters)

    def _split(self, plan: Aggregate, filters: list[Filter]) -> None:
        """Note the conditions of ``filters``, the only readers of ``plan``, that go
        below it."""
        # for each filter: the columns that a condition reads -> such conditions
        asked: list[dict[frozenset[str], list[IRNode]]] = []
        above: list[IRNode] = []
        for reader in filters:
            by_columns: dict[frozenset[str], list[IRNode]] = {}
            for part in split_conjuncts(reader.predicate._ir):
                moved = _on_input(plan, part)
                if moved is None:
                    above.append(part)
                    continue
                read = frozenset(get_referenced_columns(Expr(moved)))
                by_columns.setdefault(read, []).append(moved)
            asked.append(by_columns)
        # What each filter asks of some columns, any of it: one after the other, so that
        # each goes to the table that has the columns.
        wanted = []
        for read in asked[0]:
            if all(read in by_columns for by_columns in asked):
                any_of = [all_of(by_columns[read])._ir for by_columns in asked]
                either = folded(
                    functools.reduce(lambda x, y: Call("or_", (x, y)), any_of)
                )._ir
                if not (isinstance(either, Literal) and either.value is True):
                    wanted.append(either)
        if not wanted:
            return
        predicate = all_of(wanted)
        share = estimate_selectivity(predicate._ir, plan.input.column_statistics)
        if share > MOST_KEPT:
            return
        self._below[id(plan)] = predicate
        if len(filters) == 1:
            self._above[id(filters[0])] = above

    def visit_aggregate(self, plan: Aggregate) -> LogicalPlan:
        source = self.visit(plan.input)
        wanted = self._below.get(id(plan))
        if wanted is not None:
            source = PredicatePushdown()._push_filter(source, wanted)
        out = plan
        if source is not plan.input:
            out = Aggregate(source, plan.group_by, plan.agg_exprs)
        if wanted is not None or id(plan) in self._done:
            self._done[id(out)] = out
        return out

    def visit_filter(self, plan: Filter) -> LogicalPlan:
        stays = self._above.get(id(plan))
        if stays is None:
            return self.over_visited(plan)
        source = self.visit(plan.input)
        return Filter(source, all_of(stays)) if stays else source


def _on_input(plan: Aggregate, part: IRNode) -> IRNode | None:
    """The condition ``part`` on the keys of ``plan`` as one on its input; None if it
    reads an aggregate or costs more for each row than a comparison."""
    keys = {
        extract_output_name(e): e._ir.arg if isinstance(e._ir, Alias) else e._ir
        for e in plan.group_by
    }
    read = get_referenced_columns(Expr(part))
    if not read or not read <= keys.keys():
        return None
    out = plan.resolve_schema()
    if any(out[name].categorical for name in read):
        return None
    moved = rewrite_predicate_through_project(part, keys)
    if moved is None or not is_cheap(moved):
        return None
    # (a row with a missing key is in no group: it may not fail or change a type)
    return None if is_value_dependent(moved, plan.input.resolve_schema()) else moved
