"""Optimizer pass: projections that change nothing go."""

from __future__ import annotations

from typing import TypeGuard

from pandas.lazy.expr import Expr
from pandas.lazy.ir import (
    Alias,
    FieldRef,
    Literal,
)
from pandas.lazy.optimize.base import PlanVisitor
from pandas.lazy.optimize.unseen_sort import unique_on
from pandas.lazy.optimize.utils import (
    extract_output_name,
    reads_no_star,
    sources_of_columns,
    substitute_columns,
)
from pandas.lazy.plan import (
    Distinct,
    Filter,
    Join,
    LogicalPlan,
    Project,
    Sort,
    with_fields,
)


def _read_from(expr: Expr, sources: dict[str, str]) -> Expr:
    """``expr`` with its columns read from their ``sources``, under the same name."""
    node = substitute_columns(expr._ir, sources)
    if isinstance(node, FieldRef) and node is not expr._ir:
        node = Alias(node, extract_output_name(expr))
    return Expr(node)


def _is_distinct_again(plan: LogicalPlan) -> TypeGuard[Distinct]:
    """Whether ``plan`` takes the distinct rows of joins with a plan of distinct rows,
    as ``EarlyGroups`` makes them: most rows differ already."""
    if not isinstance(plan, Distinct) or plan.subset is not None:
        return False
    todo = [plan.input]
    while todo:
        node = todo.pop()
        if isinstance(node, Distinct):
            return True
        if isinstance(node, Project):
            todo.append(node.input)
        elif isinstance(node, Join):
            todo += [node.left, *([node.right] if node.how == "inner" else [])]
    return False


class DeadCodeElimination(PlanVisitor):
    """
    Remove unreachable or useless code from the plan.

    This pass identifies and removes:
    1. Filter nodes with constant True predicate (no filtering needed)
    2. Project nodes that don't change anything (identity projections)
    3. Sort nodes with zero columns (no-op)
    4. Distinct nodes over rows that are known to differ
    """

    def visit_filter(self, plan: Filter) -> LogicalPlan:
        new_input = self.visit(plan.input)

        # Check if predicate is constant True
        pred_ir = plan.predicate._ir
        if isinstance(pred_ir, Literal) and pred_ir.value is True:
            # Filter with True predicate is dead code
            return new_input

        return with_fields(plan, input=new_input)

    def visit_project(self, plan: Project) -> LogicalPlan:
        new_input = self.visit(plan.input)

        # Check if this is an identity projection
        if self._is_identity_projection(plan):
            return new_input

        sources = sources_of_columns(new_input)
        if sources is not None and reads_no_star(plan.exprs):
            # Project(exprs, Project(plain columns, X)) -> Project(exprs, X):
            # the inner selection changes no value (a lift above a join leaves
            # one); a group-by over a join chain is planned from the Project
            # right over the chain (eager-style q10: 51 ms with both, 38 merged)
            assert isinstance(new_input, Project)
            exprs = tuple(_read_from(e, sources) for e in plan.exprs)
            merged = Project(new_input.input, exprs)
            return merged.input if self._is_identity_projection(merged) else merged

        return with_fields(plan, input=new_input)

    def visit_distinct(self, plan: Distinct) -> LogicalPlan:
        new_input = self.visit(plan.input)
        names = plan.subset or new_input.resolve_schema().names
        if unique_on(new_input, frozenset(names)):
            return new_input
        return with_fields(plan, input=new_input)

    def visit_join(self, plan: Join) -> LogicalPlan:
        left, right = self.visit(plan.left), self.visit(plan.right)
        if plan.how not in ("semi", "anti"):
            return with_fields(plan, left=left, right=right)
        if _is_distinct_again(right):
            right = right.input
        if _is_distinct_again(left):
            return with_fields(
                left, input=with_fields(plan, left=left.input, right=right)
            )
        return with_fields(plan, left=left, right=right)

    def visit_sort(self, plan: Sort) -> LogicalPlan:
        new_input = self.visit(plan.input)

        # Check if sorting by zero columns (no-op)
        if len(plan.by) == 0:
            return new_input

        return with_fields(plan, input=new_input)

    def _is_identity_projection(self, project: Project) -> bool:
        """Check if a Project is an identity transformation."""
        input_schema = project.input.resolve_schema()
        input_names = input_schema.names

        if len(project.exprs) != len(input_names):
            return False

        for expr, expected_name in zip(project.exprs, input_names, strict=False):
            ir = expr._ir
            if isinstance(ir, FieldRef):
                if ir.name != expected_name:
                    return False
            elif isinstance(ir, Alias):
                if ir.name != expected_name:
                    return False
                if not isinstance(ir.arg, FieldRef):
                    return False
                if ir.arg.name != expected_name:
                    return False
            else:
                return False

        return True
