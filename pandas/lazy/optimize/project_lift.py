"""
Lift a plain column selection between two joins above the outer join.

Code written against eager pandas selects columns after each merge::

    x = customer.merge(orders, ...)[["o_key", "o_date"]]
    x.merge(lineitem, ...)

The selection changes no row, but as a Project between the joins it hides
the join chain from join reordering and from the physical planner, which
then runs each join on its own and gathers every carried column after it
(TPC-H q3 written this way took 53 ms instead of 21). Here::

    Join(Project(Join(a, b), cols), c)
        -> Project(Join(Join(a, b), c), <the join's output columns>)

The Project above keeps the result's columns, their order and their names.
It is only done when that holds exactly: the selection reads plain
columns (no computed value, no rename; ``col(x).alias(x)`` is plain),
and no column it dropped shares a name with the other side of the outer
join (which would change the suffixes the join adds). Projection pruning
later narrows the joins to what is read above, as it does for a chain
written without the selection. Selections stacked by an earlier lift are
merged first, so every selection of a longer chain is lifted.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pandas.errors import MergeError
from pandas.lazy.expr import Expr
from pandas.lazy.ir import (
    Alias,
    FieldRef,
)
from pandas.lazy.optimize.base import PlanVisitor
from pandas.lazy.plan import (
    Join,
    Project,
)

if TYPE_CHECKING:
    from pandas.lazy.plan import LogicalPlan

_ROW_JOINS = ("inner", "left", "right", "outer")


def _selected_name(expr: Expr) -> str | None:
    """The column a selection entry reads unchanged: ``col(x)`` or
    ``col(x).alias(x)``; None for anything computed or renamed."""
    ir = expr._ir
    if isinstance(ir, Alias):
        if not isinstance(ir.arg, FieldRef) or ir.arg.name != ir.name:
            return None
        return ir.name
    if isinstance(ir, FieldRef) and ir.name != "*":
        return ir.name
    return None


def _selected_names(node: Project) -> tuple[str, ...] | None:
    names = tuple(_selected_name(e) for e in node.exprs)
    if any(n is None for n in names):
        return None
    return names  # type: ignore[return-value]


def _merged_selections(node: LogicalPlan) -> LogicalPlan:
    """``node`` with stacked plain selections made one: after a lift, the
    user's next selection sits over the Project the lift left, and the
    join under both is then found again (a chain of three or more joins
    with a selection after each)."""
    while (
        isinstance(node, Project)
        and isinstance(node.input, Project)
        and _selected_names(node) is not None
        and _selected_names(node.input) is not None
    ):
        node = Project(node.input.input, node.exprs)
    return node


def _plain_selection(node: LogicalPlan) -> tuple[str, ...] | None:
    """The columns a Project over a Join selects, when it only selects
    (plain column references, no rename); None otherwise."""
    if not isinstance(node, Project) or not isinstance(node.input, Join):
        return None
    return _selected_names(node)


class ProjectAboveJoin(PlanVisitor):
    """Move a plain selection between two joins above the outer one."""

    def visit_join(self, plan: Join) -> LogicalPlan:
        left = self.visit(plan.left)
        right = self.visit(plan.right)
        if plan.how in _ROW_JOINS:
            lifted = self._lifted(plan, left, right)
            if lifted is not None:
                return lifted
        if left is plan.left and right is plan.right:
            return plan
        return Join(
            left,
            right,
            on=plan.on,
            left_on=plan.left_on,
            right_on=plan.right_on,
            how=plan.how,
            suffix=plan.suffix,
        )

    def _lifted(
        self, plan: Join, left: LogicalPlan, right: LogicalPlan
    ) -> LogicalPlan | None:
        merged_left, merged_right = _merged_selections(left), _merged_selections(right)
        new_left, new_right = merged_left, merged_right
        for side in ("left", "right"):
            node = new_left if side == "left" else new_right
            other = new_right if side == "left" else new_left
            selected = _plain_selection(node)
            if selected is None:
                continue
            assert isinstance(node, Project)
            inner = node.input
            dropped = set(inner.resolve_schema().names) - set(selected)
            if dropped & set(other.resolve_schema().names):
                continue  # the join would suffix another set of names
            if side == "left":
                new_left = inner
            else:
                new_right = inner
        if new_left is merged_left and new_right is merged_right:
            return None

        wanted = Join(
            left,
            right,
            on=plan.on,
            left_on=plan.left_on,
            right_on=plan.right_on,
            how=plan.how,
            suffix=plan.suffix,
        ).resolve_schema()
        widened = Join(
            new_left,
            new_right,
            on=plan.on,
            left_on=plan.left_on,
            right_on=plan.right_on,
            how=plan.how,
            suffix=plan.suffix,
        )
        try:
            wide = widened.resolve_schema()
        except (MergeError, ValueError):
            return None
        names = wanted.names
        if any(
            name not in wide.fields or wide.fields[name] != wanted.fields[name]
            for name in names
        ):
            return None
        return Project(widened, tuple(Expr(FieldRef(name)) for name in names))
