"""
Fewer rows for left joins.

``InnerForLeft``: a filter above a left join that no missing value passes drops the rows
without a match. The join is an inner one then, and the filter goes to its right side:
TPC-DS q49 asks for the sales that were returned for more than 10,000.

``LeftJoinsLater``: an inner, semi or anti join by a key of the left table is made
before the left join. TPC-DS q80 joins all sales with their returns and then keeps those
of one month: with the month first the left join has few rows on its left side, and
their keys are all that is read of the right one.
"""

from __future__ import annotations

import operator
from typing import TYPE_CHECKING

from pandas.lazy.expr import Expr
from pandas.lazy.expr_props import (
    is_row_wise,
    split_conjuncts,
)
from pandas.lazy.ir import (
    Alias,
    Call,
    Cast,
    FieldRef,
    Literal,
)
from pandas.lazy.naming import renamed_column
from pandas.lazy.optimize.base import PlanVisitor
from pandas.lazy.optimize.equal_keys import compares_one_of
from pandas.lazy.optimize.filter_pushdown import PredicatePushdown
from pandas.lazy.optimize.join_reorder import growth_of_join
from pandas.lazy.optimize.key_sets import never_missing
from pandas.lazy.optimize.project_lift import selected_names
from pandas.lazy.optimize.projection_pruning import columns_read
from pandas.lazy.optimize.row_order import joins_in_any_order
from pandas.lazy.optimize.unseen_sort import unique_on
from pandas.lazy.optimize.utils import build_join_column_mapping
from pandas.lazy.plan import (
    Filter,
    Join,
    Project,
    join_merged_keys,
    with_fields,
)
from pandas.lazy.walk import (
    each_node,
    reader_counts,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from pandas.lazy.ir import IRNode
    from pandas.lazy.plan import LogicalPlan

_COMPARISONS = {
    "equal": operator.eq,
    "less": operator.lt,
    "less_equal": operator.le,
    "greater": operator.gt,
    "greater_equal": operator.ge,
}


class InnerForLeft(PlanVisitor):
    """A left join whose rows without a match are all dropped above as an inner one."""

    def optimize(self, plan: LogicalPlan) -> LogicalPlan:
        self._plan = plan
        self._read: dict[int, set[str]] | None = None
        self._made: list[LogicalPlan] = []
        return super().optimize(plan)

    def visit_filter(self, plan: Filter) -> LogicalPlan:
        below = plan.input
        plan = self.over_visited(plan)
        join = plan.input
        if not isinstance(join, Join) or join.how != "left":
            return plan
        if not is_row_wise(plan.predicate._ir):  # (reads the rows it would lose)
            return plan
        filled = build_join_column_mapping(join).right_columns
        parts = split_conjuncts(plan.predicate._ir)
        if not any(fails_if_missing(part, filled) for part in parts):
            return plan
        inner = _as_inner(join, self._columns_read(below))
        if inner is None:
            return plan
        pushed = PredicatePushdown()._push_filter(inner, plan.predicate)
        # (held: the memo of ``visit`` goes by the id)
        self._made.append(pushed)
        return self.visit(pushed)

    def visit_join(self, plan: Join) -> LogicalPlan:
        """The left join is on the left of a join by one of its right columns."""
        below = plan.left
        plan = self.over_visited(plan)
        join = plan.left
        if not isinstance(join, Join) or join.how != "left":
            return plan
        if plan.how not in ("inner", "semi"):
            return plan
        filled = build_join_column_mapping(join).right_columns
        if not any(
            name in filled and never_missing(plan.right, other)
            for name, other in plan.key_pairs()
        ):
            return plan
        inner = _as_inner(join, self._columns_read(below))
        return plan if inner is None else with_fields(plan, left=inner)

    def _columns_read(self, node: LogicalPlan) -> set[str]:
        """The columns of a node that those above it read."""
        if self._read is None:
            self._read = columns_read(self._plan)
        # (all of a node that this pass has made)
        return self._read.get(id(node)) or set(node.resolve_schema().names)


def fails_if_missing(node: IRNode, columns: dict[str, str]) -> bool:
    """Whether a condition is not true where all of ``columns`` are missing."""
    if not isinstance(node, Call):
        return False
    if node.function == "and_":
        return any(fails_if_missing(arg, columns) for arg in node.args)
    if node.function == "or_":
        return all(fails_if_missing(arg, columns) for arg in node.args)
    if node.function == "is_not_null" or node.function in _COMPARISONS:
        if any(isinstance(arg, FieldRef) and arg.name in columns for arg in node.args):
            return True
        if node.function in _COMPARISONS and len(node.args) == 2:
            left, right = (_value_if_missing(arg, columns) for arg in node.args)
            if left is not None and right is not None:
                return not _COMPARISONS[node.function](left, right)
    return compares_one_of(node, columns)


def _value_if_missing(node: IRNode, columns: dict[str, str]) -> float | None:
    """The number that ``node`` is where all of ``columns`` are missing, as
    ``coalesce(amount, 0)``; None if that is not known."""
    if isinstance(node, Call) and node.function in ("coalesce", "fill_null"):
        first, *rest = node.args
        if not node.kwargs and isinstance(first, FieldRef) and first.name in columns:
            return _value_if_missing(rest[0], columns) if len(rest) == 1 else None
    if isinstance(node, Literal) and type(node.value) in (int, float):
        return node.value if node.value == node.value else None
    return None


def _as_inner(join: Join, read: set[str]) -> LogicalPlan | None:
    """A left join as an inner one that gives the columns ``read`` the same types (whole
    numbers are floats after a left join, bools may be missing); None if that takes
    more than a cast."""
    inner = with_fields(join, how="inner")
    wanted, given = join.resolve_schema(), inner.resolve_schema()
    casts: dict[str, str] = {}
    for name in read:
        if wanted[name].is_boolean() and given[name].is_boolean():
            # (NumPy's type has no missing values, so the left join has another one)
            if given[name].to_pandas_dtype() != wanted[name].to_pandas_dtype():
                casts[name] = "boolean"
        elif given[name].as_nullable() != wanted[name].as_nullable():
            if wanted[name].numpy_dtype != "float64":
                return None
            casts[name] = "float64"
    if not casts:
        return inner
    exprs = []
    for name in given.names:
        node: IRNode = FieldRef(name)
        if name in casts:
            node = Alias(Cast(node, casts[name]), name)
        exprs.append(Expr(node))
    return Project(inner, tuple(exprs))


class LeftJoinsLater(PlanVisitor):
    """An inner, semi or anti join by columns of the left table before the left join."""

    def optimize(self, plan: LogicalPlan) -> LogicalPlan:
        joins = [node for node in each_node(plan) if isinstance(node, Join)]
        if len(joins) < 2 or not any(join.how == "left" for join in joins):
            return plan
        self._readers = reader_counts(plan)
        self._in_any_order = joins_in_any_order(plan)
        return super().optimize(plan)

    def visit_join(self, plan: Join) -> LogicalPlan:
        visited = self.over_visited(plan)
        if visited.how not in ("inner", "semi", "anti"):
            return visited
        node = plan.left
        while isinstance(node, Project) and self._readers[id(node)] == 1:
            node = node.input
        if self._readers[id(node)] > 1:
            # (the left join is made once for all who read it)
            return visited
        any_order = visited.how != "inner" or id(plan) in self._in_any_order
        if not any_order:
            # the matches of a row in one table, then those in the other
            keys = frozenset(name for _, name in visited.key_pairs())
            any_order = unique_on(visited.right, keys)
        return (_before_left_join(visited) if any_order else None) or visited


def under_projection(
    plan: Join, changed: Callable[[Join], LogicalPlan | None]
) -> LogicalPlan | None:
    """``plan`` with its join, as ``changed`` gives it, under the columns that are
    computed or renamed on its left side; None if its keys are computed."""
    left, how = plan.left, plan.how
    if not isinstance(left, Project) or not plan.left_on or join_merged_keys(plan):
        return None
    if not all(is_row_wise(expr._ir) for expr in left.exprs):
        return None
    columns = [renamed_column(expr) for expr in left.exprs]
    sources = dict(column for column in columns if column is not None)
    if any(name not in sources for name in plan.left_on):
        return None
    added = [] if how in ("semi", "anti") else plan.right.resolve_schema().names
    below = {*left.input.resolve_schema().names, *left.resolve_schema().names}
    if below & set(added):
        return None
    keys = tuple(sources[name] for name in plan.left_on)
    joined = changed(with_fields(plan, left=left.input, left_on=keys))
    if joined is None:
        return None
    out = Project(joined, (*left.exprs, *(Expr(FieldRef(name)) for name in added)))
    return out if out.resolve_schema().fields == plan.resolve_schema().fields else None


def _before_left_join(plan: Join) -> LogicalPlan | None:
    """``plan`` with its join below the left joins on its left side, if its keys are
    columns of their left tables and it does not add rows."""
    left = plan.left
    selected = None
    if isinstance(left, Project):
        selected = selected_names(left)
        if selected is None or isinstance(left.input, Project):
            return under_projection(plan, _before_left_join)
        left = left.input
    if not isinstance(left, Join) or left.how != "left":
        return None
    origin = build_join_column_mapping(left)
    if any(origin.left_columns.get(name) != name for name, _ in plan.key_pairs()):
        return None
    if not plan.key_pairs() or _adds_rows(plan):
        return None
    # the same names must be the same columns in both orders
    first = with_fields(plan, left=left.left)
    if _overlap(left) or _overlap(first):
        return None
    later = with_fields(left, left=_before_left_join(first) or first)
    if _overlap(later):
        return None
    if selected is not None:
        dropped = set(left.resolve_schema().names) - set(selected)
        if dropped & set(plan.right.resolve_schema().names):
            return None
    wanted, given = plan.resolve_schema(), later.resolve_schema()
    names = wanted.names
    if any(wanted[name] != given[name] for name in names):
        return None
    if given.names == names:
        return later
    return Project(later, tuple(Expr(FieldRef(name)) for name in names))


def _adds_rows(join: Join) -> bool:
    """Whether ``join`` is expected to give more rows than its left side has."""
    if join.how != "inner":
        return False
    growth = growth_of_join(join.left, join)
    return growth is None or growth > 1


def _overlap(join: Join) -> bool:
    """Whether columns of both sides have the same name, but for merged keys."""
    if join.how in ("semi", "anti"):
        return False
    left, right = join.left.resolve_schema().names, join.right.resolve_schema().names
    return bool(set(left) & set(right) - set(join_merged_keys(join)))
