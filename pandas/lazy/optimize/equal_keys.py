"""
Conditions on a join key, on the other side of the join too.

``a.join(b, on="year")`` with only one year in ``a`` reads only that year of ``b``: a
row with another one has no match. This is so for an inner join in both directions and
for the side that a left, right, semi or anti join does not keep (TPC-DS q78 joins the
sales of one year in the shops with those of all years elsewhere).
"""

from __future__ import annotations

import dataclasses
from datetime import datetime
import functools
from typing import TYPE_CHECKING

from pandas.lazy.expr import Expr
from pandas.lazy.expr_props import split_conjuncts
from pandas.lazy.ir import (
    Call,
    FieldRef,
    Literal,
)
from pandas.lazy.naming import renamed_column
from pandas.lazy.optimize.base import PlanVisitor
from pandas.lazy.optimize.cardinality import estimate_selectivity
from pandas.lazy.optimize.passes import (
    MOST_KEPT,
    PredicatePushdown,
    all_of,
)
from pandas.lazy.optimize.utils import (
    build_join_column_mapping,
    get_referenced_columns,
    substitute_columns,
)
from pandas.lazy.plan import (
    Aggregate,
    CSVSource,
    Distinct,
    Filter,
    Join,
    Limit,
    ParquetSource,
    Project,
    Sort,
    TopK,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )

    from pandas.lazy.ir import IRNode
    from pandas.lazy.plan import LogicalPlan

_FALSE_FOR_MISSING = frozenset(
    {"equal", "less", "less_equal", "greater", "greater_equal", "between", "isin"}
)

# join -> the sides whose keys are among those of the other side in each row that
# the join gives, or can be left out: (left, right)
_LIMITED = {
    "inner": (True, True),
    "left": (False, True),
    "right": (True, False),
    "semi": (True, True),
    "anti": (False, True),
}


class EqualKeys(PlanVisitor):
    """Repeat what is known of a join's keys on one side for the other side."""

    def optimize(self, plan: LogicalPlan) -> LogicalPlan:
        self._made: list[LogicalPlan] = []
        return super().optimize(plan)

    def visit_join(self, plan: Join) -> LogicalPlan:
        visited = super().visit_join(plan)
        if not isinstance(visited, Join) or visited.how not in _LIMITED:
            return visited
        limit_left, limit_right = _LIMITED[visited.how]
        pairs = _comparable_keys(visited)
        left, right = visited.left, visited.right
        if limit_right:
            right = self._limited(right, left, pairs)
        if limit_left:
            left = self._limited(left, right, {b: a for a, b in pairs.items()})
        if left is visited.left and right is visited.right:
            return visited
        return dataclasses.replace(visited, left=left, right=right)

    def _limited(
        self, plan: LogicalPlan, other: LogicalPlan, keys: dict[str, str]
    ) -> LogicalPlan:
        """``plan`` with the conditions on the keys of ``other``; ``keys``: the
        column of ``other`` -> that of ``plan`` that equals it."""
        known = {
            repr(part) for part in known_conditions(plan, {k: k for k in keys.values()})
        }
        new = {repr(p): p for p in known_conditions(other, keys)}
        parts = [part for text, part in new.items() if text not in known]
        if not parts:
            return plan
        condition = all_of(parts)
        if estimate_selectivity(condition._ir, plan.column_statistics) > MOST_KEPT:
            return plan
        limited = PredicatePushdown()._push_filter(plan, condition)
        # (held: the memo of ``visit`` goes by the id)
        self._made.append(limited)
        # the joins below it may have the same key
        return self.visit(limited)


def known_conditions(plan: LogicalPlan, columns: dict[str, str]) -> Iterator[IRNode]:
    """The conditions that compare a column of ``columns`` with constants and that hold
    in every row of ``plan``, with the names that ``columns`` gives."""
    for part, _ in _conditions(plan, columns):
        yield part


def share_of_repeated(join: Join) -> float:
    """The share of the rows of a side of ``join`` that pass the conditions on its keys
    that the other side has too: all their matches pass them."""
    pairs = _comparable_keys(join)
    left = {repr(part) for part in known_conditions(join.left, pairs)}
    share = 1.0
    for part, kept in _conditions(join.right, {b: b for b in pairs.values()}):
        if repr(part) in left:
            share *= kept()
    return share


def _conditions(
    plan: LogicalPlan, columns: dict[str, str]
) -> Iterator[tuple[IRNode, Callable[[], float]]]:
    """``known_conditions``, each with a function that estimates the share of the rows
    that it kept where it stands."""
    if not columns:
        return
    predicate = None
    if isinstance(plan, (Filter, ParquetSource, CSVSource)):
        predicate = plan.predicate
    if predicate is not None:
        whole: LogicalPlan
        if isinstance(plan, (ParquetSource, CSVSource)):
            whole = dataclasses.replace(plan, predicate=None)
        else:
            whole = plan.children()[0]
        for part in split_conjuncts(predicate._ir):
            if _compares_one_of(part, columns):
                share = functools.partial(
                    estimate_selectivity, part, whole.column_statistics
                )
                yield substitute_columns(part, columns), share
    if isinstance(plan, (Filter, Sort, TopK, Limit, Distinct)):
        yield from _conditions(plan.input, columns)
    elif isinstance(plan, (Project, Aggregate)):
        exprs = plan.exprs if isinstance(plan, Project) else plan.group_by
        sources = dict(filter(None, map(renamed_column, exprs)))
        yield from _conditions(
            plan.input,
            {sources[name]: to for name, to in columns.items() if name in sources},
        )
    elif isinstance(plan, Join) and plan.how != "outer":
        origin = build_join_column_mapping(plan)
        for side, names, kept in (
            (plan.left, origin.left_columns, plan.how != "right"),
            (plan.right, origin.right_columns, plan.how in ("inner", "right")),
        ):
            if kept:
                own = {names[name]: to for name, to in columns.items() if name in names}
                yield from _conditions(side, own)


def _compares_one_of(part: IRNode, columns: dict[str, str]) -> bool:
    """Whether ``part`` compares one of ``columns`` with constants, and is not true for
    a missing value (missing keys match each other)."""
    if not (isinstance(part, Call) and part.function in _FALSE_FOR_MISSING):
        return False
    read = get_referenced_columns(Expr(part))
    if len(read) != 1 or not read <= columns.keys():
        return False
    constants: list[object] = []
    for node in part.args:
        if isinstance(node, Literal):
            constants.append(node.value)
        elif not isinstance(node, FieldRef):
            return False
    for value in part.kwargs.values():
        if isinstance(value, (list, tuple)):
            constants.extend(value)
        elif not isinstance(value, str):
            return False
    return all(map(_is_plain_constant, constants))


def _is_plain_constant(value: object) -> bool:
    """Whether ``value`` compares alike with equal keys of two number types, or is a
    text or time (not missing)."""
    if isinstance(value, (int, float)):
        return abs(value) < 2**53
    return isinstance(value, (str, datetime)) and value == value


def _comparable_keys(join: Join) -> dict[str, str]:
    """The left keys of ``join`` -> the right ones, for those that a comparison takes
    alike."""
    left_on, right_on = join.on or join.left_on or (), join.on or join.right_on or ()
    left, right = join.left.resolve_schema(), join.right.resolve_schema()
    out = {}
    for a, b in zip(left_on, right_on, strict=True):
        one, other = left[a], right[b]
        numbers = one.category == other.category == "numeric"
        if (numbers or one == other) and not (one.categorical or other.categorical):
            out[a] = b
    return out if len(set(out.values())) == len(out) else {}
