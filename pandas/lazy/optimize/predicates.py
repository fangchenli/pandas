"""Conditions: put together, compared, and those that keep nothing."""

from __future__ import annotations

import functools

from pandas.lazy.expr import Expr
from pandas.lazy.expr_props import (
    split_conjuncts,
    split_operands,
)
from pandas.lazy.ir import (
    Call,
    IRNode,
    Literal,
)
from pandas.lazy.plan import (
    Concat,
    Filter,
    LogicalPlan,
    Project,
    Sort,
)

# A condition that keeps more of the rows than this is not worth a move.
MOST_KEPT = 0.9


def and_predicates(first: Expr | None, second: Expr) -> Expr:
    """``first AND second``, without the conditions of ``second`` that ``first`` has
    or implies."""
    if first is None:
        return second
    known = {repr(part) for part in split_conjuncts(first._ir)}
    new = [part for part in split_conjuncts(second._ir) if repr(part) not in known]
    if not new or _implies(first._ir, second._ir):
        return first
    return all_of([first._ir, *new])


def _implies(known: IRNode, test: IRNode) -> bool:
    """Whether ``test``, an OR, holds wherever ``known`` does: one of the conditions
    of ``known`` is an OR of which each part has all that a part of ``test`` asks for.
    (What an OR above several joins implies for a table is found once at each join.)
    """
    wanted = _parts_of_or(test)
    if len(wanted) < 2:
        return False
    for condition in split_conjuncts(known):
        parts = _parts_of_or(condition)
        if len(parts) > 1 and all(any(w <= p for w in wanted) for p in parts):
            return True
    return False


def _parts_of_or(node: IRNode) -> list[set[str]]:
    """The parts of an OR, each as the set of its conditions (as text)."""
    parts = split_operands(node, "or_")
    if len(parts) < 2:
        return []
    return [{repr(condition) for condition in split_conjuncts(p)} for p in parts]


def all_of(parts: list[IRNode]) -> Expr:
    """The conjunction of ``parts``."""
    return Expr(functools.reduce(lambda x, y: Call("and_", (x, y)), parts))


def is_never_true(predicate: Expr) -> bool:
    """Whether ``predicate`` was found to keep no row."""
    return isinstance(predicate._ir, Literal) and predicate._ir.value is False


def keeps_nothing(plan: LogicalPlan) -> bool:
    """Whether a filter that is never true leaves ``plan`` without rows."""
    while isinstance(plan, (Project, Sort, Filter)):
        if isinstance(plan, Filter) and is_never_true(plan.predicate):
            return True
        plan = plan.input
    return isinstance(plan, Concat) and all(keeps_nothing(x) for x in plan.inputs)
