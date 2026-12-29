"""
Where a group-by's keys go when the index is preserved.

With ``collect(preserve_index=True)`` an aggregate returns its group keys
as the index, as eager ``groupby(...).agg(...)`` does. A lazy plan still
has them as columns, though, and an operation above the aggregate may read
them by name: ``agg(...).sort("g")``, ``.filter(col("g") == ...)``.

So the keys are columns, and the plan gets a ``SetIndex``.
When the operations between it and the result only select, order or
compute rows and columns (filter, sort, top-k, limit, distinct, projection),
the keys become the result's index above the last one that reads them, so
the result is shaped as eager's: ``agg(...).sort("g")`` comes back indexed
by ``g``. This is decided from the plan as written, before the optimizer:
a pass may put a projection above an aggregate, or join after it.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

from pandas.lazy.expr import (
    Expr,
    col,
)
from pandas.lazy.naming import extract_output_name
from pandas.lazy.optimize.base import PlanVisitor
from pandas.lazy.optimize.utils import get_referenced_columns
from pandas.lazy.plan import (
    Aggregate,
    Distinct,
    Filter,
    Limit,
    LogicalPlan,
    Project,
    ResetIndex,
    SetIndex,
    Sort,
    TopK,
)

if TYPE_CHECKING:
    from collections.abc import Iterable


# Nodes through which the aggregate's rows reach the result with its keys
# still meaning the same rows (no join, concat, re-grouping or index change)
_SHAPE_KEEPING = (Distinct, Filter, Sort, TopK, Limit, Project)


def _names_read(node: LogicalPlan) -> set[str]:
    """Every column name ``node`` itself refers to (its expressions, and the
    names it is given, such as join or index keys); generous on purpose:
    a name too many only keeps a key a column a little longer."""
    names: set[str] = set()
    if isinstance(node, Distinct) and node.subset is None:
        names.update(node.resolve_schema().names)
    for field in dataclasses.fields(node):  # type: ignore[arg-type]
        value = getattr(node, field.name)
        items: Iterable[object] = (
            value if isinstance(value, (tuple, list)) else (value,)
        )
        for item in items:
            if isinstance(item, Expr):
                names |= get_referenced_columns(item)
            elif isinstance(item, str):
                names.add(item)
    return names


def _key_names(node: Aggregate) -> list[str]:
    return [extract_output_name(g) for g in node.group_by]


def _keys_as_index(plan: LogicalPlan) -> LogicalPlan:
    """``plan`` with an index: if its result has the rows of an aggregate, a
    ``SetIndex`` of its keys goes right above the last node that reads them
    (``agg.sort("g")`` becomes ``agg.sort("g").set_index("g")``;
    ``agg.sort("g").select("v")`` sets the index before the selection drops ``g``; a
    projection that reads the keys and drops them also passes them on, to the index)."""
    # the plain path from the result down to the first other node
    path: list[LogicalPlan] = [plan]
    while isinstance(path[-1], _SHAPE_KEEPING):
        path.append(path[-1].children()[0])
    bottom = path[-1]
    if not (isinstance(bottom, Aggregate) and bottom.group_by):
        return plan
    keys = tuple(_key_names(bottom))
    # the last node that reads the keys, up to one that drops any
    reader = len(path) - 1
    for i, node in reversed(list(enumerate(path[:-1]))):
        if set(keys) & _names_read(node):
            reader = i
        if not set(keys) <= set(node.resolve_schema().names):
            break
    target = path[reader]
    missing = [k for k in keys if k not in target.resolve_schema().names]
    if missing:
        assert isinstance(target, Project)
        # a projection that reads the keys and drops them (``g + "x"``
        # in place of ``g``): it hands them on too, to become the index,
        # as eager keeps its index through such a selection
        target = dataclasses.replace(
            target, exprs=target.exprs + tuple(col(k) for k in missing)
        )
    placed: LogicalPlan = SetIndex(input=target, keys=keys, drop=True)
    # rebuild the nodes above the reader on top of it
    for node in reversed(path[:reader]):
        placed = dataclasses.replace(node, input=placed)  # type: ignore[type-var]
    return placed


class _KeysReset(PlanVisitor):
    """The keys of an aggregate as columns by a ``reset_index`` above it."""

    def visit_reset_index(self, plan: ResetIndex) -> LogicalPlan:
        plan = self.over_visited(plan)
        if plan.drop:
            return plan
        return dataclasses.replace(plan, input=_keys_as_index(plan.input))


def with_group_keys_as_index(plan: LogicalPlan) -> LogicalPlan:
    """``plan``, as it was written, for a collect that preserves the index."""
    return _keys_as_index(_KeysReset().optimize(plan))
