"""
Where a group-by's keys go when the index is preserved.

With ``collect(preserve_index=True)`` an aggregate returns its group keys
as the index, as eager ``groupby(...).agg(...)`` does. A lazy plan still
has them as columns, though, and an operation above the aggregate may read
them by name: ``agg(...).sort("g")``, ``.filter(col("g") == ...)``,
``.set_index("g")``. Moved into the index, they were not there to read
(KeyError in both evaluators).

So an aggregate whose keys something above reads keeps them as columns.
When the operations between it and the result only select, order or
compute rows and columns (filter, sort, top-k, limit, projection), the keys
still in the result then become its index at the end, so the result is
shaped as eager's: ``agg(...).sort("g")`` comes back indexed by ``g``.
An aggregate whose keys nothing above reads moves them into the index at
once, as before (``agg(...).select("v")`` keeps ``g`` as its index).
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

from pandas.lazy.expr import Expr
from pandas.lazy.naming import extract_output_name
from pandas.lazy.optimize.utils import get_referenced_columns
from pandas.lazy.plan import (
    Aggregate,
    Filter,
    Limit,
    LogicalPlan,
    Project,
    SetIndex,
    Sort,
    TopK,
)

if TYPE_CHECKING:
    from collections.abc import Iterable


# Nodes through which the aggregate's rows reach the result with its keys
# still meaning the same rows (no join, concat, re-grouping or index change)
_SHAPE_KEEPING = (Filter, Sort, TopK, Limit, Project)


def _names_read(node: LogicalPlan) -> set[str]:
    """Every column name ``node`` itself refers to (its expressions, and the
    names it is given, such as join or index keys); generous on purpose:
    a name too many only keeps a key a column a little longer."""
    names: set[str] = set()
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


def group_keys_placed(plan: LogicalPlan) -> tuple[LogicalPlan, frozenset[int]]:
    """``plan`` for a collect that preserves the index, and the ids of its
    Aggregate nodes that keep their keys as columns (something above reads
    them). When such an aggregate is reached from the result through
    shape-keeping nodes, a ``SetIndex`` of its keys goes right above the
    last of those nodes that reads them (``agg.sort("g")`` becomes
    ``agg.sort("g").set_index("g")``; ``agg.sort("g").select("v")`` sets
    the index before the selection drops ``g``; a projection that reads
    the keys and drops them also passes them on, to the index)."""
    keep: set[int] = set()

    def visit(node: LogicalPlan, above: frozenset[str]) -> None:
        if isinstance(node, Aggregate) and node.group_by:
            if any(k in above for k in _key_names(node)):
                keep.add(id(node))
        here = above | _names_read(node)
        for child in node.children():
            visit(child, here)

    visit(plan, frozenset())

    # the plain path from the result down to the first other node
    path: list[LogicalPlan] = [plan]
    while isinstance(path[-1], _SHAPE_KEEPING):
        path.append(path[-1].children()[0])
    bottom = path[-1]
    if not (isinstance(bottom, Aggregate) and id(bottom) in keep):
        return plan, frozenset(keep)
    keys = tuple(_key_names(bottom))
    # the last reader of the keys above the aggregate
    reader = max(
        (i for i, node in enumerate(path[:-1]) if set(keys) & _names_read(node)),
        default=None,
    )
    if reader is None:  # pragma: no cover - keep implies a reader
        return plan, frozenset(keep)
    target = path[reader]
    missing = [k for k in keys if k not in target.resolve_schema().names]
    if missing:
        if not isinstance(target, Project):
            return plan, frozenset(keep)
        # a projection that reads the keys and drops them (``g + "x"``
        # in place of ``g``): it hands them on too, to become the index,
        # as eager keeps its index through such a selection
        from pandas.lazy.expr import col

        target = dataclasses.replace(
            target, exprs=target.exprs + tuple(col(k) for k in missing)
        )
    placed: LogicalPlan = SetIndex(input=target, keys=keys, drop=True)
    # rebuild the nodes above the reader on top of it
    for node in reversed(path[:reader]):
        placed = dataclasses.replace(node, input=placed)  # type: ignore[type-var]
    return placed, frozenset(keep)
