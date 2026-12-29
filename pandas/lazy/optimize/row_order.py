"""
Which joins and other steps may give their rows in any order, since no result shows it.

The order of rows shows in the result, in what a limit or a distinct on some columns
keeps, and in functions such as ``first`` or ``shift``. It does not show below a sort
on all keys of a group-by, below an aggregate of the whole frame, or in the right side
of a semi or anti join. SQL promises no order at all (``Join.any_order``,
``Sort.any_ties``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pandas.lazy.expr_props import is_order_transparent
from pandas.lazy.naming import renamed_column
from pandas.lazy.optimize.unseen_sort import unique_on
from pandas.lazy.plan import (
    Aggregate,
    Distinct,
    Filter,
    Join,
    Project,
    Sort,
    TopK,
)
from pandas.lazy.walk import each_node

if TYPE_CHECKING:
    from collections.abc import Iterable

    from pandas.lazy.expr import Expr
    from pandas.lazy.plan import LogicalPlan


def joins_in_any_order(plan: LogicalPlan) -> set[int]:
    """The ids of the joins in ``plan`` whose order of rows is not seen."""
    joins = {id(node) for node in each_node(plan) if isinstance(node, Join)}
    return joins & nodes_in_any_order(plan)


def nodes_in_any_order(plan: LogicalPlan) -> set[int]:
    """The ids of all nodes in ``plan`` whose order of rows is not seen."""
    seen: dict[int, bool] = {}
    stack = [(plan, True)]
    while stack:
        node, shown = stack.pop()
        shown = shown and not (isinstance(node, Join) and node.any_order)
        # (a node with several readers is visited again if a later one sees more)
        if seen.get(id(node), False) or seen.get(id(node)) is shown:
            continue
        seen[id(node)] = shown
        stack.extend(_inputs(node, shown))
    return {node_id for node_id, shown in seen.items() if not shown}


def _inputs(node: LogicalPlan, shown: bool) -> list[tuple[LogicalPlan, bool]]:
    """The inputs of ``node``, each with whether the order of its rows is seen, if
    that of the rows of ``node`` is (``shown``)."""
    if isinstance(node, Project):
        return [(node.input, shown or not _any_order(node.exprs))]
    if isinstance(node, Filter):
        return [(node.input, shown or not _any_order([node.predicate]))]
    if isinstance(node, Aggregate):
        # (groups come in the order of their first rows)
        read = [*node.group_by, *node.agg_exprs]
        return [(node.input, (shown and bool(node.group_by)) or not _any_order(read))]
    if isinstance(node, (Sort, TopK)):
        if not _any_order(node.by):
            return [(node.input, True)]
        columns = [renamed_column(key) for key in node.by]
        keys = frozenset(column[1] for column in columns if column is not None)
        without_ties = unique_on(node.input, keys)
        ties_seen = (shown or isinstance(node, TopK)) and not node.any_ties
        return [(node.input, ties_seen and not without_ties)]
    if isinstance(node, Distinct) and node.subset is None:
        return [(node.input, shown)]
    if isinstance(node, Join):
        only_keys = node.how in ("semi", "anti")
        return [(node.left, shown), (node.right, shown and not only_keys)]
    return [(child, True) for child in node.children()]


def _any_order(exprs: Iterable[Expr]) -> bool:
    return all(is_order_transparent(expr._ir) for expr in exprs)
