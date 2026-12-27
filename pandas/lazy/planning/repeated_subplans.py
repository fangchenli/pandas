"""
Group-bys, distincts and semi joins that a query has several times: computed once.

A query in SQL often has the same subquery twice, and each copy has names of its own
for its columns (TPC-DS q65 sums the sales of each item and store for its averages, and
again to compare them with these). ``share_repeats`` finds such copies whatever their
columns are called: ``Numbering`` gives each set of rows and each column a number, and
two that must be equal the same one. The planner then runs the plan that all copies
read once (``PhysicalCachedSubplan``).

Aggregates of the same groups are also computed together if they are different ones:
TPC-DS q9 takes a count and two averages of the sales in each range of quantities.

Not inner joins: their rows would be held for all readers, which mostly takes longer
than to join them again in batches, right into the group-by above.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pandas.lazy.plan import (
    Aggregate,
    Distinct,
    Join,
)
from pandas.lazy.planning.numbering import (
    Numbering,
    with_others,
)
from pandas.lazy.walk import each_node

if TYPE_CHECKING:
    from pandas.lazy.plan import LogicalPlan


def share_repeats(plan: LogicalPlan, with_semi_joins: bool = True) -> LogicalPlan:
    """``plan`` with one node for all copies of a group-by or distinct, and of a semi
    or anti join if ``with_semi_joins``."""

    def may_be_shared(node: LogicalPlan) -> bool:
        if isinstance(node, Join):
            return with_semi_joins and node.how in ("semi", "anti")
        return isinstance(node, (Aggregate, Distinct))

    if sum(map(may_be_shared, each_node(plan))) < 2:
        return plan
    numbers = Numbering()
    done: set[int] = set()
    while True:
        copies: dict[int, list[LogicalPlan]] = {}
        for node in each_node(plan):
            if may_be_shared(node):
                copies.setdefault(numbers.rows(node), []).append(node)
        # (the largest first, which have the smaller ones in them: rows get their
        # number after those that they are made from)
        repeated = [n for n in copies if len(copies[n]) > 1 and n not in done]
        if not repeated:
            return plan
        done.add(largest := max(repeated))
        plan = with_others(plan, numbers.together(copies[largest]))
