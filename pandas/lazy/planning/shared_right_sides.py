"""
A group-by that several semi joins read, for the rows that these are asked about.

TPC-DS q23 counts how often each item was sold on a day, 14 million groups, to keep the
catalog and web sales of items that were sold often. Other joins leave a few thousand of
these sales, those of one month to the best customers::

    Join(semi, item)                        Join(semi, item)
      catalog sales, joined                   web sales, joined
      Aggregate(item, day)                    (the same)

The two semi joins are done after the other joins, and the group-by reads the items of
the sales that are left alone. (``SemiJoinSides`` does so where one semi join reads it.)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from pandas.lazy.expr import Expr
from pandas.lazy.expr_props import is_row_wise
from pandas.lazy.ir import (
    Alias,
    FieldRef,
)
from pandas.lazy.naming import renamed_column
from pandas.lazy.optimize.join_reorder import (
    SemiJoinsLater,
    drops_rows,
    rows_of_joins,
)
from pandas.lazy.optimize.key_sets import is_plain_int_key
from pandas.lazy.optimize.semijoin import (
    only_for_keys,
    reads_groups,
)
from pandas.lazy.plan import (
    Concat,
    Filter,
    Join,
    Project,
)
from pandas.lazy.planning.numbering import with_others
from pandas.lazy.walk import (
    each_node,
    reader_counts,
)

if TYPE_CHECKING:
    from pandas.lazy.plan import LogicalPlan


def sides_for_rows_left(plan: LogicalPlan) -> LogicalPlan:
    """``plan`` with the group-bys that only semi joins read, and several of them, cut
    to the keys that these joins have on their left sides, where these are few."""
    for side in _shared_sides(plan):
        later = _JoinedLater(side.joins).optimize(plan)
        # (another node now if a side before it was read there)
        for moved in _shared_sides(later):
            if moved.groups is side.groups:
                cut = moved.for_rows_left()
                if cut is not None:
                    plan = with_others(later, {id(moved.groups): cut})
                break
    return plan


@dataclass
class _Side:
    """``groups``, the right side of all ``joins`` by its column ``name``."""

    groups: LogicalPlan
    name: str
    joins: list[Join]

    def for_rows_left(self) -> LogicalPlan | None:
        """``groups`` for the keys on the left sides; None if it does not pay."""
        rows, keys = 0.0, []
        for join in self.joins:
            left, name = join.left, join.key_pairs()[0][0]
            found = rows_of_joins(left)
            if (
                found is None
                or not is_plain_int_key(left, name)
                or any(node is self.groups for node in each_node(left))
            ):
                return None
            rows += found
            keys.append(Project(left, (Expr(Alias(FieldRef(name), self.name)),)))
        types = {repr(part.resolve_schema()[self.name]) for part in keys}
        if len(types) > 1:
            return None
        both = Project(Concat(tuple(keys)), (Expr(FieldRef(self.name)),))
        return only_for_keys(self.groups, self.name, both, rows)


def _shared_sides(plan: LogicalPlan) -> list[_Side]:
    """The group-bys that several semi or anti joins read by one key, and nothing else
    does."""
    joins = [
        node
        for node in each_node(plan)
        if isinstance(node, Join) and node.how in ("semi", "anti")
    ]
    if len(joins) < 2:
        return []
    readers = reader_counts(plan)
    sides: dict[tuple[int, str], _Side] = {}
    for join in joins:
        pairs = join.key_pairs()
        if len(pairs) != 1:
            continue
        node, name = join.right, pairs[0][1]
        while readers[id(node)] == 1:
            if isinstance(node, Project):
                sources = dict(filter(None, map(renamed_column, node.exprs)))
                if name not in sources:
                    break
                name = sources[name]
            elif not isinstance(node, Filter) or not is_row_wise(node.predicate._ir):
                break
            node = node.input
        else:
            side = _Side(node, name, [])
            sides.setdefault((id(node), name), side).joins.append(join)
    return [
        side
        for side in sides.values()
        if len(side.joins) == readers[id(side.groups)] and reads_groups(side.groups)
    ]


class _JoinedLater(SemiJoinsLater):
    """Some semi joins after the inner joins that drop rows, however many they keep
    themselves: their right side is then made for the rows that are left."""

    def __init__(self, joins: list[Join]) -> None:
        self._joins = joins

    def may_move(self, semi: Join) -> bool:
        return any(join is semi for join in self._joins)

    def goes_first(self, inner: Join, semi: Join) -> bool:
        return drops_rows(semi.left, inner)
