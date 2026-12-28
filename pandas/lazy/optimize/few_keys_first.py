"""
Joins that leave few keys of a large Parquet file, done before the file is joined.

A file of sales is often in the order of its tickets. In TPC-DS q17 the returns decide
which tickets are read, and only a join of the returns to the catalog sales leaves few
of them. It moves to the right side of the join to the file, which then reads the row
groups of those tickets (``engine/key_filters.py``)::

    Join(on customer, item)            Join(on ticket)
      Join(on ticket)                    store sales
        store sales                      Join(on customer, item)
        returns                            returns
      catalog sales                        catalog sales

Only where no result shows the order of the rows.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from pandas.lazy.expr import Expr
from pandas.lazy.ir import FieldRef
from pandas.lazy.optimize.base import PlanVisitor
from pandas.lazy.optimize.join_reorder import (
    rows_of_joins,
    rows_of_table,
)
from pandas.lazy.optimize.row_order import joins_in_any_order
from pandas.lazy.optimize.skipped_parts import (
    all_different,
    rows_of_file_with_ranges,
)
from pandas.lazy.plan import (
    Join,
    ParquetSource,
    Project,
)
from pandas.lazy.walk import (
    each_node,
    reader_counts,
)

if TYPE_CHECKING:
    from pandas.lazy.plan import LogicalPlan

# The rows of the file for each row that these joins leave, at least. The estimate for
# joins by several keys is far too high (q17: 3,000 for 17), and too few row groups left
# out cost little: the joins are the same ones.
_ROWS_FOR_A_KEY = 2_000
# The joins must leave at most this share of the rows of their first table.
_MOST_KEPT = 0.1


class FewKeysFirst(PlanVisitor):
    """Joins the tables that leave few keys of a file before the file."""

    def optimize(self, plan: LogicalPlan) -> LogicalPlan:
        nodes = [*each_node(plan)]
        if not any(isinstance(node, ParquetSource) for node in nodes):
            return plan
        self._readers = reader_counts(plan)
        self._in_any_order = joins_in_any_order(plan)
        return super().optimize(plan)

    def visit_join(self, plan: Join) -> LogicalPlan:
        chain: list[Join] = []
        first: LogicalPlan = plan
        while (
            isinstance(first, Join)
            and first.how == "inner"
            and id(first) in self._in_any_order
            and (first is plan or self._readers[id(first)] == 1)
        ):
            chain.append(first)
            first = first.left
        if len(chain) < 2:
            return self.over_visited(plan)
        table = joined = self.visit(first)
        joins = [replace(j, right=self.visit(j.right)) for j in reversed(chain)]
        found = _few_keys_first(table, joins)
        if found is not None:
            names = plan.resolve_schema().names
            return Project(found, tuple(Expr(FieldRef(name)) for name in names))
        if joined is first and all(
            new.right is old.right
            for new, old in zip(joins, reversed(chain), strict=True)
        ):
            return plan
        for join in joins:
            joined = replace(join, left=joined)
        return joined


def _few_keys_first(table: LogicalPlan, joins: list[Join]) -> LogicalPlan | None:
    """``table`` joined by ``joins``, with those first that leave few of its keys to
    read; None if there are none, or ``table`` is no file that is read in part."""
    if not all_different(table, *(join.right for join in joins)):
        return None
    names = set(table.resolve_schema().names)
    for at, join in enumerate(joins):
        columns = [key for key, _ in join.key_pairs()]
        if not names.issuperset(columns):
            continue
        file_rows = max(
            (rows_of_file_with_ranges(table, key) for key in columns), default=0
        )
        moved = _joins_of(join.right, joins[at + 1 :]) if file_rows else []
        if not moved:
            continue
        keys = join.right
        for other in moved:
            keys = replace(other, left=keys, any_order=True)
        rows, before = rows_of_joins(keys), rows_of_table(join.right)
        if rows is None or rows > min(file_rows / _ROWS_FOR_A_KEY, before * _MOST_KEPT):
            continue
        # (first of all: a chain of joins that reads files takes no float keys)
        table = replace(join, left=table, right=keys, any_order=True)
        done = {id(join), *map(id, moved)}
        for other in joins:
            if id(other) not in done:
                table = replace(other, left=table, any_order=True)
        return table
    return None


def _joins_of(table: LogicalPlan, joins: list[Join]) -> list[Join]:
    """Those of ``joins`` that need no other columns than those of ``table`` and of the
    tables they join to it."""
    names = set(table.resolve_schema().names)
    found = []
    for join in joins:
        if all(key in names for key, _ in join.key_pairs()):
            found.append(join)
            names.update(join.right.resolve_schema().names)
    return found
