"""
Joins that let a Parquet file be read in part, done before the others.

A file is often in the order of its days, so a join with the days of a month needs few
of its row groups (``engine/key_filters.py``). Where the file is joined to other rows
first, by keys that a chain of joins does not take, all of it is read (TPC-DS q17,
q25)::

    Join(on day)                          Join(on customer, item)
      Join(on customer, item)               returns
        returns                             Join(on day)
        catalog sales                         catalog sales
      days                                    days

The same for a semi or anti join of the file below the join to the days (q32: the sales
of the items that are asked for). The rows and their order stay the same.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from pandas.lazy.ir import (
    FieldRef,
    unaliased,
)
from pandas.lazy.naming import extract_output_name
from pandas.lazy.optimize.base import PlanVisitor
from pandas.lazy.optimize.join_reorder import growth_of_join
from pandas.lazy.plan import (
    Filter,
    Join,
    ParquetSource,
    Project,
)

if TYPE_CHECKING:
    from pandas.lazy.plan import LogicalPlan

# A shorter file is read as fast whole.
_FILE_MIN_ROWS = 1_000_000
# The most rows of the file that the join may keep, as a share. (The estimates for days
# are often several times too low: 0.09 for three of five years.)
_MOST_READ = 0.05


class SkippedPartsFirst(PlanVisitor):
    """Joins a file first where that leaves out row groups."""

    def visit_join(self, plan: Join) -> LogicalPlan:
        plan = self.over_visited(plan)
        below = plan.left
        if (
            isinstance(below, Join)
            and plan.how == below.how == "inner"
            and _has_float_key(below)
            and _is_read_in_part(below.right, plan)
            and all_different(below.left, below.right, plan.right)
        ):
            any_order = plan.any_order or below.any_order
            first = replace(plan, left=below.right, any_order=any_order)
            return replace(below, right=first, any_order=any_order)
        return _before_semi_join(plan) or plan


def _before_semi_join(plan: Join) -> LogicalPlan | None:
    """The join ``plan`` of a file that a semi or anti join has cut before, done below
    that one; None if this reads no less of the file."""
    if plan.how != "inner":
        return None
    selections: list[tuple[Project, dict[str, str]]] = []
    below = plan.left
    while isinstance(below, Project):
        names = _new_names(below)
        if names is None:
            return None
        selections.append((below, names))
        below = below.input
    if not (isinstance(below, Join) and below.how in ("semi", "anti")):
        return None
    table, pairs = below.left, below.key_pairs()
    keys = [key for key, _ in pairs]
    for selection, names in reversed(selections):
        if not all(key in names for key in keys):
            return None
        table = replace(selection, input=table)
        keys = [names[key] for key in keys]
    if not (_is_read_in_part(table, plan) and all_different(table, plan.right)):
        return None
    return replace(
        below,
        left=replace(plan, left=table),
        on=None,
        left_on=tuple(keys),
        right_on=tuple(key for _, key in pairs),
        any_order=plan.any_order or below.any_order,
    )


def _new_names(selection: Project) -> dict[str, str] | None:
    """The names that ``selection`` gives to columns; None if it computes any."""
    names = {}
    for expr in selection.exprs:
        node = unaliased(expr._ir)
        if not isinstance(node, FieldRef) or node.name == "*":
            return None
        names[node.name] = extract_output_name(expr)
    return names


def _has_float_key(join: Join) -> bool:
    """Whether a key is a float, as whole numbers with missing values are: a chain of
    joins that reads files does not take it."""
    left, right = join.left.resolve_schema(), join.right.resolve_schema()
    types = [
        dtype.numpy_dtype for a, b in join.key_pairs() for dtype in (left[a], right[b])
    ]
    return any(dtype is not None and dtype.kind == "f" for dtype in types)


def _is_read_in_part(table: LogicalPlan, join: Join) -> bool:
    """Whether ``join`` is by a column of the file ``table`` whose row groups have
    ranges of their own, and keeps few rows of it."""
    pairs = join.key_pairs()
    if len(pairs) != 1 or not rows_of_file_with_ranges(table, pairs[0][0]):
        return False
    growth = growth_of_join(table, join)
    return growth is not None and growth <= _MOST_READ


def rows_of_file_with_ranges(table: LogicalPlan, name: str) -> int:
    """The rows of the file ``table`` if it is long and its row groups have ranges of
    their own of the column ``name``, else 0."""
    file, column = table, name
    while isinstance(file, (Filter, Project)):
        if isinstance(file, Project):
            given = (e for e in file.exprs if extract_output_name(e) == column)
            node = next((unaliased(e._ir) for e in given), None)
            if not isinstance(node, FieldRef):
                return 0
            column = node.name
        file = file.input
    if not isinstance(file, ParquetSource):
        return 0
    stats = file.column_statistics(column)
    rows = 0 if stats is None or not stats.in_ranges else stats.row_count or 0
    return rows if rows >= _FILE_MIN_ROWS else 0


def all_different(*tables: LogicalPlan) -> bool:
    """Whether no two tables have a column of the same name (a join would rename it)."""
    names = [name for table in tables for name in table.resolve_schema().names]
    return len(set(names)) == len(names)
