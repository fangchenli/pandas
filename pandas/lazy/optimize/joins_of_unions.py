"""
A join that drops most rows of a union, in each of its inputs.

The sales and returns of a store, put together and then joined to the two weeks that a
query asks for, are millions of rows of which one in a hundred is kept::

    Join(days)                         Concat
      Concat                             Join(sales, days)
        sales                            Join(returns, days)
        returns

The rows come in the same order (TPC-DS q2, q5, q71, q76). The small table is read once,
by the joins of all inputs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from pandas.lazy.ir import (
    Cast,
    FieldRef,
    unaliased,
)
from pandas.lazy.optimize.base import PlanVisitor
from pandas.lazy.optimize.left_joins import (
    LeftJoinsLater,
    under_projection,
)
from pandas.lazy.optimize.semijoin import (
    _is_selection,
    _kept_fraction,
    _key_sources,
)
from pandas.lazy.optimize.utils import extract_output_name
from pandas.lazy.plan import (
    Aggregate,
    Concat,
    DataFrameSource,
    Join,
    LogicalPlan,
    ParquetSource,
    Project,
    with_fields,
)
from pandas.lazy.walk import (
    each_node,
    reader_counts,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    from pandas.lazy.types import LazyDtype

# Rows of a union that make it worth a join for each input
_UNION_MIN_ROWS = 100_000
# The most rows of the other table that are kept, as a share of them all, and as a
# share of the rows of the union
_MAX_KEPT = 0.3
_MAX_SHARE = 0.1
# Floats hold each whole number up to this one
_EXACT = 1 << 53


class JoinsOfUnions(PlanVisitor):
    """A selective join below a union."""

    def optimize(self, plan: LogicalPlan) -> LogicalPlan:
        if not any(isinstance(node, Concat) for node in each_node(plan)):
            return plan
        self._readers = reader_counts(plan)
        # (the rows of a union keep the row labels of its inputs)
        self._labels_seen = {id(node) for node in each_node(plan, _with_row_labels)}
        found = super().optimize(plan)
        if found is plan:
            return plan
        # (an input may be a left join, as the returns of TPC-DS q5 with their sales)
        return LeftJoinsLater().optimize(found)

    def visit_join(self, plan: Join) -> LogicalPlan:
        apart = id(plan) not in self._labels_seen and self._reads_a_union_alone(plan)
        plan = self.over_visited(plan)
        return (_in_each_input(plan) if apart else None) or plan

    def _reads_a_union_alone(self, plan: Join) -> bool:
        node = plan.left
        while self._readers[id(node)] == 1:
            if isinstance(node, Concat):
                return True
            if isinstance(node, Join) or _is_selection(node):
                node = node.children()[0]
            else:
                break
        return False


def _with_row_labels(plan: LogicalPlan) -> Iterable[LogicalPlan]:
    """The inputs of a node whose row labels it may hand on."""
    return () if isinstance(plan, (Aggregate, Join)) else plan.children()


def _in_each_input(plan: Join) -> LogicalPlan | None:
    """The union of the joins of each input; None if ``plan`` joins no union, or the
    other table does not drop most of the rows."""
    if plan.how not in ("inner", "semi"):
        return None
    selections = []
    union = plan.left
    while _is_selection(union):
        selections.append(union)
        union = union.input  # type: ignore[attr-defined]
    if not isinstance(union, Concat):
        return None
    rows, others = _rows_read(union), plan.right.estimate_row_count()
    if (
        rows is None
        or others is None
        or rows < _UNION_MIN_ROWS
        or others > rows * _MAX_SHARE
        or _kept_fraction(plan.right) > _MAX_KEPT
    ):
        return None
    schema = plan.left.resolve_schema()
    joins: list[LogicalPlan] = []
    for part in union.inputs:
        for selection in reversed(selections):
            part = with_fields(selection, input=part)
        types = part.resolve_schema()
        for key, other in plan.key_pairs():
            if types[key] != schema[key] and not (
                _is_whole_number(types[key])
                and _is_float(schema[key])
                and _exact_as_floats(plan.right, other)
            ):
                return None
        joins.append(_early(with_fields(plan, left=part)))
    joined = Concat(tuple(joins))
    fields = plan.resolve_schema().fields
    return joined if joined.resolve_schema().fields == fields else None


def _rows_read(union: Concat) -> int | None:
    """The rows of ``union`` without the joins that this pass has put into each input: a
    file is read once, at the keys of them all (TPC-DS q54, the items and the days)."""
    total = 0
    for part in union.inputs:
        while isinstance(part, Project) or (
            isinstance(part, Join) and part.how in ("inner", "semi")
        ):
            part = part.children()[0]
        rows = part.estimate_row_count()
        if rows is None:
            return None
        total += rows
    return total


def _early(join: Join) -> LogicalPlan:
    """The join before the columns that are computed for the union, such as zeros for
    those that only another input has: they are made for the rows that are kept."""
    return under_projection(join, _early) or join


def _is_whole_number(dtype: LazyDtype) -> bool:
    kind = dtype.numpy_dtype
    return dtype.arrow_type is None and kind is not None and np.dtype(kind).kind in "iu"


def _is_float(dtype: LazyDtype) -> bool:
    return dtype.arrow_type is None and dtype.numpy_dtype == np.dtype(np.float64)


def _exact_as_floats(plan: LogicalPlan, name: str) -> bool:
    """Whether column ``name`` holds whole numbers that floats tell apart: they match
    the same rows of an input of whole numbers as of the union, which has floats."""
    found: list[tuple[LogicalPlan, str]] = []
    _key_sources(plan, name, found)
    table, column = found[-1]
    if isinstance(table, Project):
        # (whole numbers made floats to be joined to those of the union)
        given = {extract_output_name(expr): unaliased(expr._ir) for expr in table.exprs}
        node = given[column]
        return (
            isinstance(node, Cast)
            and node.target_dtype == "float64"
            and isinstance(node.arg, FieldRef)
            and _exact_as_floats(table.input, node.arg.name)
        )
    if isinstance(table, ParquetSource):
        stats = table.column_statistics(column)
        if stats is None or not _is_whole_number(table.resolve_schema()[column]):
            return False
        low, high = stats.min_val, stats.max_val
        return low is not None and high is not None and -_EXACT < low and high < _EXACT
    if not isinstance(table, DataFrameSource):
        return False
    values = table.df[column].to_numpy()
    if values.dtype.kind not in "iu":
        return False
    return not len(values) or bool(-_EXACT < values.min() and values.max() < _EXACT)
