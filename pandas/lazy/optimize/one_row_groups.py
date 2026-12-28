"""
Group-bys whose groups are known to have one row each.

Sales are added up by customer number and year before the customers are joined (see
``early_groups``), and then again by the customers' ids, names and the year. If no two
customers have the same id, each row is a group of its own (TPC-DS q4, q11, q74)::

    Aggregate(sum(total), by id, name, year)        Project(total)
      Join(on number)                                 Join(on number)
        Aggregate(sum(price), by number, year)          Aggregate(sum(price), ...)
        customers                                       customers

The ids are looked at once for each Arrow column, which nobody can change.
"""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
)
import weakref

import pyarrow as pa
import pyarrow.compute as pc

from pandas.lazy.backends.arrow.text_hashes import text_hashes
from pandas.lazy.backends.numpy.distinct import distinct_count
from pandas.lazy.expr import (
    Expr,
    col,
    lit,
)
from pandas.lazy.ir import (
    Call,
    FieldRef,
    unaliased,
)
from pandas.lazy.naming import (
    extract_output_name,
    renamed_column,
)
from pandas.lazy.optimize.base import PlanVisitor
from pandas.lazy.optimize.early_groups import _of_types
from pandas.lazy.optimize.join_reorder import rows_of_table
from pandas.lazy.optimize.key_sets import never_missing
from pandas.lazy.optimize.projection_pruning import ProjectionPruning
from pandas.lazy.optimize.unseen_sort import unique_on
from pandas.lazy.optimize.utils import build_join_column_mapping
from pandas.lazy.plan import (
    Aggregate,
    DataFrameSource,
    Distinct,
    Filter,
    Join,
    Project,
)

if TYPE_CHECKING:
    from pandas.lazy.plan import LogicalPlan
    from pandas.lazy.types import LazyDtype

# Rows to group that make a look at the values of a key worth it
_GROUPED_MIN_ROWS = 100_000
# Joins below a group-by that are looked into
_MOST_JOINS = 6


class OneRowGroups(PlanVisitor):
    """A projection instead of a group-by that puts no rows together."""

    def optimize(self, plan: LogicalPlan) -> LogicalPlan:
        out = super().optimize(plan)
        # (keys that nothing above the group-by reads are not needed any more)
        return plan if out is plan else ProjectionPruning().optimize(out)

    def visit_aggregate(self, plan: Aggregate) -> LogicalPlan:
        plan = self.over_visited(plan)
        return _ungrouped(plan) or plan


def _ungrouped(plan: Aggregate) -> LogicalPlan | None:
    pairs = [renamed_column(key) for key in plan.group_by]
    keys = {pair[1] for pair in pairs if pair is not None}
    if not keys or None in pairs:
        return None
    joined = plan.input
    while isinstance(joined, Project):
        joined = joined.input
    # (straight above a join: its rows are numbered from zero, as groups are)
    if not isinstance(joined, Join) or joined.how not in ("inner", "left"):
        return None
    values = []
    for expr in plan.agg_exprs:
        value = _of_one_row(expr, plan.input)
        if value is None:
            return None
        values.append(value)
    rows = max(map(rows_of_table, (joined.left, joined.right)))
    if rows < _GROUPED_MIN_ROWS:
        return None
    # (rows with a missing key are in no group)
    if not all(never_missing(plan.input, name) for name in keys):
        return None
    if not _one_row_each(plan.input, keys, rows, _MOST_JOINS):
        return None
    out = Project(plan.input, (*plan.group_by, *values))
    return _of_types(out, plan.resolve_schema())


def _of_one_row(expr: Expr, below: LogicalPlan) -> Expr | None:
    """The value of the aggregate ``expr`` for a group of one row."""
    call = unaliased(expr._ir)
    if not isinstance(call, Call) or call.kwargs or len(call.args) != 1:
        return None
    (value,) = call.args
    if not isinstance(value, FieldRef):
        return None
    column, name = col(value.name), extract_output_name(expr)
    if call.function in ("min", "max"):
        return column.alias(name)
    if call.function != "sum" or not below.resolve_schema()[value.name].is_numeric():
        return None
    if not never_missing(below, value.name):
        # (the sum of no values)
        column = column.fill_null(lit(0))
    return column.alias(name)


def _one_row_each(plan: LogicalPlan, keys: set[str], rows: float, joins: int) -> bool:
    """Whether no two rows of ``plan`` have the same values in the columns ``keys``.
    Tables of more than ``rows`` rows are not looked at."""
    if isinstance(plan, Project):
        pairs = [renamed_column(expr) for expr in plan.exprs]
        below = {pair[1] for pair in pairs if pair is not None and pair[0] in keys}
        return bool(below) and _one_row_each(plan.input, below, rows, joins)
    if isinstance(plan, Filter):
        return _one_row_each(plan.input, keys, rows, joins)
    if isinstance(plan, (Aggregate, Distinct)):
        return unique_on(plan, frozenset(keys))
    if isinstance(plan, DataFrameSource):
        return len(plan.df) <= rows and any(_is_unique(plan, name) for name in keys)
    if not isinstance(plan, Join) or not joins:
        return False
    if plan.how in ("semi", "anti"):
        return _one_row_each(plan.left, keys, rows, joins - 1)
    if plan.how not in ("inner", "left"):
        return False
    origin = build_join_column_mapping(plan)
    left = {origin.left_columns[k] for k in keys if k in origin.left_columns}
    right = {origin.right_columns[k] for k in keys if k in origin.right_columns}
    ours, theirs = plan.left.resolve_schema(), plan.right.resolve_schema()
    pairs_on = plan.key_pairs()
    # the keys of one side that those of the other tell
    of_right = {b for a, b in pairs_on if _tells(ours[a], theirs[b])}
    of_left = {a for a, b in pairs_on if _tells(theirs[b], ours[a])}
    if left and _one_row_each(plan.left, left, rows, joins - 1):
        return _one_row_each(plan.right, right | of_right, rows, joins - 1)
    # (a row of the left side without a match has no key of the right one)
    if plan.how == "inner" and right:
        if _one_row_each(plan.right, right, rows, joins - 1):
            return _one_row_each(plan.left, left | of_left, rows, joins - 1)
    return False


def _tells(known: LazyDtype, other: LazyDtype) -> bool:
    """Whether a join key of the type ``known`` matches one value of the type ``other``.
    (Several large integers match the same float.)"""
    if known.category != other.category:
        return False
    if known.numpy_dtype is None or other.numpy_dtype is None:
        return known.to_pandas_dtype() == other.to_pandas_dtype()
    if known.numpy_dtype.kind == "f":
        return known.numpy_dtype == other.numpy_dtype
    return known.numpy_dtype.kind in "iu" and other.numpy_dtype.kind in "iuf"


# id of an Arrow column -> the column, and whether its values are all different
_UNIQUE: dict[int, tuple[weakref.ref[Any], bool]] = {}


def _is_unique(source: DataFrameSource, name: str) -> bool:
    """Whether an Arrow column is known to have no value twice. (One of NumPy can be
    written to between two queries.)"""
    values = getattr(source.df[name].array, "_pa_array", None)
    if values is None:
        return False
    key = id(values)
    known = _UNIQUE.get(key)
    if known is not None and known[0]() is values:
        return known[1]
    found = _has_no_repeats(source, name, values)
    if known is None:
        weakref.finalize(values, _UNIQUE.pop, key, None)
    _UNIQUE[key] = weakref.ref(values), found
    return found


def _has_no_repeats(source: DataFrameSource, name: str, values: Any) -> bool:
    kind = values.type
    if not (
        pa.types.is_string(kind)
        or pa.types.is_large_string(kind)
        or pa.types.is_integer(kind)
    ):
        return False
    stats = source.column_statistics(name)
    if stats is None or stats.ndv is None or stats.ndv < 0.9 * len(values):
        return False  # (seen from a sample)
    if pa.types.is_large_string(kind):
        return (
            values.null_count <= 1
            and distinct_count(text_hashes(values)) == len(values) - values.null_count
        )
    return len(pc.unique(values)) == len(values)
