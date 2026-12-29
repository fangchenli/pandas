"""
Group-bys and distincts of which only the first groups or rows are wanted.

``group_by("user", "phrase").agg(...).head(10)`` gives the ten groups that appear first.
The first rows of the table tell which these are, so all rows of other users are left
out before anything is grouped (ClickBench q18). A distinct needs only the first rows,
where these have enough different ones. For each query anew, just before it
runs: the plan holds values of the table then, which may change.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from pandas.lazy.backends.types import is_text_type
from pandas.lazy.expr import (
    Expr,
    col,
)
from pandas.lazy.expr_props import is_row_wise
from pandas.lazy.ir import FieldRef
from pandas.lazy.naming import renamed_column
from pandas.lazy.optimize import Optimizer
from pandas.lazy.optimize.base import PlanVisitor
from pandas.lazy.optimize.projection_pruning import ProjectionPruning
from pandas.lazy.optimize.utils import get_referenced_columns
from pandas.lazy.plan import (
    Aggregate,
    DataFrameSource,
    Distinct,
    Filter,
    Limit,
    LogicalPlan,
    ParquetSource,
    Project,
    with_fields,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    from pandas import DataFrame
    from pandas.lazy.types import LazyDtype

# Smaller tables are grouped as fast.
_MIN_ROWS = 1 << 20
_SAMPLE_ROWS = 1 << 16
_MOST_GROUPS = 1000
# The key that is tested must keep at most this share of the sample's rows, and have at
# most so many values
_MOST_KEPT = 0.25
_MOST_VALUES = 64


class FirstGroups(PlanVisitor):
    """Leaves out rows that are in none of the first groups that a limit keeps."""

    def visit_limit(self, plan: Limit) -> LogicalPlan:
        below = self.visit(plan.input)
        if isinstance(below, Aggregate) and plan.offset >= 0:
            found = _of_first_groups(below, plan.n + plan.offset)
            below = below if found is None else found
        elif isinstance(below, Distinct) and plan.offset >= 0:
            found_rows = _of_first_rows(below, plan.n + plan.offset)
            below = below if found_rows is None else found_rows
        return with_fields(plan, input=below)


def _of_first_groups(plan: Aggregate, k: int) -> Aggregate | None:
    """``plan`` over the rows with a key of the first ``k`` groups. Rows of others may
    stay: those groups come after them. None where that would not pay, or the first
    rows do not tell."""
    if not plan.group_by or not 0 < k <= _MOST_GROUPS:
        return None
    steps, source = _rows_below(plan.input)
    if source is None:
        return None
    schema = plan.input.resolve_schema()
    names = [e._ir.name for e in plan.group_by if isinstance(e._ir, FieldRef)]
    if len(names) < len(plan.group_by) or any(
        _may_be_nan(schema[name]) for name in names
    ):
        return None
    keys = {name: _in_source(name, steps) for name in names}
    tested = [name for name in names if keys[name] and _is_tested(schema[name])]
    if not tested:
        return None
    sample = _first_rows(steps, source, names)
    groups = sample.dropna().drop_duplicates().head(k)
    if len(groups) < k:
        return None
    best: tuple[float, str, list[object]] | None = None
    for name in tested:
        values = groups[name].unique().tolist()
        if len(values) <= _MOST_VALUES:
            kept = float(sample[name].isin(values).mean())
            if kept <= _MOST_KEPT and (best is None or kept < best[0]):
                best = kept, name, values
    if best is None:
        return None
    _, name, values = best
    column = keys[name]
    assert column is not None
    return replace(
        plan, input=_over(steps, _with_test(source, col(column).isin(values)))
    )


def _of_first_rows(plan: Distinct, k: int) -> Distinct | None:
    """``plan`` over the first rows of its table; None if they do not have ``k``
    different ones."""
    if not 0 < k <= _MOST_GROUPS:
        return None
    steps, source = _rows_below(plan.input)
    if source is None:
        return None
    first = replace(plan, input=_over(steps, _limited(source)))
    return first if len(_run(Limit(first, k, 0))) == k else None


def _rows_below(
    plan: LogicalPlan,
) -> tuple[list[Project | Filter], DataFrameSource | ParquetSource | None]:
    """The steps from ``plan`` down to a large table, if they take each row alone."""
    steps: list[Project | Filter] = []
    while isinstance(plan, (Project, Filter)):
        exprs = plan.exprs if isinstance(plan, Project) else (plan.predicate,)
        if not all(is_row_wise(e._ir) for e in exprs):
            return steps, None
        steps.append(plan)
        plan = plan.input
    if isinstance(plan, DataFrameSource):
        return steps, plan if len(plan.df) >= _MIN_ROWS else None
    if (
        isinstance(plan, ParquetSource)
        and plan.limit is None
        and plan.pieces is None
        and (replace(plan, predicate=None).estimate_row_count() or 0) >= _MIN_ROWS
    ):
        return steps, plan
    return steps, None


def _in_source(name: str, steps: list[Project | Filter]) -> str | None:
    """The column of the source that ``name`` is above ``steps``; None if computed."""
    for step in steps:
        if isinstance(step, Project):
            renamed = dict(filter(None, map(renamed_column, step.exprs)))
            if name not in renamed:
                return None
            name = renamed[name]
    return name


def _may_be_nan(dtype: LazyDtype) -> bool:
    """Whether a value may be missing for a group-by though it is not for ``dropna``, or
    be equal to one that looks different (0.0 and -0.0)."""
    return not (_is_tested(dtype) or dtype.category == "datetime")


def _is_tested(dtype: LazyDtype) -> bool:
    if dtype.arrow_type is not None:
        import pyarrow as pa

        return pa.types.is_integer(dtype.arrow_type) or is_text_type(dtype.arrow_type)
    return (
        dtype.pandas_dtype is None
        and not dtype.nullable
        and dtype.numpy_dtype is not None
        and dtype.numpy_dtype.kind in "iu"
    )


def _over(steps: list[Project | Filter], plan: LogicalPlan) -> LogicalPlan:
    for step in reversed(steps):
        plan = with_fields(step, input=plan)
    return plan


def _with_test(source: DataFrameSource | ParquetSource, test: Expr) -> LogicalPlan:
    if isinstance(source, DataFrameSource):
        return Filter(source, test)
    # (first: it keeps few rows)
    predicate = test if source.predicate is None else test & source.predicate
    return with_fields(source, predicate=predicate)


def _limited(source: DataFrameSource | ParquetSource) -> LogicalPlan:
    """The first rows of ``source``, of which its filter keeps some."""
    if isinstance(source, DataFrameSource):
        return Limit(source, _SAMPLE_ROWS, 0)
    names = source.resolve_schema().names
    if source.predicate is not None:
        tested = get_referenced_columns(source.predicate)
        names = [*names, *sorted(tested - set(names))]
    read = with_fields(source, predicate=None, columns=tuple(names), limit=_SAMPLE_ROWS)
    rows: LogicalPlan = Limit(read, _SAMPLE_ROWS, 0)
    if source.predicate is not None:
        rows = Filter(rows, source.predicate)
    return _columns(rows, source.resolve_schema().names)


def _columns(plan: LogicalPlan, names: Iterable[str]) -> Project:
    return Project(plan, tuple(map(col, names)))


def _first_rows(
    steps: list[Project | Filter],
    source: DataFrameSource | ParquetSource,
    names: list[str],
) -> DataFrame:
    """The columns ``names`` above ``steps`` of the first rows of ``source``."""
    return _run(_columns(_over(steps, _limited(source)), names))


def _run(plan: LogicalPlan) -> DataFrame:
    from pandas.lazy.planning.planner import PhysicalPlanner
    from pandas.lazy.planning.run import execute_physical_plan

    plan = Optimizer([ProjectionPruning()]).optimize(plan)
    return execute_physical_plan(PhysicalPlanner().plan(plan))
