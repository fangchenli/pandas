"""
Aggregates of a whole union from those of its inputs.

``avg(price)`` over the sales of three channels puts their rows together to read them
once. Each input can be added up by itself, inside its joins if it has some, and one
row of it is left for the union::

    Aggregate(mean(price))             Project(total / rows)
      Concat                             Aggregate(sum(total), sum(rows))
        Join(store_sales, dates)           Concat
        Join(web_sales, dates)               Aggregate(sum(price), count(price))
                                               Join(store_sales, dates)
                                             Aggregate(sum(price), count(price))
                                               Join(web_sales, dates)

Sums of floats are added in another order, as they are by several threads (TPC-DS q14).
Aggregates with keys are left to ``EarlyGroups``, which knows if the groups are few.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from pandas.lazy.expr import (
    Expr,
    col,
    lit,
    when,
)
from pandas.lazy.expr_props import is_row_wise
from pandas.lazy.ir import (
    Call,
    FieldRef,
    IRNode,
    Literal,
)
from pandas.lazy.naming import (
    extract_output_name,
    fresh_name,
)
from pandas.lazy.optimize.base import PlanVisitor
from pandas.lazy.optimize.early_groups import (
    _computed_below,
    _is_number,
    _of_types,
    _value,
)
from pandas.lazy.optimize.join_reorder import (
    _readers,
    rows_of_joins,
)
from pandas.lazy.plan import (
    Aggregate,
    Concat,
    Project,
)
from pandas.lazy.type_inference import infer_expr_dtype

if TYPE_CHECKING:
    from collections import Counter
    from collections.abc import (
        Iterator,
        Mapping,
    )

    from pandas.lazy.plan import LogicalPlan
    from pandas.lazy.types import LazyDtype

# Rows of a union that make an aggregate for each input worth it
_UNION_MIN_ROWS = 100_000


class TotalsOfUnions(PlanVisitor):
    """An aggregate without keys for each input of a union."""

    def optimize(self, plan: LogicalPlan) -> LogicalPlan:
        self._readers: Counter[int] | None = None
        self._root = plan
        return super().optimize(plan)

    def visit_aggregate(self, plan: Aggregate) -> LogicalPlan:
        apart = not plan.group_by and self._reads_a_union_alone(plan)
        visited = super().visit_aggregate(plan)
        if not apart or not isinstance(visited, Aggregate):
            return visited
        return _by_input(visited) or visited

    def _reads_a_union_alone(self, plan: Aggregate) -> bool:
        """Whether a union is below ``plan`` that nothing else reads: its rows are not
        put together for another reader anyway."""
        path = [*_down_to_union(plan.input)]
        if not isinstance(path[-1], Concat):
            return False
        if self._readers is None:
            self._readers = _readers(self._root)
        for node in path:
            if isinstance(node, Concat):
                for part in node.inputs:
                    below = [*_down_to_union(part)]
                    path += below if isinstance(below[-1], Concat) else []
        return all(self._readers[id(node)] == 1 for node in path)


def _down_to_union(plan: LogicalPlan) -> Iterator[LogicalPlan]:
    """``plan`` and the nodes below it to the first one that is no projection."""
    yield plan
    while isinstance(plan, Project):
        plan = plan.input
        yield plan


def _inputs(union: Concat) -> Iterator[LogicalPlan]:
    """The inputs of a union, and of unions that are inputs of it."""
    for part in union.inputs:
        *projects, last = _down_to_union(part)
        if not isinstance(last, Concat):
            yield part
            continue
        for below in _inputs(last):
            for project in reversed(projects):
                below = Project(below, project.exprs)  # type: ignore[attr-defined]
            yield below


def _by_input(plan: Aggregate) -> LogicalPlan | None:
    """``plan``, an aggregate of a union, from aggregates of its inputs; None if there
    are few rows, or one does not follow from those."""
    computed = _computed_below(plan.input)
    if computed is None or not isinstance(computed[0], Concat):
        return None
    union, columns = computed
    assert isinstance(union, Concat)
    inputs = tuple(_inputs(union))
    rows = [rows_of_joins(part) or part.estimate_row_count() for part in inputs]
    if len(rows) < 2 or sum(n or 0 for n in rows) < _UNION_MIN_ROWS:
        return None
    parts = _Parts(set(plan.resolve_schema().names) | set(union.resolve_schema().names))
    schema = union.resolve_schema()
    wanted = []
    for expr in plan.agg_exprs:
        call = _value(expr._ir)
        if (
            not isinstance(call, Call)
            or call.kwargs
            or len(call.args) != 1
            or not isinstance(call.args[0], FieldRef)
        ):
            return None
        name = call.args[0].name
        value = FieldRef(name) if columns is None else columns[name]
        if isinstance(value, Literal) or not is_row_wise(value):
            return None
        found = parts.merged(call.function, value, infer_expr_dtype(value, schema))
        if found is None:
            return None
        wanted.append(found.alias(extract_output_name(expr)))
    if not wanted:
        return None
    of_inputs = tuple(
        Aggregate(Project(part, parts.values()), (), parts.first()) for part in inputs
    )
    whole = Aggregate(
        Project(Concat(of_inputs), parts.read_again()), (), parts.second()
    )
    return _of_types(Project(whole, tuple(wanted)), plan.resolve_schema())


class _Parts:
    """The aggregates of each input, and those of the rows that they give."""

    def __init__(self, taken: set[str]) -> None:
        self._taken = taken
        self._values: dict[str, IRNode] = {}
        self._calls: dict[str, Call] = {}
        # sums that may be NaN, as that of both infinities is, with the name of a
        # column that says so: another sum would leave out the NaN
        self._unsure: dict[str, str] = {}

    def merged(self, function: str, value: IRNode, dtype: LazyDtype) -> Expr | None:
        """An aggregate of all rows; None if it does not follow from the parts."""
        if function == "count":
            return col(self._part("count", value))
        if function not in ("sum", "mean") or not _is_number(dtype):
            return None
        if function == "sum":
            return self._sum(value, dtype.numpy_dtype == np.float64)
        if _is_decimal(dtype):
            return None  # (its mean is a decimal)
        if not _is_float64(dtype):
            # (a sum of integers may not fit)
            value = Expr(value).cast("float64")._ir
        count = col(self._part("count", value))
        total = self._sum(value, True)
        return when(count > 0).then(total / count).otherwise(lit(None))

    def _sum(self, value: IRNode, may_be_nan: bool) -> Expr:
        name = self._part("sum", value)
        if not may_be_nan:
            return col(name)
        if name not in self._unsure:
            self._unsure[name] = self._fresh("part is nan")
        no_nan = col(self._unsure[name]) == 0
        return when(no_nan).then(col(name)).otherwise(lit(None))

    def _part(self, function: str, value: IRNode) -> str:
        """The name of an aggregate of ``value``."""
        column = _name_of(self._values, value) or self._fresh("part value")
        self._values[column] = value
        call = Call(function, (FieldRef(column),), is_aggregate=True)
        name = _name_of(self._calls, call) or self._fresh(f"part {function}")
        self._calls[name] = call
        return name

    def _fresh(self, base: str) -> str:
        name = fresh_name(base, self._taken)
        self._taken.add(name)
        return name

    def values(self) -> tuple[Expr, ...]:
        return tuple(Expr(node).alias(name) for name, node in self._values.items())

    def first(self) -> tuple[Expr, ...]:
        return tuple(Expr(call).alias(name) for name, call in self._calls.items())

    def read_again(self) -> tuple[Expr, ...]:
        flags = [
            when(col(name).is_null()).then(1).otherwise(0).alias(flag)
            for name, flag in self._unsure.items()
        ]
        return (*map(col, self._calls), *flags)

    def second(self) -> tuple[Expr, ...]:
        names = (*self._calls, *self._unsure.values())
        return tuple(col(name).sum().alias(name) for name in names)


def _name_of(known: Mapping[str, IRNode], node: IRNode) -> str | None:
    return next((name for name, other in known.items() if other == node), None)


def _is_decimal(dtype: LazyDtype) -> bool:
    import pyarrow as pa

    return dtype.arrow_type is not None and pa.types.is_decimal(dtype.arrow_type)


def _is_float64(dtype: LazyDtype) -> bool:
    return str(dtype.arrow_type or dtype.numpy_dtype) in ("float64", "double")
