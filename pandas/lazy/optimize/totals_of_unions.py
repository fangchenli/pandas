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
The same is done for each group of a group-by if the groups are few: the keys, often
texts, are then not put together for all rows (q76). The groups come in the same order,
that of their first rows.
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
    Cast,
    FieldRef,
    IRNode,
    Literal,
)
from pandas.lazy.naming import (
    extract_output_name,
    fresh_name,
    renamed_column,
)
from pandas.lazy.optimize.base import PlanVisitor
from pandas.lazy.optimize.early_groups import (
    _columns_of,
    _combinations,
    _computed_below,
    _is_number,
    _of_types,
    _value,
    is_decimal,
    is_float64,
)
from pandas.lazy.optimize.join_reorder import (
    rows_of_joins,
)
from pandas.lazy.plan import (
    Aggregate,
    Concat,
    Distinct,
    Project,
    with_fields,
)
from pandas.lazy.type_inference import infer_expr_dtype
from pandas.lazy.walk import reader_counts

if TYPE_CHECKING:
    from collections import Counter
    from collections.abc import (
        Iterator,
        Mapping,
        Sequence,
    )

    from pandas.lazy.plan import LogicalPlan
    from pandas.lazy.types import (
        LazyDtype,
        Schema,
    )

# Rows of a union that make an aggregate for each input worth it
_UNION_MIN_ROWS = 100_000
# Rows for each group of an input, or more, and the most groups
_ROWS_PER_GROUP = 20
_MOST_GROUPS = 150_000


class TotalsOfUnions(PlanVisitor):
    """An aggregate of few groups, or of all rows, for each input of a union."""

    def optimize(self, plan: LogicalPlan) -> LogicalPlan:
        self._readers: Counter[int] | None = None
        self._root = plan
        return super().optimize(plan)

    def visit_aggregate(self, plan: Aggregate) -> LogicalPlan:
        apart = self._reads_a_union_alone(plan)
        plan = self.over_visited(plan)
        return (_by_input(plan) if apart else None) or plan

    def visit_distinct(self, plan: Distinct) -> LogicalPlan:
        plan = self.over_visited(plan)
        return _distinct_once(plan) or plan

    def _reads_a_union_alone(self, plan: Aggregate) -> bool:
        """Whether a union is below ``plan`` that nothing else reads: its rows are not
        put together for another reader anyway."""
        path = [*_down_to_union(plan.input)]
        if not isinstance(path[-1], Concat):
            return False
        if self._readers is None:
            self._readers = reader_counts(self._root)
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


def _inputs(union: Concat) -> list[LogicalPlan]:
    """The inputs of a union, and of unions that are inputs of it."""
    inputs = []
    for part in union.inputs:
        projects, last = _row_wise_above(part)
        parts = _through(projects, last) if isinstance(last, Concat) else None
        inputs += [part] if parts is None else parts
    return inputs


def _row_wise_above(plan: LogicalPlan) -> tuple[list[Project], LogicalPlan]:
    """The projections on top of ``plan`` that see one row at a time, and the rest."""
    projects = []
    while isinstance(plan, Project) and all(is_row_wise(e._ir) for e in plan.exprs):
        projects.append(plan)
        plan = plan.input
    return projects, plan


def _through(projects: list[Project], union: Concat) -> list[LogicalPlan] | None:
    """The inputs of ``union`` with the ``projects`` on top of it on each; None if what
    these compute depends on the type that the union has for all."""
    inputs = _inputs(union)
    if any(not isinstance(_value(e._ir), FieldRef) for p in projects for e in p.exprs):
        schema = union.resolve_schema()
        read = _columns_of(e._ir for e in projects[-1].exprs)
        if not _of_one_type(inputs, read, schema):
            return None
    return [_projected(projects, plan) for plan in inputs]


def _projected(projects: list[Project], plan: LogicalPlan) -> LogicalPlan:
    for project in reversed(projects):
        plan = Project(plan, project.exprs)
    return plan


def _distinct_once(plan: Distinct) -> LogicalPlan | None:
    """The distinct rows of a union without a distinct in its inputs before, which
    leaves most rows there: SQL's ``a UNION b UNION c`` has two (TPC-DS q75)."""
    projects, union = _row_wise_above(plan.input)
    if not isinstance(union, Concat):
        return None
    inputs: list[LogicalPlan] = []
    found = False
    for part in _inputs(union):
        above, last = _row_wise_above(part)
        if isinstance(last, Distinct) and _keeps_most(last):
            part = _projected(above, last.input)
            found = True
        inputs.append(part)
    if not found:
        return None
    union = Concat(tuple(inputs))
    inputs = _inputs(union)
    out = with_fields(plan, input=_projected(projects, Concat(tuple(inputs))))
    same = _types(out) == _types(plan)
    return out if same else None


def _keeps_most(plan: Distinct) -> bool:
    rows = rows_of_joins(plan.input)
    if plan.subset is not None or rows is None:
        return False
    groups = _combinations(plan.input, set(plan.resolve_schema().names))
    return groups is not None and groups * 2 > rows


def _types(plan: LogicalPlan) -> list[object]:
    schema = plan.resolve_schema()
    return [schema[name].to_pandas_dtype() for name in schema.names]


def _by_input(plan: Aggregate) -> LogicalPlan | None:
    """``plan``, an aggregate of a union, from aggregates of its inputs; None if there
    are few rows or many groups, or one does not follow from those."""
    computed = _computed_below(plan.input)
    if computed is None or not isinstance(computed[0], Concat):
        return None
    union, columns = computed
    assert isinstance(union, Concat)
    schema = union.resolve_schema()
    inputs = _inputs(union)
    rows = [rows_of_joins(part) or part.estimate_row_count() for part in inputs]
    if len(rows) < 2 or sum(n or 0 for n in rows) < _UNION_MIN_ROWS:
        return None
    keys = _keys(plan, columns)
    if keys is None or not _of_one_type(inputs, _columns_of(keys.values()), schema):
        return None
    names = tuple(map(col, keys))
    parts_of_keys = [
        Project(part, tuple(Expr(node).alias(name) for name, node in keys.items()))
        for part in inputs
    ]
    if keys and not _few_groups(parts_of_keys, sum(n or 0 for n in rows)):
        return None
    parts = _Parts({*plan.resolve_schema().names, *schema.names})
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
        if not isinstance(value, FieldRef):
            if not _of_one_type(inputs, _columns_of([value]), schema):
                return None
        found = parts.merged(call.function, value, infer_expr_dtype(value, schema))
        if found is None:
            return None
        wanted.append(found.alias(extract_output_name(expr)))
    if not wanted:
        return None
    of_inputs = tuple(
        Aggregate(
            Project(part.input, (*part.exprs, *parts.values())), names, parts.first()
        )
        for part in parts_of_keys
    )
    whole = Aggregate(
        Project(Concat(of_inputs), (*names, *parts.read_again())),
        names,
        parts.second(),
    )
    return _of_types(Project(whole, (*names, *wanted)), plan.resolve_schema())


def _keys(
    plan: Aggregate, columns: Mapping[str, IRNode] | None
) -> dict[str, IRNode] | None:
    """What the keys of ``plan`` are of the ``columns`` of a union (None: these)."""
    keys: dict[str, IRNode] = {}
    for expr in plan.group_by:
        pair = renamed_column(expr)
        if pair is None or pair[0] != pair[1]:
            return None
        name = pair[0]
        keys[name] = FieldRef(name) if columns is None else columns[name]
        if not is_row_wise(keys[name]):
            return None
    return keys


def _of_one_type(
    inputs: Sequence[LogicalPlan], names: set[str], schema: Schema
) -> bool:
    """Whether all ``inputs`` of a union have columns in its own types: what is computed
    of them is then the same before it. (The text of 3 is not that of 3.0.)"""
    return all(schema[name].categorical is None for name in names) and all(
        part.resolve_schema()[name].to_pandas_dtype() == schema[name].to_pandas_dtype()
        for part in inputs
        for name in names
    )


def _few_groups(parts: Sequence[Project], rows: float) -> bool:
    groups = 0.0
    for part in parts:
        found = _combinations(part, set(part.resolve_schema().names))
        if found is None:
            return False
        groups += found
    return groups <= min(rows / _ROWS_PER_GROUP, _MOST_GROUPS)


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
        if is_decimal(dtype):
            return None  # (its mean is a decimal)
        if not is_float64(dtype):
            # (a sum of integers may not fit)
            value = Cast(value, "float64", rounds=True)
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
