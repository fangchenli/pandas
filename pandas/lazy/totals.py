"""
Totals of other queries as values in a query: ``x > (the mean of x)``.

An expression holds such a value as a ``Literal`` of a ``Total``. Before a query runs,
``with_values`` computes its totals, all that it can in one query, and puts the values
in their place. So the engine never meets a ``Total``: it plans with plain constants,
which can prune the row groups of a file, and workers and budgets apply as ever.
"""

from __future__ import annotations

from dataclasses import replace
import itertools
from typing import TYPE_CHECKING

import numpy as np

from pandas import isna
from pandas.lazy.expr import (
    Expr,
    _operand,
    lit,
)
from pandas.lazy.expr_props import (
    child_nodes,
    with_child_nodes,
)
from pandas.lazy.ir import (
    Alias,
    Call,
    FieldRef,
    IRNode,
    Literal,
    Total,
)
from pandas.lazy.plan import (
    Aggregate,
    Join,
    LogicalPlan,
    Project,
    with_fields,
    with_inputs,
)
from pandas.lazy.walk import each_node

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )

    from pandas import DataFrame
    from pandas.lazy.types import LazyDtype

# The functions that take a NumPy number as the Python one (``expr._operand``)
_ARITHMETIC = frozenset(
    {
        "add",
        "subtract",
        "multiply",
        "divide",
        "floor_divide",
        "modulo",
        "power",
    }
)


def totals_in(plan: LogicalPlan) -> dict[int, Total]:
    """The totals that the expressions of ``plan`` have, by id. Not theirs."""
    found: dict[int, Total] = {}
    for node in each_node(plan):
        for value in node.__dict__.values():
            for item in value if type(value) is tuple else (value,):
                if type(item) is Expr:
                    for total in _in_expression(item._ir):
                        found[id(total)] = total
    return found


def _in_expression(ir: IRNode) -> Iterator[Total]:
    stack = [ir]
    while stack:
        node = stack.pop()
        if type(node) is FieldRef:
            continue
        if isinstance(node, Literal):
            if type(node.value) is Total:
                yield node.value
            continue
        stack.extend(child_nodes(node) or ())


def with_values(
    plan: LogicalPlan, run: Callable[[LogicalPlan], DataFrame]
) -> LogicalPlan:
    """``plan`` with the values of its totals, which ``run`` computes."""
    values: dict[int, IRNode] = {}
    found: dict[int, object] = {}
    binned: list[list[Total]] = []
    for ready in _in_turn(plan):
        put_in = _Values(values)
        plans = [put_in.plan(total.plan) for total in ready]
        for total, value in zip(ready, _computed(plans, run), strict=True):
            found[id(total)] = value
            if total.edges is not None:
                binned.append(total.edges)
            values[id(total)] = _constant(value, _dtype_of(total))
    for bins in {id(bins): bins for bins in binned}.values():
        _check_edges([found[id(edge)] for edge in bins])
    return _Values(values).plan(plan)


def _check_edges(edges: list[object]) -> None:
    if None in edges or any(map(isna, edges)):  # type: ignore[arg-type]
        return  # of no values
    if any(high <= low for low, high in itertools.pairwise(edges)):  # type: ignore[operator]
        raise ValueError(
            f"Bin edges must be unique: {edges}.\n"
            "You can drop duplicate edges by setting the 'duplicates' kwarg"
        )


def with_names(plan: LogicalPlan) -> tuple[LogicalPlan, list[LogicalPlan]]:
    """``plan`` to show, and the plans of its totals in the order in which they run.

    Each total is a call of ``total_value`` with its number in the list, from 1.
    """
    names: dict[int, IRNode] = {}
    plans = []
    for ready in _in_turn(plan):
        put_in = _Values(names)
        plans.extend(put_in.plan(total.plan) for total in ready)
        for total in ready:
            what = {"number": len(names) + 1, "dtype": _dtype_of(total)}
            names[id(total)] = Call("total_value", (), what)
    return _Values(names).plan(plan), plans


def _in_turn(plan: LogicalPlan) -> Iterator[list[Total]]:
    """The totals of ``plan``, and those that they are made from: first the ones that
    need no other, then those that need only these, and so on."""
    totals = totals_in(plan)
    if not totals:
        return
    below: dict[int, dict[int, Total]] = {}
    left = [*totals.values()]
    while left:
        total = left.pop()
        if id(total) not in below:
            below[id(total)] = totals_in(total.plan)
            totals |= below[id(total)]
            left.extend(below[id(total)].values())
    done: set[int] = set()
    while len(done) < len(totals):
        ready = [
            number for number in totals if number not in done and below[number].keys() <= done
        ]
        yield [totals[number] for number in ready]
        done.update(ready)


def _constant(value: object, dtype: LazyDtype) -> IRNode:
    """``value`` as it would stand in a query written with it."""
    if value is None or isna(value):  # type: ignore[call-overload]
        stored = dtype.to_pandas_dtype()
        kind = stored.kind if isinstance(stored, np.dtype) else "O"
        if kind in "mM":
            value = np.datetime64("NaT", "us")
            if kind == "m":
                value = np.timedelta64("NaT", "us")
        else:
            value = np.nan if kind in "biuf" else None
    elif type(value) in (np.int64, np.float64, np.bool_):
        # (Python's number has the same type in a column, and never makes that of a
        # column it is computed with a wider one)
        value = value.item()
    return lit(value)._ir


def _dtype_of(total: Total) -> LazyDtype:
    schema = total.plan.resolve_schema()
    return schema[schema.names[0]]


class _Values:
    """Puts values in the place of totals."""

    def __init__(self, values: dict[int, IRNode]) -> None:
        self._values = values
        # by id, with the old node, so that no other gets its id
        self._done: dict[int, tuple[LogicalPlan, LogicalPlan]] = {}

    def plan(self, node: LogicalPlan) -> LogicalPlan:
        if not self._values:
            return node
        if id(node) not in self._done:
            new = with_inputs(node, self.plan)
            self._done[id(node)] = node, with_fields(new, **self._fields(new))
        return self._done[id(node)][1]

    def _fields(self, node: LogicalPlan) -> dict[str, object]:
        changed: dict[str, object] = {}
        for name in type(node).__dataclass_fields__:  # type: ignore[attr-defined]
            value = getattr(node, name)
            if type(value) is Expr:
                changed[name] = self._expr(value)
            elif type(value) is tuple and any(type(item) is Expr for item in value):
                new = tuple(
                    self._expr(item) if type(item) is Expr else item for item in value
                )
                if any(a is not b for a, b in zip(new, value, strict=True)):
                    changed[name] = new
        return changed

    def _expr(self, expr: Expr) -> Expr:
        ir = self._ir(expr._ir)
        return expr if ir is expr._ir else Expr(ir)

    def _ir(self, node: IRNode) -> IRNode:
        if isinstance(node, Literal):
            total = node.value
            return self._values[id(total)] if type(total) is Total else node
        new = with_child_nodes(node, self._ir)
        if new is not node and isinstance(new, Call) and new.function in _ARITHMETIC:
            return replace(new, args=tuple(_operand(Expr(arg)) for arg in new.args))
        return new


def _computed(
    plans: list[LogicalPlan], run: Callable[[LogicalPlan], DataFrame]
) -> list[object]:
    """The one value of each plan, None if it has no row."""
    values: list[object] = [None] * len(plans)
    together = [i for i, plan in enumerate(plans) if _is_one_row(plan)]
    if len(together) > 1:
        out = run(_side_by_side([plans[i] for i in together]))
        for i, name in zip(together, out.columns, strict=True):
            values[i] = out[name].iloc[0]
    else:
        together = []
    for i in set(range(len(plans))).difference(together):
        out = run(plans[i])
        if len(out) > 1:
            raise ValueError(
                f"a query used as a value gives {len(out)} rows, not one"
            )
        values[i] = out.iloc[0, 0] if len(out) else None
    return values


def _is_one_row(plan: LogicalPlan) -> bool:
    while isinstance(plan, Project):
        plan = plan.input
    return isinstance(plan, Aggregate) and not plan.group_by


def _side_by_side(plans: list[LogicalPlan]) -> LogicalPlan:
    """One row with the values of all: those of the same rows from one aggregate."""
    by_rows: dict[int, tuple[LogicalPlan, list[Expr]]] = {}
    found: dict[int, LogicalPlan] = {}
    for i, plan in enumerate(plans):
        name = f"total{i}"
        if isinstance(plan, Aggregate):
            (expr,) = plan.agg_exprs
            ir = expr._ir.arg if isinstance(expr._ir, Alias) else expr._ir
            rows, exprs = by_rows.setdefault(id(plan.input), (plan.input, []))
            exprs.append(Expr(Alias(ir, name)))
        else:
            (column,) = plan.resolve_schema().names
            found[i] = Project(plan, (Expr(Alias(FieldRef(column), name)),))
    parts = [Aggregate(rows, (), tuple(exprs)) for rows, exprs in by_rows.values()]
    joined, *others = [*parts, *found.values()]
    for other in others:
        joined = Join(joined, other, how="cross")
    names = [f"total{i}" for i in range(len(plans))]
    return Project(joined, tuple(Expr(FieldRef(name)) for name in names))
