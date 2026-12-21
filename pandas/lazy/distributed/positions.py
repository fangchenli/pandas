"""
Row order that survives moving rows between workers.

Rows of a split step that are not in runs of consecutive rows carry their
positions: int64 columns that, compared one after the other, order the rows
of all partitions as one machine would have them. ``computed`` builds a step
that hands them on:

- a scan has none: its partitions are runs of rows. They get a position, the
  partition's number and the row's number in it, when they first need one.
- a join's rows are ordered by the row of the left input and then of the
  right one, so they have the positions of both.
- a group comes where its first row is.
- a sort makes a new order, and what it returns is in runs again.

Within a partition rows always are in the order of their positions, so an
operator that keeps or uses row order needs no change. The columns only
matter when rows of several partitions come together.
"""

from __future__ import annotations

from dataclasses import (
    dataclass,
    replace,
)
from typing import TYPE_CHECKING

from pandas.lazy.distributed.split import split_node
from pandas.lazy.expr import (
    Expr,
    col,
    lit,
)
from pandas.lazy.ir import Call
from pandas.lazy.plan import (
    Aggregate,
    AsofJoin,
    Concat,
    Distinct,
    Filter,
    GroupByHead,
    Join,
    Limit,
    Project,
    Sort,
    TimeRolling,
    TopK,
)

if TYPE_CHECKING:
    from pandas.lazy.distributed.plan import Step
    from pandas.lazy.plan import LogicalPlan

_PREFIX = "__row_position_"
# a position made of a partition's number and a row's number in it
_ROW_BITS = 40


@dataclass(frozen=True)
class Rows:
    """A plan that gives a partition's rows, and the columns of it that are
    their positions. Without any, the rows of all partitions one after the
    other are in order, or nothing sees their order.

    ``everywhere`` is True when each worker has the same rows, all of them.
    """

    plan: LogicalPlan
    positions: tuple[str, ...] = ()
    everywhere: bool = False

    def names(self) -> list[str]:
        """The columns without the positions."""
        names = self.plan.resolve_schema().names
        return [name for name in names if name not in self.positions]


def carries_positions(step: Step) -> bool:
    """Whether the rows ``step`` returns have position columns."""
    placement = step.placement
    return step.ordered and placement.split and not placement.in_order


def first_position(partition: int) -> int:
    """The position of the first row of a partition of consecutive rows."""
    return partition << _ROW_BITS


def position_names(n: int, of: str = "") -> tuple[str, ...]:
    return tuple(f"{_PREFIX}{of}{i}__" for i in range(n))


def computed(step: Step, inputs: list[Rows], partition: int) -> Rows:
    """``step`` over a partition's ``inputs``, its rows with their positions
    if it has to carry them.

    ``partition`` numbers the rows of an input that has no positions. A row
    of an input that every worker has gets the same number on each: its
    matches on all of them come before those of the next row.
    """
    node = step.node
    carry = carries_positions(step)
    if any(str(name).startswith(_PREFIX) for name in node.resolve_schema().names):
        raise NotImplementedError(f"a column whose name starts with {_PREFIX}")
    if isinstance(node, Concat):
        rows = _concat(node, inputs, partition, carry)
    elif isinstance(node, (Join, AsofJoin)):
        rows = _join(node, inputs, partition, carry)
    else:
        (source,) = inputs
        rows = _one_input(step, source, carry)
    if carry:
        assert rows.positions, f"no positions for {step.describe()}"
        return rows
    if not rows.positions:
        return rows
    return Rows(Project(rows.plan, tuple(map(col, rows.names()))))


def _one_input(step: Step, source: Rows, carry: bool) -> Rows:
    node, plan, positions = step.node, source.plan, source.positions
    if step.role != "whole":
        halves = split_node(node)
        assert halves is not None
        half = halves.partial if step.role == "partial" else halves.merge
        if isinstance(node, Aggregate) and not carry:
            return Rows(half(plan, ()))
        return Rows(half(plan, positions), positions)
    if isinstance(node, Project):
        kept = tuple(map(col, positions)) if carry else ()
        return Rows(
            replace(node, input=plan, exprs=node.exprs + kept),
            positions if carry else (),
        )
    if isinstance(node, Aggregate):
        firsts = tuple(col(p).first().alias(p) for p in positions) if carry else ()
        return Rows(
            replace(node, input=plan, agg_exprs=node.agg_exprs + firsts),
            positions if carry else (),
        )
    if isinstance(node, Distinct):
        subset = node.subset
        if subset is None and positions:
            subset = tuple(source.names())
        return Rows(replace(node, input=plan, subset=subset), positions)
    if isinstance(node, (Filter, GroupByHead, Limit, Sort, TopK)):
        return Rows(replace(node, input=plan), positions)
    if isinstance(node, TimeRolling):
        if positions:
            raise NotImplementedError("the row order of a time window")
        return Rows(replace(node, input=plan))
    raise NotImplementedError(f"the inputs of {type(node).__name__}")


def _positioned(rows: Rows, partition: int, of: str) -> Rows:
    """``rows`` with positions, named for the input ``of`` a join or concat."""
    names = tuple(map(col, rows.names()))
    if rows.positions:
        new = position_names(len(rows.positions), of)
        kept = (col(p).alias(n) for p, n in zip(rows.positions, new, strict=True))
        return Rows(Project(rows.plan, (*names, *kept)), new)
    (name,) = position_names(1, of)
    first = 0 if rows.everywhere else first_position(partition)
    number = Expr(Call("row_index", (), {"offset": first}))
    return Rows(Project(rows.plan, (*names, number.alias(name))), (name,))


def _join(
    node: Join | AsofJoin, inputs: list[Rows], partition: int, carry: bool
) -> Rows:
    left, right = inputs
    if not carry:
        return Rows(
            replace(node, left=left.plan, right=right.plan),
            left.positions + right.positions,
        )
    if isinstance(node, Join) and node.how == "outer":
        raise NotImplementedError("the row order of an outer join")
    left = _positioned(left, partition, "left_")
    order: tuple[str, ...] = left.positions
    if isinstance(node, AsofJoin) or node.how in ("semi", "anti"):
        # one row for a left row, or none
        if right.positions:
            right = Rows(Project(right.plan, tuple(map(col, right.names()))))
        plan: LogicalPlan = replace(node, left=left.plan, right=right.plan)
    else:
        right = _positioned(right, partition, "right_")
        plan = replace(node, left=left.plan, right=right.plan)
        order += right.positions
        if node.how == "right":
            order = right.positions + left.positions
    # a row without a match has no position on that side, and is the only
    # one of its row on the other side
    values = {name: col(name) for name in order}
    unmatched = {"left": right.positions, "right": left.positions}
    for name in unmatched.get("" if isinstance(node, AsofJoin) else node.how, ()):
        values[name] = col(name).fill_null(-1).cast("int64")
    new = position_names(len(order))
    kept = (values[name].alias(n) for name, n in zip(order, new, strict=True))
    names = map(col, node.resolve_schema().names)
    return Rows(Project(plan, (*names, *kept)), new)


def _concat(node: Concat, inputs: list[Rows], partition: int, carry: bool) -> Rows:
    if not carry:
        return Rows(
            Concat(
                tuple(
                    Project(rows.plan, tuple(map(col, rows.names())))
                    if rows.positions
                    else rows.plan
                    for rows in inputs
                )
            )
        )
    inputs = [_positioned(rows, partition, "of_") for rows in inputs]
    width = max(len(rows.positions) for rows in inputs)
    new = position_names(width + 1)
    plans = []
    for i, rows in enumerate(inputs):
        own = [lit(i), *map(col, rows.positions)]
        own += [lit(0)] * (width + 1 - len(own))
        kept = (value.alias(name) for value, name in zip(own, new, strict=True))
        plans.append(Project(rows.plan, (*map(col, rows.names()), *kept)))
    return Rows(Concat(tuple(plans)), new)
