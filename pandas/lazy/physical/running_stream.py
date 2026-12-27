"""
Running statistics of a whole column, batch by batch (lazy_dev/docs/
LARGER_THAN_MEMORY.md).

A running sum, a shift or a rolling mean depends on the rows before it, in
the order of the input, and on little of them: the last result, or the last
few rows. ``RunningStage`` puts that in front of each batch's values, runs
the engine's own evaluation on both, and leaves the added rows out.
"""

from __future__ import annotations

from dataclasses import (
    dataclass,
    field,
)
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa

from pandas.lazy.backends.array_eval import ArrayEvaluator
from pandas.lazy.backends.convert import concat_parts
from pandas.lazy.backends.types import (
    is_arrow,
    n_rows,
)
from pandas.lazy.expr import Expr
from pandas.lazy.expr_props import (
    is_row_wise,
    with_child_nodes,
)
from pandas.lazy.ir import (
    Alias,
    Call,
    FieldRef,
    IRNode,
)
from pandas.lazy.naming import (
    extract_output_name,
    fresh_name,
)
from pandas.lazy.optimize.utils import get_referenced_columns
from pandas.lazy.physical.base import (
    PrecomputedInput,
    concat_batches,
)
from pandas.lazy.physical.children import with_inputs
from pandas.lazy.physical.fused import projected_schema
from pandas.lazy.physical.project_filter import (
    PhysicalFilter,
    PhysicalProject,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pandas.lazy.backends.types import (
        ArrayDict,
        ArrayLike,
    )
    from pandas.lazy.physical.base import (
        ExecutionContext,
        PhysicalPlan,
    )
    from pandas.lazy.types import Schema

# Functions whose next result follows from the last one and the value
_FROM_LAST = frozenset({"cum_sum", "cum_min", "cum_max", "cum_prod", "ffill"})
# ... and from the rows before it, as many as this keyword says
_FROM_ROWS = {"shift": "periods", "diff": "periods", "pct_change": "periods"}
_ROLLING = frozenset(
    f"rolling_{name}"
    for name in (
        "sum",
        "mean",
        "min",
        "max",
        "std",
        "var",
        "median",
        "count",
        "quantile",
        "skew",
        "kurt",
        "rank",
        "argmax",
        "argmin",
    )
)
_VALUES = "__values__"


def rows_before(ir: IRNode) -> int | None:
    """How many rows before a row ``ir``, a call on a whole column, reads
    besides its last result; None when it is not one that runs here."""
    if not isinstance(ir, Call):
        return None
    if ir.function == "row_index":
        return 0
    if len(ir.args) != 1 or not is_row_wise(ir.args[0]):
        return None
    if any(isinstance(value, IRNode) for value in ir.kwargs.values()):
        return None
    if ir.function == "ffill" and ir.kwargs.get("limit") is not None:
        rows = ir.kwargs["limit"]
    elif ir.function in _FROM_LAST:
        return 0
    elif ir.function in _FROM_ROWS:
        rows = ir.kwargs.get(_FROM_ROWS[ir.function], 1)
    elif ir.function in _ROLLING:
        window = ir.kwargs.get("window")
        rows = window - 1 if isinstance(window, int) else None
    else:
        return None
    if isinstance(rows, bool) or not isinstance(rows, int) or rows < 0:
        return None
    return rows


class _Running:
    """One call, over the batches seen so far."""

    def __init__(self, call: Call, schema: Schema) -> None:
        self.call = call
        self.schema = schema
        self.rows = rows_before(call) or 0
        self.from_last = call.function in _FROM_LAST and not self.rows
        self.before: ArrayLike | None = None

    def next(self, batch: ArrayDict, start: int) -> ArrayLike:
        """The call's result for ``batch``, whose first row is row ``start``
        of the input."""
        if self.call.function == "row_index":
            first = start + int(self.call.kwargs.get("offset", 0))
            return np.arange(first, first + n_rows(batch), dtype=np.int64)
        values = ArrayEvaluator(batch, schema=self.schema).evaluate(self.call.args[0])
        joined, n = values, 0
        if self.before is not None:
            n = len(self.before)
            joined = concat_parts([self.before, _like(values, self.before)], "stream")
        call = Call(
            self.call.function,
            (FieldRef(_VALUES),),
            self.call.kwargs,
            self.call.is_aggregate,
        )
        out = ArrayEvaluator({_VALUES: joined}).evaluate(call)
        if not self.from_last:
            self.before = joined[max(len(joined) - self.rows, 0) :]
            return out[n:]
        last = _last_present(joined, out, self.call.function)
        if last is not None:
            self.before = last
        return out[n:]


def _like(values: ArrayLike, before: ArrayLike) -> ArrayLike:
    if isinstance(before, np.ndarray) or isinstance(values, np.ndarray):
        return values
    if values.type == before.type:
        return values
    return values.cast(before.type)


def _last_present(values: ArrayLike, out: ArrayLike, func: str) -> ArrayLike | None:
    """What the running result ``out`` of ``values`` goes on from: its last
    value that is not missing, in an array of its own."""
    if not isinstance(out, np.ndarray):
        rows = np.flatnonzero(np.asarray(out.is_valid()))
        return None if not len(rows) else out[rows[-1] : rows[-1] + 1]
    if out.dtype.kind not in "fmM":
        return out[-1:].copy()
    absent = np.isnat if out.dtype.kind in "mM" else np.isnan
    present = np.flatnonzero(~absent(values))
    if not len(present):
        return None
    last = int(present[-1])
    if absent(out[last : last + 1])[0]:
        # inf - inf (or inf * 0): not a number from here on, which a first
        # value that is missing would not say
        lost = [np.inf, 0.0 if func == "cum_prod" else -np.inf]
        return np.array(lost, dtype=out.dtype)
    return out[last : last + 1].copy()


@dataclass
class RunningStage:
    """The columns ``reads`` of each batch with those of ``calls``, then
    ``ops``."""

    calls: list[tuple[str, Call]]
    reads: list[str]
    schema: Schema
    ops: list[PhysicalPlan] = field(default_factory=list)
    # (it keeps the order it gets, and reads it)
    ordered: bool = True

    def run(
        self, batches: Iterator[ArrayDict], context: ExecutionContext, ordered: bool
    ) -> Iterator[ArrayDict]:
        running = [(name, _Running(call, self.schema)) for name, call in self.calls]
        start = 0
        batches = (batch for batch in batches if n_rows(batch))
        for batch in batches:
            if not start and not all(
                _runs(call, batch, self.schema) for _, call in self.calls
            ):
                # a type that is not held between batches: all at once
                batch = concat_batches([batch, *batches], None)
            arrays = {name: batch[name] for name in self.reads}
            for name, call in running:
                arrays[name] = call.next(batch, start)
            start += n_rows(batch)
            yield apply(self.ops, arrays, context)


def _runs(call: Call, batch: ArrayDict, schema: Schema) -> bool:
    """Whether the call's column has a type that goes on from batch to batch."""
    if not call.args:
        return True
    few = {name: arr[:1] for name, arr in batch.items()}
    values = ArrayEvaluator(few, schema=schema).evaluate(call.args[0])
    if isinstance(values, np.ndarray):
        return values.dtype.kind in "iufbmM"
    if not is_arrow(values):
        return False
    t = values.type
    return bool(
        pa.types.is_integer(t)
        or pa.types.is_floating(t)
        or pa.types.is_boolean(t)
        or pa.types.is_temporal(t)
    )


def apply(
    ops: list[PhysicalPlan], arrays: ArrayDict, context: ExecutionContext
) -> ArrayDict:
    """``ops`` run in turn on ``arrays``."""
    for op in ops:
        source = PrecomputedInput(arrays=arrays, schema=op.children()[0].output_schema)
        arrays = with_inputs(op, [source]).execute(context)
    return dict(arrays.items())


def running_apart(
    op: PhysicalPlan,
) -> tuple[RunningStage, list[PhysicalPlan]] | None:
    """The calls of ``op``, a projection or a filter, that run on whole
    columns, as a stage that adds them as columns, and ``op`` over those;
    None when it has none."""
    schema = op.children()[0].output_schema
    if isinstance(op, PhysicalProject):
        exprs = op.exprs
        reads = sorted(set().union(*map(get_referenced_columns, exprs)))
    elif isinstance(op, PhysicalFilter):
        exprs = (op.predicate,)
        reads = list(schema.names)
    else:
        return None
    calls: list[tuple[str, Call]] = []
    taken = set(schema.names)

    def visit(ir: IRNode) -> IRNode:
        if isinstance(ir, Call) and ir.function == "window":
            return ir
        if isinstance(ir, Call) and rows_before(ir) is not None:
            name = fresh_name("__running__", taken)
            taken.add(name)
            calls.append((name, ir))
            return FieldRef(name)
        return with_child_nodes(ir, visit)

    changed = [visit(e._ir) for e in exprs]
    if not calls:
        return None
    adding = [
        *(Expr(FieldRef(name)) for name in reads),
        *(Expr(Alias(call, name)) for name, call in calls),
    ]
    after = projected_schema(tuple(adding), schema)
    if after is None:
        return None
    source = PrecomputedInput(arrays={}, schema=after)
    if isinstance(op, PhysicalFilter):
        kept = PhysicalFilter(source, Expr(changed[0]), after)
        columns = tuple(Expr(FieldRef(name)) for name in schema.names)
        rest: list[PhysicalPlan] = [
            kept,
            PhysicalProject(
                PrecomputedInput(arrays={}, schema=after), columns, op.output_schema
            ),
        ]
    else:
        named = tuple(
            Expr(Alias(ir, extract_output_name(e)))
            for ir, e in zip(changed, exprs, strict=True)
        )
        rest = [PhysicalProject(source, named, op.output_schema)]
    return RunningStage(calls, reads, schema), rest
