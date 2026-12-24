"""
Windows over partitions, batch by batch (lazy_dev/docs/LARGER_THAN_MEMORY.md).

``col(x).rank().over(k)`` reads every row with the same ``k`` and no other,
so the operators of a pipeline from the window on can run on the rows of a
part of the keys at a time (physical/by_parts.py). ``window_stages`` cuts a
pipeline's operators into the row-wise ones before the first window, which
run on each batch as it comes, and one ``WindowStage`` for each set of
windows that share a partition column, with the row-wise operators after it.
Running statistics of a whole column are stages too (physical/
running_stream.py).
"""

from __future__ import annotations

from dataclasses import dataclass
import functools
from typing import (
    TYPE_CHECKING,
    NamedTuple,
)

import numpy as np
import pyarrow as pa

from pandas.lazy.expr import Expr
from pandas.lazy.expr_props import (
    child_nodes,
    is_order_transparent,
    is_row_wise,
    with_child_nodes,
)
from pandas.lazy.ir import (
    Alias,
    Call,
    FieldRef,
)
from pandas.lazy.naming import (
    extract_output_name,
    fresh_name,
)
from pandas.lazy.optimize.utils import get_referenced_columns
from pandas.lazy.physical.base import (
    PhysicalMaterialize,
    PrecomputedInput,
    concat_batches,
)
from pandas.lazy.physical.by_parts import (
    INPUT_ROW,
    KeyParts,
    in_input_order,
    with_input_rows,
    without_input_rows,
)
from pandas.lazy.physical.fused import (
    PhysicalFusedPipeline,
    projected_schema,
)
from pandas.lazy.physical.groupby_stream import (
    _storable,
)
from pandas.lazy.physical.join import take_all_columns
from pandas.lazy.physical.late import n_rows
from pandas.lazy.physical.partitions import (
    key_hashes,
)
from pandas.lazy.physical.project_filter import (
    PhysicalFilter,
    PhysicalProject,
)
from pandas.lazy.physical.running_stream import (
    RunningStage,
    apply,
    running_apart,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pandas.lazy.backends.types import (
        ArrayDict,
        ArrayLike,
    )
    from pandas.lazy.ir import IRNode
    from pandas.lazy.physical.base import (
        ExecutionContext,
        PhysicalPlan,
    )
    from pandas.lazy.types import Schema

# Working on a part takes about this many times its size: its rows, the
# codes and the sort order of a ranking, the result
_WORK_FACTOR = 4


class WindowStages(NamedTuple):
    """A pipeline's operators: those that run on each batch, then stages."""

    before: list[PhysicalPlan]
    stages: list[WindowStage | RunningStage]


@dataclass
class WindowStage:
    """Operators that run on the rows of a part of ``keys`` alone."""

    keys: list[str]
    # the partition columns of every window; a missing key can change the
    # type of a window's result
    all_keys: list[str]
    ops: list[PhysicalPlan]
    # the columns its first operator reads, None for all
    reads: list[str] | None
    # whether the order of its result is seen by the stages after it
    ordered: bool = False

    def run(
        self, batches: Iterator[ArrayDict], context: ExecutionContext, ordered: bool
    ) -> Iterator[ArrayDict]:
        """The operators' result over ``batches``, in input order if that is
        seen, in batches."""
        budget = context.memory_budget
        ordered = ordered or self.ordered
        batches = (self._read(batch) for batch in batches if n_rows(batch))
        first = next(batches, None)
        if first is None:
            return
        if not all(_storable(arr, name in self.keys) for name, arr in first.items()):
            # a column that no spill file holds
            yield apply(self.ops, concat_batches([first, *batches], None), context)
            return
        hashes = functools.partial(key_hashes, keys=self.keys)
        with KeyParts(hashes, budget) as split:
            # rows of the input that a part may need (``_part``): one with a
            # missing key for each partition column that has any, and one whose
            # keys are all there
            samples: dict[str | None, ArrayDict] = {}
            total = 0
            batch: ArrayDict | None = first
            while batch is not None:
                batch = with_input_rows(batch, total) if ordered else dict(batch)
                total += n_rows(batch)
                for name in (None, *self.all_keys):
                    if name not in samples:
                        row = self._sample(batch, name)
                        if row is not None:
                            samples[name] = _take(batch, np.array([row]))
                split.add(batch)
                batch = next(batches, None)
            del first

            def work(rows: ArrayDict) -> ArrayDict:
                return self._part(rows, samples, context.clone_for_subplan())

            results = split.results(work, _WORK_FACTOR)
            if ordered:
                results = in_input_order(results, budget, total, lambda: split.done)
            yield from results

    def _read(self, batch: ArrayDict) -> ArrayDict:
        if self.reads is None:
            return dict(batch.items())
        return {name: batch[name] for name in self.reads}

    def _sample(self, rows: ArrayDict, name: str | None) -> int | None:
        """The first of ``rows`` where the key ``name`` is missing, or (None)
        where none is."""
        if name is not None:
            return _first(_missing(rows[name]))
        absent = [m for key in self.all_keys if (m := _missing(rows[key])) is not None]
        if not absent:
            return 0
        return _first(~np.logical_or.reduce(absent))

    def _part(
        self,
        rows: ArrayDict,
        samples: dict[str | None, ArrayDict],
        context: ExecutionContext,
    ) -> ArrayDict:
        """The operators over the rows of one part. A window over integers
        gives floats when a key is missing in any row, and some raise when
        one is in all: a part without such a row gets it from another part
        (no row here has its keys), and it is left out of the result."""
        added = [
            row for name, row in samples.items() if self._sample(rows, name) is None
        ]
        if not added:
            return apply(self.ops, rows, context)
        n = n_rows(rows)
        ordered = INPUT_ROW in rows
        joined = concat_batches([rows, *added], None)
        joined[INPUT_ROW] = np.concatenate(
            [
                np.asarray(rows[INPUT_ROW]) if ordered else np.zeros(n, dtype=np.int64),
                np.full(len(added), -1, dtype=np.int64),
            ]
        )
        out = apply(self.ops, joined, context)
        end = int(np.count_nonzero(np.asarray(out[INPUT_ROW]) >= 0))
        out = {name: arr[:end] for name, arr in out.items()}
        return out if ordered else without_input_rows(out)


def run_stages(
    stages: list[WindowStage | RunningStage],
    batches: Iterator[ArrayDict],
    context: ExecutionContext,
    ordered: bool,
) -> Iterator[ArrayDict]:
    """``batches`` through ``stages``; ``ordered``: whether the order of the
    last one's result is seen."""
    for stage in stages:
        batches = stage.run(batches, context, ordered)
    return batches


def _take(arrays: ArrayDict, rows: np.ndarray) -> ArrayDict:
    return dict(take_all_columns(arrays, rows, late=False))


def _missing(arr: ArrayLike) -> np.ndarray | None:
    """Which values are missing (null, NaN, NaT); None when none can be."""
    if isinstance(arr, np.ndarray):
        if arr.dtype.kind == "f":
            return np.isnan(arr)
        return np.isnat(arr) if arr.dtype.kind in "mM" else None
    if not arr.null_count and not pa.types.is_floating(arr.type):
        return None
    return np.asarray(arr.is_null(nan_is_null=True))


def _first(mask: np.ndarray | None) -> int | None:
    """The first row that ``mask`` is true at."""
    if mask is None or not len(mask):
        return None
    row = int(mask.argmax())
    return row if mask[row] else None


# -- planning -------------------------------------------------------------


def has_windows(operators: list[PhysicalPlan]) -> bool:
    """Whether an operator computes windows (``window_stages`` may still
    find that they do not run by parts)."""
    return any(not is_row_wise(ir) for op in operators for ir in _expressions(op))


def _expressions(op: PhysicalPlan) -> list[IRNode]:
    if isinstance(op, PhysicalProject):
        return [e._ir for e in op.exprs]
    if isinstance(op, PhysicalFilter):
        return [op.predicate._ir]
    if isinstance(op, PhysicalFusedPipeline):
        return [
            e._ir
            for f in op.operations
            for e in ((f.predicate,) if f.predicate is not None else f.exprs or ())
        ]
    return []


def window_stages(operators: list[PhysicalPlan]) -> WindowStages | None:
    """How ``operators`` run batch by batch, or None when they do not: one
    is a limit or a mean of a whole column, or there is no window among
    them."""
    steps: list[PhysicalPlan] = []
    for op in operators:
        cut = _single_steps(op)
        if cut is None:
            return None
        steps += cut
    before: list[PhysicalPlan] = []
    stages: list[WindowStage | RunningStage] = []
    steps.reverse()
    while steps:
        step = steps.pop()
        irs = _expressions(step)
        if all(map(is_row_wise, irs)):
            (stages[-1].ops if stages else before).append(step)
            continue
        running = running_apart(step)
        if running is not None:
            stages.append(running[0])
            steps.extend(reversed(running[1]))
            continue
        windows: list[frozenset[str]] = []
        if not all(_find_windows(ir, windows) for ir in irs):
            return None
        shared = frozenset.intersection(*windows)
        if shared:
            stages.append(_stage(step, shared, windows))
            continue
        apart = _stages_apart(step)
        if apart is None:
            return None
        stages += apart
    if not stages:
        return None
    seen = False
    for stage in reversed(stages):
        if isinstance(stage, RunningStage):
            seen = True
            continue
        stage.ordered = seen
        seen = seen or not all(
            is_order_transparent(ir) for op in stage.ops for ir in _expressions(op)
        )
    return WindowStages(before, stages)


def _stage(
    op: PhysicalPlan, keys: frozenset[str], windows: list[frozenset[str]]
) -> WindowStage:
    reads = None
    if isinstance(op, PhysicalProject):
        reads = sorted(set().union(*map(get_referenced_columns, op.exprs)))
    return WindowStage(sorted(keys), sorted(frozenset().union(*windows)), [op], reads)


def _single_steps(op: PhysicalPlan) -> list[PhysicalPlan] | None:
    """``op`` as projections and filters, each its own operator when it has
    windows; None when it is anything else."""
    if isinstance(op, PhysicalMaterialize):
        return []
    if isinstance(op, (PhysicalProject, PhysicalFilter)):
        return [op]
    if not isinstance(op, PhysicalFusedPipeline):
        return None
    steps: list[PhysicalPlan] = []
    schema: Schema | None = op.input.output_schema
    run: list[int] = []
    for i, f in enumerate(op.operations):
        if f.op_type == "limit":
            return None
        if f.is_row_wise and run and op.operations[run[-1]].is_row_wise:
            run.append(i)
            continue
        if run:
            schema = _add_step(op, run, schema, steps)
        run = [i]
        if schema is None:
            return None
    schema = _add_step(op, run, schema, steps)
    return None if schema is None else steps


def _add_step(
    op: PhysicalFusedPipeline,
    run: list[int],
    schema: Schema | None,
    steps: list[PhysicalPlan],
) -> Schema | None:
    """Append the operations ``run`` of ``op`` to ``steps``, over ``schema``;
    the schema after them."""
    if schema is None:
        return None
    source = PrecomputedInput(arrays={}, schema=schema)
    operations = tuple(op.operations[i] for i in run)
    after: Schema | None = schema
    for f in operations:
        if f.op_type == "project":
            after = projected_schema(f.projection, after)
    if after is None:
        return None
    if len(operations) == 1 and operations[0].op_type == "project":
        steps.append(PhysicalProject(source, operations[0].projection, after))
    else:
        steps.append(PhysicalFusedPipeline(source, operations, after))
    return after


def _find_windows(ir: IRNode, found: list[frozenset[str]]) -> bool:
    """Add the partition columns of each window in ``ir`` to ``found``;
    False when ``ir`` is not row-wise apart from windows over columns."""
    if isinstance(ir, Call) and ir.function == "window":
        inner = ir.args[0] if ir.args else None
        keys = ir.kwargs.get("partition_by", ())
        if not (
            isinstance(inner, Call)
            and all(map(is_row_wise, child_nodes(inner) or ()))
            and keys
            and all(isinstance(key, FieldRef) for key in keys)
        ):
            return False
        found.append(frozenset(key.name for key in keys))
        return True
    if is_row_wise(ir):
        return True
    if isinstance(ir, Call) and not is_row_wise(Call(ir.function, (), {})):
        return False
    return all(_find_windows(child, found) for child in child_nodes(ir) or ())


def _stages_apart(op: PhysicalPlan) -> list[WindowStage] | None:
    """A projection whose windows share no partition column, as a stage for
    each group of windows that do: every stage adds its windows as columns,
    and the last evaluates the projection over them."""
    if not isinstance(op, PhysicalProject):
        return None
    schema: Schema | None = op.input.output_schema
    assert schema is not None
    groups: list[tuple[frozenset[str], list[Call], list[frozenset[str]]]] = []

    def visit(ir: IRNode) -> IRNode:
        if isinstance(ir, Call) and ir.function == "window":
            found: list[frozenset[str]] = []
            _find_windows(ir, found)
            for i, (shared, calls, windows) in enumerate(groups):
                if shared & found[0]:
                    groups[i] = (shared & found[0], [*calls, ir], [*windows, *found])
                    break
            else:
                groups.append((found[0], [ir], found))
            return ir
        return with_child_nodes(ir, visit)

    for e in op.exprs:
        visit(e._ir)
    names = sorted(set().union(*map(get_referenced_columns, op.exprs)))
    taken = {*schema.names, *map(extract_output_name, op.exprs)}
    columns: dict[int, str] = {}
    stages = []
    for shared, calls, windows in groups[:-1]:
        assert schema is not None
        exprs = [Expr(FieldRef(name)) for name in names]
        for call in calls:
            name = fresh_name("__window__", taken)
            taken.add(name)
            columns[id(call)] = name
            names.append(name)
            exprs.append(Expr(Alias(call, name)))
        source = PrecomputedInput(arrays={}, schema=schema)
        schema = projected_schema(tuple(exprs), schema)
        if schema is None:
            return None
        stages.append(
            _stage(PhysicalProject(source, tuple(exprs), schema), shared, windows)
        )

    def with_columns(ir: IRNode) -> IRNode:
        if id(ir) in columns:
            return FieldRef(columns[id(ir)])
        return with_child_nodes(ir, with_columns)

    shared, _, windows = groups[-1]
    exprs = [Expr(Alias(with_columns(e._ir), extract_output_name(e))) for e in op.exprs]
    source = PrecomputedInput(arrays={}, schema=schema)
    last = PhysicalProject(source, tuple(exprs), op.schema)
    return [*stages, _stage(last, shared, windows)]
