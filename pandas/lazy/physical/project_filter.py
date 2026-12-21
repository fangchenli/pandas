"""Physical plan — project_filter operators (split from physical.py)."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Literal,
)

import numpy as np
import pyarrow as pa

from pandas.lazy.backends import dispatch_kernel
from pandas.lazy.backends.array_eval import ArrayEvaluator
from pandas.lazy.backends.convert import (
    broadcast_scalar,
    get_array_backend,
    selection_to_arrow,
    selection_to_numpy,
)
from pandas.lazy.backends.memory_pool import PoolingStrategy
from pandas.lazy.backends.types import (
    ArrayDict,
    is_index_col,
)
from pandas.lazy.expr import (
    Expr,
    extract_output_name,
)
from pandas.lazy.expr_props import is_row_wise
from pandas.lazy.ir import Alias, FieldRef
from pandas.lazy.physical.base import (
    ExecutionContext,
    PhysicalPlan,
    take_finished,
)
from pandas.lazy.physical.late import LateColumn, LateColumns, raw_items
from pandas.lazy.threads import (
    LazyPool,
    shared_pool,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from types import ModuleType

    from pandas.lazy.backends.types import ArrayLike
    from pandas.lazy.physical.base import ProjectionLevels
    from pandas.lazy.types import Schema


# =============================================================================
# Projection Nodes
# =============================================================================


def passed_late(
    exprs: tuple[Expr, ...], input_arrays: LateColumns
) -> dict[int, tuple[str, LateColumn]]:
    """The expressions of ``exprs`` that pass a late column of
    ``input_arrays`` through unchanged, as ``{id(expr): (output name,
    LateColumn)}``; empty when another expression gives the same output
    name."""

    passed = {}
    names = [extract_output_name(e) for e in exprs]
    for e, name in zip(exprs, names, strict=True):
        ir = e._ir
        if isinstance(ir, Alias):
            ir = ir.arg
        if isinstance(ir, FieldRef):
            column = input_arrays.raw_get(ir.name)
            if isinstance(column, LateColumn):
                passed[id(e)] = (name, column)
    if len(set(names)) != len(names):
        return {}
    return passed


@dataclass
class PhysicalProject(PhysicalPlan):
    """
    Physical projection (column selection/computation).

    Executes expressions to produce output columns.

    Streaming Execution
    -------------------
    This operator supports streaming execution. It passes through batches
    from the input, evaluating projection expressions on each batch
    independently.
    """

    input: PhysicalPlan
    exprs: tuple[Expr, ...]
    schema: Schema
    backend: Literal["auto", "arrow", "numpy"] = "auto"

    def projection_levels(self) -> ProjectionLevels | None:
        return ((self.exprs, self.backend),)

    @property
    def supports_streaming(self) -> bool:
        # a row index or an x - x.mean() needs all rows at once
        return self.input.supports_streaming and all(
            is_row_wise(e._ir) for e in self.exprs
        )

    def execute_batches(self, context: ExecutionContext) -> Iterator[ArrayDict]:
        """
        Stream projected batches from input.

        Evaluates projection expressions on each batch independently.

        Yields
        ------
        ArrayDict
            Projected batches from the input.
        """
        if not self.supports_streaming:
            yield self.execute(context)
            return
        for batch in self.input.execute_batches(context):
            yield self._project_batch(batch, context)

    def _project_batch(
        self, input_arrays: ArrayDict, context: ExecutionContext
    ) -> ArrayDict:
        """Evaluate projection expressions on a single batch."""

        if isinstance(input_arrays, LateColumns):
            passed = passed_late(self.exprs, input_arrays)
            if passed:
                # late columns passed through unchanged stay late; the
                # other expressions are evaluated as usual (one that reads
                # a late column gathers it)
                rest = tuple(e for e in self.exprs if id(e) not in passed)
                done = dataclasses.replace(self, exprs=rest)._project_batch(
                    input_arrays, context
                )
                out = LateColumns()
                for name in dict.keys(done):
                    if is_index_col(name):
                        dict.__setitem__(out, name, dict.__getitem__(done, name))
                for e in self.exprs:
                    if id(e) in passed:
                        name, late_column = passed[id(e)]
                        dict.__setitem__(out, name, late_column)
                    else:
                        name = extract_output_name(e)
                        dict.__setitem__(out, name, dict.__getitem__(done, name))
                return out

        result: ArrayDict = {}

        # Preserve index columns
        for name, arr in raw_items(input_arrays):
            if is_index_col(name):
                result[name] = arr

        # Determine if we should parallelize
        n_exprs = len(self.exprs)
        use_parallel = n_exprs >= context.parallel_threshold

        if use_parallel:
            result.update(self._evaluate_parallel(input_arrays, context, np, pa))
        else:
            result.update(self._evaluate_sequential(input_arrays, context, np, pa))

        return result

    def execute(self, context: ExecutionContext) -> ArrayDict:
        """
        Execute projection and return all results at once.

        Delegates to _project_batch for the actual projection logic.
        """
        input_arrays = self.input.execute(context)

        finished = take_finished(self, input_arrays)
        if finished is not None:
            return finished
        return self._project_batch(input_arrays, context)

    def _evaluate_sequential(
        self,
        input_arrays: ArrayDict,
        context: ExecutionContext,
        np: ModuleType,
        pa: ModuleType,
    ) -> ArrayDict:
        """Evaluate expressions sequentially."""

        evaluator = ArrayEvaluator(
            input_arrays,
            preferred_backend=self.backend,
            schema=self.input.output_schema,
            pooling_strategy=(
                PoolingStrategy.SCRATCH
                if self.backend != "arrow"
                else PoolingStrategy.NONE
            ),
        )

        result: ArrayDict = {}
        arr_len = len(next(iter(dict.values(input_arrays)))) if input_arrays else 0

        for expr in self.exprs:
            name = extract_output_name(expr)
            value = evaluator.evaluate(expr._ir)
            # Ensure result is an array (not scalar for column expressions)
            if not isinstance(value, (np.ndarray, pa.Array, pa.ChunkedArray)):
                value = broadcast_scalar(value, arr_len, self.schema.fields.get(name))
            result[name] = value

        return result

    def _evaluate_parallel(
        self,
        input_arrays: ArrayDict,
        context: ExecutionContext,
        np: ModuleType,
        pa: ModuleType,
    ) -> ArrayDict:
        """Evaluate expressions in parallel using ThreadPoolExecutor."""

        arr_len = len(next(iter(input_arrays.values()))) if input_arrays else 0

        def evaluate_expr(expr: Expr) -> tuple[str, ArrayLike]:
            """Evaluate a single expression (thread worker function)."""
            # Each thread gets its own evaluator to avoid contention
            evaluator = ArrayEvaluator(
                input_arrays,
                preferred_backend=self.backend,
                schema=self.input.output_schema,
                pooling_strategy=(
                    PoolingStrategy.SCRATCH
                    if self.backend != "arrow"
                    else PoolingStrategy.NONE
                ),
            )
            name = extract_output_name(expr)
            value = evaluator.evaluate(expr._ir)
            # Ensure result is an array
            if not isinstance(value, (np.ndarray, pa.Array, pa.ChunkedArray)):
                value = broadcast_scalar(value, arr_len, self.schema.fields.get(name))
            return name, value

        # Determine worker count

        n_workers = context.n_workers
        result: ArrayDict = {}
        if n_workers is None:
            # the engine's pool for expressions (leaf tasks: an expression
            # waits on no other expression); a pool per call cost 0.45 ms
            # of thread starts
            shared = shared_pool("lazy-project")
            futures = [shared.submit(evaluate_expr, expr) for expr in self.exprs]
            for future in futures:
                name, value = future.result()
                result[name] = value
            return result
        with LazyPool(max_workers=n_workers) as executor:
            futures = [executor.submit(evaluate_expr, expr) for expr in self.exprs]
            for future in futures:
                name, value = future.result()
                result[name] = value

        return result

    def children(self) -> list[PhysicalPlan]:
        return [self.input]

    @property
    def output_schema(self) -> Schema:
        return self.schema


# =============================================================================
# Filter Nodes
# =============================================================================


@dataclass
class PhysicalFilter(PhysicalPlan):
    """
    Physical filter (row selection).

    Applies a predicate to filter rows.

    Streaming Execution
    -------------------
    This operator supports streaming execution. It passes through batches
    from the input, applying the predicate filter to each batch independently.
    Empty batches (where all rows are filtered out) are skipped.
    """

    input: PhysicalPlan
    predicate: Expr
    schema: Schema
    backend: Literal["auto", "arrow", "numpy"] = "auto"

    @property
    def supports_streaming(self) -> bool:
        return self.input.supports_streaming and is_row_wise(self.predicate._ir)

    def execute_batches(self, context: ExecutionContext) -> Iterator[ArrayDict]:
        """
        Stream filtered batches from input.

        Applies the filter predicate to each batch independently and
        yields non-empty filtered results.

        Yields
        ------
        ArrayDict
            Filtered batches from the input.
        """
        if not self.supports_streaming:
            yield self.execute(context)
            return
        for batch in self.input.execute_batches(context):
            filtered = self._filter_batch(batch, context)
            # Skip empty batches
            if filtered:
                first_arr = next(iter(filtered.values()))
                if len(first_arr) > 0:
                    yield filtered

    def _filter_batch(
        self, input_arrays: ArrayDict, context: ExecutionContext
    ) -> ArrayDict:
        """Apply predicate filter to a single batch."""

        # Separate data columns from index columns
        data_arrays = {k: v for k, v in input_arrays.items() if not is_index_col(k)}

        if not data_arrays:
            return input_arrays

        first_arr = next(iter(data_arrays.values()))
        n_rows = len(first_arr)

        # Storage decides: the predicate runs on its inputs' own format, and
        # each column is filtered in the format it is stored in. Only the
        # mask (a selection vector) is reformatted for the other format.
        mask = ArrayEvaluator(input_arrays, schema=self.input.output_schema).evaluate(
            self.predicate._ir
        )
        if not isinstance(mask, (np.ndarray, pa.Array, pa.ChunkedArray)):
            mask = np.full(n_rows, bool(mask))

        arrow_cols = {
            k: v
            for k, v in input_arrays.items()
            if isinstance(v, (pa.Array, pa.ChunkedArray))
        }
        result: ArrayDict = {}
        if arrow_cols:
            pa_mask = selection_to_arrow(mask)
            # One Table.filter over every Arrow column (chunked arrays stay
            # chunked; no consolidation copy).
            filtered = pa.table(arrow_cols).filter(pa_mask)
            arrow_out = {name: filtered.column(name) for name in arrow_cols}
        else:
            arrow_out = {}
        if len(arrow_cols) < len(input_arrays):
            indices = np.flatnonzero(selection_to_numpy(mask))
        for name, arr in input_arrays.items():
            if name in arrow_out:
                result[name] = arrow_out[name]
            elif isinstance(arr, np.ndarray):
                result[name] = arr.take(indices)
            else:
                result[name] = dispatch_kernel(
                    "filter", get_array_backend(arr), arr, selection_to_numpy(mask)
                )

        return result

    def execute(self, context: ExecutionContext) -> ArrayDict:
        """
        Execute filter and return all results at once.

        Delegates to _filter_batch for the actual filtering logic.
        """
        input_arrays = self.input.execute(context)
        return self._filter_batch(input_arrays, context)

    def children(self) -> list[PhysicalPlan]:
        return [self.input]

    @property
    def output_schema(self) -> Schema:
        return self.schema
