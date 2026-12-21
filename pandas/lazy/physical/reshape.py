"""Physical plan — reshape operators (split from physical.py)."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
)

import numpy as np

from pandas.lazy import engine_entry
from pandas.lazy.backends.asof import (
    AsofSpec,
    asof_join_in_pandas,
)
from pandas.lazy.backends.convert import (
    array_to_pandas,
    concat_parts,
    extract_array,
)
from pandas.lazy.backends.rolling_time import (
    TimeRollingSpec,
    rolling_in_pandas,
)
from pandas.lazy.backends.types import (
    INDEX_COL_NAME,
    ArrayDict,
    index_col_name,
    is_index_col,
)
from pandas.lazy.physical.base import (
    ExecutionContext,
    PhysicalPlan,
)
from pandas.lazy.physical.join import SelectedArrays
from pandas.lazy.threads import (
    LazyPool,
    thread_count,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pandas import DataFrame
    from pandas.lazy.backends.types import ArrayLike
    from pandas.lazy.types import Schema


@dataclass
class PhysicalCachedSubplan(PhysicalPlan):
    """Execute-once wrapper for a subplan shared by multiple consumers.

    LazyFrame reuse makes the logical plan a DAG (the same Filter/Join
    subtree object feeding several branches, e.g. TPC-H q21's ``late``
    filter or q2's 4-table ``base`` join), but pipelines executed each
    consumer's copy independently. The planner wraps each shared non-source
    subtree in ONE of these (memoized by logical node identity); whichever
    consumer pipeline reaches it first computes, the rest reuse the cached
    arrays via the context-shared ``subplan_cache``. Childless on purpose:
    the pipeline compiler treats it as a source, and the inner subtree
    executes through the ordinary direct ``execute`` path.
    """

    inner: PhysicalPlan
    key: int
    schema: Schema

    def children(self) -> list[PhysicalPlan]:
        return []

    @property
    def output_schema(self) -> Schema:
        return self.schema

    def execute(self, context: ExecutionContext) -> ArrayDict:
        result = self.execute_selection(context)

        if isinstance(result, SelectedArrays):
            # a consumer that does not take row selections: the filtered
            # columns, gathered once for all such consumers
            with context.subplan_cache[("lock", self.key)]:
                gathered = context.subplan_cache.get(("gathered", self.key))
                if gathered is None:
                    gathered = result.materialize()
                    context.subplan_cache[("gathered", self.key)] = gathered
            return gathered
        return result

    def execute_selection(self, context: ExecutionContext) -> ArrayDict:
        """The inner plan's result as it stands: a shared filter marked
        ``shared_selection`` yields ``SelectedArrays`` (columns in place
        plus the kept rows). Only for consumers that take those (the
        pipeline engine asks on behalf of join chains and aggregates);
        everyone else calls ``execute``."""
        # one lock per shared subplan: a shared subplan may itself contain
        # another (a semi-join reduction inside q21's shared filter), which
        # a single lock would deadlock on
        with context.subplan_lock:
            key_lock = context.subplan_cache.setdefault(
                ("lock", self.key), threading.Lock()
            )
        with key_lock:
            if self.key not in context.subplan_cache:
                # Execute the inner subtree through the full pipeline engine
                # (not direct recursion) so it keeps morsel parallelism and
                # the decision layer — direct execution cost q15 3.5x.
                context.subplan_cache[self.key] = engine_entry.execute_plan(
                    self.inner, context
                )
            return context.subplan_cache[self.key]

    def __repr__(self) -> str:
        return f"PhysicalCachedSubplan({type(self.inner).__name__})"


@dataclass
class PhysicalSetIndex(PhysicalPlan):
    """
    Physical set_index operation.

    Marks columns to be used as the index. The actual index setting
    happens during arrays_to_dataframe conversion when preserve_index=True.
    """

    input: PhysicalPlan
    keys: tuple[str, ...]
    drop: bool
    schema: Schema

    def execute(self, context: ExecutionContext) -> ArrayDict:
        input_arrays = self.input.execute(context)
        result: ArrayDict = {}

        # Mark that user explicitly set an index
        # This ensures the index is reconstructed even if preserve_index=False
        context.user_set_index = True

        # Copy all non-key columns to result
        for name, arr in input_arrays.items():
            if name in self.keys and self.drop:
                continue  # Skip key columns when drop=True
            result[name] = arr

        # Store key columns as index columns
        if len(self.keys) == 1:
            # Single index
            key_name = self.keys[0]
            if key_name in input_arrays:
                result[INDEX_COL_NAME] = input_arrays[key_name]
                context.index_names = [key_name]
                context.index_is_multi = False
        else:
            # MultiIndex
            context.index_names = list(self.keys)
            context.index_is_multi = True
            for i, key_name in enumerate(self.keys):
                if key_name in input_arrays:
                    result[index_col_name(i)] = input_arrays[key_name]

        return result

    def children(self) -> list[PhysicalPlan]:
        return [self.input]

    @property
    def output_schema(self) -> Schema:
        return self.schema


@dataclass
class PhysicalResetIndex(PhysicalPlan):
    """
    Physical reset_index operation.

    Converts index columns back to regular columns and sets a fresh RangeIndex.
    """

    input: PhysicalPlan
    drop: bool
    schema: Schema

    def execute(self, context: ExecutionContext) -> ArrayDict:
        input_arrays = self.input.execute(context)
        result: ArrayDict = {}

        # Get current index info
        index_names = context.index_names or [None]
        index_is_multi = context.index_is_multi

        if not self.drop:
            # Add index columns as regular data columns
            added_index = False
            if index_is_multi:
                for i, idx_name in enumerate(index_names):
                    idx_col = index_col_name(i)
                    if idx_col in input_arrays:
                        col_name = idx_name if idx_name else f"level_{i}"
                        result[col_name] = input_arrays[idx_col]
                        added_index = True
            elif INDEX_COL_NAME in input_arrays:
                idx_name = index_names[0] if index_names else None
                col_name = idx_name if idx_name else "index"
                result[col_name] = input_arrays[INDEX_COL_NAME]
                added_index = True

            if not added_index:
                # The input carries a fresh, never-materialized RangeIndex
                # (e.g. the output of an aggregate or join). Eager pandas
                # inserts it as a leading integer column; synthesize it so the
                # physical result matches (name mirrors _fresh_range_index_fields).
                n_rows = len(next(iter(input_arrays.values()))) if input_arrays else 0
                data_names = {c for c in input_arrays if not is_index_col(c)}
                col_name = "index" if "index" not in data_names else "level_0"
                result[col_name] = np.arange(n_rows)

        # Copy all non-index columns
        for name, arr in input_arrays.items():
            if not is_index_col(name):
                result[name] = arr

        # Reset context index info (will use RangeIndex)
        context.index_names = [None]
        context.index_is_multi = False

        return result

    def children(self) -> list[PhysicalPlan]:
        return [self.input]

    @property
    def output_schema(self) -> Schema:
        return self.schema


@dataclass
class PhysicalConcat(PhysicalPlan):
    """
    Physical concatenation of multiple inputs.

    Supports streaming execution - yields batches from each input
    sequentially. This allows processing multiple sources without
    materializing all data at once.

    Parameters
    ----------
    inputs : tuple[PhysicalPlan, ...]
        Physical plans to concatenate.
    schema : Schema
        Output schema (same as each input's schema).
    """

    inputs: tuple[PhysicalPlan, ...]
    schema: Schema

    @property
    def supports_streaming(self) -> bool:
        # Concat supports streaming if all inputs support streaming
        return all(inp.supports_streaming for inp in self.inputs)

    def execute_batches(self, context: ExecutionContext) -> Iterator[ArrayDict]:
        """
        Stream batches from all inputs sequentially.

        This is the preferred execution path as it doesn't require
        materializing all data at once.
        """
        for input_plan in self.inputs:
            if input_plan.supports_streaming:
                yield from input_plan.execute_batches(context)
            else:
                # For non-streaming inputs, wrap in single batch
                yield input_plan.execute(context)

    def execute(self, context: ExecutionContext) -> ArrayDict:
        """
        Execute concatenation by collecting all batches.

        Inputs are independent subtrees (typically per-file scans), so the
        materializing path executes them in parallel; ordering of the
        concatenated output is preserved by collecting results per input.

        For better memory efficiency, prefer using execute_batches()
        in downstream operators.
        """

        if len(self.inputs) > 1:
            # Each input gets an independent context: scans/set_index mutate
            # index metadata, which must not race across concurrent inputs.
            # The first input's metadata wins, matching Concat.resolve_schema.
            input_contexts = [context.clone_for_subplan() for _ in self.inputs]
            n_workers = min(thread_count(), len(self.inputs))
            with LazyPool(n_workers) as ex:
                input_results = list(
                    ex.map(
                        lambda pair: pair[0].execute(pair[1]),
                        zip(self.inputs, input_contexts, strict=True),
                    )
                )
            context.index_names = input_contexts[0].index_names
            context.index_is_multi = input_contexts[0].index_is_multi
            context.user_set_index = input_contexts[0].user_set_index
        else:
            input_results = [plan.execute(context) for plan in self.inputs]

        all_arrays: dict[str, list[ArrayLike]] = {}
        for batch in input_results:
            for name, arr in batch.items():
                if name not in all_arrays:
                    all_arrays[name] = []
                all_arrays[name].append(arr)
        # An index column that only some inputs carry (an empty join hands
        # on its index, another input none) would come out shorter than
        # the data: the concatenation has no index then.
        partial = [
            name
            for name, parts in all_arrays.items()
            if is_index_col(name) and len(parts) != len(input_results)
        ]
        for name in partial:
            del all_arrays[name]

        # Concatenate arrays
        result: ArrayDict = {}
        for name, arrays in all_arrays.items():
            if len(arrays) == 0:
                continue
            if len(arrays) == 1:
                result[name] = arrays[0]
            else:
                result[name] = concat_parts(arrays, "concat")

        return result

    def children(self) -> list[PhysicalPlan]:
        return list(self.inputs)

    @property
    def output_schema(self) -> Schema:
        return self.schema


def _result_frame(plan: PhysicalPlan, context: ExecutionContext) -> DataFrame:
    """A plan run through the pipeline engine as a query of its own, as a
    frame over its columns in their own storage."""
    from pandas import DataFrame

    arrays = engine_entry.execute_plan(plan, context)
    fields = plan.output_schema.fields
    return DataFrame(
        {name: array_to_pandas(arrays[name], field) for name, field in fields.items()},
        copy=False,
    )


@dataclass
class PhysicalAsofJoin(PhysicalPlan):
    """As-of join (see ``AsofSpec``), computed by ``pandas.merge_asof`` over
    the two inputs' columns in their own storage.

    Childless, as ``PhysicalCachedSubplan`` is: each input runs through the
    pipeline engine as a query of its own, since the join needs every row of
    both sides, in order.
    """

    left: PhysicalPlan
    right: PhysicalPlan
    spec: AsofSpec
    schema: Schema

    def children(self) -> list[PhysicalPlan]:
        return []

    @property
    def output_schema(self) -> Schema:
        return self.schema

    def execute(self, context: ExecutionContext) -> ArrayDict:
        left = _result_frame(self.left, context)
        right = _result_frame(self.right, context)
        planned = {
            name: field.to_pandas_dtype() for name, field in self.schema.fields.items()
        }
        merged = asof_join_in_pandas(left, right, self.spec, planned)
        return {name: extract_array(merged[name]) for name in self.schema.fields}

    def __repr__(self) -> str:
        return (
            f"PhysicalAsofJoin({self.spec.left_on} ~ {self.spec.right_on}, "
            f"left={type(self.left).__name__}, right={type(self.right).__name__})"
        )


@dataclass
class PhysicalTimeRolling(PhysicalPlan):
    """Statistics over a time window ending at each row (see
    ``TimeRollingSpec``), computed by pandas' rolling kernels. Childless, as
    ``PhysicalAsofJoin`` is: a window needs the rows around it, in order."""

    input: PhysicalPlan
    spec: TimeRollingSpec
    schema: Schema

    def children(self) -> list[PhysicalPlan]:
        return []

    @property
    def output_schema(self) -> Schema:
        return self.schema

    def execute(self, context: ExecutionContext) -> ArrayDict:
        planned = {
            name: field.to_pandas_dtype() for name, field in self.schema.fields.items()
        }
        rolled = rolling_in_pandas(
            _result_frame(self.input, context), self.spec, planned
        )
        return {name: extract_array(rolled[name]) for name in self.schema.fields}

    def __repr__(self) -> str:
        return (
            f"PhysicalTimeRolling({self.spec.index_column}, "
            f"period={self.spec.period}, input={type(self.input).__name__})"
        )
