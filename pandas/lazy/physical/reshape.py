"""Physical plan — reshape operators (split from physical.py)."""

from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import (
    TYPE_CHECKING,
)

import numpy as np
import pyarrow as pa

from pandas.lazy import engine_entry
from pandas.lazy.backends.asof import (
    AsofSpec,
    asof_join_in_pandas,
)
from pandas.lazy.backends.convert import (
    array_to_pandas,
    concat_parts,
    extract_array,
    frame_of_arrays,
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
    n_rows,
)
from pandas.lazy.physical.base import (
    ExecutionContext,
    PhysicalPlan,
    PhysicalUnary,
)
from pandas.lazy.physical.join.composite import (
    SelectedArrays,
    materialized,
)
from pandas.lazy.physical.late import (
    LateColumn,
    raw_items,
    with_late,
)
from pandas.lazy.physical.numbered_texts import union_of_texts
from pandas.lazy.threads import (
    LazyPool,
    thread_count,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pandas import DataFrame
    from pandas.lazy.backends.types import ArrayLike
    from pandas.lazy.types import (
        LazyDtype,
        Schema,
    )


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
    # No reader sees the order of the rows
    any_order: bool = False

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
                    self.inner, context, self.any_order
                )
            return context.subplan_cache[self.key]

    def __repr__(self) -> str:
        return f"PhysicalCachedSubplan({type(self.inner).__name__})"


@dataclass
class PhysicalSetIndex(PhysicalUnary):
    """
    Physical set_index operation.

    Marks columns to be used as the index. The actual index setting
    happens during arrays_to_dataframe conversion when preserve_index=True.
    """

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


@dataclass
class PhysicalResetIndex(PhysicalUnary):
    """
    Physical reset_index operation.

    Converts index columns back to regular columns and sets a fresh RangeIndex.
    """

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
                count = n_rows(input_arrays)
                data_names = {c for c in input_arrays if not is_index_col(c)}
                col_name = "index" if "index" not in data_names else "level_0"
                result[col_name] = np.arange(count)

        # Copy all non-index columns
        for name, arr in input_arrays.items():
            if not is_index_col(name):
                result[name] = arr

        # Reset context index info (will use RangeIndex)
        context.index_names = [None]
        context.index_is_multi = False

        return result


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
        """The batches of each input in turn, all of the result's columns in
        its order and types, without an index (for ``fits_in_batches``)."""
        for plan in self.inputs:
            if plan.supports_streaming:
                batches = plan.execute_batches(context)
            else:
                batches = iter([plan.execute(context.clone_for_subplan())])
            for batch in batches:
                if batch:
                    batch = materialized(batch)
                    yield {
                        name: _in_type(batch[name], field)
                        for name, field in self.schema.fields.items()
                    }

    def fits_in_batches(self) -> bool:
        """Whether each input's rows can be given the result's types without
        the others: numbers, times and text that the inputs hold alike, or
        numbers in NumPy of different widths."""
        schemas = [plan.output_schema.fields for plan in self.inputs]
        return all(
            _one_type([fields[name] for fields in schemas], target)
            for name, target in self.schema.fields.items()
        )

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
            for name, arr in raw_items(batch):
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
                continue
            texts = union_of_texts(arrays)
            result[name] = texts or concat_parts(
                [
                    arr.gather() if isinstance(arr, LateColumn) else arr
                    for arr in arrays
                ],
                "concat",
            )
            if self._loses_categories(name):
                result[name] = np.asarray(array_to_pandas(result[name]), dtype=object)
        return with_late(result)

    def _loses_categories(self, name: str) -> bool:
        """Whether the column is of different categories in the inputs, objects in the
        result. (Arrow puts dictionaries of one type together.)"""
        planned = self.schema.fields.get(name)
        if planned is None or planned.category != "object":
            return False
        fields = [plan.output_schema.fields.get(name) for plan in self.inputs]
        return all(f is not None and f.categorical is not None for f in fields)

    def children(self) -> list[PhysicalPlan]:
        return list(self.inputs)


def _one_type(fields: list[LazyDtype], target: LazyDtype) -> bool:
    """Whether every array of a column planned as one of ``fields`` can be
    brought to the type ``target`` by itself."""
    if any(field.pandas_dtype is not None for field in fields):
        return False
    if target.arrow_type is not None:
        return not pa.types.is_dictionary(target.arrow_type) and all(
            field.arrow_type == target.arrow_type for field in fields
        )
    if target.numpy_dtype is None or target.na_semantics != "nan":
        return False
    kinds = [_numpy_kind(field) for field in fields]
    if set(kinds) <= set("iuf"):
        return np.dtype(target.numpy_dtype).kind in "iuf"
    # (times of different units: their arrays decide the unit)
    return target.numpy_dtype.kind in "bmM" and all(
        field.numpy_dtype == target.numpy_dtype for field in fields
    )


def _numpy_kind(field: LazyDtype) -> str:
    """The kind of a column held in NumPy, else ``"O"``."""
    if (
        field.arrow_type is not None
        or field.numpy_dtype is None
        or field.na_semantics != "nan"
    ):
        return "O"
    return np.dtype(field.numpy_dtype).kind


def _in_type(arr: ArrayLike, field: LazyDtype) -> ArrayLike:
    """``arr`` in the planned type of the concatenation. (Floats stay floats: a
    division of whole numbers has infinities where a divisor is zero.)"""
    if (
        isinstance(arr, np.ndarray)
        and arr.dtype.kind in "iuf"
        and field.arrow_type is None
        and field.numpy_dtype is not None
        and (arr.dtype.kind != "f" or field.numpy_dtype.kind == "f")
    ):
        return arr.astype(field.numpy_dtype, copy=False)
    return arr


def _result_frame(plan: PhysicalPlan, context: ExecutionContext) -> DataFrame:
    """A plan run through the pipeline engine as a query of its own, as a
    frame over its columns in their own storage."""

    arrays = engine_entry.execute_plan(plan, context)
    fields = plan.output_schema.fields
    return frame_of_arrays(
        {name: array_to_pandas(arrays[name], field) for name, field in fields.items()}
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
    """Statistics over a time window of each row (see
    ``TimeRollingSpec``), computed by pandas' rolling kernels. Childless, as
    ``PhysicalAsofJoin`` is: a window needs the rows around it, in order."""

    input: PhysicalPlan
    spec: TimeRollingSpec
    schema: Schema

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
            f"{self.spec.length}, input={type(self.input).__name__})"
        )


def children_and_inner(node: PhysicalPlan) -> list[PhysicalPlan]:
    """The inputs of ``node``, a subplan with several readers opened up."""
    if isinstance(node, PhysicalCachedSubplan):
        return [node.inner]
    return node.children()
