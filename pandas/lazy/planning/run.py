"""Running a physical plan: its result as a frame, or handed on in batches."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa

from pandas.lazy.backends.budget import MemoryBudget
from pandas.lazy.backends.convert import arrays_to_dataframe
from pandas.lazy.backends.kept_memory import kept_memory
from pandas.lazy.backends.types import n_rows
from pandas.lazy.engine import (
    execute_as_pipelines,
    write_as_pipelines,
)
from pandas.lazy.physical.base import (
    ExecutionContext,
    PhysicalPlan,
    empty_schema_arrays,
)
from pandas.lazy.physical.distinct.distinct import PhysicalDistinct
from pandas.lazy.physical.groupby.aggregate import PhysicalHashAggregate
from pandas.lazy.physical.join.chain import PhysicalJoinChain
from pandas.lazy.physical.join.hash_join import PhysicalHashJoin
from pandas.lazy.physical.reshape import (
    PhysicalCachedSubplan,
    PhysicalConcat,
    PhysicalResetIndex,
    children_and_inner,
)
from pandas.lazy.physical.scan.frame import PhysicalScan
from pandas.lazy.physical.scan.parquet import PhysicalParquetScan
from pandas.lazy.physical.sort.sort import PhysicalSort
from pandas.lazy.physical.sort.top_k import PhysicalTopK
from pandas.lazy.physical.text_codes import as_text
from pandas.lazy.walk import each_node

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )

    from pandas import DataFrame
    from pandas.lazy.backends.types import ArrayDict
    from pandas.lazy.types import (
        LazyDtype,
        Schema,
    )


def execute_physical_plan(
    plan: PhysicalPlan,
    *,
    strict: bool = False,
    preserve_index: bool = False,
    order_relaxed: bool = False,
    memory_budget: int | str | MemoryBudget | None = None,
    types: dict[str, LazyDtype] | None = None,
) -> DataFrame:
    """
    Execute a physical plan and return the result.

    Parameters
    ----------
    plan : PhysicalPlan
        The physical plan to execute.
    strict : bool
        If True, fail on backend fallbacks.
    preserve_index : bool, default False
        If True, preserve the original DataFrame index.
    order_relaxed : bool, default False
        If True, the final output row order is unspecified, so no
        operator has to put its rows back in order.
    memory_budget : int, str, MemoryBudget or None, default None
        The bytes the query's operators may hold (see ``collect``).
    types : dict of str to LazyDtype or None, default None
        The types that the result has for columns that the plan holds in others
        (``with_arrow_dates``).

    Returns
    -------
    DataFrame
        The execution result.
    """

    budget = MemoryBudget.from_setting(memory_budget)
    context = ExecutionContext(
        strict=strict,
        preserve_index=preserve_index,
        source_index_read=preserve_index or _resets_index(plan),
        order_relaxed=order_relaxed,
        memory_budget=budget,
    )
    try:
        with kept_memory(budget):
            return _execute_in(plan, context, preserve_index, types or {})
    finally:
        if budget is not None and budget is not memory_budget:
            budget.close()


def _is_text(schema: Schema, name: str) -> bool:
    """Whether an Arrow dictionary in column ``name`` stands for text, not
    for a categorical."""
    dtype = schema[name].arrow_type if name in schema else None
    return dtype is None or not pa.types.is_dictionary(dtype)


def write_physical_plan(
    plan: PhysicalPlan,
    write: Callable[[DataFrame, ArrayDict, DataFrame | None], None],
    writes_to: str,
    *,
    strict: bool = False,
    memory_budget: int | str | MemoryBudget | None = None,
    types: dict[str, LazyDtype] | None = None,
) -> None:
    """Run a physical plan and hand its result to ``write`` as frames, a
    batch at a time, without the row index (``LazyFrame.sink_parquet``).
    ``writes_to``: see ``ExecutionContext``.

    Text columns that a sort carried as codes (physical/text_codes.py) are
    left out of the frame and handed over beside it, as Arrow dictionaries,
    with a frame of no rows that has all columns in their order and types.
    So are the dates that ``types`` has as objects (see ``execute_physical_plan``)."""
    budget = MemoryBudget.from_setting(memory_budget)
    context = ExecutionContext(
        strict=strict,
        source_index_read=_resets_index(plan),
        memory_budget=budget,
        writes_to=writes_to,
    )
    schema = result_schema(plan, types or {})

    def as_frame(arrays: ArrayDict) -> DataFrame:
        return arrays_to_dataframe(
            arrays,
            index_names=context.index_names,
            index_is_multi=context.index_is_multi,
            schema=schema,
            # (only read, to be written: no copies)
            materialized_output=True,
        )

    def frame(arrays: ArrayDict) -> None:
        coded = {
            name: arr
            for name, arr in arrays.items()
            if (isinstance(arr, pa.DictionaryArray) and _is_text(schema, name))
            or (
                types
                and name in types
                and not isinstance(arr, np.ndarray)
                and pa.types.is_date32(arr.type)
            )
        }
        if not coded:
            write(as_frame(arrays), {}, None)
            return
        none = {
            name: as_text(arr[:0])
            if name in coded and isinstance(arr, pa.DictionaryArray)
            else arr[:0]
            for name, arr in arrays.items()
        }
        rest = {name: arr for name, arr in arrays.items() if name not in coded}
        write(as_frame(rest), coded, as_frame(none))

    written = []

    def counted(arrays: ArrayDict) -> None:
        written.append(True)
        frame(arrays)

    try:
        with kept_memory(budget):
            write_as_pipelines(plan, context, counted)
        if not written:
            # no rows: the columns still have their types
            frame(empty_schema_arrays(plan.output_schema))
    finally:
        if budget is not None and budget is not memory_budget:
            budget.close()


def stream_physical_plan(
    plan: PhysicalPlan,
    give: Callable[[DataFrame], None],
    batch_size: int,
    *,
    strict: bool = False,
    preserve_index: bool = False,
    order_relaxed: bool = False,
    memory_budget: MemoryBudget | None = None,
    types: dict[str, LazyDtype] | None = None,
) -> None:
    """Run a physical plan and hand its result to ``give`` as frames of at most
    ``batch_size`` rows (``collect(streaming=True)``); one without rows if it has none.
    See ``execute_physical_plan`` for the others."""
    context = ExecutionContext(
        strict=strict,
        preserve_index=preserve_index,
        source_index_read=preserve_index or _resets_index(plan),
        order_relaxed=order_relaxed,
        memory_budget=memory_budget,
    )
    schema = result_schema(plan, types or {})
    given = False
    # (a batch without rows knows the categories, which the plan does not)
    nothing = empty_schema_arrays(plan.output_schema)

    def frames(arrays: ArrayDict) -> None:
        nonlocal given, nothing
        n = n_rows(arrays)
        if not n and arrays:
            nothing = arrays
        for start in range(0, n, batch_size):
            rows = {
                name: as_text(part)
                if isinstance(part, pa.DictionaryArray) and _is_text(schema, name)
                else part
                for name, arr in arrays.items()
                for part in (arr[start : start + batch_size],)
            }
            given = True
            give(as_frame(rows))

    def as_frame(arrays: ArrayDict) -> DataFrame:
        return arrays_to_dataframe(
            arrays,
            index_names=context.index_names,
            index_is_multi=context.index_is_multi,
            preserve_index=preserve_index or context.user_set_index,
            schema=schema,
        )

    with kept_memory(memory_budget):
        write_as_pipelines(plan, context, frames)
    if not given:
        give(as_frame(nothing))


def _execute_in(
    plan: PhysicalPlan,
    context: ExecutionContext,
    preserve_index: bool,
    types: dict[str, LazyDtype],
) -> DataFrame:

    # Execute through the pipeline engine (lazy_dev/docs/ENGINE_DESIGN.md, M1):
    # the plan compiles to an explicit pipeline graph; every node still
    # runs its own execute(), so behavior is identical to the previous
    # direct recursion.

    arrays = execute_as_pipelines(plan, context)

    # Convert ArrayDict back to DataFrame with proper index
    # Reconstruct index if preserve_index=True OR user explicitly called set_index()
    should_reconstruct_index = preserve_index or context.user_set_index
    # Pipeline breakers materialize their output columns with a fresh
    # take/aggregate, so the result can be assembled without the
    # block-consolidation copy. (Rows that all stay in place are handed
    # through; these columns are found by their memory.)
    materialized_output = isinstance(
        plan,
        (
            PhysicalSort,
            PhysicalHashAggregate,
            PhysicalDistinct,
            PhysicalTopK,
            PhysicalHashJoin,
            PhysicalJoinChain,
        ),
    ) or (
        # several inputs: every NumPy column is a fresh np.concatenate
        isinstance(plan, PhysicalConcat) and len(plan.inputs) > 1
    )
    return arrays_to_dataframe(
        arrays,
        index_names=context.index_names,
        index_is_multi=context.index_is_multi,
        preserve_index=should_reconstruct_index,
        schema=result_schema(plan, types),
        materialized_output=materialized_output,
        own_memory=_reads_files_once(plan),
        sources=_source_frames(plan) if materialized_output else (),
    )


def result_schema(plan: PhysicalPlan, types: dict[str, LazyDtype]) -> Schema:
    """The types of the result of ``plan``, some of them given by ``types``."""
    schema = plan.output_schema
    if not types:
        return schema
    return dataclasses.replace(schema, fields={**schema.fields, **types})


def _source_frames(plan: PhysicalPlan) -> Iterator[DataFrame]:
    """The frames in memory that ``plan`` reads."""
    for node in each_node(plan, children_and_inner):
        if isinstance(node, PhysicalScan):
            yield node.df


def _reads_files_once(plan: PhysicalPlan) -> bool:
    """Whether every column under ``plan`` is this query's own: read from a
    file, by one reader."""
    return not any(
        isinstance(node, (PhysicalScan, PhysicalCachedSubplan))
        or (isinstance(node, PhysicalParquetScan) and node.shared is not None)
        for node in each_node(plan)
    )


def _resets_index(plan: PhysicalPlan) -> bool:
    """Whether a reset_index in ``plan`` (shared subplans included) turns
    an index into a column."""
    nodes = each_node(plan, children_and_inner)
    return any(isinstance(node, PhysicalResetIndex) for node in nodes)
