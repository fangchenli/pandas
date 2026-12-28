"""
Group-bys of Arrow batches: each batch is grouped by itself in Arrow (its rows
become a partial table), and the partial tables are grouped again.

For inputs that come in pieces (concats, the morsels of a pipeline), which are
not joined into one table then. (Within a memory budget: stream.py.)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas.lazy.backends import dispatch_kernel
from pandas.lazy.backends.convert import (
    get_array_backend,
    mask_nan_to_null,
    to_arrow,
)
from pandas.lazy.backends.types import (
    n_rows,
    slice_rows,
)
from pandas.lazy.ir import (
    Call,
    FieldRef,
    unaliased,
)
from pandas.lazy.naming import (
    fresh_name,
    fresh_names,
)
from pandas.lazy.physical.base import (
    SELECTION_COL,
    concat_batches,
    empty_schema_arrays,
)
from pandas.lazy.physical.groupby.acero import (
    FIRST_ROW,
    in_first_row_order,
)
from pandas.lazy.physical.groupby.partials import merged
from pandas.lazy.physical.groupby.reduce import _arrow_sum_in_eager_type

if TYPE_CHECKING:
    from collections.abc import (
        Iterable,
        Iterator,
    )

    from pandas.lazy.backends.types import (
        AggSpec,
        ArrayDict,
    )
    from pandas.lazy.physical.base import ExecutionContext
    from pandas.lazy.physical.groupby.aggregate import PhysicalHashAggregate

# Rows of a block that is grouped by itself
_BLOCK_ROWS = 2_000_000

# How the partial results of an aggregate are merged. (A mean is a sum and a
# count until the end; the others, such as a median, need all rows of a group.)
_MERGES = {
    "sum": "sum",
    "count": "sum",
    "min": "min",
    "max": "max",
    "first": "first",
    "last": "last",
}


def takes_batches(
    node: PhysicalHashAggregate, group_cols: list[str], agg_specs: list[AggSpec]
) -> bool:
    """Whether the group-by can be made of batches: its columns are all in
    Arrow and its aggregates can be merged. That needs less memory at its
    peak than joining the batches, and about twice the time to merge."""
    schema = node.input.output_schema
    if schema is not None and any(
        func != "count" and column in schema and schema[column].categorical is not None
        for _, column, func in agg_specs
    ):
        return False  # (Arrow has no first or last category)
    return (
        bool(group_cols)
        and all(func in _MERGES or func == "mean" for _, _, func in agg_specs)
        and node._schema_storage(group_cols, agg_specs) == "arrow"
    )


def takes_morsels(node: PhysicalHashAggregate) -> bool:
    """Whether a pipeline may hand ``node`` its morsels as they are, for
    ``takes_batches``. They are grouped on the calling thread after the
    workers finish."""
    if node.sorted_by:
        return False
    for expr in node.agg_exprs:
        ir = unaliased(expr._ir)
        if not (
            isinstance(ir, Call)
            and ir.is_aggregate
            and ir.args
            and isinstance(ir.args[0], FieldRef)
        ):
            return False
    return takes_batches(node, *node._keys_and_specs())


def group_batches(
    node: PhysicalHashAggregate,
    group_cols: list[str],
    agg_specs: list[AggSpec],
    context: ExecutionContext,
) -> ArrayDict:
    """The aggregates over the batches of ``node``'s input, the groups in the
    order of their first rows."""
    relevant = node._relevant_columns(group_cols, agg_specs)
    # helper columns, under names no input column, key or output has: each
    # mean's partial sum and count, and each group's first input row
    taken = {*relevant, *group_cols, *(out for out, _, _ in agg_specs)}
    partial = [spec for spec in agg_specs if spec[2] != "mean"]
    means: dict[str, tuple[str, str]] = {}
    for out, col, func in agg_specs:
        if func == "mean":
            total, count = fresh_names([f"__sum_{out}__", f"__count_{out}__"], taken)
            taken.update((total, count))
            means[out] = (total, count)
            partial += [(total, col, "sum"), (count, col, "count")]
    first_row = fresh_name(FIRST_ROW, taken)
    partial.append((first_row, first_row, "min"))

    tables: list[ArrayDict] = []
    types: dict[str, pa.DataType] = {}
    n_seen = 0
    for batch in _in_blocks(node.input.execute_batches(context), _BLOCK_ROWS):
        table = _batch_table(batch, relevant, first_row, n_seen)
        n_seen += n_rows(batch)
        types = types or {c: table.schema.field(c).type for c in relevant}
        tables.append(_grouped(table, group_cols, partial))
        # With about as many groups as rows, the merge groups nearly the full
        # input again (measured: q3's ~3M-group key regressed 1.07x). Batches
        # held in memory anyway are joined instead.
        if (
            len(tables) == 1
            and getattr(node.input, "batches", None) is not None
            and n_rows(tables[0]) * 2 > table.num_rows
        ):
            return _group_whole(node, group_cols, agg_specs, context)

    if not tables:
        empty = empty_schema_arrays(node.schema)
        result = {n: empty[n] for n in [*group_cols, *(out for out, _, _ in agg_specs)]}
        return node._place_group_keys(result, group_cols, context)
    filled = [t for t in tables if n_rows(t)]
    groups = (filled or tables)[0]
    if len(filled) > 1:
        groups = merged(
            concat_batches(filled, None),
            [(out, out, _MERGES.get(func, func)) for out, _, func in partial],
            lambda arrays, specs: _grouped(pa.table(arrays), group_cols, specs),
        )
    groups = in_first_row_order(pa.table(groups), first_row)
    result = {c: groups[c] for c in group_cols}
    for out, col, func in agg_specs:
        if func == "mean":
            total, count = (pc.cast(groups[n], pa.float64()) for n in means[out])
            result[out] = mask_nan_to_null(pc.divide(total, count))
        elif func == "sum":
            result[out] = _arrow_sum_in_eager_type(groups[out], types[col])
        else:
            result[out] = mask_nan_to_null(groups[out])
    return node._place_group_keys(result, group_cols, context)


def _grouped(
    table: pa.Table, group_cols: list[str], agg_specs: list[AggSpec]
) -> ArrayDict:
    """The aggregates of ``table``. The sum of missing values is 0, and
    missing where infinities of both signs met."""
    out = dispatch_kernel("group_by", "arrow", table, group_cols, agg_specs)
    arrays: ArrayDict = {n: out.column(n) for n in out.column_names}
    for name, _, func in agg_specs:
        if func == "sum":
            arrays[name] = mask_nan_to_null(pc.fill_null(arrays[name], 0))
    return arrays


def _group_whole(
    node: PhysicalHashAggregate,
    group_cols: list[str],
    agg_specs: list[AggSpec],
    context: ExecutionContext,
) -> ArrayDict:
    """The group-by of the batches joined into one table."""
    from pandas.lazy.physical.groupby.aggregate import relevant_storage

    arrays = node.input.execute(context)
    # (a deferred filter's mask is a selection there, never a data column)
    selection = arrays.pop(SELECTION_COL, None)
    relevant = node._relevant_columns(group_cols, agg_specs)
    backend = relevant_storage(
        {get_array_backend(arrays[c]) for c in relevant if c in arrays}
    )
    return node._execute_grouped_aggregation(
        arrays, group_cols, agg_specs, backend, context, selection
    )


def _batch_table(
    batch: ArrayDict, relevant: list[str], first_row: str, offset: int
) -> pa.Table:
    """The ``relevant`` columns of a batch as an Arrow table, with the rows'
    positions in the input as ``first_row``, a deferred filter applied.

    Batches are planned only for all-Arrow inputs (from the schema); a
    NumPy column here means the schema and the data disagree, so it is
    converted through the ledger, where tests flag it as a defect.
    """
    columns = {c: to_arrow(batch[c]) for c in relevant}
    rows = np.arange(offset, offset + n_rows(batch), dtype=np.int64)
    columns[first_row] = pa.array(rows)
    table = pa.table(columns)
    selection = batch.get(SELECTION_COL)
    if selection is not None:
        table = table.filter(pa.array(np.asarray(selection, dtype=bool)))
    return table


def _in_blocks(batches: Iterable[ArrayDict], size: int) -> Iterator[ArrayDict]:
    """``batches`` cut into blocks of exactly ``size`` rows.

    Parquet scanner batch boundaries vary run to run (readahead-dependent),
    so per-batch partial float sums were nondeterministic — measured at
    SF-300: 1.8M of 3M group sums differed between two identical runs,
    which broke TPC-H q15's ``total_revenue == max`` equality when its
    shared subquery was computed twice. Fixed block boundaries make the
    summation order a pure function of the row stream.
    """
    held: list[ArrayDict] = []
    n_held = 0
    for batch in batches:
        n, start = n_rows(batch) if batch else 0, 0
        while n_held + n - start >= size:
            stop = start + size - n_held
            yield concat_batches([*held, slice_rows(batch, start, stop)], None)
            held, n_held, start = [], 0, stop
        if start < n:
            held.append(slice_rows(batch, start, n))
            n_held += n - start
    if held:
        yield concat_batches(held, None)
