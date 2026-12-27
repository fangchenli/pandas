"""What group-bys and scans are told of the rows that a filter or a top-k drops."""

from __future__ import annotations

import itertools
from typing import Any

from pandas.lazy.expr import extract_output_name
from pandas.lazy.expr_props import is_row_wise
from pandas.lazy.ir import (
    Alias,
    FieldRef,
    Literal as IRLiteral,
)
from pandas.lazy.naming import renamed_column
from pandas.lazy.optimize.utils import (
    counted_column,
    get_referenced_columns,
)
from pandas.lazy.physical.base import (
    PhysicalMaterialize,
    PhysicalPlan,
)
from pandas.lazy.physical.fused import (
    PhysicalFusedFilterAgg,
    PhysicalFusedPipeline,
    blanked_text_parts,
    projected_schema,
    runs_on_dropped_rows,
)
from pandas.lazy.physical.groupby.aggregate import PhysicalHashAggregate
from pandas.lazy.physical.groupby.top_groups import TopGroups
from pandas.lazy.physical.project_filter import (
    PhysicalFilter,
    PhysicalProject,
)
from pandas.lazy.physical.scan.parquet import PhysicalParquetScan
from pandas.lazy.walk import each_node


def _can_defer_selection(fused: Any) -> bool:
    """A filter's mask may travel past the rest of the pipeline only when
    every projection (and later predicate) after the first filter is
    row-wise: a deferred filter evaluates those on the unselected rows
    too, which changes order-, window- or whole-input-dependent results
    (shift, ``x - x.mean()``). Nor may a dropped row make one fail."""

    ops = fused.operations
    if any(op.op_type == "limit" for op in ops):
        return False
    filtered = False
    schema = fused.input.output_schema
    for op in ops:
        if op.op_type == "filter":
            if filtered and not runs_on_dropped_rows(op.predicate._ir, schema):
                return False
            filtered = True
        elif op.op_type == "project":
            if filtered and not all(
                runs_on_dropped_rows(e._ir, schema) for e in op.exprs
            ):
                return False
            schema = projected_schema(op.exprs, schema)
    return filtered


def _and_fallback(node: PhysicalPlan) -> list[PhysicalPlan]:
    """The inputs of ``node``, and the plan it runs if its single pass does not
    apply."""
    more = [node.fallback] if isinstance(node, PhysicalFusedFilterAgg) else []
    return [*node.children(), *more]


def mark_deferred_selections(plan: PhysicalPlan) -> None:
    """Let a filter feeding a grouped aggregate pass its row mask through
    instead of gathering the kept rows: set ``defer_selection`` on each
    ``HashAggregate <- Materialize <- FusedPipeline`` whose pipeline filters
    and has no limit. The aggregate's coded group-by drops unselected rows
    itself (and any other path gathers them first)."""
    for node in each_node(plan, _and_fallback):
        if isinstance(node, PhysicalHashAggregate) and (
            node.group_by or _only_counts(node)
        ):
            mat = node.input
            fused = mat.input if isinstance(mat, PhysicalMaterialize) else None
            if isinstance(fused, PhysicalFusedPipeline):
                if _can_defer_selection(fused):
                    fused.defer_selection = True
                    fused.selection_reads = frozenset(
                        {extract_output_name(k) for k in node.group_by}
                        | {
                            c
                            for e in (*node.group_by, *node.agg_exprs)
                            for c in get_referenced_columns(e)
                        }
                    )
                    # a whole-input count of rows that may not be missing
                    # counts the mask: no gather, no row numbers
                    fused.defer_sparse_selection = not node.group_by or (
                        _groups_text_in_place(fused, node)
                    )
                    if fused.defer_sparse_selection and node.group_by:
                        fused.blanked_text = _blanked_text_keys(fused, node)


def _blanked_text_keys(
    fused: PhysicalFusedPipeline, aggregate: PhysicalHashAggregate
) -> frozenset[str]:
    """Group keys made by the pipeline's last operation, a projection, as
    ``when(cond).then(text).otherwise("")`` with ``cond`` row-wise and read
    by nothing else: the pipeline may hand them on unbuilt
    (``PhysicalFusedPipeline.blanked_text``)."""
    if not fused.operations or fused.operations[-1].op_type != "project":
        return frozenset()
    keys = {extract_output_name(k) for k in aggregate.group_by}
    read = {
        name for expr in aggregate.agg_exprs for name in get_referenced_columns(expr)
    }
    found = set()
    for expr in fused.operations[-1].exprs or ():
        name = extract_output_name(expr)
        parts = blanked_text_parts(expr._ir)
        if (
            parts is not None
            and name in keys
            and name not in read
            and is_row_wise(parts[0])
        ):
            found.add(name)
    return frozenset(found)


def _only_counts(aggregate: PhysicalHashAggregate) -> bool:
    """Whether every output of ``aggregate`` is ``count`` of a column."""
    return bool(aggregate.agg_exprs) and all(
        counted_column(expr._ir) is not None for expr in aggregate.agg_exprs
    )


def _groups_text_in_place(
    fused: PhysicalFusedPipeline, aggregate: PhysicalHashAggregate
) -> bool:
    """Whether a deferred filter may hand on a sparse mask too: the
    aggregate groups by a text column and everything after the first filter
    is a filter, plain columns (renamed or not) or a constant (a row count
    of captured code counts one), so the unselected rows cost the pipeline
    nothing (the aggregate hashes the kept strings in place). Group keys of
    the last projection may also be ``when(cond).then(text).otherwise("")``
    (``_blanked_text_keys``)."""
    filtered = False
    blankable = _blanked_text_keys(fused, aggregate)
    last = len(fused.operations) - 1
    for i, op in enumerate(fused.operations):
        if op.op_type == "filter":
            filtered = True
        elif filtered and op.op_type == "project":
            for e in op.exprs or ():
                node = e._ir.arg if isinstance(e._ir, Alias) else e._ir
                if renamed_column(e) is not None or isinstance(node, IRLiteral):
                    continue
                if i == last and extract_output_name(e) in blankable:
                    continue
                return False
    schema = fused.schema
    if schema is None:
        return False
    for key in aggregate.group_by:
        dtype = schema.fields.get(extract_output_name(key))
        if dtype is not None and dtype.is_string():
            return True
    return False


def hand_top_to_aggregate(
    plan: PhysicalPlan, by: list[str], descending: bool, k: int
) -> None:
    """Tell a group-by under a top-k which groups survive it
    (``PhysicalHashAggregate.top_groups``): the first of ``by`` is one of its
    aggregates, the others are group keys, in ascending order. Or under a limit
    (nothing in ``by``). Through projections that keep the columns of ``by``
    and read no other rows, and not through a filter of the groups
    (``having``) or onto a group key alone."""
    while by:
        if isinstance(plan, PhysicalProject):
            steps = [plan.exprs]
        elif isinstance(plan, PhysicalFusedPipeline):
            steps = [op.exprs or () for op in reversed(plan.operations)]
        else:
            break
        for exprs in steps:  # (a filter or limit has none)
            read: dict[str, str | None] = {}
            for expr in exprs:
                node = expr._ir.arg if isinstance(expr._ir, Alias) else expr._ir
                if isinstance(node, FieldRef):
                    read[extract_output_name(expr)] = node.name
                elif isinstance(node, IRLiteral):
                    read[extract_output_name(expr)] = None  # settles no tie
                elif not is_row_wise(node):
                    return
            if not read.keys() >= set(by):
                return
            if read[by[0]] is None:
                return
            by = [name for name in map(read.get, by) if name is not None]
        plan = plan.input
    if not isinstance(plan, PhysicalHashAggregate) or plan.having is not None:
        return
    first = by[0] if by else None
    if first is not None and first not in map(extract_output_name, plan.agg_exprs):
        return
    keys = {extract_output_name(e) for e in plan.group_by}
    ties = tuple(itertools.takewhile(keys.__contains__, by[1:]))
    if len(by) > 1 and not ties:
        return
    plan.top_groups = TopGroups(first, descending, k, ties)


def mark_rows_dropped_above(plan: PhysicalPlan) -> None:
    """Tell a Parquet scan under a top-k (through projections and filters)
    that most of its rows are dropped above it, so its columns the predicate
    does not read may be read late (``PhysicalParquetScan.top_k_above``)."""
    while isinstance(plan, (PhysicalProject, PhysicalFilter)):
        plan = plan.input
    if isinstance(plan, PhysicalParquetScan):
        plan.top_k_above = True
