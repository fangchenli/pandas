"""Filters on the results of a group-by, moved into it."""

from __future__ import annotations

import dataclasses

from pandas.lazy.expr import (
    Expr,
    extract_output_name,
)
from pandas.lazy.expr_props import is_row_wise
from pandas.lazy.ir import (
    Call,
    FieldRef,
    Literal as IRLiteral,
    unaliased,
)
from pandas.lazy.naming import renamed_column
from pandas.lazy.optimize.utils import get_referenced_columns
from pandas.lazy.physical.base import (
    PhysicalMaterialize,
    PhysicalPlan,
)
from pandas.lazy.physical.children import with_rewritten_children
from pandas.lazy.physical.fused import PhysicalFusedPipeline
from pandas.lazy.physical.groupby.aggregate import PhysicalHashAggregate
from pandas.lazy.physical.groupby.reduce import _CODED_DISTINCT_AGGS
from pandas.lazy.physical.groupby.sorted_keys import _HAVING_OPS
from pandas.lazy.physical.join.chain import PhysicalJoinChain
from pandas.lazy.planning.fusion import unwrapped

# A filter on a distinct count right above its aggregate runs inside the
# aggregate (off: the aggregate emits every group and the filter follows).
_GROUP_FILTERS = True


def _group_filter(node: PhysicalPlan) -> PhysicalPlan:
    """The aggregate with the filter of fused pipeline ``node`` moved into
    it (``PhysicalHashAggregate.having``), under what is left of the
    pipeline; ``node`` itself when the shape does not apply: a pipeline
    right above an aggregate of one key and one ``n_unique``, opening with
    a comparison of that count with an integer, or above one that takes its keys
    from their tables, opening with a condition on the aggregates."""
    if not (
        isinstance(node, PhysicalFusedPipeline)
        and isinstance(node.input, PhysicalHashAggregate)
        and node.operations
        and node.operations[0].op_type == "filter"
        and node.operations[0].predicate is not None
        and not node.defer_selection
        and not (node.shared_selection and len(node.operations) > 1)
    ):
        # (``chain_selection``, a join chain taking the filter's kept rows
        # in place of gathered columns, has nothing left to save: the
        # aggregate writes the kept groups only)
        return node
    agg = node.input
    test = node.operations[0].filter_ir
    if agg.table_keys and agg.having is None:
        outputs = {extract_output_name(e) for e in agg.agg_exprs}
        if not is_row_wise(test) or not get_referenced_columns(Expr(test)) <= outputs:
            return node
        return _with_group_filter(node, agg)
    if (
        node.shared_selection
        or agg.having is not None
        or len(agg.group_by) != 1
        or len(agg.agg_exprs) != 1
        or agg.dependent_keys
        or agg.deferred_keys
        or agg.coded_keys
    ):
        return node

    out_name = extract_output_name(agg.agg_exprs[0])
    agg_ir = unaliased(agg.agg_exprs[0]._ir)
    if not (
        isinstance(agg_ir, Call)
        and agg_ir.is_aggregate
        and agg_ir.function in _CODED_DISTINCT_AGGS
        and isinstance(test, Call)
        and test.function in _HAVING_OPS
        and not test.kwargs
        and len(test.args) == 2
        and isinstance(test.args[0], FieldRef)
        and test.args[0].name == out_name
        and isinstance(test.args[1], IRLiteral)
        and type(test.args[1].value) is int
    ):
        return node
    return _with_group_filter(node, agg)


def _with_group_filter(
    node: PhysicalFusedPipeline, agg: PhysicalHashAggregate
) -> PhysicalPlan:
    filtered = dataclasses.replace(agg, having=node.operations[0].predicate)
    rest = node.operations[1:]
    if not rest:
        return filtered
    return dataclasses.replace(node, input=filtered, operations=rest)


def _below_selection_of_keys(node: PhysicalPlan) -> PhysicalPlan:
    """The aggregate below a pipeline that only drops the aggregates' outputs, or else
    ``node``."""
    if not (
        isinstance(node, PhysicalFusedPipeline)
        and isinstance(node.input, PhysicalHashAggregate)
        and [op.op_type for op in node.operations] == ["project"]
        and not node.defer_selection
        and not node.shared_selection
    ):
        return node
    keys = [extract_output_name(key) for key in node.input.group_by]
    columns = [renamed_column(e) for e in node.operations[0].projection]
    return node.input if columns == [(key, key) for key in keys] else node


def push_group_filters(plan: PhysicalPlan) -> PhysicalPlan:
    """Move a filter on a distinct count into the aggregate below it
    (``_group_filter``), and tell such an aggregate that builds a side of a
    join chain when the chain reads only its key
    (``PhysicalHashAggregate.keys_only``): it then writes one key per kept
    group and nothing else (TPC-H q21: two aggregates of one group per
    order that only say which orders stay)."""
    if not _GROUP_FILTERS:
        return plan

    def rewrite(node: PhysicalPlan) -> PhysicalPlan:
        node = _group_filter(with_rewritten_children(node, rewrite))
        if (
            not isinstance(node, PhysicalJoinChain)
            or node.outputs is None
            or node.projection
            or node.partial is not None
        ):
            return node
        read = set(node.outputs) | set(node.deferred) | set(node.coded)
        if node.prefilter is not None:
            read |= get_referenced_columns(node.prefilter)
        for step in node.steps:
            for names in (step.on, step.left_on, step.right_on):
                read |= set(names or ())
        bases = []
        for base in node.bases:
            agg = _below_selection_of_keys(unwrapped(base))
            if (
                isinstance(agg, PhysicalHashAggregate)
                and agg.having is not None
                and not agg.keys_only
                and not ({extract_output_name(e) for e in agg.agg_exprs} & read)
            ):
                agg = dataclasses.replace(agg, keys_only=True)
                base = (
                    dataclasses.replace(base, input=agg)
                    if isinstance(base, PhysicalMaterialize)
                    else agg
                )
            bases.append(base)
        if all(n is o for n, o in zip(bases, node.bases, strict=True)):
            return node
        return dataclasses.replace(node, bases=tuple(bases))

    return rewrite(plan)
