"""Neighbouring operators as one: filters with projections and limits, group-bys with
what is below them, joins with joins.
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import (
    TYPE_CHECKING,
    TypeGuard,
)

import numpy as np

from pandas.lazy.backends.types import is_text_type
from pandas.lazy.ir import (
    Alias,
    Call,
    FieldRef,
)
from pandas.lazy.physical.base import (
    PhysicalMaterialize,
    PhysicalPlan,
)
from pandas.lazy.physical.children import with_rewritten_children
from pandas.lazy.physical.fused import (
    FusedOperation,
    PhysicalFusedFilterAgg,
    PhysicalFusedJoinAgg,
    PhysicalFusedPipeline,
)
from pandas.lazy.physical.fused_translate import translate
from pandas.lazy.physical.groupby.aggregate import PhysicalHashAggregate
from pandas.lazy.physical.join import memory as join_memory
from pandas.lazy.physical.join.chain import PhysicalJoinChain
from pandas.lazy.physical.join.hash_join import PhysicalHashJoin
from pandas.lazy.physical.limit import PhysicalLimit
from pandas.lazy.physical.project_filter import (
    PhysicalFilter,
    PhysicalProject,
)
from pandas.lazy.physical.scan.csv import PhysicalCSVScan
from pandas.lazy.physical.scan.frame import PhysicalScan
from pandas.lazy.physical.scan.parquet import PhysicalParquetScan
from pandas.lazy.walk import each_node

if TYPE_CHECKING:
    from pandas.lazy.backends.budget import MemoryBudget
    from pandas.lazy.expr import Expr


def unwrapped(plan: PhysicalPlan) -> PhysicalPlan:
    """Look through the PhysicalMaterialize bookkeeping wrapper."""
    if isinstance(plan, PhysicalMaterialize):
        return plan.input
    return plan


def _has_limit(plan: PhysicalPlan) -> bool:
    if isinstance(plan, PhysicalFusedPipeline):
        return any(op.op_type == "limit" for op in plan.operations)
    return isinstance(plan, PhysicalLimit)


def _keep_every_row(operations: list[FusedOperation]) -> bool:
    """Whether each operation gives a row for a row, on any batch of them."""
    return all(op.op_type == "project" and op.is_row_wise for op in operations)


def below_picked_columns(plan: PhysicalPlan) -> PhysicalPlan:
    """``plan`` without steps on top that only leave out columns."""
    while True:
        if isinstance(plan, PhysicalProject):
            if not all(isinstance(expr._ir, FieldRef) for expr in plan.exprs):
                return plan
        elif not isinstance(plan, PhysicalMaterialize):
            return plan
        plan = plan.input


def fuse_filter_aggregates(plan: PhysicalPlan) -> PhysicalPlan:
    """Collapse ungrouped scan->filter/project->aggregate subtrees onto
    the fused single-pass Cython kernel (PhysicalFusedFilterAgg).

    Conservative: every predicate conjunct must be a numeric/datetime
    range over a source column and every aggregate must resolve
    (through the fused projections) to sum/sum-of-product/count/min/
    max/mean of source columns; anything else leaves the plan
    untouched. The original subtree rides along as runtime fallback.
    """
    plan = with_rewritten_children(plan, fuse_filter_aggregates)

    # Shape A: scan -> fused(filter/project) -> HashAggregate.
    if isinstance(plan, PhysicalHashAggregate):
        node = plan.input
        if isinstance(node, PhysicalMaterialize):
            node = node.input
        if not isinstance(node, PhysicalFusedPipeline):
            return plan
        if not isinstance(node.input, PhysicalScan):
            return plan
        spec = translate(node, plan)
        if spec is None:
            return plan
        return PhysicalFusedFilterAgg(
            scan=node.input,
            spec=spec,
            fallback=plan,
            schema=plan.output_schema,
        )

    # Shape B: scan -> fused(filter/project, ..., scalar-agg project).
    # An ungrouped `select(col.sum())` lowers to a reducing project at
    # the tail of the fused pipeline rather than a HashAggregate node, so
    # Shape A misses it and it falls to the row-compacting generic
    # pipeline (measured 5x slower than the kernel — see
    # lazy_dev/docs/MATERIALIZATION_EXPERIMENT.md). Peel the terminal aggregate
    # project off, reuse the same translator with a no-group shim.
    if isinstance(plan, PhysicalFusedPipeline) and isinstance(plan.input, PhysicalScan):
        ops = plan.operations
        if not ops or ops[-1].op_type != "project":
            return plan
        term_exprs = list(ops[-1].exprs or ())

        def _is_agg_expr(e: Expr) -> bool:
            ir = e._ir.arg if isinstance(e._ir, Alias) else e._ir
            return isinstance(ir, Call) and ir.is_aggregate

        if not term_exprs or not all(_is_agg_expr(e) for e in term_exprs):
            return plan
        prefix = dataclasses.replace(plan, operations=ops[:-1])
        shim = SimpleNamespace(group_by=[], agg_exprs=term_exprs)
        spec = translate(prefix, shim)
        if spec is None:
            return plan
        # a projection of aggregates broadcasts them to the filtered rows
        # (the eager select and the fallback pipeline both do)
        return PhysicalFusedFilterAgg(
            scan=plan.input,
            spec=spec,
            fallback=plan,
            schema=plan.output_schema,
            broadcast=True,
        )

    return plan


def _has_string_group_key(agg: PhysicalHashAggregate, join: PhysicalHashJoin) -> bool:
    """Whether a group key is a plain Arrow string column of the join."""
    fields = {**join.right.output_schema.fields}
    fields.update(join.left.output_schema.fields)
    for e in agg.group_by:
        dt = fields.get(e._ir.name) if isinstance(e._ir, FieldRef) else None
        at = getattr(dt, "arrow_type", None)
        if at is not None and is_text_type(at):
            return True
    return False


def _join_keys_integer(join: PhysicalHashJoin) -> bool:
    """Whether the join's key columns are int (packable by the kernel).

    Static gate so we only build a fused node for joins whose keys the
    Cython indexer can actually pack — string/datetime-keyed joins would
    always fall back at runtime (re-running the sides), a regression.
    """
    pairs = join.key_pairs()
    if len(pairs) not in (1, 2):
        return False
    lkeys, rkeys = zip(*pairs, strict=True)
    try:
        ls, rs = join.left.output_schema, join.right.output_schema
        for sch, keys in ((ls, lkeys), (rs, rkeys)):
            for k in keys:
                dt = getattr(sch[k], "numpy_dtype", None)
                if dt is None or dt.kind not in "iu" or dt == np.dtype("uint64"):
                    return False
    except (KeyError, AttributeError, TypeError):
        return False
    return True


def fuse_join_aggregates(plan: PhysicalPlan) -> PhysicalPlan:
    """Collapse ``HashAggregate(Materialize?(inner HashJoin))`` onto a
    single PhysicalFusedJoinAgg that gathers only the group/agg columns off
    the join indices, skipping the full-join materialization.

    Static gate: inner join with int keys feeding a non-empty group. The
    aggregate may be anything (re-run unchanged over the narrow input);
    runtime ``_build_narrow`` falls back if a referenced column cannot be
    resolved off one side. See PhysicalFusedJoinAgg /
    lazy_dev/docs/BUFFER_JOIN_AGG_PROBE.md.
    """
    plan = with_rewritten_children(plan, fuse_join_aggregates)

    if not isinstance(plan, PhysicalHashAggregate) or not plan.group_by:
        return plan
    node = below_picked_columns(plan.input)
    # a semi/anti join on one int key between the join and the group
    # only drops joined rows: the fused node applies it to the join's
    # row indices (q16: suppliers without complaints)
    reducer = reducer_join = None
    if (
        isinstance(node, PhysicalHashJoin)
        and node.how in ("semi", "anti")
        and _join_keys_integer(node)
        and len(node.key_pairs()) == 1
    ):
        inner = node.left
        if isinstance(inner, PhysicalMaterialize):
            inner = inner.input
        reducer, reducer_join, node = node.right, node, inner
    if not isinstance(node, PhysicalHashJoin) or node.how != "inner":
        return plan
    if not _join_keys_integer(node):
        return plan
    # Fused by default only where the plain plan loses: a semi/anti join
    # in between (it would gather every column twice), or a string
    # group key, which the fused node carries through the join as codes
    if reducer is None and not _has_string_group_key(plan, node):
        return plan

    return PhysicalFusedJoinAgg(
        left=node.left,
        right=node.right,
        join=node,
        agg=plan,
        fallback=plan,
        schema=plan.output_schema,
        reducer=reducer,
        reducer_join=reducer_join,
    )


def collapse_join_chains(
    plan: PhysicalPlan,
    memory_budget: int | str | MemoryBudget | None,
    alone: bool = False,
) -> PhysicalPlan:
    """Collapse left-deep trees of eligible inner joins into one
    PhysicalJoinChain breaker (late materialization — see that class).
    A join on its own becomes a chain of one step when its larger table
    is a file too big to read whole, which a chain can stream. With
    ``alone`` (after ``fuse_join_aggregates``, which takes some of them)
    also one that may read its keys in place.

    Statically eligible step: inner, single-key equi. Runtime gates
    (key dtypes, name overlap, spill/index contexts) live in the chain
    node, which degrades per step to the original join semantics.
    """

    reads_files = any(
        isinstance(node, (PhysicalParquetScan, PhysicalCSVScan))
        for node in each_node(plan)
    )

    def is_step(node: PhysicalPlan) -> TypeGuard[PhysicalHashJoin]:
        if not (isinstance(node, PhysicalHashJoin) and node.how == "inner"):
            return False
        pairs = node.key_pairs()
        if not pairs:
            return False
        # Steps on several keys collapse only when these are numbers or text (one
        # number at run time). Not floats where a file is read: that is done after
        # the joins below, at the keys that they leave (``engine/key_filters.py``),
        # or in batches. Other composite keys keep the nested joins.
        return (
            len(pairs) == 1
            or join_memory.lookup_keys(node)
            or (join_memory.number_keys(node) and not reads_files)
        )

    def taken_alone(join: PhysicalHashJoin) -> bool:
        if join_memory.fits_whole(join, memory_budget):
            return alone and join_memory.reads_keys_in_place(join)
        return join_memory.lookup_keys(join)

    def rewrite(node: PhysicalPlan) -> PhysicalPlan:
        inner = unwrapped(node)
        if is_step(inner) and (is_step(unwrapped(inner.left)) or taken_alone(inner)):
            # Collect the maximal left-deep chain bottom-up.
            steps: list[PhysicalHashJoin] = []
            cur = inner
            while is_step(cur):
                steps.append(cur)
                nxt = unwrapped(cur.left)
                if not is_step(nxt):
                    break
                cur = nxt
            steps.reverse()  # bottom-up
            bases = [rewrite(steps[0].left)] + [rewrite(s.right) for s in steps]
            chain = PhysicalJoinChain(
                bases=tuple(bases),
                steps=tuple(steps),
                schema=inner.output_schema,
                alone=alone and len(steps) == 1,
            )
            if isinstance(node, PhysicalMaterialize):
                return dataclasses.replace(node, input=chain)
            return chain
        return with_rewritten_children(node, rewrite)

    return rewrite(plan)


def fuse_operators(plan: PhysicalPlan) -> PhysicalPlan:
    """
    Apply operator fusion to optimize the physical plan.

    Detects chains of fuseable operators (Filter, Project, Limit) and
    combines them into single PhysicalFusedPipeline operators.

    Fusion Rules
    ------------
    1. Filter → Project: Fuse to evaluate predicate before expressions
    2. Project → Project: Combine into single projection
    3. Filter → Filter: Combine predicates (AND)
    4. Filter → Limit: Short-circuit when limit is reached
    5. Project → Limit: Fuse to stop early
    6. Any combination of above

    Fusion Boundaries
    -----------------
    Fusion stops at:
    - Pipeline breakers (Sort, Aggregate, Join, Distinct)
    - Materialize nodes
    - Scan nodes (fusion starts fresh after)

    Parameters
    ----------
    plan : PhysicalPlan
        The physical plan to optimize.

    Returns
    -------
    PhysicalPlan
        Optimized plan with fused operators.
    """
    # First, recursively apply fusion to children
    plan = with_rewritten_children(plan, fuse_operators)

    # Then check if this node can be fused with its input
    return _fused(plan)


def _fused(plan: PhysicalPlan) -> PhysicalPlan:
    """
    Try to fuse this plan node with its input(s) into a FusedPipeline.

    Only Filter, Project, and Limit can be fused.
    """
    # Check if this is a fuseable operator
    if not isinstance(plan, (PhysicalFilter, PhysicalProject, PhysicalLimit)):
        return plan

    # Don't fuse tail operations (offset=-1) or a skip
    if isinstance(plan, PhysicalLimit) and plan.offset != 0:
        return plan

    # Collect the chain of fuseable operations
    operations: list[FusedOperation] = []
    current: PhysicalPlan = plan
    base_input = None

    while True:
        if _has_limit(current) and not _keep_every_row(operations):
            # the limit counts the rows that reach it, so it has to see
            # all batches itself: a filter above it would hide rows from
            # the count, and a row index needs the limit's whole result
            base_input = current
            break

        if isinstance(current, PhysicalFilter):
            operations.append(
                FusedOperation(op_type="filter", predicate=current.predicate)
            )
            current = current.input

        elif isinstance(current, PhysicalProject):
            operations.append(FusedOperation(op_type="project", exprs=current.exprs))
            current = current.input

        elif isinstance(current, PhysicalLimit) and current.offset == 0:
            # Only fuse head() operations, not tail() or a skip
            operations.append(FusedOperation(op_type="limit", limit_n=current.n))
            current = current.input

        elif isinstance(current, PhysicalFusedPipeline):
            # Already fused - absorb its operations. They are stored
            # in execution (bottom-up) order, but this collection loop
            # builds a top-down list that is reversed at the end, so
            # they must be added reversed to survive that reversal.
            # (Getting this wrong made later projections drop columns
            # that earlier fused filters still referenced.)
            operations.extend(reversed(current.operations))
            current = current.input

        else:
            # Not fuseable - this is the base input
            base_input = current
            break

    # Reverse to get operations in execution order (bottom-up to top-down)
    operations.reverse()

    # A single FILTER always fuses: PhysicalFusedPipeline is what carries
    # morsel parallelism and prune-before-mask, so a bare PhysicalFilter
    # over a large input is ~15-20x slower than the same filter fused
    # (q15's shared filter: 691 vs 44 ms; q20's filter-on-join-output:
    # 929 ms bare). Single project/limit chains keep the no-benefit
    # exemption — they have no mask/prune work to parallelize.
    if len(operations) == 1 and operations[0].op_type == "filter":
        return PhysicalFusedPipeline(
            input=base_input,
            operations=tuple(operations),
            schema=plan.output_schema,
        )
    # If only one operation and no fusion benefit, return original
    if len(operations) == 1:
        return plan

    # Check if fusion is beneficial
    # At minimum we need: Filter+Project, Filter+Limit, or Project+Limit
    has_filter = any(op.op_type == "filter" for op in operations)
    has_project = any(op.op_type == "project" for op in operations)
    has_limit = any(op.op_type == "limit" for op in operations)

    # Fusion is beneficial if we have at least two different types
    # or multiple of the same type that can be combined
    beneficial = (
        (has_filter and has_project)
        or (has_filter and has_limit)
        or (has_project and has_limit)
        or sum(1 for op in operations if op.op_type == "filter") > 1
        or sum(1 for op in operations if op.op_type == "project") > 1
    )

    if not beneficial:
        return plan

    return PhysicalFusedPipeline(
        input=base_input,
        operations=tuple(operations),
        schema=plan.output_schema,
    )
