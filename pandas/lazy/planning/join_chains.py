"""What a join chain and the group-by above it are told of each other, so that each
column is gathered once, late, and only if it is read.
"""

from __future__ import annotations

import dataclasses
import itertools
from typing import Any

from pandas.lazy.engine.morsel.project import (
    partial_sums,
    projection_levels,
)
from pandas.lazy.expr import (
    Expr,
    col,
    extract_output_name,
)
from pandas.lazy.expr_props import is_row_wise
from pandas.lazy.ir import (
    Alias,
    FieldRef,
)
from pandas.lazy.optimize.utils import (
    counted_column,
    get_referenced_columns,
)
from pandas.lazy.physical.base import (
    PhysicalMaterialize,
    PhysicalPlan,
)
from pandas.lazy.physical.fused import (
    PhysicalFusedJoinAgg,
    PhysicalFusedPipeline,
    runs_on_dropped_rows,
)
from pandas.lazy.physical.groupby.aggregate import PhysicalHashAggregate
from pandas.lazy.physical.groupby.totals import MorselTotals
from pandas.lazy.physical.join.chain import PhysicalJoinChain
from pandas.lazy.physical.join.hash_join import PhysicalHashJoin
from pandas.lazy.physical.project_filter import PhysicalProject
from pandas.lazy.types import Schema
from pandas.lazy.walk import (
    each_node,
    reader_counts,
)


def mark_chain_prefilters(plan: PhysicalPlan) -> None:
    """Hand a fused pipeline's leading row-wise filter to the join chain
    right below it (``PhysicalJoinChain.prefilter``)."""
    for node in each_node(plan):
        if not isinstance(node, PhysicalFusedPipeline):
            continue
        chain = node.input
        if not isinstance(chain, PhysicalJoinChain) or chain.prefilter is not None:
            continue
        first = node.operations[0] if node.operations else None
        if first is None or first.op_type != "filter" or first.predicate is None:
            continue
        pred = first.predicate
        if not is_row_wise(pred._ir):
            continue
        if not get_referenced_columns(pred) <= set(chain.schema.names):
            continue
        node.input = dataclasses.replace(chain, prefilter=pred)


# An aggregate right above a join chain names the chain's outputs (off: the
# chain gathers every column).
_AGGREGATE_CHAIN_OUTPUTS = True


def mark_chain_outputs(plan: PhysicalPlan) -> None:
    """Tell a join or a chain of them which columns the projection right above it reads
    (``PhysicalJoinChain.outputs``), so its final gather skips the others.
    Applies under a ``PhysicalProject``, or a fused pipeline whose
    operations reach a projection (filters before it add their columns);
    any other consumer keeps every column."""
    for node in each_node(plan):
        chain = getattr(node, "input", None)
        owner: Any = node  # whichever node reads the chain as its ``input``
        if isinstance(node, PhysicalHashAggregate) and isinstance(
            chain, PhysicalMaterialize
        ):
            # an aggregate right above the chain reads its keys and inputs
            owner, chain = chain, chain.input
        if (
            not isinstance(chain, (PhysicalJoinChain, PhysicalHashJoin))
            or chain.outputs is not None
        ):
            continue
        needed: set[str] = set()
        if isinstance(node, PhysicalHashAggregate):
            if not _AGGREGATE_CHAIN_OUTPUTS or not node.group_by:
                continue
            for e in (*node.group_by, *node.agg_exprs):
                needed |= get_referenced_columns(e)
            needed |= set(node.dependent_keys or ())
        elif isinstance(node, PhysicalProject):
            for e in node.exprs:
                needed |= get_referenced_columns(e)
        elif isinstance(node, PhysicalFusedPipeline):
            projected = False
            for op in node.operations:
                if op.op_type == "filter" and op.predicate is not None:
                    needed |= get_referenced_columns(op.predicate)
                elif op.op_type == "project" and op.exprs:
                    for e in op.exprs:
                        needed |= get_referenced_columns(e)
                    projected = True
                    break
                else:
                    break
            if not projected:
                continue
        else:
            continue
        if isinstance(chain, PhysicalJoinChain) and chain.prefilter is not None:
            needed |= get_referenced_columns(chain.prefilter)
        if not needed or not needed <= set(chain.schema.names):
            continue
        owner.input = dataclasses.replace(chain, outputs=frozenset(needed))


# Numbers of the join chains that hand something to the aggregate above them
_CHAINS = itertools.count(1)


def mark_deferred_key_gathers(plan: PhysicalPlan) -> None:
    """Gather an aggregate's dependent keys after grouping: for each
    ``HashAggregate(dependent_keys) <- Materialize [<- Project] <- JoinChain``
    whose project (if any) passes those keys through unchanged, the chain leaves
    them ungathered and the aggregate takes them at each group's first row
    (q10: six customer/nation strings for 37k groups, not 115k rows)."""
    for node in each_node(plan):
        if not (isinstance(node, PhysicalHashAggregate) and node.dependent_keys):
            continue
        mat = node.input
        if not isinstance(mat, PhysicalMaterialize):
            continue
        proj = mat.input
        deps = set(node.dependent_keys)
        if any(get_referenced_columns(e) & deps for e in node.agg_exprs):
            continue
        if isinstance(proj, PhysicalJoinChain):
            # no projection in between
            if not proj.deferred and deps <= set(proj.schema.names):
                node.chain_number = next(_CHAINS)
                mat.input = dataclasses.replace(
                    proj, deferred=tuple(node.dependent_keys), number=node.chain_number
                )
                node.deferred_keys = True
            continue
        if not isinstance(proj, PhysicalProject):
            continue
        chain = proj.input
        if not isinstance(chain, PhysicalJoinChain) or chain.deferred:
            continue
        passthrough = {
            e._ir.name
            for e in proj.exprs
            if isinstance(e._ir, FieldRef) and e._ir.name in deps
        }
        if passthrough != deps or not deps <= set(chain.schema.names):
            continue
        # every other projection must not read the deferred columns
        rest = [
            e
            for e in proj.exprs
            if not (isinstance(e._ir, FieldRef) and e._ir.name in deps)
        ]
        if any(get_referenced_columns(e) & deps for e in rest):
            continue
        node.chain_number = next(_CHAINS)
        mat.input = dataclasses.replace(
            proj,
            input=dataclasses.replace(
                chain, deferred=tuple(node.dependent_keys), number=node.chain_number
            ),
            exprs=tuple(rest),
            schema=Schema(
                {n: t for n, t in proj.schema.fields.items() if n not in deps}
            ),
        )
        node.deferred_keys = True


def mark_coded_key_gathers(plan: PhysicalPlan) -> None:
    """Let a join chain hand string group keys to the aggregate above as
    int codes: for ``HashAggregate <- Materialize [<- projections] <-
    JoinChain``, a group key that is a chain column passed through the
    projections untouched (plain or renamed), and read by nothing else on
    the way, is listed in ``PhysicalJoinChain.coded`` and
    ``PhysicalHashAggregate.coded_keys``. Whether a column is actually
    coded is decided at run time (a string gathered for many more rows
    than its base has)."""

    def source_of(name: str, exprs: tuple[Expr, ...]) -> str | None:
        """The input column ``name`` passes through from, if no other
        expression of this projection reads that column."""
        src = None
        for e in exprs:
            ir = e._ir
            inner = ir.arg if isinstance(ir, Alias) else ir
            if extract_output_name(e) == name:
                if not isinstance(inner, FieldRef):
                    return None
                src = inner.name
        if src is None:
            return None
        for e in exprs:
            ir = e._ir
            inner = ir.arg if isinstance(ir, Alias) else ir
            passthrough = isinstance(inner, FieldRef) and inner.name == src
            if passthrough and extract_output_name(e) == name:
                continue
            if src in get_referenced_columns(e):
                return None
        return src

    for node in each_node(plan):
        if not (isinstance(node, PhysicalHashAggregate) and node.group_by):
            continue
        if node.coded_keys or not all(
            isinstance(e._ir, FieldRef) for e in node.group_by
        ):
            continue
        mat = node.input
        below = mat.input if isinstance(mat, PhysicalMaterialize) else None
        projections: list[Any] = []  # top-down
        chain: PhysicalPlan | None
        if isinstance(below, PhysicalProject):
            projections, chain = [below.exprs], below.input
        elif isinstance(below, PhysicalFusedPipeline):
            if not all(op.op_type == "project" for op in below.operations):
                continue
            projections = [op.exprs for op in reversed(below.operations)]
            chain = below.input
        else:
            chain = below
        if not isinstance(chain, PhysicalJoinChain) or chain.coded:
            continue
        chain_names = set(chain.schema.names)
        read_by_aggs: set[str] = set()
        for e in node.agg_exprs:
            read_by_aggs |= get_referenced_columns(e)
        blocked = set(chain.deferred) | set(node.dependent_keys)
        if chain.prefilter is not None:
            blocked |= get_referenced_columns(chain.prefilter)
        pairs = []
        for e in node.group_by:
            assert isinstance(e._ir, FieldRef)
            key = e._ir.name
            if key in read_by_aggs:
                continue
            src: str | None = key
            for exprs in projections:
                if src is None:
                    break
                src = source_of(src, exprs)
            if src is not None and src in chain_names and src not in blocked:
                pairs.append((key, src))
        if len({src for _, src in pairs}) != len(pairs) or not pairs:
            continue
        chain.coded = tuple(src for _, src in pairs)
        node.coded_keys = tuple(pairs)
        if not chain.number:
            chain.number = next(_CHAINS)
        node.chain_number = chain.number


def mark_chain_projections(plan: PhysicalPlan) -> None:
    """Tell a join chain the projections of the consumer right above it
    (``PhysicalJoinChain.projection``), so a chain run as morsel pipelines
    can compute them inside its morsels. Runs after every other pass that
    rewrites a chain or its consumer."""
    for node in each_node(plan):
        chain = getattr(node, "input", None)
        if not isinstance(chain, PhysicalJoinChain) or chain.projection:
            continue
        levels = projection_levels(node)
        if levels is not None:
            consumer: Any = node
            consumer.input = dataclasses.replace(chain, projection=levels)


def mark_table_keys(plan: PhysicalPlan) -> None:
    """Tell a join chain whose projection is read only by a grouped aggregate which
    of the outputs it groups by (``PhysicalJoinChain.group_keys``). Runs after
    ``mark_chain_partials``."""
    readers = reader_counts(plan)
    for node in each_node(plan):
        if not isinstance(node, PhysicalHashAggregate) or not node.group_by:
            continue
        if node.dependent_keys or not all(
            isinstance(e._ir, FieldRef) for e in node.group_by
        ):
            continue
        consumer: Any = node.input
        while isinstance(consumer, PhysicalMaterialize):
            if readers[id(consumer)] != 1:
                break
            consumer = consumer.input
        chain = getattr(consumer, "input", None)
        if (
            not isinstance(chain, PhysicalJoinChain)
            or not chain.projection
            or chain.partial is not None
            or chain.deferred
            or readers[id(consumer)] != 1
            or readers[id(chain)] != 1
        ):
            continue
        names = [extract_output_name(e) for e in node.group_by]
        # (counting a key counts the rows of the group: no group has a missing one)
        read = {
            name
            for e in node.agg_exprs
            if counted_column(e._ir) not in names
            for name in get_referenced_columns(e)
        }
        keys = tuple(name for name in names if name not in read)
        if len(keys) < 2 and not any(_may_be_dates(consumer, k) for k in keys):
            continue
        if not chain.number:
            chain.number = next(_CHAINS)
        chain.group_keys = keys
        node.table_keys = True
        node.chain_number = chain.number


def _may_be_dates(plan: PhysicalPlan, name: str) -> bool:
    """Whether the output ``name`` of ``plan`` may be a column of Python dates."""
    schema = plan.output_schema
    planned = None if schema is None else schema.fields.get(name)
    return planned is not None and planned.numpy_dtype == object


def mark_chain_partials(plan: PhysicalPlan) -> None:
    """Tell a join chain whose projection (``PhysicalJoinChain.projection``)
    is read only by a grouped aggregate made of sums, or by one without keys, to
    reduce its morsels for that aggregate (``PhysicalJoinChain.partial``). Runs after
    ``mark_chain_projections``."""

    readers = reader_counts(plan)
    for node in each_node(plan):
        if not isinstance(node, PhysicalHashAggregate):
            continue
        owner: Any = node
        while isinstance(owner.input, PhysicalMaterialize):
            if readers[id(owner.input)] != 1:
                break
            owner = owner.input
        consumer: Any = owner.input
        chain = getattr(consumer, "input", None)
        totals = MorselTotals.of(node)
        if totals is not None and isinstance(consumer, PhysicalJoinChain):
            # an aggregate without keys right above the joins
            if readers[id(consumer)] == 1 and not consumer.deferred:
                owner.input = dataclasses.replace(
                    consumer,
                    projection=(tuple(map(col, totals.columns)),),
                    picks=True,
                    partial=totals,
                )
                node.totals = totals
            continue
        if (
            not isinstance(chain, PhysicalJoinChain)
            or not chain.projection
            or chain.partial is not None
            or chain.deferred
            or readers[id(consumer)] != 1
            or readers[id(chain)] != 1
        ):
            continue
        spec = totals or partial_sums(node)
        if spec is not None:
            consumer.input = dataclasses.replace(chain, partial=spec)
            node.totals = totals


def _can_select_for_chain(fused: PhysicalFusedPipeline) -> bool:
    """Filters, then at most a projection of plain columns under their own
    names: the output is the input's columns at the rows kept. Every filter
    after the first must be row-wise, since it is evaluated on all rows."""

    ops = fused.operations
    if not ops or ops[0].op_type != "filter" or fused.defer_selection:
        return False
    n_filters = 0
    for op in ops:
        if op.op_type != "filter":
            break
        assert op.predicate is not None
        if n_filters and not runs_on_dropped_rows(
            op.predicate._ir, fused.input.output_schema
        ):
            return False
        n_filters += 1
    rest = ops[n_filters:]
    if not rest:
        return True
    if len(rest) > 1 or rest[0].op_type != "project" or not rest[0].exprs:
        return False
    return all(
        isinstance(e._ir, FieldRef) and e._ir.name == extract_output_name(e)
        for e in rest[0].exprs
    )


# Shared filters hand their consumers the kept rows (off: gathered columns).
_SHARED_SELECTION = True


def mark_shared_selection(inner: PhysicalPlan) -> None:
    """A filter several consumers share hands over its kept rows too
    (``shared_selection``): a join chain or an aggregate over a sorted key
    reads the columns in place, and ``PhysicalCachedSubplan.execute``
    gathers them once for any other consumer."""
    if (
        _SHARED_SELECTION
        and isinstance(inner, PhysicalFusedPipeline)
        and not inner.chain_selection
        and _can_select_for_chain(inner)
    ):
        inner.chain_selection = True
        inner.shared_selection = True


def mark_chain_selections(plan: PhysicalPlan) -> None:
    """Let a filter that feeds a join chain directly hand over its kept
    rows instead of gathered columns (``chain_selection``): the chain
    gathers the join key only and each payload column once, after the
    joins."""
    for node in each_node(plan):
        if isinstance(node, PhysicalJoinChain):
            for base in node.bases:
                if isinstance(base, PhysicalMaterialize):
                    # a pass-through over an already materialized input
                    base = base.input
                if isinstance(base, PhysicalFusedPipeline) and (
                    _can_select_for_chain(base)
                ):
                    base.chain_selection = True
        elif isinstance(node, PhysicalFusedJoinAgg):
            # The fused join-aggregate takes selections too. Its fallback
            # plan shares these inputs and cannot, so the node gets copies
            # of its own to mark.
            for side in ("left", "right"):
                base = getattr(node, side)
                wrapper = None
                if isinstance(base, PhysicalMaterialize):
                    wrapper, base = base, base.input
                if isinstance(base, PhysicalFusedPipeline) and (
                    _can_select_for_chain(base)
                ):
                    marked = dataclasses.replace(base)
                    marked.chain_selection = True
                    selecting: PhysicalPlan = marked
                    if wrapper is not None:
                        selecting = dataclasses.replace(wrapper, input=marked)
                    setattr(node, side, selecting)
