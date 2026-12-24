"""
The decision pass over a compiled PipelineGraph (lazy_dev/docs/ENGINE_DESIGN.md).

It decides one thing: which joins may run on acero's parallel hash join,
because nothing after them can observe their row order
(``_plan_acero_joins``; ``collect(order="relaxed")`` widens that to joins
feeding the result). The rest is annotation for
``explain(physical=True)``: each pipeline's per-column storage (NumPy or
Arrow) and what its sink will do (a group-by's key and value storage, a
join's expected build side, a sort's input storage).

No backend is chosen here, nor anywhere else: storage decides, so each
kernel runs on the column as the data stores it and no column is converted
to reach one (lazy_dev/docs/STORAGE_DECIDES.md).
"""

from __future__ import annotations

from dataclasses import (
    dataclass,
    field,
)
from typing import TYPE_CHECKING

from pandas.lazy.engine.pipeline import (
    NodeSink,
    Pipeline,
    PipelineGraph,
)
from pandas.lazy.expr_props import (
    is_order_transparent,
    is_row_wise,
)
from pandas.lazy.ir import (
    Alias,
    Call,
    FieldRef,
    Literal,
)
from pandas.lazy.naming import (
    extract_output_name,
    renamed_column,
)
from pandas.lazy.physical import (
    PhysicalConcat,
    PhysicalDistinct,
    PhysicalFilter,
    PhysicalFusedJoinAgg,
    PhysicalFusedPipeline,
    PhysicalHashAggregate,
    PhysicalHashJoin,
    PhysicalJoinChain,
    PhysicalLimit,
    PhysicalMaterialize,
    PhysicalProject,
    PhysicalSort,
    PhysicalTopK,
    relevant_storage,
)

from pandas.lazy.physical.window_stream import has_windows

# Sorts and top-k are stable, so rows that tie on the sort keys keep their
# input order: such a sink hides its input's order only when its keys cannot
# tie, which is known when they cover a set of columns that identifies each
# input row (the group keys of an aggregate below it, or every column after
# a whole-row distinct). Aggregates and distinct emit groups in
# first-appearance order, so they qualify only when their own output order
# is unobservable (see output_order_unobservable).
_ORDER_FREE_SINKS = (
    PhysicalSort,
    PhysicalTopK,
)


def _keys_through_project(
    keys: frozenset[str], exprs: tuple[Expr, ...]
) -> frozenset[str] | None:
    """Row-identifying columns as named after a projection, or None when
    one of them is dropped or recomputed."""
    renamed: dict[str, str] = {}
    for e in exprs:
        pair = renamed_column(e)
        if pair is not None and pair[1] in keys:
            renamed.setdefault(pair[1], pair[0])
    if len(renamed) != len(keys):
        return None
    return frozenset(renamed.values())


def _keys_through_op(
    keys: frozenset[str] | None, op: PhysicalPlan
) -> frozenset[str] | None:
    """Row-identifying columns that survive a streaming operator (filters
    keep them; projections keep them only as bare columns)."""
    if keys is None:
        return None
    if isinstance(op, PhysicalProject):
        return _keys_through_project(keys, op.exprs)
    if isinstance(op, PhysicalFusedPipeline):
        for fop in op.operations:
            if fop.op_type == "project":
                assert fop.exprs is not None
                keys = _keys_through_project(keys, fop.exprs)
                if keys is None:
                    return None
        return keys
    if isinstance(op, (PhysicalFilter, PhysicalMaterialize)):
        return keys
    return None


def _constant_columns(operators: list[PhysicalPlan]) -> frozenset[str]:
    """Columns the last projection among ``operators`` sets to one value
    (a literal, or a column an earlier projection set to one)."""
    constant: frozenset[str] = frozenset()
    projections: list[tuple[Expr, ...]] = []
    for op in operators:
        if isinstance(op, PhysicalProject):
            projections.append(op.exprs)
        elif isinstance(op, PhysicalFusedPipeline):
            projections.extend(
                fop.projection for fop in op.operations if fop.op_type == "project"
            )
    for exprs in projections:
        made = set()
        for e in exprs:
            ir = e._ir
            if isinstance(ir, Alias):
                ir = ir.arg
            if isinstance(ir, Literal) or (
                isinstance(ir, FieldRef) and ir.name in constant
            ):
                made.add(extract_output_name(e))
        constant = frozenset(made)
    return constant


def _sort_cannot_tie(
    node: PhysicalSort | PhysicalTopK, keys: frozenset[str] | None
) -> bool:
    """True when the sort keys include columns that identify each row."""
    if keys is None:
        return False
    by = set()
    for e in node.by:
        pair = renamed_column(e)
        if pair is not None:
            by.add(pair[1])
    return keys <= by


if TYPE_CHECKING:
    from pandas.lazy.expr import Expr
    from pandas.lazy.ir import IRNode
    from pandas.lazy.physical.base import PhysicalPlan
    from pandas.lazy.types import Schema


@dataclass
class PipelineDecisions:
    """Planned execution properties of one pipeline."""

    # column name -> "arrow" | "numpy", from the pipeline's output schema
    column_backends: dict[str, str] = field(default_factory=dict)
    # sink algorithm/backend chosen at plan time, if any
    sink_decision: str | None = None

    def describe(self) -> str:
        backends = sorted(set(self.column_backends.values()))
        parts = [f"backends={'/'.join(backends) if backends else '?'}"]
        if self.sink_decision:
            parts.append(f"sink: {self.sink_decision}")
        return "; ".join(parts)


def _pipeline_output_schema(pipeline: Pipeline) -> Schema | None:
    """Schema of what this pipeline pushes into its sink."""
    if pipeline.operators:
        return pipeline.operators[-1].output_schema
    if pipeline.source_node is not None:
        return pipeline.source_node.output_schema
    if isinstance(pipeline.source_sink, NodeSink):
        return pipeline.source_sink.node.output_schema
    return None


def _expr_is_order_transparent(ir: IRNode) -> bool:
    """True if evaluating this expression cannot observe row order."""

    return is_order_transparent(ir)


def _op_is_order_transparent(op: PhysicalPlan) -> bool:
    """True if this streaming operator neither observes nor depends on
    its input's row order (limits observe it; window/cumulative
    expressions depend on it; plain filters and projects do not)."""
    if isinstance(op, PhysicalMaterialize):
        return True
    if isinstance(op, PhysicalLimit):
        return False
    if isinstance(op, PhysicalFilter):
        return _expr_is_order_transparent(op.predicate._ir)
    if isinstance(op, PhysicalFusedPipeline):
        for fop in op.operations:
            if fop.op_type == "limit":
                return False
            if fop.op_type == "filter" and not _expr_is_order_transparent(
                fop.filter_ir
            ):
                return False
            if fop.op_type == "project" and not all(
                _expr_is_order_transparent(e._ir) for e in fop.projection
            ):
                return False
        return True
    if isinstance(op, PhysicalProject):
        return all(_expr_is_order_transparent(e._ir) for e in op.exprs)
    return False  # unknown operator: assume it observes order


def _plan_groupby_backend(node: PhysicalHashAggregate, input_schema: Schema) -> str:
    """Storage of the aggregation's keys + value columns, from the schema.

    Storage decides at runtime too (PhysicalHashAggregate.execute); this is
    the plan-time view shown by explain: "arrow", "numpy" or "mixed".
    """
    relevant: set[str] = set()
    for expr in node.group_by:
        relevant.add(extract_output_name(expr))
    for expr in node.agg_exprs:
        ir = expr._ir
        if isinstance(ir, Alias):
            ir = ir.arg
        if isinstance(ir, Call):
            for arg in ir.args:
                if isinstance(arg, FieldRef):
                    relevant.add(arg.name)

    present = [name for name in relevant if name in input_schema]
    return relevant_storage({input_schema[name].storage_backend for name in present})


class DecisionLayer:
    """Annotate a PipelineGraph with planned execution decisions."""

    def annotate(
        self,
        graph: PipelineGraph,
        order_relaxed: bool = False,
        check_ties: bool = False,
    ) -> None:
        self._annotate_pipelines(graph)
        self._plan_acero_joins(
            graph, order_relaxed=order_relaxed, check_ties=check_ties
        )

    def _annotate_pipelines(self, graph: PipelineGraph) -> None:
        for pipeline in graph.pipelines:
            decisions = PipelineDecisions()

            schema = _pipeline_output_schema(pipeline)
            if schema is not None:
                decisions.column_backends = {
                    name: schema[name].storage_backend for name in schema.names
                }

            if isinstance(pipeline.sink, NodeSink):
                self._plan_sink(pipeline.sink, pipeline, decisions)

            pipeline.decisions = decisions

    def _plan_sink(
        self, sink: NodeSink, pipeline: Pipeline, decisions: PipelineDecisions
    ) -> None:
        node = sink.node

        if isinstance(node, PhysicalHashAggregate):
            input_schema = _pipeline_output_schema(pipeline)
            if input_schema is not None:
                planned = _plan_groupby_backend(node, input_schema)
                decisions.sink_decision = f"groupby[{planned}]"

        elif isinstance(node, PhysicalHashJoin):
            # Surface the build-side expectation from the node's existing
            # plan-time row estimates; the runtime re-check against actual
            # materialized sizes stays authoritative.
            left_est = node.left_rows_estimate
            right_est = node.right_rows_estimate
            if left_est is not None and right_est is not None:
                build = "right" if right_est <= left_est else "left"
                decisions.sink_decision = (
                    f"join[build={build}, est={left_est}x{right_est}]"
                )
            else:
                decisions.sink_decision = "join[build=runtime]"

        elif isinstance(node, (PhysicalSort, PhysicalTopK)):
            input_schema = _pipeline_output_schema(pipeline)
            if input_schema is not None and input_schema.names:
                backends = sorted(
                    {input_schema[n].storage_backend for n in input_schema.names}
                )
                kind = "topk" if isinstance(node, PhysicalTopK) else "sort"
                decisions.sink_decision = f"{kind}[{'/'.join(backends)}]"

    def _plan_acero_joins(
        self,
        graph: PipelineGraph,
        order_relaxed: bool = False,
        check_ties: bool = False,
    ) -> None:
        """Route order-free joins to acero's parallel hash join.

        Eligible when (a) the join's output feeds an order-insensitive
        sink — groupby/sort/topk/distinct do not observe input row
        order, so acero's nondeterministic output order is unobservable;
        (b) how is inner/left; (c) every key column is an integer or
        string with no nulls in either input's schema (pandas merge
        matches NaN==NaN and None==None; acero follows SQL and does
        not — excluding nullable/float keys keeps semantics identical).
        Measured at 10M x 1M ints: acero 160 ms vs indexer path 684 ms
        vs Polars ~700 ms. Joins whose order is observable (direct
        materialization) keep the eager-order-matching indexer path.

        When ``order_relaxed`` (collect(order="relaxed")), condition (a)
        widens: a join feeding the *terminal collect output* also counts
        as order-unobservable, since the user has opted out of the eager
        row-order contract for the final result. Intermediate
        order-dependent operators (shift/cum_*) still block routing —
        relaxed mode relaxes the output order, not computed values.

        With ``check_ties``, a join chain whose order only a sort or top-k
        further down could see, through ties of its keys, runs order-free
        too: the sort then checks that no two rows it orders tie
        (``check_ties`` on the node) and raises ``TiesSeen`` when two do,
        for the query to run again without (``execute_as_pipelines``).
        """
        # Pipeline whose source is a given sink (downstream walk), and
        # feeder schemas per sink slot.
        consumer_pipeline: dict[int, Pipeline] = {}
        feeder_schemas: dict[int, dict[int, Schema | None]] = {}
        for p in graph.pipelines:
            if p.source_sink is not None:
                consumer_pipeline[id(p.source_sink)] = p
            if isinstance(p.sink, NodeSink):
                feeder_schemas.setdefault(id(p.sink), {})[p.sink_slot] = (
                    _pipeline_output_schema(p)
                )

        for p in graph.pipelines:
            if has_windows(p.operators):
                p.hides_order = _sink_hides_order(consumer_pipeline, p, False) or (
                    order_relaxed and _sink_hides_order(consumer_pipeline, p, True)
                )
            sink = p.sink
            if not isinstance(sink, NodeSink):
                continue
            # Unobservable without relaxing → an order-free downstream
            # consumer (always safe). Only-when-relaxed → the terminal
            # output, gated on collect(order="relaxed").
            if (
                isinstance(sink.node, PhysicalHashJoin)
                and sink.node.how in ("left", "outer", "semi", "anti")
                and not sink.node.order_free
            ):
                self._plan_order(
                    consumer_pipeline, sink, sink.node, None, order_relaxed, check_ties
                )
            if isinstance(sink.node, PhysicalHashAggregate) and sink.node.group_by:
                keys = frozenset(extract_output_name(e) for e in sink.node.group_by)
                self._plan_order(
                    consumer_pipeline, sink, sink.node, keys, order_relaxed, check_ties
                )
                continue
            if isinstance(sink.node, PhysicalDistinct):
                # its first rows are those of its input, in any order
                names = sink.node.subset or sink.node.output_schema.names
                self._plan_order(
                    consumer_pipeline,
                    sink,
                    sink.node,
                    frozenset(names),
                    order_relaxed,
                    check_ties,
                )
                continue
            if isinstance(sink.node, PhysicalJoinChain):
                strict = output_order_unobservable(consumer_pipeline, sink, False)
                if strict or (
                    order_relaxed
                    and output_order_unobservable(consumer_pipeline, sink, True)
                ):
                    sink.node.order_free = True
                    if p.decisions is not None:
                        p.decisions.sink_decision = (
                            p.decisions.sink_decision or "join-chain"
                        ) + " -> order-free composition"
                    continue
                sorts: list[PhysicalSort | PhysicalTopK] = []
                if check_ties and output_order_unobservable(
                    consumer_pipeline, sink, False, ties=sorts
                ):
                    for sort in sorts:
                        sort.check_ties = True
                    sink.node.order_free = True
                    if p.decisions is not None:
                        p.decisions.sink_decision = (
                            p.decisions.sink_decision or "join-chain"
                        ) + " -> order-free composition (ties checked)"
                else:
                    # the order is seen: the chain may still run in the
                    # join engine's order and put its rows back
                    sink.node.restore_order = True
                continue
            node = sink.node
            if isinstance(node, PhysicalFusedJoinAgg):
                node.order_free = _aggregate_hides_order(
                    consumer_pipeline, sink, node.agg, order_relaxed
                )
                continue
            if not isinstance(node, PhysicalHashJoin):
                continue
            if node.planned_acero:  # already planned via the other feeder
                continue
            if node.how not in ("inner", "left"):
                continue
            strict = output_order_unobservable(consumer_pipeline, sink, False)
            if not strict and not (
                order_relaxed
                and output_order_unobservable(consumer_pipeline, sink, True)
            ):
                continue

            schemas = feeder_schemas.get(id(sink), {})
            left_schema, right_schema = schemas.get(0), schemas.get(1)
            if left_schema is None or right_schema is None:
                continue
            if node.on is not None:
                left_keys = right_keys = list(node.on)
            else:
                left_keys = list(node.left_on or ())
                right_keys = list(node.right_on or ())
            if _acero_keys_safe(left_schema, left_keys) and _acero_keys_safe(
                right_schema, right_keys
            ):
                node.planned_acero = True
                if p.decisions is not None:
                    reason = "order-free consumer" if strict else "order-relaxed"
                    p.decisions.sink_decision = (
                        p.decisions.sink_decision or "join"
                    ) + f" -> acero ({reason})"

    @staticmethod
    def _plan_order(
        consumer_pipeline: dict[int, Pipeline],
        sink: NodeSink,
        node: PhysicalHashAggregate | PhysicalHashJoin | PhysicalDistinct,
        keys: frozenset[str] | None,
        order_relaxed: bool,
        check_ties: bool,
    ) -> None:
        """Whether ``node``, ``sink``'s, may give its rows in another order
        (``order_free``): nobody sees it, or only sorts that check for ties
        if it did (the query then runs again in order if there are any).
        ``keys`` are columns that identify each of its rows."""
        node.order_free = output_order_unobservable(
            consumer_pipeline, sink, False, keys
        ) or (
            order_relaxed
            and output_order_unobservable(consumer_pipeline, sink, True, keys)
        )
        if node.order_free or not check_ties:
            return
        sorts: list[PhysicalSort | PhysicalTopK] = []
        if output_order_unobservable(consumer_pipeline, sink, False, keys, ties=sorts):
            for sort in sorts:
                sort.tie_sources = (*sort.tie_sources, node)
            node.order_free = True
            if isinstance(node, PhysicalHashJoin):
                node.ties_checked = True


def _aggregate_hides_order(
    consumer_pipeline: dict[int, Pipeline],
    sink: NodeSink,
    node: PhysicalHashAggregate,
    relaxed: bool,
    ties: list[PhysicalSort | PhysicalTopK] | None = None,
    constant: frozenset[str] = frozenset(),
) -> bool:
    """Whether nothing sees the order of the rows ``node`` (``sink``'s
    aggregate) groups. Its values do not depend on it (unless one is
    first/last), but group order is first appearance, so that has to be
    unobservable downstream too. ``constant``: columns of its input that
    hold one value."""
    if not all(
        _expr_is_order_transparent(e._ir) for e in (*node.group_by, *node.agg_exprs)
    ):
        return False
    keys = frozenset(extract_output_name(e) for e in node.group_by)
    if keys <= constant:
        return True  # one row
    return output_order_unobservable(consumer_pipeline, sink, relaxed, keys, ties)


def output_order_unobservable(
    consumer_pipeline: dict[int, Pipeline],
    sink: NodeSink,
    relaxed: bool,
    keys: frozenset[str] | None = None,
    ties: list[PhysicalSort | PhysicalTopK] | None = None,
) -> bool:
    """Walk downstream: is this sink's output row order observable?

    True when every operator between here and an order-free
    terminal sink is order-transparent (filters/projects/
    converts whose expressions contain no order-dependent
    function), recursing through downstream joins and concats
    whose own output order is likewise unobservable. When
    ``relaxed``, reaching the terminal collect output also
    counts as unobservable.

    ``consumer_pipeline`` maps a sink (by ``id``) to the pipeline that
    reads it. ``keys`` are columns known to identify each row of this sink's
    output (None when unknown): a stable sort hides its input's
    order only when its keys cover them. With ``ties`` (a list), a sort
    whose keys may tie also hides it, provided it checks that none do:
    such sorts are appended to ``ties``.
    """
    p = consumer_pipeline.get(id(sink))
    if p is None:
        return False  # no consumer pipeline (defensive): observable
    if not all(_op_is_order_transparent(op) for op in p.operators):
        return False
    for op in p.operators:
        keys = _keys_through_op(keys, op)
    return _sink_hides_order(consumer_pipeline, p, relaxed, keys, ties)


def _sink_hides_order(
    consumer_pipeline: dict[int, Pipeline],
    p: Pipeline,
    relaxed: bool,
    keys: frozenset[str] | None = None,
    ties: list[PhysicalSort | PhysicalTopK] | None = None,
) -> bool:
    """``output_order_unobservable`` for the rows that ``p`` hands its
    sink, of which ``keys`` identify each."""
    nxt = p.sink
    if isinstance(nxt, NodeSink):
        node = nxt.node
        if isinstance(node, PhysicalDistinct):
            if node.subset:
                # Keeps the first row of each subset value: which
                # row that is depends on the input's order.
                return False
            # Whole-row distinct: equal rows are interchangeable,
            # the output is in first-appearance order and every
            # column together identifies a row.
            names = frozenset(node.output_schema.names)
            return output_order_unobservable(
                consumer_pipeline, nxt, relaxed, names, ties
            )
        if isinstance(node, PhysicalHashAggregate):
            return _aggregate_hides_order(
                consumer_pipeline,
                nxt,
                node,
                relaxed,
                ties,
                _constant_columns(p.operators),
            )
        if isinstance(node, _ORDER_FREE_SINKS):
            if not all(_expr_is_order_transparent(e._ir) for e in node.by):
                return False  # a key like a running sum
            if _sort_cannot_tie(node, keys):
                return True
            # (the check computes the keys from the rows given)
            if ties is not None and all(is_row_wise(e._ir) for e in node.by):
                ties.append(node)
                return True
            # Tied rows keep their input order. Relaxed mode gives
            # that up as well when the sort feeds the result
            # directly (for a top-k: which of the tied rows are
            # kept).
            after = consumer_pipeline.get(id(nxt))
            return (
                relaxed
                and after is not None
                and not isinstance(after.sink, NodeSink)
                and all(_op_is_order_transparent(op) for op in after.operators)
            )
        if isinstance(nxt.node, (PhysicalHashJoin, PhysicalConcat, PhysicalJoinChain)):
            return output_order_unobservable(consumer_pipeline, nxt, relaxed, ties=ties)
        return False  # some other order-observing breaker
    # nxt is the terminal collect output. Under the eager
    # row-order contract this order is observable; collect(
    # order="relaxed") opts out, so the join may go to acero.
    return relaxed


def _acero_keys_safe(schema: Schema, names: list[str]) -> bool:
    """Whether acero matches these join keys exactly as pandas does: each
    is a non-nullable integer or string column of ``schema``."""
    for name in names:
        if name not in schema:
            return False
        dt = schema[name]
        if dt.nullable:
            return False
        if dt.category == "string":
            continue
        if dt.category == "numeric" and (
            dt.numpy_dtype is not None and dt.numpy_dtype.kind in ("i", "u")
        ):
            continue
        return False
    return True


def annotate_decisions(
    graph: PipelineGraph, order_relaxed: bool = False, check_ties: bool = False
) -> PipelineGraph:
    """Run the decision layer over a compiled graph (idempotent)."""
    DecisionLayer().annotate(graph, order_relaxed=order_relaxed, check_ties=check_ties)
    return graph
