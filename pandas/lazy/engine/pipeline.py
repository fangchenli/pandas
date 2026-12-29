"""Run a physical plan as pipelines (lazy_dev/docs/ENGINE_DESIGN.md): compile it to
their graph (``graph``), decide how each runs (``decisions``) and run them one after
the other (``run``), the inputs of a join or concat side by side."""

from __future__ import annotations

import threading
from typing import (
    TYPE_CHECKING,
)

from pandas.lazy import engine_entry
from pandas.lazy.engine.batches import (
    note_batches,
    streams_out,
    warn_of_large_joins,
)
from pandas.lazy.engine.graph import (
    BatchSink,
    NodeSink,
    Pipeline,
    PipelineCompiler,
    PipelineGraph,
    Sink,
)
from pandas.lazy.engine.key_filters import (
    filter_by_keys,
    read_first,
    read_last,
)
from pandas.lazy.engine.run import run_pipeline
from pandas.lazy.engine.small_reads import start_small_reads
from pandas.lazy.physical import (
    ExecutionContext,
    PhysicalDistinct,
    PhysicalFusedPipeline,
    PhysicalHashAggregate,
    PhysicalMaterialize,
    PhysicalPlan,
    PhysicalProject,
    PhysicalScan,
    PhysicalSort,
    PhysicalTopK,
    fused,
)
from pandas.lazy.physical.base import (
    TiesSeen,
)
from pandas.lazy.physical.groupby.over_sort import over_sorts
from pandas.lazy.physical.join.chain import PhysicalJoinChain
from pandas.lazy.physical.join.hash_join import PhysicalHashJoin
from pandas.lazy.physical.reshape import (
    PhysicalCachedSubplan,
    children_and_inner,
)
from pandas.lazy.physical.sort.sort import sorts_in_parts
from pandas.lazy.threads import (
    INPUTS_PREFIX,
    shared_pool,
)
from pandas.lazy.walk import each_node

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

    from pandas.lazy.backends.types import ArrayDict
    from pandas.lazy.threads import LazyPool


# An input of a multi-input sink gets its own thread when it does real work
# over at least this many rows (see ``_subtree_rows``).
_CONCURRENT_INPUT_MIN_ROWS = 100_000


def _plan_rows(node: PhysicalPlan, counted: set[int]) -> int:
    """Rows of the largest scan that ``node``'s subtree does real work on;
    0 for a bare scan under projections, and for a shared subplan already
    counted for another input (it runs once; the other input waits)."""
    if isinstance(node, PhysicalCachedSubplan):
        if id(node.inner) in counted:
            return 0
        counted.add(id(node.inner))
        return _plan_rows(node.inner, counted) or _scan_rows(node.inner)
    if isinstance(node, PhysicalScan):
        return 0
    children = node.children()
    if isinstance(node, (PhysicalMaterialize, PhysicalProject)):
        return max((_plan_rows(c, counted) for c in children), default=0)
    rows = _scan_rows(node)
    return 0 if _is_left_to_chain(node, rows) else rows


def _is_left_to_chain(op: PhysicalPlan, rows: int) -> bool:
    """Whether ``op`` is a filter that the join chain above runs, over ``rows``."""
    return (
        isinstance(op, PhysicalFusedPipeline)
        and op.chain_selection
        and not op.shared_selection
        and rows >= fused._CHAIN_PENDING_MIN_ROWS
    )


def _scan_rows(node: PhysicalPlan) -> int:
    nodes = each_node(node, children_and_inner)
    return max((len(n.df) for n in nodes if isinstance(n, PhysicalScan)), default=0)


def _subtree_rows(
    feeder: Pipeline, producers: dict[int, list[Pipeline]], counted: set[int]
) -> int:
    """``_plan_rows`` over the pipelines that feed ``feeder``."""
    best = 0
    stack = [feeder]
    while stack:
        p = stack.pop()
        if p.source_sink is not None:
            stack.extend(producers.get(id(p.source_sink), []))
            if isinstance(p.source_sink, NodeSink):
                best = max(best, _scan_rows(p.source_sink.node))
        elif p.source_node is not None and p.operators:
            rows = _plan_rows(p.source_node, counted) or _scan_rows(p.source_node)
            if any(_works_on(op, rows) for op in p.operators):
                best = max(best, rows)
        elif p.source_node is not None:
            best = max(best, _plan_rows(p.source_node, counted))
    return best


def _works_on(op: PhysicalPlan, rows: int) -> bool:
    """Whether the operator ``op`` does real work over ``rows`` rows."""
    return not (
        isinstance(op, (PhysicalMaterialize, PhysicalProject))
        or _is_left_to_chain(op, rows)
    )


def _inputs_pool() -> LazyPool:
    """Threads for the inputs of multi-input sinks (see ``run_inputs``).
    They mostly wait on the pools their inputs use, so their number does
    not follow the thread count."""
    return shared_pool(INPUTS_PREFIX, workers=8)


class PipelineExecutor:
    """Run a PipelineGraph.

    Children close before parents during compilation, so graph order is
    topological: every pipeline's source sink is finalized before the
    pipeline runs. ``execute`` runs the graph either in that order on one
    thread, or (parallel-engine phase 1) by walking dependencies from the
    collect sink and running the independent input subtrees of each
    multi-input sink (join sides, concat parts) on their own threads.
    """

    def execute(self, graph: PipelineGraph, context: ExecutionContext) -> ArrayDict:
        note_batches(graph, context)
        warn_of_large_joins(graph, context)
        started = start_small_reads(graph, context)
        try:
            if _concurrent_pipelines_enabled(graph, context):
                self._execute_concurrent(graph, context)
            else:
                for pipeline in graph.pipelines:
                    run_pipeline(pipeline, context)
        finally:
            for scan in started:
                scan.stop_ahead()
        assert graph.collect_sink is not None
        return graph.collect_sink.finalize(context)

    def _execute_concurrent(
        self, graph: PipelineGraph, context: ExecutionContext
    ) -> None:
        """Dependency-driven execution with concurrent independent subtrees.

        Each subtree feeding one input of a multi-input sink runs in its
        own cloned context (index metadata, CSE cache and deferred columns
        start fresh, as for the isolated pipeline that already fed that
        input), so concurrent subtrees share no mutable execution state
        except the shared-subplan cache, which is per-key locked.
        """

        producers: dict[int, list[Pipeline]] = {}
        for p in graph.pipelines:
            producers.setdefault(id(p.sink), []).append(p)
        done: set[int] = set()
        done_lock = threading.Lock()

        def run_subtree(p: Pipeline, ctx: ExecutionContext) -> None:
            if p.source_sink is not None:
                run_inputs(p.source_sink, ctx)
            with done_lock:
                if p.pid in done:
                    return
                done.add(p.pid)
            run_pipeline(p, ctx)

        def run_inputs(sink: Sink, ctx: ExecutionContext) -> None:
            feeders = producers.get(id(sink), [])
            if len(feeders) <= 1:
                for f in feeders:
                    run_subtree(f, ctx)
                return
            first = read_first(feeders, sink, ctx)
            for f in first:
                run_subtree(f, ctx.clone_for_subplan())
            last = read_last(feeders, sink, ctx)
            run_side_by_side([f for f in feeders if f not in first + last], ctx)
            for f in last:
                assert isinstance(sink, NodeSink)
                filter_by_keys(f, sink, ctx)
                run_subtree(f, ctx.clone_for_subplan())

        def run_side_by_side(feeders: list[Pipeline], ctx: ExecutionContext) -> None:
            errors: list[BaseException] = []

            def side(f: Pipeline) -> None:
                try:
                    run_subtree(f, ctx.clone_for_subplan())
                except BaseException as exc:  # re-raised on the caller
                    errors.append(exc)

            # Only inputs with real work over many rows are worth a thread:
            # a bare scan or a small filter is Python glue, and two threads
            # of that only hand the GIL back and forth (q11, q14, q12 and
            # q13 were ~10% slower with every input on its own thread).
            counted: set[int] = set()
            heavy = [
                f
                for f in feeders
                if _subtree_rows(f, producers, counted) >= _CONCURRENT_INPUT_MIN_ROWS
            ]
            if len(heavy) < 2:
                for f in feeders:
                    side(f)
                    if errors:
                        raise errors[0]
                return
            # the first heavy input and the light ones run here, the other
            # heavy ones on a kept pool (starting a thread per input cost
            # ~0.2 ms each). An input the pool has not started by the time
            # this thread is free is taken back and run here, so a thread
            # never waits on a pool it occupies.
            pool = _inputs_pool()
            futures = [(f, pool.submit(side, f)) for f in heavy[1:]]
            side(heavy[0])
            for f in feeders:
                if not any(f is h for h in heavy):
                    side(f)
            for f, fut in reversed(futures):
                if fut.cancel():
                    side(f)
            for _, fut in futures:
                if not fut.cancelled():
                    fut.result()
            if errors:
                raise errors[0]

        terminal = [p for p in graph.pipelines if p.sink is graph.collect_sink]
        for p in terminal:
            run_subtree(p, context)
        # anything the walk did not reach (defensive) runs in graph order
        for p in graph.pipelines:
            if p.pid not in done:
                done.add(p.pid)
                run_pipeline(p, context)


def _concurrent_pipelines_enabled(
    graph: PipelineGraph, context: ExecutionContext
) -> bool:
    """Run independent pipeline subtrees concurrently? Off for spilling
    (the spill manager is not thread-safe) and for index preservation
    (index metadata flows through the shared context)."""
    try:
        import pandas as pd

        enabled = pd.get_option("compute.lazy.concurrent_pipelines")
    except (ImportError, KeyError, OSError):
        enabled = True
    return (
        bool(enabled)
        and len(graph.pipelines) > 2
        and not context.preserve_index
        and context._spill_config is None
        and context._spill_manager is None
    )


def write_as_pipelines(
    plan: PhysicalPlan, context: ExecutionContext, write: Callable[[ArrayDict], None]
) -> None:
    """Run ``plan`` and hand its result to ``write`` batch by batch
    (``BatchSink``). No sort checks for ties: rows already written could
    not be taken back."""
    from pandas.lazy.engine.decisions import annotate_decisions

    plan = over_sorts(plan, context)
    graph = annotate_decisions(
        PipelineCompiler().compile(plan), order_relaxed=context.order_relaxed
    )
    out = BatchSink(write)
    collect = graph.collect_sink
    for pipeline in graph.pipelines:
        if pipeline.sink is not collect:
            continue
        pipeline.sink = out
        source = pipeline.source_sink
        if (
            isinstance(source, NodeSink)
            and isinstance(source.node, PhysicalSort)
            and streams_out(pipeline)
            and sorts_in_parts(source.node)
        ):
            source.stream_out = True
            source.node.codes_out = all(
                isinstance(op, PhysicalMaterialize) for op in pipeline.operators
            )
    graph.collect_sink = out
    PipelineExecutor().execute(graph, context)


def execute_as_pipelines(
    plan: PhysicalPlan, context: ExecutionContext, any_order: bool = False
) -> ArrayDict:
    """Compile a physical plan to a pipeline graph and execute it. ``any_order``: the
    rows may come in any order, as with ``context.order_relaxed``."""
    from pandas.lazy.engine.decisions import annotate_decisions

    any_order = any_order or context.order_relaxed
    plan = over_sorts(plan, context)
    graph = annotate_decisions(
        PipelineCompiler().compile(plan),
        order_relaxed=any_order,
        check_ties=True,
    )
    try:
        return PipelineExecutor().execute(graph, context)
    except TiesSeen:
        pass
    # a sort found ties among rows whose order a join chain did not keep:
    # run again keeping it
    _keep_orders(plan)
    context.key_dictionaries.clear()
    context.deferred_columns.clear()
    context.table_keys.clear()
    graph = annotate_decisions(PipelineCompiler().compile(plan), any_order)
    return PipelineExecutor().execute(graph, context)


def _keep_orders(plan: PhysicalPlan) -> None:
    """Undo the decisions that let a join or a group-by drop its
    order for a sort that checks for ties (the decision layer then makes
    the others)."""
    for node in each_node(plan):
        if isinstance(node, (PhysicalSort, PhysicalTopK)):
            node.check_ties = False
            node.tie_sources = ()
        elif isinstance(node, PhysicalJoinChain):
            node.order_free = False
        elif isinstance(
            node, (PhysicalHashAggregate, PhysicalHashJoin, PhysicalDistinct)
        ):
            node.order_free = False
            node.order_dropped.seen = False
            node.ties_checked = False


def render_pipelines(plan: PhysicalPlan) -> str:
    """Render the pipeline graph for explain(physical=True)."""
    from pandas.lazy.engine.decisions import annotate_decisions

    return annotate_decisions(PipelineCompiler().compile(plan)).describe()


engine_entry.execute_plan = execute_as_pipelines
