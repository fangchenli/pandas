"""
Morsel-parallel pipeline execution (M3, lazy_dev/docs/ENGINE_DESIGN.md).

Stateless pipelines — chains of row-wise filters and projections over
in-memory sources — partition their input into ~128K-row morsels and run
the whole operator chain per morsel on worker threads started per call
(no shared pool or global thread budget yet). Workers
self-dispatch by claiming morsel indices from a per-pipeline cursor (the
passive-dispatcher pattern: no coordinator thread hands out work), and
results merge in sequence order, preserving the engine's stable row
order contract.

Safety: a pipeline is morsel-parallelizable only when every operator is
provably row-wise (``pandas.lazy.expr_props.is_row_wise``, an allowlist
that fails closed on unknown functions and node types). Anything order-
or whole-input-dependent — limits, aggregates, window/positional
functions (shift, diff, pct_change, cum_*, rolling_*, rank) — falls back
to the single-morsel path, which remains the universal default.

The GIL question was answered empirically before this module was built
(`lazy_dev/benchmarks/spike_morsel_scaling.py`): NumPy/Arrow kernels release
the GIL completely enough that thread scaling matches free-threaded
Python exactly; the ceilings are memory bandwidth and core asymmetry.
"""

from __future__ import annotations

import itertools
import threading
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    overload,
)

from pandas.lazy.cost import get_morsel_size
from pandas.lazy.ir import (
    Call,
)
from pandas.lazy.physical import (
    ExecutionContext,
    PhysicalFilter,
    PhysicalFusedPipeline,
    PhysicalMaterialize,
    PhysicalProject,
    PhysicalScan,
)
from pandas.lazy.threads import (
    in_context,
    thread_count,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from pandas.lazy.backends.types import ArrayDict, ArrayLike
    from pandas.lazy.engine.pipeline import Pipeline
    from pandas.lazy.ir import IRNode
    from pandas.lazy.physical.base import PhysicalPlan

# Tunables live in the cost model (pandas/lazy/cost.py, M2). Bound by
# ASSIGNMENT, not import-as-name: ruff's unused-import autofix silently
# stripped re-exported names here once (MIN_PARALLEL_ROWS is consumed
# by pipeline.py, invisible to this module's linting), breaking every
# physical collect. Assignments are strip-proof, tests can still
# monkeypatch this module's globals, and identity with cost.* holds.
from pandas.lazy import (
    cost as _cost,
)
from pandas.lazy import (
    expr_props as _expr_props,
)
from pandas.lazy.backends.convert import concat_parts

MIN_PARALLEL_ROWS = _cost.MIN_PARALLEL_ROWS
MAX_WORKERS = _cost.MAX_WORKERS

# Expression classification lives in pandas/lazy/expr_props.py and
# fails closed on unknown functions and node types. Re-exported here
# for the existing callers (fused conjunct masks, chain prefilters).
ORDER_SENSITIVE_FUNCTIONS = _expr_props.ORDER_SENSITIVE_FUNCTIONS


def expr_is_morsel_safe(ir: IRNode) -> bool:
    """True if an expression IR is row-wise (safe to apply per morsel)."""
    return _expr_props.is_row_wise(ir)


def _op_is_morsel_safe(op: PhysicalPlan) -> bool:
    if isinstance(op, PhysicalFilter):
        return expr_is_morsel_safe(op.predicate._ir)
    if isinstance(op, PhysicalProject):
        return all(expr_is_morsel_safe(e._ir) for e in op.exprs)
    if isinstance(op, PhysicalFusedPipeline):
        for fop in op.operations:
            if fop.op_type == "limit":
                return False
            if fop.op_type == "filter" and not expr_is_morsel_safe(fop.filter_ir):
                return False
            if fop.op_type == "project" and not all(
                expr_is_morsel_safe(e._ir) for e in fop.projection
            ):
                return False
        return True
    # Limit, Materialize, and anything unrecognized: single-morsel path
    return False


# Kernel classes that are compute-bound per byte and therefore gain
# from thread parallelism. Measured (June 2026, quiet Apple Silicon,
# 2M-8M rows): string chains win 1.32-1.43x at EVERY scale, while
# numeric elementwise chains lose ~0.5x at EVERY scale - a single
# thread already saturates memory bandwidth for arithmetic, and the
# same saturation explains the bare filter+select residual (0.87x)
# that M3 part 2's plumbing investigation could not. The gate is
# therefore kernel-CLASS, not op count: parallelize only chains that
# contain at least one compute-bound kernel. Extend this tuple as new
# kernel classes are measured (regex, date parsing are candidates).
#
# The Arrow string kernels now split their rows across threads themselves
# (``parallel_elementwise`` and the Cython searches in
# pandas/lazy/backends/arrow/core.py), which gives the same parallel
# compute without slicing, gathering and re-concatenating every column per
# morsel, and keeps a dense filter's mask deferred (TPC-H q13: 75 -> 60 ms
# off the morsel path). So no kernel class is routed here by default; the
# path stays for kernels that hold a thread but cannot split themselves.
_COMPUTE_BOUND_PREFIXES: tuple[str, ...] = ()


def _expr_has_compute_bound(ir: IRNode) -> bool:
    if (
        _COMPUTE_BOUND_PREFIXES
        and isinstance(ir, Call)
        and ir.function.startswith(_COMPUTE_BOUND_PREFIXES)
    ):
        return True
    children = _expr_props.child_nodes(ir) or ()
    return any(_expr_has_compute_bound(c) for c in children)


def _morsel_operators(pipeline: Pipeline) -> list[PhysicalPlan]:
    """The operators to run per morsel.

    A *trailing* ``PhysicalMaterialize`` is transparent to morsel
    parallelism: the node's only job is to consume its input and
    concatenate the batches (``PhysicalMaterialize.execute``), which is
    exactly what ``concat_morsel_results`` already does at the end of
    ``run_morsel_parallel`` — in stable sequence order. So running the
    compute-bound prefix in parallel and concatenating is identical to
    prefix→Materialize. Stripping it lets a compute-bound chain that feeds
    a breaker (join build side, aggregate input) parallelize instead of
    being forced single-threaded by the materialize boundary — e.g. TPC-H
    q13's regex filter feeding the left-join build (445→~165 ms at SF-3).

    Only a trailing Materialize is stripped; a non-trailing one (which
    should not occur — Materialize is a pipeline breaker) is left in place
    so the morsel-safety check still rejects the chain.
    """
    ops = pipeline.operators
    if ops and isinstance(ops[-1], PhysicalMaterialize):
        return ops[:-1]
    return list(ops)


def _chain_has_compute_bound(pipeline: Pipeline) -> bool:
    for op in _morsel_operators(pipeline):
        if isinstance(op, PhysicalFilter):
            if _expr_has_compute_bound(op.predicate._ir):
                return True
        elif isinstance(op, PhysicalProject):
            if any(_expr_has_compute_bound(e._ir) for e in op.exprs):
                return True
        elif isinstance(op, PhysicalFusedPipeline):
            for fop in op.operations:
                if fop.op_type == "filter" and _expr_has_compute_bound(fop.filter_ir):
                    return True
                if fop.op_type == "project" and any(
                    _expr_has_compute_bound(e._ir) for e in fop.projection
                ):
                    return True
    return False


def pipeline_is_morsel_parallel(pipeline: Pipeline) -> bool:
    """Can and should this pipeline's operator chain run morsel-parallel?

    Requires: an in-memory source (PhysicalScan or an upstream sink's
    materialized output — file scans become natural morsel sources in
    M6), every operator provably row-wise, and at least one
    compute-bound kernel in the chain (bandwidth-bound chains are
    saturated by a single thread; see _COMPUTE_BOUND_PREFIXES).
    """
    ops = _morsel_operators(pipeline)
    if not ops:
        return False
    if pipeline.source_node is not None and not isinstance(
        pipeline.source_node, PhysicalScan
    ):
        return False
    if not all(_op_is_morsel_safe(op) for op in ops):
        return False
    return _chain_has_compute_bound(pipeline)


def compile_chain(pipeline: Pipeline) -> list[Callable[..., Any]]:
    """Compile the operator chain into lean per-morsel appliers, once.

    Each applier is the node's existing arrays-level core method
    (``_filter_batch`` / ``_project_batch`` / ``_execute_fused`` — the
    same code ``execute()`` delegates to), bound once per pipeline.
    This removes the per-morsel ``dataclasses.replace`` + ``execute()``
    wrapper that M3's gate measured as the dominant serial fraction,
    with zero semantic divergence: it is literally the same logic.
    """
    appliers: list[Callable[..., Any]] = []
    for op in _morsel_operators(pipeline):
        if isinstance(op, PhysicalFusedPipeline):
            appliers.append(op._execute_fused)
        elif isinstance(op, PhysicalProject):
            appliers.append(op._project_batch)
        elif isinstance(op, PhysicalFilter):
            appliers.append(op._filter_batch)
        else:  # pragma: no cover - classifier admits only the above
            raise TypeError(f"non-morsel operator: {type(op).__name__}")
    return appliers


def _slice_arrays(arrays: ArrayDict, start: int, end: int) -> ArrayDict:
    return {name: arr[start:end] for name, arr in arrays.items()}


def _concat_column(parts: list[ArrayLike]) -> ArrayLike:
    """Concatenate one column's morsel results, storage-preserving."""

    return concat_parts(parts, "morsel_concat")


def concat_morsel_results(results: list[ArrayDict]) -> ArrayDict:
    """Merge per-morsel outputs in sequence order (stable row order)."""
    non_empty = [r for r in results if r and len(next(iter(r.values()))) > 0]
    if not non_empty:
        return results[0] if results else {}
    if len(non_empty) == 1:
        return non_empty[0]
    names = list(non_empty[0].keys())
    return {name: _concat_column([r[name] for r in non_empty]) for name in names}


@overload
def run_morsel_parallel(
    pipeline: Pipeline,
    arrays: ArrayDict,
    context: ExecutionContext,
    n_rows: int,
    return_batches: Literal[False] = ...,
) -> ArrayDict: ...


@overload
def run_morsel_parallel(
    pipeline: Pipeline,
    arrays: ArrayDict,
    context: ExecutionContext,
    n_rows: int,
    return_batches: Literal[True],
) -> list[ArrayDict]: ...


def run_morsel_parallel(
    pipeline: Pipeline,
    arrays: ArrayDict,
    context: ExecutionContext,
    n_rows: int,
    return_batches: bool = False,
) -> list[ArrayDict] | ArrayDict:
    """Run the pipeline's operator chain morsel-parallel over ``arrays``.

    Workers self-dispatch: each claims the next morsel index from a
    shared cursor (one small lock per claim — measured at ~1µs against
    multi-ms kernels in the scaling spike) and runs the entire chain on
    its morsel in a cloned context. Results land in a slot array and
    merge in sequence order.

    Each call starts its own ``min(MAX_WORKERS, cores, n_morsels)``
    threads; there is no process-wide pool or cross-operator thread
    budget yet (parallel-engine plan, phase 5).
    """

    morsel_size = get_morsel_size()
    n_morsels = (n_rows + morsel_size - 1) // morsel_size
    results: list[ArrayDict | None] = [None] * n_morsels
    claim = itertools.count()
    claim_lock = threading.Lock()
    errors: list[BaseException] = []

    # Compile the chain once; workers reuse the bound appliers.
    appliers = compile_chain(pipeline)

    def worker() -> None:
        ctx = context.clone_for_subplan()
        while not errors:
            with claim_lock:
                i = next(claim)
            if i >= n_morsels:
                return
            start = i * morsel_size
            end = min(start + morsel_size, n_rows)
            try:
                out = _slice_arrays(arrays, start, end)
                for apply_op in appliers:
                    out = apply_op(out, ctx)
                results[i] = out
            except BaseException as exc:  # propagate to caller
                errors.append(exc)
                return

    n_workers = min(thread_count(), n_morsels)
    threads = [
        threading.Thread(target=in_context(worker), name=f"lazy-morsel-{i}")
        for i in range(n_workers)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    if errors:
        raise errors[0]
    if return_batches:
        # G4 / streaming aggregation: hand the per-morsel results to the
        # consumer unconcatenated — the aggregate's streaming path
        # partial-aggregates them (on the calling thread, after the
        # workers finish) instead of paying a full-width materialization.
        return [r for r in results if r]
    return concat_morsel_results(results)  # type: ignore[arg-type]
