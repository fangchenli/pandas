"""
Projections evaluated inside a morsel pipeline.

A join chain's consumer is usually a projection: arithmetic over a few of
the joined columns next to columns passed through unchanged. Run after the
chain, the projection needs its inputs gathered for every output row first,
by one gather per column, and then computes on arrays far larger than the
cache. Inside the pipeline each morsel gathers the inputs for its own
surviving rows and computes on them while they are in the cache, on the
worker that owns the morsel; only columns passed through are gathered at
the end.

``plan_projection`` splits the projection's outputs into those two kinds.
The chain then returns the projection's finished output (``Projected``),
which the projection node above recognizes and hands on.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from pandas.compat._optional import import_optional_dependency

if TYPE_CHECKING:
    from pandas.lazy.backends.types import ArrayDict

pa = import_optional_dependency("pyarrow")


class Projected(dict):
    """The finished output of the projection ``levels`` (see
    ``projection_levels``), handed over by the operator below it."""

    levels: tuple = ()


def projection_levels(node) -> tuple | None:
    """The projections ``node`` applies, innermost first, as
    ``((exprs, backend), ...)``; None when ``node`` is not a plain
    projection (or a fused run of projections)."""
    from pandas.lazy.physical.fused import PhysicalFusedPipeline
    from pandas.lazy.physical.project_filter import PhysicalProject

    if isinstance(node, PhysicalProject):
        return ((node.exprs, node.backend),)
    if isinstance(node, PhysicalFusedPipeline):
        if node.defer_selection or node.chain_selection or not node.operations:
            return None
        if any(op.op_type != "project" or not op.exprs for op in node.operations):
            return None
        return tuple((op.exprs, "auto") for op in node.operations)
    return None


def same_levels(a, b) -> bool:
    return (
        a is not None
        and b is not None
        and len(a) == len(b)
        and all(x[0] is y[0] for x, y in zip(a, b, strict=True))
    )


def take_finished(node, arrays) -> ArrayDict | None:
    """``arrays`` as ``node``'s output when it is the ``Projected`` result
    of exactly ``node``'s projections; None for ordinary input."""
    if not isinstance(arrays, Projected):
        return None
    if not same_levels(arrays.levels, projection_levels(node)):
        raise RuntimeError("a finished projection reached the wrong operator")
    return dict(arrays)


@dataclass
class ProjectionPlan:
    final_names: list[str]
    # final name -> the input column it passes through unchanged
    passthrough: dict[str, str]
    # the input columns the computed outputs read
    inputs: list[str]
    # per level: (expressions to evaluate as (name, ir), backend, the
    # level's input schema)
    steps: list[tuple[list, str, Any]]
    computed: list[str]

    def evaluate(self, local: ArrayDict, n: int) -> ArrayDict:
        """The computed outputs for ``n`` rows whose input columns are
        ``local``."""
        from pandas.lazy.backends.array_eval import ArrayEvaluator
        from pandas.lazy.backends.convert import broadcast_scalar
        from pandas.lazy.physical.fused import _projected_schema

        for exprs, backend, schema in self.steps:
            evaluator = ArrayEvaluator(local, preferred_backend=backend, schema=schema)
            out: ArrayDict = {}
            out_schema = None
            for name, expr in exprs:
                value = evaluator.evaluate(expr._ir)
                if not isinstance(value, (np.ndarray, pa.Array, pa.ChunkedArray)):
                    if out_schema is None:
                        out_schema = _projected_schema([e for _, e in exprs], schema)
                    field = out_schema.fields.get(name) if out_schema else None
                    value = broadcast_scalar(value, n, field)
                out[name] = value
            local = out
        return local


def plan_projection(levels, schema, available: set[str]) -> ProjectionPlan | None:
    """Split the outputs of ``levels`` over a source with columns
    ``available`` (and ``schema``) into passed-through and computed; None
    when nothing is computed or an expression is not row-wise."""
    from pandas.lazy.expr import extract_output_name
    from pandas.lazy.expr_props import is_row_wise
    from pandas.lazy.ir import (
        Alias,
        FieldRef,
    )
    from pandas.lazy.optimize.utils import get_referenced_columns
    from pandas.lazy.physical.fused import _projected_schema

    maps = []
    for exprs, _ in levels:
        by_name = {extract_output_name(e): e for e in exprs}
        if len(by_name) != len(exprs):
            return None
        maps.append(by_name)

    def source(name: str, k: int) -> str | None:
        expr = maps[k].get(name)
        if expr is None:
            return None
        ir = expr._ir
        while isinstance(ir, Alias):
            ir = ir.arg
        if not isinstance(ir, FieldRef):
            return None
        if k == 0:
            return ir.name if ir.name in available else None
        return source(ir.name, k - 1)

    last = len(levels) - 1
    final_names = list(maps[last])
    passthrough = {}
    for name in final_names:
        src = source(name, last)
        if src is not None:
            passthrough[name] = src
    computed = [n for n in final_names if n not in passthrough]
    if not computed:
        return None

    schemas = [schema]
    for exprs, _ in levels[:-1]:
        nxt = None if schemas[-1] is None else _projected_schema(exprs, schemas[-1])
        schemas.append(nxt)

    steps: list = []
    need = computed
    try:
        for k in range(last, -1, -1):
            exprs = [(n, maps[k][n]) for n in need]
            refs: set[str] = set()
            for _, e in exprs:
                if not is_row_wise(e._ir):
                    return None
                refs |= get_referenced_columns(e)
            steps.append((exprs, levels[k][1], schemas[k]))
            need = sorted(refs)
            if k and not refs <= set(maps[k - 1]):
                return None
    except Exception:
        return None  # an expression the walkers cannot read
    if not set(need) <= available:
        return None
    steps.reverse()
    return ProjectionPlan(final_names, passthrough, need, steps, computed)


def concat_pieces(pieces: list):
    """One column out of its per-morsel pieces, in order."""
    if all(isinstance(p, np.ndarray) for p in pieces):
        return pieces[0] if len(pieces) == 1 else np.concatenate(pieces)
    chunks = []
    for p in pieces:
        if isinstance(p, pa.ChunkedArray):
            chunks.extend(p.chunks)
        elif isinstance(p, pa.Array):
            chunks.append(p)
        else:
            chunks.append(pa.array(p))
    if len(chunks) == 1:
        return pa.chunked_array(chunks)
    return pa.chunked_array([pa.concat_arrays(chunks)])
