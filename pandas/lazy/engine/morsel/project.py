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

from pandas._libs import lazy_morsel as lm
from pandas.compat._optional import import_optional_dependency

from pandas.lazy.backends.array_eval import ArrayEvaluator
from pandas.lazy.backends.convert import broadcast_scalar
from pandas.lazy.expr_props import is_row_wise
from pandas.lazy.ir import (
    Alias,
    Call,
    FieldRef,
)
from pandas.lazy.naming import extract_output_name
from pandas.lazy.optimize.utils import get_referenced_columns
from pandas.lazy.physical.base import (  # noqa: F401
    Projected,
    same_levels,
    take_finished,
)
from pandas.lazy.physical.fused import projected_schema

if TYPE_CHECKING:
    from pandas.lazy.backends.types import (
        ArrayDict,
        ArrayLike,
    )
    from pandas.lazy.expr import Expr
    from pandas.lazy.physical.base import (
        PhysicalPlan,
        ProjectionLevels,
    )
    from pandas.lazy.physical.groupby.aggregate import PhysicalHashAggregate
    from pandas.lazy.types import Schema


pa = import_optional_dependency("pyarrow")


def projection_levels(node: PhysicalPlan) -> ProjectionLevels | None:
    """``node.projection_levels()`` (see ``PhysicalPlan``)."""
    return node.projection_levels()


@dataclass
class ProjectionPlan:
    final_names: list[str]
    # final name -> the input column it passes through unchanged
    passthrough: dict[str, str]
    # the input columns the computed outputs read
    inputs: list[str]
    # per level: (expressions to evaluate as (name, ir), the level's input
    # schema)
    steps: list[tuple[list[Any], Any]]
    computed: list[str]

    def evaluate(self, local: ArrayDict, n: int) -> ArrayDict:
        """The computed outputs for ``n`` rows whose input columns are
        ``local``."""

        for exprs, schema in self.steps:
            evaluator = ArrayEvaluator(local, schema=schema)
            out: ArrayDict = {}
            out_schema = None
            for name, expr in exprs:
                value = evaluator.evaluate(expr._ir)
                if not isinstance(value, (np.ndarray, pa.Array, pa.ChunkedArray)):
                    if out_schema is None:
                        out_schema = projected_schema(
                            tuple(e for _, e in exprs), schema
                        )
                    field = out_schema.fields.get(name) if out_schema else None
                    value = broadcast_scalar(value, n, field)
                out[name] = value
            local = out
        return local


def _by_name(levels: ProjectionLevels) -> list[dict[str, Expr]] | None:
    """The expressions of each level by their outputs; None if two have one name."""
    maps = []
    for exprs in levels:
        by_name = {extract_output_name(e): e for e in exprs}
        if len(by_name) != len(exprs):
            return None
        maps.append(by_name)
    return maps


def _passed_through(maps: list[dict[str, Expr]], available: set[str]) -> dict[str, str]:
    """The outputs of the last level that are columns of the source as they are."""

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

    found = {name: source(name, len(maps) - 1) for name in maps[-1]}
    return {name: src for name, src in found.items() if src is not None}


def passed_through(levels: ProjectionLevels, available: set[str]) -> dict[str, str]:
    """The outputs of ``levels`` that are columns of the source (``available``) as
    they are, and those columns."""
    maps = _by_name(levels)
    return {} if maps is None else _passed_through(maps, available)


def plan_projection(
    levels: ProjectionLevels, schema: Schema | None, available: set[str]
) -> ProjectionPlan | None:
    """Split the outputs of ``levels`` over a source with columns
    ``available`` (and ``schema``) into passed-through and computed; None
    when nothing is computed or an expression is not row-wise."""

    maps = _by_name(levels)
    if maps is None:
        return None
    last = len(levels) - 1
    final_names = list(maps[last])
    passthrough = _passed_through(maps, available)
    computed = [n for n in final_names if n not in passthrough]
    if not computed:
        return None

    schemas = [schema]
    for exprs in levels[:-1]:
        nxt = None if schemas[-1] is None else projected_schema(exprs, schemas[-1])
        schemas.append(nxt)

    steps: list[Any] = []
    need = computed
    for k in range(last, -1, -1):
        named = [(n, maps[k][n]) for n in need]
        refs: set[str] = set()
        for _, e in named:
            if not is_row_wise(e._ir):
                return None
            refs |= get_referenced_columns(e)
        steps.append((named, schemas[k]))
        need = sorted(refs)
        if k and not refs <= set(maps[k - 1]):
            return None
    if not set(need) <= available:
        return None
    steps.reverse()
    return ProjectionPlan(final_names, passthrough, need, steps, computed)


def concat_pieces(pieces: list[ArrayLike]) -> ArrayLike:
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
    if not chunks:  # (chunked arrays of no rows)
        return pieces[0]
    return pa.chunked_array([pa.concat_arrays(chunks)])


# ---------------------------------------------------------------------------
# Partial aggregation
# ---------------------------------------------------------------------------
#
# A grouped aggregate made only of sums can take, in place of its input
# rows, any mix of those rows and of rows that each stand for several of
# them: one row per group with the group's keys and the sums over its
# rows. A pipeline whose consumer is such an aggregate reduces each morsel
# that way before handing it on, so the aggregate sees a few rows per
# morsel, not the join's whole output, and the wide intermediate is never
# put together. The decision is made per morsel from that morsel's rows
# alone (never from timing or from what other workers saw), so a query
# sums the same numbers in the same order on every run.


@dataclass(frozen=True)
class PartialSums:
    """The columns of a sums-only grouped aggregate, by the names its
    input (the projection's output) gives them."""

    keys: tuple[str, ...]
    sums: tuple[str, ...]


def partial_sums(aggregate: PhysicalHashAggregate) -> PartialSums | None:
    """``aggregate`` (a ``PhysicalHashAggregate``) as ``PartialSums`` when
    every aggregate is a plain sum of a column and the group keys are
    columns read as they are; None otherwise."""

    if aggregate.dependent_keys or aggregate.fd_guards or aggregate.deferred_keys:
        return None
    keys = []
    for expr in aggregate.group_by:
        ir = expr._ir
        if not isinstance(ir, FieldRef):
            return None
        keys.append(ir.name)
    sums = []
    for expr in aggregate.agg_exprs:
        ir = expr._ir
        if isinstance(ir, Alias):
            ir = ir.arg
        if not (
            isinstance(ir, Call)
            and ir.function == "sum"
            and ir.is_aggregate
            and not ir.kwargs
            and len(ir.args) == 1
            and isinstance(ir.args[0], FieldRef)
        ):
            return None
        sums.append(ir.args[0].name)
    if not keys or not sums or set(keys) & set(sums) or len(set(keys)) != len(keys):
        return None
    return PartialSums(tuple(keys), tuple(dict.fromkeys(sums)))


# A morsel is reduced when its keys span at most this many slots per row
# (plus a few), and the groups found are at most half its rows.
_PARTIAL_SLOTS_PER_ROW = 4


def reduce_sums(
    keys: list[np.ndarray],
    values: list[np.ndarray],
    n: int,
    order: np.ndarray | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray | None] | None:
    """One row per group of ``n`` rows: ``(keys, sums, first)``, groups in
    key order; ``first`` is each group's smallest value of ``order`` (the
    rows' int64 ranks in the result's row order), None without it. The
    whole result is None when the rows are better handed on as they are: keys that
    are not integer-like NumPy columns or too spread out to address
    directly, values that are not float64, too many groups, or a sum that
    is not a number (the aggregate skips missing values row by row, which
    a NaN partial sum would hide)."""
    if n < 2:
        return None
    for v in values:
        if not isinstance(v, np.ndarray) or v.dtype != np.float64:
            return None
    limit = _PARTIAL_SLOTS_PER_ROW * n + 64
    total = 1
    parts = []
    for a in keys:
        if not isinstance(a, np.ndarray) or a.dtype.kind not in "iubmM":
            return None
        if a.dtype.kind in "mM":
            v = a.view(np.int64)
        elif a.dtype.kind == "b":
            v = a.view(np.uint8)
        elif a.dtype == np.uint64:
            return None
        else:
            v = a
        lo, hi = lm.key_span(v)
        span = int(hi) - int(lo) + 1
        total *= span
        if total > limit:
            return None
        parts.append((int(lo), span, v))
    comp = np.empty(n, dtype=np.intp)
    for i, (lo, span, v) in enumerate(parts):
        lm.key_slots(v, lo, span, comp, i == 0)
    present = lm.slot_groups(comp, total)
    if 2 * len(present) > n:
        return None
    sums = []
    for v in values:
        s = lm.slot_sums(comp, v, present, total)
        if s is None:
            return None
        sums.append(s)
    out_keys: list[Any] = [None] * len(parts)
    rest = present
    for i in range(len(parts) - 1, -1, -1):
        lo, span, v = parts[i]
        code = rest % span
        rest = rest // span
        a = keys[i]
        key = code + lo
        if a.dtype.kind in "mM":
            key = key.astype(np.int64, copy=False).view(a.dtype)
        else:
            key = key.astype(a.dtype, copy=False)
        out_keys[i] = key
    first = None
    if order is not None:
        first = lm.slot_mins(comp, order, present, total)
    return out_keys, sums, first
