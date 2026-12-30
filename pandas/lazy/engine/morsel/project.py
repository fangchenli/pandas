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
import pyarrow as pa

from pandas._libs import lazy_morsel as lm

from pandas.lazy.backends.convert import selection_to_numpy
from pandas.lazy.backends.ledger import copied_to_arrow
from pandas.lazy.ir import (
    Call,
    FieldRef,
    unaliased,
)
from pandas.lazy.physical.base import (  # noqa: F401
    Projected,
    same_levels,
    take_finished,
)
from pandas.lazy.physical.projection_plan import (  # noqa: F401
    ProjectionPlan,
    plan_projection,
)

if TYPE_CHECKING:
    from pandas.lazy.backends.types import (
        ArrayDict,
        ArrayLike,
    )
    from pandas.lazy.physical.base import (
        PhysicalPlan,
        ProjectionLevels,
    )
    from pandas.lazy.physical.groupby.aggregate import PhysicalHashAggregate


def projection_levels(node: PhysicalPlan) -> ProjectionLevels | None:
    """``node.projection_levels()`` (see ``PhysicalPlan``)."""
    return node.projection_levels()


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

    @property
    def columns(self) -> tuple[str, ...]:
        return self.keys + self.sums

    def plan_for(self, rows: ArrayDict) -> bool:
        """Whether columns of these types can be reduced: told by each morsel."""
        return True

    def reduced(
        self, share: ArrayDict, n: int, order: np.ndarray | None
    ) -> tuple[ArrayDict, np.ndarray | None] | None:
        """``reduce_sums`` of the ``n`` rows ``share``."""
        found = reduce_sums(
            [share[k] for k in self.keys], [share[v] for v in self.sums], n, order
        )
        if found is None:
            return None
        return dict(zip(self.columns, found[0] + found[1], strict=True)), found[2]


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
        ir = unaliased(expr._ir)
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
    keys: list[ArrayLike],
    values: list[ArrayLike],
    n: int,
    order: np.ndarray | None = None,
) -> tuple[list[ArrayLike], list[ArrayLike], np.ndarray | None] | None:
    """One row per group of ``n`` rows: ``(keys, sums, first)``, groups in
    key order; ``first`` is each group's smallest value of ``order`` (the
    rows' int64 ranks in the result's row order), None without it. The
    whole result is None when the rows are better handed on as they are: keys that
    are not integer-like NumPy columns (or Arrow booleans) or too spread out to address
    directly, values that are not float64 or int64, too many groups, or a sum that
    is not a number (the aggregate skips missing values row by row, which
    a NaN partial sum would hide)."""
    if n < 2:
        return None
    for v in values:
        if not isinstance(v, np.ndarray) or v.dtype not in (np.float64, np.int64):
            return None
    limit = _PARTIAL_SLOTS_PER_ROW * n + 64
    total = 1
    parts = []
    kinds = [a.type if isinstance(a, pa.Array) else None for a in keys]
    keys = [
        selection_to_numpy(a)
        if isinstance(a, pa.BooleanArray) and not a.null_count
        else a
        for a in keys
    ]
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
    sums = lm.slot_sums(comp, values, present, total)
    if sums is None:
        return None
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
        out_keys[i] = (
            key if kinds[i] is None else copied_to_arrow(key, "key", type=kinds[i])
        )
    first = None
    if order is not None:
        first = lm.slot_mins(comp, order, present, total)
    return out_keys, sums, first
