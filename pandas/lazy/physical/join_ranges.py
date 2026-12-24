"""
An outer join of large tables whose row order is seen, by ranges of its key.

An outer join gives its rows in the order of their keys, missing ones last. So
the rows of both tables are put in parts by ranges of the first key, a sample
of which gives ranges of about equal size (``key_bounds``). The parts are held
in memory while they fit their share of the budget and on disk after. Each
range is then joined alone, and the results one after the other are the join's
rows in its order. The rows of a part keep the order of their table, by which
the join orders rows with equal keys.

Rows with the same first key stay together, however many they are.
"""

from __future__ import annotations

import functools
from typing import (
    TYPE_CHECKING,
)

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas._libs.lazy_rows import (
    ranges_of,
    text_ranges,
)
from pandas.lazy.backends.arrow.chunks import one_chunk
from pandas.lazy.backends.arrow.text_keys import is_text_type
from pandas.lazy.backends.budget import arrays_nbytes
from pandas.lazy.backends.join_keys import (
    as_i8,
    int_values,
)
from pandas.lazy.backends.numpy.join import by_slices
from pandas.lazy.physical.base import (
    PrecomputedInput,
    StreamedBatches,
    concat_batches,
)
from pandas.lazy.physical.join import materialized
from pandas.lazy.physical.late import (
    n_rows,
    without_index,
)
from pandas.lazy.physical.partitions import (
    InTurn,
    Partitions,
    Placed,
    bounded_map,
    in_one_piece,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
        Iterator,
    )

    from pandas.lazy.backends.budget import MemoryBudget
    from pandas.lazy.backends.types import (
        ArrayDict,
        ArrayLike,
    )
    from pandas.lazy.physical.base import (
        ExecutionContext,
        PhysicalPlan,
    )
    from pandas.lazy.physical.join import PhysicalHashJoin

# The parts held take this share of the budget before they go to disk
_HELD_SHARE = 0.5
# The batches being put in the order of the ranges take this share at most
_PLACING_SHARE = 0.2
# The ranges being joined take this share, all together
_WORK_SHARE = 0.5
# Joining a range takes about this many times the size of its rows
_WORK_FACTOR = 5
# Ranges are joined side by side, about this many
_AT_ONCE = 3
_MAX_RANGES = 256
# A range of fewer bytes is not worth a file
_MIN_RANGE = 1 << 20
_SAMPLE_ROWS = 1 << 12

# Values of a key and how many bytes of rows each stands for
type KeySample = tuple[ArrayLike, float]


def range_batches(
    join: PhysicalHashJoin, context: ExecutionContext
) -> Iterator[ArrayDict]:
    """``join``'s rows in its order, a range of its first key at a time."""
    budget = context.memory_budget
    assert budget is not None
    keys = (join.key_pairs() or [])[0]
    sides: list[PhysicalPlan] = []
    samples: list[KeySample] = []
    for side, key in zip((join.left, join.right), keys, strict=True):
        if isinstance(side, StreamedBatches) and side.sample_key is not None:
            samples += side.sample_key()
        else:
            arrays = materialized(side.execute(context.clone_for_subplan()))
            side = PrecomputedInput(arrays=arrays, schema=side.output_schema)
            if size := arrays_nbytes(arrays):
                picked = _evenly(arrays[key], _SAMPLE_ROWS * 4)
                samples.append((picked, size / len(picked)))
        sides.append(side)
    total = sum(len(values) * weight for values, weight in samples)
    limit = budget.share(_WORK_SHARE)
    each = max(limit / (_WORK_FACTOR * _AT_ONCE), _MIN_RANGE)
    bounds = key_bounds(samples, min(int(total / each) + 1, _MAX_RANGES))
    parts: list[RangeParts] = []
    try:
        for side, key in zip(sides, keys, strict=True):
            ranges = functools.partial(_ranges_by, key, bounds)
            parts.append(RangeParts(ranges, len(bounds) + 1, budget, parts))
            for batch in side.execute_batches(context):
                parts[-1].add(without_index(batch))
            parts[-1].placing.finish()
        del sides, side
        left, right = parts
        yield from bounded_map(
            (
                (
                    (left.parts.sizes[i] + right.parts.sizes[i]) * _WORK_FACTOR,
                    functools.partial(_joined, join, context, left, right, i),
                )
                for i in range(len(bounds) + 1)
                if left.parts.sizes[i] or right.parts.sizes[i]
            ),
            limit,
        )
    finally:
        for part in parts:
            part.remove()


def _ranges_by(key: str, bounds: ArrayLike, batch: ArrayDict) -> np.ndarray:
    return key_ranges(batch[key], bounds)


def _joined(
    join: PhysicalHashJoin,
    context: ExecutionContext,
    left: RangeParts,
    right: RangeParts,
    i: int,
) -> ArrayDict:
    """The join of the rows of range ``i``."""
    joined = join._join_arrays(
        context.clone_for_subplan(),
        left.taken(i, join.left),
        right.taken(i, join.right),
    )
    # (a late column would keep the range's rows)
    return dict(join.widened(joined).items())


class RangeParts:
    """The rows of a table in ``n_parts`` parts by the ranges that ``ranges``
    gives them; with those of the ``others`` (that list may get this one too)
    they are held in memory while they fit."""

    def __init__(
        self,
        ranges: Callable[[ArrayDict], np.ndarray],
        n_parts: int,
        budget: MemoryBudget,
        others: list[RangeParts] | None = None,
    ) -> None:
        self.ranges = ranges
        self.budget = budget
        self.others = [self] if others is None else others
        self.held = 0
        self.parts = Partitions([], 0, f"o{id(self):x}", n_parts=n_parts)
        self.placing = InTurn(self._append, budget.share(_PLACING_SHARE))

    def add(self, batch: ArrayDict) -> None:
        if not n_rows(batch):
            return
        batch = dict(materialized(batch).items())
        size = 2 * arrays_nbytes(batch)
        self.placing.submit(size, functools.partial(self._placed, batch))

    def _placed(self, batch: ArrayDict) -> Placed:
        batch = in_one_piece(batch)
        return self.parts.placed_at(batch, self.ranges(batch))

    def _append(self, placed: Placed) -> None:
        budget = self.budget
        size = placed.stored
        if self.parts.in_memory:
            if budget.used + size <= budget.share(_HELD_SHARE) and budget.reserve(size):
                self.held += size
            else:
                for side in self.others:
                    side.to_disk()
        written = self.parts.append(placed)
        if not self.parts.in_memory:
            budget.spilled_bytes += written

    def to_disk(self) -> None:
        if self.parts.in_memory:
            self.budget.spilled_bytes += self.parts.to_disk(self.budget.spill_dir())
            self._free()

    def _free(self) -> None:
        self.budget.release(self.held)
        self.held = 0

    def taken(self, i: int, plan: PhysicalPlan) -> ArrayDict:
        """The rows of range ``i``, which are let go here."""
        arrays = concat_batches([self.parts.read(i)], plan.output_schema)
        self.parts.remove(i)
        return arrays

    def remove(self) -> None:
        for i in range(self.parts.n_parts):
            self.parts.remove(i)
        self._free()


# --------------------------------------------------------------------------
# Ranges


def _evenly(values: ArrayLike, n: int) -> ArrayLike:
    """At most about ``n`` of ``values``, evenly spaced."""
    step = max(len(values) // n, 1)
    if isinstance(values, np.ndarray):
        return values[::step]
    return values.take(pa.array(np.arange(0, len(values), step)))


def key_bounds(samples: Iterable[KeySample], n: int) -> ArrayLike:
    """At most ``n - 1`` rising values between which the sampled rows are about
    the same number of bytes: integers, or text as one Arrow array."""
    columns, weights = [], []
    for values, weight in samples:
        if not isinstance(values, np.ndarray):
            values = values.drop_null()
            text = is_text_type(values.type)
            values = (
                one_chunk(values).cast(pa.large_string())
                if text
                else int_values(values, 0)
            )
        columns.append(values)
        weights.append(np.full(len(values), weight))
    if not sum(map(len, columns)):
        return np.zeros(0, dtype=np.int64)
    nbytes = np.concatenate(weights)
    if isinstance(columns[0], np.ndarray):
        values = np.concatenate([as_i8(c) for c in columns])
        order = np.argsort(values, kind="stable")
        ordered = values[order]
    else:
        texts = pa.chunked_array(columns)
        order = pc.sort_indices(texts).to_numpy()
        ordered = texts.take(pa.array(order))
    upto = np.cumsum(nbytes[order])
    at = np.searchsorted(upto, upto[-1] * np.arange(1, n) / n)
    if isinstance(ordered, np.ndarray):
        return np.unique(ordered[at])
    # (rising already)
    return one_chunk(pc.unique(ordered.take(pa.array(at))))


def key_ranges(keys: ArrayLike, bounds: ArrayLike) -> np.ndarray:
    """The range of each of ``keys``: how many of ``bounds`` are not above it.
    A missing key goes to the last one."""
    last = len(bounds)
    if not last:
        return np.zeros(len(keys), dtype=np.intp)
    out = np.empty(len(keys), dtype=np.intp)
    if isinstance(bounds, np.ndarray):
        values = as_i8(int_values(keys, np.iinfo(np.int64).max))
        cuts = as_i8(bounds)
        by_slices(len(out), lambda lo, hi: ranges_of(values, cuts, out, lo, hi))
        return out
    texts = one_chunk(keys).cast(pa.large_string())
    cut_at, cuts = _text(bounds)
    offsets, data = _text(texts)
    by_slices(
        len(out), lambda lo, hi: text_ranges(offsets, data, cut_at, cuts, out, lo, hi)
    )
    if texts.null_count:
        out[np.asarray(texts.is_null())] = last
    return out


def _text(texts: pa.LargeStringArray) -> tuple[np.ndarray, np.ndarray]:
    """The offsets and bytes of ``texts``."""
    _, offsets, data = texts.buffers()
    n = len(texts) + 1
    at = np.frombuffer(offsets, dtype=np.int64, count=n, offset=8 * texts.offset)
    if data is None:
        return at, np.zeros(0, dtype=np.uint8)
    return at, np.frombuffer(data, dtype=np.uint8)
