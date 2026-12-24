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
from typing import TYPE_CHECKING

from pandas.lazy.backends.budget import arrays_nbytes
from pandas.lazy.physical.base import (
    PrecomputedInput,
    StreamedBatches,
)
from pandas.lazy.physical.join.composite import materialized
from pandas.lazy.physical.late import without_index
from pandas.lazy.physical.partitions import bounded_map
from pandas.lazy.physical.range_parts import (
    RangeParts,
    _evenly,
    key_bounds,
    key_ranges,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    import numpy as np

    from pandas.lazy.backends.types import (
        ArrayDict,
        ArrayLike,
    )
    from pandas.lazy.physical.base import (
        ExecutionContext,
        PhysicalPlan,
    )
    from pandas.lazy.physical.join.hash_join import PhysicalHashJoin
    from pandas.lazy.physical.range_parts import KeySample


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
