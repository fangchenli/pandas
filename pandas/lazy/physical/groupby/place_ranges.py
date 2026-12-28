"""
Group-bys with a place for each combination of the keys (``places.py``) where these are
too many for each thread to have its own: the rows are brought together by ranges of
places that fit a core's cache, and each range is added up by one thread.
"""

from __future__ import annotations

from itertools import accumulate
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa

from pandas._libs.lazy_rows import (
    aggregate_rows_at_places,
    places_of_rows,
    rows_by_places,
    take_groups,
)

from pandas.lazy.backends.arrow.chunks import one_chunk
from pandas.lazy.backends.numpy.slices import (
    joined,
    taken,
)
from pandas.lazy.physical.groupby.places import (
    COUNT,
    ROWS_OF_GROUP,
    in_row_order,
    may_have_places,
    placed_keys,
    planned_steps,
    pool,
    within_pieces,
)
from pandas.lazy.threads import (
    on_engine_thread,
    thread_count,
)

if TYPE_CHECKING:
    from pandas.lazy.backends.types import (
        AggSpec,
        ArrayDict,
    )
    from pandas.lazy.physical.groupby.places import Ends

# Fewer rows are as fast by the other ways to group
_RANGES_MIN_ROWS = 1_000_000
# At most so many places for each row
_PLACES_PER_ROW = 4
# The places of a range: 2 ** 16, with 8 bytes for each of a few aggregates
_SHIFT = 16


def aggregates_by_ranges(
    arrays: ArrayDict,
    group_cols: list[str],
    specs: list[AggSpec],
    selection: np.ndarray | None = None,
    ordered: bool = True,
    key_ends: Ends | None = None,
) -> tuple[ArrayDict, np.ndarray] | None:
    """As ``places.aggregates_by_place``, for more places. The groups are in the order
    of these if not ``ordered``."""
    # (first of all, as a look at a column that is not gathered yet gathers it)
    if len(group_cols) < 2 or not all(
        may_have_places(dict.get(arrays, name)) for name in group_cols
    ):
        return None
    n = len(arrays[group_cols[0]])
    n_threads = thread_count()
    most = np.iinfo(np.int32).max  # (rows and places are numbered with it)
    if not _RANGES_MIN_ROWS <= n < most or n_threads < 2 or on_engine_thread():
        return None
    keys = placed_keys(arrays, group_cols, min(_PLACES_PER_ROW * n, most - 1), key_ends)
    if keys is None:
        return None
    # (a row is read by its number, so each column has to be in one piece)
    values = {name: arrays[name] for _, name, _ in specs}
    planned = planned_steps(
        {
            name: one_chunk(column) if isinstance(column, pa.ChunkedArray) else column
            for name, column in values.items()
        },
        specs,
    )
    if planned is None:
        return None
    steps, outputs = planned
    columns = [column.pieces[0] for _, column in steps.values()]
    kinds = [step for step, _ in steps.values()]
    size = keys.size
    n_ranges = (size >> _SHIFT) + 1
    chosen = None if selection is None else selection.view(np.uint8)
    piece_ends = sorted({end for key in keys.keys for end in key.column.ends})
    cuts = [n * i // n_threads for i in range(n_threads + 1)]
    places = np.empty(n, dtype=np.int32)

    def place(lo: int, hi: int) -> np.ndarray | None:
        counts = np.zeros(n_ranges, dtype=np.int64)
        for a, b in within_pieces(piece_ends, lo, hi):
            some = None if chosen is None else chosen[a:b]
            if not places_of_rows(keys.rows(a, b), some, _SHIFT, places[a:b], counts):
                return None
        return counts

    counted = list(pool().map(place, cuts[:-1], cuts[1:]))
    counts = [each for each in counted if each is not None]
    if len(counts) < n_threads:
        return None
    # where each range starts, and in it the rows of each thread
    ends = np.cumsum(np.sum(counts, axis=0))
    begins = ends - np.sum(counts, axis=0)
    starts = accumulate(counts[:-1], initial=begins)
    of_range, rows_of_range = np.empty((2, n), dtype=np.int32)
    list(
        pool().map(
            lambda lo, hi, at: rows_by_places(
                places, _SHIFT, lo, hi, np.array(at), of_range, rows_of_range
            ),
            cuts[:-1],
            cuts[1:],
            starts,
        )
    )

    # what is found for the groups of a range, from where its rows start
    names = [ROWS_OF_GROUP, *steps]
    first_of = np.empty(n, dtype=np.int64)
    found_of: list[np.ndarray] = [np.empty(n, step.dtype) for step in (COUNT, *kinds)]
    n_groups = np.zeros(n_ranges, dtype=np.int64)
    left = iter(np.flatnonzero(ends > begins).tolist())

    def add(_: int) -> None:
        rows, first, *into = [
            step.places(1 << _SHIFT) for step in (COUNT, COUNT, *kinds)
        ]
        todo = [
            (step.kind, out, *column)
            for step, out, column in zip(kinds, into, columns, strict=True)
        ]
        columns_found = zip([first, rows, *into], [first_of, *found_of], strict=True)
        groups = [(values[: 1 << _SHIFT], out) for values, out in columns_found]
        for i in left:
            low = i << _SHIFT
            here = slice(begins[i], ends[i])
            aggregate_rows_at_places(
                of_range[here], rows_of_range[here], low, todo, n, rows, first
            )
            if size >> _SHIFT == i:
                rows[size - low] = 0  # (the rows without a group)
            n_groups[i] = take_groups(rows, groups, begins[i])
            rows.fill(0)
            for step, values in zip(kinds, into, strict=True):
                values.fill(step.start)

    list(pool().map(add, range(n_threads)))
    at = joined(
        [np.arange(lo, lo + k) for lo, k in zip(begins, n_groups, strict=True) if k]
        or [np.empty(0, dtype=np.int64)]
    )
    reps = taken(first_of, at)
    if ordered:
        at, reps = in_row_order(at, reps, n)
    found = {
        name: taken(values, at) for name, values in zip(names, found_of, strict=True)
    }
    return {out: make(found) for out, make in outputs.items()}, reps
