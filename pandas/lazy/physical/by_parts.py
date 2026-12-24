"""
Rows split by a hash of some keys, worked on part by part and put back in
the order of the input (lazy_dev/docs/LARGER_THAN_MEMORY.md).

What a window over partitions or a distinct does to a row depends only on
the rows with the same keys. So the input can be cut into ``PARTS`` parts by
a hash of the keys, held in memory while they fit their share of the budget
and on disk after (``KeyParts``), and each part done alone, on the operator's
in-memory code. The results come part by part, not in the order of the
input. Where that order is seen, every row carries its input row
(``INPUT_ROW``) and ``InputOrder`` sorts the results by it, a range of rows
at a time.
"""

from __future__ import annotations

from collections import deque
import functools
from typing import (
    TYPE_CHECKING,
)

import numpy as np

from pandas.lazy.backends.budget import arrays_nbytes
from pandas.lazy.backends.types import INDEX_COL_PREFIX
from pandas.lazy.physical.base import concat_batches
from pandas.lazy.physical.groupby_stream import (
    _MAX_LEVEL,
    PARTS,
    STATE_SHARE,
    Partitions,
    in_one_piece,
)
from pandas.lazy.physical.join import take_all_columns
from pandas.lazy.physical.late import n_rows
from pandas.lazy.threads import shared_pool

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
        Iterator,
    )
    from concurrent.futures import Future

    from pandas.lazy.backends.budget import MemoryBudget
    from pandas.lazy.backends.types import ArrayDict

# The input row of a row, in a column that projections and filters pass on
# as they do an index
INPUT_ROW = f"{INDEX_COL_PREFIX}_input_row"
# What the parts being worked on take at most, all together
_WORK_SHARE = 0.5
# A part this small is worked on as it is, whatever the budget
_SMALL_PART = 1 << 21
# A part is not split again when nearly all of it has the same keys
_ONE_KEY = 0.9
# Results held to be put in order, before they go to disk
_ORDER_SHARE = 0.25
# A range of rows read back at a time takes about this share
_RANGE_SHARE = 0.04
_MAX_RANGES = 256


def bounded_map[T](
    tasks: Iterable[tuple[int, Callable[[], T]]], limit: int | None
) -> Iterator[T]:
    """The results of ``(bytes it takes, task)`` in turn, run side by side
    while those not yet handed out take at most ``limit`` bytes (one always
    runs)."""
    pool = shared_pool("lazy-parts")
    running: deque[tuple[int, Future[T]]] = deque()
    taken = 0
    try:
        for size, task in tasks:
            while running and (
                (limit is not None and taken + size > limit)
                or len(running) > pool._max_workers
            ):
                done, future = running.popleft()
                yield future.result()
                taken -= done
            running.append((size, pool.submit(task)))
            taken += size
        while running:
            yield running.popleft()[1].result()
    finally:
        # (an error or an early end: nothing may still read the files)
        for _, future in running:
            if not future.cancel():
                future.exception()


class KeyParts:
    """The rows of a stream, in parts by ``hashes`` of their keys.

    ``reduce`` leaves out rows of a part that can never count, given those
    before them (a distinct's repeats); it is run on the parts when they
    outgrow their share of the budget, while that frees most of them.
    """

    def __init__(
        self,
        hashes: Callable[[ArrayDict], np.ndarray],
        budget: MemoryBudget | None,
        reduce: Callable[[ArrayDict], ArrayDict] | None = None,
    ) -> None:
        self.hashes = hashes
        self.budget = budget
        self.reduce = reduce
        self.parts = Partitions([], 0, f"k{id(self):x}")
        self.held = 0
        self.nbytes = 0

    def add(self, arrays: ArrayDict) -> None:
        if not n_rows(arrays):
            return
        arrays = in_one_piece(arrays)
        size = arrays_nbytes(arrays)
        if self.parts.in_memory and not self._fits(size):
            if not (self._reduced() and self._fits(size)):
                self._to_disk()
        written = self.parts.write(arrays, self.hashes(arrays))
        self.nbytes += written
        if not self.parts.in_memory:
            assert self.budget is not None
            self.budget.spilled_bytes += written

    def _fits(self, size: int) -> bool:
        if self.budget is None:
            return True
        if self.budget.used + size > self.budget.share(
            STATE_SHARE
        ) or not self.budget.reserve(size):
            return False
        self.held += size
        return True

    def _free(self) -> None:
        if self.budget is not None:
            self.budget.release(self.held)
        self.held = 0

    def _reduced(self) -> bool:
        """Reduce the parts held in memory; whether that freed half."""
        if self.reduce is None:
            return False
        before = sum(self.parts.sizes)
        pool = shared_pool("lazy-parts")
        list(pool.map(self._reduce_part, range(PARTS)))
        self._free()
        after = sum(self.parts.sizes)
        self._fits(after)
        if after * 2 > before:
            self.reduce = None  # the next time it goes to disk
        return after < before

    def _reduce_part(self, i: int) -> None:
        assert self.reduce is not None
        rows = self.parts.read(i)
        if rows:
            self.parts.remove(i)
            self.parts.write_part(i, self.reduce(rows))

    def _to_disk(self) -> None:
        assert self.budget is not None
        self.budget.spilled_bytes += self.parts.to_disk(self.budget.spill_dir())
        self._free()

    def results(
        self, work: Callable[[ArrayDict], ArrayDict], factor: int
    ) -> Iterator[ArrayDict]:
        """``work`` of the rows of each part, in their input order; a part
        takes ``factor`` times its size meanwhile. The parts are used up."""
        limit = None if self.budget is None else self.budget.share(_WORK_SHARE)
        try:
            yield from bounded_map(
                (
                    (size * factor, functools.partial(_work_on, parts, i, work))
                    for parts, i, size in self._cut(self.parts, factor, limit)
                ),
                limit,
            )
        finally:
            self.close()

    def _cut(
        self, parts: Partitions, factor: int, limit: int | None
    ) -> Iterator[tuple[Partitions, int, int]]:
        """The parts, those too large to work on split again by the next
        bits of the hash."""
        parts.close()
        whole = sum(parts.sizes)
        for i in range(PARTS):
            size = parts.sizes[i]
            if (
                limit is None
                or size * factor <= limit
                or size <= _SMALL_PART
                or parts.folder is None
                or parts.level >= _MAX_LEVEL
                or (parts.level and size > whole * _ONE_KEY)
            ):
                if size:
                    yield parts, i, size
                continue
            sub = Partitions([], parts.level + 1, parts.path(i).stem, parts.folder)
            for piece in parts.tables(i):
                sub.write(piece, self.hashes(piece))
            parts.remove(i)
            yield from self._cut(sub, factor, limit)

    def close(self) -> None:
        self._free()
        for i in range(PARTS):
            self.parts.remove(i)


def _work_on(
    parts: Partitions, i: int, work: Callable[[ArrayDict], ArrayDict]
) -> ArrayDict:
    rows = parts.read(i)
    parts.remove(i)
    return work(rows)


class InputOrder:
    """Results that carry their input row (``INPUT_ROW``, ascending in each
    piece), put back in that order: joined and sorted when they are few,
    else written to a file per range of input rows, read back in turn."""

    def __init__(self, budget: MemoryBudget | None, total_rows: int, size: int) -> None:
        self.budget = budget
        n_ranges = 1
        if budget is not None:
            n_ranges = min(size // budget.share(_RANGE_SHARE) + 1, _MAX_RANGES)
        self.width = max(-(-total_rows // n_ranges), 1)
        self.n_ranges = -(-total_rows // self.width)
        self.pieces: list[ArrayDict] = []
        self.held = 0
        self.files: Partitions | None = None

    def add(self, piece: ArrayDict) -> None:
        if not n_rows(piece):
            return
        if self.files is not None:
            self._write(piece)
            return
        self.pieces.append(piece)
        size = arrays_nbytes(piece)
        budget = self.budget
        if budget is None:
            return
        if self.held + size <= budget.share(_ORDER_SHARE) and budget.reserve(size):
            self.held += size
            return
        self.files = Partitions(
            [], 0, f"o{id(self):x}", budget.spill_dir(), n_parts=self.n_ranges
        )
        pieces, self.pieces = self.pieces, []
        while pieces:
            self._write(pieces.pop())
        self._free()

    def _write(self, piece: ArrayDict) -> None:
        assert self.files is not None and self.budget is not None
        rows = np.asarray(piece[INPUT_ROW])
        first, last = int(rows[0]) // self.width, int(rows[-1]) // self.width
        ends = np.searchsorted(rows, np.arange(first + 1, last + 2) * self.width)
        lo = 0
        for i, hi in zip(range(first, last + 1), ends.tolist(), strict=True):
            if hi > lo:
                part = {name: arr[lo:hi] for name, arr in piece.items()}
                self.budget.spilled_bytes += self.files.write_part(i, part)
            lo = hi

    def _free(self) -> None:
        if self.budget is not None:
            self.budget.release(self.held)
        self.held = 0

    def batches(self) -> Iterator[ArrayDict]:
        """The rows in input order, without ``INPUT_ROW``."""
        files = self.files
        if files is None:
            pieces, self.pieces = self.pieces, []
            self._free()
            if pieces:
                yield _in_order(concat_batches(pieces, None))
            return
        files.close()
        try:
            yield from bounded_map(
                (
                    (2 * size, functools.partial(_work_on, files, i, _in_order))
                    for i, size in enumerate(files.sizes)
                    if size
                ),
                self.budget.share(_ORDER_SHARE) if self.budget else None,
            )
        finally:
            self.close()

    def close(self) -> None:
        self._free()
        self.pieces = []
        if self.files is not None:
            for i in range(self.files.n_parts):
                self.files.remove(i)


def _in_order(arrays: ArrayDict) -> ArrayDict:
    """``arrays`` sorted by their input rows, which are left out."""
    rows = np.asarray(arrays[INPUT_ROW])
    rest = {name: arr for name, arr in arrays.items() if name != INPUT_ROW}
    if (rows[1:] > rows[:-1]).all():
        return rest
    first = int(rows.min())
    width = int(rows.max()) - first + 1
    if width <= 4 * len(rows):
        # every input row comes once at most: a table of where each is
        at = np.full(width, -1, dtype=np.int64)
        at[rows - first] = np.arange(len(rows), dtype=np.int64)
        order = at if width == len(rows) else at[at >= 0]
    else:
        order = np.argsort(rows)
    return dict(take_all_columns(rest, order, late=False))


def in_input_order(
    results: Iterator[ArrayDict],
    budget: MemoryBudget | None,
    total_rows: int,
    size: int,
) -> Iterator[ArrayDict]:
    """``results`` of ``KeyParts`` (``size`` bytes of input) by ``INPUT_ROW``."""
    order = InputOrder(budget, total_rows, size)
    try:
        for piece in results:
            order.add(piece)
        yield from order.batches()
    finally:
        order.close()


def with_input_rows(arrays: ArrayDict, start: int) -> ArrayDict:
    n = n_rows(arrays)
    return {**arrays, INPUT_ROW: np.arange(start, start + n, dtype=np.int64)}


def without_input_rows(arrays: ArrayDict) -> ArrayDict:
    return {name: arr for name, arr in arrays.items() if name != INPUT_ROW}
