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

import functools
from typing import (
    TYPE_CHECKING,
    NamedTuple,
    Self,
)

import numpy as np

from pandas.lazy.backends.budget import arrays_nbytes
from pandas.lazy.backends.types import INDEX_COL_PREFIX
from pandas.lazy.physical.base import concat_batches
from pandas.lazy.physical.gather import take_all_columns
from pandas.lazy.physical.late import n_rows
from pandas.lazy.physical.partitions import (
    MAX_LEVEL,
    PARTS,
    RESPLIT_ROWS,
    STATE_SHARE,
    InTurn,
    Partitions,
    Placed,
    bounded_map,
    in_one_piece,
)
from pandas.lazy.physical.seen_keys import SeenKeys
from pandas.lazy.threads import shared_pool

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )

    from pandas.lazy.backends.budget import MemoryBudget
    from pandas.lazy.backends.types import ArrayDict
    from pandas.lazy.physical.seen_keys import (
        KeyTable,
        PackedColumn,
    )

# The input row of a row, in a column that projections and filters pass on
# as they do an index
INPUT_ROW = f"{INDEX_COL_PREFIX}_input_row"
# The batches being put in the order of their parts take this share at most
_PLACING_SHARE = 0.3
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
# and at most this many times as much
_WIDEST = 4


class _Taken(NamedTuple):
    """A batch in the order of its parts, the rows it had before those seen
    were left out, and the keys of the rest (None: all are there)."""

    placed: Placed
    n_before: int
    keys: np.ndarray | None


class KeyParts:
    """The rows of a stream, in parts by ``hashes`` of their keys.

    ``reduce`` leaves out rows of a part that can never count, given those
    before them (a distinct's repeats); it is run on the parts when they
    outgrow their share of the budget, while that frees most of them. Not
    ``in_place``: it may change values, which can then need a wider type.
    """

    def __init__(
        self,
        hashes: Callable[[ArrayDict], np.ndarray],
        budget: MemoryBudget | None,
        reduce: Callable[[ArrayDict], ArrayDict] | None = None,
        in_place: bool = True,
    ) -> None:
        self.hashes = hashes
        self.budget = budget
        self.reduce = reduce
        self.in_place = in_place
        self.parts = Partitions([], 0, f"k{id(self):x}")
        self.held = 0
        # the share of the rows whose results were handed out
        self.done = 0.0
        self.seen: SeenKeys | None = None
        limit = None if budget is None else budget.share(_PLACING_SHARE)
        self._placing = InTurn(self._take, limit)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *error: object) -> None:
        """An error, or an early end: let go of what is held."""
        self.close()

    def add(
        self,
        arrays: ArrayDict,
        rows_of: Callable[[ArrayDict], ArrayDict] | None = None,
    ) -> None:
        """Add ``arrays``, or ``rows_of`` them, made on a thread of the pool."""
        if not n_rows(arrays):
            return
        size = arrays_nbytes(arrays)
        # (its rows once more, in their new order)
        task = functools.partial(self._placed, arrays, rows_of, self.seen)
        self._placing.submit(2 * size, task)

    def drop_seen(self, arrays: ArrayDict, keys: list[str]) -> None:
        """From now on leave out rows whose ``keys`` came before, where that can
        be told as a batch is read. ``arrays`` are the rows added so far."""
        self.seen = SeenKeys.of(
            arrays, keys, self._reserve, self._release, self._make_room
        )

    def start_from(
        self, arrays: ArrayDict, table: KeyTable, columns: list[PackedColumn]
    ) -> None:
        """Add ``arrays``, whose keys ``table`` holds, and leave out later rows
        with these keys."""
        seen = SeenKeys.of_table(
            table, columns, self._reserve, self._release, self._make_room
        )
        self.add(arrays)
        self.seen = seen

    def _make_room(self) -> bool:
        """Put the parts on disk, for a table that leaves out most of the rows
        to come; False when that frees nothing."""
        if self.budget is None or not self.held:
            return False
        self._to_disk()
        return True

    def _placed(
        self,
        arrays: ArrayDict,
        rows_of: Callable[[ArrayDict], ArrayDict] | None,
        seen: SeenKeys | None,
    ) -> _Taken:
        arrays = in_one_piece(arrays)
        if rows_of is not None:
            arrays = in_one_piece(rows_of(arrays))
        n, keys = n_rows(arrays), None
        if seen is not None:
            arrays, keys = seen.unseen(arrays)
        return _Taken(self.parts.placed(arrays, self.hashes(arrays)), n, keys)

    def _take(self, taken: _Taken) -> None:
        placed = taken.placed
        # (the rows before them are in the table, not those after them)
        if taken.keys is not None and self.seen is not None:
            if not self.seen.add(taken.keys, taken.n_before):
                self.seen = None
        size = placed.stored
        if self.parts.in_memory and not self._fits(size):
            if not (self._reduced() and self._fits(size)):
                self._to_disk()
        written = self.parts.append(placed)
        if not self.parts.in_memory:
            assert self.budget is not None
            self.budget.spilled_bytes += written

    def _fits(self, size: int) -> bool:
        if not self._reserve(size):
            return False
        self.held += size
        return True

    def _reserve(self, size: int) -> bool:
        budget = self.budget
        return budget is None or (
            budget.used + size <= budget.share(STATE_SHARE) and budget.reserve(size)
        )

    def _release(self, size: int) -> None:
        if self.budget is not None:
            self.budget.release(size)

    def _free(self) -> None:
        self._release(self.held)
        self.held = 0

    def _reduced(self) -> bool:
        """Reduce the parts held in memory; whether that freed half."""
        if self.reduce is None:
            return False
        before = sum(self.parts.stored)
        pool = shared_pool("lazy-parts")
        reduce = functools.partial(
            self.parts.reduce, work=self.reduce, in_place=self.in_place
        )
        list(pool.map(reduce, range(PARTS)))
        self._free()
        after = sum(self.parts.stored)
        self._fits(after)
        if after * 2 > before:
            self.reduce = None  # the next time it goes to disk
        return after < before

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
        self._placing.finish()
        self._forget_seen()
        whole = max(sum(self.parts.sizes), 1)

        def task(parts: Partitions, i: int, size: int) -> tuple[int, ArrayDict]:
            return size, _work_on(parts, i, work)

        try:
            for size, rows in bounded_map(
                (
                    (cut[-1] * factor, functools.partial(task, *cut))
                    for cut in self._cut(self.parts, factor, limit)
                ),
                limit,
            ):
                self.done += size / whole
                yield rows
        finally:
            self.close()

    def _cut(
        self, parts: Partitions, factor: int, limit: int | None
    ) -> Iterator[tuple[Partitions, int, int]]:
        """The parts, those too large to work on split again by the next
        bits of the hash."""
        whole = sum(parts.sizes)
        for i in range(PARTS):
            size = parts.sizes[i]
            if (
                limit is None
                or size * factor <= limit
                or size <= _SMALL_PART
                or parts.folder is None
                or parts.level >= MAX_LEVEL
                or (parts.level and size > whole * _ONE_KEY)
            ):
                if size:
                    yield parts, i, size
                continue
            sub = parts.split_part(i)
            for piece in parts.batches(i, RESPLIT_ROWS):
                sub.write(piece, self.hashes(piece))
            parts.remove(i)
            yield from self._cut(sub, factor, limit)

    def _forget_seen(self) -> None:
        if self.seen is not None:
            self.seen.close()
            self.seen = None

    def close(self) -> None:
        self._free()
        self._forget_seen()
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
    else written to disk by ranges of input rows, read back in turn. ``done``
    gives the share of the results that were added so far."""

    def __init__(
        self, budget: MemoryBudget | None, total_rows: int, done: Callable[[], float]
    ) -> None:
        self.budget = budget
        self.total_rows = total_rows
        self.done = done
        # the first input row of each range on disk, and one past the last
        self.bounds = np.array([0, total_rows])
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
        self.bounds = self._ranges(self.held + size, budget.share(_RANGE_SHARE))
        self.files = Partitions(
            [],
            0,
            f"o{id(self):x}",
            budget.spill_dir(),
            n_parts=len(self.bounds) - 1,
        )
        pieces, self.pieces = self.pieces, []
        while pieces:
            self._write(pieces.pop())
        self._free()

    def _ranges(self, held: int, wanted: int) -> np.ndarray:
        """Bounds between ranges of about ``wanted`` bytes, by the results so
        far (``held`` bytes): a sample of all, as the parts are cut by a hash.

        Most groups or distinct rows are first seen early in the input, so
        ranges of the same width would leave most of them small. But where a
        few keys have most of the rows, what is held says little of the
        rest: a range is also not so wide that it could be far larger."""
        rows = np.concatenate([np.asarray(p[INPUT_ROW]) for p in self.pieces])
        n = min(int(held / max(self.done(), 1e-3)) // wanted + 1, _MAX_RANGES // 2)
        at = np.linspace(0, len(rows), n, endpoint=False).astype(np.intp)[1:]
        most = held * self.total_rows // len(rows)
        m = min(most // (_WIDEST * wanted) + 1, _MAX_RANGES // 2)
        even = np.linspace(0, self.total_rows, m + 1).astype(np.int64)
        return np.union1d(np.partition(rows, at)[at], even)

    def _write(self, piece: ArrayDict) -> None:
        assert self.files is not None and self.budget is not None
        rows = np.asarray(piece[INPUT_ROW])
        bounds = np.searchsorted(rows, self.bounds)
        self.budget.spilled_bytes += self.files.write_in_order(piece, bounds)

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
    done: Callable[[], float],
) -> Iterator[ArrayDict]:
    """``results``, each of the rows of some keys, by ``INPUT_ROW``. ``done``
    gives the share of them that were handed out so far."""
    order = InputOrder(budget, total_rows, done)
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
