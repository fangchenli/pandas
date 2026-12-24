"""
A distinct of rows that repeat, by one table of their keys in memory
(lazy_dev/docs/LARGER_THAN_MEMORY.md).

A row stays if its key was not in the table when its batch came, so the rows that
stay are found in the order of the input, and nothing is split by key. Keys are
packed as in physical/seen_keys.py, exactly. What stays is held until the last
batch: when the memory runs out, or a row has no key, it is handed back for the
split by key.
"""

from __future__ import annotations

import functools
from typing import (
    TYPE_CHECKING,
    NamedTuple,
)

import numpy as np
import pyarrow as pa

from pandas._libs.lazy_rows import unseen_rows

from pandas.lazy.backends.budget import arrays_nbytes
from pandas.lazy.physical.by_parts import INPUT_ROW
from pandas.lazy.physical.distinct_two_passes import Memory
from pandas.lazy.physical.gather import take_all_columns
from pandas.lazy.physical.late import n_rows
from pandas.lazy.physical.partitions import bounded_map
from pandas.lazy.physical.seen_keys import (
    NO_KEY,
    PAYS,
    TRIAL_ROWS,
    KeyTable,
    pack_plan,
    packed,
)
from pandas.lazy.physical.text_codes import texts_at
from pandas.lazy.threads import shared_pool

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
        Mapping,
        Set as AbstractSet,
    )
    from concurrent.futures import Future

    from pandas.lazy.backends.budget import MemoryBudget
    from pandas.lazy.backends.types import (
        ArrayDict,
        ArrayLike,
    )
    from pandas.lazy.physical.seen_keys import PackedColumn


def fits_one_table(sample: ArrayDict, keys: list[str], coded: AbstractSet[str]) -> bool:
    """Whether one table does for a distinct by ``keys``, judged by a ``sample`` of
    its input. A text that is no key is faster read whole, if not ``coded``."""
    return (
        all(
            name in coded or _fixed_width(arr)
            for name, arr in sample.items()
            if name not in keys
        )
        and pack_plan(sample, keys, numbered=True) is not None
    )


def _fixed_width(arr: ArrayLike) -> bool:
    if isinstance(arr, np.ndarray):
        return arr.dtype.kind != "O"
    return pa.types.is_primitive(arr.type)


# The slots for each key that the table has at least
_LEAST_ROOM = 1.5


class _LookedUp(NamedTuple):
    """A batch, its rows whose keys were not in the table, and those keys; None
    when a row has no key."""

    arrays: ArrayDict
    rows: np.ndarray
    keys: np.ndarray | None


class OneTable:
    """The distinct rows of a stream, by their keys.

    Once ``read`` has taken all batches, ``results`` has all of them; where it
    returned False, they are those of the first ``total`` rows, and ``left`` the
    batches read after them. Text columns in ``coded`` come as codes, and are texts
    of this type in the results."""

    def __init__(
        self,
        columns: list[PackedColumn],
        n_keys: int,
        budget: MemoryBudget | None,
        n_input: int | None,
        coded: Mapping[str, pa.DataType],
    ) -> None:
        self.columns = columns
        self.memory = Memory(budget)
        self.n_input = n_input
        self.coded = coded
        self.total = 0
        self.left: list[ArrayDict] = []
        # each with the first of its input rows, and which of them it has
        self.pieces: list[tuple[int, np.ndarray, Future[ArrayDict]]] = []
        self.table = KeyTable(n_keys)
        self.numbered = [c.ids for c in columns if c.ids is not None]
        self.numbered_bytes = 0
        # whether the table has the keys of the first ``total`` rows, and no other
        self.exact = True
        # whether rows of a batch were in those before it, by the first of them
        self.pays = True
        self._looked_up = self._found = 0

    @classmethod
    def of(
        cls,
        sample: ArrayDict,
        keys: list[str],
        budget: MemoryBudget | None,
        n_input: int | None,
        coded: Mapping[str, pa.DataType],
    ) -> OneTable | None:
        """None when ``keys`` cannot be packed, by the first rows (``sample``), or
        there is no memory. The input has ``n_input`` rows at most (None: not
        known)."""
        columns = pack_plan(sample, keys, numbered=True)
        if columns is None:
            return None
        self = cls(columns, 2 * n_rows(sample), budget, n_input, coded)
        return self if self.memory.take(self.table.nbytes) else None

    @property
    def repeats(self) -> float:
        """The share of the rows so far that repeat others."""
        return 1 - len(self.table) / max(self.total, 1)

    def packs_without(self, sample: ArrayDict) -> bool:
        """Whether the keys can be packed without numbers for values."""
        keys = [column.name for column in self.columns]
        return not self.numbered or pack_plan(sample, keys) is not None

    def handed_on(self) -> tuple[KeyTable, list[PackedColumn]] | None:
        """The table, for the rows still to come, where that is of use."""
        if self.exact and self.pays and not self.numbered:
            return self.table, self.columns
        return None

    def read(self, batches: Iterator[ArrayDict], trial: bool = True) -> bool:
        """Add ``batches``; False when they are not all in, in a ``trial`` also as
        it does not pay."""
        self._looked_up = 0 if trial else TRIAL_ROWS

        def look_ups() -> Iterator[tuple[int, Callable[[], _LookedUp]]]:
            while not self.left:
                batch = next(batches, None)
                if batch is None:
                    return
                yield 2 * arrays_nbytes(batch), functools.partial(self._look_up, batch)

        try:
            for found in bounded_map(look_ups(), self.memory.work_limit()):
                if self.left or not self._add(found):
                    self.left.append(found.arrays)
        except BaseException:
            self.close()
            raise
        return not self.left

    def _look_up(self, arrays: ArrayDict) -> _LookedUp:
        keys = packed(arrays, self.columns)
        rows = np.empty(len(keys), dtype=np.int64)
        if (keys == NO_KEY).any():
            return _LookedUp(arrays, rows[:0], None)
        rows = rows[: unseen_rows(keys, self.table.slots, rows)]
        return _LookedUp(arrays, rows, keys[rows])

    def _add(self, found: _LookedUp) -> bool:
        """Keep the rows whose keys did not come before; False, and none of them,
        when that cannot be."""
        arrays, rows, keys = found
        if keys is None:
            return False
        n = n_rows(arrays)
        if not self._numbers_fit():
            return False
        if self._looked_up < TRIAL_ROWS:
            self._looked_up += n
            self._found += n - len(rows)
            if self._looked_up >= TRIAL_ROWS and not self._goes_on():
                self.pays = False
                return False
        size = arrays_nbytes(arrays) * len(rows) // max(n, 1)
        if not self.memory.take(size):
            return False
        if not self._has_room(len(keys)):
            self.memory.give(size)
            return False
        # (a batch before it may have brought some of the keys since)
        new = np.zeros(len(rows), dtype=np.uint8)
        while not self.table.enter(keys, new):
            # (one region is too full)
            if not self._larger(2 * len(self.table)):
                self.exact = False
                return False
        rows = rows[new != 0]
        if len(rows):
            task = functools.partial(rows_at, arrays, rows, self.coded)
            made = shared_pool("lazy-parts").submit(task)
            self.pieces.append((self.total, rows, made))
        self.memory.give(size - arrays_nbytes(arrays) * len(rows) // max(n, 1))
        self.total += n
        return True

    def _numbers_fit(self) -> bool:
        """Whether there is memory for the texts that have numbers."""
        more = sum(ids.nbytes for ids in self.numbered) - self.numbered_bytes
        if more > 0 and not self.memory.take(more):
            return False
        self.numbered_bytes += more
        return True

    def _goes_on(self) -> bool:
        """Whether to go on after the first rows: where a row hardly comes again in
        a later batch, only if all are sure to fit, as splitting them is as fast."""
        budget = self.memory.budget
        if budget is None or self._found >= PAYS * self._looked_up:
            return True
        if self.n_input is None:
            return False
        more = self.n_input / max(self.total, 1) - 1
        return self.memory.fits(int(more * self.memory.held))

    def _has_room(self, more: int) -> bool:
        """Whether the table has room for ``more`` keys, or a larger one has."""
        n_keys = len(self.table) + more
        return (
            n_keys * _LEAST_ROOM <= len(self.table.slots)
            or self._larger(2 * n_keys)
            or self._larger(n_keys)
        )

    def _larger(self, n_keys: int) -> bool:
        """Move to a table for ``n_keys``; False when that cannot be."""
        old, size = self.table, KeyTable.size_for(n_keys)
        # (one no larger does not help where the hashes crowd one region)
        if size <= old.nbytes or not self.memory.take(size):
            return False
        table = KeyTable(n_keys)
        if not table.enter_all(old):
            self.memory.give(size)
            return False
        # (threads that look rows up go on with the table they have)
        self.table = table
        self.memory.give(old.nbytes)
        return True

    def results(self, with_rows: bool = False) -> Iterator[ArrayDict]:
        """The distinct rows, in the order of the input; ``with_rows`` with their
        input rows."""
        try:
            self.pieces.reverse()
            while self.pieces:
                start, rows, made = self.pieces.pop()
                piece = made.result()
                yield {**piece, INPUT_ROW: rows + start} if with_rows else piece
        finally:
            self.close()

    def close(self) -> None:
        for _, _, made in self.pieces:
            made.cancel()
        self.pieces = []
        self.memory.give()


def rows_at(
    arrays: ArrayDict, rows: np.ndarray | None, coded: Mapping[str, pa.DataType]
) -> ArrayDict:
    """The ``rows`` of ``arrays`` (None: all), the ``coded`` columns as text."""
    if rows is not None and len(rows) == n_rows(arrays):
        rows = None
    plain = {name: arr for name, arr in arrays.items() if name not in coded}
    if rows is not None and plain:
        plain = dict(take_all_columns(plain, rows, late=False))
    return {
        name: plain[name] if name in plain else texts_at(arr, rows, coded[name])
        for name, arr in arrays.items()
    }
