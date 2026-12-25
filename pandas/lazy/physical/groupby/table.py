"""
The state of a streamed group-by with many groups in no order: one table of all
groups, which every batch is added to (lazy_dev/docs/LARGER_THAN_MEMORY.md).

A key that comes a few times in the whole input hardly comes twice in a batch, so
nothing is gained by grouping a batch alone, and to bring its rows together by
splitting them moves every row, over and over, past the budget also to disk.
Here a row is added to its group where it is. The keys are packed into one 64-bit
number (physical/seen_keys.py), the table is cut into regions by a hash of it, and
each thread takes the rows of its regions, so they share nothing.

When the budget has no room for more groups, a region lets no new one in: rows of
the groups it has are added, the others go the way of a group-by without this
table. A group is so either here or there, never in both.
"""

from __future__ import annotations

from collections import deque
import functools
import itertools
import math
import threading
from typing import TYPE_CHECKING

import numpy as np

from pandas._libs.lazy_rows import (
    add_to_groups,
    move_groups,
    rows_by_region,
)

from pandas.lazy.backends.numpy.core import _argsort
from pandas.lazy.physical.groupby.dense import (
    is_float,
    is_whole,
)
from pandas.lazy.physical.late import n_rows
from pandas.lazy.physical.seen_keys import (
    pack_plan,
    packed,
    unpacked,
)
from pandas.lazy.threads import (
    shared_pool,
    thread_count,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Sequence,
    )

    from pandas.lazy.backends.types import (
        AggSpec,
        ArrayDict,
    )
    from pandas.lazy.physical.seen_keys import PackedColumn

_REGIONS = 64
# A region has at most this share of its records in use, and takes more memory
# in one of these steps
_FULL = 0.85
_GROWTH = (2.0, 1.25)
_FEWEST_RECORDS = 32
# The table is made when at least this share of the groups may fit
_WORTH = 0.25
# Rows whose keys are packed at once
_PACKED_ROWS = 1 << 16
# Rows and their numbers are held in 32 bits
MOST_ROWS = (1 << 32) - 2

# (aggregate, float values) -> the kernel's step for input rows, the one for
# partial tables, the type it is held in
_COUNT_ROWS = 2
_MIN_ROW = 10
_STEPS: dict[tuple[str, bool], tuple[int, int, str]] = {
    # (a partial sum that is NaN met infinities of both signs, and stays NaN)
    ("sum", True): (0, 8, "<f8"),
    ("sum", False): (1, 1, "<i8"),
    ("count", False): (_COUNT_ROWS, 9, "<u4"),
    ("count", True): (3, 9, "<u4"),
    ("min", True): (4, 4, "<f8"),
    ("max", True): (5, 5, "<f8"),
    ("min", False): (6, 6, "<i8"),
    ("max", False): (7, 7, "<i8"),
}


def estimated_groups(rows_seen: int, groups_seen: int) -> float:
    """Estimate how many groups the whole input has from its first rows.

    If keys come at random, ``n`` rows of ``G`` groups show about
    ``G * (1 - exp(-n / G))`` of them. This is solved for ``G`` by bisection, as
    it has no simple closed form.
    """
    if groups_seen >= rows_seen:
        return math.inf  # no key came twice: nothing to go by
    # Bisect on the mean rows per group, n / G: the more there are, the smaller
    # the share of the rows that show a new group.
    new_share = groups_seen / rows_seen
    low, high = 0.0, rows_seen / max(groups_seen, 1)
    for _ in range(50):  # (to about the precision of a float)
        per_group = (low + high) / 2
        if -math.expm1(-per_group) / per_group > new_share:
            low = per_group
        else:
            high = per_group
    return rows_seen / high


class GroupTable:
    """The aggregates ``specs`` of the groups of ``keys``; ``first_row`` is the
    one that is the least number of a group's rows, if any. ``arrays``: some of
    the rows, ``like``: a table of the groups as the group-by makes it, both for
    the types. ``reserve`` is asked for the
    bytes of the table, ``release`` gives them back."""

    def __init__(
        self,
        keys: list[str],
        specs: Sequence[AggSpec],
        first_row: str | None,
        arrays: ArrayDict,
        like: ArrayDict,
        reserve: Callable[[int], bool],
        release: Callable[[int], None],
    ) -> None:
        self.keys = keys
        self.specs = specs
        self.first_row = first_row
        self.like = like
        self._reserve = reserve
        self._release = release
        self.columns: list[PackedColumn] = []
        self.regions: list[np.ndarray] = []
        # the threads' shares of them, and the regions where one ends
        self.lanes: list[_Lane] = []
        self.cuts = np.zeros(1, dtype=np.int64)
        self.counts = np.zeros(_REGIONS, dtype=np.int64)
        self.most = np.zeros(_REGIONS, dtype=np.int64)
        self.sizes = np.zeros(_REGIONS, dtype=np.int64)
        # regions that take no new group any more
        self.closed = np.zeros(_REGIONS, dtype=bool)
        # the records a region needs in the end, as far as is known
        self.expected = 0
        # rows added, and those left to the caller
        self.added = self.left = 0
        # whether an aggregate is of floats; where a record has it, and how
        self.floats = {
            out: func != "count" and is_float(arrays[col]) for out, col, func in specs
        }
        self.fields: dict[str, tuple[int, str]] = {}
        self.width = 8
        for out, _, func in specs:
            held = "<u4" if out == first_row else _STEPS[func, self.floats[out]][2]
            self.fields[out] = (self.width, held)
            self.width += int(held[2])

    def __len__(self) -> int:
        return int(self.counts.sum())

    def start(self, arrays: ArrayDict, rows_seen: int, groups: float) -> bool:
        """Make the table, for about ``groups`` groups of keys like those of
        ``arrays``. False when the keys do not fit a number, or too few of the
        groups the budget."""
        columns = pack_plan(arrays, self.keys)
        if columns is None:
            return False
        self.columns = columns
        # (for no more than there may be soon: the table can grow)
        needed = self._records(groups)
        first = min(needed, self._records(16 * rows_seen))
        if needed > first:
            # is there room for enough of them?
            size = _REGIONS * self._bytes_of(int(_WORTH * needed))
            if not self._reserve(size):
                return False
            self._release(size)
        self.expected = needed
        while not self._reserve(_REGIONS * self._bytes_of(first)):
            if first < _WORTH * needed or first <= _FEWEST_RECORDS:
                return False
            first = max(first * 3 // 4, _FEWEST_RECORDS)
        self.regions = [self._region(first) for _ in range(_REGIONS)]
        self.sizes[:] = first
        self.most[:] = int(first * _FULL)
        n = min(thread_count(), _REGIONS)
        self.cuts = np.arange(n + 1) * _REGIONS // n
        self.lanes = [
            _Lane(self, i, lo, hi)
            for i, (lo, hi) in enumerate(itertools.pairwise(self.cuts.tolist()))
        ]
        return True

    def _records(self, groups: float) -> int:
        """The records of a region for its part of ``groups``."""
        mean = groups / _REGIONS
        # (some regions get more than others)
        return max(int((mean + 4 * math.sqrt(mean)) / _FULL), _FEWEST_RECORDS)

    def _bytes_of(self, records: int) -> int:
        """The bytes of a region (see ``add_to_groups``)."""
        return 4 * -(-(records * (self.width + 1) + 8) // 4)

    def _region(self, records: int) -> np.ndarray:
        return np.zeros(self._bytes_of(records) // 4, dtype=np.uint32)

    def takes(self, specs: Sequence[AggSpec], arrays: ArrayDict) -> bool:
        """Whether ``arrays`` can be added: whole numbers and floats, of the
        kind the table holds (a computed column may be whole numbers in some
        batches and floats in others)."""
        for out, col, func in specs:
            floats = is_float(arrays[col])
            if func not in ("sum", "count", "min", "max") or not (
                floats or is_whole(arrays[col])
            ):
                return False
            if func != "count" and self.floats[out] != floats:
                return False
        return True

    def add(
        self,
        arrays: ArrayDict,
        specs: Sequence[AggSpec],
        chosen: np.ndarray | None,
        merges: bool = False,
    ) -> AddedRows:
        """Add the rows ``chosen`` (None: all), or a partial table with the
        ``specs`` that merge it (``merges``), after those before them. This does
        not wait for it."""
        steps: list[tuple[int, int, np.ndarray | None]] = []
        for (out, _, func), (_, col, _) in zip(self.specs, specs, strict=True):
            floats = is_float(arrays[col])
            if out == self.first_row:
                kind = _MIN_ROW
            elif merges:
                kind = _STEPS[func, floats][1]
            else:
                kind = _STEPS[func, floats][0]
            values = None
            if kind != _COUNT_ROWS:
                values = np.ascontiguousarray(
                    arrays[col], dtype=np.float64 if floats else np.int64
                )
            steps.append((kind, self.fields[out][0], values))
        rows = AddedRows(self, arrays, chosen, steps)
        for lane in self.lanes:
            lane.put(rows)
        return rows

    def add_lane(
        self, rows: AddedRows, chosen: np.ndarray, lo: int, hi: int
    ) -> np.ndarray:
        """Add the rows ``chosen``, those of the regions ``lo:hi``, which grow as
        they fill; the ones whose group has no place, ascending."""
        out = np.empty(len(chosen), dtype=np.int64)
        while True:
            n = add_to_groups(
                rows.keys,
                chosen,
                self.regions,
                self.sizes,
                self.counts,
                self.most,
                lo,
                hi,
                self.width,
                rows.steps,
                out,
            )
            left = out[:n].copy()
            full = [i for i in range(lo, hi) if self.counts[i] >= self.most[i]]
            grown = [self._grow(i) for i in full] if n else []
            if not any(grown):
                return left
            chosen = left

    def _grow(self, i: int) -> bool:
        """More records for region ``i``; False when there is no memory."""
        if self.closed[i]:
            return False
        old, records = self.regions[i], int(self.sizes[i])
        for factor in _GROWTH:
            more = int(records * factor) + 1
            if records < self.expected < more:
                more = self.expected
            if self._reserve(self._bytes_of(more)):
                new = self._region(more)
                move_groups(old, records, new, more, self.width)
                self.regions[i] = new
                self.sizes[i] = more
                self.most[i] = int(more * _FULL)
                self._release(self._bytes_of(records))
                return True
        self.closed[i] = True
        return False

    def pieces(self) -> list[tuple[int, Callable[[], ArrayDict]]]:
        """The groups by region: about the bytes of each piece, and what reads
        it, once."""
        return [
            (2 * region.nbytes, functools.partial(self._read, i))
            for i, region in enumerate(self.regions)
        ]

    def _read(self, i: int) -> ArrayDict:
        record = np.dtype(
            {
                "names": ["key", *(f"f{j}" for j in range(len(self.specs)))],
                "formats": ["<u8", *(kind for _, kind in self.fields.values())],
                "offsets": [0, *(offset for offset, _ in self.fields.values())],
                "itemsize": self.width,
            }
        )
        region = self.regions[i]
        records = region[: int(self.sizes[i]) * self.width // 4]
        table = records.view(record)
        held = table["key"]
        at = np.flatnonzero(held)
        if self.first_row is not None:
            # (the pieces are put together in that order)
            names = [name for name, _, _ in self.specs]
            first = table[f"f{names.index(self.first_row)}"][at]
            at = at[_argsort(np.ascontiguousarray(first))]
        out = unpacked(held[at], self.columns, self.like)
        for j, (name, _, _) in enumerate(self.specs):
            like = self.like[name]
            assert isinstance(like, np.ndarray)
            out[name] = table[f"f{j}"][at].astype(like.dtype, copy=False)
        del table, held, records
        self._give_back(i)
        return out

    def _give_back(self, i: int) -> None:
        size = self.regions[i].nbytes
        self.regions[i] = np.zeros(0, dtype=np.uint32)
        self._release(size)

    def close(self) -> None:
        """Let go of the groups not read. (No rows may be on their way.)"""
        for i in range(len(self.regions)):
            self._give_back(i)
        self.regions = []


class AddedRows:
    """A batch on its way into a table."""

    def __init__(
        self,
        table: GroupTable,
        arrays: ArrayDict,
        chosen: np.ndarray | None,
        steps: list[tuple[int, int, np.ndarray | None]],
    ) -> None:
        self.table = table
        self.chosen = chosen
        self.steps = steps
        n = n_rows(arrays)
        self.keys = np.empty(n, dtype=np.uint64)
        self._columns = {c.name: arrays[c.name] for c in table.columns}
        n_lanes = len(table.lanes)
        # the rows by lane, in pieces of the batch
        self._piece = max(-(-n // n_lanes), _PACKED_ROWS)
        pieces = range(0, n, self._piece)
        self._rows: list[list[np.ndarray]] = [[] for _ in pieces]
        self._to_pack = deque(enumerate(pieces))
        self._lock = threading.Lock()
        self._unpacked = len(self._to_pack)
        self._packed = threading.Event()
        if not n:
            self._packed.set()
        self._left: list[np.ndarray] = [np.zeros(0, dtype=np.int64)] * n_lanes
        self._running = n_lanes
        self._done = threading.Event()
        self._error: BaseException | None = None

    def run(self, lane: _Lane) -> None:
        """Do the part of one lane."""
        try:
            self._pack()
            if self._error is None:
                self._left[lane.number] = np.concatenate(
                    [
                        self.table.add_lane(self, rows[lane.number], lane.lo, lane.hi)
                        for rows in self._rows
                    ]
                    or [np.zeros(0, dtype=np.int64)]
                )
        except BaseException as err:
            self._error = err
        with self._lock:
            self._running -= 1
            last = not self._running
        if last:
            self._done.set()

    def _pack(self) -> None:
        """Pack the keys and tell whose rows they are, with the other lanes that
        are at this batch."""
        while True:
            try:
                i, lo = self._to_pack.popleft()
            except IndexError:
                break
            try:
                hi = lo + self._piece
                part = {name: arr[lo:hi] for name, arr in self._columns.items()}
                keys = packed(part, self.table.columns, missing_has_key=False)
                self.keys[lo:hi] = keys
                chosen = self.chosen
                if chosen is not None:
                    chosen = chosen[slice(*np.searchsorted(chosen, [lo, hi]))]
                rows = np.empty(
                    len(keys) if chosen is None else len(chosen), dtype=np.int64
                )
                ends = rows_by_region(keys, chosen, lo, self.table.cuts, rows)
                self._rows[i] = np.split(rows, ends[:-1])
            except BaseException as err:
                self._error = err
            with self._lock:
                self._unpacked -= 1
                last = not self._unpacked
            if last:
                self._packed.set()
        self._packed.wait()

    def left(self) -> np.ndarray:
        """Wait for the rows; those whose group has no place, ascending."""
        self._done.wait()
        if self._error is not None:
            raise self._error
        left = np.concatenate(self._left)
        left.sort()
        n = len(self.keys) if self.chosen is None else len(self.chosen)
        self.table.left += len(left)
        self.table.added += n - len(left)
        return left

    def wait(self) -> None:
        self._done.wait()


class _Lane:
    """The regions ``lo:hi`` of a table. The batches are added to them one after
    the other, whether or not other lanes are done with them."""

    def __init__(self, table: GroupTable, number: int, lo: int, hi: int) -> None:
        self.table = table
        self.number = number
        self.lo = lo
        self.hi = hi
        self._queue: deque[AddedRows] = deque()
        self._busy = False
        self._lock = threading.Lock()

    def put(self, rows: AddedRows) -> None:
        with self._lock:
            self._queue.append(rows)
            if self._busy:
                return
            self._busy = True
        shared_pool("lazy-group-places").submit(self._work)

    def _work(self) -> None:
        while True:
            with self._lock:
                if not self._queue:
                    self._busy = False
                    return
                rows = self._queue.popleft()
            rows.run(self)
