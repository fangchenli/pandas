"""
A streamed join chain whose other tables do not fit, joined part by part.

The tables that would not fit (``join_memory.split_tables``) are not kept
whole. Each is read batch by batch and its rows written to ``PARTS``
temporary files by its join key. How large the tables are is then known, and
with it into how many groups of parts each has to be cut to fit. The table
that streams is written to files too, by the same rule on the columns that
probe the split tables, one file for each combination of groups; a row then
meets every row it joins to in the run over its combination. Rows that the
chain's other tables rule out are not written. Last, the chain runs once for
each combination, with those groups as its tables and that file's rows as
its batches. An inner join's result is the union of the runs'.

The tables below a split table in the join tree, and the others, are built
once and kept through all runs (``jointree.KeptTables.renew``).
"""

from __future__ import annotations

import functools
import itertools
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    cast,
)

import numpy as np

from pandas.lazy import engine_entry
from pandas.lazy.backends.budget import arrays_nbytes
from pandas.lazy.physical.base import (
    StreamedBatches,
    concat_batches,
)
from pandas.lazy.physical.groupby_stream import (
    gathered,
    read_ahead,
)
from pandas.lazy.physical.join import take_all_columns
from pandas.lazy.physical.join_memory import (
    KEPT_SHARE,
    SplitTable,
    batch_rows,
    probes_from,
)
from pandas.lazy.physical.late import n_rows
from pandas.lazy.physical.partitions import (
    PART_BITS,
    PARTS,
    InTurn,
    Partitions,
    Placed,
    in_one_piece,
    key_hashes,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Generator,
        Iterable,
        Iterator,
    )

    from pandas.lazy.backends.budget import MemoryBudget
    from pandas.lazy.backends.types import ArrayDict
    from pandas.lazy.physical.base import ExecutionContext
    from pandas.lazy.physical.join import PhysicalJoinChain

# What the kept tables of a chain that is split take of the budget: less
# than makes it split, as its files are read back in batches meanwhile
_RUN_SHARE = 0.3
# The streamed table goes to at most 2**_MAX_BITS files
_MAX_BITS = 7
# The batches being put in the order of their parts take this share at most
_PLACING_SHARE = 0.2
# The seen keys of a filtered table that is split take this share
_SEEN_SHARE = 0.05
# The other tables test the streamed rows before they are written while
# that keeps at most this share of them
_WORTH_TESTING = 0.9


@dataclass
class Run:
    """One run of a chain: the tables that change for it (base: what gives
    its rows) and the batches of the streamed table."""

    tables: dict[int, Callable[[], ArrayDict]]
    batches: Iterable[ArrayDict]


@dataclass
class _Link:
    """A join of two tables of a chain, as ``run_chain`` reads a step."""

    pairs: list[tuple[str, str]]
    how: str = "inner"

    def key_pairs(self) -> list[tuple[str, str]]:
        return self.pairs


class _Written:
    """A split table: its batches as they came, until ``to_files`` writes
    them to its parts on disk, and the groups those are read in."""

    def __init__(
        self, table: SplitTable, source: StreamedBatches, budget: MemoryBudget
    ) -> None:
        self.table = table
        self.source = source
        self.budget = budget
        self.bits = 0
        self.nbytes = 0
        self.n_rows = 0
        self.batches: list[ArrayDict] = []
        self.parts: Partitions | None = None
        self.counts = np.zeros(PARTS, dtype=np.int64)
        self.placing = InTurn(self._append, budget.share(_PLACING_SHARE))
        # for a table that a filter cuts down: whether a key with this hash
        # was seen (its first ``log2(len(seen))`` bits), which rules out
        # most rows of the streamed table without a match
        self.seen: np.ndarray | None = None

    def add(self, batch: ArrayDict) -> None:
        self.nbytes += arrays_nbytes(batch)
        self.n_rows += n_rows(batch)
        if self.parts is None:
            self.batches.append(batch)
        else:
            self._write(batch)

    def to_files(self) -> None:
        """Write what came so far to files, and what comes next."""
        folder = self.budget.spill_dir()
        self.parts = Partitions(self.table.keys, 0, f"j{id(self):x}", folder)
        if self.table.filtered:
            slots = self.budget.share(_SEEN_SHARE).bit_length() - 1
            self.seen = np.zeros(1 << slots, dtype=bool)
        batches, self.batches = self.batches, []
        while batches:
            self._write(batches.pop())

    def _write(self, batch: ArrayDict) -> None:
        size = 2 * arrays_nbytes(batch)
        self.placing.submit(size, functools.partial(self._placed, batch))

    def _placed(self, batch: ArrayDict) -> Placed:
        assert self.parts is not None
        batch = in_one_piece(batch)
        if self.seen is not None:
            self.seen[self._slots(batch, self.table.keys)] = True
        return self.parts.placed_at(batch, self.table.parts(batch, self.table.keys))

    def _append(self, placed: Placed) -> None:
        assert self.parts is not None
        self.counts += np.diff(placed.bounds)
        self.budget.spilled_bytes += self.parts.append(placed)

    def finish(self) -> None:
        """The table was read: finish its files."""
        self.placing.finish()
        if self.parts is not None:
            self.parts.close()

    def _slots(self, arrays: ArrayDict, keys: list[str]) -> np.ndarray:
        assert self.seen is not None
        shift = np.uint64(65 - len(self.seen).bit_length())
        return (key_hashes(arrays, keys) >> shift).astype(np.intp)

    def may_match(self, batch: ArrayDict) -> np.ndarray:
        """Whether each row of the streamed table may join to this one."""
        assert self.seen is not None
        return self.seen[self._slots(batch, self.table.root_keys)]

    def held(self) -> int:
        """About the bytes the largest group and its lookup take."""
        if self.parts is None or not self.bits:
            return self.table.held(self.nbytes, self.n_rows)
        sizes = np.reshape(self.parts.sizes, (1 << self.bits, -1)).sum(axis=1)
        counts = self.counts.reshape(1 << self.bits, -1).sum(axis=1)
        largest = int(counts.argmax())
        return self.table.held(int(sizes[largest]), int(counts[largest]), self.bits)

    def expected(self) -> int:
        """About the bytes the table and its lookup will take, as far as is
        known while it is read."""
        read = self.table.held(self.nbytes, self.n_rows)
        return read if self.table.filtered else max(read, self.table.size)

    def rows(self, group: int) -> int:
        return int(self.counts.reshape(1 << self.bits, -1)[group].sum())

    def read(self, group: int) -> ArrayDict:
        """The rows of one of the ``2**bits`` groups of parts."""
        if self.parts is None:
            return concat_batches(self.batches, self.source.schema)
        width = PARTS >> self.bits
        parts = range(group * width, (group + 1) * width)
        return concat_batches([self.parts.read(i) for i in parts], self.source.schema)

    def remove(self) -> None:
        self.batches = []
        if self.parts is not None:
            for i in range(PARTS):
                self.parts.remove(i)


def split_runs(
    chain: PhysicalJoinChain | None,
    context: ExecutionContext,
    base_arrays: list[ArrayDict | StreamedBatches],
    slot: int,
    splits: dict[int, SplitTable],
    keep_unmatched: bool = False,
    keep_split: bool = False,
) -> Iterator[Run]:
    """The runs that give ``chain``'s result, base ``slot`` streaming and
    the tables of ``splits`` cut into groups (see the module). Without a
    ``chain`` those are all its tables. ``keep_unmatched``: every row of the
    streamed table is in some run, not only those that may have a match;
    ``keep_split``: so is every row of a split table."""
    budget = context.memory_budget
    assert budget is not None
    streamed = cast("StreamedBatches", base_arrays[slot])
    kept = sum(
        arrays_nbytes(arrays)
        for arrays in base_arrays
        if not isinstance(arrays, StreamedBatches)
    )
    written: list[_Written] = []
    files = None
    try:
        written += [
            _Written(table, cast("StreamedBatches", base_arrays[i]), budget)
            for i, table in splits.items()
        ]
        _read_tables(written, budget.share(KEPT_SHARE) - kept, context)
        budget.trim()
        _choose_groups(written, kept, budget)
        # those that filters left small enough are tables like the others
        arrays = list(base_arrays)
        whole: dict[int, Callable[[], ArrayDict]] = {}
        for w in [w for w in written if not w.bits]:
            table = w.read(0)
            arrays[w.table.base] = table
            whole[w.table.base] = functools.partial(dict, table)
            w.remove()
            written.remove(w)
        if not written:
            yield Run(whole, streamed.execute_batches(context))
            return
        rows = batch_rows(budget, streamed.schema)
        files = Partitions(
            [],
            0,
            f"r{id(streamed):x}",
            budget.spill_dir(),
            n_parts=1 << sum(w.bits for w in written),
        )
        splitting = {w.table.base for w in written}
        batches = streamed.execute_batches(context)
        if chain is not None:
            batches = _tested(chain, arrays, slot, splitting, context)
        for w in written:
            if w.seen is not None and not keep_unmatched:
                batches = _matching(w, batches)
        _place_streamed(files, gathered(batches, rows), written, budget)
        for w in written:
            w.seen = None
        budget.trim()
        # the smallest table changes most often
        order = sorted(range(len(written)), key=lambda j: -written[j].held())
        before: dict[int, int] = {}
        for groups in itertools.product(*(range(1 << written[j].bits) for j in order)):
            now = dict(zip(order, groups, strict=True))
            file = 0
            for j, w in enumerate(written):
                file = file << w.bits | now[j]
            rows_of = [written[j].rows(g) for j, g in now.items()]
            if (files.sizes[file] or (keep_split and any(rows_of))) and (
                keep_unmatched or all(rows_of)
            ):
                tables = {
                    written[j].table.base: functools.partial(written[j].read, g)
                    for j, g in now.items()
                    if before.get(j) != g
                }
                ahead = cast(
                    "Generator[ArrayDict]", read_ahead(files.batches(file, rows))
                )
                try:
                    yield Run(whole | tables, ahead)
                finally:
                    # (nothing may still read the file)
                    ahead.close()
                before, whole = now, {}
            files.remove(file)
    finally:
        for w in written:
            w.remove()
        if files is not None:
            for i in range(files.n_parts):
                files.remove(i)


def _read_tables(
    written: list[_Written], limit: int, context: ExecutionContext
) -> None:
    """Read the split tables: into memory as long as they may all stay
    under ``limit`` bytes, else to files."""
    on_disk = False
    for w in written:
        for batch in itertools.chain([None], w.source.execute_batches(context)):
            if batch is not None:
                w.add(batch)
            if not on_disk and sum(t.expected() for t in written) > limit:
                on_disk = True
                for t in written:
                    t.to_files()
    for w in written:
        w.finish()


def _choose_groups(written: list[_Written], kept: int, budget: MemoryBudget) -> None:
    """Cut the tables into groups (``bits``) until one of each, with the
    ``kept`` bytes of the others, fits; the largest first."""
    if kept + sum(w.held() for w in written) <= budget.share(KEPT_SHARE):
        return
    limit = max(budget.share(_RUN_SHARE) - kept, budget.share(_RUN_SHARE / 3))
    for _ in range(_MAX_BITS):
        cut = [w for w in written if w.bits < PART_BITS]
        if not cut or sum(w.held() for w in written) <= limit:
            return
        max(cut, key=_Written.held).bits += 1


def _place_streamed(
    files: Partitions,
    batches: Iterable[ArrayDict],
    written: list[_Written],
    budget: MemoryBudget,
) -> None:
    """Write the streamed table's rows to their ``files``."""

    def placed(batch: ArrayDict) -> Placed:
        batch = in_one_piece(batch)
        return files.placed_at(batch, _files_of(batch, written))

    def append(placed: Placed) -> None:
        budget.spilled_bytes += files.append(placed)

    placing = InTurn(append, budget.share(_PLACING_SHARE))
    for batch in batches:
        placing.submit(2 * arrays_nbytes(batch), functools.partial(placed, batch))
    placing.finish()
    files.close()


def _files_of(batch: ArrayDict, written: list[_Written]) -> np.ndarray:
    """The file of each row of the streamed table: the group of each split
    table that it can join to, as one number."""
    file: np.ndarray | None = None
    for w in written:
        part = w.table.parts(batch, w.table.root_keys)
        part >>= PART_BITS - w.bits
        if file is None:
            file = part
        else:
            file <<= w.bits
            file |= part
    assert file is not None
    return file


def _tested(
    chain: PhysicalJoinChain,
    base_arrays: list[ArrayDict | StreamedBatches],
    slot: int,
    splits: set[int],
    context: ExecutionContext,
) -> Iterator[ArrayDict]:
    """The streamed table's batches without the rows that the tables kept
    whole have no match for, as long as that drops enough of them."""
    streamed = cast("StreamedBatches", base_arrays[slot])
    batches = streamed.execute_batches(context)
    probes = probes_from(chain, slot) or {}
    place = {slot: 0}
    links = []
    for i, probe in probes.items():
        if i not in splits and probe.parent in place:
            place[i] = len(place)
            links.append(_Link(list(zip(probe.parent_keys, probe.keys, strict=True))))
    if not links:
        yield from batches
        return
    kept = engine_entry.kept_tables()
    tables = [cast("ArrayDict", base_arrays[i]) for i in place]
    try:
        for batch in batches:
            tables[0] = batch
            ran = engine_entry.run_chain(
                tuple(links), tables, names=set(batch), root=0, kept=kept
            )
            n = n_rows(batch)
            rows = None if ran is None else ran[0].indices[0]
            if rows is None:
                yield batch
                break
            # (a row with several matches is kept once: the runs join it)
            match = np.zeros(n, dtype=bool)
            match[rows] = True
            yield _rows_of(batch, match)
            if np.count_nonzero(match) > _WORTH_TESTING * n:
                break
    finally:
        kept.release()
    yield from batches


def _matching(w: _Written, batches: Iterator[ArrayDict]) -> Iterator[ArrayDict]:
    """The streamed table's batches without the rows that a split table has
    no match for, as long as that drops enough of them."""
    for batch in batches:
        match = w.may_match(batch)
        yield _rows_of(batch, match)
        if np.count_nonzero(match) > _WORTH_TESTING * len(match):
            break
    yield from batches


def _rows_of(batch: ArrayDict, match: np.ndarray) -> ArrayDict:
    rows = np.flatnonzero(match)
    if len(rows) == len(match):
        return batch
    return dict(take_all_columns(batch, rows, late=False))
