"""
A group-by that takes its input batch by batch and spills past the memory
budget (lazy_dev/docs/LARGER_THAN_MEMORY.md).

The pipeline engine hands a group-by over a file scan its batches as they
are read (``StreamedBatches``), instead of joining them into whole columns
first. Two routes:

- Every aggregate merges from a small state (sum, count, min, max, first,
  last, any, all, product, and the mean of NumPy numbers): each batch is
  aggregated on its own with the in-memory group-by, and the partial tables
  are merged by the same group-by with the merge functions. Few groups
  (TPC-H q1) never hold more than a batch.
- Otherwise the rows of the columns read are kept.

Past the operator's share of the budget the state is split by a hash of
the group keys into ``PARTS`` parts (partitions.py), in memory and then on
disk. Each part holds whole groups, so it is finished alone; a part still too
large is split again by other bits of the hash. Each group carries the first
input row it was seen at, by which the groups of all parts are put in the
first-appearance order of the in-memory paths (``InputOrder``) where that is
seen. An input in the order of its first key needs neither: see
groupby/sorted_run.py. A consumer that takes batches gets the groups in pieces.

Text keys are numbered as they are read (groupby/numbered.py). Rows whose texts got no
number, as the budget was used up, have a second state of their own.
"""

from __future__ import annotations

from collections import deque
import contextlib
import dataclasses
from dataclasses import dataclass
import functools
from itertools import chain
import math
from typing import (
    TYPE_CHECKING,
    TypeVar,
)

import numpy as np
import pyarrow as pa

from pandas.lazy.backends.arrow.chunks import one_chunk
from pandas.lazy.backends.arrow.groupby import distinct_rows
from pandas.lazy.backends.budget import arrays_nbytes
from pandas.lazy.backends.numpy.core import stable_argsort
from pandas.lazy.backends.types import n_rows
from pandas.lazy.physical import batching
from pandas.lazy.physical.base import (
    SELECTION_COL,
    PrecomputedInput,
    concat_batches,
)
from pandas.lazy.physical.batching import (
    gathered,
    stream_rows,
    with_first,
)
from pandas.lazy.physical.by_parts import (
    INPUT_ROW,
    in_input_order,
)
from pandas.lazy.physical.gather import take_all_columns
from pandas.lazy.physical.groupby.dense import (
    DenseGroups,
    is_float,
    is_whole,
)
from pandas.lazy.physical.groupby.numbered import (
    NumberedKeys,
    text_keys,
)
from pandas.lazy.physical.groupby.partials import (
    _group_by,
    _plan,
    _with_floats,
    merged,
    part_group_by,
    shaped,
)
from pandas.lazy.physical.groupby.places import aggregates_by_place
from pandas.lazy.physical.groupby.sorted_run import SortedRun
from pandas.lazy.physical.groupby.table import (
    MOST_ROWS,
    GroupTable,
    estimated_groups,
)
from pandas.lazy.physical.partitions import (
    MAX_LEVEL,
    PARTS,
    RESPLIT_ROWS,
    STATE_SHARE,
    InTurn,
    Partitions,
    bounded_map,
    grouped,
)
from pandas.lazy.physical.seen_keys import (
    key_words,
    pack_plan,
)
from pandas.lazy.physical.text_codes import (
    rows_at,
    text_codes,
)
from pandas.lazy.threads import shared_pool

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Generator,
        Iterable,
        Iterator,
        Mapping,
    )

    from pandas.lazy.backends.budget import MemoryBudget
    from pandas.lazy.backends.types import (
        AggSpec,
        ArrayDict,
        ArrayLike,
    )
    from pandas.lazy.physical.base import ExecutionContext
    from pandas.lazy.physical.groupby.aggregate import PhysicalHashAggregate
    from pandas.lazy.physical.groupby.partials import _Plan
    from pandas.lazy.physical.groupby.table import AddedRows
    from pandas.lazy.physical.partitions import Placed


# rows gathered from the scan's batches before each partial aggregate,
# at most (fewer under a small budget: see ``stream_rows``)
T = TypeVar("T")

# The batches being put in the order of their parts take this share at most
_PLACING_SHARE = 0.2

# The parts, or pieces, being finished take this share at most
_WORK_SHARE = 0.5

# Rows of an input in the order of its first key finished at once
_RUN_ROWS = 1 << 18

# Groups of the first batch from which a place for each key may pay
_MANY_GROUPS = 1 << 10

# The texts of numbered keys take this share of the state's at most
_TEXTS_SHARE = 0.6

# Text keys are numbered for speed where at most this share of a sample's rows has
# a new one, and the keys fit a table if each had so many
_NEW_TEXTS = 0.9
_TEXTS_SAMPLED = 1 << 16
_MANY_TEXTS = 1 << 28

# Batches on their way into a table of groups at once, at most
_BATCHES_ADDED = 4

# Bytes a held input row costs by the end, as a multiple of its own
_RAW_FINISH_FACTOR = 3

# Batches are made partial tables, rather than added to a table of all groups, where
# that leaves at most this share of the rows
_LEAST_SHRUNK = 0.25
# (and whatever else would do, where it leaves this)
_FEW_GROUPS = 1 / 16

# Kept rows become a partial table when it has at most this share of them
_REGROUP_RATIO = 4


@dataclass
class _Piece:
    """Rows a group-by holds: a partial table (which has its groups' first
    input rows), or input rows whose first is input row ``start`` and,
    with ``rows``, at those positions from it (a deferred filter kept
    them)."""

    arrays: ArrayDict
    start: int | None = None
    rows: np.ndarray | None = None

    def with_first_rows(self, name: str | None) -> ArrayDict:
        """The arrays with each row's input row as ``name`` (if any)."""
        if self.start is None or name is None:
            return self.arrays
        n = n_rows(self.arrays)
        at = (
            np.arange(self.start, self.start + n, dtype=np.int64)
            if self.rows is None
            else self.rows.astype(np.int64) + self.start
        )
        return {**self.arrays, name: at}

    def of_rows(self, rows: np.ndarray) -> _Piece:
        """The piece of ``rows``, ascending, of these."""
        arrays = dict(take_all_columns(self.arrays, rows, late=False))
        at = rows if self.rows is None else self.rows[rows]
        return _Piece(arrays, self.start, None if self.start is None else at)


class _Streamed:
    """The running state of one streamed group-by."""

    def __init__(
        self, node: PhysicalHashAggregate, plan: _Plan, context: ExecutionContext
    ) -> None:
        self.node = node
        self.plan = plan
        self.floats = plan.floats
        self.budget: MemoryBudget | None = context.memory_budget
        self.cap = None if self.budget is None else self.budget.share(STATE_SHARE)
        sub = context.clone_for_subplan()
        sub.preserve_index = False
        self.sub = sub
        # the group-by run on each batch and on each merge: the filter on
        # the result and the top groups apply to the finished result only
        self.helper = dataclasses.replace(
            node, having=None, keys_only=False, top_groups=None
        )
        self.pending: list[_Piece] = []
        self.held = 0
        self.parts: Partitions | None = None
        self.placing = InTurn(
            self._append,
            None if self.budget is None else self.budget.share(_PLACING_SHARE),
        )
        self.n_partials = 0
        # the plan with partial tables, while the rows are kept for now
        # (see ``_compact``)
        self.partial_plan: _Plan | None = None
        # the parts' rows made into partial tables, part by part, and the
        # plan they follow
        self.compacted: Partitions | None = None
        self.compacted_plan: _Plan | None = None
        # while the input comes in the order of its first key: what is held
        # is pieces of whole groups, in one part once on disk
        self.run: SortedRun | None = None
        self.run_on_disk: Partitions | None = None
        self.started = False
        # a place for each value of a key of close whole numbers, which the
        # batches are added to; None until, and unless, that will do
        self.dense: DenseGroups | None = None
        self.may_be_dense = len(plan.group_cols) == 1 and plan.partial is not None
        self.dense_from = 0
        # a table of all groups, as far as they fit, which the batches are
        # added to, and the plan of its partial tables; what is held besides
        # are rows of other groups
        self.table: GroupTable | None = None
        self.table_plan: _Plan | None = None
        # the batches on their way there: bytes, rows, what takes the others
        self.adding: deque[tuple[int, AddedRows, Callable[[np.ndarray], None]]] = (
            deque()
        )
        self.may_be_table = bool(plan.group_cols) and plan.partial is not None
        # about how many groups there are, by those of the first batch, and the share
        # of its rows that these are
        self.groups = 0.0
        self.new_share = 1.0
        # partial tables are split by key from the first on
        self.splits_partials = False
        # there were more groups in a later batch than in the first
        self.has_more_groups = False
        # the keys are the numbers of texts, given back at the end; the groups with
        # a text that has none, apart
        self.numbers: NumberedKeys | None = None
        self.others: _Streamed | None = None
        # the plan of the partial tables that all groups are to come as
        self.as_partials: _Plan | None = None
        # a partial table, for the types of its columns
        self.like: ArrayDict = {}
        self.n_input = 0
        # the share of the parts whose groups were handed out
        self.done = 0.0

    # -- batches ----------------------------------------------------------

    def add(self, batch: ArrayDict, offset: int) -> None:
        """Take a batch whose first row is input row ``offset``."""
        self.n_input = offset + n_rows(batch)
        plan = self.plan
        relevant = list(
            dict.fromkeys([*plan.group_cols, *(c for _, c, _ in plan.specs)])
        )
        arrays: ArrayDict = {c: batch[c] for c in relevant}
        selection = batch.get(SELECTION_COL)
        rows = None
        if selection is not None:
            selection = np.asarray(selection, dtype=bool)
            if selection.all():
                selection = None
            else:
                rows = np.flatnonzero(selection)
        if self.may_be_dense and self.like:
            if self._add_dense(arrays, selection, offset):
                return
            self._end_dense()
        if self.may_be_table and self.like and self._add_table(arrays, rows, offset):
            return
        self._add_rows(arrays, rows, selection, offset)

    def add_apart(self, arrays: ArrayDict) -> None:
        """Take rows with their ``INPUT_ROW``, or a partial table."""
        if INPUT_ROW in arrays:
            at = np.asarray(arrays.pop(INPUT_ROW))
            self._hold(_Piece(arrays, 0, at))
            return
        if self.may_be_dense and self.like:
            if self._add_dense(arrays, None, None):
                return
            self._end_dense()
        self.n_partials += 1
        self._hold(_Piece(arrays))

    @property
    def has_few_groups(self) -> bool:
        """Whether each batch shrinks to a small partial table, by the first."""
        if not self.like or self.plan.partial is None or self.table is not None:
            return False
        few = self.new_share <= _FEW_GROUPS or not (
            self.may_be_dense or self.may_be_table
        )
        return few and not self.has_more_groups

    def take_partials(self) -> bool:
        """Whether every batch to come is to be made a partial table, on the thread
        that has it, by the first: few groups, or many with their rows close
        together, as those of one visitor are."""
        if self.has_few_groups:
            # (some batches still come as rows: a table of groups would not know
            # those of the partial tables)
            self.may_be_table = False
            return True
        if (
            not self.like
            or self.may_be_dense
            or self.table is not None
            or self.plan.partial is None
            or self.new_share > _LEAST_SHRUNK
            or self.has_more_groups
        ):
            return False
        self.may_be_table = False
        self.splits_partials = True
        return True

    def _add_rows(
        self,
        arrays: ArrayDict,
        rows: np.ndarray | None,
        selection: np.ndarray | None,
        offset: int,
    ) -> None:
        """Hold the ``rows`` of a batch, or all, as they are or as a partial
        table. ``selection`` says the same."""
        plan = self.plan
        n = n_rows(arrays)
        if plan.partial is not None:
            if plan.group_cols and plan.first_row is not None:
                first_rows = np.arange(offset, offset + n, dtype=np.int64)
                arrays = {**arrays, plan.first_row: first_rows}
            piece = self._aggregate(arrays, plan.partial, selection)
            kept = n if rows is None else len(rows)
            if (self.may_be_dense or self.may_be_table) and not self.like:
                self.like = {name: arr[:0] for name, arr in piece.items()}
                many = n_rows(piece) >= _MANY_GROUPS
                self.may_be_dense = self.may_be_dense and many
                self.groups = estimated_groups(kept, n_rows(piece))
                self.new_share = n_rows(piece) / max(kept, 1)
                self.may_be_table = self.may_be_table and many
            if (
                self.n_partials == 0
                and plan.group_cols
                and kept >= batching.MIN_STREAM_ROWS
                and n_rows(piece) * 2 > kept
            ):
                # the groups barely repeat within a batch, so partial
                # tables would be as large as the rows: keep the rows
                self.partial_plan = plan
                self.plan = plan = dataclasses.replace(
                    plan, partial=None, merge=None, means={}, names={}
                )
                if plan.first_row is not None:
                    arrays.pop(plan.first_row, None)
            else:
                self.n_partials += 1
                self._hold(_Piece(piece))
                return
        if rows is not None:
            arrays = dict(take_all_columns(arrays, rows, late=False))
        self._hold(_Piece(arrays, offset, rows))

    def _add_dense(
        self, arrays: ArrayDict, selection: np.ndarray | None, offset: int | None
    ) -> bool:
        """Add a batch to the places of its keys, and what is held before it.
        False when it has to go the usual way. Without an ``offset`` it is a
        partial table."""
        if self.parts is not None:
            # (the rows were split while there was no place for all keys yet)
            self.may_be_dense = False
            return False
        plan = self.partial_plan or self.plan
        partial, first_row = plan.partial, plan.first_row
        assert partial is not None and plan.merge is not None
        to_add = plan.merge if offset is None else partial
        if offset is not None:
            arrays = _with_floats(arrays, self.floats)
            if first_row is not None:
                at = np.arange(offset, self.n_input, dtype=np.int64)
                arrays = {**arrays, first_row: at}
        dense = self.dense
        if dense is None:
            if self.run is not None or self.n_input < self.dense_from:
                return False
            specs = partial if self.plan.partial is None else plan.merge
            held = [
                _with_floats(piece.with_first_rows(first_row), self.floats)
                for piece in self.pending
            ]
            dense = DenseGroups(plan.group_cols[0], partial, self.like)
            if not (
                dense.takes(to_add, arrays)
                and all(dense.takes(specs, rows) for rows in held)
            ):
                self.may_be_dense = False
                return False
            if not dense.reach([arrays, *held], to_add, self.n_input, self._fits):
                self.dense_from = dense.pays_from
                return False
            if not all(dense.takes(specs, rows) for rows in held):
                # (floats in one batch, whole numbers in another)
                self._free(dense.nbytes)
                self.may_be_dense = False
                return False
            for rows in held:
                dense.add(rows, specs, None, merges=specs is plan.merge)
            self._free(self.held - dense.nbytes)
            self.pending = []
            self.dense = dense
        elif not (
            dense.takes(to_add, arrays)
            and dense.reach([arrays], to_add, self.n_input, self._fits)
        ):
            return False
        dense.add(arrays, to_add, selection, merges=offset is None)
        return True

    def _end_dense(self) -> None:
        """The next batch's keys lie too far from those before: the groups so
        far are a partial table like any other."""
        dense = self.dense
        if dense is None:
            return
        self.dense = None
        self.may_be_dense = False
        self.plan = self.partial_plan or self.plan
        self.partial_plan = None
        self.n_partials = 1
        self._free()
        for _, read in dense.pieces():
            self._hold_any(_Piece(read()))

    def _add_table(
        self, arrays: ArrayDict, rows: np.ndarray | None, offset: int
    ) -> bool:
        """Add a batch (its ``rows``, or all) to the table of groups, and what
        is held before it. False when it has to go the usual way."""
        plan = self.table_plan or self.partial_plan or self.plan
        partial, first_row = plan.partial, plan.first_row
        assert partial is not None and plan.merge is not None
        batch = arrays
        arrays = _with_floats(arrays, self.floats)
        if first_row is not None:
            at = np.arange(offset, self.n_input, dtype=np.int64)
            arrays = {**arrays, first_row: at}
        table = self.table
        if table is None:
            if self.run is not None or self.parts is not None:
                # (in the order of its first key, so far; or it is too late)
                self.may_be_table = self.parts is None
                return False
            if self.may_be_dense and self.dense_from <= 4 * self.n_input:
                return False  # a place for each key takes less, and soon will do
            self.may_be_table = False
            if self.groups == math.inf:
                return False  # (no key came twice yet)
            specs = partial if self.plan.partial is None else plan.merge
            held = [
                _with_floats(piece.with_first_rows(first_row), self.floats)
                for piece in self.pending
            ]
            if not _addable(partial, arrays):
                return False
            table = GroupTable(
                plan.group_cols,
                partial,
                first_row,
                arrays,
                self.like,
                self._reserve,
                self._release,
            )
            if self.n_input > MOST_ROWS or not all(
                table.takes(specs, part) for part in held
            ):
                return False
            # (what is held moves there; until then it counts twice at most)
            size = self.held
            self._free()
            if not table.start(arrays, self.n_input, self.groups):
                self._fits(size)
                return False
            self.may_be_table = True
            self.may_be_dense = False
            self.table, self.table_plan = table, plan
            pending, self.pending = self.pending, []
            for piece, part in zip(pending, held, strict=True):
                added = table.add(part, specs, None, merges=specs is plan.merge)
                hold = functools.partial(self._hold_rows, piece)
                self._on_its_way(arrays_nbytes(part), added, hold)
        if self.n_input > MOST_ROWS or not table.takes(partial, arrays):
            self._end_table()
            return False
        self._on_its_way(
            arrays_nbytes(arrays),
            table.add(arrays, partial, rows),
            functools.partial(self._add_others, batch, offset),
        )
        return True

    def _on_its_way(
        self, size: int, added: AddedRows, hold: Callable[[np.ndarray], None]
    ) -> None:
        """Rows are being added to the table: ``hold`` takes those of them that
        have no place there, in the order of the batches."""
        self.adding.append((size, added, hold))
        most = None if self.budget is None else self.budget.share(_PLACING_SHARE)
        while len(self.adding) > _BATCHES_ADDED or (
            len(self.adding) > 1
            and most is not None
            and sum(size for size, _, _ in self.adding) > most
        ):
            self._added()

    def _added(self) -> None:
        _, added, hold = self.adding.popleft()
        left = added.left()
        if len(left):
            hold(left)

    def _hold_rows(self, piece: _Piece, rows: np.ndarray) -> None:
        self._hold_any(piece.of_rows(rows))

    def _add_others(self, arrays: ArrayDict, offset: int, rows: np.ndarray) -> None:
        """Hold ``rows`` of a batch, whose groups are not in the table."""
        n = n_rows(arrays)
        if len(rows) == n:
            self._add_rows(arrays, None, None, offset)
            return
        selection = np.zeros(n, dtype=bool)
        selection[rows] = True
        self._add_rows(arrays, rows, selection, offset)

    def _end_table(self) -> None:
        """The batches to come cannot be added to the table (floats, where the
        others had whole numbers), or the texts of the keys need its memory: its
        groups are partial tables from now on."""
        while self.adding:
            self._added()
        table, plan = self.table, self.table_plan
        assert table is not None and plan is not None
        self.table = self.table_plan = None
        self.may_be_table = False
        if self.plan.partial is None and not self.pending and self.parts is None:
            self.plan = plan  # (every row had a place)
            self.partial_plan = None
        if self.plan.partial is not None:
            self.n_partials += 2  # (they have to be merged)
            for _, read in table.pieces():
                self._hold_any(_Piece(read()))
            return
        # rows of other groups are held as they are: the table goes beside them,
        # as if it were made of the rows of each part (``_compact``)
        self.placing.finish()
        held, self.pending = self.pending, []
        self._free()
        if self.parts is None:
            self.parts = Partitions(plan.group_cols, 0, f"g{id(self):x}")
        parts, compacted = self.parts, self.compacted
        if compacted is None:
            compacted = Partitions(parts.keys, 0, parts.tag + "c", parts.folder)
        self.compacted, self.compacted_plan = compacted, plan
        self.partial_plan = None
        if self.budget is not None and parts.in_memory:
            folder = self.budget.spill_dir()
            self.budget.spilled_bytes += parts.to_disk(folder)
            self.budget.spilled_bytes += compacted.to_disk(folder)
        for p in held:
            self._spill(p)
        for _, read in table.pieces():
            written = compacted.write(read())
            if self.budget is not None:
                self.budget.spilled_bytes += written

    def _aggregate(
        self,
        arrays: ArrayDict,
        specs: list[AggSpec],
        selection: np.ndarray | None = None,
        context: ExecutionContext | None = None,
    ) -> ArrayDict:
        group_cols = self.plan.group_cols
        arrays = _with_floats(arrays, self.floats)
        if not group_cols:
            if selection is not None:
                arrays = dict(
                    take_all_columns(arrays, np.flatnonzero(selection), late=False)
                )
            return dict(self.helper._execute_global_aggregation(arrays, specs).items())
        return _group_by(
            self.helper, group_cols, arrays, specs, context or self.sub, selection
        )

    def _aggregate_part(
        self, arrays: ArrayDict, specs: list[AggSpec], context: ExecutionContext
    ) -> ArrayDict:
        """``_aggregate`` of the rows, or partial tables, of one part, in the
        order of the input."""
        first = self.plan.first_row
        return part_group_by(
            self.helper,
            self.plan.group_cols,
            _with_floats(arrays, self.floats),
            # (the first of rows in order is the smallest)
            [(o, c, "first" if c == first else f) for o, c, f in specs],
            context,
        )

    def _hold(self, piece: _Piece) -> None:
        if not self.started:
            self.started = True
            if self.plan.group_cols:
                merge = None if self.plan.merge is None else self._merge
                self.run = SortedRun(self.plan.group_cols[0], merge)
        if self.run is not None:
            arrays = piece.with_first_rows(self.plan.first_row)
            whole = self.run.cut(arrays)
            if whole is not None:
                self._hold_in_run(whole)
                return
            self._end_run()
            piece = _Piece(arrays)
        self._hold_any(piece)

    def _hold_in_run(self, arrays: ArrayDict) -> None:
        """Hold a piece of whole groups, which come after those held."""
        if not n_rows(arrays) and self.pending:
            return
        if self.run_on_disk is None:
            if self._fits(arrays_nbytes(arrays)):
                self.pending.append(_Piece(arrays))
                return
            assert self.budget is not None
            self.run_on_disk = Partitions(
                [], 0, f"r{id(self):x}", self.budget.spill_dir(), n_parts=1
            )
            held, self.pending = self.pending, []
            for p in held:
                self.budget.spilled_bytes += self.run_on_disk.write_part(0, p.arrays)
            self._free()
        assert self.budget is not None
        self.budget.spilled_bytes += self.run_on_disk.write_part(0, arrays)

    def _end_run(self) -> None:
        """The input is not in the order of its first key after all: hold
        what there is as any other."""
        run, on_disk = self.run, self.run_on_disk
        assert run is not None
        self.run = self.run_on_disk = None
        held, self.pending = [p.arrays for p in self.pending], []
        self._free()
        on_disk_rows = () if on_disk is None else on_disk.batches(0, RESPLIT_ROWS)
        for arrays in chain(held, on_disk_rows):
            self._hold_any(_Piece(arrays))
        if on_disk is not None:
            on_disk.remove(0)
        if run.rest is not None:
            self._hold_any(_Piece(run.rest))

    def _hold_any(self, piece: _Piece) -> None:
        if self.parts is not None:
            self._spill(piece)
            return
        if self.splits_partials:
            self.pending.append(piece)
            self._split_held()
            return
        size = arrays_nbytes(piece.arrays)
        if self.plan.merge is None:
            # held rows are joined and grouped at the end: that takes
            # about as much again twice over
            size *= _RAW_FINISH_FACTOR
        if self._fits(size):
            self.pending.append(piece)
            return
        if self.plan.merge is not None and self.pending:
            # merge what is held first: few groups shrink to one table
            held, self.pending = [*self.pending, piece], []
            self._free()
            piece = _Piece(self._merge([p.arrays for p in held]))
            size = arrays_nbytes(piece.arrays)
            if size * 2 <= (self.cap or size * 2) and self._fits(size):
                self.pending.append(piece)
                return
        if not self.plan.group_cols:
            # one row per aggregate: always fits
            self.pending.append(piece)
            return
        # split by key hash from now on: each part is finished on its own,
        # so the rows held cost about their own size by the end
        self.pending.append(piece)
        self._split_held()

    def _split_held(self) -> None:
        held, self.pending = self.pending, []
        self._free()
        self.parts = Partitions(self.plan.group_cols, 0, f"g{id(self):x}")
        for p in held:
            self._spill(p)

    def _compact(self) -> bool:
        """Make the rows held in memory parts into partial tables, part by
        part, when that frees most of them (a group that barely repeats
        within a batch may repeat across batches: 2M part keys in TPC-H's
        60M line items); True when it did. Tried while it pays."""
        plan = self.partial_plan
        parts = self.parts
        if plan is None or plan.partial is None or parts is None:
            return False
        before = self.held
        if self.compacted is None:
            self.compacted = Partitions(parts.keys, 0, parts.tag + "c")
            self.compacted_plan = plan
        compacted = self.compacted
        partials = self._each_part(
            lambda i: self._part_partial(plan, parts, compacted, i)
        )
        for i, partial in enumerate(partials):
            if partial is not None:
                compacted.write_part(i, partial)
        self._free()
        after = sum(compacted.stored)
        self._fits(after)
        if after * _REGROUP_RATIO > before:
            self.partial_plan = None  # does not pay: next time to disk
        return after < before

    def _part_partial(
        self, plan: _Plan, parts: Partitions, compacted: Partitions, i: int
    ) -> ArrayDict | None:
        """Part ``i``'s rows as one partial table with what ``compacted``
        holds of it (both emptied); None when there is nothing."""
        assert plan.partial is not None and plan.merge is not None
        ctx = self.sub.clone_for_subplan()
        pieces = [
            self._aggregate_part(rows, plan.partial, ctx)
            for rows in parts.batches(i, batching.STREAM_ROWS)
        ]
        parts.remove(i)
        old = compacted.read(i)
        compacted.remove(i)
        if old:
            pieces.insert(0, old)
        # (every key may be missing: one piece is kept for its columns)
        pieces = [p for p in pieces if n_rows(p)] or pieces[:1]
        if not pieces:
            return None
        if len(pieces) == 1:
            return pieces[0]
        return self._merge_part(concat_batches(pieces, None), plan.merge, ctx)

    def _each_part(self, task: Callable[[int], T]) -> list[T]:
        """``task(i)`` for every part, side by side (the parts are
        independent; each holds a share of the budget at most)."""
        pool = shared_pool("lazy-group-parts")
        return list(pool.map(task, range(PARTS)))

    def _fits(self, size: int) -> bool:
        if not self._reserve(size):
            return False
        self.held += size
        return True

    def _reserve(self, size: int) -> bool:
        if self.budget is None:
            return True
        assert self.cap is not None
        # the cap is for the state of every group-by of the query together
        # (two can stream side by side)
        return self.budget.used + size <= self.cap and self.budget.reserve(size)

    def _release(self, size: int) -> None:
        if self.budget is not None:
            self.budget.release(size)

    def _free(self, size: int | None = None) -> None:
        """Give back ``size`` bytes held, or all."""
        size = self.held if size is None else size
        self._release(size)
        self.held -= size

    def _spill(self, piece: _Piece) -> None:
        """Add ``piece`` to the parts (after those before it)."""
        size = 2 * arrays_nbytes(piece.arrays)
        self.placing.submit(size, functools.partial(self._placed, piece))

    def _placed(self, piece: _Piece) -> Placed:
        assert self.parts is not None
        return self.parts.placed(piece.with_first_rows(self.plan.first_row))

    def _append(self, placed: Placed) -> None:
        """Add rows to the parts: in memory while they fit the budget, then on
        disk."""
        parts = self.parts
        assert parts is not None
        if parts.in_memory:
            size = placed.stored
            if self._fits(size) or (self._compact() and self._fits(size)):
                parts.append(placed)
                return
            self._parts_to_disk()
        written = parts.append(placed)
        if self.budget is not None:
            self.budget.spilled_bytes += written

    def _parts_to_disk(self) -> None:
        assert self.budget is not None and self.parts is not None
        folder = self.budget.spill_dir()
        self.budget.spilled_bytes += self.parts.to_disk(folder)
        if self.compacted is not None:
            self.budget.spilled_bytes += self.compacted.to_disk(folder)
        self._free()

    def _make_room(self) -> None:
        """Put what is held on disk, but for groups that have a place each: the
        texts of the keys need the memory more."""
        if self.table is not None:
            self._end_table()
        self.placing.finish()
        if self.pending and self.run is None and self.dense is None:
            self._split_held()
            self.placing.finish()
        if self.parts is not None and self.parts.in_memory:
            self._parts_to_disk()

    def _merge(
        self, pieces: list[ArrayDict], context: ExecutionContext | None = None
    ) -> ArrayDict:
        """Partial tables as one (``context``: of one part, on its thread)."""
        joined = _joined(pieces)
        assert self.plan.merge is not None
        if context is not None:
            return self._merge_part(joined, self.plan.merge, context)
        no_number = None if self.plan.group_cols else float("nan")
        return merged(joined, self.plan.merge, self._aggregate, no_number)

    def _merge_part(
        self, partials: ArrayDict, specs: list[AggSpec], context: ExecutionContext
    ) -> ArrayDict:
        """``_aggregate_part`` of partial tables."""
        return merged(
            partials,
            specs,
            functools.partial(self._aggregate_part, context=context),
        )

    # -- result -----------------------------------------------------------

    def finish(self, context: ExecutionContext) -> ArrayDict:
        """The groups, in first-appearance order when that is seen."""
        result = _joined(list(self._results()))
        first_row = self.plan.first_row
        if not self.in_order and first_row in result and n_rows(result):
            order = stable_argsort(np.asarray(result[first_row]))
            if not (order[1:] > order[:-1]).all():
                result = dict(take_all_columns(result, order, late=False))
        return self._shape(result, context)

    def finish_batches(self, context: ExecutionContext) -> Iterator[ArrayDict]:
        """As ``finish``, in batches (one at least)."""
        with contextlib.closing(self._results()) as results:
            ordered = results if self.in_order else self._in_first_row_order(results)
            for piece in ordered:
                yield self._shape(piece, context)

    @property
    def in_order(self) -> bool:
        """Whether ``_results`` come in the order the groups are wanted in."""
        if self.plan.first_row is None:
            return True
        return self.run is not None and self.others is None

    def _in_first_row_order(self, results: Iterator[ArrayDict]) -> Iterator[ArrayDict]:
        first = next(results)
        first_row = self.plan.first_row
        if first_row is None or first_row not in first or not n_rows(first):
            yield first  # (the groups of the whole input: one, or none)
            return
        yield from in_input_order(
            (_by_first_row(piece, first_row) for piece in with_first(first, results)),
            self.budget,
            self.n_input,
            self._done,
        )

    def _results(self) -> Generator[ArrayDict]:
        """The groups in pieces (one at least)."""
        try:
            if self.others is None:
                yield from self._own_results()
                return
            assert self.numbers is not None
            own = map(self.numbers.with_texts, self._own_results(with_first=True))
            yield from _some(chain(own, self.others._own_results(with_first=True)))
        finally:
            self.let_go()

    def _done(self) -> float:
        """The share of the groups handed out, of those with others."""
        if self.others is None:
            return self.done
        return (self.done + self.others.done) / 2

    def _own_results(self, with_first: bool = False) -> Generator[ArrayDict]:
        """``_results`` without ``others``. ``with_first``: with the first row of
        each group also where the groups come in order."""
        while self.adding:
            self._added()
        self.placing.finish()
        if self.dense is not None:
            yield from _some(self._dense_results(self.dense))
        elif self.table is not None:
            yield from _some(self._table_results(self.table))
        elif self.run is not None:
            yield from self._run_results(self.run)
        elif self.parts is None:
            with_first = with_first or self.as_partials is not None
            first_row = self.plan.first_row if with_first else None
            yield self._finish_held(
                [p.with_first_rows(first_row) for p in self.pending]
            )
        else:
            yield from _some(self._part_results(self.parts))

    def let_go(self) -> None:
        """Give back what is held: at the end, or after an error."""
        self.pending = []
        self._free()
        for _, added, _ in self.adding:
            added.wait()
        self.adding.clear()
        if self.table is not None:
            self.table.close()
        if self.numbers is not None:
            self.numbers.let_go()
        if self.others is not None:
            self.others.let_go()

    def _run_results(self, run: SortedRun) -> Iterator[ArrayDict]:
        held, self.pending = [p.arrays for p in self.pending], []
        rest = [] if run.rest is None else [run.rest]
        run.rest = None
        on_disk = self.run_on_disk
        pieces = held if on_disk is None else on_disk.batches(0, _RUN_ROWS)
        groups = grouped(chain(pieces, rest), _RUN_ROWS, n_rows)
        if self.plan.merge is not None:
            # partial tables of whole groups are done
            results: Iterator[ArrayDict] = map(_joined, groups)
        else:
            results = bounded_map(
                (
                    (
                        _RAW_FINISH_FACTOR * sum(map(arrays_nbytes, group)),
                        functools.partial(
                            self._finish_held, group, self.sub.clone_for_subplan()
                        ),
                    )
                    for group in groups
                ),
                self._work_limit(),
            )
        yield from _some(results, lambda: self._finish_held(held or rest))
        if on_disk is not None:
            on_disk.remove(0)

    def _dense_results(self, dense: DenseGroups) -> Iterator[ArrayDict]:
        self.plan = self.partial_plan or self.plan
        pieces = dense.pieces()
        for piece in bounded_map(pieces, self._work_limit()):
            self.done += 1 / len(pieces)
            yield piece

    def _table_results(self, table: GroupTable) -> Iterator[ArrayDict]:
        """The groups of the table, then the others."""
        n = len(table)
        share = n / max(n + table.left, 1)
        pieces = table.pieces()
        for piece in bounded_map(pieces, self._work_limit()):
            self.done += share / len(pieces)
            yield piece
        if self.parts is not None:
            yield from self._part_results(self.parts)
        elif self.pending:
            first_row = self.plan.first_row
            yield self._finish_held(
                [p.with_first_rows(first_row) for p in self.pending]
            )

    def _work_limit(self) -> int | None:
        return None if self.budget is None else self.budget.share(_WORK_SHARE)

    def _part_results(self, parts: Partitions) -> Iterator[ArrayDict]:
        if self.compacted is not None:
            # the rest of each part made partial too, and merged
            plan, compacted = self.compacted_plan, self.compacted
            assert plan is not None
            self.plan = plan
            sizes = [
                2 * (a + b) for a, b in zip(parts.sizes, compacted.sizes, strict=True)
            ]

            def finish(i: int) -> list[ArrayDict]:
                piece = self._part_partial(plan, parts, compacted, i)
                return [] if piece is None else [piece]

        else:
            factor = _RAW_FINISH_FACTOR if self.plan.merge is None else 2
            sizes = [factor * size for size in parts.sizes]

            def finish(i: int) -> list[ArrayDict]:
                context = self.sub.clone_for_subplan()
                return list(self._finish_part(parts, i, context))

        # (what is not done yet, if there was a table besides)
        whole = max(sum(sizes), 1) / (1 - min(self.done, 0.99))
        for size, done in zip(
            sizes,
            bounded_map(
                ((size, functools.partial(finish, i)) for i, size in enumerate(sizes)),
                self._work_limit(),
            ),
            strict=True,
        ):
            self.done += size / whole
            yield from done

    def _finish_held(
        self, pieces: list[ArrayDict], context: ExecutionContext | None = None
    ) -> ArrayDict:
        plan = self.plan
        if plan.merge is None:
            joined = _joined(pieces)
            specs = list(plan.specs)
            as_partials = self.table_plan or self.as_partials
            if as_partials is not None:
                # (as the groups of the table are)
                assert as_partials.partial is not None
                specs = as_partials.partial
            elif plan.first_row is not None and plan.first_row in joined:
                specs.append((plan.first_row, plan.first_row, "min"))
            if context is not None:
                return self._aggregate_part(joined, specs, context)
            return self._aggregate(joined, specs)
        if len(pieces) == 1 and self.n_partials <= 1:
            return pieces[0]
        return self._merge(pieces, context)

    def _finish_part(
        self, parts: Partitions, i: int, context: ExecutionContext
    ) -> Iterator[ArrayDict]:
        size = parts.sizes[i]
        if size == 0:
            return
        too_big = self.cap is not None and size > self.cap
        if too_big and parts.folder is not None and parts.level < MAX_LEVEL:
            # split again by the next bits of the hash, a piece at a time
            sub = parts.split_part(i)
            for piece in parts.batches(i, RESPLIT_ROWS):
                sub.write(piece)
            parts.remove(i)
            for j in range(PARTS):
                yield from self._finish_part(sub, j, context)
            return
        arrays = parts.read(i)
        parts.remove(i)
        if self.plan.merge is None:
            yield self._finish_held([arrays], context)
        else:
            yield self._merge([arrays], context)

    def _shape(self, result: ArrayDict, context: ExecutionContext) -> ArrayDict:
        plan = self.table_plan or self.as_partials or self.plan
        if self.numbers is not None and self.others is None:
            result = self.numbers.with_texts(result, late=True)
        return shaped(self.node, plan, result, context)


def _addable(specs: list[AggSpec], arrays: ArrayDict) -> bool:
    """Whether the values of ``specs`` may be added to a table of groups."""
    return all(
        func in ("sum", "count", "min", "max")
        and (is_whole(arrays[col]) or is_float(arrays[col]))
        for _, col, func in specs
    )


def table_key_words(node: PhysicalHashAggregate, sample: ArrayDict) -> int:
    """The words of a key in the ``GroupTable`` that takes the groups of ``node``, by
    the numbers of its texts, judged by a ``sample`` of its input; 0 if none does, or
    nearly every row has texts of its own."""
    group_cols, specs = node._keys_and_specs()
    texts = text_keys(sample, group_cols, specs, {})
    if texts:
        if node.dependent_keys:
            return 0
        if not _texts_repeat([sample[name] for name in texts]):
            return 0
        # (as if there were many of each)
        numbers = np.linspace(0, _MANY_TEXTS, n_rows(sample), dtype=np.int64)
        sample = {**sample, **dict.fromkeys(texts, numbers)}
    plan = _plan(node, group_cols, specs, sample)
    if plan is None or plan.partial is None:
        return 0
    # (the rows' numbers come with each batch)
    specs = [spec for spec in plan.partial if spec[0] != plan.first_row]
    columns = pack_plan(sample, plan.group_cols)
    if columns is None or not _addable(specs, _with_floats(sample, plan.floats)):
        return 0
    return key_words(columns)


def batches_per_key(
    first: ArrayDict, more: ArrayDict, keys: list[str], rows: float
) -> float:
    """About how often a key comes in ``rows`` rows, by the keys that two samples from
    different places share. Rows with the same key close together count once: they
    are in one batch."""

    a, b = (
        distinct_rows(pa.table({k: arrays[k] for k in keys}))
        for arrays in (first, more)
    )
    if not len(a) or not len(b):
        return 0.0
    shared = len(a) + len(b) - len(distinct_rows(pa.concat_tables([a, b])))
    return shared / len(b) * rows / n_rows(first)


def _texts_repeat(columns: list[ArrayLike]) -> bool:
    """Whether the rows of a sample often have the same texts as others."""
    names = [str(i) for i in range(len(columns))]
    found = distinct_rows(pa.table(columns, names))
    return found.num_rows <= _NEW_TEXTS * len(columns[0])


def _joined(pieces: list[ArrayDict]) -> ArrayDict:
    """``pieces`` as one; when all are empty, the first, for its columns."""
    return concat_batches(pieces, None) or (pieces[0] if pieces else {})


def _some(
    pieces: Iterable[ArrayDict], default: Callable[[], ArrayDict] | None = None
) -> Iterator[ArrayDict]:
    """The ``pieces`` with rows; without one, the first of them, or else
    ``default``, for its columns."""
    empty: ArrayDict | None = None
    found = False
    for piece in pieces:
        if n_rows(piece):
            found = True
            yield piece
        elif empty is None:
            empty = piece
    if not found:
        if empty is None and default is not None:
            empty = default()
        assert empty is not None
        yield empty


def _by_first_row(piece: ArrayDict, first_row: str) -> ArrayDict:
    """``piece`` in the order of its groups' first rows, as ``INPUT_ROW``."""
    rows = np.asarray(piece[first_row])
    if not (rows[1:] > rows[:-1]).all():
        piece = dict(take_all_columns(piece, stable_argsort(rows), late=False))
    return {INPUT_ROW if k == first_row else k: arr for k, arr in piece.items()}


def execute_streamed(
    node: PhysicalHashAggregate,
    group_cols: list[str],
    specs: list[AggSpec],
    context: ExecutionContext,
) -> ArrayDict:
    """The group-by ``node`` over its input's batches (see the module)."""
    if node.sorted_by:
        return _joined(list(streamed_batches(node, group_cols, specs, context)))
    state = _run(node, group_cols, specs, context)
    return state.finish(context) if isinstance(state, _Streamed) else state


def streamed_batches(
    node: PhysicalHashAggregate,
    group_cols: list[str],
    specs: list[AggSpec],
    context: ExecutionContext,
) -> Iterator[ArrayDict]:
    """As ``execute_streamed``, the groups in batches."""
    if node.sorted_by:
        yield from _over_sorted(node, group_cols, specs, context)
        return
    state = _run(node, group_cols, specs, context)
    if isinstance(state, _Streamed):
        yield from state.finish_batches(context)
    else:
        yield state


def _over_sorted(
    node: PhysicalHashAggregate,
    group_cols: list[str],
    specs: list[AggSpec],
    context: ExecutionContext,
) -> Iterator[ArrayDict]:
    """The groups in batches, the rows in the order ``node.sorted_by``."""
    from pandas.lazy.physical.groupby.over_sort import sorted_group_batches

    schema = node.input.output_schema
    rows = stream_rows(context.memory_budget, schema)
    source = gathered(node.input.execute_batches(context), rows)
    first = next(source, None)
    if first is not None:
        batches = with_first(first, source)
        groups = sorted_group_batches(node, group_cols, specs, first, batches, context)
        if groups is not None:
            yield from groups
            return
    rest = [] if first is None else [first, *source]
    whole = concat_batches(rest, schema)
    yield dataclasses.replace(
        node, input=PrecomputedInput(arrays=whole, schema=schema)
    )._execute(context)


def _run(
    node: PhysicalHashAggregate,
    group_cols: list[str],
    specs: list[AggSpec],
    context: ExecutionContext,
) -> _Streamed | ArrayDict:
    """The state after the last batch, or the result of the in-memory
    group-by over the whole input where batches do not do."""
    schema = node.input.output_schema
    rows = stream_rows(context.memory_budget, schema)
    batches = node.input.execute_batches(context)
    coded = getattr(node.input, "coded", None) or {}
    head = next((batch for batch in batches if n_rows(batch)), None)
    batches = with_first(head, batches)
    if head is not None:
        state = _run_numbered(node, group_cols, specs, context, head, batches, coded)
        if state is not None:
            return state
    if coded:
        batches = (rows_at(batch, None, coded) for batch in batches)
    source = gathered(batches, rows)
    first = next(source, None)
    plan = None if first is None else _plan(node, group_cols, specs, first)
    if plan is None:
        rest = [] if first is None else [first, *source]
        whole = concat_batches(rest, schema)
        return dataclasses.replace(
            node, input=PrecomputedInput(arrays=whole, schema=schema)
        )._execute(context)
    if plan.first_row is None and group_cols:
        node.order_dropped.seen = True
    state = _Streamed(node, plan, context)
    try:
        _add_batches(state, plan, with_first(first, source))
    except BaseException:
        state.let_go()
        raise
    return state


def _add_batches(state: _Streamed, plan: _Plan, batches: Iterator[ArrayDict]) -> None:
    """Add ``batches`` to ``state``, each as a partial table made on a thread of its
    own once the batches prove to have few groups."""
    offset = 0
    limit = None if state.budget is None else state.budget.share(_PLACING_SHARE)

    def groups_of(batch: ArrayDict, start: int) -> tuple[ArrayDict, int]:
        return _batch_groups(state, plan, batch, start), start + n_rows(batch)

    def tasks() -> Iterator[tuple[int, Callable[[], tuple[ArrayDict, int]]]]:
        nonlocal offset
        while not state.has_more_groups and (batch := next(batches, None)) is not None:
            yield arrays_nbytes(batch), functools.partial(groups_of, batch, offset)
            offset += n_rows(batch)

    for batch in batches:
        state.add(batch, offset)
        offset += n_rows(batch)
        may_be_table = state.may_be_table
        if not state.take_partials():
            continue
        for groups, end in bounded_map(tasks(), limit):
            state.has_more_groups |= n_rows(groups) > _LEAST_SHRUNK * (
                end - state.n_input
            )
            state.n_input = end
            state.add_apart(groups)
        # (what is held can still go there)
        state.may_be_table = may_be_table


def _batch_groups(
    state: _Streamed, plan: _Plan, batch: ArrayDict, offset: int
) -> ArrayDict:
    """The partial table of a batch whose first row is input row ``offset``, on one
    thread."""
    assert plan.partial is not None
    n = n_rows(batch)
    first_row = plan.first_row
    read = [*plan.group_cols, *(c for _, c, _ in plan.specs)]
    arrays: ArrayDict = {c: batch[c] for c in dict.fromkeys(read)}
    selection = batch.get(SELECTION_COL)
    if selection is not None:
        selection = np.asarray(selection, dtype=bool)
        if selection.all():
            selection = None
    placed = aggregates_by_place(
        _with_floats(arrays, plan.floats),
        plan.group_cols,
        [spec for spec in plan.partial if spec[0] != first_row],
        selection,
    )
    if placed is not None:
        found, reps = placed
        keys = {name: arrays[name] for name in plan.group_cols}
        out = {**take_all_columns(keys, reps, late=False), **found}
        if first_row is not None:
            out[first_row] = reps + offset
        return out
    arrays[INPUT_ROW] = np.arange(offset, offset + n, dtype=np.int64)
    if selection is not None:
        arrays = dict(take_all_columns(arrays, np.flatnonzero(selection), late=False))
    return _partial_table(state, plan, arrays)


def _run_numbered(
    node: PhysicalHashAggregate,
    group_cols: list[str],
    specs: list[AggSpec],
    context: ExecutionContext,
    first: ArrayDict,
    batches: Iterator[ArrayDict],
    coded: Mapping[str, pa.DataType],
) -> _Streamed | None:
    """As ``_run``, by the numbers of the texts in the keys (groupby/numbered.py),
    of ``batches``, which begin with ``first``; None, with nothing read, where that
    is not done."""
    kinds = text_keys(first, group_cols, specs, coded)
    if not kinds or node.dependent_keys or node.sorted_by:
        return None
    sample = {name: first[name][:_TEXTS_SAMPLED] for name in kinds}
    if n_rows(sample) >= _MANY_GROUPS and not _texts_repeat(
        list(rows_at(sample, None, coded).values())
    ):
        return None
    none = np.zeros(0, dtype=np.int64)
    as_text = rows_at(first, none, coded)
    text_plan = _plan(node, group_cols, specs, as_text)
    plan = _plan(node, group_cols, specs, {**as_text, **dict.fromkeys(kinds, none)})
    if plan is None or text_plan is None:
        return None
    if plan.first_row is None:
        node.order_dropped.seen = True
    state = _Streamed(node, plan, context)
    state.as_partials = None if plan.partial is None else plan
    budget = context.memory_budget
    most = None if budget is None else budget.share(STATE_SHARE * _TEXTS_SHARE)
    others = _Streamed(node, text_plan, context)
    others.as_partials = None if text_plan.partial is None else text_plan
    numbers = NumberedKeys(
        kinds,
        coded,
        most,
        state._reserve,
        state._release,
        state._make_room,
        functools.partial(_text_groups, others, kinds, coded),
    )
    state.numbers = numbers
    limit = None if budget is None else budget.share(_PLACING_SHARE)
    rows = stream_rows(budget, node.input.output_schema)
    held: list[ArrayDict] = []
    offset = 0

    def add_held() -> None:
        nonlocal offset
        if held:
            batch = concat_batches(held, None)
            held.clear()
            state.add(batch, offset)
            offset += n_rows(batch)

    try:
        for batch in numbers.batches(batches, limit):
            if batch.others is not None:
                state.others = others
                others.add_apart(batch.others)
            if batch.grouped:
                # (in the order of the input: a merge takes the first row it meets)
                add_held()
                state.add_apart(batch.arrays)
                continue
            if not n_rows(batch.arrays):
                # (as the last one of a join or concat may be)
                continue
            held.append(batch.arrays)
            if sum(map(n_rows, held)) >= rows * 3 // 4:
                add_held()
                if numbers.partial is None and state.take_partials():
                    numbers.partial = functools.partial(_batch_groups, state, plan)
        add_held()
        state.n_input = numbers.n_input
    except BaseException:
        state.let_go()
        raise
    return state


def _partial_table(state: _Streamed, plan: _Plan, arrays: ArrayDict) -> ArrayDict:
    """The partial table by ``plan`` of rows with their ``INPUT_ROW``, on one
    thread."""
    assert plan.partial is not None
    at = arrays.pop(INPUT_ROW)
    if plan.first_row is not None:
        arrays[plan.first_row] = at
    context = state.sub.clone_for_subplan()
    return state._aggregate_part(arrays, plan.partial, context)


def _text_groups(
    state: _Streamed,
    kinds: Mapping[str, pa.DataType],
    coded: Mapping[str, pa.DataType],
    arrays: ArrayDict,
) -> ArrayDict:
    """What ``state`` takes (``add_apart``) of the rows ``arrays`` whose keys
    ``kinds`` are texts, or codes of them: a partial table by the codes, or if it
    makes none the rows."""
    plan = state.plan
    if plan.partial is None:
        return rows_at(arrays, None, coded)
    values = {}
    for name in kinds:
        arr = arrays[name]
        assert not isinstance(arr, np.ndarray)
        # (one dictionary: a text has one code, and a group one row)
        arr = one_chunk(arr)
        if not pa.types.is_dictionary(arr.type):
            arr = arr.dictionary_encode()
        values[name] = arr.dictionary
        arrays[name] = text_codes(arr)
    out = _partial_table(state, plan, arrays)
    for name, kind in kinds.items():
        texts = values[name].take(pa.array(out[name])).cast(kind)
        out[name] = one_chunk(texts)
    return out
