"""
A sort larger than its budget: sorted runs on disk, merged as a stream.

The batches are held until they pass a share of the budget, sorted
(stably, in the sort's directions) and written to an Arrow IPC file as
blocks: one sorted run. When the input ends with one run in memory, that
is the result. Otherwise the runs are merged block by block:

- every run not yet read to its end holds some rows (its block);
- the blocks, in run order, are sorted together, stably: tied rows then
  keep run order, and within a run their input order, which is the input
  order of the whole stream;
- the rows up to the first position where some run's block ends are
  final: nothing still unread in any run sorts before them (a later row
  of a run sorts at or after its block's last row, and on a tie with a row
  of a later run, before it, so after that row's position too);
- the rest stay with their runs, and the run that ran out reads its next
  block.

Each step yields at least one row: the last row of the block that ends
first. The merge holds a block of every run, so blocks get smaller as
runs get more numerous.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa

from pandas.lazy.backends.budget import (
    arrays_nbytes,
    trim_heap,
)
from pandas.lazy.backends.spill import (
    _spill_table,
    _unspill_table,
)
from pandas.lazy.physical.base import concat_batches
from pandas.lazy.physical.join import take_all_columns

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )
    from pathlib import Path

    from pandas.lazy.backends.budget import MemoryBudget
    from pandas.lazy.backends.types import ArrayDict
    from pandas.lazy.types import Schema

# a run is sorted once the batches held pass this share of the budget
RUN_SHARE = 0.15
# the blocks the merge holds, all runs together, as a share of the budget
MERGE_SHARE = 0.125
# rows of a block written to a run file, and fewest the merge reads
_MIN_BLOCK_ROWS = 1 << 12
_RUN_BLOCK_ROWS = 1 << 16
_RUN_TAG = "__sort_run__"


def _rows(arrays: ArrayDict) -> int:
    return len(next(iter(dict.values(arrays)))) if arrays else 0


def _take(arrays: ArrayDict, rows: np.ndarray) -> ArrayDict:
    return dict(take_all_columns(arrays, rows, late=False))


def _slice(arrays: ArrayDict, start: int, stop: int) -> ArrayDict:
    return {name: arr[start:stop] for name, arr in arrays.items()}


class _Run:
    """One sorted run in an IPC file, read block by block."""

    def __init__(self, path: Path, arrays: ArrayDict) -> None:
        self.path = path
        table = _spill_table(arrays)
        with pa.ipc.new_file(str(path), table.schema) as writer:
            for start in range(0, table.num_rows, _RUN_BLOCK_ROWS):
                writer.write_table(table.slice(start, _RUN_BLOCK_ROWS))
        self.nbytes = table.nbytes
        self.rows = table.num_rows
        self._reader: pa.ipc.RecordBatchFileReader | None = None
        self._next = 0

    def read(self, rows: int) -> ArrayDict | None:
        """About ``rows`` more rows (whole file blocks), or None at the end."""
        if self._reader is None:
            self._reader = pa.ipc.open_file(str(self.path))
        reader = self._reader
        if self._next >= reader.num_record_batches:
            return None
        batches: list[pa.RecordBatch] = []
        got = 0
        while self._next < reader.num_record_batches and (not batches or got < rows):
            batch = reader.get_batch(self._next)
            self._next += 1
            batches.append(batch)
            got += batch.num_rows
        return _unspill_table(pa.Table.from_batches(batches))

    @property
    def done(self) -> bool:
        return (
            self._reader is not None and self._next >= self._reader.num_record_batches
        )

    def close(self) -> None:
        self._reader = None
        self.path.unlink(missing_ok=True)


def sorted_stream(
    batches: Iterator[ArrayDict],
    order: Callable[[ArrayDict], np.ndarray],
    budget: MemoryBudget,
    schema: Schema | None,
) -> Iterator[ArrayDict]:
    """``batches`` sorted by ``order`` (the stable sort permutation of a
    batch), in batches, holding about ``RUN_SHARE`` of ``budget`` plus a
    run being sorted."""
    cap = budget.share(RUN_SHARE)
    held: list[ArrayDict] = []
    size = 0
    runs: list[_Run] = []
    try:
        for part in batches:
            if not _rows(part):
                continue
            held.append(part)
            size += arrays_nbytes(part)
            if size > cap:
                arrays = concat_batches(held, schema)
                held = []
                size = 0
                ordered = _take(arrays, order(arrays))
                del arrays
                path = budget.spill_dir() / f"sort-{id(runs):x}-{len(runs)}.arrow"
                runs.append(_Run(path, ordered))
                budget.spilled_bytes += runs[-1].nbytes
                del ordered
                trim_heap()
        if held:
            arrays = concat_batches(held, schema)
            held = []
            last = _take(arrays, order(arrays))
            del arrays
            if not runs:
                yield last
                return
            path = budget.spill_dir() / f"sort-{id(runs):x}-{len(runs)}.arrow"
            runs.append(_Run(path, last))
            budget.spilled_bytes += runs[-1].nbytes
            del last
        if not runs:
            return
        yield from _merge(runs, order, budget)
    finally:
        for run in runs:
            run.close()


def _merge(
    runs: list[_Run], order: Callable[[ArrayDict], np.ndarray], budget: MemoryBudget
) -> Iterator[ArrayDict]:
    """The rows of the sorted ``runs`` in one stable order (see the module
    docstring)."""
    row_bytes = max(sum(r.nbytes for r in runs) // max(sum(r.rows for r in runs), 1), 1)
    block = max(budget.share(MERGE_SHARE) // (row_bytes * len(runs)), _MIN_BLOCK_ROWS)
    pending: list[ArrayDict | None] = [run.read(block) for run in runs]
    while True:
        live = [i for i, p in enumerate(pending) if p is not None and _rows(p)]
        if not live:
            return
        parts = []
        ends = {}
        spans = {}
        at = 0
        for i in live:
            part = pending[i]
            assert part is not None
            n = _rows(part)
            parts.append({**part, _RUN_TAG: np.full(n, i, dtype=np.int32)})
            spans[i] = (at, at + n)
            at += n
            if not runs[i].done:
                # the block's last row, in the joined rows
                ends[i] = at - 1
            pending[i] = None
        joined = concat_batches(parts, None)
        del parts, part
        perm = order(joined)
        if ends:
            # where each unfinished run's last row went; the first is the cut
            where = np.empty(len(perm), dtype=np.int64)
            where[perm] = np.arange(len(perm), dtype=np.int64)
            cut = int(min(where[e] for e in ends.values())) + 1
        else:
            cut = len(perm)
        taken = perm[:cut]
        # a run's rows come out in its own order: what is left of each is
        # the end of its block
        counts = np.bincount(np.asarray(joined[_RUN_TAG])[taken], minlength=len(runs))
        out = _take(joined, taken)
        del out[_RUN_TAG]
        yield out
        del out
        del joined[_RUN_TAG]
        for i in live:
            lo, hi = spans[i]
            lo += int(counts[i])
            left = _slice(joined, lo, hi) if lo < hi else {}
            more = (
                runs[i].read(block)
                if not runs[i].done and _rows(left) < block
                else None
            )
            if more is not None and _rows(left):
                pending[i] = concat_batches([left, more], None)
            elif more is not None:
                pending[i] = more
            elif _rows(left):
                # a copy: a view would keep all of the joined rows
                pending[i] = _take(joined, np.arange(lo, hi))
            else:
                pending[i] = {}
        del joined, left
        trim_heap()
