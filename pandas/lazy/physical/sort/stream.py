"""
A sort larger than its budget: by ranges of its first key where that is
possible (physical/sort/ranges.py), else sorted runs on disk, merged as a
stream.

The batches are held until they pass a share of the budget, sorted
(stably, in the sort's directions) and written to an Arrow IPC file as
blocks: one sorted run. When the input ends with one run in memory, that
is the result. Otherwise the runs are merged in steps:

- The keys of the first and last row of every block, of all runs, are kept
  and sorted together once. Tied rows then come in the order of their runs
  and blocks, which is their input order, as in the result.
- A step gives all rows up to the last row of some block. It needs the
  blocks that start before that row and were not given wholly before; it
  goes as far as those fit the merge's share of the budget, and at least to
  the end of one block.
- Its blocks are joined in run order and sorted stably; what sorts after
  the step's last row stays for the next.

So only blocks that overlap are held and sorted together. Input that is
nearly in order already is read through; before, each step sorted a block of
every run to give one.
"""

from __future__ import annotations

import functools
import itertools
import json
import operator
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas.lazy.backends.arrow.chunks import in_one_piece
from pandas.lazy.backends.budget import (
    arrays_nbytes,
    trim_heap,
)
from pandas.lazy.backends.convert import _arrow_common_type
from pandas.lazy.backends.spill import (
    _STORAGE_KEY,
    _spill_table,
    _unspill_table,
)
from pandas.lazy.backends.types import n_rows
from pandas.lazy.physical.base import concat_batches
from pandas.lazy.physical.gather import take_all_columns
from pandas.lazy.physical.sort.order import order_by_columns
from pandas.lazy.physical.sort.ranges import (
    first_cuts,
    sorted_ranges,
)
from pandas.lazy.threads import shared_pool

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )
    from pathlib import Path

    from pandas.lazy.backends.budget import MemoryBudget
    from pandas.lazy.backends.types import ArrayDict
    from pandas.lazy.physical.sort.ranges import Lead
    from pandas.lazy.types import Schema

# a run is sorted once the batches held pass this share of the budget
RUN_SHARE = 0.15
# The blocks that the merge joins in a step, as a share of the budget; twice
# that when it is little (a step's cost is partly the same for any size)
MERGE_SHARE = 0.125
_SMALL_STEP_BYTES = 1 << 27
# The blocks of a run file are so large that the merge holds this many at a
# time, within these numbers of rows
_BLOCKS_HELD = 256
_MIN_BLOCK_ROWS = 1 << 10
_MAX_BLOCK_ROWS = 1 << 16
# (an Arrow text column with 32-bit offsets holds 2 GB)
_MAX_STEP_BYTES = 1 << 30

# Rows of an Arrow column gathered at a time
_TAKE_ROWS = 1 << 18


def take_in_slices(arrays: ArrayDict, rows: np.ndarray) -> ArrayDict:
    """``arrays`` at ``rows``. An Arrow column is gathered in slices, side by
    side: with one text column much wider than the rest, its gather alone took
    as long as all others together."""
    n = len(rows)
    wide = [name for name, arr in arrays.items() if not isinstance(arr, np.ndarray)]
    if not wide or n < 2 * _TAKE_ROWS:
        return dict(take_all_columns(arrays, rows, late=False))
    arrays = in_one_piece(arrays)
    index = pa.array(rows)
    tasks = [
        (arrays[name], index.slice(start, _TAKE_ROWS))
        for name in wide
        for start in range(0, n, _TAKE_ROWS)
    ]
    narrow = [name for name in arrays if name not in wide]
    pool = shared_pool("lazy-sort")
    parts = pool.map(
        lambda arr, at: (
            np.take(arr, rows) if isinstance(arr, np.ndarray) else pc.take(arr, at)
        ),
        *zip(*tasks, *((arrays[name], None) for name in narrow), strict=True),
    )
    n_slices = len(range(0, n, _TAKE_ROWS))
    taken: ArrayDict = {
        name: pa.chunked_array(list(itertools.islice(parts, n_slices))) for name in wide
    }
    taken.update(zip(narrow, parts, strict=True))
    return {name: taken[name] for name in arrays}


class _Run:
    """One sorted run in an IPC file, read block by block. ``edges``: the
    columns ``keys`` of the first and last row of each block in turn."""

    def __init__(
        self, path: Path, arrays: ArrayDict, keys: list[str], block_bytes: int
    ) -> None:
        self.path = path
        # (a file holds one dictionary a categorical)
        table = _spill_table(arrays).unify_dictionaries()
        rows = block_bytes * table.num_rows // max(table.nbytes, 1)
        rows = min(max(rows, _MIN_BLOCK_ROWS), _MAX_BLOCK_ROWS)
        # (a chunk's end cuts a block short)
        blocks = table.to_batches(max_chunksize=rows)
        with pa.ipc.new_file(str(path), table.schema) as writer:
            for block in blocks:
                writer.write_batch(block)
        self.nbytes = table.nbytes
        self.schema = table.schema
        self.sizes = np.array([block.num_rows for block in blocks])
        # the row after each block
        self.ends = np.cumsum(self.sizes)
        edges = np.stack([self.ends - self.sizes, self.ends - 1], axis=1).ravel()
        self.edges = table.select(keys).take(pa.array(edges))
        # rows given so far, and those read and not given
        self.given = 0
        self.held = self.schema.empty_table()
        self._reader: pa.ipc.RecordBatchFileReader | None = None

    def load(self, blocks: list[int], schema: pa.Schema) -> None:
        """Hold ``blocks``, the next ones, too; the file goes with its last."""
        if self._reader is None:
            self._reader = pa.ipc.open_file(str(self.path))
        batches = [self._reader.get_batch(i) for i in blocks]
        self.held = pa.concat_tables(
            [_cast(self.held, schema), _cast(pa.Table.from_batches(batches), schema)]
        )
        if blocks[-1] == len(self.sizes) - 1:
            self.close()

    def close(self) -> None:
        self._reader = None
        self.path.unlink(missing_ok=True)


def _cast(table: pa.Table, schema: pa.Schema) -> pa.Table:
    for i, field in enumerate(schema):
        column = table.column(i)
        if column.type == field.type:
            continue
        if pa.types.is_dictionary(field.type):  # (Arrow casts none to another)
            chunks = [
                pa.DictionaryArray.from_arrays(
                    chunk.indices.cast(field.type.index_type),
                    chunk.dictionary,
                    ordered=field.type.ordered,
                )
                for chunk in column.chunks
            ]
            column = pa.chunked_array(chunks, type=field.type)
        else:
            column = column.cast(field.type, safe=False)
        table = table.set_column(i, field, column)
    return table.replace_schema_metadata(schema.metadata)


def sorted_by_columns(
    batches: Iterator[ArrayDict],
    by: tuple[tuple[str, bool], ...],
    budget: MemoryBudget,
) -> Iterator[ArrayDict]:
    """``sorted_stream`` by some of the columns, given as (name, descending)."""
    names = [name for name, _ in by]
    lead = (operator.itemgetter(names[0]), by[0][1])
    order = functools.partial(order_by_columns, by=by)
    return sorted_stream(batches, order, budget, None, names, lead)


def sorted_stream(
    batches: Iterator[ArrayDict],
    order: Callable[[ArrayDict], np.ndarray],
    budget: MemoryBudget,
    schema: Schema | None,
    keys: list[str],
    lead: Lead | None = None,
    nbytes: int | None = None,
) -> Iterator[ArrayDict]:
    """``batches`` sorted by ``order`` (the stable sort permutation of a
    batch, by its columns ``keys``), in batches, holding about ``RUN_SHARE``
    of ``budget`` plus a run being sorted. With its first key, ``lead``, they
    are sorted by ranges of that where it has some (physical/sort/ranges.py).
    ``nbytes``: the size of them all, if known."""
    batches = iter(batches)
    cap = budget.share(RUN_SHARE)
    block_bytes = _step_bytes(budget) // _BLOCKS_HELD
    held: list[ArrayDict] = []
    size = 0
    runs: list[_Run] = []
    try:
        for part in batches:
            if not n_rows(part):
                continue
            held.append(part)
            size += arrays_nbytes(part)
            if size > cap:
                cuts = lead and first_cuts(held, lead, budget, nbytes)
                if lead is not None and cuts is not None:
                    first, held = held, []
                    yield from sorted_ranges(
                        itertools.chain(_handed_on(first), batches),
                        cuts,
                        lead,
                        order,
                        budget,
                        schema,
                        lambda rows, nbytes: sorted_stream(
                            rows,
                            order,
                            budget,
                            schema,
                            keys,
                            None if nbytes is None else lead,
                            nbytes,
                        ),
                    )
                    return
                lead = None
                arrays = concat_batches(held, schema)
                held = []
                size = 0
                ordered = take_in_slices(arrays, order(arrays))
                del arrays
                path = budget.spill_dir() / f"sort-{id(runs):x}-{len(runs)}.arrow"
                runs.append(_Run(path, ordered, keys, block_bytes))
                budget.spilled_bytes += runs[-1].nbytes
                del ordered
                trim_heap()
        if held:
            arrays = concat_batches(held, schema)
            held = []
            last = take_in_slices(arrays, order(arrays))
            del arrays
            if not runs:
                yield last
                return
            path = budget.spill_dir() / f"sort-{id(runs):x}-{len(runs)}.arrow"
            runs.append(_Run(path, last, keys, block_bytes))
            budget.spilled_bytes += runs[-1].nbytes
            del last
        if not runs:
            return
        yield from _merge(runs, order, budget)
    finally:
        for run in runs:
            run.close()


def _handed_on(held: list[ArrayDict]) -> Iterator[ArrayDict]:
    """The batches of ``held``, which lets go of each."""
    while held:
        yield held.pop(0)


def _step_bytes(budget: MemoryBudget) -> int:
    """What the merge holds in a step."""
    share = budget.share(MERGE_SHARE)
    return min(max(share, min(2 * share, _SMALL_STEP_BYTES)), _MAX_STEP_BYTES)


def _common_schema(schemas: list[pa.Schema]) -> pa.Schema:
    """One schema for the columns of all runs. They differ where the codes of
    a text column got wider as more values were seen, or a computed column
    came as integers from some batches and as floats from others."""
    first = schemas[0]
    if all(schema.equals(first, check_metadata=True) for schema in schemas):
        return first
    dtypes = [json.loads(schema.metadata[_STORAGE_KEY]) for schema in schemas]
    fields = []
    storage = {}
    for name in first.names:
        kinds = list(dict.fromkeys(schema.field(name).type for schema in schemas))
        held = {dtype.get(name) for dtype in dtypes}
        kind: pa.DataType | None = kinds[0]
        if None not in held and "object" not in held:
            dtype = np.result_type(*map(np.dtype, held))
            storage[name] = dtype.str
            if len(kinds) > 1:
                kind = pa.from_numpy_dtype(dtype)
        elif held == {"object"}:
            storage[name] = "object"
        if len(kinds) > 1 and name not in storage:
            if all(map(pa.types.is_dictionary, kinds)):
                kind = max(kinds, key=lambda kind: kind.index_type.bit_width)
            else:
                kind = _arrow_common_type(kinds)
        if kind is None:
            raise TypeError(f"batches of column {name!r} have types {kinds}")
        fields.append(pa.field(name, kind))
    return pa.schema(fields, {_STORAGE_KEY: json.dumps(storage).encode()})


def _merge(
    runs: list[_Run], order: Callable[[ArrayDict], np.ndarray], budget: MemoryBudget
) -> Iterator[ArrayDict]:
    """The rows of the sorted ``runs`` in one stable order (see the module
    docstring)."""
    schema = _common_schema([run.schema for run in runs])
    keys = pa.schema(
        [schema.field(name) for name in runs[0].edges.column_names], schema.metadata
    )
    edges = _arrays_of(pa.concat_tables([_cast(run.edges, keys) for run in runs]))
    place = np.empty(n_rows(edges), dtype=np.int64)
    place[order(edges)] = np.arange(len(place))
    del edges
    # of each block: the places of its first and last row among those of all,
    # its rows, its run and its number there
    firsts, lasts = place[::2], place[1::2]
    sizes = np.concatenate([run.sizes for run in runs])
    owner = np.repeat(np.arange(len(runs)), [len(run.sizes) for run in runs])
    number = np.concatenate([np.arange(len(run.sizes)) for run in runs])
    opening, closing = np.argsort(firsts), np.argsort(lasts)
    # when the blocks closing up to the k-th are given: how many blocks have
    # started, the rows of those, and of the closed ones
    started = np.searchsorted(firsts[opening], lasts[closing], side="right")
    read = np.cumsum(sizes[opening])[started - 1]
    closed = np.cumsum(sizes[closing])

    row_bytes = max(sum(r.nbytes for r in runs) // int(closed[-1]), 1)
    limit = _step_bytes(budget) // row_bytes
    pool = shared_pool("lazy-sort")
    at = loaded = 0
    while at < len(closing):
        done = int(closed[at - 1]) if at else 0
        to = max(int(np.searchsorted(read, done + limit, side="right")) - 1, at)
        blocks: dict[int, list[int]] = {}
        for block in np.sort(opening[loaded : started[to]]).tolist():
            blocks.setdefault(int(owner[block]), []).append(int(number[block]))
        list(pool.map(lambda i: runs[i].load(blocks[i], schema), blocks))
        loaded = int(started[to])
        active = [run for run in runs if run.held.num_rows]
        counts = np.array([run.held.num_rows for run in active])
        joined = _arrays_of(pa.concat_tables([run.held for run in active]))
        perm = order(joined)
        # the step's last row, among the joined rows
        end = runs[owner[closing[to]]]
        row = int(end.ends[number[closing[to]]]) - end.given - 1
        row += int(counts[: active.index(end)].sum())
        taken = perm[: int(np.flatnonzero(perm == row)[0]) + 1]
        yield take_in_slices(joined, taken)
        del joined
        # a run's rows come out in its own order: what is left of each is
        # the end of what it held
        of = np.repeat(np.arange(len(active)), counts)
        gone = np.bincount(of[taken], minlength=len(active)).tolist()
        for run, n in zip(active, gone, strict=True):
            run.given += n
            run.held = run.held.slice(n)
        at = to + 1
        trim_heap()


def _arrays_of(table: pa.Table) -> ArrayDict:
    """The arrays of a spill table, its columns joined side by side."""
    names = table.column_names
    pool = shared_pool("lazy-sort")
    parts = pool.map(lambda name: _unspill_table(table.select([name])), names)
    return {name: part[name] for name, part in zip(names, parts, strict=True)}
