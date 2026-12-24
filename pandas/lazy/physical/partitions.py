"""
Rows in parts, in memory or on disk (lazy_dev/docs/LARGER_THAN_MEMORY.md).

``Partitions`` holds the rows of a group-by's state, a table of a join, or
the input of a window or a distinct, each row in the part that a hash of its
keys (``key_hashes``) or its range gives it. A batch takes two steps: its rows
are put in the order of their parts (``placed``), which needs nothing but the
batch and so runs for several batches side by side (``InTurn``), and the pieces
are added to their parts (``append``) in the order of the batches.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
)

import numpy as np
import pyarrow as pa

from pandas._libs.algos import groupsort_indexer
from pandas.lazy.backends.arrow.chunks import one_chunk
from pandas.lazy.backends.budget import arrays_nbytes
from pandas.lazy.backends.numpy.join import by_slices
from pandas.lazy.backends.spill import (
    _spill_table,
    _unspill_table,
    wider_schema,
)
from pandas.lazy.physical.base import concat_batches
from pandas.lazy.physical.join import take_all_columns
from pandas.lazy.physical.late import n_rows
from pandas.lazy.threads import (
    on_engine_thread,
    shared_pool,
    thread_count,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
        Iterator,
    )
    from concurrent.futures import Future
    from pathlib import Path

    from pandas.lazy.backends.types import (
        ArrayDict,
        ArrayLike,
    )

# Parts a state or a table is split into by a hash
PARTS = 64
PART_BITS = 6
# Times a part can be split again (by other bits of the 64-bit hash)
MAX_LEVEL = 64 // PART_BITS - 1
# Rows read at a time of a part that is split again
RESPLIT_ROWS = 1 << 18
# A batch of at least this many bytes is written by several threads
_SHARED_WRITE = 1 << 21
_INT32 = np.iinfo(np.int32)


# --------------------------------------------------------------------------
# Work side by side, taken in turn


class InTurn[T]:
    """Tasks run side by side, their results given to ``take`` one by one in
    the order they were submitted, while those not yet taken hold at most
    ``limit`` bytes (one always runs)."""

    def __init__(self, take: Callable[[T], object], limit: int | None) -> None:
        self.take = take
        self.limit = limit
        self._pool = shared_pool("lazy-parts")
        self._running: deque[tuple[int, Future[T]]] = deque()
        self._held = 0

    def submit(self, size: int, task: Callable[[], T]) -> None:
        """Run ``task``, which holds ``size`` bytes."""
        while self._running and (
            (self.limit is not None and self._held + size > self.limit)
            or len(self._running) > self._pool._max_workers
        ):
            self._next()
        self._running.append((size, self._pool.submit(task)))
        self._held += size

    def _next(self) -> None:
        size, future = self._running.popleft()
        self._held -= size
        self.take(future.result())

    def finish(self) -> None:
        """Take what is left."""
        while self._running:
            self._next()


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


# --------------------------------------------------------------------------
# The parts


def grouped(batches: Iterable[ArrayDict], rows: int) -> Iterator[list[ArrayDict]]:
    """``batches`` in groups of about ``rows`` rows (a batch of most of that
    many is a group alone); those without rows are left out."""
    group: list[ArrayDict] = []
    n = 0
    for batch in batches:
        m = n_rows(batch)
        if m == 0:
            continue
        group.append(batch)
        n += m
        if n >= rows * 3 // 4:
            yield group
            group, n = [], 0
    if group:
        yield group


@dataclass
class Placed:
    """The rows of a batch in the order of their parts: those of part ``i``
    are at ``bounds[i]:bounds[i + 1]``. Their columns in ``narrow`` are int64
    columns held as int32."""

    arrays: ArrayDict
    bounds: np.ndarray
    narrow: frozenset[str]
    stored: int


def _narrowed(arrays: ArrayDict) -> tuple[ArrayDict, frozenset[str]]:
    """``arrays`` with the int64 columns whose values all fit int32 held as
    that, and their names: keys and row numbers mostly do, which halves what
    is copied and written of them."""
    narrow = {
        name: arr.astype(np.int32)
        for name, arr in arrays.items()
        if isinstance(arr, np.ndarray)
        and arr.dtype == np.int64
        and len(arr)
        and arr.min() >= _INT32.min
        and arr.max() <= _INT32.max
    }
    return {**arrays, **narrow}, frozenset(narrow)


class Partitions:
    """Held rows in ``n_parts`` parts: arrays in memory, or Arrow IPC
    stream files in a folder once ``to_disk`` moved them there. ``write``
    places a row by ``PART_BITS`` bits of its key hash at ``level``."""

    def __init__(
        self,
        keys: list[str],
        level: int,
        tag: str,
        folder: Path | None = None,
        n_parts: int = PARTS,
    ) -> None:
        self.n_parts = n_parts
        self.keys = keys
        self.level = level
        self.tag = tag
        self.folder = folder
        # the bytes of each part's rows as they are read back, and as held
        self.sizes = [0] * n_parts
        self.stored = [0] * n_parts
        self._held: list[list[ArrayDict]] = [[] for _ in range(n_parts)]
        self._writers: list[pa.ipc.RecordBatchStreamWriter | None] = [None] * n_parts
        # a part has another file for each schema it was written with
        self._files = [0] * n_parts
        self._written_as: list[pa.Schema | None] = [None] * n_parts
        self._schema: pa.Schema | None = None
        # int64 columns some of whose pieces are int32
        self._narrow: frozenset[str] = frozenset()

    @property
    def in_memory(self) -> bool:
        return self.folder is None

    def path(self, i: int, file: int = 0) -> Path:
        assert self.folder is not None
        more = f"-{file}" if file else ""
        return self.folder / f"{self.tag}-l{self.level}-p{i:02d}{more}.arrow"

    # -- writing ----------------------------------------------------------

    def placed(self, arrays: ArrayDict, hashes: np.ndarray | None = None) -> Placed:
        """``arrays``' rows in the order of their parts, by ``hashes`` when
        their keys are not columns. Changes nothing here."""
        shift = 64 - PART_BITS * (self.level + 1)
        arrays = in_one_piece(arrays)
        if hashes is None:
            hashes = key_hashes(arrays, self.keys)
        ids = ((hashes >> np.uint64(shift)) & np.uint64(PARTS - 1)).astype(np.intp)
        return self.placed_at(arrays, ids)

    def placed_at(self, arrays: ArrayDict, ids: np.ndarray) -> Placed:
        """As ``placed``, each row in the part ``ids`` gives it."""
        arrays, narrow = _narrowed(arrays)
        # a counting sort (an argsort of the part numbers took 48 ms a
        # million rows)
        order, counts = groupsort_indexer(ids, self.n_parts)
        ordered = dict(take_all_columns(arrays, order, late=False))
        return Placed(ordered, np.cumsum(counts), narrow, arrays_nbytes(ordered))

    def append(self, placed: Placed) -> int:
        """Append rows to their parts; the bytes held or written."""
        bounds = placed.bounds.tolist()
        spans = [
            (i, bounds[i], bounds[i + 1])
            for i in range(self.n_parts)
            if bounds[i + 1] > bounds[i]
        ]
        if not spans:
            return 0
        self._narrow |= placed.narrow
        wider = 4 * len(placed.narrow)
        if self.folder is None:
            for i, lo, hi in spans:
                piece = {k: a[lo:hi] for k, a in placed.arrays.items()}
                self._held[i].append(piece)
                self._count(i, arrays_nbytes(piece), wider * (hi - lo))
            return placed.stored
        table = self._typed(_spill_table(placed.arrays))

        def write(spans: list[tuple[int, int, int]]) -> None:
            for i, lo, hi in spans:
                self._write_file(i, table.slice(lo, hi - lo), wider)

        threads = 1 if on_engine_thread() else min(thread_count(), len(spans))
        if threads > 1 and placed.stored >= _SHARED_WRITE:
            # (each part has a file of its own)
            list(
                shared_pool("lazy-spill").map(
                    write, [spans[t::threads] for t in range(threads)]
                )
            )
        else:
            write(spans)
        return placed.stored

    def write(self, arrays: ArrayDict, hashes: np.ndarray | None = None) -> int:
        """Append ``arrays``' rows to their parts; the bytes added."""
        return self.append(self.placed(arrays, hashes)) if n_rows(arrays) else 0

    def write_part(self, i: int, arrays: ArrayDict) -> int:
        """Append ``arrays``, all of whose rows belong to part ``i``."""
        bounds = np.zeros(self.n_parts + 1, dtype=np.intp)
        bounds[i + 1 :] = n_rows(arrays)
        return self.write_in_order(arrays, bounds)

    def write_in_order(self, arrays: ArrayDict, bounds: np.ndarray) -> int:
        """Append ``arrays``, whose rows ``bounds[i]:bounds[i + 1]`` belong to
        part ``i``."""
        arrays, narrow = _narrowed(arrays)
        return self.append(Placed(arrays, bounds, narrow, arrays_nbytes(arrays)))

    def _count(self, i: int, stored: int, wider: int) -> None:
        self.stored[i] += stored
        self.sizes[i] += stored + wider

    def _typed(self, table: pa.Table) -> pa.Table:
        """``table`` in the types the files are written with, which become
        wider when a column's values no longer fit them."""
        if self._schema is None:
            self._schema = table.schema
        elif table.schema != self._schema:
            self._schema = wider_schema(self._schema, table.schema, self._narrow)
            table = table.cast(self._schema)
        return table

    def _write_file(self, i: int, table: pa.Table, wider: int) -> None:
        writer = self._writers[i]
        if writer is None or self._written_as[i] is not self._schema:
            self.close_part(i)
            writer = pa.ipc.new_stream(str(self.path(i, self._files[i])), self._schema)
            self._writers[i] = writer
            self._written_as[i] = self._schema
            self._files[i] += 1
        writer.write_table(table)
        self._count(i, table.nbytes, wider * len(table))

    def to_disk(self, folder: Path) -> int:
        """Move the parts to files in ``folder``; the bytes written."""
        self.folder = folder
        held, self._held = self._held, [[] for _ in range(self.n_parts)]
        before = sum(self.stored)
        for i, pieces in enumerate(held):
            self.sizes[i] = self.stored[i] = 0
            while pieces:
                piece = pieces.pop(0)
                narrow = sum(piece[k].dtype == np.int32 for k in self._narrow)
                self._write_file(i, self._typed(_spill_table(piece)), 4 * narrow)
        return before

    def close(self) -> None:
        for i in range(self.n_parts):
            self.close_part(i)

    def close_part(self, i: int) -> None:
        writer, self._writers[i] = self._writers[i], None
        if writer is not None:
            writer.close()

    # -- reading ----------------------------------------------------------

    def _pieces(self, i: int, rows: int | None = None) -> Iterator[ArrayDict]:
        """The rows of part ``i`` in pieces, narrow columns as they are held:
        on disk of about ``rows`` rows, or of a file each."""
        if self.sizes[i] == 0:
            return
        if self.folder is None:
            yield from self._held[i]
            return
        for file in range(self._files[i]):
            with pa.ipc.open_stream(str(self.path(i, file))) as reader:
                if rows is None:
                    yield _unspill_table(reader.read_all())
                    continue
                # (what a piece costs by itself adds up over small ones)
                group: list[pa.RecordBatch] = []
                n = 0
                for batch in reader:
                    group.append(batch)
                    n += len(batch)
                    if n >= rows * 3 // 4:
                        yield _unspill_table(pa.Table.from_batches(group))
                        group, n = [], 0
                if group:
                    yield _unspill_table(pa.Table.from_batches(group))

    def _joined(self, pieces: list[ArrayDict]) -> ArrayDict:
        """``pieces`` as one, narrow columns as int64 again."""
        rest = [
            {k: a for k, a in piece.items() if k not in self._narrow}
            for piece in pieces
        ]
        joined = concat_batches(rest, None) if rest[0] else {}
        return {
            k: np.concatenate([piece[k] for piece in pieces], dtype=np.int64)
            if k in self._narrow
            else joined[k]
            for k in pieces[0]
        }

    def batches(self, i: int, rows: int) -> Iterator[ArrayDict]:
        """The rows of part ``i`` in pieces of about ``rows`` rows."""
        for group in grouped(self._pieces(i, rows), rows):
            yield self._joined(group)

    def read(self, i: int) -> ArrayDict:
        pieces = list(self._pieces(i))
        return self._joined(pieces) if pieces else {}

    def reduce(self, i: int, work: Callable[[ArrayDict], ArrayDict]) -> None:
        """Replace the rows of part ``i``, held in memory, by ``work`` of them,
        which only leaves out rows."""
        assert self.folder is None
        pieces, self._held[i] = self._held[i], []
        self.sizes[i] = self.stored[i] = 0
        if not pieces:
            return
        types = [[getattr(a, "dtype", None) for a in p.values()] for p in pieces]
        same = all(t == types[0] for t in types)
        rows = work(concat_batches(pieces, None) if same else self._joined(pieces))
        self._held[i].append(rows)
        narrow = sum(rows[k].dtype == np.int32 for k in self._narrow)
        self._count(i, arrays_nbytes(rows), 4 * narrow * n_rows(rows))

    def remove(self, i: int) -> None:
        self.sizes[i] = self.stored[i] = 0
        if self.folder is None:
            self._held[i] = []
            return
        self.close_part(i)
        for file in range(self._files[i]):
            self.path(i, file).unlink(missing_ok=True)
        self._files[i] = 0


# --------------------------------------------------------------------------
# Key hashes

_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_NULL_HASH = np.uint64(0x5BD1E9955BD1E995)


def _mix(h: np.ndarray) -> np.ndarray:
    """splitmix64's finaliser, in place."""
    from pandas._libs.lazy_groupby import splitmix_inplace

    splitmix_inplace(h)
    return h


def key_hashes(arrays: ArrayDict, keys: list[str]) -> np.ndarray:
    """A 64-bit hash of each row's group keys on which keys the group-by
    takes as one group are equal, whatever batch they came in (-0.0 and
    0.0, every NaN, every missing value)."""
    n = n_rows(arrays)
    h: np.ndarray | None = None
    for k in keys:
        column = _column_hash(arrays[k], n)
        if h is None:
            h = column
        else:
            with np.errstate(over="ignore"):
                h *= _GOLDEN
                h += column
    if h is None:
        h = np.zeros(n, dtype=np.uint64)
    return _mix(h)


def _int_hash(v: np.ndarray) -> np.ndarray:
    """A hash of each value of ``v`` (its bits as an int64), fresh."""
    from pandas._libs.lazy_groupby import splitmix_i8

    out = np.empty(len(v), dtype=np.uint64)
    splitmix_i8(np.ascontiguousarray(v.astype(np.int64, copy=False)), out)
    return out


def _column_hash(arr: ArrayLike, n: int) -> np.ndarray:
    from pandas.core.util.hashing import hash_array

    if isinstance(arr, np.ndarray):
        kind = arr.dtype.kind
        if kind == "f":
            v = arr.astype(np.float64) + 0.0
            nan = np.isnan(v)
            v[nan] = 0.0
            out = _int_hash(v.view(np.int64))
            out[nan] = _NULL_HASH
            return out
        if kind in "mM":
            out = _int_hash(arr.view(np.int64))
            out[np.isnat(arr)] = _NULL_HASH
            return out
        if kind in "iub":
            return _int_hash(arr)
        return hash_array(arr, categorize=False)
    if isinstance(arr, pa.ChunkedArray):
        arr = arr.combine_chunks() if arr.num_chunks != 1 else arr.chunk(0)
    t = arr.type
    nulls = arr.is_null().to_numpy(zero_copy_only=False) if arr.null_count else None
    if pa.types.is_string(t) or pa.types.is_large_string(t):
        out = _text_hash(arr.fill_null("") if nulls is not None else arr, n)
    elif pa.types.is_integer(t) or pa.types.is_boolean(t) or pa.types.is_temporal(t):
        if pa.types.is_boolean(t):
            arr = arr.cast(pa.int8())
        elif not pa.types.is_integer(t):
            arr = arr.view(pa.int64() if t.bit_width == 64 else pa.int32())
        v = arr.fill_null(0).to_numpy(zero_copy_only=False)
        out = _int_hash(v)
    elif pa.types.is_floating(t):
        v = arr.cast(pa.float64()).fill_null(0.0).to_numpy(zero_copy_only=False)
        return _column_hash(np.where(nulls, np.nan, v) if nulls is not None else v, n)
    else:
        # decimals, binary and the rest: through their pandas values
        from pandas.lazy.backends.convert import array_to_pandas

        return hash_array(np.asarray(array_to_pandas(arr), dtype=object))
    if nulls is not None:
        out[nulls] = _NULL_HASH
    return out


def in_one_piece(arrays: ArrayDict) -> ArrayDict:
    """``arrays`` with every column in one chunk, before its rows are hashed
    and put in another order (either would join the chunks by itself)."""
    return {
        k: one_chunk(a) if isinstance(a, pa.ChunkedArray) and a.num_chunks > 1 else a
        for k, a in arrays.items()
    }


def _text_hash(arr: pa.Array, n: int) -> np.ndarray:
    from pandas._libs.lazy_groupby import hash_string_col

    bufs = arr.buffers()
    wide = pa.types.is_large_string(arr.type)
    offsets = np.frombuffer(
        bufs[1], dtype=np.int64 if wide else np.int32, count=arr.offset + n + 1
    )[arr.offset :]
    offsets = np.ascontiguousarray(offsets.astype(np.int64, copy=False))
    data = (
        np.zeros(0, dtype=np.uint8)
        if bufs[2] is None
        else np.frombuffer(bufs[2], dtype=np.uint8)
    )
    acc = np.empty(n, dtype=np.uint64)
    acc2 = np.empty(n, dtype=np.uint64)
    by_slices(n, lambda lo, hi: hash_string_col(offsets, data, acc, acc2, True, lo, hi))
    return acc
