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
import functools
import itertools
import threading
from typing import (
    TYPE_CHECKING,
)

import numpy as np
import pyarrow as pa

from pandas._libs.algos import groupsort_indexer
from pandas._libs.lazy_rows import (
    float_hashes,
    halved,
)

from pandas.lazy.backends.arrow.chunks import one_chunk
from pandas.lazy.backends.budget import arrays_nbytes
from pandas.lazy.backends.convert import concat_parts
from pandas.lazy.backends.numpy.join import by_slices
from pandas.lazy.backends.raw_file import (
    RawFile,
    as_bytes,
)
from pandas.lazy.backends.types import n_rows
from pandas.lazy.physical.base import concat_batches
from pandas.lazy.physical.gather import take_all_columns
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
# share of the query's budget the state of an operator may hold; the rest is
# for the batch being read and the operators around it
STATE_SHARE = 0.5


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


def storable(arr: ArrayLike, key: bool) -> bool:
    """Whether a column can be held in spill files and keyed by hash."""
    if isinstance(arr, np.ndarray):
        return arr.dtype.kind in "iufbmM"
    if isinstance(arr, (pa.Array, pa.ChunkedArray)):
        t = arr.type
        if pa.types.is_dictionary(t) or pa.types.is_nested(t):
            return False
        if pa.types.is_string_view(t) or pa.types.is_binary_view(t):
            return False  # (pyarrow takes no rows of these)
        return not (key and pa.types.is_null(t))
    return False


# --------------------------------------------------------------------------
# The parts


def grouped[T](
    pieces: Iterable[T], rows: int, count: Callable[[T], int]
) -> Iterator[list[T]]:
    """``pieces`` in groups of about ``rows`` rows, by the ``count`` of each (one
    of most of that many is a group alone); those without rows are left out."""
    group: list[T] = []
    n = 0
    for piece in pieces:
        m = count(piece)
        if m == 0:
            continue
        group.append(piece)
        n += m
        if n >= rows * 3 // 4:
            yield group
            group, n = [], 0
    if group:
        yield group


@dataclass
class Placed:
    """The rows of a batch in the order of their parts: those of part ``i``
    are at ``bounds[i]:bounds[i + 1]``. ``types``: the types that the NumPy
    columns have by themselves; some are held in half the space."""

    arrays: ArrayDict
    bounds: np.ndarray
    types: dict[str, np.dtype]
    stored: int


def _halved(arr: ArrayLike) -> np.ndarray | None:
    """An int64 column as int32, or a float64 column as float32, when that
    keeps every value."""
    if not isinstance(arr, np.ndarray) or not len(arr):
        return None
    if arr.dtype == np.int64:
        half = np.empty(len(arr), dtype=np.int32)
    elif arr.dtype == np.float64:
        half = np.empty(len(arr), dtype=np.float32)
    else:
        return None
    return half if halved(np.ascontiguousarray(arr), half) else None


def _narrowed(arrays: ArrayDict) -> tuple[ArrayDict, dict[str, np.dtype]]:
    """``arrays`` with the columns that fit held in half the space, and the
    types the NumPy columns had: keys, row numbers and counts mostly fit, which
    halves what is copied and written of them."""
    halves = {name: _halved(arr) for name, arr in arrays.items()}
    narrow = {name: half for name, half in halves.items() if half is not None}
    types = {
        name: arr.dtype for name, arr in arrays.items() if isinstance(arr, np.ndarray)
    }
    return {**arrays, **narrow}, types


@dataclass
class _Extent:
    """Rows ``lo:hi`` of a batch on disk: where each NumPy column of the batch
    is, and where these rows of its Arrow columns are, as a record batch."""

    columns: dict[str, tuple[np.dtype, int]]
    lo: int
    hi: int
    schema: pa.Schema | None = None
    at: int = 0
    nbytes: int = 0


class Partitions:
    """Held rows in ``n_parts`` parts: arrays in memory, or in one file in a
    folder once ``to_disk`` moved them there. ``write`` places a row by
    ``PART_BITS`` bits of its key hash at ``level``.

    On disk a batch is written column by column, its rows in the order of the
    parts: a few large writes, where a file for each part took one for each
    part and column. The file is removed when the last part is."""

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
        self._extents: list[list[_Extent]] = [[] for _ in range(n_parts)]
        self._file: RawFile | None = None
        self._n_files = 0
        self._names: list[str] = []
        # the types the NumPy columns are read back in: pieces of them may take
        # half the space, or be whole numbers where others are floats (a
        # division has infinities in the batches with a divisor of zero only)
        self._types: dict[str, np.dtype] = {}
        self._lock = threading.Lock()

    @property
    def in_memory(self) -> bool:
        return self.folder is None

    def split_part(self, i: int) -> Partitions:
        """Empty parts on disk for the rows of part ``i``, by the next bits of
        their hash."""
        tag = f"{self.tag}-{i}"
        return Partitions(self.keys, self.level + 1, tag, self.folder)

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
        arrays, types = _narrowed(arrays)
        # a counting sort (an argsort of the part numbers took 48 ms a
        # million rows)
        order, counts = groupsort_indexer(ids, self.n_parts)
        ordered = dict(take_all_columns(arrays, order, late=False))
        return Placed(ordered, np.cumsum(counts), types, arrays_nbytes(ordered))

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
        with self._lock:
            # (parts are written side by side as they are reduced)
            for name, dtype in placed.types.items():
                known = self._types.get(name, dtype)
                self._types[name] = (
                    known if known == dtype else np.result_type(known, dtype)
                )
        if self.folder is None:
            for i, lo, hi in spans:
                piece = {k: a[lo:hi] for k, a in placed.arrays.items()}
                self._held[i].append(piece)
                self._count(i, piece)
        else:
            self._write(placed.arrays, spans)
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
        arrays, types = _narrowed(arrays)
        return self.append(Placed(arrays, bounds, types, arrays_nbytes(arrays)))

    def _count(self, i: int, piece: ArrayDict) -> None:
        stored = arrays_nbytes(piece)
        self.stored[i] += stored
        self.sizes[i] += stored + self._saved(piece)

    def _saved(self, piece: ArrayDict) -> int:
        """The bytes more that ``piece`` takes once it is read."""
        return n_rows(piece) * self._wider(piece)

    def _wider(self, arrays: ArrayDict) -> int:
        """The bytes more that a row of ``arrays`` takes once it is read."""
        return sum(
            self._types[name].itemsize - arr.dtype.itemsize
            for name, arr in arrays.items()
            if isinstance(arr, np.ndarray)
        )

    def _write(self, arrays: ArrayDict, spans: list[tuple[int, int, int]]) -> None:
        """Write the rows ``lo:hi`` of ``arrays`` to part ``i``, for each
        ``(i, lo, hi)``."""
        self._names = list(arrays)
        with self._lock:
            if self._file is None:
                assert self.folder is not None
                name = f"{self.tag}-{self._n_files}.rows"
                self._file = RawFile(self.folder / name)
                self._n_files += 1
        file = self._file
        numpy = {k: a for k, a in arrays.items() if isinstance(a, np.ndarray)}
        jobs = [functools.partial(file.write, [as_bytes(a)]) for a in numpy.values()]
        others = {k: a for k, a in arrays.items() if k not in numpy}
        messages: list[pa.Buffer] = []
        if others:
            table = pa.table(others).combine_chunks()
            (batch,) = table.to_batches() or [None]
            messages = [batch.slice(lo, hi - lo).serialize() for _, lo, hi in spans]
            jobs.append(functools.partial(file.write, messages))
        size = arrays_nbytes(arrays)
        if size >= _SHARED_WRITE and thread_count() > 1 and not on_engine_thread():
            starts = list(shared_pool("lazy-spill").map(lambda job: job(), jobs))
        else:
            starts = [job() for job in jobs]
        columns = {
            k: (a.dtype, at) for (k, a), at in zip(numpy.items(), starts, strict=False)
        }
        fixed = sum(a.dtype.itemsize for a in numpy.values())
        wider = self._wider(numpy)
        at = starts[-1]
        for j, (i, lo, hi) in enumerate(spans):
            extent = _Extent(columns, lo, hi)
            if messages:
                extent.schema = batch.schema
                extent.at, extent.nbytes = at, len(messages[j])
                at += extent.nbytes
            self._extents[i].append(extent)
            stored = fixed * (hi - lo) + extent.nbytes
            self.stored[i] += stored
            self.sizes[i] += stored + wider * (hi - lo)

    def to_disk(self, folder: Path) -> int:
        """Move the parts to a file in ``folder``; the bytes written."""
        self.folder = folder
        held, self._held = self._held, [[] for _ in range(self.n_parts)]
        before = sum(self.stored)
        for i, pieces in enumerate(held):
            self.sizes[i] = self.stored[i] = 0
            while pieces:
                piece = pieces.pop(0)
                self._write(piece, [(i, 0, n_rows(piece))])
        return before

    # -- reading ----------------------------------------------------------

    def _joined(self, pieces: list[ArrayDict]) -> ArrayDict:
        """``pieces`` as one, each column in its own type."""
        other = {
            k: dtype
            for k, dtype in self._types.items()
            if any(getattr(piece[k], "dtype", dtype) != dtype for piece in pieces)
        }
        rest = [{k: a for k, a in piece.items() if k not in other} for piece in pieces]
        joined = concat_batches(rest, None) if rest[0] else {}
        return {
            k: np.concatenate([piece[k] for piece in pieces], dtype=other[k])
            if k in other
            else joined[k]
            for k in pieces[0]
        }

    def _read(self, extents: list[_Extent]) -> ArrayDict:
        """The rows of ``extents``."""
        file = self._file
        assert file is not None
        if any(e.columns.keys() != extents[0].columns.keys() for e in extents):
            # a column that is NumPy in some and Arrow in others (a count, by how the
            # rows were grouped)
            runs = itertools.groupby(extents, lambda e: e.columns.keys())
            return concat_batches([self._read(list(run)) for _, run in runs], None)
        ends = np.cumsum([e.hi - e.lo for e in extents]).tolist()
        out: ArrayDict = {}
        rows = [e.hi - e.lo for e in extents]
        for name in extents[0].columns:
            kinds = [e.columns[name][0] for e in extents]
            places = [
                e.columns[name][1] + e.lo * kind.itemsize
                for e, kind in zip(extents, kinds, strict=True)
            ]
            sizes = [n * kind.itemsize for n, kind in zip(rows, kinds, strict=True)]
            held = file.read(places, sizes)
            wanted = self._types[name]
            if len(set(kinds)) == 1:
                out[name] = held.view(kinds[0]).astype(wanted, copy=False)
                continue
            whole = np.empty(ends[-1], wanted)
            start = 0
            for n, end, kind, size in zip(rows, ends, kinds, sizes, strict=True):
                whole[end - n : end] = np.frombuffer(held, kind, n, start)
                start += size
            out[name] = whole
        if extents[0].schema is not None:
            sizes = [e.nbytes for e in extents]
            messages = pa.py_buffer(file.read([e.at for e in extents], sizes))
            batches = [
                pa.ipc.read_record_batch(
                    messages.slice(end - e.nbytes, e.nbytes), e.schema
                )
                for e, end in zip(extents, np.cumsum(sizes).tolist(), strict=True)
            ]
            for j, name in enumerate(extents[0].schema.names):
                out[name] = concat_parts([b.column(j) for b in batches], "stream")
        return {name: out[name] for name in self._names}

    def batches(self, i: int, rows: int) -> Iterator[ArrayDict]:
        """The rows of part ``i`` in pieces of about ``rows`` rows."""
        if self.folder is None:
            for group in grouped(self._held[i], rows, n_rows):
                yield self._joined(group)
        else:
            for extents in grouped(self._extents[i], rows, lambda e: e.hi - e.lo):
                yield self._read(extents)

    def read(self, i: int) -> ArrayDict:
        return self.read_parts(i, i + 1)

    def read_parts(self, lo: int, hi: int) -> ArrayDict:
        """The rows of the parts ``lo:hi``, one part after the other."""
        if self.folder is None:
            pieces = [piece for held in self._held[lo:hi] for piece in held]
            return self._joined(pieces) if pieces else {}
        extents = [extent for of in self._extents[lo:hi] for extent in of]
        return self._read(extents) if extents else {}

    def reduce(
        self, i: int, work: Callable[[ArrayDict], ArrayDict], in_place: bool = True
    ) -> None:
        """Replace the rows of part ``i``, held in memory, by ``work`` of them,
        which only leaves out rows, if ``in_place``."""
        assert self.folder is None
        pieces, self._held[i] = self._held[i], []
        self.sizes[i] = self.stored[i] = 0
        if not pieces:
            return
        if not in_place:
            self.write_part(i, work(self._joined(pieces)))
            return
        types = [[getattr(a, "dtype", None) for a in p.values()] for p in pieces]
        same = all(t == types[0] for t in types)
        rows = work(concat_batches(pieces, None) if same else self._joined(pieces))
        self._held[i].append(rows)
        self._count(i, rows)

    def remove(self, i: int) -> None:
        """Let go of the rows of part ``i``."""
        self.sizes[i] = self.stored[i] = 0
        self._held[i] = []
        self._extents[i] = []
        with self._lock:
            if self._file is not None and not any(self._extents):
                self._file.remove()
                self._file = None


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
    0.0, every NaN, every missing value, a whole number as an integer or as a
    float)."""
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
            out = np.empty(n, dtype=np.uint64)
            values = np.ascontiguousarray(arr, dtype=np.float64)
            float_hashes(values, int(_NULL_HASH), out)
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
