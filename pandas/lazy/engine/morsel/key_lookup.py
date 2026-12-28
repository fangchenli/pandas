"""Which row of a table has a key: position arrays and hash tables of whole numbers,
built on all threads."""

from __future__ import annotations

from functools import partial
import itertools
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from pandas._libs import lazy_morsel as lm

from pandas.lazy.backends.join_keys import (
    as_i8,
    key_packing,
    packed_keys,
)
from pandas.lazy.backends.numpy.join import (
    give_pos,
    join_pool,
)
from pandas.lazy.backends.numpy.slices import min_max
from pandas.lazy.engine.morsel.scheduler import (
    fork,
    on_worker,
)
from pandas.lazy.threads import threads_for

if TYPE_CHECKING:
    from collections.abc import Callable


# A build side whose keys span at most this many values is looked up through
# a position array whatever its size: the array is scratch that the next
# join reuses, and a probe of it is one load where a hash table's is a
# hash, a load and a compare.
_DENSE_MIN_SLOTS = 1 << 24


# A build side whose keys are few for a long span (at least this many slots,
# and this many per key) skips clearing the position array
# (``sparse_build``): clearing 24 MB costs more than scattering 100K keys
# into it. A probe then pays one more load, of the build key, per hit.
_SPARSE_MIN_SPAN = 1 << 20


_SPARSE_MIN_SPAN_PER_ROW = 8


# Position arrays this long are filled by several threads.
_PARALLEL_BUILD_MIN_SLOTS = 1 << 20


def _dense_build(keys: np.ndarray, kmin: int, pos: np.ndarray) -> bool:
    """``pos[key - kmin] = row`` (-1 = absent); False on a repeated key.
    A long array is filled by slot range on the join pool: clearing it
    costs more than scattering a short build side into it."""
    from pandas._libs.lazy_join import dense_build_range_i8

    span = len(pos)
    n_threads = threads_for(span, _PARALLEL_BUILD_MIN_SLOTS)
    if span < _PARALLEL_BUILD_MIN_SLOTS or n_threads == 1:
        return not dense_build_range_i8(keys, kmin, 0, span, pos)
    bounds = np.linspace(0, span, n_threads + 1).astype(np.int64)
    ranges = [(int(bounds[i]), int(bounds[i + 1])) for i in range(n_threads)]

    def build(part: tuple[int, int]) -> bool:
        return dense_build_range_i8(keys, kmin, *part, pos)

    if on_worker():
        dups = fork([partial(build, part) for part in ranges])
    else:
        dups = list(join_pool().map(build, ranges))
    return not any(dups)


# Membership tables over this many keys are built across the workers.
_PARALLEL_MEMBER_MIN_KEYS = 500_000


# Sparse builds of this many keys are shared by the workers.
_PARALLEL_SPARSE_MIN_KEYS = 50_000


def _sparse_build(keys: np.ndarray, kmin: int, pos: np.ndarray) -> bool:
    n_tasks = threads_for(len(keys), _PARALLEL_SPARSE_MIN_KEYS)
    if len(keys) < _PARALLEL_SPARSE_MIN_KEYS or n_tasks == 1:
        return lm.sparse_build(keys, kmin, pos)
    bounds = np.linspace(0, len(pos), n_tasks + 1).astype(np.int64)
    return all(
        fork(
            [
                lambda a=int(bounds[i]), b=int(bounds[i + 1]): lm.sparse_build(
                    keys, kmin, pos, a, b
                )
                for i in range(n_tasks)
            ]
        )
    )


# Hash tables of this many keys are built by several threads.
_PARALLEL_HASH_BUILD_MIN_KEYS = 100_000


# Keys from which a hash table takes one and a half slots a key, not two.
_LEAN_HASH_MIN_KEYS = 1 << 24


# The slot array is cut into regions of about this many slots (their keys
# and slots stay in a core's cache while it fills them), at least
# _HASH_REGIONS_PER_THREAD per thread.
_HASH_REGION_SLOTS = 1 << 15


_HASH_REGIONS_PER_THREAD = 4


_HASH_MAX_REGIONS = 1 << 14


def _run_tasks(tasks: list[Callable[..., Any]]) -> list[Any]:
    """Run zero-argument ``tasks`` side by side: on the scheduler's idle
    workers from inside a run, else on the join pool."""

    if len(tasks) < 2:
        return [task() for task in tasks]
    if on_worker():
        return fork(tasks)

    return list(join_pool().map(lambda task: task(), tasks))


def _hash_regions(n: int, n_threads: int) -> tuple[int, int]:
    """``(slots, regions)`` of a parallel hash build over ``n`` keys: a
    power of two at least twice ``n``, cut into a power of two of regions
    (at least _HASH_REGIONS_PER_THREAD a thread, about _HASH_REGION_SLOTS
    slots each). A table of many keys takes at least one and a half
    slots a key instead (_LEAN_HASH_MIN_KEYS): far beyond the caches
    either way, and TPC-H partsupp at SF-50 (40M keys) takes 1.1 GB
    rather than 2.1."""
    m = 8
    wanted = 2 * n if n < _LEAN_HASH_MIN_KEYS else n + n // 2
    while m < wanted:
        m <<= 1
    regions = 1
    while regions < _HASH_MAX_REGIONS and (
        regions < n_threads * _HASH_REGIONS_PER_THREAD
        or m // regions > _HASH_REGION_SLOTS
    ):
        regions <<= 1
    return m, min(regions, m)


def _rows_by_region(
    keys: np.ndarray, m: int, regions: int, n_threads: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(firsts, rows, listed)``: the rows of each key slot region listed
    together, region ``r`` at ``firsts[r]:firsts[r + 1]`` (each region in
    row order), with their keys' hashes."""
    from pandas._libs import lazy_join as lj

    n = len(keys)
    shift = (m // regions).bit_length() - 1
    mask = m - 1
    step = -(-n // n_threads)
    starts = list(range(0, n, step))
    counted = np.zeros((len(starts), regions), dtype=np.int64)
    _run_tasks(
        [
            lambda i=i, a=a: lj.region_counts(
                keys, a, min(n, a + step), mask, shift, counted[i]
            )
            for i, a in enumerate(starts)
        ]
    )
    firsts = np.zeros(regions + 1, dtype=np.int64)
    np.cumsum(counted.sum(axis=0), out=firsts[1:])
    # a region lists its rows chunk after chunk: in row order
    at = np.ascontiguousarray(firsts[None, :-1] + np.cumsum(counted, axis=0) - counted)
    rows = np.empty(n, dtype=np.int64)
    listed = np.empty(n, dtype=np.int64)
    _run_tasks(
        [
            lambda i=i, a=a: lj.region_scatter(
                keys, a, min(n, a + step), mask, shift, at[i], rows, listed
            )
            for i, a in enumerate(starts)
        ]
    )
    return firsts, rows, listed


def _region_spans(firsts: np.ndarray, share: int) -> list[tuple[int, int]]:
    """Runs of neighbouring regions holding about ``share`` rows each: one
    task's work."""
    regions = len(firsts) - 1
    cuts = [0]
    for r in range(1, regions):
        if firsts[r] - firsts[cuts[-1]] >= share:
            cuts.append(r)
    cuts.append(regions)
    return list(itertools.pairwise(cuts))


def _dense_limit(n: int) -> int:
    """The widest key span a lookup of ``n`` keys addresses directly: the
    usual cap, or more while its int32 positions still take less memory
    than the hash table would (16 bytes a slot, ``_hash_regions``).
    TPC-H orders at SF-50: 75M keys over a 300M span, 1.2 GB of positions
    against a 2.1 GB hash table (4.3 GB at two slots a key)."""
    from pandas.lazy.backends.numpy import join as nj

    limit = min(
        nj._DENSE_JOIN_MAX_SLOTS,
        max(_DENSE_MIN_SLOTS, nj._DENSE_JOIN_SLOTS_PER_ROW * n),
    )
    m, _ = _hash_regions(n, 1)
    return max(limit, min(2**31 - 1, 4 * m))


def lookup_bytes(n: int, span: int | None, member: bool = False) -> int:
    """The bytes a ``Lookup`` of ``n`` distinct keys over a range of ``span``
    values takes (None: not known, at least that of keys without gaps)."""
    if span is None:
        span = n
    if span <= _dense_limit(n):
        return span if member and _MEMBER_LOOKUPS else 4 * span
    slots, _ = _hash_regions(n, 1)
    return 16 * slots


def hash_build(
    keys: np.ndarray,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """``build_join_table_i8(keys)`` across threads: ``(slots, counts,
    offsets, group_rows)``, the last three None for keys that do not
    repeat (a slot then holds its key's row)."""
    from pandas._libs import lazy_join as lj

    n = len(keys)
    n_threads = threads_for(n, _PARALLEL_HASH_BUILD_MIN_KEYS)
    if n < _PARALLEL_HASH_BUILD_MIN_KEYS or n_threads < 2:
        slots, _, counts, offsets, group_rows = lj.build_join_table_i8(keys)
        if len(counts) == n:
            return slots, None, None, None
        return slots, counts, offsets, group_rows
    m, regions = _hash_regions(n, n_threads)
    width = m // regions
    firsts, rows, listed = _rows_by_region(keys, m, regions, n_threads)
    spans = _region_spans(firsts, -(-n // (n_threads * _HASH_REGIONS_PER_THREAD)))

    slots = np.empty(2 * m, dtype=np.int64)
    spill = np.empty(n, dtype=np.int64)
    placed = np.empty(regions, dtype=np.int64)
    repeats = np.empty(regions, dtype=np.int64)
    spilled = np.empty(regions, dtype=np.int64)
    _run_tasks(
        [
            lambda a=a, b=b: lj.region_insert(
                listed,
                rows,
                firsts,
                a,
                b,
                width,
                slots,
                spill,
                placed,
                repeats,
                spilled,
            )
            for a, b in spans
        ]
    )
    with_spill = np.flatnonzero(spilled).tolist()
    n_groups = int(placed.sum())
    for r in with_spill:
        a = int(firsts[r])
        n_groups += lj.spill_insert(listed, rows, spill, a, a + int(spilled[r]), slots)
    if n_groups == n:
        return slots, None, None, None
    # keys repeat: number the groups, then list each group's rows
    bases = np.cumsum(placed) - placed
    gid = np.empty(n, dtype=np.int64)
    counts = np.empty(n_groups, dtype=np.int64)
    _run_tasks(
        [
            lambda a=a, b=b: lj.region_group(
                listed, firsts, a, b, width, bases, slots, gid, counts
            )
            for a, b in spans
        ]
    )
    base = int(placed.sum())
    for r in with_spill:
        a = int(firsts[r])
        base = lj.spill_group(
            listed, spill, a, a + int(spilled[r]), base, slots, gid, counts
        )
    offsets = np.empty(n_groups + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    cursor = offsets[:-1].copy()
    group_rows = np.empty(n, dtype=np.int64)
    _run_tasks(
        [
            lambda a=a, b=b: lj.region_fill(
                rows, gid, int(firsts[a]), int(firsts[b]), cursor, group_rows
            )
            for a, b in spans
        ]
    )
    return slots, counts, offsets, group_rows


# A build side nothing reads a column of is a filter on its keys: its lookup
# is a byte per key slot (``Lookup(member=True)``), a quarter of a position
# array to write and to probe.
_MEMBER_LOOKUPS = True


class Lookup:
    """Key -> build row(s) of one built table."""

    def __init__(self, keys: np.ndarray, member: bool = False) -> None:
        # ``member``: the probes only ask whether a key is present (they
        # get no build rows back)
        from pandas.lazy.backends.numpy import join as nj

        self.n = n = len(keys)
        self.kind = "empty"
        self.unique = True
        self._scratch = None
        if n == 0:
            return
        if keys.dtype == np.int64 and keys.flags.c_contiguous:
            kmin, kmax = lm.minmax_i8(keys)
        else:
            kmin, kmax = min_max(keys)
        kmin = int(kmin)
        span = int(kmax) - kmin + 1
        limit = _dense_limit(n)
        if member and _MEMBER_LOOKUPS and span <= limit:
            # one call: a byte per slot is a millisecond for 6M slots and
            # 1.3M keys, less than handing slot ranges to the workers costs
            table = np.empty(span, dtype=np.uint8)
            if not lm.member_build_range(keys, kmin, 0, span, table):
                self.kind = "member"
                self.table = table
                self.kmin = kmin
                return
            # a repeated key fans out: the general lookups count matches
        if span <= limit and n < 2**31 - 1:
            scratch = nj.take_pos(span)
            pos = scratch[:span]
            if span >= _SPARSE_MIN_SPAN and span >= _SPARSE_MIN_SPAN_PER_ROW * n:
                # few keys for the span: skip clearing the array
                if _sparse_build(keys, kmin, pos):
                    self.kind = "sparse"
                    self._scratch = scratch
                    self.pos = pos
                    self.kmin = kmin
                    self.keys = keys
                    return
            elif _dense_build(keys, kmin, pos):
                self.kind = "dense"
                self._scratch = scratch
                self.pos = pos
                self.kmin = kmin
                return
            nj.give_pos(scratch)
        slots, counts, offsets, group_rows = hash_build(keys)
        self.slots = slots
        if counts is None:
            self.kind = "unique"
            return
        self.kind = "multi"
        self.unique = False
        self.counts = counts
        self.offsets = offsets
        self.group_rows = group_rows

    def probe_cost(self) -> int:
        """About how long a probe of a row takes, in tests of a number: longer for a
        table that does not fit in a core's caches."""
        if self.kind == "empty":
            return 1
        if self.kind == "member":
            size = self.table.nbytes
        elif self.kind in ("dense", "sparse"):
            size = self.pos.nbytes
        else:
            size = self.slots.nbytes
        return 2 if size <= 1 << 20 else 4 if size <= 1 << 25 else 8

    @classmethod
    def any_of(cls, keys: np.ndarray) -> Lookup:
        """A lookup that tells whether a key is among ``keys``, which may repeat."""
        if len(keys):
            kmin, kmax = map(int, lm.minmax_i8(keys))
            span = kmax - kmin + 1
            if span <= _DENSE_MIN_SLOTS:
                table = np.empty(span, dtype=np.uint8)
                lm.member_build_range(keys, kmin, 0, span, table)
                self = cls(keys[:0])
                self.n = len(keys)
                self.kind = "member"
                self.table = table
                self.kmin = kmin
                return self
        # (a key that repeats has one slot, like the others)
        self = cls(keys[:0])
        self.n = len(keys)
        if self.n:
            self.kind = "unique"
            self.slots = hash_build(keys)[0]
        return self

    @classmethod
    def member_of(cls, pieces: list[np.ndarray]) -> Lookup | None:
        """A membership lookup over the keys in ``pieces`` (contiguous
        int64 arrays), marked piece by piece so the keys are never put
        together; None when their span is too wide or a key repeats."""
        from pandas.lazy.backends.numpy import join as nj

        pieces = [p for p in pieces if len(p)]
        n = sum(len(p) for p in pieces)
        if not (n and _MEMBER_LOOKUPS):
            return None
        limit = min(
            nj._DENSE_JOIN_MAX_SLOTS,
            max(_DENSE_MIN_SLOTS, nj._DENSE_JOIN_SLOTS_PER_ROW * n),
        )
        threads = threads_for(n, _PARALLEL_MEMBER_MIN_KEYS)
        if n >= _PARALLEL_MEMBER_MIN_KEYS and threads > 1:
            # a long table is cleared and marked by slot range across the
            # workers (q21 at SF-10: 7.3M order keys over a 60M span took
            # 20 ms on one thread)
            kmin, kmax = lm.pieces_bounds(pieces)
            span = kmax - kmin + 1
            if span > limit:
                return None
            table = np.empty(span, dtype=np.uint8)
            bounds = np.linspace(0, span, threads + 1).astype(np.int64)
            dups = _run_tasks(
                [
                    lambda i=i: lm.member_pieces_range(
                        pieces, kmin, int(bounds[i]), int(bounds[i + 1]), table
                    )
                    for i in range(threads)
                ]
            )
            if any(dups):
                return None
        else:
            built = lm.member_table(pieces, limit)
            if built is None:
                return None
            table, kmin = built
        self = cls.__new__(cls)
        self.n = n
        self.kind = "member"
        self.unique = True
        self._scratch = None
        self.table = table
        self.kmin = kmin
        return self

    def probe(
        self,
        keys: np.ndarray,
        sel: np.ndarray | None,
        lo: Any,
        n: int,
        out_sel: np.ndarray,
        out_pos: np.ndarray,
        out_right: np.ndarray,
    ) -> int:
        kind = self.kind
        if kind == "member":
            return lm.probe_member(
                keys, sel, lo, n, self.table, self.kmin, out_sel, out_pos
            )
        if kind == "dense":
            return lm.probe_dense(
                keys, sel, lo, n, self.pos, self.kmin, out_sel, out_pos, out_right
            )
        if kind == "sparse":
            return lm.probe_sparse(
                keys,
                sel,
                lo,
                n,
                self.pos,
                self.kmin,
                self.keys,
                out_sel,
                out_pos,
                out_right,
            )
        if kind == "unique":
            return lm.probe_unique(
                keys, sel, lo, n, self.slots, out_sel, out_pos, out_right
            )
        if kind == "multi":
            assert self.offsets is not None and self.group_rows is not None
            return lm.probe_multi(
                keys,
                sel,
                lo,
                n,
                self.slots,
                self.counts,
                self.offsets,
                self.group_rows,
                out_sel,
                out_pos,
                out_right,
            )
        return 0

    def matches(self, keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The rows of ``keys`` (contiguous int64) that match, in order,
        and the build row of each match (a row's in the build's order)."""
        from pandas.lazy.backends.numpy.join import pairs_in_order

        if self.kind == "empty":
            none = np.empty(0, dtype=np.intp)
            return none, none

        def probe(lo: int, n: int, *out: np.ndarray) -> int:
            return self.probe(keys, None, lo, n, *out)

        per_row = 1.0 if self.unique else self.n / len(self.counts)
        return pairs_in_order(probe, len(keys), per_row, self.n)

    def release(self) -> None:
        if self._scratch is not None:
            give_pos(self._scratch)
            self._scratch = None
            del self.pos


class KeyLookup:
    """The one or two integer key columns of a table built once, for joins
    that probe it again and again in their rows' order
    (physical/join/side.py)."""

    def __init__(self, cols: list[np.ndarray], distinct: bool = False) -> None:
        # ``distinct``: the joins only ask whether a key is there
        from pandas import unique

        self.packing = None
        if len(cols) == 2:
            self.packing = key_packing(cols[0], cols[1])
            if self.packing is None:
                raise OverflowError("the two keys do not fit one int64")
        keys = self._one_key(cols)
        self.lookup = Lookup(unique(keys) if distinct else keys)
        # whether a probing row matches one row at most
        self.unique = self.lookup.unique
        # the rows, or distinct keys, that ``matches`` numbers
        self.n = self.lookup.n

    def _one_key(self, cols: list[np.ndarray]) -> np.ndarray:
        if self.packing is None:
            return as_i8(cols[0])
        return packed_keys(cols, self.packing)

    def matches(self, cols: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """``Lookup.matches`` of the probing table's key columns."""
        return self.lookup.matches(self._one_key(cols))

    def release(self) -> None:
        self.lookup.release()
