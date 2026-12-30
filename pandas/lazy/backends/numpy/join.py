"""
Which rows of two integer key columns match, on all threads: position arrays
for dense keys, hash tables (``pandas._libs.lazy_join``) for others, always in
the row order of ``pd.merge``.
"""

from __future__ import annotations

import threading
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from pandas.lazy import engine_entry
from pandas.lazy.backends import (
    register_kernel,
)
from pandas.lazy.backends.numpy.objects import factorized
from pandas.lazy.backends.numpy.slices import min_max
from pandas.lazy.threads import (
    LazyPool,
    in_parts,
    shared_pool,
    thread_count,
    threads_for,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Sequence,
    )

    from pandas._typing import AnyArrayLike


# Probe rows below this run single-threaded (thread-pool overhead dominates).
PARALLEL_JOIN_MIN_ROWS = 500_000
# Fewer rows are gone through sooner than threads start
_SLICED_MIN_ROWS = 100_000


# Direct-address joins: a build side with unique keys whose range is at most
# this many slots per build row (or under the floor) is joined through a
# position array instead of a hash table. TPC-H primary keys are dense, so
# every PK-FK join qualifies.
_DENSE_JOIN_SLOTS_PER_ROW = 32
_DENSE_JOIN_MIN_SLOTS = 1 << 22
_DENSE_JOIN_MAX_SLOTS = 1 << 28


def join_pool() -> LazyPool:
    """One persistent pool for the join kernels' chunk tasks (all leaf
    tasks: nothing waits on this pool from inside it). A pool per call
    cost ~1 ms of thread start-up for each build and probe."""
    return shared_pool("lazy-join", takes_turns=True)


# Position arrays are scratch: built, probed and dropped inside one join.
# A fresh array is page-faulted in on every join (24 MB for TPC-H order
# keys at SF-1: ~5 ms of kernel time; 240 MB at SF-10: 58K faults and
# 0.2-0.5 s of kernel time over the threads), so a few are kept for the
# next join, up to _POS_SCRATCH_MAX_BYTES together.
_POS_SCRATCH: list[Any] = []
_POS_SCRATCH_LOCK = threading.Lock()
_POS_SCRATCH_MAX_SLOTS = 1 << 26  # 256 MB of int32 each
_POS_SCRATCH_MAX_BYTES = 1 << 29


# A position array this short is cheap to allocate and stays out of the pool
# (it would otherwise take a long buffer a later, longer build needs).
_POS_SCRATCH_MIN_SLOTS = 1 << 18
_POS_SCRATCH_KEEP = 4


def take_pos(span: int) -> np.ndarray:
    if span >= _POS_SCRATCH_MIN_SLOTS:
        with _POS_SCRATCH_LOCK:
            fits = [i for i, buf in enumerate(_POS_SCRATCH) if len(buf) >= span]
            if fits:
                # the shortest that fits: a query's joins build several
                # tables at once
                best = min(fits, key=lambda i: len(_POS_SCRATCH[i]))
                return _POS_SCRATCH.pop(best)
    return np.empty(span, dtype=np.int32)


def give_pos(buf: np.ndarray) -> None:
    if len(buf) > _POS_SCRATCH_MAX_SLOTS or len(buf) < _POS_SCRATCH_MIN_SLOTS:
        return
    with _POS_SCRATCH_LOCK:
        _POS_SCRATCH.append(buf)
        # the shortest go first: over the count, then over the bytes
        _POS_SCRATCH.sort(key=len, reverse=True)
        del _POS_SCRATCH[_POS_SCRATCH_KEEP:]
        while len(_POS_SCRATCH) > 1 and (
            sum(b.nbytes for b in _POS_SCRATCH) > _POS_SCRATCH_MAX_BYTES
        ):
            _POS_SCRATCH.pop()


def _dense_build(keys: np.ndarray, kmin: int, pos: np.ndarray) -> bool:
    """Fill ``pos[key - kmin] = row`` (-1 = absent) for a build side whose
    keys all lie in ``[kmin, kmin + len(pos))``; False on a repeated key.
    Large builds are split by slot range across threads (each thread fills
    and scatters only its own slots; a serial build of 1.3M keys into a
    6M-slot array is ~5 ms)."""

    from pandas._libs.lazy_join import dense_build_range_i8

    repeated = in_parts(
        len(pos),
        lambda lo, hi: dense_build_range_i8(keys, kmin, lo, hi, pos),
        1 if len(keys) >= PARALLEL_JOIN_MIN_ROWS else len(pos) + 1,
        join_pool,
    )
    return not any(repeated)


def dense_unique_join(
    left_keys: np.ndarray, right_keys: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """Inner join through a key -> row position array, or ``None``.

    Applies when the build (right) keys are unique and span a small range.
    Build is one fused scatter with duplicate detection and the probe one
    fused bounds-check-and-load pass per chunk (``pandas._libs.lazy_join``
    dense kernels, ``nogil``), run on threads, so output stays
    left-row-major exactly like the hash kernel.
    """
    n_right = len(right_keys)
    if not n_right:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    kmin, kmax = min_max(right_keys)
    span = kmax - kmin + 1
    limit = min(
        _DENSE_JOIN_MAX_SLOTS,
        max(_DENSE_JOIN_MIN_SLOTS, _DENSE_JOIN_SLOTS_PER_ROW * n_right),
    )
    if span > limit or n_right >= 2**31 - 1:
        return None
    scratch = take_pos(span)
    try:
        pos = scratch[:span]
        if not _dense_build(
            np.ascontiguousarray(right_keys, dtype=np.int64), kmin, pos
        ):
            return None  # duplicate build keys: CSR hash table handles fan-out
        return _dense_probe(left_keys, pos, kmin)
    finally:
        give_pos(scratch)


def _dense_probe(
    left_keys: np.ndarray, pos: np.ndarray, kmin: int
) -> tuple[np.ndarray, np.ndarray]:
    """Probe ``left_keys`` against a built position array (see
    ``dense_unique_join``)."""
    from pandas._libs.lazy_join import dense_probe_chunk

    left_keys = np.ascontiguousarray(left_keys, dtype=np.int64)

    def probe(lo: Any, hi: Any) -> tuple[np.ndarray, np.ndarray]:
        out_l = np.empty(hi - lo, dtype=np.int64)
        out_r = np.empty(hi - lo, dtype=np.int64)
        n = dense_probe_chunk(left_keys, lo, hi, pos, kmin, out_l, out_r)
        return out_l[:n], out_r[:n]

    n_left = len(left_keys)
    n_threads = threads_for(n_left, PARALLEL_JOIN_MIN_ROWS)
    if n_threads == 1:
        return probe(0, n_left)

    bounds = np.linspace(0, n_left, n_threads + 1).astype(np.int64)
    spans = [
        (int(bounds[i]), int(bounds[i + 1]))
        for i in range(n_threads)
        if bounds[i] < bounds[i + 1]
    ]
    ex = join_pool()
    parts = list(ex.map(lambda s: probe(*s), spans))
    return _parallel_concat_pairs(parts, ex)


def _parallel_concat_pairs(
    parts: list[tuple[np.ndarray, np.ndarray]], ex: LazyPool
) -> tuple[np.ndarray, np.ndarray]:
    """``(concat(lefts), concat(rights))`` of per-chunk ``(left, right)``
    index pairs, each chunk copied into its slice on ``ex``'s threads (a
    serial concatenate of two multi-million-row outputs costs 3-5 ms)."""
    sizes = [len(p[0]) for p in parts]
    offs = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    out_l = np.empty(int(offs[-1]), dtype=np.int64)
    out_r = np.empty(int(offs[-1]), dtype=np.int64)

    def copy(i: int) -> None:
        lo, hi = int(offs[i]), int(offs[i + 1])
        out_l[lo:hi] = parts[i][0]
        out_r[lo:hi] = parts[i][1]

    list(ex.map(copy, range(len(parts))))
    return out_l, out_r


# A probe side this many times the build side is first screened against a
# byte table over the build keys' range, and only the hits are probed: a
# hash probe that misses costs ~25 ns, a table lookup under 1 (q12: 1.5M
# orders against the 31K lineitem rows a filter kept, 15 ms -> 3).
_PRESCREEN_RATIO = 8
_PRESCREEN_MIN_ROWS = 200_000
_PRESCREEN_MAX_SPAN = 1 << 27
_PRESCREEN_MAX_HIT = 0.25


@register_kernel("semi_join", "numpy")
def numpy_semi_join(left: list[np.ndarray], right: list[np.ndarray]) -> np.ndarray:
    """Which rows of the key columns ``left`` are among those of ``right``.
    Missing keys match each other, as in ``pd.merge``."""
    if len(left) == 1:
        return _members(left[0], right[0])
    n_left = len(left[0])
    codes = _row_codes(
        [np.concatenate([a, b]) for a, b in zip(left, right, strict=True)]
    )
    return _members(codes[:n_left], codes[n_left:])


def _row_codes(columns: list[np.ndarray]) -> np.ndarray:
    """One int64 per row, equal where the rows are."""
    codes = np.zeros(len(columns[0]), dtype=np.int64)
    size = 1  # codes are below it
    for column in columns:
        found, uniques = factorized(column)
        n_values = len(uniques) + 1  # (0 for a missing key)
        if size * n_values >= 1 << 63:
            codes, uniques = factorized(codes)
            size = len(uniques)
        codes = codes * n_values + (found + 1)
        size *= n_values
    return codes


def _members(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Which values of ``left`` are among those of ``right``."""
    from pandas._libs import hashtable as htable

    if not len(left) or not len(right):
        return np.zeros(len(left), dtype=np.bool_)
    if left.dtype != right.dtype and all(a.dtype.kind in "iufb" for a in (left, right)):
        # as a merge compares them: an int64 key that an outer join gave
        # missing values is float64
        common = np.result_type(left, right)
        left, right = left.astype(common), right.astype(common)
    elif left.dtype.kind in "mM" and left.dtype.kind == right.dtype.kind:
        # (as integers, for the table, and since NaT is not equal to NaT)
        common = np.result_type(left, right)
        left = left.astype(common, copy=False).view("i8")
        right = right.astype(common, copy=False).view("i8")
    try:
        return htable.ismember(np.ascontiguousarray(left), np.ascontiguousarray(right))
    except TypeError:
        return np.isin(left, right)  # a type without a table


def members_in_pandas(
    left: Sequence[AnyArrayLike], right: Sequence[AnyArrayLike]
) -> np.ndarray:
    """Which rows of the key columns ``left`` are among those of ``right``,
    by eager pandas. Missing keys match each other, as in ``pd.merge``."""
    import pandas as pd

    def with_one_zero(key: AnyArrayLike) -> pd.Series:
        # (Arrow's lookups tell -0.0 from 0.0; the sum of the two is 0.0)
        column = pd.Series(key, copy=False)
        in_arrow = isinstance(column.dtype, pd.ArrowDtype) and column.dtype.kind == "f"
        return column + 0.0 if in_arrow else column

    def alike(one: pd.Series, other: pd.Series) -> pd.Series:
        # (``pd.merge`` compares NumPy whole numbers with floats as floats, and so
        # do the join kernels; ``isin`` would compare those past 2**53 exactly)
        both = isinstance(one.dtype, np.dtype) and isinstance(other.dtype, np.dtype)
        if both and one.dtype.kind in "iu" and other.dtype.kind == "f":
            return one.astype(np.float64)
        return one

    of_left, of_right = [*map(with_one_zero, left)], [*map(with_one_zero, right)]
    of_left, of_right = (
        [*map(alike, of_left, of_right)],
        [*map(alike, of_right, of_left)],
    )
    if len(left) > 1:
        rows = pd.MultiIndex.from_arrays(of_left)
        return rows.isin(pd.MultiIndex.from_arrays(of_right))
    asked, present = of_left[0], of_right[0]
    member = np.array(asked.isin(present), dtype=bool)
    # (``isin`` of a nullable integer finds no missing value)
    if present.isna().any():
        member |= np.asarray(asked.isna(), dtype=bool)
    return member


class KeyMembers:
    """The integer keys of a table as a byte per value between the least
    and the greatest: whether a key is there is one read. The keys can be
    marked piece by piece (``mark``), and probed as often as wanted."""

    def __init__(self, low: int, span: int) -> None:
        self.low = low
        # whether a missing key was among them (noted by who marks them)
        self.missing = False
        self.table = np.zeros(span, dtype=np.uint8)

    @classmethod
    def of(cls, present: np.ndarray, max_span: int) -> KeyMembers | None:
        """Those of ``present`` (NumPy integers, at least one); None when
        they are more than ``max_span`` apart."""
        low, high = min_max(present)
        if high - low + 1 > max_span or high > np.iinfo(np.int64).max:
            # (uint64 keys past the int64 range: the kernel reads int64)
            return None
        members = cls(low, high - low + 1)
        members.table[present - low] = 1
        return members

    def mark(self, keys: np.ndarray) -> None:
        """Add ``keys``, all of them inside the range."""
        from pandas._libs.lazy_morsel import member_build_range

        keys = np.ascontiguousarray(keys, dtype=np.int64)
        # (threads that meet in a slot both write a 1)
        by_slices(
            len(keys),
            lambda lo, hi: member_build_range(
                keys[lo:hi], self.low, 0, len(self.table), self.table, False
            ),
        )

    def keys(self) -> np.ndarray:
        """Each key there once, in order."""
        return np.flatnonzero(self.table) + self.low

    @property
    def outside(self) -> int:
        """A value that is not in the range."""
        if self.low > np.iinfo(np.int64).min:
            return self.low - 1
        return self.low + len(self.table)

    def few_among(self, keys: np.ndarray, share: float) -> bool:
        """Whether at most ``share`` of a sample of ``keys`` are there."""
        sample = keys[:: max(len(keys) // 4096, 1)].astype(np.int64) - self.low
        inside = sample[(sample >= 0) & (sample < len(self.table))]
        return bool(np.count_nonzero(self.table[inside]) <= share * len(sample))

    def mask(self, keys: np.ndarray) -> np.ndarray:
        """Bool mask of the ``keys`` rows whose value is there."""
        from pandas._libs.lazy_join import dense_member_chunk

        keys = np.ascontiguousarray(keys, dtype=np.int64)
        out = np.empty(len(keys), dtype=np.uint8)
        by_slices(
            len(keys),
            lambda lo, hi: dense_member_chunk(keys, lo, hi, self.low, self.table, out),
        )
        return out.view(bool)


def by_slices(n: int, run: Callable[[int, int], object]) -> None:
    """``run(lo, hi)`` over ``n`` rows, a slice for each thread if they are many."""
    in_parts(n, run, _SLICED_MIN_ROWS, join_pool)


def key_member_mask(
    keys: np.ndarray,
    present: np.ndarray,
    max_span: int,
    max_hit: float | None = None,
) -> np.ndarray | None:
    """Bool mask of the ``keys`` rows whose value occurs in ``present``
    (both NumPy integers), through a byte table over ``present``'s range.
    None when that range is wider than ``max_span``, or a sample of
    ``keys`` hits more often than ``max_hit``."""

    if not len(present):
        return np.zeros(len(keys), dtype=bool)
    members = KeyMembers.of(present, max_span)
    if members is None:
        return None
    if (
        max_hit is not None
        and len(keys) > 65_536
        and not members.few_among(keys, max_hit)
    ):
        return None
    return members.mask(keys)


_SORTED_PROBE_MIN_ROWS = 20_000
_INCREASING_MIN_ROWS = 2_000_000


def strictly_increasing(keys: np.ndarray) -> bool:
    """Whether each of the integers ``keys`` exceeds the one before it."""
    from pandas._libs.lazy_groupby import strictly_increasing as increasing

    n = len(keys)
    if keys.dtype != np.int64 or not keys.flags.c_contiguous:
        return bool((keys[1:] > keys[:-1]).all())
    # (each part reads the first row of the next one too)
    parts = in_parts(
        n,
        lambda lo, hi: bool(increasing(keys, lo, min(hi + 1, n))),
        _INCREASING_MIN_ROWS,
        join_pool,
    )
    return all(parts)


def _sorted_unique_join(
    left_keys: np.ndarray, right_keys: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """Inner join indexers when the (much larger) left keys are strictly
    increasing, as a primary key usually is: each right key is looked up by
    binary search, so the left side is read once (the order check) and no
    table over it is built. None when the left keys are not in that order.

    TPC-H q12 at SF-10 (15M orders, 311K kept lineitems): the byte table
    over the order keys' range and the probe of its hits took 44 ms on one
    core."""
    if not (
        left_keys.dtype == np.int64
        and right_keys.dtype == np.int64
        and left_keys.flags.c_contiguous
        and strictly_increasing(left_keys)
    ):
        return None
    n_left, n_right = len(left_keys), len(right_keys)
    step = n_right

    def search(lo: int) -> np.ndarray:
        return left_keys.searchsorted(right_keys[lo : lo + step])

    n_threads = threads_for(n_right, _SORTED_PROBE_MIN_ROWS)
    if n_threads > 1:
        step = -(-n_right // n_threads)
        pos = np.concatenate(list(join_pool().map(search, range(0, n_right, step))))
    else:
        pos = search(0)
    np.minimum(pos, n_left - 1, out=pos)
    hit = left_keys[pos] == right_keys
    if hit.all():
        right_idx = np.arange(n_right, dtype=np.int64)
    else:
        right_idx = np.flatnonzero(hit)
        pos = pos[right_idx]
    if len(pos) > 1 and not bool((pos[1:] >= pos[:-1]).all()):
        # left-row-major, a left row's matches in right order
        order = np.argsort(pos, kind="stable")
        pos = pos[order]
        right_idx = right_idx[order]
    return pos, right_idx


def inner_join_indexers_i8(
    left_keys: np.ndarray,
    right_keys: np.ndarray,
    info: dict[Any, Any] | None = None,
    _prescreen: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """``(left_idx, right_idx)`` for an inner join on int64 keys.

    ``info``, when given, gets ``right_unique=True`` if the right keys were
    found unique (each left row then appears at most once in the output).

    Exactly ``pd.merge``'s inner row order: the Cython kernel builds a
    CSR-grouped hash table on the RIGHT side and probes the LEFT in row
    order, so the output is left-row-major with right matches in right
    order by construction (no reordering pass).

    The probe (count + fill) is embarrassingly parallel: ``nogil`` chunk
    kernels driven by a thread pool above ``PARALLEL_JOIN_MIN_ROWS`` probe
    rows — the same no-OpenMP pattern as the radix sort driver in core.py.
    """
    from pandas._libs.lazy_join import build_join_table_i8

    n_left = len(left_keys)
    if n_left == 0 or len(right_keys) == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty

    dense = dense_unique_join(left_keys, right_keys)
    if dense is not None:
        if info is not None:
            info["right_unique"] = True
        return dense

    if (
        _prescreen
        and n_left >= _PRESCREEN_MIN_ROWS
        and n_left >= _PRESCREEN_RATIO * len(right_keys)
        and left_keys.dtype.kind in "iu"
        and right_keys.dtype.kind in "iu"
    ):
        found = _sorted_unique_join(left_keys, right_keys)
        if found is not None:
            return found
        member = key_member_mask(
            left_keys,
            right_keys,
            min(_PRESCREEN_MAX_SPAN, 8 * n_left),
            _PRESCREEN_MAX_HIT,
        )
        if member is not None:
            # probe the hits only; they stay in left row order
            hits = np.flatnonzero(member)
            if not len(hits):
                empty = np.empty(0, dtype=np.int64)
                return empty, empty
            # (every one of these rows has a match: no second screen)
            sub_left, right_idx = inner_join_indexers_i8(
                np.ascontiguousarray(left_keys[hits]),
                right_keys,
                info=info,
                _prescreen=False,
            )
            return hits[sub_left], right_idx

    if (
        len(right_keys) >= _SHARED_BUILD_MIN_KEYS
        and thread_count() >= 2
        and left_keys.dtype == np.int64
        and right_keys.dtype == np.int64
        and left_keys.flags.c_contiguous
        and right_keys.flags.c_contiguous
    ):
        return _shared_build_join(left_keys, right_keys, info)

    slot_key, slot_gid, counts, offsets, group_rows = build_join_table_i8(right_keys)

    if len(counts) == len(right_keys):
        # unique build keys (a primary key): one probe pass, no count pass
        if info is not None:
            info["right_unique"] = True
        return _probe_unique_table(left_keys, slot_key)
    return _probe_table(left_keys, (slot_key, slot_gid, counts, offsets, group_rows))


def _probe_spans(n_left: int, n_right: int = 0) -> list[tuple[int, int]]:
    """The probe rows as one span per thread, or one span when the probe
    is too short to split: sooner for a table of so many rows (``n_right``) that a
    probe waits for memory."""
    least = PARALLEL_JOIN_MIN_ROWS
    if n_right >= _FAR_ROWS:
        least = min(least, _FAR_PROBES_MIN_ROWS)
    n_threads = threads_for(n_left, least)
    if n_threads == 1:
        return [(0, n_left)]
    bounds = np.linspace(0, n_left, n_threads + 1).astype(np.int64)
    return [
        (int(bounds[i]), int(bounds[i + 1]))
        for i in range(n_threads)
        if bounds[i] < bounds[i + 1]
    ]


# A table of so many rows is not in a core's own cache, and the probes for which several
# threads look there (TPC-DS q8 at scale 10: 250,000 rows in 14 ms on one thread)
_FAR_ROWS = 100_000
_FAR_PROBES_MIN_ROWS = 50_000


# The most matches a row that buffers are cut for before a probe: a table of
# few keys has many rows for each, which the probing rows may not hit at all
# (then only the count is needed first).
_MOST_ASSUMED = 16.0


def pairs_in_order(
    probe: Callable[..., int], n_left: int, matches_per_row: float, n_right: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """The matches of ``n_left`` rows as (left rows, right rows), left rows
    in order. ``probe(lo, n, out_left, out_place, out_right)`` writes those
    of rows ``lo:lo + n`` and returns how many, or minus how many where the
    buffers are too short; they are first cut for ``matches_per_row``. ``n_right`` rows
    are in the table."""

    def matches(lo: int, hi: int) -> tuple[np.ndarray, np.ndarray]:
        cap = int((hi - lo) * min(matches_per_row, _MOST_ASSUMED)) + 16
        while True:
            out_l = np.empty(cap, dtype=np.intp)
            out_r = np.empty(cap, dtype=np.intp)
            # (the row's place within the span is not needed: the kernels
            # write the right row after it, over it)
            m = probe(lo, hi - lo, out_l, out_r, out_r)
            if m >= 0:
                return out_l[:m], out_r[:m]
            cap = -m

    spans = _probe_spans(n_left, n_right)
    if len(spans) == 1:
        return matches(*spans[0])
    ex = join_pool()
    return _parallel_concat_pairs(list(ex.map(lambda sp: matches(*sp), spans)), ex)


def _probe_unique_table(
    left_keys: np.ndarray, slot_key: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Probe a table of unique build keys: each probe row matches at most
    once, so every span fills its own outputs in one pass."""
    from pandas._libs.lazy_join import probe_unique_chunk

    lk = np.ascontiguousarray(left_keys, dtype=np.int64)

    def probe_unique(lo: int, hi: int) -> tuple[np.ndarray, np.ndarray]:
        out_l = np.empty(hi - lo, dtype=np.int64)
        out_r = np.empty(hi - lo, dtype=np.int64)
        n = probe_unique_chunk(lk, lo, hi, slot_key, out_l, out_r)
        return out_l[:n], out_r[:n]

    spans = _probe_spans(len(left_keys), len(slot_key))
    if len(spans) == 1 and spans[0] == (0, len(left_keys)):
        return probe_unique(0, len(left_keys))
    ex = join_pool()
    parts = list(ex.map(lambda sp: probe_unique(*sp), spans))
    return _parallel_concat_pairs(parts, ex)


def _probe_table(
    left_keys: np.ndarray, table: tuple[np.ndarray, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """Probe ``build_join_table_i8``'s table in two passes: count the
    matches of each span, then fill the outputs at the spans' offsets."""
    from pandas._libs.lazy_join import (
        probe_count_chunk,
        probe_fill_chunk,
    )

    slot_key, slot_gid, counts, offsets, group_rows = table
    spans = _probe_spans(len(left_keys))

    def count(span: tuple[int, int]) -> int:
        return probe_count_chunk(
            left_keys, span[0], span[1], slot_key, slot_gid, counts
        )

    serial = len(spans) == 1
    chunk_counts = [count(spans[0])] if serial else list(join_pool().map(count, spans))
    starts = np.concatenate(([0], np.cumsum(chunk_counts)))
    out_left = np.empty(int(starts[-1]), dtype=np.int64)
    out_right = np.empty(int(starts[-1]), dtype=np.int64)

    def fill(job: tuple[tuple[int, int], int]) -> None:
        (lo, hi), start = job
        probe_fill_chunk(
            left_keys,
            lo,
            hi,
            slot_key,
            slot_gid,
            counts,
            offsets,
            group_rows,
            out_left,
            out_right,
            start,
        )

    jobs = list(zip(spans, (int(s) for s in starts[:-1]), strict=True))
    if serial:
        fill(jobs[0])
    else:
        list(join_pool().map(fill, jobs))
    return out_left, out_right


# A build side of this many keys is hashed across the threads (the morsel
# joins' table: q4 at SF-10 builds 570K filtered orders, 8.5 ms on one core).
_SHARED_BUILD_MIN_KEYS = 100_000


def _shared_build_join(
    left_keys: np.ndarray,
    right_keys: np.ndarray,
    info: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """``inner_join_indexers_i8`` past its shortcuts, on the hash table the
    morsel joins build across threads. Same output: left rows in order,
    a left row's matches in right order."""
    from pandas._libs import lazy_morsel as lm

    n_left = len(left_keys)
    slots, counts, offsets, group_rows = engine_entry.hash_build(right_keys)
    unique = counts is None

    def probe(lo: int, n: int, *out: np.ndarray) -> int:
        if unique:
            return lm.probe_unique(left_keys, None, lo, n, slots, *out)
        return lm.probe_multi(
            left_keys, None, lo, n, slots, counts, offsets, group_rows, *out
        )

    if unique and info is not None:
        info["right_unique"] = True
    per_row = 1.0 if unique else len(right_keys) / len(counts)
    return pairs_in_order(probe, n_left, per_row, len(right_keys))
