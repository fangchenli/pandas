"""The rows of a join chain put in the order that the joins as written give them."""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
    TypeAlias,
)

import numpy as np
import pyarrow as pa

from pandas._libs import lazy_morsel as lm

from pandas.lazy.backends.numpy.slices import (
    mixed_radix,
    row_numbers,
)
from pandas.lazy.engine.morsel.scheduler import worker_count
from pandas.lazy.engine.morsel.table_pipeline import (
    ROW_RANK,
    Keys,
    TablePipeline,
)
from pandas.lazy.threads import (
    elementwise_pool,
    threads_for,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pandas.lazy.backends.types import ArrayLike


# A join step as in ``plan_chain``, with keys that the kernels take
Link: TypeAlias = "tuple[int, Sequence[Keys], Sequence[Keys]]"


# Restoring the written order: a base found to hold each of its join keys
# once is left out of the rank (its row follows from an earlier base's).
# The check is made for bases up to UNIQUE_CHECK_ROWS rows, and for larger
# ones (up to _UNIQUE_CHECK_MAX_ROWS) only when the rank would not fit.
UNIQUE_CHECK_ROWS = 65_536


_UNIQUE_CHECK_MAX_ROWS = 2_000_000


_RANK_LIMIT = 2**62


def _keys_unique(keys: Sequence[Keys]) -> bool:
    from pandas import (
        Index,
        MultiIndex,
    )

    columns = []
    for key in keys:
        if isinstance(key, lm.StoredKeys):
            out = np.empty(len(key), dtype=np.int64)
            key.load(None, 0, len(out), out)
            columns.append(out)
        else:
            columns.append(key)
    if len(columns) == 1:
        return bool(Index(columns[0]).is_unique)
    return bool(MultiIndex.from_arrays(columns).is_unique)


def rank_plan(
    sizes: list[int], links: list[Link]
) -> tuple[list[int], list[int] | None]:
    """How to number the result's rows in the order the joins as written
    give them (eager's): ``(bases, radices)``. That order is the bases'
    row indices compared base by base, in the order the bases are joined:
    an inner join keeps its left side's order and gives each left row its
    matches in the right side's order. A base whose join keys are unique
    adds nothing (one match, fixed by the earlier base it joins to).
    ``radices`` is None when the mixed-radix number does not fit an int64:
    the rows are then ordered by comparing the index columns themselves."""
    unique: dict[int, bool] = {}

    def is_unique(i: int) -> bool:
        if i not in unique:
            unique[i] = _keys_unique(links[i - 1][2])
        return unique[i]

    def product(bases: list[int]) -> int:
        total = 1
        for b in bases:
            total *= sizes[b]
        return total

    bases = [0] + [
        i
        for i in range(1, len(sizes))
        if not (sizes[i] <= UNIQUE_CHECK_ROWS and is_unique(i))
    ]
    if product(bases) >= _RANK_LIMIT:
        for i in sorted(bases[1:], key=sizes.__getitem__):
            if sizes[i] > _UNIQUE_CHECK_MAX_ROWS:
                break
            if is_unique(i):
                bases.remove(i)
                if product(bases) < _RANK_LIMIT:
                    break
    if product(bases) >= _RANK_LIMIT:
        return bases, None
    return bases, [sizes[b] for b in bases]


# Sorting the ranks: below _RANK_SORT_PARALLEL_MIN_ROWS one sort; above,
# the ranks are split by value range into buckets of about
# _RANK_BUCKET_ROWS rows (at most _RANK_MAX_BUCKETS) and the buckets are
# sorted side by side.
_RANK_SORT_PARALLEL_MIN_ROWS = 32_768


_RANK_BUCKET_ROWS = 16_384


_RANK_MAX_BUCKETS = 1024


# With more columns to sort by than fit one number, up to this many buckets
# are made so that a bucket's band of ranks is narrow enough for one number
# to hold it and the remaining columns.
_RANK_MAX_NARROW_BUCKETS = 4096


def _stable_order(rank: np.ndarray) -> np.ndarray:
    """Stable argsort of ``rank``. Ranks seldom repeat, and NumPy's default
    sort is several times faster than its stable one where the CPU has a
    vector sort, so that one runs first and is kept when no rank repeats
    (then every sort gives the same order)."""
    order = np.argsort(rank)
    if lm.strictly_ascending_through(rank, order):
        return order
    return np.argsort(rank, kind="stable")


def _fuse(columns: list[np.ndarray], parallel: bool = True) -> np.ndarray | None:
    """One int64 per row that compares as ``columns`` do, left to right
    (each column counted from its smallest value); None when the number
    does not fit. Long columns are put together across threads
    (``parallel`` False from inside a pool task: it must not wait on the
    pool it runs on)."""
    lows = []
    radices = []
    total = 1
    for c in columns:
        lo, hi = lm.minmax_i8(c)
        lows.append(int(lo))
        radices.append(int(hi) - int(lo) + 1)
        total *= radices[-1]
    if total >= _RANK_LIMIT:
        return None
    n = len(columns[0])
    rank = np.empty(n, dtype=np.int64)

    def fill(a: int, b: int) -> None:
        out = rank[a:b]
        np.subtract(columns[0][a:b], lows[0], out=out)
        for c, lo, radix in zip(columns[1:], lows[1:], radices[1:], strict=True):
            if radix != 1:
                out *= radix
                out += c[a:b]
                out -= lo

    n_threads = threads_for(n, _RANK_SORT_PARALLEL_MIN_ROWS)
    if not parallel or n < _RANK_SORT_PARALLEL_MIN_ROWS or n_threads < 2:
        fill(0, n)
    else:
        step = -(-n // n_threads)
        list(
            elementwise_pool().map(
                lambda a: fill(a, min(n, a + step)), range(0, n, step)
            )
        )
    return rank


def _order_within(
    rank: np.ndarray, pos: np.ndarray | None, rest: list[np.ndarray]
) -> np.ndarray:
    """Stable argsort of the rows ``pos`` by (``rank``, then the columns
    ``rest`` at ``pos``)."""
    if not rest:
        return _stable_order(rank)
    keys = [rank] + [c if pos is None else c.take(pos) for c in rest]
    fused = _fuse(keys, parallel=False)
    if fused is not None:
        return _stable_order(fused)
    return np.lexsort(keys[::-1])


def _rank_order(
    rank: np.ndarray, rest: list[Any] | tuple[Any, ...] = (), band: int | None = None
) -> np.ndarray:
    """Stable argsort by the int64 ``rank`` (then by the int64 columns
    ``rest``, left to right), across threads when long. ``band``: how many
    rank values a bucket may span for one number to hold it and ``rest``."""

    rest = list(rest)
    n = len(rank)
    n_threads = threads_for(n, _RANK_SORT_PARALLEL_MIN_ROWS)
    if n < max(2, _RANK_SORT_PARALLEL_MIN_ROWS) or (n_threads < 2 and not rest):
        if n < 2:
            return np.arange(n, dtype=np.int64)
        return _order_within(rank, None, rest)
    lo, hi = lm.minmax_i8(rank)
    span = hi - lo
    want = min(_RANK_MAX_BUCKETS, max(n_threads, n // _RANK_BUCKET_ROWS))
    shift = max(0, span.bit_length() - (want - 1).bit_length())
    if band is not None and band >> shift == 0:
        narrow = max(0, band.bit_length() - 1)
        if (span >> narrow) < _RANK_MAX_NARROW_BUCKETS:
            shift = narrow
    n_buckets = (span >> shift) + 1
    pool = elementwise_pool()
    step = -(-n // n_threads)
    starts = list(range(0, n, step))
    counts = np.zeros((len(starts), n_buckets), dtype=np.int64)

    def count(i: int) -> None:
        a = starts[i]
        lm.rank_bucket_counts(rank, a, min(n, a + step), lo, shift, counts[i])

    list(pool.map(count, range(len(starts))))
    sizes = counts.sum(axis=0)
    firsts = np.cumsum(sizes) - sizes
    # a bucket holds its rows chunk after chunk: equal ranks stay in order
    at = np.ascontiguousarray(firsts[None, :] + np.cumsum(counts, axis=0) - counts)
    by_rank = np.empty(n, dtype=np.int64)
    by_pos = np.empty(n, dtype=np.int64)

    def scatter(i: int) -> None:
        a = starts[i]
        lm.rank_bucket_scatter(
            rank, a, min(n, a + step), lo, shift, at[i], by_rank, by_pos
        )

    list(pool.map(scatter, range(len(starts))))
    order = np.empty(n, dtype=np.int64)

    lows = np.empty(len(rest), dtype=np.int64)
    radices = np.empty(len(rest), dtype=np.int64)
    in_one = bool(rest)
    if rest:
        band = 1 << shift
        for i, c in enumerate(rest):
            c_lo, c_hi = lm.minmax_i8(c)
            band *= int(c_hi) - int(c_lo) + 1
            if band >= _RANK_LIMIT:
                in_one = False
                break
            lows[i] = c_lo
            radices[i] = int(c_hi) - int(c_lo) + 1
    firsts = np.ascontiguousarray(firsts, dtype=np.int64)
    sizes = np.ascontiguousarray(sizes, dtype=np.int64)

    def sort(first: int, last: int) -> None:
        if in_one:
            # one number per row holds its place in the bucket's band and
            # the remaining columns: a whole task in one call
            lm.rank_sort_buckets(
                by_rank, by_pos, firsts, sizes, first, last, rest, lows, radices, order
            )
            return
        for b in range(first, last):
            a = int(firsts[b])
            e = a + int(sizes[b])
            if e - a < 2:
                order[a:e] = by_pos[a:e]
                continue
            pos = by_pos[a:e]
            np.take(pos, _order_within(by_rank[a:e], pos, rest), out=order[a:e])

    # a task: neighbouring buckets of about _RANK_BUCKET_ROWS rows together
    tasks = []
    first = rows = 0
    for b in range(n_buckets):
        rows += int(sizes[b])
        if rows >= _RANK_BUCKET_ROWS or b == n_buckets - 1:
            tasks.append((rows, first, b + 1))
            first = b + 1
            rows = 0
    # longest first: a short one never waits behind them at the end
    tasks.sort(key=lambda t: -t[0])
    list(pool.map(lambda t: sort(t[1], t[2]), tasks))
    return order


def _columns_order(columns: list[np.ndarray]) -> np.ndarray:
    """Stable argsort of rows by int64 ``columns`` compared left to right,
    for columns whose joint number does not fit an int64: the leading
    columns that do fit make the rank the rows are split by, and each
    bucket (a narrow band of that rank) is sorted by the rest."""
    spans = []
    for c in columns:
        lo, hi = lm.minmax_i8(c)
        spans.append(int(hi) - int(lo) + 1)
    total = 1
    lead = 0
    for span in spans:
        total *= span
        if total >= _RANK_LIMIT:
            break
        lead += 1
    lead = max(lead, 1)
    rank: Any = _fuse(columns[:lead]) if lead > 1 else columns[0]
    rest_total = 1
    for span in spans[lead:]:
        rest_total *= span
    band = _RANK_LIMIT // rest_total
    return _rank_order(rank, columns[lead:], band if band > 1 else None)


def restore_order(
    top: TablePipeline, bases: list[int], radices: list[int] | None, reduced: bool
) -> None:
    """Put ``top``'s result (row indices and projected columns) in the
    order of the joins as written."""
    if reduced:
        assert top.projected is not None
        rank = top.projected.pop(ROW_RANK)
        n = len(rank)
    else:
        n = top.n_out
        columns = []
        for b in bases:
            idx = top.indices[b]
            if idx is None:
                idx = row_numbers(n)
            columns.append(np.ascontiguousarray(idx, dtype=np.int64))
        if radices is None:
            rank = None
        else:
            rank, _ = mixed_radix(list(zip(columns, radices, strict=True)), n)
    if n < 2:
        return
    if rank is None:
        order = _columns_order(columns)
        if lm.is_ascending_i8(order):
            return
    else:
        if lm.is_ascending_i8(rank):
            return
        order = _rank_order(rank)
    jobs: list[tuple[dict[Any, Any], int | str, ArrayLike]] = []
    for b, idx in top.indices.items():
        if idx is None:
            top.indices[b] = order
        else:
            jobs.append((top.indices, b, idx))
    if top.projected is not None:
        for name, arr in top.projected.items():
            jobs.append((top.projected, name, arr))
    taken: list[Any] = []

    def take(job: tuple[dict[int | str, np.ndarray], int | str, np.ndarray]) -> None:
        into, key, arr = job
        if isinstance(arr, np.ndarray):
            into[key] = arr.take(order)
        else:
            if not taken:
                taken.append(pa.array(order))
            into[key] = arr.take(taken[0])

    if n < _RANK_SORT_PARALLEL_MIN_ROWS or len(jobs) < 2 or worker_count() < 2:
        for job in jobs:
            take(job)
    else:
        if any(not isinstance(job[2], np.ndarray) for job in jobs):
            taken.append(pa.array(order))
        list(elementwise_pool().map(take, jobs))
