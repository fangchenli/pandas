"""Orders, ranks and the first rows of a column held in NumPy."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from pandas.lazy.backends import register_kernel
from pandas.lazy.backends.numpy.objects import factorized
from pandas.lazy.backends.numpy.slices import (
    any_row,
    row_numbers,
)
from pandas.lazy.cost import RADIX_MIN_ROWS
from pandas.lazy.threads import (
    LazyPool,
    in_slices,
    threads_for,
)

if TYPE_CHECKING:
    from collections.abc import Callable


_SIGN64 = np.uint64(0x8000000000000000)


# Below this the radix runs single-threaded. Measured crossover: the
# parallel path already wins ~1.2x at 500K and ~1.7x at 1M; 1M is the
# robust threshold (the 500K margin is thin enough to invert under load).
RADIX_PARALLEL_MIN_ROWS = 1_000_000


_RADIX_BITS = 11


def _radix_sort_parallel(keys: np.ndarray, n_threads: int, bits: int) -> np.ndarray:
    """Thread-parallel stable LSD radix argsort over ``uint64`` keys, each
    below ``2 ** bits``.

    pandas avoids OpenMP, so the parallelism is driven here: the input is
    split into ``n_threads`` contiguous chunks and each pass runs in three
    steps — a parallel per-chunk histogram, a serial combine that turns the
    local histograms into each chunk's per-digit write offsets, and a
    parallel scatter where every chunk writes to its own disjoint slice of
    each bucket. Chunks are ordered contiguous ranges, so the result is the
    same stable permutation the serial kernel produces.

    Where a key and a row number fit in 64 bits together, the passes move one
    word a row (``pack_chunk``) instead of the two of ``scatter_chunk``.

    The nogil phase kernels live in ``pandas._libs.lazy_radix``; the GIL is
    released for their hot loops, so the worker threads run concurrently.
    """

    from pandas._libs.lazy_radix import (
        histogram_chunk,
        pack_chunk,
        scatter_chunk,
        scatter_words,
    )

    n = len(keys)
    p = n_threads
    bounds = [(n * c) // p for c in range(p + 1)]
    row_bits = (n - 1).bit_length()
    packed = bits + row_bits <= 64
    passes = -(-bits // _RADIX_BITS)
    digit = -(-bits // passes)
    mask = (1 << digit) - 1
    keys = keys.copy()  # consumed: each pass scatters keys into the buffer
    kb = np.empty(n, dtype=np.uint64)
    if not packed:
        idx = np.arange(n, dtype=np.int64)
        ib = np.empty(n, dtype=np.int64)

    with LazyPool(p) as ex:

        def each_chunk(
            kernel: Callable[..., None],
            columns: tuple[np.ndarray, ...],
            shift: int,
            tables: np.ndarray,
            out: tuple[np.ndarray, ...] = (),
        ) -> None:
            def run(c: int) -> None:
                lo, hi = bounds[c], bounds[c + 1]
                kernel(*columns, lo, hi, shift, mask, tables[c], *out)

            list(ex.map(run, range(p)))

        if packed:
            list(
                ex.map(
                    lambda c: pack_chunk(keys, bounds[c], bounds[c + 1], row_bits),
                    range(p),
                )
            )
        for chunk_pass in range(passes):
            shift = chunk_pass * digit + (row_bits if packed else 0)
            local_hist = np.zeros((p, mask + 1), dtype=np.int64)
            each_chunk(histogram_chunk, (keys,), shift, local_hist)

            # Combine: offset[c, b] = (start of bucket b) + (count of b in
            # chunks before c). Bucket starts are the exclusive prefix sum of
            # per-bucket totals; the per-chunk part is the exclusive prefix
            # sum down the chunk axis.
            bucket_base = np.zeros(mask + 1, dtype=np.int64)
            np.cumsum(local_hist.sum(axis=0)[:-1], out=bucket_base[1:])
            thread_prefix = np.zeros((p, mask + 1), dtype=np.int64)
            np.cumsum(local_hist[:-1], axis=0, out=thread_prefix[1:])
            offsets = np.ascontiguousarray(bucket_base[None, :] + thread_prefix)

            if packed:
                each_chunk(scatter_words, (keys,), shift, offsets, (kb,))
            else:
                each_chunk(scatter_chunk, (keys, idx), shift, offsets, (kb, ib))
                idx, ib = ib, idx
            keys, kb = kb, keys
        if not packed:
            return idx
        rows = keys.view(np.int64)

        def unpack(c: int) -> None:
            chunk = rows[bounds[c] : bounds[c + 1]]
            chunk &= (1 << row_bits) - 1

        list(ex.map(unpack, range(p)))
    return rows


def _radix_argsort(arr: np.ndarray) -> np.ndarray | None:
    """Stable ascending argsort via the Cython LSD radix kernel.

    Builds order-preserving ``uint64`` keys (vectorized) and defers the
    radix passes to ``pandas._libs.lazy_radix``. Order-preservation:

    - unsigned ints widen to ``uint64`` unchanged;
    - signed ints widen to ``int64`` and flip the sign bit;
    - floats widen to ``float64``; a set sign bit (negative) flips all
      bits, an unset one flips just the sign bit, giving a monotonic
      ``uint64`` image of IEEE-754 order. NaN never reaches here — the
      caller (`numpy_sort_indices`) replaces it with +/-inf first.

    Returns ``None`` for dtypes the kernel does not cover, so the caller
    falls back to NumPy.
    """
    kind = arr.dtype.kind
    if kind == "f":
        u = np.ascontiguousarray(arr, dtype=np.float64).view(np.uint64)
        # -0.0's bit pattern is exactly the sign bit (_SIGN64). It equals
        # +0.0, so it must not sort before it; excluding it from the
        # negative branch maps its key onto +0.0's, keeping the tie stable.
        neg = ((u >> np.uint64(63)) != 0) & (u != _SIGN64)
        keys = np.where(neg, ~u, u | _SIGN64).astype(np.uint64, copy=False)
    elif kind == "i":
        u = np.ascontiguousarray(arr, dtype=np.int64).view(np.uint64)
        keys = u ^ _SIGN64
    elif kind == "u":
        keys = np.ascontiguousarray(arr, dtype=np.uint64)
    else:
        return None

    if not len(keys):
        return np.empty(0, dtype=np.int64)
    # only the bits that the keys differ in are sorted by
    low = keys.min()
    bits = int(keys.max() - low).bit_length()
    if not bits:
        return np.arange(len(keys), dtype=np.int64)
    keys = keys - low

    if len(keys) >= RADIX_PARALLEL_MIN_ROWS:
        n_threads = threads_for(len(keys), RADIX_PARALLEL_MIN_ROWS)
        if n_threads > 1:
            return _radix_sort_parallel(keys, n_threads, bits)

    from pandas._libs.lazy_radix import radix_argsort_u64

    return radix_argsort_u64(keys, bits)


def is_ascending(arr: np.ndarray) -> bool:
    """Whether numbers without NaN are in order: those of a join on sorted keys, or of
    a column sorted before."""
    n = len(arr) - 1

    def descends(lo: int, hi: int) -> np.ndarray:
        return arr[lo:hi] > arr[lo + 1 : hi + 1]

    # (the first rows tell of most others)
    first = min(n, 1024)
    return n < 1 or not (descends(0, first).any() or any_row(n, descends))


def stable_argsort(arr: np.ndarray) -> np.ndarray:
    """Stable argsort, accelerated for large numeric arrays.

    Stability is part of the lazy sort contract: it is the only tie
    order on which the eager evaluator, the NumPy engine, and the Arrow
    engine (whose sorts are stable) can all agree.

    Integer/unsigned/float arrays go through the Cython LSD radix argsort
    (`_radix_argsort`): thread-parallel above ``RADIX_PARALLEL_MIN_ROWS``,
    serial below. ``np.argsort`` handles small or non-numeric arrays.
    """
    if len(arr) >= RADIX_MIN_ROWS and arr.dtype.kind in "iuf":
        if is_ascending(arr):
            return row_numbers(len(arr))
        result = _radix_argsort(arr)
        if result is not None:
            return result
    return np.argsort(arr, kind="stable")


@register_kernel("sort_indices", "numpy")
def numpy_sort_indices(arr: np.ndarray, descending: bool = False) -> np.ndarray:
    """The rows in the order of ``arr``, as a stable sort gives them, missing values
    last."""
    # (missing values must not take part in the value sort: NaT compares as int64 min,
    # and object comparisons with NaT/None are undefined)
    missing = _sort_missing_mask(arr)
    if missing is None:
        return _stable_order(_sortable_values(arr), descending)
    valid_idx = np.flatnonzero(~missing)
    order = valid_idx[_stable_order(_sortable_values(arr[valid_idx]), descending)]
    return np.concatenate([order, np.flatnonzero(missing)])


def _sort_missing_mask(arr: np.ndarray) -> np.ndarray | None:
    """Mask of NaN / NaT / None entries, or None when there are none."""
    kind = arr.dtype.kind
    if kind in "fc":
        mask = np.isnan(arr)
    elif kind in "mM":
        mask = np.isnat(arr)
    elif kind == "O":
        import pandas as pd

        mask = pd.isna(arr)
    else:
        return None
    return mask if mask.any() else None


def _sortable_values(arr: np.ndarray) -> np.ndarray:
    """``arr`` (no missing values) in a form ``stable_argsort`` orders correctly:
    object values become sorted factorize codes, times their ticks."""
    if arr.dtype.kind in "mM":
        return arr.view(np.int64)
    if arr.dtype.kind == "O":
        return factorized(arr, sort=True)[0]
    return arr


def _stable_order(values: np.ndarray, descending: bool) -> np.ndarray:
    if descending:
        # Stable descending: a plain indices[::-1] would reverse the
        # order of tied rows. Stable-argsort the reversed view and map
        # positions back; ties keep their original relative order.
        n = len(values)
        return (n - 1 - stable_argsort(values[::-1]))[::-1]
    return stable_argsort(values)


def _keys_in_one_word(
    keys: list[np.ndarray], descending: tuple[bool, ...]
) -> np.ndarray | None:
    """Keys of whole numbers as one number in the wanted order, missing ones last: one
    sort in place of one for each. None if a key has other values, or if the number
    and that of a row do not fit 64 bits."""
    n = len(keys[0])
    if len(keys) < 2 or not n:
        return None
    ranges = []
    bits = n.bit_length()
    for key in keys:
        found = _whole_range(key)
        if found is None:
            return None
        ranges.append(found)
        # (one number more, for the missing)
        bits += (found[1] - found[0] + 1).bit_length()
    if bits > 64:
        return None
    word = np.empty(n, dtype=np.uint64)

    def fill(lo: int, hi: int) -> None:
        out = np.zeros(hi - lo, dtype=np.int64)
        for key, (low, high), desc in zip(keys, ranges, descending, strict=True):
            values = key[lo:hi]
            if values.dtype.kind == "f":
                missing = low - 1 if desc else high + 1
                values = np.where(np.isnan(values), missing, values)
            values = values.astype(np.int64, copy=False)
            out <<= (high - low + 1).bit_length()
            out += (high - values) if desc else (values - low)
        word[lo:hi] = out.view(np.uint64)

    in_slices(n, fill)
    return word


def _whole_range(key: np.ndarray) -> tuple[int, int] | None:
    """The smallest and largest of a column of whole numbers below 2 ** 53, also held as
    floats with gaps; None for others."""
    if (
        not (key.dtype.kind in "iu" and key.dtype != np.uint64)
        and key.dtype != np.float64
    ):
        return None
    floats = key.dtype.kind == "f"
    found: list[tuple[float, float]] = []

    def part(lo: int, hi: int) -> None:
        values = key[lo:hi]
        if not floats:
            found.append((values.min(), values.max()))
            return
        low, high = np.fmin.reduce(values), np.fmax.reduce(values)
        whole = (np.rint(values) == values) | np.isnan(values)
        # (below it for a column of other numbers)
        found.append((low, high) if whole.all() else (-np.inf, np.inf))

    if floats and np.rint(key[0]) != key[0] and not np.isnan(key[0]):
        return None
    in_slices(len(key), part)
    low = np.fmin.reduce([low for low, _ in found])
    high = np.fmax.reduce([high for _, high in found])
    if not (-(2**53) < low <= high < 2**53):  # (also if all are missing)
        return None
    return int(low), int(high)


def radix_lexsort(keys: list[np.ndarray], descending: tuple[bool, ...]) -> np.ndarray:
    """The rows in the order of several keys of numbers, the first of them the most
    significant: by one word for all keys where they fit, else by one stable sort for
    each, the last key first (Knuth, TAOCP vol. 3, 5.2.5)."""
    word = _keys_in_one_word(keys, descending)
    if word is not None:
        return stable_argsort(word)
    perm: np.ndarray | None = None
    for i in range(len(keys) - 1, -1, -1):
        key_in_order = keys[i] if perm is None else keys[i][perm]
        sub = numpy_sort_indices(key_in_order, descending=descending[i])
        perm = sub if perm is None else perm[sub]
    assert perm is not None  # keys is non-empty for a multi-key sort
    return perm


# shorter columns are ranked in eager pandas
RANK_MIN_ROWS = 20_000


@register_kernel("rank", "numpy")
def numpy_rank(
    arr: np.ndarray,
    *,
    method: str = "min",
    ascending: bool = True,
) -> np.ndarray:
    """Rank each element as eager ``Series.rank`` ranks a NumPy column."""
    if len(arr) >= RANK_MIN_ROWS and arr.dtype.kind in "iuf":
        ranks = _rank_by_radix_sort(arr, method, ascending)
        if ranks is not None:
            return ranks
    from pandas.core.algorithms import rank

    return rank(arr, method=method, ascending=ascending)  # type: ignore[arg-type]


def _rank_by_radix_sort(
    arr: np.ndarray, method: str, ascending: bool
) -> np.ndarray | None:
    """``numpy_rank`` of a long column of numbers, sorted on several threads (2M
    floats: 330 ms in eager pandas, 90 here)."""
    missing = np.isnan(arr) if arr.dtype.kind == "f" else None
    rows = None
    if missing is not None and missing.any():
        rows = np.flatnonzero(~missing)
        arr = arr[rows]
    if not ascending:
        # ties stay in the order of the rows
        arr = -arr if arr.dtype.kind == "f" else ~arr
    order = _radix_argsort(arr)
    if order is None or not len(order):
        return None
    in_order = arr[order]
    n = len(order)
    if method == "first":
        by_place = np.arange(1, n + 1, dtype=np.float64)
    else:
        is_new = np.empty(n, dtype=bool)
        is_new[0] = True
        np.not_equal(in_order[1:], in_order[:-1], out=is_new[1:])
        starts = np.flatnonzero(is_new)
        if method == "dense":
            of_run = np.arange(1, len(starts) + 1, dtype=np.float64)
        else:
            ends = np.append(starts[1:], n)
            of_run = {
                "min": starts + 1.0,
                "max": ends * 1.0,
                "average": (starts + 1 + ends) / 2,
            }[method]
        by_place = (
            of_run if len(starts) == n else np.repeat(of_run, np.diff(starts, append=n))
        )
    if rows is not None:
        assert missing is not None
        out = np.full(len(missing), np.nan)
        out[rows[order]] = by_place
    else:
        out = np.empty(n)
        out[order] = by_place
    return out


@register_kernel("dense_rank", "numpy")
def numpy_dense_rank(arr: np.ndarray) -> np.ndarray:
    """Dense rank (no gaps) as eager ``Series.rank(method="dense")``."""
    return numpy_rank(arr, method="dense")


# Largest k selected with a heap rather than np.partition.
_HEAP_SELECT_MAX_K = 1024


@register_kernel("top_k", "numpy")
def numpy_top_k(arr: np.ndarray, k: int, descending: bool = False) -> np.ndarray:
    """The first ``k`` rows of ``numpy_sort_indices``: tied rows keep their input order,
    and a tie at the k-th place keeps the earliest rows."""
    if k <= 0:
        return np.array([], dtype=np.intp)
    if k >= len(arr) or arr.dtype.kind == "O" or _sort_missing_mask(arr) is not None:
        # missing values must go last in either direction: the full sort
        # places them; argpartition would treat NaN as largest
        return numpy_sort_indices(arr, descending)[:k]

    # the k-th value in the requested order; partition leaves ties unordered,
    # so the rows are chosen by comparison with it, in position order
    kth = len(arr) - k if descending else k - 1
    # a datetime without NaT orders as its integer, which NumPy selects on
    # several times faster
    values = arr.view(np.int64) if arr.dtype.kind in "mM" else arr
    if k <= _HEAP_SELECT_MAX_K and (
        values.dtype.kind == "i" or (values.dtype.kind == "u" and values.itemsize < 8)
    ):
        # one pass with a heap of k: np.partition degenerates on values that
        # nearly all tie (20M group counts of 1 with a few 2s, the k-th
        # from the top: 1.2 s against 0.08 for random values)
        from pandas._libs.lazy_groupby import top_k_positions

        chosen = top_k_positions(
            np.ascontiguousarray(values, dtype=np.int64),
            np.arange(len(values), dtype=np.int64),
            k,
            descending,
        )
        selected = np.sort(chosen.astype(np.intp, copy=False))
        return selected[_stable_order(arr[selected], descending)]
    boundary = np.partition(values, kth)[kth]
    better = np.flatnonzero(values > boundary if descending else values < boundary)
    ties = np.flatnonzero(values == boundary)[: k - len(better)]
    selected = np.sort(np.concatenate([better, ties]))
    return selected[_stable_order(arr[selected], descending)]
