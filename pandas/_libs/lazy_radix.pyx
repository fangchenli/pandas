"""
Stable LSD radix argsort over order-preserving ``uint64`` keys.

Used by the lazy execution engine's sort (``pandas/lazy``). The caller builds
the keys vectorized in NumPy (sign-bit / float bit transforms) and replaces
NaN beforehand, so this kernel is a single dtype-agnostic radix that returns a
stable ascending permutation.

Keys are carried alongside the indices and both are scattered every pass, so
the digit reads stay sequential. Index indirection (``keys[idx[i]]``) is the
cache-killer that makes a naive radix *arg*sort slower than a comparison sort;
moving the keys is what makes radix win here. 16-bit digits (4 passes) over
moved key/index pairs measured ~215 ms at 10M float64 vs the NumPy k-way
merge's ~320-410 ms, matching Polars' arg_sort (~205 ms). Digits are 11 bits
now, which keeps the counts in the first-level cache, and only the bits that the
keys differ in are sorted by.

These are classic algorithms, not novel work; the engineering here is the
choice of variants and the adaptation to pandas' constraints (no OpenMP, the
GIL, the exact ``np.argsort(kind="stable")`` contract). References:

- LSD radix sort and least-significant-digit-first multi-key sorting:
  Knuth, *The Art of Computer Programming*, Vol. 3, §5.2.5 (Sorting by
  Distribution); Cormen, Leiserson, Rivest & Stein, *Introduction to
  Algorithms*, §8.3 (Radix Sort).
- Order-preserving ``uint64`` key transform for signed ints and IEEE-754
  floats (always flip the sign bit; if it was set, flip all bits):
  Michael Herf, "Radix Tricks" (2001), https://stereopsis.com/radix.html.
- Out-of-place parallel radix via per-chunk histograms, a global
  prefix-sum combine, and a partitioned scatter (the parallel structure
  ``_radix_sort_parallel`` drives over these kernels): Satish, Harris &
  Garland, "Designing Efficient Sorting Algorithms for Manycore GPUs",
  IPDPS 2009, https://mgarland.org/files/papers/gpusort-ipdps09.pdf. The
  in-place speculative-permutation variant (PARADIS, Cho et al., VLDB
  2015, http://www.vldb.org/pvldb/vol8/p1518-cho.pdf) is *not* used here —
  this kernel is out-of-place, which suits the argsort buffers.
"""

cimport cython
from cython cimport Py_ssize_t
from libc.stdint cimport (
    int64_t,
    uint64_t,
)
from libc.string cimport memset

import numpy as np

cimport numpy as cnp

cnp.import_array()


cdef enum:
    DIGIT = 11
    BUCKETS = 1 << DIGIT


cdef inline void _starts(int64_t* counts, int buckets) noexcept nogil:
    """Counts to the first place of each bucket."""
    cdef:
        int b
        int64_t start = 0, count
    for b in range(buckets):
        count = counts[b]
        counts[b] = start
        start += count


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
def radix_argsort_u64(const uint64_t[::1] keys, int bits=64):
    """
    Stable ascending argsort of order-preserving ``uint64`` keys.

    Parameters
    ----------
    keys : 1-D contiguous ``uint64`` memoryview
        Order-preserving keys (see module docstring); index ``i`` sorts
        before ``j`` iff ``keys[i] <= keys[j]``, ties broken by ``i``.
    bits : int, default 64
        Every key is below ``2 ** bits``: only these are sorted by. Where the
        key and the row number fit in 64 bits together, one word is moved for
        a row instead of two.

    Returns
    -------
    numpy.ndarray
        ``int64`` permutation that stably sorts the keys ascending.
    """
    cdef:
        Py_ssize_t n = keys.shape[0], i, p, d
        int row_bits = 0, passes, digit, shift, k
        uint64_t mask, word
        bint packed
        cnp.ndarray[int64_t, ndim=1] first = np.empty(n, dtype=np.int64)
        cnp.ndarray[int64_t, ndim=1] second = np.empty(n, dtype=np.int64)
        cnp.ndarray[uint64_t, ndim=1] keys_1, keys_2
        int64_t[::1] counts = np.empty(BUCKETS, dtype=np.int64)
        int64_t* count = &counts[0]
        int64_t* rows = <int64_t*>cnp.PyArray_DATA(first)
        int64_t* rows_out = <int64_t*>cnp.PyArray_DATA(second)
        uint64_t* a
        uint64_t* b

    if bits < 1 or n < 2:
        return np.arange(n, dtype=np.int64)
    passes = (bits + DIGIT - 1) // DIGIT
    digit = (bits + passes - 1) // passes
    mask = (<uint64_t>1 << digit) - 1
    while (<uint64_t>(n - 1)) >> row_bits:
        row_bits += 1
    packed = bits + row_bits <= 64
    if packed:
        a, b = <uint64_t*>rows, <uint64_t*>rows_out
        with nogil:
            for i in range(n):
                a[i] = (keys[i] << row_bits) | <uint64_t>i
            for k in range(passes):
                shift = row_bits + k * digit
                memset(count, 0, sizeof(int64_t) << digit)
                for i in range(n):
                    count[(a[i] >> shift) & mask] += 1
                _starts(count, 1 << digit)
                for i in range(n):
                    word = a[i]
                    d = (word >> shift) & mask
                    b[count[d]] = word
                    count[d] += 1
                a, b = b, a
            mask = (<uint64_t>1 << row_bits) - 1
            for i in range(n):
                a[i] &= mask
        return first if passes % 2 == 0 else second

    keys_1 = np.array(keys, dtype=np.uint64)
    keys_2 = np.empty(n, dtype=np.uint64)
    a = <uint64_t*>cnp.PyArray_DATA(keys_1)
    b = <uint64_t*>cnp.PyArray_DATA(keys_2)
    with nogil:
        for i in range(n):
            rows[i] = i
        for k in range(passes):
            shift = k * digit
            memset(count, 0, sizeof(int64_t) << digit)
            for i in range(n):
                count[(a[i] >> shift) & mask] += 1
            _starts(count, 1 << digit)
            for i in range(n):
                d = (a[i] >> shift) & mask
                p = count[d]
                count[d] = p + 1
                b[p] = a[i]
                rows_out[p] = rows[i]
            a, b = b, a
            rows, rows_out = rows_out, rows
    return first if passes % 2 == 0 else second


# --- Parallel radix building blocks --------------------------------------
#
# pandas avoids OpenMP (wheel portability), so parallelism is driven from
# Python: a ThreadPoolExecutor runs one chunk per thread, each calling these
# nogil phase kernels (the GIL is released for the hot loop, so the threads
# run truly concurrently). The Python driver (_radix_sort_parallel in
# pandas/lazy/backends/numpy/core.py) sequences the per-pass phases and the
# serial offset combine. Smaller 11-bit digits keep each thread's histogram
# cache-resident; that is what makes this scale (measured ~95 ms at 10M
# float64 on 4-8 threads vs ~215 ms serial, beating Polars' ~205 ms).


@cython.boundscheck(False)
@cython.wraparound(False)
def histogram_chunk(
    const uint64_t[::1] keys,
    Py_ssize_t lo,
    Py_ssize_t hi,
    int shift,
    uint64_t mask,
    int64_t[::1] hist,
):
    """Count digit occurrences in ``keys[lo:hi]`` into ``hist`` (per-thread)."""
    cdef Py_ssize_t i
    with nogil:
        for i in range(lo, hi):
            hist[<Py_ssize_t>((keys[i] >> shift) & mask)] += 1


@cython.boundscheck(False)
@cython.wraparound(False)
def scatter_chunk(
    const uint64_t[::1] keys,
    const int64_t[::1] idx,
    Py_ssize_t lo,
    Py_ssize_t hi,
    int shift,
    uint64_t mask,
    int64_t[::1] cursor,
    uint64_t[::1] kb,
    int64_t[::1] ib,
):
    """Scatter ``keys/idx[lo:hi]`` into ``kb/ib`` at this chunk's offsets.

    ``cursor`` is this chunk's per-digit write head (its own row of the
    combined offset table); chunks write to disjoint regions of every
    bucket, so no two threads ever touch the same slot.
    """
    cdef:
        Py_ssize_t i, p
        Py_ssize_t d
    with nogil:
        for i in range(lo, hi):
            d = <Py_ssize_t>((keys[i] >> shift) & mask)
            p = cursor[d]
            cursor[d] = p + 1
            kb[p] = keys[i]
            ib[p] = idx[i]


@cython.boundscheck(False)
@cython.wraparound(False)
def pack_chunk(
    uint64_t[::1] keys, Py_ssize_t lo, Py_ssize_t hi, int row_bits
):
    """Put each row's number below its key, in place."""
    cdef Py_ssize_t i
    with nogil:
        for i in range(lo, hi):
            keys[i] = (keys[i] << row_bits) | <uint64_t>i


@cython.boundscheck(False)
@cython.wraparound(False)
def scatter_words(
    const uint64_t[::1] words,
    Py_ssize_t lo,
    Py_ssize_t hi,
    int shift,
    uint64_t mask,
    int64_t[::1] cursor,
    uint64_t[::1] out,
):
    """``scatter_chunk`` for keys with their rows in them (``pack_chunk``)."""
    cdef:
        Py_ssize_t i, d
        uint64_t word
    with nogil:
        for i in range(lo, hi):
            word = words[i]
            d = <Py_ssize_t>((word >> shift) & mask)
            out[cursor[d]] = word
            cursor[d] += 1
