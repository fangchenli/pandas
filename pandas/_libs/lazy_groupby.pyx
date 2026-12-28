"""
Hash-partition kernel for the lazy engine's parallel grouped aggregate.

Arrow's ``Table.group_by`` is single-threaded but has an excellent serial
hash-aggregate. Polars beats it on high-cardinality group-bys purely by running
across cores. This kernel supplies the missing piece: a cheap partition of the
rows by a hash of the (combined) group key into ``n_buckets`` buckets, such that
**every group lands wholly in one bucket**. The Python driver then runs Arrow's
group_by on each bucket on its own thread (pyarrow releases the GIL) and simply
concatenates the per-bucket results — no cross-bucket merge, because groups do
not span buckets. See docs/PARALLEL_GROUPBY_SCOPE.md.

The work is a counting sort by bucket (histogram + scatter), two nogil passes
over the row indices — replacing the ``np.argsort``-based partition that
dominated the naive prototype (~190 ms vs ~20 ms here at 2.7M rows).

Classic algorithm (counting sort / distribution sort): Knuth TAOCP Vol. 3
§5.2 / Cormen et al. §8.2. The multiplicative key hash (Fibonacci hashing)
is Knuth §6.4.
"""

cimport cython
from cython cimport Py_ssize_t
from libc.stdint cimport (
    INT64_MIN,
    int8_t,
    int16_t,
    int32_t,
    int64_t,
    uint8_t,
    uint16_t,
    uint32_t,
    uint64_t,
)
from libc.stdlib cimport (
    calloc,
    free,
    malloc,
    qsort,
    realloc,
)
from libc.math cimport isfinite
from libc.string cimport (
    memcmp,
    memcpy,
    memset,
)

import numpy as np

cimport numpy as cnp

from pandas._libs.lazy_sums cimport add_exactly

cnp.import_array()


# Fibonacci hashing multiplier (2^64 / golden ratio), then keep the high bits:
# high bits of a multiplicative hash are the well-mixed ones, so the bucket is
# ``(key * GOLDEN) >> (64 - log2(n_buckets))``. Mixing matters because raw group
# keys (e.g. dense partkeys) modulo a power of two would cluster.
cdef uint64_t GOLDEN = <uint64_t>0x9E3779B97F4A7C15

# ---------------------------------------------------------------------------
# Parallel string-key factorize (docs/STRING_HASH_AGGREGATE_KERNEL.md).
#
# Arrow's group_by on raw string keys is single-threaded and ~2x Polars on
# high-cardinality string groups; dict-encoding doesn't help when keys are
# near-unique. This factorizes a mixed (string + int/temporal) group key into
# dense int64 codes IN PARALLEL, so the caller can then aggregate on the cheap
# integer codes via the existing (Arrow / parallel-partitioned) machinery and
# attach the real key columns at each group's representative row. The genuinely
# parallel piece — and the whole measured win — is hashing the string bytes
# across threads (the row-range params below).
#
# Keys are compared by a 128-bit hash (two independent 64-bit hashes). Collision
# probability is ~n^2 / 2^128 (e.g. ~3e-23 for 1e8 distinct keys) — far below
# the engine's existing float-sum nondeterminism, so groups are exact in
# practice. partition_by_key uses only the first hash (collisions there are
# harmless: they only co-locate distinct groups in a bucket, where the 128-bit
# compare separates them).
# ---------------------------------------------------------------------------

# String key bytes are hashed eight at a time, in two independent streams
# with the mixing step of MurmurHash64A (Appleby) and a different multiplier,
# shift and seed in each. A byte-at-a-time FNV-1a, which this replaces, took
# most of the time of a group-by on long text keys (URLs, page titles).
cdef uint64_t STR_M1 = <uint64_t>0xC6A4A7935BD1E995ULL
cdef uint64_t STR_M2 = <uint64_t>0x9FB21C651E98DF25ULL
cdef uint64_t STR_SEED1 = <uint64_t>0x8445D61A4E774912ULL
cdef uint64_t STR_SEED2 = <uint64_t>0x2D358DCCAA6C78A5ULL
# Column-mix multipliers (large odd constants) to combine per-column hashes into
# a single row hash: acc = acc * MIX + col_hash.
cdef uint64_t MIX = <uint64_t>1000000007
cdef uint64_t MIX2 = <uint64_t>0x9E3779B185EBCA87ULL
cdef uint64_t GOLDEN2 = <uint64_t>0xD6E8FEB86659FD93ULL


@cython.boundscheck(False)
@cython.wraparound(False)
def string_prefix_keys(
    const int64_t[::1] offsets,
    const uint8_t[::1] data,
    uint64_t[::1] out,
    Py_ssize_t lo,
    Py_ssize_t hi,
):
    """Write to ``out[lo:hi]`` each row's first eight bytes as one unsigned
    integer, most significant byte first and zero-padded.

    The integers order as the strings do byte-wise (Arrow's string order),
    up to ties: two strings that share eight bytes, or differ only in
    trailing zero bytes, get equal keys. The body is ``nogil``, so row ranges
    run on separate threads.
    """
    cdef:
        Py_ssize_t i, j, start, length
        uint64_t key
        const uint8_t* at
        const uint8_t* base = NULL
    if data.shape[0]:
        base = &data[0]
    with nogil:
        for i in range(lo, hi):
            start = offsets[i]
            length = offsets[i + 1] - start
            if length > 8:
                length = 8
            at = base + start
            key = 0
            for j in range(length):
                key |= (<uint64_t>at[j]) << (56 - 8 * j)
            out[i] = key


cdef inline void _str_hash128(
    const uint8_t* at, Py_ssize_t left, uint64_t* out1, uint64_t* out2
) noexcept nogil:
    """The 128-bit hash of one string's bytes (``hash_string_col``)."""
    cdef uint64_t h, h2, k, k2, word
    # the length goes in first: a tail word is padded with zeros,
    # which a string ending in zero bytes would otherwise match
    h = STR_SEED1 ^ (<uint64_t>left * STR_M1)
    h2 = STR_SEED2 ^ (<uint64_t>left * STR_M2)
    while left > 0:
        word = 0
        memcpy(&word, at, 8 if left >= 8 else left)
        at += 8
        left -= 8
        k = word * STR_M1
        k ^= k >> 47
        h = (h ^ (k * STR_M1)) * STR_M1
        k2 = word * STR_M2
        k2 ^= k2 >> 44
        h2 = (h2 ^ (k2 * STR_M2)) * STR_M2
    h ^= h >> 47
    h *= STR_M1
    h ^= h >> 47
    h2 ^= h2 >> 44
    h2 *= STR_M2
    h2 ^= h2 >> 44
    out1[0] = h
    out2[0] = h2


@cython.boundscheck(False)
@cython.wraparound(False)
def hash_string_col(
    const int64_t[::1] offsets,
    const uint8_t[::1] data,
    uint64_t[::1] acc,
    uint64_t[::1] acc2,
    bint first,
    Py_ssize_t lo,
    Py_ssize_t hi,
):
    """Fold one Arrow string column's per-row 128-bit hash into
    ``(acc, acc2)[lo:hi]``.

    ``offsets`` are int64 (length n+1) into the ``data`` byte buffer; both
    hashes are computed in one pass over the bytes, a word at a time. If
    ``first``, the slots are set; otherwise mixed in. The ``[lo, hi)`` row
    range lets the driver hash disjoint ranges on separate threads (the body
    is ``nogil``).
    """
    cdef:
        Py_ssize_t i, start
        uint64_t h, h2
        const uint8_t* base = NULL
    if data.shape[0]:
        base = &data[0]
    with nogil:
        for i in range(lo, hi):
            start = offsets[i]
            _str_hash128(base + start, offsets[i + 1] - start, &h, &h2)
            if first:
                acc[i] = h
                acc2[i] = h2
            else:
                acc[i] = acc[i] * MIX + h
                acc2[i] = acc2[i] * MIX2 + h2


@cython.boundscheck(False)
@cython.wraparound(False)
def hash_string_col_rows(
    const int64_t[::1] offsets,
    const uint8_t[::1] data,
    const int64_t[::1] rows,
    uint64_t[::1] acc,
    uint64_t[::1] acc2,
    bint first,
    Py_ssize_t lo,
    Py_ssize_t hi,
):
    """``hash_string_col`` of the strings at ``rows[lo:hi]`` into
    ``(acc, acc2)[lo:hi]``: a filter's kept rows are hashed where they lie,
    without gathering them into a new column first. A row of -1 stands for
    the empty string (``when(...).then(text).otherwise("")`` hashed in
    place)."""
    cdef:
        Py_ssize_t j, start
        int64_t r
        uint64_t h, h2
        uint64_t n_rows = <uint64_t>(offsets.shape[0] - 1)
        const uint8_t* base = NULL
        bint bad = False
    if lo < 0 or hi > rows.shape[0] or hi > acc.shape[0] or hi > acc2.shape[0]:
        raise ValueError("rows do not fit the hashes")
    if data.shape[0]:
        base = &data[0]
    with nogil:
        for j in range(lo, hi):
            r = rows[j]
            if r == -1:
                _str_hash128(base, 0, &h, &h2)
            elif <uint64_t>r >= n_rows:
                bad = True
                break
            else:
                start = offsets[r]
                _str_hash128(base + start, offsets[r + 1] - start, &h, &h2)
            if first:
                acc[j] = h
                acc2[j] = h2
            else:
                acc[j] = acc[j] * MIX + h
                acc2[j] = acc2[j] * MIX2 + h2
    if bad:
        raise IndexError("row outside the column")


cdef inline uint64_t _splitmix(uint64_t h) noexcept nogil:
    h ^= h >> 30
    h *= <uint64_t>0xBF58476D1CE4E5B9ULL
    h ^= h >> 27
    h *= <uint64_t>0x94D049BB133111EBULL
    h ^= h >> 31
    return h


@cython.boundscheck(False)
@cython.wraparound(False)
def hash_int_col(
    const int64_t[::1] vals,
    uint64_t[::1] acc,
    uint64_t[::1] acc2,
    bint first,
    Py_ssize_t lo,
    Py_ssize_t hi,
):
    """Fold one int64 key column's 128-bit mixed hash into ``(acc, acc2)[lo:hi]``.

    A value is mixed first: small floats differ in their highest bits only, which
    products with constants leave there, and rows of several such columns would share
    a hash."""
    cdef:
        Py_ssize_t i
        uint64_t h, h2, v
    with nogil:
        for i in range(lo, hi):
            v = _splitmix(<uint64_t>vals[i])
            h = v * GOLDEN
            h2 = v * GOLDEN2
            if first:
                acc[i] = h
                acc2[i] = h2
            else:
                acc[i] = acc[i] * MIX + h
                acc2[i] = acc2[i] * MIX2 + h2


@cython.boundscheck(False)
@cython.wraparound(False)
def splitmix_i8(const int64_t[::1] vals, uint64_t[::1] out):
    """``out[i]`` = splitmix64's finaliser of ``vals[i]``'s bits."""
    cdef Py_ssize_t i, n = vals.shape[0]
    if out.shape[0] < n:
        raise ValueError("out is shorter than vals")
    with nogil:
        for i in range(n):
            out[i] = _splitmix(<uint64_t>vals[i])


@cython.boundscheck(False)
@cython.wraparound(False)
def splitmix_inplace(uint64_t[::1] h):
    """splitmix64's finaliser of each value of ``h``, in place."""
    cdef Py_ssize_t i
    with nogil:
        for i in range(h.shape[0]):
            h[i] = _splitmix(h[i])


@cython.boundscheck(False)
@cython.wraparound(False)
def mark_rows(const int64_t[::1] rows, uint8_t[::1] marks):
    """Set ``marks`` at ``rows``."""
    cdef Py_ssize_t i
    with nogil:
        for i in range(rows.shape[0]):
            marks[rows[i]] = 1


@cython.boundscheck(False)
@cython.wraparound(False)
def number_marked(
    const uint8_t[::1] marks,
    Py_ssize_t lo,
    Py_ssize_t hi,
    int64_t number,
    int64_t[::1] numbers,
    int64_t[::1] rows,
):
    """Number the rows in ``lo:hi`` that have a mark, from ``number`` on: the number
    of a row, or of the next one with a mark, goes to ``numbers``, the row of a number
    to ``rows``."""
    cdef Py_ssize_t i
    with nogil:
        for i in range(lo, hi):
            numbers[i] = number
            if marks[i]:
                rows[number] = i
                number += 1


@cython.boundscheck(False)
@cython.wraparound(False)
def numbers_of_groups(
    const int64_t[::1] firsts,
    const int64_t[::1] counts,
    const int64_t[::1] numbers,
    int64_t[::1] of_groups,
    int64_t[::1] sizes,
):
    """Write the number of each group, that of its first row, to ``of_groups``, and
    how many rows it has to ``sizes``, at its number."""
    cdef Py_ssize_t g
    with nogil:
        for g in range(firsts.shape[0]):
            of_groups[g] = numbers[firsts[g]]
            sizes[of_groups[g]] = counts[g]


@cython.boundscheck(False)
@cython.wraparound(False)
def codes_at_rows(
    const uint64_t[:, ::1] records,
    Py_ssize_t lo,
    Py_ssize_t hi,
    const int64_t[::1] of_records,
    const int64_t[::1] of_groups,
    int64_t[::1] codes,
):
    """Give the rows of ``records[lo:hi]`` (``scatter_hashes``) the codes
    ``of_groups`` of their groups in the bucket (``bucket_factorize``)."""
    cdef Py_ssize_t i
    with nogil:
        for i in range(lo, hi):
            codes[<Py_ssize_t>records[i, 2]] = of_groups[of_records[i]]


cdef extern from *:
    """
    #if defined(__GNUC__) || defined(__clang__)
    #define lazy_groupby_fetch(p) __builtin_prefetch(p)
    #else
    #define lazy_groupby_fetch(p) ((void)(p))
    #endif
    """
    void lazy_groupby_fetch(const void*) noexcept nogil

cdef enum:
    # rows whose slots are fetched before they are looked up
    FACTORIZE_BLOCK = 64

# A group of ``bucket_factorize``: its first record, from that of the bucket on,
# and how many it has
cdef struct HashedGroup:
    uint32_t first
    uint32_t size


cdef inline uint64_t _group_slot(uint64_t h1, uint64_t number) noexcept nogil:
    # (bits of the hash that tell neither the bucket nor the slot of most tables)
    return ((h1 >> 28) << 32) | number


cdef uint64_t* _slots_of_groups(
    const uint64_t* records, const HashedGroup* groups, Py_ssize_t n, uint64_t size
) noexcept nogil:
    """A table of ``size`` slots, a power of two, with ``n`` groups; NULL without
    memory."""
    cdef:
        Py_ssize_t g
        uint64_t h1, at
        uint64_t* slots = <uint64_t*>calloc(size, sizeof(uint64_t))
    if slots != NULL:
        for g in range(n):
            h1 = records[3 * <Py_ssize_t>groups[g].first]
            at = h1 & (size - 1)
            while slots[at]:
                at = (at + 1) & (size - 1)
            slots[at] = _group_slot(h1, g + 1)
    return slots


@cython.boundscheck(False)
@cython.wraparound(False)
def bucket_factorize(
    const uint64_t[:, ::1] records,
    Py_ssize_t lo,
    Py_ssize_t hi,
    int64_t[::1] codes,
):
    """Factorize the rows of ``records[lo:hi]`` (one bucket of ``scatter_hashes``)
    by their 128-bit key hash using an open-addressing table.

    Writes a LOCAL dense code (0..ng-1) into ``codes[lo:hi]``, in the order of the
    records (``codes_at_rows`` gives them to the rows). Returns
    (ng, rep_rows int64[ng], sizes int64[ng]) where ``rep_rows[c]`` is the
    first row seen for local code ``c`` (the caller gathers the real key
    columns there) and ``sizes[c]`` its number of rows (counted in the
    bucket's small table: a grouped count of every row needs no pass).
    Buckets are disjoint by key, so concatenating per-bucket results yields
    a global factorization with no merge.

    A slot holds a part of the hash and the group's number from 1 on, so that a row
    of a new group reads no other group.
    """
    cdef:
        Py_ssize_t m = hi - lo, i, k, size, g, n_groups = 0, room = 1024
        uint64_t a, at, slot, n_slots = 1024
        uint64_t* slots
        const uint64_t* bucket
        const uint64_t* record
        const uint64_t* held
        HashedGroup* groups
        HashedGroup* grown
        int64_t* first_rows
        int64_t* n_rows
        cnp.ndarray[int64_t, ndim=1] rows, sizes

    if m <= 0:
        return (0, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64))
    if m >= 2**31:
        # (a record's place is held in 32 bits)
        raise ValueError("bucket of 2**31 rows or more")

    # The groups grow with their number, not with the rows (a bucket of 125K
    # rows and 100 groups: kilobytes, not 4 MB). The table starts at twice the
    # rows up to 128K slots (1 MB) and grows fourfold when half full.
    while n_slots < 2 * <uint64_t>m and n_slots < 1 << 17:
        n_slots <<= 1
    with nogil:
        slots = _slots_of_groups(NULL, NULL, 0, n_slots)
        groups = <HashedGroup*>malloc(room * sizeof(HashedGroup))
        bucket = &records[lo, 0]
        i = 0
        while i < m and slots != NULL and groups != NULL:
            size = min(<Py_ssize_t>FACTORIZE_BLOCK, m - i)
            for k in range(size):
                lazy_groupby_fetch(&slots[bucket[3 * (i + k)] & (n_slots - 1)])
            if n_groups + size > room:
                room *= 2
                grown = <HashedGroup*>realloc(groups, room * sizeof(HashedGroup))
                if grown == NULL:
                    break
                groups = grown
            for k in range(size):
                record = bucket + 3 * (i + k)
                a = record[0]
                at = a & (n_slots - 1)
                g = -1
                while slots[at]:
                    slot = slots[at]
                    if slot >> 32 == _group_slot(a, 0) >> 32:
                        g = <Py_ssize_t>(slot & 0xFFFFFFFFULL) - 1
                        held = bucket + 3 * <Py_ssize_t>groups[g].first
                        if held[0] == a and held[1] == record[1]:
                            break
                        g = -1
                    at = (at + 1) & (n_slots - 1)
                if g < 0:
                    g = n_groups
                    n_groups += 1
                    slots[at] = _group_slot(a, n_groups)
                    groups[g].first = <uint32_t>(i + k)
                    groups[g].size = 0
                groups[g].size += 1
                codes[lo + i + k] = g
            i += size
            if 2 * <uint64_t>n_groups > n_slots - 2 * FACTORIZE_BLOCK:
                free(slots)
                n_slots *= 4
                slots = _slots_of_groups(bucket, groups, n_groups, n_slots)
    free(slots)
    if i < m or groups == NULL:
        free(groups)
        raise MemoryError
    rows = np.empty(n_groups, dtype=np.int64)
    sizes = np.empty(n_groups, dtype=np.int64)
    first_rows = <int64_t*>cnp.PyArray_DATA(rows)
    n_rows = <int64_t*>cnp.PyArray_DATA(sizes)
    with nogil:
        for g in range(n_groups):
            first_rows[g] = <int64_t>bucket[3 * <Py_ssize_t>groups[g].first + 2]
            n_rows[g] = groups[g].size
        free(groups)
    return (n_groups, rows, sizes)


@cython.boundscheck(False)
@cython.wraparound(False)
def partition_by_key(const uint64_t[::1] keys, int n_buckets):
    """
    Partition rows by a hash of ``keys`` into ``n_buckets`` buckets.

    All rows sharing a key value map to the same bucket (so a group never
    spans buckets). ``n_buckets`` must be a power of two in [1, 1<<20].

    Parameters
    ----------
    keys : 1-D contiguous ``uint64`` memoryview
        The (combined) group key per row.
    n_buckets : int
        Number of buckets; power of two.

    Returns
    -------
    perm : numpy.ndarray[int64]
        Row indices grouped by bucket: ``perm[offsets[b]:offsets[b+1]]`` are the
        rows of bucket ``b`` (in input order within a bucket).
    offsets : numpy.ndarray[int64]
        Length ``n_buckets + 1`` prefix-sum of bucket sizes.
    """
    cdef:
        Py_ssize_t n = keys.shape[0]
        Py_ssize_t i
        int b
        int shift
        uint64_t bk

    if n_buckets < 1 or (n_buckets & (n_buckets - 1)) != 0 or n_buckets > (1 << 20):
        raise ValueError("n_buckets must be a power of two in [1, 1<<20]")

    if n_buckets == 1:
        # Single bucket: identity order, no hashing (a >>64 shift is UB).
        return np.arange(n, dtype=np.int64), np.array([0, n], dtype=np.int64)

    # shift to keep the top log2(n_buckets) bits of the mixed key
    shift = 64
    b = n_buckets
    while b > 1:
        shift -= 1
        b >>= 1

    cdef:
        cnp.ndarray[int64_t, ndim=1] perm_arr = np.empty(n, dtype=np.int64)
        cnp.ndarray[int64_t, ndim=1] off_arr = np.zeros(n_buckets + 1, dtype=np.int64)
        cnp.ndarray[int64_t, ndim=1] cur_arr = np.empty(n_buckets, dtype=np.int64)
        cnp.ndarray[uint64_t, ndim=1] bkt_arr = np.empty(n, dtype=np.uint64)
        int64_t[::1] perm = perm_arr
        int64_t[::1] off = off_arr
        int64_t[::1] cur = cur_arr
        uint64_t[::1] bkt = bkt_arr

    with nogil:
        # Pass 1: hash each key to a bucket, histogram into off[bucket+1].
        for i in range(n):
            bk = (keys[i] * GOLDEN) >> shift
            bkt[i] = bk
            off[<Py_ssize_t>bk + 1] += 1
        # Prefix sum -> bucket start offsets.
        for b in range(n_buckets):
            off[b + 1] += off[b]
            cur[b] = off[b]
        # Pass 2: scatter row indices into their bucket slots.
        for i in range(n):
            bk = bkt[i]
            perm[cur[<Py_ssize_t>bk]] = i
            cur[<Py_ssize_t>bk] += 1

    return perm_arr, off_arr


@cython.boundscheck(False)
@cython.wraparound(False)
def partition_counts(
    const uint64_t[::1] keys,
    Py_ssize_t lo,
    Py_ssize_t hi,
    int shift,
    int64_t[::1] counts,
):
    """Add to ``counts[b]`` the rows of ``keys[lo:hi]`` that fall in bucket
    ``b`` (``(key * GOLDEN) >> shift``, as ``partition_by_key``; a shift by 64
    is made of two). Without the GIL, so row chunks are counted side by side."""
    cdef Py_ssize_t i
    with nogil:
        for i in range(lo, hi):
            counts[<Py_ssize_t>((keys[i] * GOLDEN) >> 1 >> (shift - 1))] += 1


@cython.boundscheck(False)
@cython.wraparound(False)
def scatter_hashes(
    const uint64_t[::1] h1,
    const uint64_t[::1] h2,
    Py_ssize_t lo,
    Py_ssize_t hi,
    int shift,
    int64_t[::1] cur,
    uint64_t[:, ::1] records,
):
    """Write ``(h1, h2, row)`` of the rows ``lo..hi-1`` to ``records`` at the next
    slot of their bucket (``cur[b]``, advanced; the bucket is that of ``h1`` in
    ``partition_counts``). Chunks given disjoint slots by their counts are
    scattered side by side, without the GIL; rows keep their order within a
    bucket."""
    cdef:
        Py_ssize_t i, b
    if records.shape[1] != 3:
        raise ValueError("a record is two hashes and a row")
    with nogil:
        for i in range(lo, hi):
            b = <Py_ssize_t>((h1[i] * GOLDEN) >> 1 >> (shift - 1))
            records[cur[b], 0] = h1[i]
            records[cur[b], 1] = h2[i]
            records[cur[b], 2] = <uint64_t>i
            cur[b] += 1


cdef inline uint64_t _mixed_small(uint64_t key, int shift) noexcept nogil:
    """A key of ``32 + 64 - shift`` bits as another one, in the bits from ``shift - 32``
    on: the first 32 of these are the rest of it, those above the bucket. (Times an odd
    number, so no two keys become the same.)"""
    return key * GOLDEN << (shift - 32)


cdef inline uint64_t _mixed(uint64_t key, int shift, bint wide) noexcept nogil:
    """``_mixed_small``, or a ``wide`` key of 64 bits as another one."""
    return key * GOLDEN if wide else _mixed_small(key, shift)


@cython.boundscheck(False)
@cython.wraparound(False)
def count_small_keys(
    const int64_t[::1] keys,
    int64_t least,
    Py_ssize_t lo,
    Py_ssize_t hi,
    int shift,
    int64_t[::1] counts,
    bint wide=False,
):
    """``partition_counts`` of ``keys - least``, each of which must fit 32 bits and
    those that tell the buckets apart if not ``wide``."""
    cdef:
        Py_ssize_t i
        uint64_t key, seen = 0
    if not 64 - 20 <= shift < 64 or counts.shape[0] < (<Py_ssize_t>1 << (64 - shift)):
        raise ValueError("fewer counts than buckets")
    with nogil:
        for i in range(lo, hi):
            key = <uint64_t>keys[i] - <uint64_t>least
            seen |= key
            counts[<Py_ssize_t>(_mixed(key, shift, wide) >> shift)] += 1
    if not wide and seen >> 32 >> (64 - shift):
        raise ValueError("a key has too many bits")


@cython.boundscheck(False)
@cython.wraparound(False)
def scatter_small_keys(
    const int64_t[::1] keys,
    int64_t least,
    Py_ssize_t lo,
    Py_ssize_t hi,
    int shift,
    int64_t[::1] cur,
    uint64_t[::1] records,
    bint wide=False,
):
    """``scatter_hashes`` for keys counted by ``count_small_keys``: a record is what
    the bucket does not say of ``key - least`` (some of it if ``wide``), times 2 ** 32,
    and the row."""
    cdef:
        Py_ssize_t i, b
        uint64_t key
    if records.shape[0] < keys.shape[0]:
        raise ValueError("fewer records than keys")
    with nogil:
        for i in range(lo, hi):
            key = <uint64_t>keys[i] - <uint64_t>least
            key = _mixed(key, shift, wide)
            b = <Py_ssize_t>(key >> shift)
            records[cur[b]] = key >> (shift - 32) << 32 | <uint64_t>i
            cur[b] += 1


@cython.boundscheck(False)
@cython.wraparound(False)
def factorize_small_keys(
    const uint64_t[::1] records,
    const int64_t[::1] offsets,
    Py_ssize_t first,
    Py_ssize_t last,
    int32_t[::1] codes,
    const int64_t[::1] keys=None,
):
    """Factorize the buckets ``first..last-1`` of ``scatter_small_keys``, which lie at
    ``offsets``, one after the other with one small table. With ``keys``, those of the
    rows, these are compared where records are alike (they are ``wide``).

    Returns the first row and the number of rows of each group; ``codes`` gets the
    group of each record, unless it is empty (nothing reads it)."""
    cdef:
        Py_ssize_t b, i, lo, hi, m = offsets[last] - offsets[first], room = 1024
        Py_ssize_t largest = 0, n_groups = 0
        uint64_t record, at, n_slots, held = 0, mask, slot
        int shift
        bint coded = codes.shape[0] > 0, wide = keys is not None
        uint64_t* slots = NULL
        int64_t* firsts = NULL
        int64_t* sizes = NULL
        void* to_rows
        void* to_counts
        cnp.ndarray[int64_t, ndim=1] rows, counts
    if m >= 2**31 or (coded and codes.shape[0] < records.shape[0]):
        raise ValueError("codes do not fit the records")
    if wide and keys.shape[0] < records.shape[0]:
        raise ValueError("fewer keys than records")
    for b in range(first, last):
        largest = max(largest, offsets[b + 1] - offsets[b])
    with nogil:
        while room < 2 * largest:
            room *= 2
        # A slot has a key above the number of its group from 1 on (0: free)
        slots = <uint64_t*>malloc(room * sizeof(uint64_t))
        firsts = <int64_t*>malloc(max(m, 1) * sizeof(int64_t))
        sizes = <int64_t*>malloc(max(m, 1) * sizeof(int64_t))
        if slots != NULL and firsts != NULL and sizes != NULL:
            for b in range(first, last):
                lo, hi = offsets[b], offsets[b + 1]
                n_slots, shift = 1024, 54
                while n_slots < 2 * <uint64_t>(hi - lo):
                    n_slots *= 2
                    shift -= 1
                mask = n_slots - 1
                memset(slots, 0, n_slots * sizeof(uint64_t))
                for i in range(lo, hi):
                    record = records[i]
                    at = ((record >> 32) * GOLDEN2) >> shift
                    while True:
                        slot = slots[at]
                        if slot == 0:
                            firsts[n_groups] = <int64_t>(record & 0xFFFFFFFFULL)
                            sizes[n_groups] = 1
                            n_groups += 1
                            slots[at] = record >> 32 << 32 | <uint64_t>n_groups
                            if coded:
                                codes[i] = <int32_t>(n_groups - 1)
                            break
                        if (slot ^ record) >> 32 == 0:
                            held = (slot & 0xFFFFFFFFULL) - 1
                            if not wide or (
                                keys[firsts[held]]
                                == keys[<Py_ssize_t>(record & 0xFFFFFFFFULL)]
                            ):
                                sizes[held] += 1
                                if coded:
                                    codes[i] = <int32_t>held
                                break
                        at = (at + 1) & mask
    free(slots)
    if slots == NULL or firsts == NULL or sizes == NULL:
        free(firsts)
        free(sizes)
        raise MemoryError
    rows = np.empty(n_groups, dtype=np.int64)
    counts = np.empty(n_groups, dtype=np.int64)
    to_rows = cnp.PyArray_DATA(rows)
    to_counts = cnp.PyArray_DATA(counts)
    with nogil:
        memcpy(to_rows, firsts, n_groups * sizeof(int64_t))
        memcpy(to_counts, sizes, n_groups * sizeof(int64_t))
        free(firsts)
        free(sizes)
    return rows, counts


@cython.boundscheck(False)
@cython.wraparound(False)
def codes_of_small_keys(
    const uint64_t[::1] records,
    Py_ssize_t lo,
    Py_ssize_t hi,
    const int32_t[::1] of_records,
    const int64_t[::1] of_groups,
    int64_t[::1] codes,
):
    """``codes_at_rows`` for ``factorize_small_keys``."""
    cdef Py_ssize_t i
    if min(of_records.shape[0], codes.shape[0]) < records.shape[0]:
        raise ValueError("codes do not fit the records")
    with nogil:
        for i in range(lo, hi):
            codes[<Py_ssize_t>(records[i] & 0xFFFFFFFFULL)] = of_groups[of_records[i]]


ctypedef fused dense_code_t:
    int64_t
    uint32_t
    uint16_t
    uint8_t


@cython.boundscheck(False)
@cython.wraparound(False)
def first_appearance_codes(const dense_code_t[::1] raw, Py_ssize_t space):
    """Renumber dense codes ``0..space-1`` (a negative signed code: missing,
    kept as -1) in order of first appearance, in one pass. Returns
    ``(int64 codes, number of distinct codes)``."""
    cdef:
        Py_ssize_t i, n = raw.shape[0]
        int64_t c, nxt = 0
        int64_t[::1] table = np.full(max(space, 1), -1, dtype=np.int64)
        cnp.ndarray[int64_t, ndim=1] out_arr = np.empty(n, dtype=np.int64)
        int64_t[::1] out = out_arr
    with nogil:
        for i in range(n):
            c = <int64_t>raw[i]
            if c < 0:
                out[i] = -1
                continue
            if table[c] < 0:
                table[c] = nxt
                nxt += 1
            out[i] = table[c]
    return out_arr, nxt


ctypedef fused int_key_t:
    int64_t
    int32_t
    int16_t
    int8_t
    uint32_t
    uint16_t
    uint8_t


@cython.boundscheck(False)
@cython.wraparound(False)
def nondecreasing(const int_key_t[:] a):
    """Whether ``a`` never steps down. Stops at the first step down, so an
    unsorted column costs a few rows, not a pass and a row-sized
    temporary."""
    cdef:
        Py_ssize_t i, n = a.shape[0]
        bint ok = n > 1
    with nogil:
        for i in range(1, n):
            if a[i] < a[i - 1]:
                ok = False
                break
    return ok


@cython.boundscheck(False)
@cython.wraparound(False)
def first_appearance_offset_codes(
    const int_key_t[::1] keys, int64_t kmin, Py_ssize_t space
):
    """Number int keys in ``kmin .. kmin + space - 1`` in order of first
    appearance, in one pass through a ``space``-sized table (no shifted
    int64 copy of the keys first). Returns ``(int64 codes, number of
    distinct keys, each code's first row)``: the first rows come free
    here, where a scan for them afterwards read the codes again."""
    cdef:
        Py_ssize_t i, n = keys.shape[0]
        int64_t c, nxt = 0
        int32_t[::1] table = np.full(max(space, 1), -1, dtype=np.int32)
        cnp.ndarray[int64_t, ndim=1] out_arr = np.empty(n, dtype=np.int64)
        cnp.ndarray[int64_t, ndim=1] firsts_arr = np.empty(
            min(max(space, 1), max(n, 1)), dtype=np.int64
        )
        int64_t[::1] out = out_arr
        int64_t[::1] firsts = firsts_arr
        bint ok = True
    if space >= 2**31 - 1:
        raise ValueError("code space too large")
    with nogil:
        for i in range(n):
            c = <int64_t>keys[i] - kmin
            if c < 0 or c >= space:
                ok = False
                break
            if table[c] < 0:
                table[c] = <int32_t>nxt
                firsts[nxt] = i
                nxt += 1
            out[i] = table[c]
    if not ok:
        raise ValueError("a key outside kmin .. kmin + space - 1")
    return out_arr, nxt, firsts_arr[:nxt]


@cython.boundscheck(False)
@cython.wraparound(False)
def first_row_of_codes(
    const int_key_t[::1] keys, Py_ssize_t lo, Py_ssize_t hi, int64_t kmin,
    uint32_t[::1] table
):
    """Lower ``table[key - kmin]`` to the first row with that key among rows ``lo`` to
    ``hi``. Keys below ``kmin`` are skipped; whether there were any."""
    cdef:
        Py_ssize_t i, space = table.shape[0]
        int64_t c
        bint ok = 0 <= lo and hi <= keys.shape[0], missing = False
    if not ok or keys.shape[0] >= 2**32 - 1:
        raise ValueError("rows outside the keys, or too many")
    with nogil:
        for i in range(lo, hi):
            c = <int64_t>keys[i] - kmin
            if c < 0:
                missing = True
            elif c >= space:
                ok = False
                break
            elif table[c] > i:
                table[c] = <uint32_t>i
    if not ok:
        raise ValueError("a key outside the table")
    return missing


@cython.boundscheck(False)
@cython.wraparound(False)
def codes_in_table(
    const int_key_t[::1] keys, Py_ssize_t lo, Py_ssize_t hi, int64_t kmin,
    const int64_t[::1] table, int64_t[::1] out
):
    """``out[i] = table[keys[i] - kmin]`` for rows ``lo`` to ``hi`` that
    ``first_row_of_codes`` has read, -1 for a key below ``kmin``."""
    cdef:
        Py_ssize_t i, space = table.shape[0]
        int64_t c
    if lo < 0 or hi > keys.shape[0] or hi > out.shape[0]:
        raise ValueError("rows outside the keys")
    with nogil:
        for i in range(lo, hi):
            c = <int64_t>keys[i] - kmin
            out[i] = table[c] if 0 <= c < space else -1


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
def first_appearance_stepped_codes(
    const int64_t[::1] ticks, int64_t least, int64_t step, Py_ssize_t space
):
    """Number the slots ``(ticks - least) // step`` (``0 .. space - 1``) of
    ticks on a common step in order of first appearance, in one pass (the
    quotient estimated in float64 and corrected, as ``floor_ticks``).
    Returns ``(int64 codes, number of groups, each group's first row)``,
    or None when a tick is off the step or outside the space."""
    cdef:
        Py_ssize_t i, n = ticks.shape[0]
        int64_t off, q, r, c = 0, nxt = 0
        double inv
        bint ok = True
        int32_t[::1] table = np.full(max(space, 1), -1, dtype=np.int32)
        cnp.ndarray[int64_t, ndim=1] out_arr = np.empty(n, dtype=np.int64)
        cnp.ndarray[int64_t, ndim=1] firsts_arr = np.empty(max(space, 1), dtype=np.int64)
        int64_t[::1] out = out_arr
        int64_t[::1] firsts = firsts_arr
    if step < 1 or space >= 2**31 - 1:
        raise ValueError("step or code space do not fit")
    inv = 1.0 / <double>step
    with nogil:
        for i in range(n):
            if ticks[i] < least:
                ok = False
                break
            off = ticks[i] - least
            if off < 0:
                # (past INT64_MAX: no slot)
                ok = False
                break
            q = off if step == 1 else <int64_t>(<double>off * inv)
            r = off - q * step
            while r < 0:
                q -= 1
                r += step
            while r >= step:
                q += 1
                r -= step
            if r != 0 or q < 0 or q >= space:
                ok = False
                break
            c = table[q]
            if c < 0:
                c = nxt
                table[q] = <int32_t>c
                firsts[c] = i
                nxt += 1
            out[i] = c
    if not ok:
        return None
    return out_arr, nxt, firsts_arr[:nxt]


cdef inline bint _ahead(
    int64_t va, int64_t fa, int64_t vb, int64_t fb, bint largest
) noexcept nogil:
    """Does the entry (value ``va``, first row ``fa``) come before (``vb``,
    ``fb``) in the order kept: by value (largest first, or smallest
    first), ties by first row?"""
    if va != vb:
        return va > vb if largest else va < vb
    return fa < fb


@cython.boundscheck(False)
@cython.wraparound(False)
def top_k_positions(
    const int64_t[::1] values,
    const int64_t[::1] firsts,
    Py_ssize_t k,
    bint largest,
):
    """Positions of the ``k`` entries first in the order kept: by
    ``values`` (``largest`` first, or smallest first), ties by ``firsts``
    (distinct first rows), in no order. One pass with a heap of ``k``
    whose root is the entry the kept ones would drop first, so most
    entries are turned away by one comparison (``np.partition`` of 2M
    mostly tied counts took 53 ms; a threshold, then its ties, ~6)."""
    cdef:
        Py_ssize_t n = values.shape[0], i, size = 0, j, child, parent
        int64_t tmp
        cnp.ndarray[int64_t, ndim=1] out_arr
        int64_t[::1] out
    if k < 0 or k > n or firsts.shape[0] != n:
        raise ValueError("k or firsts do not fit")
    out_arr = np.empty(k, dtype=np.int64)
    out = out_arr
    if k == 0:
        return out_arr
    with nogil:
        for i in range(n):
            if size < k:
                j = size
                size += 1
                out[j] = i
                while j > 0:
                    parent = (j - 1) >> 1
                    if _ahead(
                        values[out[parent]], firsts[out[parent]],
                        values[out[j]], firsts[out[j]], largest,
                    ):
                        tmp = out[parent]
                        out[parent] = out[j]
                        out[j] = tmp
                        j = parent
                    else:
                        break
            elif _ahead(
                values[i], firsts[i], values[out[0]], firsts[out[0]], largest
            ):
                out[0] = i
                j = 0
                while True:
                    child = 2 * j + 1
                    if child >= k:
                        break
                    if child + 1 < k and _ahead(
                        values[out[child]], firsts[out[child]],
                        values[out[child + 1]], firsts[out[child + 1]], largest,
                    ):
                        child += 1
                    if _ahead(
                        values[out[j]], firsts[out[j]],
                        values[out[child]], firsts[out[child]], largest,
                    ):
                        tmp = out[j]
                        out[j] = out[child]
                        out[child] = tmp
                        j = child
                    else:
                        break
    return out_arr


@cython.boundscheck(False)
@cython.wraparound(False)
def first_rows_in_order(const int64_t[::1] codes, int64_t[::1] out):
    """Each group's first row for codes numbered in order of first
    appearance (-1: a dropped row): code ``k`` first shows up after codes
    ``0..k-1``, so one scan that stops once every group is seen fills
    ``out``. Returns the groups found, or -1 when a code arrives out of
    that order."""
    cdef:
        Py_ssize_t i, n = codes.shape[0], n_groups = out.shape[0]
        int64_t c, nxt = 0
    if n_groups == 0:
        return 0
    with nogil:
        for i in range(n):
            c = codes[i]
            if c == nxt:
                out[nxt] = i
                nxt += 1
                if nxt == n_groups:
                    break
            elif c > nxt:
                nxt = -1
                break
    return nxt


@cython.boundscheck(False)
@cython.wraparound(False)
def grouped_int_sum(
    const int64_t[::1] codes,
    const int_key_t[::1] values,
    Py_ssize_t lo,
    Py_ssize_t hi,
    int64_t[::1] out,
    int64_t first=0,
    bint others=False,
):
    """Add ``values[lo:hi]`` into ``out`` at their rows' codes, in int64
    (exact; the caller rules out overflow). Codes must lie in
    ``0..len(out)-1``. Without the GIL, so row ranges run side by side,
    each into its own ``out``. This holds the groups from ``first`` on; the rows of
    ``others`` are left out if there may be any."""
    cdef:
        Py_ssize_t i
        uint64_t m = <uint64_t>out.shape[0]
        int64_t c
        bint bad = False
    if lo < 0 or hi > codes.shape[0] or hi > values.shape[0]:
        raise ValueError("rows do not fit the columns")
    with nogil:
        for i in range(lo, hi):
            c = codes[i] - first
            if <uint64_t>c >= m:
                if others:
                    continue
                bad = True
                break
            out[c] += <int64_t>values[i]
    if bad:
        raise ValueError("a code outside the output")


@cython.boundscheck(False)
@cython.wraparound(False)
def grouped_float_sum(
    const int64_t[::1] codes,
    const double[::1] values,
    Py_ssize_t lo,
    Py_ssize_t hi,
    double[::1] out,
    double[::1] lost,
    int64_t first=0,
    bint others=False,
):
    """As ``grouped_int_sum``, for floats, in the order of the rows. ``lost`` holds what
    rounding has added to each of ``out`` (see ``add_exactly``)."""
    cdef:
        Py_ssize_t i
        uint64_t m = <uint64_t>out.shape[0]
        int64_t c
        bint bad = False
    if lo < 0 or hi > codes.shape[0] or hi > values.shape[0]:
        raise ValueError("rows do not fit the columns")
    if lost.shape[0] != out.shape[0]:
        raise ValueError("not as many slots for the digits lost")
    with nogil:
        for i in range(lo, hi):
            c = codes[i] - first
            if <uint64_t>c >= m:
                if others:
                    continue
                bad = True
                break
            add_exactly(&out[c], &lost[c], values[i])
    if bad:
        raise ValueError("a code outside the output")


@cython.boundscheck(False)
@cython.wraparound(False)
def grouped_row_count(
    const int64_t[::1] codes,
    Py_ssize_t lo,
    Py_ssize_t hi,
    int64_t[::1] out,
    int64_t first=0,
    bint others=False,
):
    """Count rows ``lo:hi`` into ``out`` at their codes (``grouped_int_sum``
    of ones)."""
    cdef:
        Py_ssize_t i
        uint64_t m = <uint64_t>out.shape[0]
        int64_t c
        bint bad = False
    if lo < 0 or hi > codes.shape[0]:
        raise ValueError("rows do not fit the codes")
    with nogil:
        for i in range(lo, hi):
            c = codes[i] - first
            if <uint64_t>c >= m:
                if others:
                    continue
                bad = True
                break
            out[c] += 1
    if bad:
        raise ValueError("a code outside the output")


# ---------------------------------------------------------------------------
# Distinct count per run of a sorted key (q21's n_unique(l_suppkey) by the
# sorted l_orderkey). Runs are short in practice (lineitem: 1-7 rows per
# order), so each row is compared against the earlier rows of its run;
# a run longer than _RUN_PAIRWISE_MAX is copied and sorted instead. No
# whole-column sort of packed (key, value) pairs.
# ---------------------------------------------------------------------------

cdef Py_ssize_t _RUN_PAIRWISE_MAX = 32


cdef int _cmp_i8(const void* a, const void* b) noexcept nogil:
    cdef int64_t x = (<const int64_t*>a)[0]
    cdef int64_t y = (<const int64_t*>b)[0]
    return (x > y) - (x < y)


@cython.boundscheck(False)
@cython.wraparound(False)
def runs_nunique_i8(
    const int64_t[::1] vals,
    const int64_t[::1] starts,
    int64_t[::1] out,
):
    """``out[g]`` = distinct values in ``vals[starts[g]:starts[g + 1]]`` (the
    last run ends at ``len(vals)``). ``starts`` must be increasing and begin
    at 0. Raises MemoryError if a long run's scratch buffer can't be had."""
    cdef Py_ssize_t g, i, j, lo, hi, d, n = vals.shape[0]
    cdef Py_ssize_t n_runs = starts.shape[0]
    cdef Py_ssize_t cap = 0
    cdef int64_t* buf = NULL
    cdef int64_t v
    cdef bint seen, oom = False
    cdef int64_t w[8]
    cdef int dup
    cdef Py_ssize_t length
    with nogil:
        for g in range(n_runs):
            lo = starts[g]
            hi = starts[g + 1] if g + 1 < n_runs else n
            if hi - lo <= 8 and lo + 8 <= n:
                # a short run (TPC-H: an order's lines) reads a fixed
                # window of 8 values and masks those past its end: all
                # loop bounds are constants, so nothing here mispredicts
                for i in range(8):
                    w[i] = vals[lo + i]
                length = hi - lo
                d = 1
                for i in range(1, 4):
                    dup = 0
                    for j in range(i):
                        dup |= <int>(w[j] == w[i])
                    d += <int>(i < length) & (dup ^ 1)
                if length > 4:
                    for i in range(4, 8):
                        dup = 0
                        for j in range(i):
                            dup |= <int>(w[j] == w[i])
                        d += <int>(i < length) & (dup ^ 1)
                out[g] = d
                continue
            if hi - lo <= _RUN_PAIRWISE_MAX:
                # every earlier value is compared, with no early exit:
                # the exits mispredicted more than the compares cost
                d = 1
                for i in range(lo + 1, hi):
                    v = vals[i]
                    seen = False
                    for j in range(lo, i):
                        seen |= vals[j] == v
                    d += not seen
                out[g] = d
                continue
            if hi - lo > cap:
                free(buf)
                cap = hi - lo
                buf = <int64_t*>malloc(cap * sizeof(int64_t))
                if buf == NULL:
                    oom = True
                    break
            for i in range(lo, hi):
                buf[i - lo] = vals[i]
            qsort(buf, hi - lo, sizeof(int64_t), _cmp_i8)
            d = 1
            for i in range(1, hi - lo):
                if buf[i] != buf[i - 1]:
                    d += 1
            out[g] = d
        free(buf)
    if oom:
        raise MemoryError


@cython.boundscheck(False)
@cython.wraparound(False)
def sorted_run_starts_i8(const int64_t[::1] keys, int64_t[::1] out):
    """Write the start of each run of equal keys to ``out`` and return the
    run count, or -1 if ``keys`` is not non-decreasing. One pass, in place
    of a sortedness check plus a boundary mask and ``flatnonzero``."""
    cdef Py_ssize_t i, n = keys.shape[0], m = 0
    cdef bint bad = False
    if n == 0:
        return 0
    with nogil:
        out[0] = 0
        m = 1
        # no branch on the key change (run lengths are irregular, so it
        # mispredicted about once per run); ``out[m]`` is always in bounds
        # as ``m <= i``
        for i in range(1, n):
            out[m] = i
            m += keys[i] != keys[i - 1]
            bad |= keys[i] < keys[i - 1]
    return -1 if bad else m


cdef enum:
    RUN_BLOCK = 1024
    MOST_KEYS = 64

# A key column: whole numbers, or with ``text`` where its strings begin and end
cdef struct KeyColumn:
    const int64_t* whole
    const uint8_t* text


cdef void _mark_new_text(
    KeyColumn column, Py_ssize_t at, Py_ssize_t first, Py_ssize_t size, uint8_t* new
) noexcept nogil:
    cdef:
        Py_ssize_t k
        int64_t begin, end, length
    for k in range(first, size):
        if new[k]:
            continue
        begin = column.whole[at + k]
        end = column.whole[at + k + 1]
        length = end - begin
        if length != begin - column.whole[at + k - 1]:
            new[k] = 1
        elif length:
            new[k] = memcmp(
                column.text + begin, column.text + begin - length, length
            ) != 0


@cython.boundscheck(False)
@cython.wraparound(False)
def key_run_starts(
    list ints, list strings, Py_ssize_t lo, Py_ssize_t hi, int64_t[::1] out
):
    """Write the rows in ``lo:hi`` whose key is not that of the row before, and row
    0, to ``out``; returns how many. The key columns are ``ints`` (int64) and
    ``strings`` (int64 offsets, the bytes)."""
    cdef:
        Py_ssize_t k, first, size, at, n_found = 0
        int c, n_ints = len(ints), n_columns = len(ints) + len(strings)
        uint8_t[RUN_BLOCK] new
        KeyColumn[MOST_KEYS] columns
        const int64_t* values
        const int64_t[::1] whole
        const uint8_t[::1] data
    if not 0 <= lo <= hi or out.shape[0] < hi - lo or n_columns > MOST_KEYS:
        raise ValueError("the rows or columns do not fit")
    if lo == hi:
        return 0
    # (the lists keep the arrays alive)
    for c, whole in enumerate(ints):
        if whole.shape[0] < hi:
            raise ValueError("a key column is too short")
        columns[c].whole = &whole[0]
        columns[c].text = NULL
    for c, (whole, data) in enumerate(strings, n_ints):
        if whole.shape[0] <= hi:
            raise ValueError("a key column is too short")
        columns[c].whole = &whole[0]
        columns[c].text = &data[0] if data.shape[0] else NULL
    with nogil:
        for at in range(lo, hi, 1024):  # (RUN_BLOCK)
            size = min(<Py_ssize_t>RUN_BLOCK, hi - at)
            memset(new, 0, size)
            first = at == 0
            if first:
                new[0] = 1
            for c in range(n_ints):
                values = columns[c].whole + at
                for k in range(first, size):
                    new[k] |= values[k] != values[k - 1]
            for c in range(n_ints, n_columns):
                _mark_new_text(columns[c], at, first, size, new)
            for k in range(size):
                # (no branch: ``n_found`` is at most ``at + k - lo``)
                out[n_found] = at + k
                n_found += new[k]
    return n_found


@cython.boundscheck(False)
@cython.wraparound(False)
def codes_of_runs(
    const int64_t[::1] codes,
    const int64_t[::1] starts,
    Py_ssize_t lo,
    Py_ssize_t hi,
    int64_t[::1] out,
):
    """Give the rows of the runs ``lo:hi``, which begin at ``starts``, their
    ``codes``; the last run ends with ``out``."""
    cdef:
        Py_ssize_t i, k, end, n = out.shape[0], n_runs = starts.shape[0]
    if not 0 <= lo <= hi <= n_runs or codes.shape[0] != n_runs:
        raise ValueError("no such runs")
    with nogil:
        for i in range(lo, hi):
            end = starts[i + 1] if i + 1 < n_runs else n
            if not 0 <= starts[i] <= end <= n:
                with gil:
                    raise ValueError("the runs do not lie in order")
            for k in range(starts[i], end):
                out[k] = codes[i]


@cython.boundscheck(False)
@cython.wraparound(False)
def masked_run_sums(
    const int_key_t[::1] keys,
    const uint8_t[::1] mask,
    const int64_t[::1] values,
    Py_ssize_t lo,
    Py_ssize_t hi,
    int64_t[::1] reps,
    int64_t[::1] sizes,
    int64_t[::1] sums,
):
    """The runs of a sorted key over the rows ``lo .. hi`` that ``mask``
    keeps, in one pass and without gathering them: each run's first kept
    row (``reps``), its kept rows (``sizes``) and the sum of ``values``
    there (``sums``; empty ``values``: no sums). Returns the number of
    runs, or -1 when the key steps down at a kept row or the runs outgrow
    the outputs."""
    cdef Py_ssize_t i, m = 0, room = reps.shape[0]
    cdef bint started = False, bad = False, summed = values.shape[0] > 0
    cdef int_key_t k, prev = 0
    if (
        lo < 0
        or hi > keys.shape[0]
        or hi > mask.shape[0]
        or (summed and hi > values.shape[0])
        or sizes.shape[0] < room
        or sums.shape[0] < room
    ):
        raise ValueError("rows outside the columns or outputs of unequal size")
    with nogil:
        for i in range(lo, hi):
            if not mask[i]:
                continue
            k = keys[i]
            if not started or k != prev:
                if (started and k < prev) or m == room:
                    bad = True
                    break
                reps[m] = i
                sizes[m] = 0
                sums[m] = 0
                m += 1
                prev = k
                started = True
            sizes[m - 1] += 1
            if summed:
                sums[m - 1] += values[i]
    return -1 if bad else m


@cython.boundscheck(False)
@cython.wraparound(False)
def sorted_run_starts_rows_i8(
    const int64_t[::1] keys,
    const Py_ssize_t[::1] rows,
    Py_ssize_t lo,
    Py_ssize_t hi,
    int64_t[::1] out,
):
    """``sorted_run_starts_i8`` over ``keys[rows[lo:hi]]``, read through
    ``rows`` (the gathered keys never exist as an array)."""
    cdef Py_ssize_t i, n = hi - lo, m = 0
    cdef bint bad = False
    cdef int64_t k, prev
    if n <= 0:
        return 0
    with nogil:
        out[0] = 0
        m = 1
        prev = keys[rows[lo]]
        for i in range(1, n):
            k = keys[rows[lo + i]]
            out[m] = i
            m += k != prev
            bad |= k < prev
            prev = k
    return -1 if bad else m


@cython.boundscheck(False)
@cython.wraparound(False)
def runs_nunique_rows_i8(
    const int64_t[::1] vals,
    const Py_ssize_t[::1] rows,
    Py_ssize_t lo,
    Py_ssize_t hi,
    const int64_t[::1] starts,
    int64_t[::1] out,
):
    """``runs_nunique_i8`` over ``vals[rows[lo:hi]]``, read through
    ``rows``: each run is gathered into a small buffer and counted there."""
    cdef Py_ssize_t g, i, j, a, b, d, n = hi - lo
    cdef Py_ssize_t n_runs = starts.shape[0]
    cdef Py_ssize_t cap = 0
    cdef int64_t* buf = NULL
    cdef bint seen, oom = False
    cdef int64_t w[32]
    cdef int dup
    cdef Py_ssize_t length
    with nogil:
        for g in range(n_runs):
            a = starts[g]
            b = starts[g + 1] if g + 1 < n_runs else n
            length = b - a
            if length <= 8:
                for i in range(length):
                    w[i] = vals[rows[lo + a + i]]
                for i in range(length, 8):
                    w[i] = 0  # masked below
                d = 1
                for i in range(1, 4):
                    dup = 0
                    for j in range(i):
                        dup |= <int>(w[j] == w[i])
                    d += <int>(i < length) & (dup ^ 1)
                if length > 4:
                    for i in range(4, 8):
                        dup = 0
                        for j in range(i):
                            dup |= <int>(w[j] == w[i])
                        d += <int>(i < length) & (dup ^ 1)
                out[g] = d
                continue
            if length <= _RUN_PAIRWISE_MAX:
                for i in range(length):
                    w[i] = vals[rows[lo + a + i]]
                d = 1
                for i in range(1, length):
                    seen = False
                    for j in range(i):
                        seen |= w[j] == w[i]
                    d += not seen
                out[g] = d
                continue
            if length > cap:
                free(buf)
                cap = length
                buf = <int64_t*>malloc(cap * sizeof(int64_t))
                if buf == NULL:
                    oom = True
                    break
            for i in range(length):
                buf[i] = vals[rows[lo + a + i]]
            qsort(buf, length, sizeof(int64_t), _cmp_i8)
            d = 1
            for i in range(1, length):
                if buf[i] != buf[i - 1]:
                    d += 1
            out[g] = d
        free(buf)
    if oom:
        raise MemoryError


cdef int64_t* _grow_rows(int64_t* rows, int64_t new_cap) noexcept nogil:
    """``realloc`` of an int64 buffer to ``new_cap`` entries; NULL (and the
    old buffer freed) when out of memory."""
    cdef int64_t* grown = <int64_t*>realloc(rows, new_cap * sizeof(int64_t))
    if grown == NULL:
        free(rows)
    return grown


cdef int64_t* _grow_key_table(int64_t* table, uint64_t cap, int shift) noexcept nogil:
    """Move the (key, rank) slots of a ``cap``-slot table of
    ``factorize_part_i8`` into one twice as large; frees the old one. NULL
    (and the old table freed) when out of memory."""
    cdef uint64_t j, slot, new_cap = cap << 1, new_mask = new_cap - 1
    cdef int new_shift = shift - 1
    cdef int64_t key
    cdef int64_t* grown = <int64_t*>malloc(2 * new_cap * sizeof(int64_t))
    if grown == NULL:
        free(table)
        return NULL
    memset(grown, 0xFF, 2 * new_cap * sizeof(int64_t))
    for j in range(cap):
        if table[2 * j + 1] == -1:
            continue
        key = table[2 * j]
        slot = (<uint64_t>key * GOLDEN2) >> new_shift
        while grown[2 * slot + 1] != -1:
            slot = (slot + 1) & new_mask
        grown[2 * slot] = key
        grown[2 * slot + 1] = table[2 * j + 1]
    free(table)
    return grown


@cython.boundscheck(False)
@cython.wraparound(False)
def factorize_part_i8(
    const int64_t[::1] keys,
    Py_ssize_t part,
    Py_ssize_t n_parts,
    int64_t[::1] codes,
    const int64_t[::1] starts=None,
    Py_ssize_t n_rows=0,
):
    """Factorize the keys of one part: a key belongs to part ``hash(key) *
    n_parts >> 32``, so ``n_parts`` calls, one per thread, cover every row
    and never write the same element of ``codes``. Each of the part's rows
    gets the rank of its key among the part's distinct keys, in order of
    first appearance; returns the row where each of those keys first
    appears (increasing) and how many rows hold it. ``merge_ranks_of_run``
    and ``remap_rows_i8`` then turn the ranks into codes over all the
    parts. Where each key stands for a run of equal ones among ``n_rows`` rows,
    ``starts`` is where the runs start, and the rows of the runs are counted."""
    cdef Py_ssize_t i, n = keys.shape[0]
    cdef uint64_t parts = <uint64_t>n_parts, want = <uint64_t>part
    cdef uint64_t h, slot, cap = 4096, mask
    cdef int shift = 52  # 64 - log2(cap)
    cdef int64_t key, n_unique = 0, firsts_cap = 4096
    cdef int64_t* table = NULL
    cdef int64_t* firsts = NULL
    cdef int64_t* sizes = NULL
    cdef bint oom = False
    cdef cnp.ndarray[int64_t, ndim=1] out, out_sizes
    cdef bint runs = starts is not None
    cdef int64_t rows = 1
    if codes.shape[0] < n:
        raise ValueError("codes is shorter than keys")
    if runs and starts.shape[0] != n:
        raise ValueError("a start for each run is needed")
    if n_parts < 1 or part < 0 or part >= n_parts:
        raise ValueError("part outside the parts")
    with nogil:
        # the table grows with the part's distinct keys (at most half
        # full), not with its rows, so few distinct keys stay in cache.
        # slot j: table[2j] the key, table[2j + 1] its rank (-1 = empty)
        table = <int64_t*>malloc(2 * cap * sizeof(int64_t))
        firsts = <int64_t*>malloc(firsts_cap * sizeof(int64_t))
        sizes = <int64_t*>malloc(firsts_cap * sizeof(int64_t))
        if table == NULL or firsts == NULL or sizes == NULL:
            oom = True
        else:
            memset(table, 0xFF, 2 * cap * sizeof(int64_t))
            mask = cap - 1
            for i in range(n):
                key = keys[i]
                h = ((<uint64_t>key * GOLDEN) >> 32) * parts >> 32
                if h != want:
                    continue
                if runs:
                    rows = (starts[i + 1] if i + 1 < n else n_rows) - starts[i]
                # (the low bits: the high ones chose the part)
                slot = (<uint64_t>key * GOLDEN2) >> shift
                while table[2 * slot + 1] != -1 and table[2 * slot] != key:
                    slot = (slot + 1) & mask
                if table[2 * slot + 1] == -1:
                    table[2 * slot] = key
                    table[2 * slot + 1] = n_unique
                    if n_unique == firsts_cap:
                        firsts_cap *= 2
                        firsts = _grow_rows(firsts, firsts_cap)
                        sizes = _grow_rows(sizes, firsts_cap)
                        if firsts == NULL or sizes == NULL:
                            oom = True
                            break
                    firsts[n_unique] = i
                    sizes[n_unique] = rows
                    codes[i] = n_unique
                    n_unique += 1
                    if <uint64_t>(2 * n_unique) > cap:
                        table = _grow_key_table(table, cap, shift)
                        if table == NULL:
                            oom = True
                            break
                        cap <<= 1
                        shift -= 1
                        mask = cap - 1
                else:
                    codes[i] = table[2 * slot + 1]
                    sizes[codes[i]] += rows
    if oom:
        free(table)
        free(firsts)
        free(sizes)
        raise MemoryError
    out = np.empty(n_unique, dtype=np.int64)
    out_sizes = np.empty(n_unique, dtype=np.int64)
    for i in range(n_unique):
        out[i] = firsts[i]
        out_sizes[i] = sizes[i]
    free(table)
    free(firsts)
    free(sizes)
    return out, out_sizes


cdef bint _bounds_fit(const int64_t[::1] bounds, Py_ssize_t limit):
    """Do ``bounds`` start at 0 or later, never step down and end by
    ``limit``? (Kernels index by them without further checks.)"""
    cdef Py_ssize_t p, m = bounds.shape[0]
    if m < 1 or bounds[0] < 0 or bounds[m - 1] > limit:
        return False
    for p in range(1, m):
        if bounds[p] < bounds[p - 1]:
            return False
    return True


@cython.boundscheck(False)
@cython.wraparound(False)
def merge_ranks_of_run(
    const int64_t[::1] rows,
    const int64_t[::1] bounds,
    int64_t[::1] ranks,
    Py_ssize_t run,
):
    """``merge_ranks`` for the entries of run ``run`` alone, so that each
    thread ranks its own run: an entry's rank is its place in its run plus,
    for every other run, how many of that run's entries are smaller (a walk
    along that run, as the entries increase)."""
    cdef:
        Py_ssize_t n_runs = bounds.shape[0] - 1, q, j, at, stop, smaller
        int64_t lo, hi
    if (
        run < 0
        or run >= n_runs
        or ranks.shape[0] < rows.shape[0]
        or not _bounds_fit(bounds, rows.shape[0])
    ):
        raise ValueError("bounds do not fit the rows")
    lo = bounds[run]
    hi = bounds[run + 1]
    with nogil:
        for j in range(lo, hi):
            ranks[j] = j - lo
        for q in range(n_runs):
            if q == run:
                continue
            at = bounds[q]
            stop = bounds[q + 1]
            j = lo
            # a branch-free merge walk (the two runs interleave at random):
            # an entry takes the count when the walk moves past it
            while j < hi and at < stop:
                smaller = rows[at] < rows[j]
                ranks[j] += (1 - smaller) * (at - bounds[q])
                at += smaller
                j += 1 - smaller
            for j in range(j, hi):
                ranks[j] += stop - bounds[q]


@cython.boundscheck(False)
@cython.wraparound(False)
def remap_rows_i8(
    const int64_t[::1] keys,
    Py_ssize_t start,
    Py_ssize_t stop,
    int64_t[::1] codes,
    const int64_t[::1] ranks,
    const int64_t[::1] bounds,
):
    """``remap_part_i8`` for the rows ``start:stop`` of every part at once:
    a row of part ``p`` (its key's hash, as in ``factorize_part_i8``) takes
    ``ranks[bounds[p] + codes[i]]``. Threads split the rows rather than the
    parts, so each reads its share of the keys only."""
    cdef Py_ssize_t i, n = keys.shape[0], n_parts = bounds.shape[0] - 1
    cdef uint64_t parts = <uint64_t>n_parts, h
    cdef int64_t at
    cdef bint bad = False
    if (
        codes.shape[0] < n
        or start < 0
        or stop > n
        or n_parts < 1
        or not _bounds_fit(bounds, ranks.shape[0])
    ):
        raise ValueError("rows, codes, ranks and bounds do not fit")
    with nogil:
        for i in range(start, stop):
            h = ((<uint64_t>keys[i] * GOLDEN) >> 32) * parts >> 32
            at = bounds[h] + codes[i]
            if codes[i] < 0 or at >= bounds[h + 1]:
                bad = True
                break
            codes[i] = ranks[at]
    if bad:
        raise IndexError("rank outside the part's distinct keys")


@cython.boundscheck(False)
@cython.wraparound(False)
def pairs_nunique_part(
    const int64_t[::1] gid,
    const int64_t[::1] vals,
    const uint8_t[::1] keep,
    int64_t k,
    Py_ssize_t part,
    Py_ssize_t n_parts,
    int64_t[::1] out,
):
    """Distinct ``vals`` (codes in ``0..k-1``) per group for the groups of
    one part: a group belongs to part ``hash(group) * n_parts >> 32``, so
    the parts' writes into ``out`` (zeros on entry) never overlap and
    ``n_parts`` calls, one per thread, count every group. ``keep`` (or
    None) masks rows out. The part's (group, value) pairs go into one
    open-addressing set sized for its rows."""
    cdef Py_ssize_t i, n = gid.shape[0], owned = 0
    cdef bint masked = keep is not None
    cdef uint64_t parts = <uint64_t>n_parts, want = <uint64_t>part
    cdef uint64_t h, slot, cap = 16, mask
    cdef int shift = 60
    cdef int64_t pair
    cdef int64_t* table = NULL
    cdef bint oom = False, bad = False
    cdef Py_ssize_t n_groups = out.shape[0]
    if vals.shape[0] != n or (masked and keep.shape[0] != n):
        raise ValueError("columns must agree in length")
    if n_parts < 1 or part < 0 or part >= n_parts:
        raise ValueError("part outside the parts")
    with nogil:
        for i in range(n):
            h = ((<uint64_t>gid[i] * GOLDEN) >> 32) * parts >> 32
            owned += <Py_ssize_t>(h == want)
        while cap < 2 * <uint64_t>owned:
            cap <<= 1
            shift -= 1
        mask = cap - 1
        table = <int64_t*>malloc(cap * sizeof(int64_t))
        if table == NULL:
            oom = True
        else:
            memset(table, 0xFF, cap * sizeof(int64_t))  # every slot -1
            for i in range(n):
                h = ((<uint64_t>gid[i] * GOLDEN) >> 32) * parts >> 32
                if h != want or (masked and not keep[i]):
                    continue
                if <uint64_t>gid[i] >= <uint64_t>n_groups or vals[i] < 0:
                    # (a negative value would read as an empty slot)
                    bad = True
                    break
                pair = gid[i] * k + vals[i]
                slot = (<uint64_t>pair * GOLDEN) >> shift
                while table[slot] != -1 and table[slot] != pair:
                    slot = (slot + 1) & mask
                if table[slot] == -1:
                    table[slot] = pair
                    out[gid[i]] += 1
            free(table)
    if oom:
        raise MemoryError
    if bad:
        raise IndexError("group or value code out of range")


cdef int64_t* _grow_pair_set(int64_t* table, uint64_t cap, int shift) noexcept nogil:
    """Move the (group, value) pairs of a ``cap``-slot set into one twice as
    large (slots by the same hash as ``pairs_nunique_run``); frees the old
    set. NULL (and the old set freed) when out of memory."""
    cdef uint64_t j, h, slot, new_cap = cap << 1, new_mask = new_cap - 1
    cdef int new_shift = shift - 1
    cdef int64_t g, v
    cdef int64_t* grown = <int64_t*>malloc(2 * new_cap * sizeof(int64_t))
    if grown == NULL:
        free(table)
        return NULL
    memset(grown, 0xFF, 2 * new_cap * sizeof(int64_t))
    for j in range(cap):
        g = table[2 * j]
        if g == -1:
            continue
        v = table[2 * j + 1]
        h = ((<uint64_t>g * GOLDEN) ^ (<uint64_t>v * GOLDEN2)) * GOLDEN
        slot = (h * GOLDEN2) >> new_shift
        while grown[2 * slot] != -1:
            slot = (slot + 1) & new_mask
        grown[2 * slot] = g
        grown[2 * slot + 1] = v
    free(table)
    return grown


cdef inline uint64_t _pair_hash(int64_t g, int64_t v) noexcept nogil:
    return ((<uint64_t>g * GOLDEN) ^ (<uint64_t>v * GOLDEN2)) * GOLDEN


@cython.boundscheck(False)
@cython.wraparound(False)
def pair_bucket_counts(
    const int64_t[::1] gid,
    const int64_t[::1] vals,
    const uint8_t[::1] keep,
    Py_ssize_t start,
    Py_ssize_t stop,
    int shift,
    int64_t[::1] counts,
):
    """Add to ``counts[b]`` the (group, value) pairs of rows ``start:stop``
    whose hash's top bits (``hash >> shift``) are ``b``; ``keep`` (or None)
    masks rows out. Threads take row ranges, each with its own ``counts``
    (see ``pair_bucket_scatter``)."""
    cdef Py_ssize_t i, n = gid.shape[0]
    cdef bint masked = keep is not None
    cdef uint64_t b, n_buckets = <uint64_t>counts.shape[0]
    if vals.shape[0] != n or (masked and keep.shape[0] != n):
        raise ValueError("columns must agree in length")
    if start < 0 or stop > n or shift < 1 or shift > 63:
        raise ValueError("rows or buckets out of range")
    if (<uint64_t>1 << (64 - shift)) > n_buckets:
        raise ValueError("counts has fewer slots than buckets")
    with nogil:
        for i in range(start, stop):
            if masked and not keep[i]:
                continue
            b = _pair_hash(gid[i], vals[i]) >> shift
            counts[b] += 1


@cython.boundscheck(False)
@cython.wraparound(False)
def pair_bucket_scatter(
    const int64_t[::1] gid,
    const int64_t[::1] vals,
    const uint8_t[::1] keep,
    Py_ssize_t start,
    Py_ssize_t stop,
    int shift,
    int64_t[::1] at,
    int64_t[::1] pairs,
):
    """Write the (group, value) pairs of rows ``start:stop`` into their
    hash bucket's stretch of ``pairs`` (group and value side by side): the
    next pair of bucket ``b`` goes to pair slot ``at[b]``, which moves on
    (a thread's own starts, from every range's ``pair_bucket_counts``). A
    bucket's pairs then lie together for one thread to count, in a set
    small enough for the cache, where each thread read every row and kept
    its share. False (and the rest not written) at a pair past the end."""
    cdef Py_ssize_t i, n = gid.shape[0], room = pairs.shape[0] // 2
    cdef bint masked = keep is not None
    cdef uint64_t b
    cdef int64_t k, g, v
    cdef bint ok = True
    if vals.shape[0] != n or (masked and keep.shape[0] != n):
        raise ValueError("columns must agree in length")
    if start < 0 or stop > n or shift < 1 or shift > 63:
        raise ValueError("rows or buckets out of range")
    if (<uint64_t>1 << (64 - shift)) > <uint64_t>at.shape[0]:
        raise ValueError("at has fewer slots than buckets")
    with nogil:
        for i in range(start, stop):
            if masked and not keep[i]:
                continue
            g = gid[i]
            v = vals[i]
            b = _pair_hash(g, v) >> shift
            k = at[b]
            if k < 0 or k >= room:
                ok = False
                break
            pairs[2 * k] = g
            pairs[2 * k + 1] = v
            at[b] = k + 1
    return ok


@cython.boundscheck(False)
@cython.wraparound(False)
def pairs_nunique_run(
    const int64_t[::1] pairs,
    Py_ssize_t start,
    Py_ssize_t stop,
    int64_t[::1] out,
):
    """Add to ``out[g]`` the distinct values of group ``g`` among the pairs
    ``start:stop`` of ``pairs`` (group and value side by side; one bucket
    of ``pair_bucket_scatter``, where equal pairs fall in the same
    bucket). An open-addressing set of both words that grows with the
    pairs, kept at most half full; a slot is free while its group word is
    -1."""
    cdef Py_ssize_t i, n = pairs.shape[0] // 2, n_groups = out.shape[0]
    cdef uint64_t h, slot, cap = 1024, mask, filled = 0
    cdef int shift = 54  # 64 - log2(cap)
    cdef int64_t g, v
    cdef int64_t* table = NULL
    cdef bint oom = False, bad = False
    if start < 0 or stop > n:
        raise ValueError("pairs out of range")
    if stop <= start:
        return
    with nogil:
        while 2 * <uint64_t>(stop - start) > cap * 8 and shift > 20:
            # start near the size it will need (a set at most half full
            # of at most the bucket's pairs; distinct ones are fewer)
            cap <<= 1
            shift -= 1
        table = <int64_t*>malloc(2 * cap * sizeof(int64_t))
        if table == NULL:
            oom = True
        else:
            memset(table, 0xFF, 2 * cap * sizeof(int64_t))
            mask = cap - 1
            for i in range(start, stop):
                g = pairs[2 * i]
                v = pairs[2 * i + 1]
                if <uint64_t>g >= <uint64_t>n_groups:
                    bad = True
                    break
                h = _pair_hash(g, v)
                slot = (h * GOLDEN2) >> shift
                while table[2 * slot] != -1 and (
                    table[2 * slot] != g or table[2 * slot + 1] != v
                ):
                    slot = (slot + 1) & mask
                if table[2 * slot] == -1:
                    table[2 * slot] = g
                    table[2 * slot + 1] = v
                    out[g] += 1
                    filled += 1
                    if 2 * filled > cap:
                        table = _grow_pair_set(table, cap, shift)
                        if table == NULL:
                            oom = True
                            break
                        cap <<= 1
                        shift -= 1
                        mask = cap - 1
            free(table)
    if oom:
        raise MemoryError
    if bad:
        raise IndexError("group out of range")


cdef int64_t* _grow_value_set(
    int64_t* table, uint64_t cap, int shift, int64_t free_mark
) noexcept nogil:
    """Move the values of a ``cap``-slot set into one twice as large (slots
    by the same hash as ``values_nunique_raw_part``); frees the old set.
    NULL (and the old set freed) when out of memory."""
    cdef uint64_t j, slot, new_cap = cap << 1, new_mask = new_cap - 1
    cdef int new_shift = shift - 1
    cdef int64_t v
    cdef int64_t* grown = <int64_t*>malloc(new_cap * sizeof(int64_t))
    if grown == NULL:
        free(table)
        return NULL
    for j in range(new_cap):
        grown[j] = free_mark
    for j in range(cap):
        v = table[j]
        if v == free_mark:
            continue
        slot = ((<uint64_t>v * GOLDEN) * GOLDEN2) >> new_shift
        while grown[slot] != free_mark:
            slot = (slot + 1) & new_mask
        grown[slot] = v
    free(table)
    return grown


@cython.boundscheck(False)
@cython.wraparound(False)
def values_nunique_raw_part(
    const int64_t[::1] vals,
    const uint8_t[::1] keep,
    Py_ssize_t part,
    Py_ssize_t n_parts,
):
    """Distinct raw 64-bit ``vals`` of one part: a value belongs to part
    ``hash(value) * n_parts >> 32``, so every value is counted by exactly
    one of the ``n_parts`` calls and the caller adds their counts (a whole
    column's ``n_unique`` on as many threads as parts; pandas' hash table
    is serial). ``keep`` (or None) masks rows out. The part's values go
    into an open-addressing set that grows with them, kept at most half
    full; one value stands for a free slot and is counted aside."""
    cdef Py_ssize_t i, n = vals.shape[0]
    cdef bint masked = keep is not None
    cdef uint64_t parts = <uint64_t>n_parts, want = <uint64_t>part
    cdef uint64_t h, slot, cap = 4096, mask, filled = 0
    cdef int shift = 52  # 64 - log2(cap)
    cdef int64_t v, free_mark = INT64_MIN
    cdef int64_t* table = NULL
    cdef bint oom = False, saw_mark = False
    if masked and keep.shape[0] != n:
        raise ValueError("columns must agree in length")
    if n_parts < 1 or part < 0 or part >= n_parts:
        raise ValueError("part outside the parts")
    with nogil:
        table = <int64_t*>malloc(cap * sizeof(int64_t))
        if table == NULL:
            oom = True
        else:
            for i in range(<Py_ssize_t>cap):
                table[i] = free_mark
            mask = cap - 1
            for i in range(n):
                v = vals[i]
                h = <uint64_t>v * GOLDEN
                if ((h >> 32) * parts >> 32) != want or (masked and not keep[i]):
                    continue
                if v == free_mark:
                    saw_mark = True
                    continue
                # low bits pick the slot (the high ones picked the part)
                slot = (h * GOLDEN2) >> shift
                while table[slot] != free_mark and table[slot] != v:
                    slot = (slot + 1) & mask
                if table[slot] == free_mark:
                    table[slot] = v
                    filled += 1
                    if 2 * filled > cap:
                        table = _grow_value_set(table, cap, shift, free_mark)
                        if table == NULL:
                            oom = True
                            break
                        cap <<= 1
                        shift -= 1
                        mask = cap - 1
            free(table)
    if oom:
        raise MemoryError
    return <int64_t>filled + saw_mark


cdef uint64_t* _grow_hash_pair_set(
    uint64_t* table, uint64_t cap, int shift
) noexcept nogil:
    """Move the pairs of a ``cap``-slot set of ``hash_pairs_distinct_part``
    into one twice as large; frees the old set. NULL (and the old set
    freed) when out of memory."""
    cdef uint64_t j, slot, a, b, new_cap = cap << 1, new_mask = new_cap - 1
    cdef int new_shift = shift - 1
    cdef uint64_t* grown = <uint64_t*>malloc(2 * new_cap * sizeof(uint64_t))
    if grown == NULL:
        free(table)
        return NULL
    memset(grown, 0, 2 * new_cap * sizeof(uint64_t))
    for j in range(cap):
        a = table[2 * j]
        if a == 0:
            continue
        b = table[2 * j + 1]
        slot = ((a ^ b) * GOLDEN) >> new_shift
        while grown[2 * slot] != 0:
            slot = (slot + 1) & new_mask
        grown[2 * slot] = a
        grown[2 * slot + 1] = b
    free(table)
    return grown


@cython.boundscheck(False)
@cython.wraparound(False)
def hash_pairs_distinct_part(
    const uint64_t[::1] acc,
    const uint64_t[::1] acc2,
    Py_ssize_t part,
    Py_ssize_t n_parts,
):
    """Distinct 128-bit row hashes ``(acc, acc2)`` (``_combined_key_hash``,
    which the group-by takes as exact) of one part: a hash belongs to part
    ``acc * n_parts >> 64`` (its top bits), so every hash is counted by
    exactly one of the ``n_parts`` calls and the caller adds the counts.
    The set marks a free slot by a first word of 0; a hash whose first
    word is 0 is stored as 1 (the hash is then taken as 127 bits)."""
    cdef Py_ssize_t i, n = acc.shape[0]
    cdef uint64_t parts = <uint64_t>n_parts, want = <uint64_t>part
    cdef uint64_t a, b, slot, cap = 4096, mask, filled = 0
    cdef int shift = 52  # 64 - log2(cap)
    cdef uint64_t* table = NULL
    cdef bint oom = False
    if acc2.shape[0] != n:
        raise ValueError("columns must agree in length")
    if n_parts < 1 or part < 0 or part >= n_parts:
        raise ValueError("part outside the parts")
    with nogil:
        table = <uint64_t*>malloc(2 * cap * sizeof(uint64_t))
        if table == NULL:
            oom = True
        else:
            memset(table, 0, 2 * cap * sizeof(uint64_t))
            mask = cap - 1
            for i in range(n):
                a = acc[i]
                if ((a >> 32) * parts >> 32) != want:
                    continue
                if a == 0:
                    a = 1
                b = acc2[i]
                slot = ((a ^ b) * GOLDEN) >> shift
                while table[2 * slot] != 0 and (
                    table[2 * slot] != a or table[2 * slot + 1] != b
                ):
                    slot = (slot + 1) & mask
                if table[2 * slot] == 0:
                    table[2 * slot] = a
                    table[2 * slot + 1] = b
                    filled += 1
                    if 2 * filled > cap:
                        table = _grow_hash_pair_set(table, cap, shift)
                        if table == NULL:
                            oom = True
                            break
                        cap <<= 1
                        shift -= 1
                        mask = cap - 1
            free(table)
    if oom:
        raise MemoryError
    return <int64_t>filled


@cython.boundscheck(False)
@cython.wraparound(False)
def runs_nunique_keep_i8(
    const int64_t[::1] keys,
    const int64_t[::1] vals,
    const Py_ssize_t[::1] rows,
    Py_ssize_t lo,
    Py_ssize_t hi,
    int op,
    int64_t bound,
    int64_t[::1] out_keys,
    int64_t[::1] out_counts,
):
    """Group by a sorted key, count distinct values, keep the groups that
    pass a test on the count: all in one pass that writes only the kept
    groups.

    The rows are ``rows[lo:hi]`` (positions in ``keys`` and ``vals``), or
    ``lo:hi`` themselves when ``rows`` is None. Each run of equal keys is a
    group; its distinct ``vals`` are counted (pairwise within short runs,
    sorted otherwise) and compared with ``bound`` (``op``: 0 ``<``, 1
    ``<=``, 2 ``>``, 3 ``>=``, 4 ``==``, 5 ``!=``). A kept group's key goes
    to ``out_keys`` and, unless ``out_counts`` is None, its count there;
    both need room for one entry per row. Returns the number of kept
    groups, or -1 when a key is smaller than the one before it."""
    cdef Py_ssize_t i, j, m = 0, pos = lo, end, length, d
    cdef Py_ssize_t cap = 0
    cdef bint through = rows is not None
    cdef bint counted = out_counts is not None
    cdef bint seen, keep, oom = False, unsorted = False, bad = False
    cdef int64_t key, nxt
    cdef Py_ssize_t r
    cdef size_t n_source = <size_t>keys.shape[0]
    cdef int64_t w[32]
    cdef int64_t* buf = NULL
    if op < 0 or op > 5:
        raise ValueError("unknown comparison")
    if lo < 0 or hi > (rows.shape[0] if through else keys.shape[0]):
        raise ValueError("rows outside the columns")
    if vals.shape[0] != keys.shape[0]:
        raise ValueError("columns must agree in length")
    if out_keys.shape[0] < hi - lo or (counted and out_counts.shape[0] < hi - lo):
        raise ValueError("out is too short")
    with nogil:
        while pos < hi:
            # (every row is read here before its value is: a row outside
            # the columns stops the pass)
            if through:
                r = rows[pos]
                if <size_t>r >= n_source:
                    bad = True
                    break
                key = keys[r]
            else:
                key = keys[pos]
            end = pos + 1
            while end < hi:
                if through:
                    r = rows[end]
                    if <size_t>r >= n_source:
                        bad = True
                        break
                    nxt = keys[r]
                else:
                    nxt = keys[end]
                if nxt != key:
                    if nxt < key:
                        unsorted = True
                    break
                end += 1
            if unsorted or bad:
                break
            length = end - pos
            if length <= _RUN_PAIRWISE_MAX:
                for i in range(length):
                    w[i] = vals[rows[pos + i]] if through else vals[pos + i]
                d = 1
                for i in range(1, length):
                    seen = False
                    for j in range(i):
                        seen |= w[j] == w[i]
                    d += not seen
            else:
                if length > cap:
                    free(buf)
                    cap = length
                    buf = <int64_t*>malloc(cap * sizeof(int64_t))
                    if buf == NULL:
                        oom = True
                        break
                for i in range(length):
                    buf[i] = vals[rows[pos + i]] if through else vals[pos + i]
                qsort(buf, length, sizeof(int64_t), _cmp_i8)
                d = 1
                for i in range(1, length):
                    if buf[i] != buf[i - 1]:
                        d += 1
            if op == 0:
                keep = d < bound
            elif op == 1:
                keep = d <= bound
            elif op == 2:
                keep = d > bound
            elif op == 3:
                keep = d >= bound
            elif op == 4:
                keep = d == bound
            else:
                keep = d != bound
            if keep:
                out_keys[m] = key
                if counted:
                    out_counts[m] = d
                m += 1
            pos = end
        free(buf)
    if oom:
        raise MemoryError
    if bad:
        raise IndexError("row outside the columns")
    return -1 if unsorted else m


@cython.boundscheck(False)
@cython.wraparound(False)
def runs_sum_f8(
    const double[::1] vals,
    const int64_t[::1] starts,
    double[::1] out,
):
    """``out[g]`` = sum of ``vals`` over run ``g``, added left to right with
    ``add_exactly``. Returns True if any run's sum
    is NaN (a NaN value, or inf - inf), so callers that must skip NaN can
    fall back without a separate ``isnan`` pass."""
    cdef Py_ssize_t g, i, hi, n = vals.shape[0], n_runs = starts.shape[0]
    cdef double acc, lost
    cdef bint nan = False
    with nogil:
        for g in range(n_runs):
            hi = starts[g + 1] if g + 1 < n_runs else n
            acc = vals[starts[g]]
            lost = 0.0
            for i in range(starts[g] + 1, hi):
                add_exactly(&acc, &lost, vals[i])
            out[g] = acc
            if acc != acc:
                nan = True
    return nan


@cython.boundscheck(False)
@cython.wraparound(False)
def dense_count_chunk(
    const int64_t[::1] keys,
    Py_ssize_t lo,
    Py_ssize_t hi,
    int64_t kmin,
    const uint8_t[::1] selection,
    int32_t[::1] counts,
    int32_t[::1] order,
):
    """``dense_count_order`` for the rows ``lo:hi`` alone (fewer than 2**31),
    one of several chunks counted side by side: ``counts`` (cleared here)
    and the slots in the order they first occur in the chunk. Returns the
    number of slots seen."""
    cdef Py_ssize_t i, m = 0
    cdef int64_t k
    cdef int32_t c
    cdef bint has_sel = selection is not None
    with nogil:
        memset(&counts[0], 0, counts.shape[0] * sizeof(int32_t))
        if has_sel:
            for i in range(lo, hi):
                if selection[i]:
                    k = keys[i] - kmin
                    c = counts[k]
                    if c == 0:
                        order[m] = <int32_t>k
                        m += 1
                    counts[k] = c + 1
        else:
            for i in range(lo, hi):
                k = keys[i] - kmin
                c = counts[k]
                if c == 0:
                    order[m] = <int32_t>k
                    m += 1
                counts[k] = c + 1
    return m


@cython.boundscheck(False)
@cython.wraparound(False)
def dense_count_merge(
    list parts,
    Py_ssize_t k0,
    Py_ssize_t k1,
    int64_t[::1] total,
    int16_t[::1] owner,
):
    """For the slots ``k0:k1``: the sum of the chunks' counts and the first
    chunk that saw the slot (-1: none)."""
    cdef Py_ssize_t k, t, n_parts = len(parts)
    cdef const int32_t[::1] part
    cdef int32_t c
    for k in range(k0, k1):
        total[k] = 0
        owner[k] = -1
    # last chunk first: the earliest chunk's mark is written last
    for t in range(n_parts - 1, -1, -1):
        part = parts[t]
        with nogil:
            for k in range(k0, k1):
                c = part[k]
                if c:
                    total[k] += c
                    owner[k] = <int16_t>t
    return None


@cython.boundscheck(False)
@cython.wraparound(False)
def strictly_increasing(const int64_t[::1] a, Py_ssize_t lo, Py_ssize_t hi):
    """True when ``a[lo:hi]`` grows at every step."""
    cdef Py_ssize_t i
    cdef bint ok = True
    with nogil:
        for i in range(lo + 1, hi):
            if a[i] <= a[i - 1]:
                ok = False
                break
    return ok


@cython.boundscheck(False)
@cython.wraparound(False)
def dense_order_keep(
    const int32_t[::1] order,
    const int16_t[::1] owner,
    int16_t chunk,
    int64_t[::1] out,
):
    """The slots of a chunk's ``order`` that no earlier chunk saw, in
    order; returns how many."""
    cdef Py_ssize_t i, m = 0, n = order.shape[0]
    with nogil:
        for i in range(n):
            if owner[order[i]] == chunk:
                out[m] = order[i]
                m += 1
    return m


@cython.boundscheck(False)
@cython.wraparound(False)
def dense_count_order(
    const int64_t[::1] keys,
    int64_t kmin,
    const uint8_t[::1] selection,
    int64_t[::1] counts,
    int64_t[::1] order,
):
    """Group sizes and first-appearance order for a dense int key in one
    pass: ``counts[key - kmin] += 1`` over the rows ``selection`` keeps (all
    rows when it is None), and each slot is appended to ``order`` the first
    time it occurs. Returns the number of groups. ``counts`` must come in
    zeroed and ``order`` have room for ``len(counts)`` slots; every key must
    lie in ``[kmin, kmin + len(counts))``.

    Replaces a row-sized index array, a bincount, a reversed scatter and a
    reorder (four passes and two row-sized temporaries) for group-bys on a
    dense key.
    """
    cdef Py_ssize_t i, n = keys.shape[0], m = 0
    cdef int64_t k, c
    cdef bint has_sel = selection is not None
    with nogil:
        if has_sel:
            for i in range(n):
                if selection[i]:
                    k = keys[i] - kmin
                    c = counts[k]
                    if c == 0:
                        order[m] = k
                        m += 1
                    counts[k] = c + 1
        else:
            for i in range(n):
                k = keys[i] - kmin
                c = counts[k]
                if c == 0:
                    order[m] = k
                    m += 1
                counts[k] = c + 1
    return m


@cython.boundscheck(False)
@cython.wraparound(False)
def dense_first_rows(const int64_t[::1] keys, int64_t kmin, Py_ssize_t span):
    """The row of each distinct key's first occurrence, ascending, for keys
    in ``[kmin, kmin + span)``: one forward pass over a byte per slot. The
    NumPy route (a reversed scatter of row numbers into a key-sized table,
    a compaction and a sort) is 5x slower on 1.5M rows."""
    cdef Py_ssize_t i, n = keys.shape[0], m = 0
    cdef int64_t k
    cdef cnp.ndarray[uint8_t, ndim=1] seen_arr = np.zeros(span, dtype=np.uint8)
    cdef uint8_t[::1] seen = seen_arr
    cdef cnp.ndarray[int64_t, ndim=1] out_arr = np.empty(
        min(n, span), dtype=np.int64
    )
    cdef int64_t[::1] out = out_arr
    with nogil:
        for i in range(n):
            k = keys[i] - kmin
            if not seen[k]:
                seen[k] = 1
                out[m] = i
                m += 1
    return out_arr[:m]


@cython.boundscheck(False)
@cython.wraparound(False)
def running_group_count(const int64_t[::1] codes, int64_t[::1] out):
    """``out[i]``: how many rows of row ``i``'s group come up to and
    including it (1, 2, 3, ... in row order; 0 for a code below 0). Codes
    index a table as large as the largest code."""
    cdef:
        Py_ssize_t i, n = codes.shape[0]
        int64_t c, top = -1
        int64_t* seen
    if out.shape[0] < n:
        raise ValueError("out is shorter than codes")
    with nogil:
        for i in range(n):
            if codes[i] > top:
                top = codes[i]
    seen = <int64_t*>calloc(top + 2, sizeof(int64_t))
    if seen == NULL:
        raise MemoryError
    with nogil:
        for i in range(n):
            c = codes[i]
            if c < 0:
                out[i] = 0
            else:
                seen[c] += 1
                out[i] = seen[c]
    free(seen)


# ---------------------------------------------------------------------------
# Window functions over partitions (backends/numpy/grouped_window.py): one
# pass in row order over group codes (-1: a row in no group). The float
# sums add up as pandas' grouped kernels do (Kahan, in row order), so the
# results match eager's bit for bit; NaN values are skipped.
# ---------------------------------------------------------------------------

ctypedef fused win_t:
    int64_t
    double


@cython.boundscheck(False)
@cython.wraparound(False)
def window_sums(
    const int64_t[::1] codes,
    const win_t[::1] values,
    win_t[::1] sums,
    int64_t[::1] counts,
    bint mean,
):
    """Per-group totals and counts of the values that are not NaN into
    ``sums`` / ``counts`` (zeros on entry). Floats add up with Kahan's
    compensation, reset as pandas' ``group_sum`` (not finite) or
    ``group_mean`` (NaN) resets it."""
    cdef:
        Py_ssize_t i, n = codes.shape[0]
        uint64_t m = <uint64_t>sums.shape[0]
        int64_t c
        win_t v
        double y, t
        double* comp = NULL
        bint bad = False
    if values.shape[0] < n or counts.shape[0] < sums.shape[0]:
        raise ValueError("arrays do not fit")
    if win_t is double:
        comp = <double*>calloc(m + 1, sizeof(double))
        if comp == NULL:
            raise MemoryError
    with nogil:
        for i in range(n):
            c = codes[i]
            if c < 0:
                continue
            if <uint64_t>c >= m:
                bad = True
                break
            v = values[i]
            if win_t is double:
                if v != v:
                    continue
                counts[c] += 1
                y = v - comp[c]
                t = sums[c] + y
                comp[c] = t - sums[c] - y
                if mean:
                    if comp[c] != comp[c]:
                        comp[c] = 0.0
                elif not isfinite(comp[c]):
                    comp[c] = 0.0
                sums[c] = t
            else:
                counts[c] += 1
                sums[c] += v
    free(comp)
    if bad:
        raise IndexError("code outside the groups")


@cython.boundscheck(False)
@cython.wraparound(False)
def window_extremes(
    const int64_t[::1] codes,
    const win_t[::1] values,
    win_t[::1] out,
    int64_t[::1] counts,
    bint want_max,
):
    """Per-group min or max of the values that are not NaN into ``out``
    (filled by the caller with the identity) and their counts."""
    cdef:
        Py_ssize_t i, n = codes.shape[0]
        uint64_t m = <uint64_t>out.shape[0]
        int64_t c
        win_t v
        bint bad = False
    if values.shape[0] < n or counts.shape[0] < out.shape[0]:
        raise ValueError("arrays do not fit")
    with nogil:
        for i in range(n):
            c = codes[i]
            if c < 0:
                continue
            if <uint64_t>c >= m:
                bad = True
                break
            v = values[i]
            if win_t is double:
                if v != v:
                    continue
            counts[c] += 1
            if want_max:
                if v > out[c]:
                    out[c] = v
            elif v < out[c]:
                out[c] = v
    if bad:
        raise IndexError("code outside the groups")


@cython.boundscheck(False)
@cython.wraparound(False)
def window_running(
    const int64_t[::1] codes,
    const win_t[::1] values,
    win_t[::1] out,
    Py_ssize_t n_groups,
    int kind,
):
    """Running sum (``kind`` 0, Kahan for floats as pandas'
    ``group_cumsum``), min (1) or max (2) within each group in row order.
    A NaN value gives NaN and is skipped; a row in no group is left as it
    is (the caller marks it)."""
    cdef:
        Py_ssize_t i, n = codes.shape[0]
        # (a part of the rows may have few of the groups)
        int64_t c, least = n_groups, most = -1
        win_t v
        double y, t
        win_t* acc
        double* comp
        uint8_t* started
        uint64_t m
    if values.shape[0] < n or out.shape[0] < n:
        raise ValueError("arrays do not fit")
    with nogil:
        for i in range(n):
            c = codes[i]
            if c >= 0:
                least = min(least, c)
                most = max(most, c)
    if most >= n_groups:
        raise IndexError("code outside the groups")
    if most < 0:
        return
    m = <uint64_t>(most - least)
    with nogil:
        acc = <win_t*>calloc(m + 1, sizeof(win_t))
        comp = <double*>calloc(m + 1, sizeof(double))
        started = <uint8_t*>calloc(m + 1, sizeof(uint8_t))
    if acc == NULL or comp == NULL or started == NULL:
        free(acc)
        free(comp)
        free(started)
        raise MemoryError
    with nogil:
        for i in range(n):
            c = codes[i]
            if c < 0:
                continue
            c -= least
            v = values[i]
            if win_t is double:
                if v != v:
                    out[i] = v
                    continue
            if kind == 0:
                if win_t is double:
                    y = v - comp[c]
                    t = acc[c] + y
                    comp[c] = t - acc[c] - y
                    acc[c] = t
                else:
                    acc[c] = acc[c] + v
            elif not started[c]:
                acc[c] = v
                started[c] = 1
            elif kind == 1:
                if v < acc[c]:
                    acc[c] = v
            elif v > acc[c]:
                acc[c] = v
            out[i] = acc[c]
    free(acc)
    free(comp)
    free(started)


@cython.boundscheck(False)
@cython.wraparound(False)
def whole_float_key_codes(const double[::1] values, Py_ssize_t max_space):
    """Codes of a float key holding whole numbers (an int column that had a
    missing value): ``value - min`` with -1 for NaN, in two passes and one
    output array. Returns ``(codes, space)``, or None when a value has a
    fraction, is infinite, or the range passes ``max_space``."""
    cdef:
        Py_ssize_t i, n = values.shape[0]
        double v, lo = 0.0, hi = 0.0
        bint seen = False, whole = True
        int64_t base
        cnp.ndarray[int64_t, ndim=1] out_arr
        int64_t[::1] out
    with nogil:
        for i in range(n):
            v = values[i]
            if v != v:
                continue
            if v != <double><int64_t>v or v > 9.0e15 or v < -9.0e15:
                whole = False
                break
            if not seen:
                lo = v
                hi = v
                seen = True
            elif v < lo:
                lo = v
            elif v > hi:
                hi = v
    if not whole or hi - lo + 1 > max_space:
        return None
    out_arr = np.empty(n, dtype=np.int64)
    out = out_arr
    base = <int64_t>lo
    with nogil:
        for i in range(n):
            v = values[i]
            out[i] = -1 if v != v else <int64_t>v - base
    return out_arr, <Py_ssize_t>(hi - lo) + 1


ctypedef fused shift_t:
    int64_t
    int32_t
    int16_t
    int8_t
    uint64_t
    uint32_t
    uint16_t
    uint8_t
    double
    float


@cython.boundscheck(False)
@cython.wraparound(False)
def window_shift_values(
    const int64_t[::1] codes,
    const shift_t[::1] values,
    Py_ssize_t n_groups,
    Py_ssize_t periods,
    shift_t[::1] out,
    uint8_t[::1] gap,
):
    """For each row, ``out[i]`` is the
    value ``periods`` rows before row ``i`` in its group (after it for a
    negative ``periods``) and ``gap[i]`` is 1 where there is none (or the
    row is in no group, or the value is NaN; ``out`` is then 0). The ring
    holds the last ``|periods|`` values of each group."""
    cdef:
        Py_ssize_t i, k, n = codes.shape[0], p = periods if periods > 0 else -periods
        uint64_t m = <uint64_t>n_groups
        int64_t c, slot
        shift_t v
        shift_t* ring
        int64_t* seen
        bint bad = False
    if values.shape[0] < n or out.shape[0] < n or gap.shape[0] < n:
        raise ValueError("arrays do not fit")
    if p == 0:
        with nogil:
            for i in range(n):
                v = values[i]
                if codes[i] < 0 or (
                    (shift_t is double or shift_t is float) and v != v
                ):
                    out[i] = 0
                    gap[i] = 1
                else:
                    out[i] = v
                    gap[i] = 0
        return
    ring = <shift_t*>malloc(m * p * sizeof(shift_t) + 8)
    seen = <int64_t*>calloc(m + 1, sizeof(int64_t))
    if ring == NULL or seen == NULL:
        free(ring)
        free(seen)
        raise MemoryError
    with nogil:
        for k in range(n):
            i = k if periods > 0 else n - 1 - k
            c = codes[i]
            if c < 0:
                out[i] = 0
                gap[i] = 1
                continue
            if <uint64_t>c >= m:
                bad = True
                break
            slot = c * p + seen[c] % p
            if seen[c] >= p:
                v = ring[slot]
                if (shift_t is double or shift_t is float) and v != v:
                    out[i] = 0
                    gap[i] = 1
                else:
                    out[i] = v
                    gap[i] = 0
            else:
                out[i] = 0
                gap[i] = 1
            ring[slot] = values[i]
            seen[c] += 1
    free(ring)
    free(seen)
    if bad:
        raise IndexError("code outside the groups")
