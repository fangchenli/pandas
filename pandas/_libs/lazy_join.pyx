"""
Single-pass hash inner join over ``int64`` keys.

Used by the lazy execution engine's join (``pandas/lazy``) as a fast path for
inner equi-joins on a single integer key. It produces the ``(left_indices,
right_indices)`` gather indexers; payload columns are gathered by the caller
with its existing parallel take.

Row-order contract — exactly ``pd.merge(how="inner")``: the hash table is
built on the RIGHT side with each key's right-row list kept in right-row
order (CSR layout), and the LEFT side is probed in row order, emitting every
(left, right) pair as encountered. Output is therefore left-row-major with
right matches in right order, which is pandas' documented inner-merge order.

Why this beats ``pd.merge``'s factorize-then-join: probe and emit happen in
one tight loop per row (no intermediate factorization arrays, no DataFrame
round-trip), and the probe is embarrassingly parallel — the count and fill
passes are ``nogil`` chunk kernels driven by a Python thread pool, same
pattern as ``lazy_radix.pyx`` (pandas builds without OpenMP).

The hash table is open-addressing with linear probing at load factor <= 0.5
(power-of-two size), using a Fibonacci/avalanche hash of the key. Classic
textbook structure; see Knuth TAOCP Vol. 3 §6.4.
"""

cimport cython
from cython cimport Py_ssize_t
from libc.stdint cimport (
    int32_t,
    int64_t,
    uint8_t,
    uint64_t,
)
from libc.stdlib cimport (
    free,
    malloc,
)
from libc.string cimport memcpy

import numpy as np

cimport numpy as cnp

cnp.import_array()


@cython.cdivision(True)
cdef inline uint64_t _hash(int64_t key) noexcept nogil:
    cdef uint64_t h = <uint64_t>key
    h *= <uint64_t>0x9E3779B97F4A7C15
    h ^= h >> 32
    return h


@cython.boundscheck(False)
@cython.wraparound(False)
cdef void _build(
    const int64_t[::1] keys,
    int64_t[::1] slots,
    int64_t[::1] gids,
    int64_t[::1] counts,
    int64_t* n_groups_out,
) noexcept nogil:
    """Insert all right keys; record each row's group id and group sizes.

    ``slots`` interleaves (key, gid) per slot, so a lookup touches one cache
    line instead of one in each of two arrays (~1.5x faster builds/probes on
    tables past the cache)."""
    cdef Py_ssize_t n = keys.shape[0]
    cdef uint64_t mask = <uint64_t>(slots.shape[0] // 2 - 1)
    cdef Py_ssize_t i, j
    cdef int64_t key, gid, n_groups = 0
    for i in range(n):
        key = keys[i]
        j = <Py_ssize_t>(_hash(key) & mask)
        while True:
            gid = slots[2 * j + 1]
            if gid == -1:
                slots[2 * j] = key
                slots[2 * j + 1] = n_groups
                gids[i] = n_groups
                counts[n_groups] = 1
                n_groups += 1
                break
            if slots[2 * j] == key:
                gids[i] = gid
                counts[gid] += 1
                break
            j = <Py_ssize_t>((<uint64_t>j + 1) & mask)
    n_groups_out[0] = n_groups


@cython.boundscheck(False)
@cython.wraparound(False)
cdef void _fill_groups(
    const int64_t[::1] gids,
    const int64_t[::1] offsets,
    int64_t[::1] cursor,
    int64_t[::1] group_rows,
) noexcept nogil:
    """Scatter right-row numbers into their group's slice, in right order."""
    cdef Py_ssize_t i, n = gids.shape[0]
    cdef int64_t g
    for i in range(n):
        g = gids[i]
        group_rows[offsets[g] + cursor[g]] = i
        cursor[g] += 1


@cython.boundscheck(False)
@cython.wraparound(False)
cdef int64_t _probe_count(
    const int64_t[::1] keys,
    Py_ssize_t lo,
    Py_ssize_t hi,
    const int64_t[::1] slots,
    const int64_t[::1] counts,
) noexcept nogil:
    """Output rows produced by probe rows [lo, hi)."""
    cdef uint64_t mask = <uint64_t>(slots.shape[0] // 2 - 1)
    cdef Py_ssize_t i, j
    cdef int64_t key, gid, total = 0
    for i in range(lo, hi):
        key = keys[i]
        j = <Py_ssize_t>(_hash(key) & mask)
        while True:
            gid = slots[2 * j + 1]
            if gid == -1:
                break
            if slots[2 * j] == key:
                total += counts[gid]
                break
            j = <Py_ssize_t>((<uint64_t>j + 1) & mask)
    return total


@cython.boundscheck(False)
@cython.wraparound(False)
cdef void _probe_fill(
    const int64_t[::1] keys,
    Py_ssize_t lo,
    Py_ssize_t hi,
    const int64_t[::1] slots,
    const int64_t[::1] counts,
    const int64_t[::1] offsets,
    const int64_t[::1] group_rows,
    int64_t[::1] out_left,
    int64_t[::1] out_right,
    Py_ssize_t out_start,
) noexcept nogil:
    """Emit (left, right) index pairs for probe rows [lo, hi)."""
    cdef uint64_t mask = <uint64_t>(slots.shape[0] // 2 - 1)
    cdef Py_ssize_t i, j, pos = out_start
    cdef int64_t key, gid, k, off, cnt
    for i in range(lo, hi):
        key = keys[i]
        j = <Py_ssize_t>(_hash(key) & mask)
        while True:
            gid = slots[2 * j + 1]
            if gid == -1:
                break
            if slots[2 * j] == key:
                off = offsets[gid]
                cnt = counts[gid]
                for k in range(cnt):
                    out_left[pos] = i
                    out_right[pos] = group_rows[off + k]
                    pos += 1
                break
            j = <Py_ssize_t>((<uint64_t>j + 1) & mask)


def probe_count_chunk(
    const int64_t[::1] keys,
    Py_ssize_t lo,
    Py_ssize_t hi,
    const int64_t[::1] slot_key,
    const int64_t[::1] slot_gid,
    const int64_t[::1] counts,
):
    """Thread-friendly wrapper: count output rows for probe rows [lo, hi).

    ``slot_key`` is the interleaved slot table; ``slot_gid`` is accepted for
    the tuple ``build_join_table_i8`` returns and not read."""
    with nogil:
        total = _probe_count(keys, lo, hi, slot_key, counts)
    return total


def probe_fill_chunk(
    const int64_t[::1] keys,
    Py_ssize_t lo,
    Py_ssize_t hi,
    const int64_t[::1] slot_key,
    const int64_t[::1] slot_gid,
    const int64_t[::1] counts,
    const int64_t[::1] offsets,
    const int64_t[::1] group_rows,
    int64_t[::1] out_left,
    int64_t[::1] out_right,
    Py_ssize_t out_start,
):
    """Thread-friendly wrapper: fill output pairs for probe rows [lo, hi)."""
    with nogil:
        _probe_fill(
            keys, lo, hi, slot_key, counts, offsets, group_rows,
            out_left, out_right, out_start,
        )


def build_join_table_i8(const int64_t[::1] keys):
    """Build the right-side hash table.

    Returns ``(slots, slots, counts, offsets, group_rows)`` — the interleaved
    (key, gid) slot table (twice, where ``slot_key, slot_gid`` were), the CSR
    group structure consumed by the probe kernels. ``counts``/``offsets`` are
    sized to the number of groups.
    """
    cdef Py_ssize_t n = keys.shape[0]
    cdef Py_ssize_t m = 8
    while m < 2 * n:
        m <<= 1
    slots = np.full(2 * m, -1, dtype=np.int64)  # (key, gid) pairs
    gids = np.empty(n, dtype=np.int64)
    counts_full = np.empty(n, dtype=np.int64)
    cdef int64_t n_groups = 0
    cdef int64_t[::1] slots_v = slots
    cdef int64_t[::1] gids_v = gids
    cdef int64_t[::1] counts_v = counts_full
    with nogil:
        _build(keys, slots_v, gids_v, counts_v, &n_groups)
    counts = counts_full[:n_groups]
    offsets = np.empty(n_groups + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    group_rows = np.empty(n, dtype=np.int64)
    cursor = np.zeros(n_groups, dtype=np.int64)
    cdef const int64_t[::1] offs_v = offsets[:n_groups]
    cdef int64_t[::1] cursor_v = cursor
    cdef int64_t[::1] rows_v = group_rows
    with nogil:
        _fill_groups(gids_v, offs_v, cursor_v, rows_v)
    # slot_gid slot kept for the tuple shape: the gids live in ``slots``
    return slots, slots, np.asarray(counts), offsets, group_rows


# ---------------------------------------------------------------------------
# The hash table built by several threads (same table as build_join_table_i8).
#
# The slot array is cut into equal regions; a key belongs to the region of
# its home slot. The rows and their keys are first listed region by region
# (a counting sort, in row order within a region), then the regions are
# filled side by side: no two threads write the same slots, and a region's
# keys and slots fit a core's cache. A key whose probe run would leave its
# region is set aside ("spilled") and inserted afterwards by one thread
# with the usual wrap-around probing; with the table at most half full
# that is a handful of keys per region boundary.
#
# The first pass writes each key's first row into its slot and counts the
# repeats. With none, the table is done (group id == row, as the serial
# build numbers them). Otherwise a second pass numbers the groups (a
# region's groups from its base, known from the first pass; the spilled
# ones after them) and a third writes the rows into their groups' slices.
# Places in the region-ordered listing are called positions below.
# ---------------------------------------------------------------------------
@cython.boundscheck(False)
@cython.wraparound(False)
def region_counts(
    const int64_t[::1] keys,
    Py_ssize_t lo,
    Py_ssize_t hi,
    uint64_t mask,
    int shift,
    int64_t[::1] counts,
):
    """Add to ``counts`` how many of ``keys[lo:hi]`` have their home slot in
    each region (``(hash & mask) >> shift``)."""
    cdef Py_ssize_t i
    with nogil:
        for i in range(lo, hi):
            counts[(_hash(keys[i]) & mask) >> shift] += 1


@cython.boundscheck(False)
@cython.wraparound(False)
def region_scatter(
    const int64_t[::1] keys,
    Py_ssize_t lo,
    Py_ssize_t hi,
    uint64_t mask,
    int shift,
    int64_t[::1] at,
    int64_t[::1] rows,
    int64_t[::1] listed,
):
    """Write each row of ``lo:hi`` and its key to the next free position of
    its region (``at``, moved on as the rows are placed)."""
    cdef Py_ssize_t i, r, j
    with nogil:
        for i in range(lo, hi):
            r = (_hash(keys[i]) & mask) >> shift
            j = at[r]
            at[r] = j + 1
            rows[j] = i
            listed[j] = keys[i]


@cython.boundscheck(False)
@cython.wraparound(False)
def region_insert(
    const int64_t[::1] listed,
    const int64_t[::1] rows,
    const int64_t[::1] firsts,
    Py_ssize_t r0,
    Py_ssize_t r1,
    Py_ssize_t width,
    int64_t[::1] slots,
    int64_t[::1] spill,
    int64_t[::1] placed,
    int64_t[::1] repeats,
    int64_t[::1] spilled,
):
    """Fill the regions ``r0:r1`` (region ``r``: the slots ``r * width`` to
    ``(r + 1) * width``, cleared here, and the positions ``firsts[r] :
    firsts[r + 1]``). A slot gets its key's first row. A position whose
    probe run reaches the region's end is written to ``spill`` from
    ``firsts[r]`` instead. Per region: the keys ``placed``, the rows that
    repeated a placed key, and the positions ``spilled``."""
    cdef uint64_t mask = <uint64_t>(slots.shape[0] // 2 - 1)
    cdef Py_ssize_t i, j, r, a, last_slot, n_placed, n_repeats, n_spill
    cdef int64_t key
    with nogil:
        for r in range(r0, r1):
            last_slot = (r + 1) * width
            for j in range(2 * r * width, 2 * last_slot):
                slots[j] = -1
            a = firsts[r]
            n_placed = 0
            n_repeats = 0
            n_spill = 0
            for i in range(a, firsts[r + 1]):
                key = listed[i]
                j = <Py_ssize_t>(_hash(key) & mask)
                while True:
                    if j == last_slot:
                        spill[a + n_spill] = i
                        n_spill += 1
                        break
                    if slots[2 * j + 1] == -1:
                        slots[2 * j] = key
                        slots[2 * j + 1] = rows[i]
                        n_placed += 1
                        break
                    if slots[2 * j] == key:
                        n_repeats += 1
                        break
                    j += 1
            placed[r] = n_placed
            repeats[r] = n_repeats
            spilled[r] = n_spill


@cython.boundscheck(False)
@cython.wraparound(False)
def spill_insert(
    const int64_t[::1] listed,
    const int64_t[::1] rows,
    const int64_t[::1] spill,
    Py_ssize_t a,
    Py_ssize_t b,
    int64_t[::1] slots,
):
    """Insert the set-aside positions ``spill[a:b]`` with wrap-around
    probing (one thread, after every region is filled). Returns the keys
    placed (the rest repeated one)."""
    cdef uint64_t mask = <uint64_t>(slots.shape[0] // 2 - 1)
    cdef Py_ssize_t i, j, k, n_placed = 0
    cdef int64_t key
    with nogil:
        for k in range(a, b):
            i = spill[k]
            key = listed[i]
            j = <Py_ssize_t>(_hash(key) & mask)
            while True:
                if slots[2 * j + 1] == -1:
                    slots[2 * j] = key
                    slots[2 * j + 1] = rows[i]
                    n_placed += 1
                    break
                if slots[2 * j] == key:
                    break
                j = <Py_ssize_t>((<uint64_t>j + 1) & mask)
    return n_placed


@cython.boundscheck(False)
@cython.wraparound(False)
def region_group(
    const int64_t[::1] listed,
    const int64_t[::1] firsts,
    Py_ssize_t r0,
    Py_ssize_t r1,
    Py_ssize_t width,
    const int64_t[::1] bases,
    int64_t[::1] slots,
    int64_t[::1] gid,
    int64_t[::1] counts,
):
    """Number the groups of the regions ``r0:r1`` in row order from
    ``bases[r]``: ``gid[position]``, the group sizes in ``counts`` and the
    group id in the key's slot. Spilled positions are left out."""
    cdef uint64_t mask = <uint64_t>(slots.shape[0] // 2 - 1)
    cdef Py_ssize_t i, j, r, last_slot
    cdef int64_t key, v, g, next_gid
    with nogil:
        for r in range(r0, r1):
            last_slot = (r + 1) * width
            next_gid = bases[r]
            for i in range(firsts[r], firsts[r + 1]):
                key = listed[i]
                j = <Py_ssize_t>(_hash(key) & mask)
                v = -1
                while j < last_slot:
                    # a key placed in this region has no empty slot before
                    # it; one that is not found was spilled
                    v = slots[2 * j + 1]
                    if v == -1 or slots[2 * j] == key:
                        break
                    j += 1
                if j == last_slot or v == -1:
                    continue
                if v >= 0:
                    # the first row with the key: until the region is done
                    # its slot holds the group id as -(id + 2)
                    g = next_gid
                    next_gid += 1
                    slots[2 * j + 1] = -(g + 2)
                    counts[g] = 1
                else:
                    g = -(v + 2)
                    counts[g] += 1
                gid[i] = g
            for j in range(r * width, last_slot):
                v = slots[2 * j + 1]
                if v < -1:
                    slots[2 * j + 1] = -(v + 2)


@cython.boundscheck(False)
@cython.wraparound(False)
def spill_group(
    const int64_t[::1] listed,
    const int64_t[::1] spill,
    Py_ssize_t a,
    Py_ssize_t b,
    int64_t base,
    int64_t[::1] slots,
    int64_t[::1] gid,
    int64_t[::1] counts,
):
    """``region_group`` for the set-aside positions ``spill[a:b]`` (one
    thread, after the regions). Returns the next free group id."""
    cdef uint64_t mask = <uint64_t>(slots.shape[0] // 2 - 1)
    cdef Py_ssize_t i, j, k
    cdef int64_t key, v, g
    with nogil:
        for k in range(a, b):
            i = spill[k]
            key = listed[i]
            j = <Py_ssize_t>(_hash(key) & mask)
            while slots[2 * j] != key or slots[2 * j + 1] == -1:
                j = <Py_ssize_t>((<uint64_t>j + 1) & mask)
            v = slots[2 * j + 1]
            if v >= 0:
                g = base
                base += 1
                slots[2 * j + 1] = -(g + 2)
                counts[g] = 1
            else:
                g = -(v + 2)
                counts[g] += 1
            gid[i] = g
        for k in range(a, b):
            key = listed[spill[k]]
            j = <Py_ssize_t>(_hash(key) & mask)
            while slots[2 * j] != key or slots[2 * j + 1] == -1:
                j = <Py_ssize_t>((<uint64_t>j + 1) & mask)
            v = slots[2 * j + 1]
            if v < -1:
                slots[2 * j + 1] = -(v + 2)
    return base


@cython.boundscheck(False)
@cython.wraparound(False)
def region_fill(
    const int64_t[::1] rows,
    const int64_t[::1] gid,
    Py_ssize_t a,
    Py_ssize_t b,
    int64_t[::1] cursor,
    int64_t[::1] group_rows,
):
    """Write the rows at the positions ``a:b`` (whole regions) into their
    groups' slices of ``group_rows`` in row order. ``cursor[g]`` is where
    group ``g``'s next row goes (its offset to begin with). A group's rows
    are all in one region, so no other thread writes its slice or cursor."""
    cdef Py_ssize_t i
    cdef int64_t g
    with nogil:
        for i in range(a, b):
            g = gid[i]
            group_rows[cursor[g]] = rows[i]
            cursor[g] += 1


# ---------------------------------------------------------------------------
# Radix partition for the partitioned parallel hash join.
#
# A monolithic hash join on a large key set is single-threaded on the build and
# does two full probe passes (count, fill). Partitioning both sides by key-hash
# into B cache-resident buckets lets the per-bucket joins run in parallel and
# keeps each hash table in cache. This is an O(N) counting sort (two passes), the
# same no-OpenMP pattern as lazy_radix.pyx; the per-bucket joins are driven by a
# Python thread pool over ``build_join_table_i8`` + ``probe_*_chunk``.
# ---------------------------------------------------------------------------
@cython.boundscheck(False)
@cython.wraparound(False)
def partition_by_bucket(const int64_t[::1] keys, int64_t n_buckets):
    """Counting-sort ``keys`` into ``n_buckets`` (power-of-two) hash buckets.

    Returns ``(sorted_keys, sorted_rows, bounds)`` where each bucket ``b`` is the
    contiguous slice ``[bounds[b], bounds[b+1])`` of ``sorted_keys`` (and the
    original row index in ``sorted_rows``). ``nogil`` two-pass O(N) counting sort.
    """
    cdef Py_ssize_t n = keys.shape[0]
    bucket_of = np.empty(n, dtype=np.int64)
    counts = np.zeros(n_buckets, dtype=np.int64)
    cdef int64_t[::1] bucket_v = bucket_of
    cdef int64_t[::1] counts_v = counts
    cdef Py_ssize_t i
    cdef int64_t b
    cdef uint64_t mask = <uint64_t>(n_buckets - 1)
    cdef uint64_t h
    # histogram first (need offsets before scatter)
    with nogil:
        for i in range(n):
            h = (<uint64_t>keys[i]) * <uint64_t>0x9E3779B97F4A7C15
            b = <int64_t>((h >> 40) & mask)
            bucket_v[i] = b
            counts_v[b] += 1
    bounds = np.empty(n_buckets + 1, dtype=np.int64)
    bounds[0] = 0
    np.cumsum(counts, out=bounds[1:])
    out_keys = np.empty(n, dtype=np.int64)
    out_rows = np.empty(n, dtype=np.int64)
    cursor = np.empty(n_buckets, dtype=np.int64)
    cdef int64_t[::1] outk_v = out_keys
    cdef int64_t[::1] outr_v = out_rows
    cdef int64_t[::1] cursor_v = cursor
    cdef const int64_t[::1] bounds_v = bounds[:n_buckets]
    cdef int64_t p
    with nogil:
        for i in range(n_buckets):
            cursor_v[i] = bounds_v[i]
        for i in range(n):
            b = bucket_v[i]
            p = cursor_v[b]
            cursor_v[b] = p + 1
            outk_v[p] = keys[i]
            outr_v[p] = i
    return out_keys, out_rows, bounds


# ---------------------------------------------------------------------------
# Fused per-partition build + probe + ROW-MAJOR payload gather.
#
# Variant of join_gather_bucket_f64 that gathers a row-major payload block
# ``rpay`` of shape (n_right, P): on each match it memcpy's the matched right
# row's P contiguous float64s into the output row. Row-major makes the gather
# one cache-line-friendly copy per match (measured ~2.2x faster than a
# column-major scalar/np.take gather at high P). The build side is small (dim
# table), so transposing its columns to a row-major block once is cheap; the
# output is itself a row-major block (the natural consolidated-block form a
# pandas-returning engine consumes, as pd.merge does). Unique build assumed.
# ---------------------------------------------------------------------------
@cython.boundscheck(False)
@cython.wraparound(False)
def join_gather_bucket_rm(
    const int64_t[::1] lkeys,
    const int64_t[::1] lrows,
    Py_ssize_t llo,
    Py_ssize_t lhi,
    const int64_t[::1] rkeys,
    const int64_t[::1] rrows,
    Py_ssize_t rlo,
    Py_ssize_t rhi,
    const double[:, ::1] rpay,
    double[:, ::1] out,
    int64_t[::1] out_lrow,
):
    """Fused inner-join + row-major gather for one partition. Returns count."""
    cdef Py_ssize_t nr = rhi - rlo
    cdef Py_ssize_t P = rpay.shape[1]
    cdef Py_ssize_t cursor = 0
    cdef Py_ssize_t i, j
    cdef int64_t key, lrow, rrow
    cdef uint64_t slot, mask
    cdef Py_ssize_t m = 8
    cdef size_t rowbytes = <size_t>P * sizeof(double)
    cdef int64_t* slot_key
    cdef int64_t* slot_row
    if nr == 0 or lhi <= llo:
        return 0
    while m < 2 * nr:
        m <<= 1
    with nogil:
        slot_key = <int64_t*>malloc(m * sizeof(int64_t))
        slot_row = <int64_t*>malloc(m * sizeof(int64_t))
        if slot_key == NULL or slot_row == NULL:
            if slot_key != NULL:
                free(slot_key)
            if slot_row != NULL:
                free(slot_row)
            with gil:
                raise MemoryError()
        mask = <uint64_t>(m - 1)
        for i in range(m):
            slot_row[i] = -1
        for j in range(rlo, rhi):
            key = rkeys[j]
            slot = _hash(key) & mask
            while slot_row[slot] != -1:
                slot = (slot + 1) & mask
            slot_key[slot] = key
            slot_row[slot] = rrows[j]
        for i in range(llo, lhi):
            key = lkeys[i]
            slot = _hash(key) & mask
            while slot_row[slot] != -1:
                if slot_key[slot] == key:
                    lrow = lrows[i]
                    rrow = slot_row[slot]
                    if P > 0:
                        memcpy(&out[cursor, 0], &rpay[rrow, 0], rowbytes)
                    out_lrow[cursor] = lrow
                    cursor += 1
                    break
                slot = (slot + 1) & mask
        free(slot_key)
        free(slot_row)
    return cursor


# ---------------------------------------------------------------------------
# Direct-address ("dense") join: a build side with unique keys over a small
# range is a key -> row position array, and the probe is one bounds check
# and one load per probe row. Both are fused single passes here; the NumPy
# formulation they replace made seven passes and five temporaries per chunk.
# ---------------------------------------------------------------------------
@cython.boundscheck(False)
@cython.wraparound(False)
def dense_build_i8(const int64_t[::1] keys, int64_t kmin, int64_t span):
    """Position array ``pos[key - kmin] = row`` (int32, -1 = absent).

    Returns ``None`` if a key repeats (the build side is not unique). Every
    key must lie in ``[kmin, kmin + span)``.
    """
    pos = np.full(span, -1, dtype=np.int32)
    cdef int32_t[::1] p = pos
    cdef Py_ssize_t i, n = keys.shape[0]
    cdef int64_t k
    cdef bint dup = False
    with nogil:
        for i in range(n):
            k = keys[i] - kmin
            if p[k] != -1:
                dup = True
                break
            p[k] = <int32_t>i
    if dup:
        return None
    return pos


@cython.boundscheck(False)
@cython.wraparound(False)
def dense_build_range_i8(
    const int64_t[::1] keys,
    int64_t kmin,
    int64_t lo,
    int64_t hi,
    int32_t[::1] pos,
):
    """The ``[lo, hi)`` slot range of ``dense_build_i8``'s position array:
    fill it with -1, then scatter every key whose slot lies in it. Each key
    has one slot, so threads on disjoint ranges share ``pos`` safely and
    duplicates are still caught. Returns True on a repeated key."""
    cdef Py_ssize_t i, n = keys.shape[0]
    cdef uint64_t k
    cdef uint64_t width = <uint64_t>(hi - lo)
    cdef int64_t off = kmin + lo
    cdef bint dup = False
    with nogil:
        for i in range(lo, hi):
            pos[i] = -1
        for i in range(n):
            k = <uint64_t>(keys[i] - off)
            if k < width:
                if pos[lo + k] != -1:
                    dup = True
                    break
                pos[lo + k] = <int32_t>i
    return dup


@cython.boundscheck(False)
@cython.wraparound(False)
def dense_probe_chunk(
    const int64_t[::1] keys,
    Py_ssize_t lo,
    Py_ssize_t hi,
    const int32_t[::1] pos,
    int64_t kmin,
    int64_t[::1] out_left,
    int64_t[::1] out_right,
):
    """Probe rows ``lo:hi`` against ``pos``; write matches (left row, right
    row) to the start of ``out_left``/``out_right`` in left order and return
    their count. The outputs need room for ``hi - lo`` matches."""
    cdef Py_ssize_t i, n_out = 0
    cdef uint64_t span = <uint64_t>pos.shape[0]
    cdef uint64_t k
    cdef int32_t r
    with nogil:
        for i in range(lo, hi):
            k = <uint64_t>(keys[i] - kmin)
            if k < span:
                r = pos[k]
                if r >= 0:
                    out_left[n_out] = i
                    out_right[n_out] = r
                    n_out += 1
    return n_out


@cython.boundscheck(False)
@cython.wraparound(False)
def dense_probe_count(
    const int64_t[::1] keys,
    const int32_t[::1] pos,
    int64_t kmin,
):
    """Number of ``keys`` present in ``pos`` (selectivity samples)."""
    cdef Py_ssize_t i, n_hit = 0
    cdef uint64_t span = <uint64_t>pos.shape[0]
    cdef uint64_t k
    with nogil:
        for i in range(keys.shape[0]):
            k = <uint64_t>(keys[i] - kmin)
            if k < span and pos[k] >= 0:
                n_hit += 1
    return n_hit


@cython.boundscheck(False)
@cython.wraparound(False)
def dense_member_chunk(
    const int64_t[::1] keys,
    Py_ssize_t lo,
    Py_ssize_t hi,
    int64_t kmin,
    const uint8_t[::1] table,
    uint8_t[::1] out,
):
    """``out[i] = table[keys[i] - kmin]`` for rows ``lo:hi`` (0 for a key
    outside the table): membership of each key in the set ``table`` marks."""
    cdef Py_ssize_t i
    cdef uint64_t span = <uint64_t>table.shape[0]
    cdef uint64_t k
    with nogil:
        for i in range(lo, hi):
            k = <uint64_t>(keys[i] - kmin)
            out[i] = table[k] if k < span else 0


@cython.boundscheck(False)
@cython.wraparound(False)
def probe_unique_chunk(
    const int64_t[::1] keys,
    Py_ssize_t lo,
    Py_ssize_t hi,
    const int64_t[::1] slots,
    int64_t[::1] out_left,
    int64_t[::1] out_right,
):
    """Single-pass probe of rows ``lo:hi`` against a table built on UNIQUE
    keys (every group has one row, so a key's group id is its right row).

    Writes (left row, right row) matches to the start of the outputs (room
    for ``hi - lo``) in left order and returns their count. Replaces the
    count + fill passes of the general fan-out probe.
    """
    cdef uint64_t mask = <uint64_t>(slots.shape[0] // 2 - 1)
    cdef Py_ssize_t i, j, n_out = 0
    cdef int64_t key, gid
    with nogil:
        for i in range(lo, hi):
            key = keys[i]
            j = <Py_ssize_t>(_hash(key) & mask)
            while True:
                gid = slots[2 * j + 1]
                if gid == -1:
                    break
                if slots[2 * j] == key:
                    out_left[n_out] = i
                    out_right[n_out] = gid
                    n_out += 1
                    break
                j = <Py_ssize_t>((<uint64_t>j + 1) & mask)
    return n_out
