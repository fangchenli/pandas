"""
Selection-vector kernels for the lazy engine's morsel pipelines
(``pandas/lazy/engine/morsel``).

A morsel is a row range ``lo : lo + n`` of a table whose columns stay in
place, plus an optional selection vector ``sel``: the ascending absolute
positions of the rows still alive. Every kernel here reads a column at the
live rows and writes the rows that survive, so a filter or a join probe
never copies a column. ``sel=None`` means every row of the range is alive.

A filter kernel may write its output over its own input selection (the
write position never passes the read position). The fan-out probe may not.
"""

cimport cython
from cython cimport Py_ssize_t
from libc.stdint cimport (
    INT64_MAX,
    INT64_MIN,
    int32_t,
    int64_t,
    uint8_t,
    uint64_t,
)

from libc.stdlib cimport (
    free,
    malloc,
)
from libc.string cimport memset

from cpython.pystate cimport PyThreadState

import numpy as np

cimport numpy as cnp

cnp.import_array()

cdef extern from "Python.h":
    PyThreadState* PyEval_SaveThread() noexcept
    void PyEval_RestoreThread(PyThreadState* state) noexcept

cdef extern from *:
    """
    #if defined(__GNUC__) || defined(__clang__)
    #define LAZY_PREFETCH(p) __builtin_prefetch((const void *)(p))
    #else
    #define LAZY_PREFETCH(p) ((void)0)
    #endif
    """
    void LAZY_PREFETCH(const void* p) noexcept nogil

cdef extern from "pandas/lazy_select.h":
    int pandas_lazy_select_simd() noexcept nogil
    void pandas_lazy_sort_key_pos(int64_t* pairs, size_t n) noexcept nogil
    size_t pandas_lazy_range_rows_i64(
        const int64_t* vals, size_t start, size_t end,
        int64_t lo, int64_t hi, Py_ssize_t* out,
    ) noexcept nogil
    size_t pandas_lazy_range_rows_f64(
        const double* vals, size_t start, size_t end, double lo, double hi,
        int lo_strict, int hi_strict, Py_ssize_t* out,
    ) noexcept nogil
    size_t pandas_lazy_listed_rows_i64(
        const int64_t* vals, const Py_ssize_t* sel, size_t n,
        int64_t lo, int64_t hi, Py_ssize_t* out,
    ) noexcept nogil
    size_t pandas_lazy_listed_rows_f64(
        const double* vals, const Py_ssize_t* sel, size_t n,
        double lo, double hi, int lo_strict, int hi_strict, Py_ssize_t* out,
    ) noexcept nogil

# Whether the range tests hand their rows to the vector implementation
# (pandas/_libs/simd/lazy_select.cpp); switched together with
# ``lazy_fused_agg.use_simd``.
cdef bint _simd = pandas_lazy_select_simd() != 0
# Below this many rows the plain loop is as fast as setting the vectors up.
DEF _SIMD_MIN = 32


def _set_simd(enable):
    global _simd
    _simd = bool(enable) and pandas_lazy_select_simd() != 0


# How far ahead the probes fetch: a live row's key sits in a column far
# larger than the cache (one row in twenty of a 48 MB column is a miss per
# key), and so may its slot in the build side's table. The key is asked
# for ``_AHEAD`` rows early and its slot ``_AHEAD_SLOT`` rows early, once
# the key itself has arrived.
DEF _AHEAD = 24
DEF _AHEAD_SLOT = 8


# A kernel gives up the GIL only for an input this long. A morsel a
# selective probe left a few rows of makes a dozen kernel calls of a few
# microseconds each; giving up the GIL around every one turns each into a
# hand-off between the workers (measured: 20 us calls became 430 us on four
# threads).
DEF _NOGIL_MIN = 4096


cdef inline PyThreadState* _release(Py_ssize_t n) noexcept:
    if n >= _NOGIL_MIN:
        return PyEval_SaveThread()
    return NULL


cdef inline void _restore(PyThreadState* save) noexcept:
    if save != NULL:
        PyEval_RestoreThread(save)


cdef inline uint64_t _hash(int64_t key) noexcept nogil:
    # the hash of pandas._libs.lazy_join: its tables are probed here
    cdef uint64_t h = <uint64_t>key
    h *= <uint64_t>0x9E3779B97F4A7C15
    h ^= h >> 32
    return h


@cython.boundscheck(False)
@cython.wraparound(False)
def range_sel_i8(
    const int64_t[::1] vals,
    const Py_ssize_t[::1] sel,
    Py_ssize_t lo,
    Py_ssize_t n,
    int64_t a,
    int64_t b,
    Py_ssize_t[::1] out,
):
    """Live rows with ``a <= vals[row] <= b``; returns their count."""
    cdef Py_ssize_t i, row, k = 0
    cdef bint has_sel = sel is not None
    cdef PyThreadState* save = _release(n)
    if _simd and n >= _SIMD_MIN:
        if has_sel:
            k = pandas_lazy_listed_rows_i64(&vals[0], &sel[0], n, a, b, &out[0])
        else:
            k = pandas_lazy_range_rows_i64(&vals[0], lo, lo + n, a, b, &out[0])
    elif has_sel:
        for i in range(n):
            row = sel[i]
            out[k] = row
            k += (vals[row] >= a) & (vals[row] <= b)
    else:
        for row in range(lo, lo + n):
            out[k] = row
            k += (vals[row] >= a) & (vals[row] <= b)
    _restore(save)
    return k


@cython.boundscheck(False)
@cython.wraparound(False)
def range_sel_f8(
    const double[::1] vals,
    const Py_ssize_t[::1] sel,
    Py_ssize_t lo,
    Py_ssize_t n,
    double a,
    double b,
    bint a_strict,
    bint b_strict,
    Py_ssize_t[::1] out,
):
    """Live rows with ``vals[row]`` between ``a`` and ``b`` (each bound
    strict or not; NaN never passes); returns their count."""
    cdef Py_ssize_t i, row, k = 0
    cdef bint has_sel = sel is not None
    cdef double v
    cdef PyThreadState* save = _release(n)
    if _simd and n >= _SIMD_MIN:
        if has_sel:
            k = pandas_lazy_listed_rows_f64(
                &vals[0], &sel[0], n, a, b, a_strict, b_strict, &out[0]
            )
        else:
            k = pandas_lazy_range_rows_f64(
                &vals[0], lo, lo + n, a, b, a_strict, b_strict, &out[0]
            )
        _restore(save)
        return k
    for i in range(n):
        row = sel[i] if has_sel else lo + i
        v = vals[row]
        out[k] = row
        k += ((v > a) | ((not a_strict) & (v == a))) & (
            (v < b) | ((not b_strict) & (v == b))
        )
    _restore(save)
    return k


@cython.boundscheck(False)
@cython.wraparound(False)
def code_sel(
    const uint8_t[::1] codes,
    const uint8_t[::1] table,
    const Py_ssize_t[::1] sel,
    Py_ssize_t lo,
    Py_ssize_t n,
    Py_ssize_t[::1] out,
):
    """Live rows whose one-byte code ``table`` (256 entries) keeps."""
    cdef Py_ssize_t i, row, k = 0
    cdef bint has_sel = sel is not None
    cdef PyThreadState* save = _release(n)
    for i in range(n):
        row = sel[i] if has_sel else lo + i
        out[k] = row
        k += table[codes[row]] != 0
    _restore(save)
    return k


@cython.boundscheck(False)
@cython.wraparound(False)
def mask_sel(
    const uint8_t[::1] mask,
    const Py_ssize_t[::1] sel,
    Py_ssize_t lo,
    Py_ssize_t n,
    Py_ssize_t[::1] out,
):
    """Live rows whose entry of ``mask`` is set. ``mask`` has one entry per
    LIVE row (``n`` of them), in order."""
    cdef Py_ssize_t i, row, k = 0
    cdef bint has_sel = sel is not None
    cdef PyThreadState* save = _release(n)
    for i in range(n):
        row = sel[i] if has_sel else lo + i
        out[k] = row
        k += mask[i] != 0
    _restore(save)
    return k


@cython.boundscheck(False)
@cython.wraparound(False)
def pack2(
    const int64_t[::1] k1,
    const int64_t[::1] k2,
    const Py_ssize_t[::1] sel,
    Py_ssize_t lo,
    Py_ssize_t n,
    int64_t lo1,
    int64_t span1,
    int64_t lo2,
    int64_t span2,
    int64_t[::1] out,
):
    """One key per live row out of two columns: ``(k1 - lo1) * span2 +
    (k2 - lo2)``, or -1 when either part lies outside its span (such a row
    matches nothing: the other side's keys all lie inside)."""
    cdef Py_ssize_t i, row
    cdef bint has_sel = sel is not None
    cdef uint64_t a, b
    cdef PyThreadState* save = _release(n)
    for i in range(n):
        if has_sel and i + _AHEAD < n:
            LAZY_PREFETCH(&k1[sel[i + _AHEAD]])
            LAZY_PREFETCH(&k2[sel[i + _AHEAD]])
        row = sel[i] if has_sel else lo + i
        a = <uint64_t>(k1[row] - lo1)
        b = <uint64_t>(k2[row] - lo2)
        if a < <uint64_t>span1 and b < <uint64_t>span2:
            out[i] = <int64_t>(a * <uint64_t>span2 + b)
        else:
            out[i] = -1
    _restore(save)


@cython.boundscheck(False)
@cython.wraparound(False)
def member_build_range(
    const int64_t[::1] keys,
    int64_t kmin,
    int64_t lo,
    int64_t hi,
    uint8_t[::1] table,
    bint clear=True,
):
    """The ``[lo, hi)`` slot range of a membership table (``table[key -
    kmin]`` = 1 when the key is present): clear it (unless ``clear`` is
    False: more keys for a table already begun), then mark every key
    whose slot lies in it. Each key has one slot, so threads on disjoint
    ranges share ``table``. Returns True on a repeated key."""
    cdef Py_ssize_t i, n = keys.shape[0]
    cdef uint64_t k
    cdef uint64_t width = <uint64_t>(hi - lo)
    cdef int64_t off = kmin + lo
    cdef uint8_t dup = 0
    if lo < 0 or hi > table.shape[0] or lo > hi:
        raise ValueError("slot range outside the table")
    with nogil:
        if clear:
            memset(&table[0] + lo, 0, <size_t>width)
        for i in range(n):
            k = <uint64_t>(keys[i] - off)
            if k < width:
                dup |= table[lo + k]
                table[lo + k] = 1
    return bool(dup)


@cython.boundscheck(False)
@cython.wraparound(False)
def member_table(list pieces, Py_ssize_t max_slots):
    """The membership table (see ``member_build_range``) of the keys in
    ``pieces`` (contiguous int64 arrays, at least one key in all) as
    ``(table, kmin)``; None when the keys span more than ``max_slots`` or
    one repeats. One call for all the pieces: the bounds are read with
    the GIL held and the marking gives it up once, where a call per piece
    queued for the GIL again after each (0.3 ms a time beside busy
    workers)."""
    cdef Py_ssize_t n_pieces = len(pieces)
    cdef Py_ssize_t p, i, n
    cdef const int64_t[::1] view
    cdef const int64_t* keys
    cdef const int64_t** starts
    cdef Py_ssize_t* lengths
    cdef int64_t kmin = INT64_MAX, kmax = INT64_MIN, v
    cdef uint64_t span, k
    cdef uint8_t dup = 0
    cdef uint8_t[::1] table
    cdef uint8_t* slots
    starts = <const int64_t**>malloc(n_pieces * sizeof(void*))
    lengths = <Py_ssize_t*>malloc(n_pieces * sizeof(Py_ssize_t))
    if starts == NULL or lengths == NULL:
        free(starts)
        free(lengths)
        raise MemoryError
    try:
        for p in range(n_pieces):
            view = pieces[p]
            lengths[p] = view.shape[0]
            starts[p] = &view[0] if view.shape[0] else NULL
        for p in range(n_pieces):
            keys = starts[p]
            for i in range(lengths[p]):
                v = keys[i]
                if v < kmin:
                    kmin = v
                if v > kmax:
                    kmax = v
        if kmax < kmin:
            raise ValueError("no keys")
        span = <uint64_t>kmax - <uint64_t>kmin + 1
        if span == 0 or span > <uint64_t>max_slots:
            return None
        out = np.empty(span, dtype=np.uint8)
        table = out
        slots = &table[0]
        with nogil:
            memset(slots, 0, <size_t>span)
            for p in range(n_pieces):
                keys = starts[p]
                n = lengths[p]
                for i in range(n):
                    k = <uint64_t>(keys[i] - kmin)
                    dup |= slots[k]
                    slots[k] = 1
    finally:
        free(starts)
        free(lengths)
    if dup:
        return None
    return out, kmin


@cython.boundscheck(False)
@cython.wraparound(False)
def pieces_bounds(list pieces):
    """``(min, max)`` over the keys in ``pieces`` (contiguous int64 arrays,
    at least one key in all), read in one call without the GIL."""
    cdef Py_ssize_t n_pieces = len(pieces)
    cdef Py_ssize_t p, i
    cdef const int64_t[::1] view
    cdef const int64_t* keys
    cdef const int64_t** starts
    cdef Py_ssize_t* lengths
    cdef int64_t kmin = INT64_MAX, kmax = INT64_MIN, v
    starts = <const int64_t**>malloc(n_pieces * sizeof(void*))
    lengths = <Py_ssize_t*>malloc(n_pieces * sizeof(Py_ssize_t))
    if starts == NULL or lengths == NULL:
        free(starts)
        free(lengths)
        raise MemoryError
    try:
        for p in range(n_pieces):
            view = pieces[p]
            lengths[p] = view.shape[0]
            starts[p] = &view[0] if view.shape[0] else NULL
        with nogil:
            for p in range(n_pieces):
                keys = starts[p]
                for i in range(lengths[p]):
                    v = keys[i]
                    if v < kmin:
                        kmin = v
                    if v > kmax:
                        kmax = v
    finally:
        free(starts)
        free(lengths)
    if kmax < kmin:
        raise ValueError("no keys")
    return kmin, kmax


@cython.boundscheck(False)
@cython.wraparound(False)
def member_pieces_range(
    list pieces,
    int64_t kmin,
    int64_t lo,
    int64_t hi,
    uint8_t[::1] table,
):
    """``member_build_range`` over the keys of every array in ``pieces``:
    clear slots ``[lo, hi)`` of ``table`` and mark the keys that fall in
    them, in one call without the GIL. Threads on disjoint slot ranges
    share ``table``. Returns True on a repeated key."""
    cdef Py_ssize_t n_pieces = len(pieces)
    cdef Py_ssize_t p, i, n
    cdef const int64_t[::1] view
    cdef const int64_t* keys
    cdef const int64_t** starts
    cdef Py_ssize_t* lengths
    cdef uint64_t k
    cdef uint64_t width = <uint64_t>(hi - lo)
    cdef int64_t off = kmin + lo
    cdef uint8_t dup = 0
    cdef uint8_t* slots
    if lo < 0 or hi > table.shape[0] or lo > hi:
        raise ValueError("slot range outside the table")
    starts = <const int64_t**>malloc(n_pieces * sizeof(void*))
    lengths = <Py_ssize_t*>malloc(n_pieces * sizeof(Py_ssize_t))
    if starts == NULL or lengths == NULL:
        free(starts)
        free(lengths)
        raise MemoryError
    try:
        for p in range(n_pieces):
            view = pieces[p]
            lengths[p] = view.shape[0]
            starts[p] = &view[0] if view.shape[0] else NULL
        if width:
            slots = &table[0] + lo
            with nogil:
                memset(slots, 0, <size_t>width)
                for p in range(n_pieces):
                    keys = starts[p]
                    n = lengths[p]
                    for i in range(n):
                        k = <uint64_t>(keys[i] - off)
                        if k < width:
                            dup |= slots[k]
                            slots[k] = 1
    finally:
        free(starts)
        free(lengths)
    return bool(dup)


@cython.boundscheck(False)
@cython.wraparound(False)
def probe_member(
    const int64_t[::1] keys,
    const Py_ssize_t[::1] sel,
    Py_ssize_t lo,
    Py_ssize_t n,
    const uint8_t[::1] table,
    int64_t kmin,
    Py_ssize_t[::1] out_sel,
    Py_ssize_t[::1] out_pos,
):
    """``probe_dense`` for a build side nothing is read from: the live
    rows whose key ``table`` (see ``member_build_range``) holds, as the
    row (``out_sel``) and its place among the live rows (``out_pos``).
    Returns their number."""
    cdef Py_ssize_t i, row, m = 0
    cdef bint has_sel = sel is not None
    cdef uint64_t span = <uint64_t>table.shape[0]
    cdef uint64_t k
    cdef uint8_t hit
    cdef PyThreadState* save = _release(n)
    if has_sel:
        for i in range(n):
            if i + _AHEAD < n:
                LAZY_PREFETCH(&keys[sel[i + _AHEAD]])
            row = sel[i]
            k = <uint64_t>(keys[row] - kmin)
            hit = table[k] if k < span else 0
            out_sel[m] = row
            out_pos[m] = i
            m += hit
    else:
        for i in range(n):
            row = lo + i
            k = <uint64_t>(keys[row] - kmin)
            hit = table[k] if k < span else 0
            out_sel[m] = row
            out_pos[m] = i
            m += hit
    _restore(save)
    return m


@cython.boundscheck(False)
@cython.wraparound(False)
def probe_dense(
    const int64_t[::1] keys,
    const Py_ssize_t[::1] sel,
    Py_ssize_t lo,
    Py_ssize_t n,
    const int32_t[::1] pos,
    int64_t kmin,
    Py_ssize_t[::1] out_sel,
    Py_ssize_t[::1] out_pos,
    Py_ssize_t[::1] out_right,
):
    """Probe the live rows' keys against a position array (``pos[key -
    kmin]`` = build row, -1 = absent). For each match, in order: the row
    (``out_sel``), its place among the live rows (``out_pos``) and the
    build row (``out_right``). Returns the number of matches."""
    cdef Py_ssize_t i, row, m = 0
    cdef bint has_sel = sel is not None
    cdef uint64_t span = <uint64_t>pos.shape[0]
    cdef uint64_t k
    cdef int32_t r
    cdef bint far = span > 262144  # a megabyte of slots: past the cache
    cdef PyThreadState* save = _release(n)
    if has_sel:
        for i in range(n):
            if i + _AHEAD < n:
                LAZY_PREFETCH(&keys[sel[i + _AHEAD]])
                if far:
                    k = <uint64_t>(keys[sel[i + _AHEAD_SLOT]] - kmin)
                    if k < span:
                        LAZY_PREFETCH(&pos[k])
            row = sel[i]
            k = <uint64_t>(keys[row] - kmin)
            r = pos[k] if k < span else -1
            out_sel[m] = row
            out_pos[m] = i
            out_right[m] = r
            m += r >= 0
    else:
        for i in range(n):
            if far and i + _AHEAD_SLOT < n:
                k = <uint64_t>(keys[lo + i + _AHEAD_SLOT] - kmin)
                if k < span:
                    LAZY_PREFETCH(&pos[k])
            row = lo + i
            k = <uint64_t>(keys[row] - kmin)
            r = pos[k] if k < span else -1
            out_sel[m] = row
            out_pos[m] = i
            out_right[m] = r
            m += r >= 0
    _restore(save)
    return m


@cython.boundscheck(False)
@cython.wraparound(False)
def probe_unique(
    const int64_t[::1] keys,
    const Py_ssize_t[::1] sel,
    Py_ssize_t lo,
    Py_ssize_t n,
    const int64_t[::1] slots,
    Py_ssize_t[::1] out_sel,
    Py_ssize_t[::1] out_pos,
    Py_ssize_t[::1] out_right,
):
    """``probe_dense`` against a hash table built on unique keys (a key's
    group id is its build row)."""
    cdef uint64_t mask = <uint64_t>(slots.shape[0] // 2 - 1)
    cdef Py_ssize_t i, j, row, m = 0
    cdef bint has_sel = sel is not None
    cdef int64_t key, gid
    cdef PyThreadState* save = _release(n)
    for i in range(n):
        if i + _AHEAD < n:
            if has_sel:
                LAZY_PREFETCH(&keys[sel[i + _AHEAD]])
                key = keys[sel[i + _AHEAD_SLOT]]
            else:
                key = keys[lo + i + _AHEAD_SLOT]
            LAZY_PREFETCH(&slots[2 * <Py_ssize_t>(_hash(key) & mask)])
        row = sel[i] if has_sel else lo + i
        key = keys[row]
        j = <Py_ssize_t>(_hash(key) & mask)
        while True:
            gid = slots[2 * j + 1]
            if gid == -1:
                break
            if slots[2 * j] == key:
                out_sel[m] = row
                out_pos[m] = i
                out_right[m] = gid
                m += 1
                break
            j = <Py_ssize_t>((<uint64_t>j + 1) & mask)
    _restore(save)
    return m


@cython.boundscheck(False)
@cython.wraparound(False)
def probe_multi(
    const int64_t[::1] keys,
    const Py_ssize_t[::1] sel,
    Py_ssize_t lo,
    Py_ssize_t n,
    const int64_t[::1] slots,
    const int64_t[::1] counts,
    const int64_t[::1] offsets,
    const int64_t[::1] group_rows,
    Py_ssize_t[::1] out_sel,
    Py_ssize_t[::1] out_pos,
    Py_ssize_t[::1] out_right,
):
    """``probe_dense`` against a hash table whose keys repeat: a live row
    yields one output per build row with its key, in build order. Returns
    the number of outputs, or minus that number when the output buffers
    are too short (nothing is written then). The outputs must not overlap
    ``sel``."""
    cdef uint64_t mask = <uint64_t>(slots.shape[0] // 2 - 1)
    cdef Py_ssize_t i, j, row, m = 0
    cdef Py_ssize_t cap = out_sel.shape[0]
    cdef bint has_sel = sel is not None
    cdef int64_t key, gid, total = 0, off, cnt, c
    cdef PyThreadState* save = _release(n)
    for i in range(n):
        row = sel[i] if has_sel else lo + i
        key = keys[row]
        j = <Py_ssize_t>(_hash(key) & mask)
        while True:
            gid = slots[2 * j + 1]
            if gid == -1:
                break
            if slots[2 * j] == key:
                total += counts[gid]
                break
            j = <Py_ssize_t>((<uint64_t>j + 1) & mask)
    if total <= cap:
        for i in range(n):
            row = sel[i] if has_sel else lo + i
            key = keys[row]
            j = <Py_ssize_t>(_hash(key) & mask)
            while True:
                gid = slots[2 * j + 1]
                if gid == -1:
                    break
                if slots[2 * j] == key:
                    off = offsets[gid]
                    cnt = counts[gid]
                    for c in range(cnt):
                        out_sel[m] = row
                        out_pos[m] = i
                        out_right[m] = group_rows[off + c]
                        m += 1
                    break
                j = <Py_ssize_t>((<uint64_t>j + 1) & mask)
    _restore(save)
    if total > cap:
        return -total
    return m


@cython.boundscheck(False)
@cython.wraparound(False)
def sparse_build(
    const int64_t[::1] keys,
    int64_t kmin,
    int32_t[::1] pos,
    int64_t slot_lo=0,
    int64_t slot_hi=-1,
):
    """``pos[key - kmin] = row`` into a position array that is NOT cleared
    first: a slot is trusted only when the row it names has that key (see
    ``probe_sparse``), so whatever the array held before is harmless.
    Clearing costs more than the build when the keys are few for their
    span. Returns False on a repeated key. With ``slot_lo:slot_hi`` only
    the keys of that slot range are placed, so threads can share a build
    by ranges (equal keys always meet in one range)."""
    cdef Py_ssize_t i, n = keys.shape[0]
    cdef uint64_t k
    cdef uint64_t r
    cdef uint64_t first = <uint64_t>slot_lo
    cdef uint64_t last = <uint64_t>(pos.shape[0] if slot_hi < 0 else slot_hi)
    cdef bint dup = False
    cdef PyThreadState* save = _release(n)
    for i in range(n):
        k = <uint64_t>(keys[i] - kmin)
        if k < first or k >= last:
            continue
        r = <uint64_t>pos[k]
        # a row already placed in this build with the same key
        if r < <uint64_t>i and keys[r] == keys[i]:
            dup = True
            break
        pos[k] = <int32_t>i
    _restore(save)
    return not dup


@cython.boundscheck(False)
@cython.wraparound(False)
def probe_sparse(
    const int64_t[::1] keys,
    const Py_ssize_t[::1] sel,
    Py_ssize_t lo,
    Py_ssize_t n,
    const int32_t[::1] pos,
    int64_t kmin,
    const int64_t[::1] build_keys,
    Py_ssize_t[::1] out_sel,
    Py_ssize_t[::1] out_pos,
    Py_ssize_t[::1] out_right,
):
    """``probe_dense`` against a position array built by ``sparse_build``:
    a slot counts only if it names a build row holding the probed key."""
    cdef Py_ssize_t i, row, m = 0
    cdef bint has_sel = sel is not None
    cdef uint64_t span = <uint64_t>pos.shape[0]
    cdef uint64_t n_build = <uint64_t>build_keys.shape[0]
    cdef uint64_t k, r
    cdef int64_t key
    cdef PyThreadState* save = _release(n)
    for i in range(n):
        if i + _AHEAD < n:
            if has_sel:
                LAZY_PREFETCH(&keys[sel[i + _AHEAD]])
                k = <uint64_t>(keys[sel[i + _AHEAD_SLOT]] - kmin)
            else:
                k = <uint64_t>(keys[lo + i + _AHEAD_SLOT] - kmin)
            if k < span:
                LAZY_PREFETCH(&pos[k])
        row = sel[i] if has_sel else lo + i
        key = keys[row]
        k = <uint64_t>(key - kmin)
        if k < span:
            r = <uint64_t>pos[k]
            if r < n_build and build_keys[r] == key:
                out_sel[m] = row
                out_pos[m] = i
                out_right[m] = <Py_ssize_t>r
                m += 1
    _restore(save)
    return m


# ---------------------------------------------------------------------------
# Partial aggregation of a morsel (engine/morsel/project.py: reduce_sums)
# ---------------------------------------------------------------------------

from libc.stdint cimport (
    int8_t,
    int16_t,
    uint16_t,
    uint32_t,
)
from libc.stdlib cimport (
    calloc,
    free,
)

ctypedef fused key_t:
    int8_t
    int16_t
    int32_t
    int64_t
    uint8_t
    uint16_t
    uint32_t

# These run a few times per morsel on the rows a join left of it (often a
# few thousand): they keep the GIL unless the input is long.
DEF _NOGIL_MIN_PARTIAL = 65536


cdef inline PyThreadState* _release_long(Py_ssize_t n) noexcept:
    if n >= _NOGIL_MIN_PARTIAL:
        return PyEval_SaveThread()
    return NULL


@cython.boundscheck(False)
@cython.wraparound(False)
def key_span(const key_t[:] a):
    """``(min, max)`` of a non-empty integer column."""
    cdef Py_ssize_t i, n = a.shape[0]
    cdef key_t lo = a[0], hi = a[0], v
    cdef PyThreadState* save = _release_long(n)
    for i in range(1, n):
        v = a[i]
        if v < lo:
            lo = v
        elif v > hi:
            hi = v
    _restore(save)
    return lo, hi


@cython.boundscheck(False)
@cython.wraparound(False)
def key_slots(
    const key_t[:] a, int64_t lo, Py_ssize_t span, Py_ssize_t[::1] comp, bint first
):
    """Fold a key column into the composite slot of each row:
    ``comp = (a - lo)`` for the first key, ``comp * span + (a - lo)`` for
    the next ones."""
    cdef Py_ssize_t i, n = a.shape[0]
    cdef PyThreadState* save = _release_long(n)
    if first:
        for i in range(n):
            comp[i] = <Py_ssize_t>(<int64_t>a[i] - lo)
    else:
        for i in range(n):
            comp[i] = comp[i] * span + <Py_ssize_t>(<int64_t>a[i] - lo)
    _restore(save)


@cython.boundscheck(False)
@cython.wraparound(False)
def slot_groups(const Py_ssize_t[::1] comp, Py_ssize_t total):
    """The slots (of ``total``) that some row falls in, ascending."""
    cdef Py_ssize_t i, n = comp.shape[0], m = 0
    cdef uint8_t* hit = <uint8_t*>calloc(total if total > 0 else 1, 1)
    cdef cnp.ndarray[Py_ssize_t, ndim=1] out
    cdef PyThreadState* save
    if hit == NULL:
        raise MemoryError
    save = _release_long(n)
    for i in range(n):
        hit[comp[i]] = 1
    for i in range(total):
        m += hit[i]
    _restore(save)
    out = np.empty(m, dtype=np.intp)
    m = 0
    for i in range(total):
        if hit[i]:
            out[m] = i
            m += 1
    free(hit)
    return out


@cython.boundscheck(False)
@cython.wraparound(False)
def slot_sums(
    const Py_ssize_t[::1] comp,
    const double[:] values,
    const Py_ssize_t[::1] present,
    Py_ssize_t total,
):
    """The sum of ``values`` per slot of ``present``, rows added in row
    order; None when a sum is not a number."""
    cdef Py_ssize_t i, n = comp.shape[0], m = present.shape[0]
    cdef double* acc = <double*>calloc(total if total > 0 else 1, sizeof(double))
    cdef cnp.ndarray[double, ndim=1] out
    cdef bint bad = False
    cdef PyThreadState* save
    if acc == NULL:
        raise MemoryError
    out = np.empty(m, dtype=np.float64)
    save = _release_long(n)
    for i in range(n):
        acc[comp[i]] += values[i]
    for i in range(m):
        out[i] = acc[present[i]]
        if out[i] != out[i]:
            bad = True
    _restore(save)
    free(acc)
    return None if bad else out


@cython.boundscheck(False)
@cython.wraparound(False)
def slot_mins(
    const Py_ssize_t[::1] comp,
    const int64_t[::1] values,
    const Py_ssize_t[::1] present,
    Py_ssize_t total,
):
    """The smallest of ``values`` per slot of ``present``."""
    cdef Py_ssize_t i, n = comp.shape[0], m = present.shape[0]
    cdef int64_t* acc = <int64_t*>malloc(
        (total if total > 0 else 1) * sizeof(int64_t)
    )
    cdef cnp.ndarray[int64_t, ndim=1] out
    cdef PyThreadState* save
    if acc == NULL:
        raise MemoryError
    out = np.empty(m, dtype=np.int64)
    save = _release_long(n)
    for i in range(m):
        acc[present[i]] = INT64_MAX
    for i in range(n):
        if values[i] < acc[comp[i]]:
            acc[comp[i]] = values[i]
    for i in range(m):
        out[i] = acc[present[i]]
    _restore(save)
    free(acc)
    return out


@cython.boundscheck(False)
@cython.wraparound(False)
def is_ascending_i8(const int64_t[::1] a):
    """True when no value of ``a`` is smaller than the one before it."""
    cdef Py_ssize_t i, n = a.shape[0]
    cdef bint ok = True
    cdef PyThreadState* save = _release_long(n)
    for i in range(1, n):
        if a[i] < a[i - 1]:
            ok = False
            break
    _restore(save)
    return ok


# ---------------------------------------------------------------------------
# Putting a pipeline's output together (jointree._collect)
# ---------------------------------------------------------------------------

from libc.string cimport (
    memcpy,
    memset,
)


@cython.boundscheck(False)
@cython.wraparound(False)
def fill_parts(list parts, int64_t[::1] out, Py_ssize_t start):
    """Write ``parts`` one after the other into ``out`` from ``start``: an
    int64 array is copied, a ``(lo, hi)`` tuple stands for the row numbers
    ``lo..hi-1``. The GIL is given up for the copying, so several workers
    fill one output (NumPy's slice assignment keeps it)."""
    cdef Py_ssize_t i, j, n, lo, hi, at = start
    cdef const int64_t[::1] src
    cdef PyThreadState* save
    for i in range(len(parts)):
        part = parts[i]
        if isinstance(part, tuple):
            lo = part[0]
            hi = part[1]
            n = hi - lo
            save = _release(n)
            for j in range(n):
                out[at + j] = lo + j
            _restore(save)
        else:
            src = part
            n = src.shape[0]
            if n:
                save = _release(n)
                memcpy(&out[at], &src[0], n * sizeof(int64_t))
                _restore(save)
        at += n


@cython.boundscheck(False)
@cython.wraparound(False)
def rank_bucket_counts(
    const int64_t[::1] rank,
    Py_ssize_t lo,
    Py_ssize_t hi,
    int64_t base,
    int shift,
    int64_t[::1] counts,
):
    """Add to ``counts`` how many of ``rank[lo:hi]`` fall in each bucket
    ``(rank - base) >> shift``."""
    cdef Py_ssize_t i
    cdef PyThreadState* save = _release(hi - lo)
    for i in range(lo, hi):
        counts[(rank[i] - base) >> shift] += 1
    _restore(save)


def rank_bucket_scatter(
    const int64_t[::1] rank,
    Py_ssize_t lo,
    Py_ssize_t hi,
    int64_t base,
    int shift,
    int64_t[::1] at,
    int64_t[::1] out_rank,
    int64_t[::1] out_pos,
):
    """Write each of ``rank[lo:hi]`` and its position to the next free
    place of its bucket (``at``, moved on as the rows are placed)."""
    cdef Py_ssize_t i, j, b
    cdef PyThreadState* save = _release(hi - lo)
    for i in range(lo, hi):
        b = (rank[i] - base) >> shift
        j = at[b]
        at[b] = j + 1
        out_rank[j] = rank[i]
        out_pos[j] = i
    _restore(save)


def rank_sort_buckets(
    const int64_t[::1] by_rank,
    const int64_t[::1] by_pos,
    const int64_t[::1] firsts,
    const int64_t[::1] sizes,
    Py_ssize_t first,
    Py_ssize_t last,
    list rest,
    const int64_t[::1] lows,
    const int64_t[::1] radices,
    int64_t[::1] order,
):
    """Sort the rows of the buckets ``first:last`` (bucket ``b`` holds
    ``sizes[b]`` rows from ``firsts[b]`` of ``by_rank`` / ``by_pos``) by
    rank, then by the columns ``rest`` at their positions (column ``c``
    counted from ``lows[c]``, with ``radices[c]`` values), then by
    position, and write the positions to ``order``. One call does a whole
    task without the GIL. The caller guarantees that a bucket's band of
    ranks times the radices fits an int64."""
    cdef Py_ssize_t b, j, c, a, n, widest = 0, k = len(rest)
    cdef int64_t low, key, p
    cdef const int64_t[::1] col
    cdef const int64_t** cols = <const int64_t**>malloc(
        (k if k > 0 else 1) * sizeof(int64_t*)
    )
    cdef int64_t* pairs
    cdef PyThreadState* save
    if cols == NULL:
        raise MemoryError
    for c in range(k):
        col = rest[c]
        cols[c] = &col[0]
    for b in range(first, last):
        if sizes[b] > widest:
            widest = sizes[b]
    pairs = <int64_t*>malloc((2 * widest if widest > 0 else 1) * sizeof(int64_t))
    if pairs == NULL:
        free(cols)
        raise MemoryError
    save = PyEval_SaveThread()
    for b in range(first, last):
        a = firsts[b]
        n = sizes[b]
        if n == 0:
            continue
        low = by_rank[a]
        for j in range(1, n):
            if by_rank[a + j] < low:
                low = by_rank[a + j]
        for j in range(n):
            p = by_pos[a + j]
            key = by_rank[a + j] - low
            for c in range(k):
                key = key * radices[c] + (cols[c][p] - lows[c])
            pairs[2 * j] = key
            pairs[2 * j + 1] = p
        pandas_lazy_sort_key_pos(pairs, n)
        for j in range(n):
            order[a + j] = pairs[2 * j + 1]
    PyEval_RestoreThread(save)
    free(pairs)
    free(cols)


def strictly_ascending_through(
    const int64_t[::1] a, const Py_ssize_t[::1] order
):
    """True when ``a`` read in ``order`` grows at every step."""
    cdef Py_ssize_t i, n = order.shape[0]
    cdef bint ok = True
    cdef PyThreadState* save = _release(n)
    for i in range(1, n):
        if a[order[i]] <= a[order[i - 1]]:
            ok = False
            break
    _restore(save)
    return ok


def minmax_i8(const int64_t[::1] a):
    """``(min, max)`` of a non-empty int64 column in one pass."""
    cdef Py_ssize_t i, n = a.shape[0]
    cdef int64_t lo = a[0], hi = a[0], v
    cdef PyThreadState* save = _release(n)
    for i in range(1, n):
        v = a[i]
        if v < lo:
            lo = v
        if v > hi:
            hi = v
    _restore(save)
    return lo, hi
