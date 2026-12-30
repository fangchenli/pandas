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

from pandas._libs.lazy_bits cimport (
    bits_of,
    fill_unset,
)
from pandas._libs.lazy_memory cimport (
    give_memory,
    take_memory,
)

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
    int pandas_lazy_select_limit(int most) noexcept nogil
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


def _limit_simd(most):
    # this module links its own copy of the kernels' run-time choice
    global _simd
    pandas_lazy_select_limit(most)
    _simd = pandas_lazy_select_simd() != 0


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


# The selection and probe kernels come in two layers: a ``nogil`` core on
# raw pointers, and a ``def`` wrapper that gives up the GIL around one core.
# ``MorselProgram.run`` strings the cores of a whole morsel together under
# one release.


@cython.boundscheck(False)
@cython.wraparound(False)
cdef Py_ssize_t _range_i8(
    const int64_t* vals,
    const Py_ssize_t* sel,
    Py_ssize_t lo,
    Py_ssize_t n,
    int64_t a,
    int64_t b,
    Py_ssize_t* out,
) noexcept nogil:
    cdef Py_ssize_t i, row, k = 0
    if _simd and n >= _SIMD_MIN:
        if sel != NULL:
            return pandas_lazy_listed_rows_i64(vals, sel, n, a, b, out)
        return pandas_lazy_range_rows_i64(vals, lo, lo + n, a, b, out)
    if sel != NULL:
        for i in range(n):
            row = sel[i]
            out[k] = row
            k += (vals[row] >= a) & (vals[row] <= b)
    else:
        for row in range(lo, lo + n):
            out[k] = row
            k += (vals[row] >= a) & (vals[row] <= b)
    return k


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
    cdef Py_ssize_t k
    cdef const Py_ssize_t* sel_p = &sel[0] if sel is not None else NULL
    cdef PyThreadState* save = _release(n)
    k = _range_i8(&vals[0], sel_p, lo, n, a, b, &out[0])
    _restore(save)
    return k


@cython.boundscheck(False)
@cython.wraparound(False)
cdef Py_ssize_t _range_f8(
    const double* vals,
    const Py_ssize_t* sel,
    Py_ssize_t lo,
    Py_ssize_t n,
    double a,
    double b,
    bint a_strict,
    bint b_strict,
    Py_ssize_t* out,
) noexcept nogil:
    cdef Py_ssize_t i, row, k = 0
    cdef double v
    if _simd and n >= _SIMD_MIN:
        if sel != NULL:
            return pandas_lazy_listed_rows_f64(
                vals, sel, n, a, b, a_strict, b_strict, out
            )
        return pandas_lazy_range_rows_f64(
            vals, lo, lo + n, a, b, a_strict, b_strict, out
        )
    for i in range(n):
        row = sel[i] if sel != NULL else lo + i
        v = vals[row]
        out[k] = row
        k += ((v > a) | ((not a_strict) & (v == a))) & (
            (v < b) | ((not b_strict) & (v == b))
        )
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
    cdef Py_ssize_t k
    cdef const Py_ssize_t* sel_p = &sel[0] if sel is not None else NULL
    cdef PyThreadState* save = _release(n)
    k = _range_f8(&vals[0], sel_p, lo, n, a, b, a_strict, b_strict, &out[0])
    _restore(save)
    return k


@cython.boundscheck(False)
@cython.wraparound(False)
cdef Py_ssize_t _code_sel(
    const uint8_t* codes,
    const uint8_t* table,
    const Py_ssize_t* sel,
    Py_ssize_t lo,
    Py_ssize_t n,
    Py_ssize_t* out,
) noexcept nogil:
    cdef Py_ssize_t i, row, k = 0
    for i in range(n):
        row = sel[i] if sel != NULL else lo + i
        out[k] = row
        k += table[codes[row]] != 0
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
    cdef Py_ssize_t k
    cdef const Py_ssize_t* sel_p = &sel[0] if sel is not None else NULL
    cdef PyThreadState* save = _release(n)
    k = _code_sel(&codes[0], &table[0], sel_p, lo, n, &out[0])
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
cdef void _pack2(
    const int64_t* k1,
    const int64_t* k2,
    const Py_ssize_t* sel,
    Py_ssize_t lo,
    Py_ssize_t n,
    int64_t lo1,
    int64_t span1,
    int64_t lo2,
    int64_t span2,
    int64_t* out,
) noexcept nogil:
    cdef Py_ssize_t i, row
    cdef uint64_t a, b
    for i in range(n):
        if sel != NULL and i + _AHEAD < n:
            LAZY_PREFETCH(&k1[sel[i + _AHEAD]])
            LAZY_PREFETCH(&k2[sel[i + _AHEAD]])
        row = sel[i] if sel != NULL else lo + i
        a = <uint64_t>(k1[row] - lo1)
        b = <uint64_t>(k2[row] - lo2)
        if a < <uint64_t>span1 and b < <uint64_t>span2:
            out[i] = <int64_t>(a * <uint64_t>span2 + b)
        else:
            out[i] = -1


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
    cdef const Py_ssize_t* sel_p = &sel[0] if sel is not None else NULL
    cdef PyThreadState* save = _release(n)
    _pack2(&k1[0], &k2[0], sel_p, lo, n, lo1, span1, lo2, span2, &out[0])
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
cdef Py_ssize_t _probe_member(
    const int64_t* keys,
    const Py_ssize_t* sel,
    Py_ssize_t lo,
    Py_ssize_t n,
    const uint8_t* table,
    uint64_t span,
    int64_t kmin,
    Py_ssize_t* out_sel,
    Py_ssize_t* out_pos,
) noexcept nogil:
    cdef Py_ssize_t i, row, m = 0
    cdef uint64_t k
    cdef uint8_t hit
    if sel != NULL:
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
    return m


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
    cdef Py_ssize_t m
    cdef const Py_ssize_t* sel_p = &sel[0] if sel is not None else NULL
    cdef PyThreadState* save = _release(n)
    m = _probe_member(
        &keys[0], sel_p, lo, n, &table[0], <uint64_t>table.shape[0], kmin,
        &out_sel[0], &out_pos[0],
    )
    _restore(save)
    return m


@cython.boundscheck(False)
@cython.wraparound(False)
cdef Py_ssize_t _probe_dense(
    const int64_t* keys,
    const Py_ssize_t* sel,
    Py_ssize_t lo,
    Py_ssize_t n,
    const int32_t* pos,
    uint64_t span,
    int64_t kmin,
    Py_ssize_t* out_sel,
    Py_ssize_t* out_pos,
    Py_ssize_t* out_right,
) noexcept nogil:
    cdef Py_ssize_t i, row, m = 0
    cdef uint64_t k
    cdef int32_t r
    cdef bint far = span > 262144  # a megabyte of slots: past the cache
    if sel != NULL:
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
    cdef Py_ssize_t m
    cdef const Py_ssize_t* sel_p = &sel[0] if sel is not None else NULL
    cdef PyThreadState* save = _release(n)
    m = _probe_dense(
        &keys[0], sel_p, lo, n, &pos[0], <uint64_t>pos.shape[0], kmin,
        &out_sel[0], &out_pos[0], &out_right[0],
    )
    _restore(save)
    return m


@cython.boundscheck(False)
@cython.wraparound(False)
cdef Py_ssize_t _probe_unique(
    const int64_t* keys,
    const Py_ssize_t* sel,
    Py_ssize_t lo,
    Py_ssize_t n,
    const int64_t* slots,
    uint64_t mask,
    Py_ssize_t* out_sel,
    Py_ssize_t* out_pos,
    Py_ssize_t* out_right,
) noexcept nogil:
    cdef Py_ssize_t i, j, row, m = 0
    cdef int64_t key, gid
    for i in range(n):
        if i + _AHEAD < n:
            if sel != NULL:
                LAZY_PREFETCH(&keys[sel[i + _AHEAD]])
                key = keys[sel[i + _AHEAD_SLOT]]
            else:
                key = keys[lo + i + _AHEAD_SLOT]
            LAZY_PREFETCH(&slots[2 * <Py_ssize_t>(_hash(key) & mask)])
        row = sel[i] if sel != NULL else lo + i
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
    cdef Py_ssize_t m
    cdef const Py_ssize_t* sel_p = &sel[0] if sel is not None else NULL
    cdef PyThreadState* save = _release(n)
    m = _probe_unique(
        &keys[0], sel_p, lo, n, &slots[0],
        <uint64_t>(slots.shape[0] // 2 - 1),
        &out_sel[0], &out_pos[0], &out_right[0],
    )
    _restore(save)
    return m


@cython.boundscheck(False)
@cython.wraparound(False)
cdef Py_ssize_t _probe_multi(
    const int64_t* keys,
    const Py_ssize_t* sel,
    Py_ssize_t lo,
    Py_ssize_t n,
    const int64_t* slots,
    uint64_t mask,
    const int64_t* counts,
    const int64_t* offsets,
    const int64_t* group_rows,
    Py_ssize_t cap,
    Py_ssize_t* out_sel,
    Py_ssize_t* out_pos,
    Py_ssize_t* out_right,
) noexcept nogil:
    cdef Py_ssize_t i, j, row, m = 0
    cdef int64_t key, gid, total = 0, off, cnt, c
    for i in range(n):
        row = sel[i] if sel != NULL else lo + i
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
    if total > cap:
        return -total
    for i in range(n):
        row = sel[i] if sel != NULL else lo + i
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
    cdef Py_ssize_t m
    cdef const Py_ssize_t* sel_p = &sel[0] if sel is not None else NULL
    cdef PyThreadState* save = _release(n)
    m = _probe_multi(
        &keys[0], sel_p, lo, n, &slots[0],
        <uint64_t>(slots.shape[0] // 2 - 1),
        &counts[0], &offsets[0], &group_rows[0], out_sel.shape[0],
        &out_sel[0], &out_pos[0], &out_right[0],
    )
    _restore(save)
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
cdef Py_ssize_t _probe_sparse(
    const int64_t* keys,
    const Py_ssize_t* sel,
    Py_ssize_t lo,
    Py_ssize_t n,
    const int32_t* pos,
    uint64_t span,
    int64_t kmin,
    const int64_t* build_keys,
    uint64_t n_build,
    Py_ssize_t* out_sel,
    Py_ssize_t* out_pos,
    Py_ssize_t* out_right,
) noexcept nogil:
    cdef Py_ssize_t i, row, m = 0
    cdef uint64_t k, r
    cdef int64_t key
    for i in range(n):
        if i + _AHEAD < n:
            if sel != NULL:
                LAZY_PREFETCH(&keys[sel[i + _AHEAD]])
                k = <uint64_t>(keys[sel[i + _AHEAD_SLOT]] - kmin)
            else:
                k = <uint64_t>(keys[lo + i + _AHEAD_SLOT] - kmin)
            if k < span:
                LAZY_PREFETCH(&pos[k])
        row = sel[i] if sel != NULL else lo + i
        key = keys[row]
        k = <uint64_t>(key - kmin)
        if k < span:
            r = <uint64_t>pos[k]
            if r < n_build and build_keys[r] == key:
                out_sel[m] = row
                out_pos[m] = i
                out_right[m] = <Py_ssize_t>r
                m += 1
    return m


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
    cdef Py_ssize_t m
    cdef const Py_ssize_t* sel_p = &sel[0] if sel is not None else NULL
    cdef PyThreadState* save = _release(n)
    m = _probe_sparse(
        &keys[0], sel_p, lo, n, &pos[0], <uint64_t>pos.shape[0], kmin,
        &build_keys[0], <uint64_t>build_keys.shape[0],
        &out_sel[0], &out_pos[0], &out_right[0],
    )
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


cdef void _add_slots(
    const Py_ssize_t* comp, Py_ssize_t n, const char* values, Py_ssize_t step,
    bint whole, int64_t* acc,
) noexcept nogil:
    """Add ``n`` int64 (``whole``) or float64 values to the sums ``acc``, of the same
    type, at ``comp``."""
    cdef Py_ssize_t i
    cdef double* sums = <double*>acc
    if whole:
        for i in range(n):
            acc[comp[i]] += (<const int64_t*>(values + i * step))[0]
    else:
        for i in range(n):
            sums[comp[i]] += (<const double*>(values + i * step))[0]


@cython.boundscheck(False)
@cython.wraparound(False)
def slot_sums(
    const Py_ssize_t[::1] comp,
    list columns,
    const Py_ssize_t[::1] present,
    Py_ssize_t total,
):
    """For each of ``columns`` (int64 or float64) its sum per slot of ``present``, rows
    added in row order; None when a sum is not a number."""
    cdef Py_ssize_t i, k, n = comp.shape[0], m = present.shape[0]
    cdef Py_ssize_t size = total if total > 0 else 1, n_columns = len(columns)
    cdef int64_t[:, ::1] acc = np.zeros((n_columns, size), dtype=np.int64)
    cdef int64_t[:, ::1] sums = np.empty((n_columns, m), dtype=np.int64)
    cdef const char** starts
    cdef Py_ssize_t* steps
    cdef bint* whole
    cdef double value
    cdef bint bad = False
    cdef cnp.ndarray column
    cdef PyThreadState* save
    if n_columns == 0:
        return []
    for column in columns:
        if (
            column.ndim != 1
            or column.shape[0] != n
            or column.dtype not in (np.float64, np.int64)
        ):
            raise ValueError("int64 or float64 columns of one length are needed")
    starts = <const char**>malloc(n_columns * sizeof(char*))
    steps = <Py_ssize_t*>malloc(n_columns * sizeof(Py_ssize_t))
    whole = <bint*>malloc(n_columns * sizeof(bint))
    if starts == NULL or steps == NULL or whole == NULL:
        free(starts)
        free(steps)
        free(whole)
        raise MemoryError
    for k in range(n_columns):
        column = columns[k]
        starts[k] = cnp.PyArray_BYTES(column)
        steps[k] = column.strides[0]
        whole[k] = column.dtype == np.int64
    save = _release_long(n * n_columns)
    for k in range(n_columns):
        if n:
            _add_slots(&comp[0], n, starts[k], steps[k], whole[k], &acc[k, 0])
        for i in range(m):
            sums[k, i] = acc[k, present[i]]
            if not whole[k]:
                value = (<double*>&sums[k, i])[0]
                bad = bad or value != value
    _restore(save)
    kinds = [np.int64 if whole[k] else np.float64 for k in range(n_columns)]
    free(starts)
    free(steps)
    free(whole)
    if bad:
        return None
    return [
        np.asarray(sums[k]).view(kind) for k, kind in enumerate(kinds)
    ]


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


# ---------------------------------------------------------------------------
# A morsel in one call (engine/morsel/jointree.py: TablePipeline.run_morsel)
# ---------------------------------------------------------------------------

DEF _T_EMPTY = 0
DEF _T_RANGE_I8 = 1
DEF _T_RANGE_F8 = 2
DEF _T_CODE = 3
DEF _T_STORED = 4

DEF _P_EMPTY = 0
DEF _P_MEMBER = 1
DEF _P_DENSE = 2
DEF _P_SPARSE = 3
DEF _P_UNIQUE = 4
DEF _P_MULTI = 5

DEF _C_EQ = 0
DEF _C_NE = 1
DEF _C_LT = 2
DEF _C_LE = 3
DEF _C_GT = 4
DEF _C_GE = 5

DEF _MAX_OPS = 64


# ---------------------------------------------------------------------------
# Join keys in a column that is no int64 column
# ---------------------------------------------------------------------------
DEF _S_F8 = 0
DEF _S_I8 = 1
DEF _S_I4 = 2

ctypedef fused stored_t:
    double
    int64_t
    int32_t


cdef struct _Stored:
    int kind
    const void* data
    # Arrow's bits that say where there is a value, the first row's at
    # ``offset`` (NULL: everywhere)
    const uint8_t* bits
    Py_ssize_t offset
    # the rows of the column that the piece holds
    Py_ssize_t start
    Py_ssize_t stop


cdef inline int64_t _key_of(
    stored_t value, int64_t missing, int64_t nowhere
) noexcept nogil:
    cdef int64_t key
    cdef bint fits
    if stored_t is double:
        # (no comparison holds for NaN)
        fits = -9007199254740992.0 < value < 9007199254740992.0
        key = <int64_t>(value if fits else 0.0)
        if value != value:
            return missing
        return key if fits and <double>key == value and key != missing else nowhere
    else:
        return value if value != missing else nowhere


cdef enum:
    # Rows whose keys are made together
    KEY_BLOCK = 64


cdef void _load_floats(
    const double* values, int64_t missing, int64_t nowhere, int64_t* out
) noexcept nogil:
    """The keys of ``KEY_BLOCK`` floats, in steps that the compiler makes SIMD."""
    cdef:
        double small[KEY_BLOCK]
        double again[KEY_BLOCK]
        int32_t whole[KEY_BLOCK]
        int64_t unlike = 0, key
        double value
        Py_ssize_t j
    for j in range(KEY_BLOCK):
        # (0.5 is not whole; + 0.0 makes 0.0 of -0.0)
        value = values[j] + 0.0
        value = value if value < 2147483648.0 else 0.5
        value = value if value > -2147483648.0 else 0.5
        small[j] = value if values[j] == values[j] else 0.0
    for j in range(KEY_BLOCK):
        whole[j] = <int32_t>small[j]
    for j in range(KEY_BLOCK):
        again[j] = <double>whole[j]
    for j in range(KEY_BLOCK):
        unlike |= bits_of(small[j]) ^ bits_of(again[j])
    if unlike:
        for j in range(KEY_BLOCK):
            out[j] = _key_of(values[j], missing, nowhere)
        return
    for j in range(KEY_BLOCK):
        key = whole[j]
        key = key if key != missing else nowhere
        out[j] = key if values[j] == values[j] else missing


cdef void _load_piece(
    const _Stored* piece, const stored_t* values, const Py_ssize_t* sel,
    Py_ssize_t lo, Py_ssize_t n, int64_t missing, int64_t nowhere, int64_t* out,
) noexcept nogil:
    """The keys of ``n`` rows of one piece, ``lo`` on or those of ``sel``."""
    cdef Py_ssize_t i, at, blocks = 0
    cdef const uint8_t* bits = piece.bits
    cdef int64_t there
    if sel == NULL:
        values += lo - piece.start
        if stored_t is double:
            blocks = n // KEY_BLOCK
            for i in range(blocks):
                _load_floats(
                    values + i * KEY_BLOCK, missing, nowhere, out + i * KEY_BLOCK
                )
        for i in range(blocks * KEY_BLOCK, n):
            out[i] = _key_of(values[i], missing, nowhere)
        if bits != NULL:
            fill_unset(bits, piece.offset + lo - piece.start, n, missing, out)
        return
    for i in range(n):
        if i + _AHEAD < n:
            LAZY_PREFETCH(&values[sel[i + _AHEAD] - piece.start])
        at = sel[i] - piece.start
        out[i] = _key_of(values[at], missing, nowhere)
        if bits != NULL:
            at += piece.offset
            # (without a branch: which are missing cannot be foreseen)
            there = -<int64_t>((bits[at >> 3] >> (at & 7)) & 1)
            out[i] = missing ^ ((out[i] ^ missing) & there)


# (a multiple of KEY_BLOCK)
cdef enum:
    KEYS_AT_ONCE = 1024


# A float holds each whole number up to this one
cdef int64_t MOST_WHOLE = (<int64_t>1) << 53


cdef class StoredKeys:
    """The integer keys of a column of floats or of Arrow, made for the rows of a
    morsel when a probe asks for them.

    ``pieces`` hold the column's rows one after the other: ``(values, bits or
    None, place of the first row's bit)``. A missing value is the key
    ``missing``; ``nowhere`` is that of a value that is no whole number below
    2**53, or ``missing`` itself. The table that is probed has no row with
    ``nowhere``, and with ``missing`` only its own missing keys."""

    cdef _Stored* pieces
    cdef int n_pieces
    cdef Py_ssize_t size
    cdef int64_t missing
    cdef int64_t nowhere
    cdef list keep

    def __cinit__(self, list pieces, *args, **kwargs):
        cdef const uint8_t[::1] bits
        cdef const double[::1] f8
        cdef const int64_t[::1] i8
        cdef const int32_t[::1] i4
        cdef _Stored* piece
        cdef Py_ssize_t n
        self.keep = []
        self.pieces = <_Stored*>malloc(max(len(pieces), 1) * sizeof(_Stored))
        if self.pieces == NULL:
            raise MemoryError
        for values, valid, offset in pieces:
            n = len(values)
            if n == 0:
                continue
            piece = &self.pieces[self.n_pieces]
            if values.dtype == np.float64:
                f8 = values
                piece.kind = _S_F8
                piece.data = &f8[0]
            elif values.dtype == np.int64:
                i8 = values
                piece.kind = _S_I8
                piece.data = &i8[0]
            else:
                i4 = values
                piece.kind = _S_I4
                piece.data = &i4[0]
            piece.bits = NULL
            piece.offset = offset
            if valid is not None:
                bits = valid
                if offset < 0 or bits.shape[0] * 8 < offset + n:
                    raise ValueError("fewer bits than values")
                piece.bits = &bits[0]
            piece.start = self.size
            self.size += n
            piece.stop = self.size
            self.n_pieces += 1
            self.keep.append((values, valid))

    def __init__(self, list pieces, int64_t missing, int64_t nowhere):
        self.missing = missing
        self.nowhere = nowhere

    def __dealloc__(self):
        free(self.pieces)

    def __len__(self):
        return self.size

    cdef void _load(
        self, const Py_ssize_t* sel, Py_ssize_t lo, Py_ssize_t n, int64_t* out
    ) noexcept nogil:
        cdef Py_ssize_t done = 0, row, stop
        cdef int p = 0
        cdef const _Stored* piece
        while done < n:
            row = sel[done] if sel != NULL else lo + done
            if row < self.pieces[p].start:
                p = 0
            while row >= self.pieces[p].stop:
                p += 1
            piece = &self.pieces[p]
            # the rows from here on that are in this piece
            if sel == NULL:
                stop = min(n, piece.stop - lo)
            elif piece.start == 0 and piece.stop == self.size:
                stop = n
            else:
                stop = done + 1
                while stop < n and piece.start <= sel[stop] < piece.stop:
                    stop += 1
            if piece.kind == _S_F8:
                _load_piece(
                    piece, <const double*>piece.data,
                    sel + done if sel != NULL else NULL, row, stop - done,
                    self.missing, self.nowhere, out + done,
                )
            elif piece.kind == _S_I8:
                _load_piece(
                    piece, <const int64_t*>piece.data,
                    sel + done if sel != NULL else NULL, row, stop - done,
                    self.missing, self.nowhere, out + done,
                )
            else:
                _load_piece(
                    piece, <const int32_t*>piece.data,
                    sel + done if sel != NULL else NULL, row, stop - done,
                    self.missing, self.nowhere, out + done,
                )
            done = stop

    cdef const double* _floats(self, int64_t least, int64_t most) noexcept nogil:
        """The column if its floats can be compared with the keys ``least`` to
        ``most``: in one piece, and none of these the key of a missing one."""
        if self.n_pieces != 1 or self.pieces[0].kind != _S_F8:
            return NULL
        if self.pieces[0].bits != NULL or least <= self.missing <= most:
            return NULL
        if least <= -MOST_WHOLE or most >= MOST_WHOLE:
            return NULL
        return <const double*>self.pieces[0].data

    cdef Py_ssize_t _whole_in_range(
        self, int64_t least, int64_t most, Py_ssize_t lo, Py_ssize_t n, Py_ssize_t* out
    ) noexcept nogil:
        """``_in_range`` with the numbers compared where they lie. -1 for other types
        than int64, and if one of the keys is that of a missing one."""
        cdef Py_ssize_t start, stop, hi = lo + n, m, i, at, kept = 0
        cdef const _Stored* piece
        cdef Py_ssize_t* rows
        cdef int p
        if self.n_pieces == 0 or least <= self.missing <= most:
            return -1
        # (the pieces are of one type)
        if self.pieces[0].kind != _S_I8:
            return -1
        for p in range(self.n_pieces):
            piece = &self.pieces[p]
            if piece.stop <= lo:
                continue
            if piece.start >= hi:
                break
            start = max(lo, piece.start) - piece.start
            stop = min(hi, piece.stop) - piece.start
            rows = out + kept
            m = _range_i8(
                <const int64_t*>piece.data, NULL, start, stop - start, least, most, rows
            )
            for i in range(m):
                at = rows[i]
                # (never beyond the row that is read)
                out[kept] = piece.start + at
                if piece.bits == NULL:
                    kept += 1
                else:
                    at += piece.offset
                    kept += (piece.bits[at >> 3] >> (at & 7)) & 1
        return kept

    def load(
        self, const Py_ssize_t[::1] sel, Py_ssize_t lo, Py_ssize_t n,
        int64_t[::1] out,
    ):
        """Write the keys of ``n`` rows to ``out``: those from ``lo`` on, or the
        first of ``sel``."""
        cdef const Py_ssize_t* sel_p = NULL
        cdef Py_ssize_t i
        cdef PyThreadState* save
        if n <= 0:
            return
        if out.shape[0] < n or (sel is not None and sel.shape[0] < n):
            raise ValueError("fewer rows than asked for")
        if sel is not None:
            sel_p = &sel[0]
            for i in range(n):
                if not 0 <= sel_p[i] < self.size:
                    raise IndexError("no such row")
        elif lo < 0 or lo + n > self.size:
            raise IndexError("no such row")
        save = _release(n)
        self._load(sel_p, lo, n, &out[0])
        _restore(save)

    def mark(self, Py_ssize_t lo, Py_ssize_t hi, int64_t low, uint8_t[::1] table):
        """Set ``table[key - low]`` for the keys of the rows ``lo:hi`` that it has a
        place for. Threads may share it."""
        cdef:
            int64_t keys[KEYS_AT_ONCE]
            Py_ssize_t i, m
            uint64_t at, width = table.shape[0]
        if not 0 <= lo <= hi <= self.size:
            raise IndexError("no such rows")
        with nogil:
            while lo < hi:
                m = min(hi - lo, KEYS_AT_ONCE)
                self._load(NULL, lo, m, keys)
                for i in range(m):
                    at = <uint64_t>keys[i] - <uint64_t>low
                    # (a write takes the cache line from the other threads)
                    if at < width and not table[at]:
                        table[at] = 1
                lo += m

    def marked(
        self, Py_ssize_t lo, Py_ssize_t hi, int64_t low, const uint8_t[::1] table,
        uint8_t[::1] out,
    ):
        """Write to ``out`` whether ``table`` has a mark for the key, for the rows
        ``lo:hi``."""
        cdef:
            int64_t keys[KEYS_AT_ONCE]
            Py_ssize_t i, m
            uint64_t at, width = table.shape[0]
        if not 0 <= lo <= hi <= self.size or out.shape[0] < hi:
            raise IndexError("no such rows")
        with nogil:
            while lo < hi:
                m = min(hi - lo, KEYS_AT_ONCE)
                self._load(NULL, lo, m, keys)
                for i in range(m):
                    at = <uint64_t>keys[i] - <uint64_t>low
                    out[lo + i] = table[at] if at < width else 0
                lo += m


cdef enum:
    # Columns that make one number, and rows made at a time
    _MAX_WORD_KEYS = 8
    WORDS_AT_ONCE = 512


cdef class StoredWords(StoredKeys):
    """Several ``StoredKeys`` as one number, made for the rows of a morsel: each key's
    distance from its ``least`` is a digit in a number system of ``width`` digits. -1
    if a key is outside its digits."""

    cdef void* columns[_MAX_WORD_KEYS]
    cdef int64_t least[_MAX_WORD_KEYS]
    cdef int64_t width[_MAX_WORD_KEYS]
    cdef int n_columns
    # the keys of each column that the other table has (see ``narrow``)
    cdef bint narrowed
    cdef int64_t near_least[_MAX_WORD_KEYS]
    cdef uint64_t near_span[_MAX_WORD_KEYS]

    def add(self, StoredKeys column not None, int64_t least, int64_t width):
        """One more key; the caller sees to it that the number fits an int64."""
        if self.n_columns == _MAX_WORD_KEYS:
            raise ValueError("too many keys")
        if width < 1:
            raise ValueError("a key has no values")
        if self.n_columns and column.size != self.size:
            raise ValueError("columns of different lengths")
        self.size = column.size
        self.keep.append(column)
        self.columns[self.n_columns] = <void*>column
        self.least[self.n_columns] = least
        self.width[self.n_columns] = width
        self.n_columns += 1

    def ends(self, const int64_t[::1] words):
        """The least and the greatest key of each column in ``words``, numbers made by
        this one. None if there are none."""
        cdef:
            uint64_t low[_MAX_WORD_KEYS]
            uint64_t high[_MAX_WORD_KEYS]
            uint64_t word, rest, width, digit
            Py_ssize_t i, found = 0
            int c
        for c in range(self.n_columns):
            low[c] = <uint64_t>INT64_MAX
            high[c] = 0
        with nogil:
            for i in range(words.shape[0]):
                if words[i] < 0:
                    continue
                found += 1
                word = <uint64_t>words[i]
                for c in range(self.n_columns - 1, -1, -1):
                    width = <uint64_t>self.width[c]
                    rest = word // width
                    digit = word - rest * width
                    word = rest
                    low[c] = min(low[c], digit)
                    high[c] = max(high[c], digit)
        if not found:
            return None
        return [
            (self.least[c] + <int64_t>low[c], self.least[c] + <int64_t>high[c])
            for c in range(self.n_columns)
        ]

    def narrow(self, ends):
        """Only rows with keys in ``ends``, the least and the greatest of each column,
        are asked for: a probe may pass over runs of rows with none."""
        cdef int c = 0
        if len(ends) != self.n_columns:
            raise ValueError("ends for other columns")
        for least, most in ends:
            self.near_least[c] = least
            self.near_span[c] = most - least + 1
            c += 1
        self.narrowed = True

    cdef void _load(
        self, const Py_ssize_t* sel, Py_ssize_t lo, Py_ssize_t n, int64_t* out
    ) noexcept nogil:
        cdef:
            int64_t keys[WORDS_AT_ONCE]
            uint8_t outside[WORDS_AT_ONCE]
            Py_ssize_t done = 0, m, i
            uint64_t digit, least, width
            int64_t* words
            int c
        while done < n:
            m = min(n - done, WORDS_AT_ONCE)
            words = out + done
            memset(words, 0, m * sizeof(int64_t))
            memset(outside, 0, m)
            for c in range(self.n_columns):
                (<StoredKeys>self.columns[c])._load(
                    sel + done if sel != NULL else NULL, lo + done, m, keys
                )
                least = <uint64_t>self.least[c]
                width = <uint64_t>self.width[c]
                for i in range(m):
                    digit = <uint64_t>keys[i] - least
                    outside[i] |= digit >= width
                    words[i] = <int64_t>(<uint64_t>words[i] * width + digit)
            for i in range(m):
                if outside[i]:
                    words[i] = -1
            done += m

    cdef Py_ssize_t _near(
        self, Py_ssize_t lo, Py_ssize_t n, int64_t* keys, Py_ssize_t* out
    ) noexcept nogil:
        """``MorselProgram._near`` for the ends of each column (see ``narrow``)."""
        cdef int c
        for c in range(self.n_columns):
            if _outside(
                NULL, self.columns[c], self.near_least[c], self.near_span[c], lo, n
            ):
                return _in_range(
                    NULL, self.columns[c], self.near_least[c], self.near_span[c], lo,
                    n, keys, out,
                )
        return -1


cdef class StoredRange(StoredKeys):
    """The test ``least <= value <= most`` of a column in pieces, with bits of the values
    that are there (those of ``StoredKeys``). For floats the ends may be strict; NaN
    does not pass. ``absent``: only missing ones pass, whatever the ends are."""

    cdef int64_t least
    cdef int64_t most
    cdef double least_float
    cdef double most_float
    cdef bint least_strict
    cdef bint most_strict
    cdef bint absent

    def __init__(
        self, list pieces, least, most, bint least_strict=False, bint most_strict=False,
        bint absent=False,
    ):
        if self.n_pieces and self.pieces[0].kind == _S_F8:
            self.least_float, self.most_float = least, most
        else:
            if least_strict or most_strict:
                raise ValueError("whole numbers have ends that pass")
            self.least, self.most = least, most
        self.least_strict = least_strict
        self.most_strict = most_strict
        self.absent = absent

    cdef Py_ssize_t _keep(
        self, const Py_ssize_t* sel, Py_ssize_t lo, Py_ssize_t n, Py_ssize_t* out
    ) noexcept nogil:
        """The rows that pass, in ``out`` (which may be ``sel``); gives their number."""
        cdef:
            Py_ssize_t done = 0, stop, row, kept = 0, m, i, at
            int p = 0
            const _Stored* piece
            Py_ssize_t* rows
        while done < n:
            row = sel[done] if sel != NULL else lo + done
            while row >= self.pieces[p].stop:
                p += 1
            piece = &self.pieces[p]
            if sel == NULL:
                stop = min(n, piece.stop - lo)
            elif piece.stop == self.size:
                stop = n
            else:
                stop = done + 1
                while stop < n and sel[stop] < piece.stop:
                    stop += 1
            rows = out + kept
            m = self._of_piece(
                piece, sel + done if sel != NULL else NULL, row, stop - done, rows
            )
            if piece.bits != NULL and not self.absent:
                for i in range(m):
                    at = rows[i] - piece.start + piece.offset
                    # (never beyond the row that is read)
                    out[kept] = rows[i]
                    kept += (piece.bits[at >> 3] >> (at & 7)) & 1
            else:
                kept += m
            done = stop
        return kept

    cdef Py_ssize_t _of_piece(
        self, const _Stored* piece, const Py_ssize_t* sel, Py_ssize_t lo, Py_ssize_t n,
        Py_ssize_t* out,
    ) noexcept nogil:
        """The rows of one piece whose value passes, also those that have none."""
        cdef:
            int64_t whole[KEYS_AT_ONCE]
            Py_ssize_t near[KEYS_AT_ONCE]
            Py_ssize_t start = lo - piece.start, m, k, i, at, kept = 0, done = 0
            const int32_t* i4
        if self.absent:
            if piece.bits == NULL:
                return 0
            for i in range(n):
                lo = sel[i] if sel != NULL else piece.start + start + i
                at = lo - piece.start + piece.offset
                out[kept] = lo
                kept += not (piece.bits[at >> 3] >> (at & 7)) & 1
            return kept
        # (the kernels count rows from the piece's first)
        while done < n:
            m = min(n - done, KEYS_AT_ONCE)
            if sel != NULL:
                for i in range(m):
                    near[i] = sel[done + i] - piece.start
            if piece.kind == _S_F8:
                k = _range_f8(
                    <const double*>piece.data, near if sel != NULL else NULL,
                    start + done, m, self.least_float, self.most_float,
                    self.least_strict, self.most_strict, near,
                )
            elif piece.kind == _S_I8:
                k = _range_i8(
                    <const int64_t*>piece.data, near if sel != NULL else NULL,
                    start + done, m, self.least, self.most, near,
                )
            else:
                i4 = <const int32_t*>piece.data
                if sel != NULL:
                    for i in range(m):
                        whole[i] = i4[near[i]]
                else:
                    for i in range(m):
                        whole[i] = i4[start + done + i]
                if sel != NULL:
                    k = 0
                    for i in range(m):
                        near[k] = near[i]
                        k += (whole[i] >= self.least) & (whole[i] <= self.most)
                else:
                    k = _range_i8(whole, NULL, 0, m, self.least, self.most, near)
                    for i in range(k):
                        near[i] += start + done
            for i in range(k):
                out[kept + i] = near[i] + piece.start
            kept += k
            done += m
        return kept

    def keep(
        self, const Py_ssize_t[::1] sel, Py_ssize_t lo, Py_ssize_t n,
        Py_ssize_t[::1] out,
    ):
        """The rows that pass of the ``n`` from ``lo`` on, or of the first of ``sel``,
        which ascend; gives their number."""
        cdef Py_ssize_t i, k
        cdef const Py_ssize_t* sel_p = NULL
        cdef PyThreadState* save
        if n <= 0:
            return 0
        if out.shape[0] < n or (sel is not None and sel.shape[0] < n):
            raise ValueError("fewer rows than asked for")
        if sel is not None:
            sel_p = &sel[0]
            for i in range(n):
                if not (sel_p[i - 1] if i else -1) < sel_p[i] < self.size:
                    raise IndexError("no such row, or rows in no order")
        elif lo < 0 or lo + n > self.size:
            raise IndexError("no such row")
        save = _release(n)
        k = self._keep(sel_p, lo, n, &out[0])
        _restore(save)
        return k


cdef struct _Test:
    int kind
    const void* vals
    const uint8_t* table
    int64_t lo
    int64_t hi
    double a
    double b
    bint a_strict
    bint b_strict


cdef Py_ssize_t _run_test(
    const _Test* test, const Py_ssize_t* sel, Py_ssize_t lo, Py_ssize_t n,
    Py_ssize_t* out,
) noexcept nogil:
    """The rows that pass, in ``out``; gives their number."""
    if test.kind == _T_RANGE_I8:
        return _range_i8(
            <const int64_t*>test.vals, sel, lo, n, test.lo, test.hi, out
        )
    if test.kind == _T_RANGE_F8:
        return _range_f8(
            <const double*>test.vals, sel, lo, n, test.a, test.b,
            test.a_strict, test.b_strict, out,
        )
    if test.kind == _T_CODE:
        return _code_sel(<const uint8_t*>test.vals, test.table, sel, lo, n, out)
    if test.kind == _T_STORED:
        return (<StoredRange>test.vals)._keep(sel, lo, n, out)
    return 0


cdef struct _Probe:
    int kind
    bint unique
    bint carry
    bint packed
    const int64_t* k1
    const int64_t* k2
    # keys that are made for the morsel (StoredKeys), in place of k1 and k2
    void* stored
    void* stored2
    # ``stored`` if it makes one number of several columns
    void* words
    int64_t lo1
    int64_t span1
    int64_t lo2
    int64_t span2
    int64_t kmin
    uint64_t span
    const void* table
    const int64_t* build_keys
    uint64_t n_build
    const int64_t* counts
    const int64_t* offsets
    const int64_t* group_rows


cdef bint _outside(
    const int64_t* vals, void* stored, int64_t least, uint64_t span, Py_ssize_t lo,
    Py_ssize_t n,
) noexcept nogil:
    """Whether the first, the middle and the last of the keys are all outside
    ``least`` and the ``span - 1`` numbers after it."""
    cdef Py_ssize_t rows[3]
    cdef int64_t keys[3]
    cdef int i
    rows[0] = lo
    rows[1] = lo + n // 2
    rows[2] = lo + n - 1
    if stored != NULL:
        (<StoredKeys>stored)._load(rows, 0, 3, keys)
    else:
        for i in range(3):
            keys[i] = vals[rows[i]]
    for i in range(3):
        if <uint64_t>keys[i] - <uint64_t>least < span:
            return False
    return True


cdef Py_ssize_t _in_range(
    const int64_t* vals, void* stored, int64_t least, uint64_t span, Py_ssize_t lo,
    Py_ssize_t n, int64_t* keys, Py_ssize_t* out,
) noexcept nogil:
    """The rows whose keys are ``least`` or one of the ``span - 1`` numbers after it,
    in ``out``; gives their number. (Floats that are no whole number may be there.)"""
    cdef Py_ssize_t i, m
    cdef int64_t most = <int64_t>(<uint64_t>least + span - 1)
    cdef const double* floats
    if span == 0:
        return 0
    if stored == NULL:
        return _range_i8(vals, NULL, lo, n, least, most, out)
    floats = (<StoredKeys>stored)._floats(least, most)
    if floats != NULL:
        return _range_f8(
            floats, NULL, lo, n, <double>least, <double>most, False, False, out
        )
    m = (<StoredKeys>stored)._whole_in_range(least, most, lo, n, out)
    if m >= 0:
        return m
    (<StoredKeys>stored)._load(NULL, lo, n, keys)
    m = _range_i8(keys, NULL, 0, n, least, most, out)
    for i in range(m):
        out[i] += lo
    return m


cdef struct _Operand:
    const int64_t* vals
    # the probe whose build rows reach the column, or -1 for a column of
    # the morsel's own table
    int probe
    # build row -> row of the column's table, or NULL when they are the same
    const Py_ssize_t* below


cdef inline int64_t _operand(
    const _Operand* op, Py_ssize_t row, Py_ssize_t i, const Py_ssize_t* refs,
    Py_ssize_t stride,
) noexcept nogil:
    cdef Py_ssize_t r
    if op.probe < 0:
        return op.vals[row]
    r = refs[op.probe * stride + i]
    if op.below != NULL:
        r = op.below[r]
    return op.vals[r]


# The buffers of a step besides those for build rows: the rows left (twice), places,
# build rows and keys
cdef enum:
    _BUFFERS = 5


cdef class MorselScratch:
    """A worker's buffers for ``MorselProgram.run``: those of a step of ``rows`` rows,
    which stay in the processor's cache, and what the steps of a morsel keep."""

    cdef Py_ssize_t rows
    cdef Py_ssize_t cap
    cdef Py_ssize_t room
    cdef int n_probes
    cdef Py_ssize_t* buffers  # a run of ``cap`` for each buffer, then for each probe
    cdef Py_ssize_t* kept[_MAX_OPS + 1]  # the rows, then those of each probe

    def __cinit__(self, int n_probes, Py_ssize_t rows=8192):
        if not 0 <= n_probes <= _MAX_OPS or rows < 1:
            raise ValueError("no such buffers")
        self.n_probes = n_probes
        self.rows = rows
        self.cap = self.room = 0
        self.buffers = NULL
        memset(self.kept, 0, sizeof(self.kept))
        if not self.lengthen(rows) or not self.make_room(rows, 0):
            raise MemoryError

    def __dealloc__(self):
        cdef int p
        give_memory(self.buffers)
        for p in range(_MAX_OPS + 1):
            give_memory(self.kept[p])

    cdef bint lengthen(self, Py_ssize_t cap) noexcept nogil:
        """Buffers of ``cap`` rows for a step; whether there was memory for them."""
        give_memory(self.buffers)
        self.cap = cap
        self.buffers = <Py_ssize_t*>take_memory(
            (_BUFFERS + self.n_probes) * cap * sizeof(Py_ssize_t)
        )
        return self.buffers != NULL

    cdef bint make_room(self, Py_ssize_t rows, Py_ssize_t used) noexcept nogil:
        """Room to keep ``rows`` rows, and twice as many as before; the ``used`` ones
        stay. Whether there was memory for it."""
        cdef Py_ssize_t room = max(rows, 2 * self.room)
        cdef Py_ssize_t* larger
        cdef int p
        for p in range(self.n_probes + 1):
            larger = <Py_ssize_t*>take_memory(room * sizeof(Py_ssize_t))
            if larger == NULL:
                return False
            if used:
                memcpy(larger, self.kept[p], used * sizeof(Py_ssize_t))
            give_memory(self.kept[p])
            self.kept[p] = larger
        self.room = room
        return True


cdef class MorselProgram:
    """The filters and probes of a join-tree pipeline, run on a morsel in
    one call that gives up the GIL once.

    Between the kernel calls of a morsel the interpreter does a little
    work (pick the buffers, gather the earlier probes' build rows, count),
    and with many workers that work queues for the GIL: every kernel call
    is a release and a re-acquire. Here a morsel is one release.

    Built once per pipeline with the ``add_*`` methods (the arrays they
    are given are kept alive), then ``run`` by every worker with its own
    buffers. Nothing in the program changes after it is built.
    """

    cdef _Test tests[_MAX_OPS]
    cdef _Probe probes[_MAX_OPS]
    cdef int n_tests
    cdef int n_probes
    cdef int post
    cdef _Operand post_left
    cdef _Operand post_right
    cdef list keep

    def __cinit__(self):
        self.n_tests = 0
        self.n_probes = 0
        self.post = -1
        self.keep = []

    @property
    def step_count(self):
        """The number of tests and probes."""
        return self.n_tests + self.n_probes

    cdef _Test* _new_test(self, int kind) except NULL:
        if self.n_tests >= _MAX_OPS:
            raise ValueError("too many tests")
        cdef _Test* t = &self.tests[self.n_tests]
        self.n_tests += 1
        memset(t, 0, sizeof(_Test))
        t.kind = kind
        return t

    def add_empty(self):
        self._new_test(_T_EMPTY)

    def add_range_i8(self, const int64_t[::1] vals, int64_t lo, int64_t hi):
        cdef _Test* t = self._new_test(_T_RANGE_I8)
        self.keep.append(vals)
        t.vals = &vals[0] if vals.shape[0] else NULL
        t.lo = lo
        t.hi = hi

    def add_range_f8(
        self, const double[::1] vals, double a, double b, bint a_strict,
        bint b_strict,
    ):
        cdef _Test* t = self._new_test(_T_RANGE_F8)
        self.keep.append(vals)
        t.vals = &vals[0] if vals.shape[0] else NULL
        t.a = a
        t.b = b
        t.a_strict = a_strict
        t.b_strict = b_strict

    def add_code(self, const uint8_t[::1] codes, const uint8_t[::1] table):
        if table.shape[0] < 256:
            raise ValueError("a code table has 256 entries")
        cdef _Test* t = self._new_test(_T_CODE)
        self.keep.append(codes)
        self.keep.append(table)
        t.vals = &codes[0] if codes.shape[0] else NULL
        t.table = &table[0]

    def add_stored(self, StoredRange test not None):
        cdef _Test* t = self._new_test(_T_STORED)
        self.keep.append(test)
        t.vals = <const void*>test

    cdef _Probe* _new_probe(
        self, int kind, object keys, object keys2,
        object pack, bint unique, bint carry,
    ) except NULL:
        cdef const int64_t[::1] k1, k2
        if self.n_probes >= _MAX_OPS:
            raise ValueError("too many probes")
        cdef _Probe* p = &self.probes[self.n_probes]
        memset(p, 0, sizeof(_Probe))
        p.kind = kind
        p.unique = unique
        p.carry = carry
        self.keep.append(keys)
        if isinstance(keys, StoredKeys):
            p.stored = <void*>keys
            if isinstance(keys, StoredWords):
                p.words = <void*>keys
        else:
            k1 = keys
            p.k1 = &k1[0] if k1.shape[0] else NULL
        if pack is not None:
            if keys2 is None:
                raise ValueError("a packed key has two columns")
            if isinstance(keys2, StoredKeys) != isinstance(keys, StoredKeys):
                raise ValueError("both columns of a packed key are stored, or none")
            self.keep.append(keys2)
            p.packed = True
            if isinstance(keys2, StoredKeys):
                p.stored2 = <void*>keys2
            else:
                k2 = keys2
                p.k2 = &k2[0] if k2.shape[0] else NULL
            p.lo1, p.span1, p.lo2, p.span2 = pack
        self.n_probes += 1
        return p

    def add_probe_empty(
        self, k1, k2, pack, bint carry
    ):
        self._new_probe(_P_EMPTY, k1, k2, pack, True, carry)

    def add_probe_member(
        self, k1, k2, pack, bint carry,
        const uint8_t[::1] table, int64_t kmin,
    ):
        cdef _Probe* p = self._new_probe(_P_MEMBER, k1, k2, pack, True, False)
        self.keep.append(table)
        p.table = &table[0] if table.shape[0] else NULL
        p.span = <uint64_t>table.shape[0]
        p.kmin = kmin

    def add_probe_dense(
        self, k1, k2, pack, bint carry,
        const int32_t[::1] pos, int64_t kmin,
    ):
        cdef _Probe* p = self._new_probe(_P_DENSE, k1, k2, pack, True, carry)
        self.keep.append(pos)
        p.table = &pos[0] if pos.shape[0] else NULL
        p.span = <uint64_t>pos.shape[0]
        p.kmin = kmin

    def add_probe_sparse(
        self, k1, k2, pack, bint carry,
        const int32_t[::1] pos, int64_t kmin, const int64_t[::1] build_keys,
    ):
        cdef _Probe* p = self._new_probe(_P_SPARSE, k1, k2, pack, True, carry)
        self.keep.append(pos)
        self.keep.append(build_keys)
        p.table = &pos[0] if pos.shape[0] else NULL
        p.span = <uint64_t>pos.shape[0]
        p.kmin = kmin
        p.build_keys = &build_keys[0] if build_keys.shape[0] else NULL
        p.n_build = <uint64_t>build_keys.shape[0]

    def add_probe_unique(
        self, k1, k2, pack, bint carry,
        const int64_t[::1] slots,
    ):
        cdef _Probe* p = self._new_probe(_P_UNIQUE, k1, k2, pack, True, carry)
        self.keep.append(slots)
        p.table = &slots[0]
        p.span = <uint64_t>(slots.shape[0] // 2 - 1)

    def add_probe_multi(
        self, k1, k2, pack, bint carry,
        const int64_t[::1] slots, const int64_t[::1] counts,
        const int64_t[::1] offsets, const int64_t[::1] group_rows,
    ):
        cdef _Probe* p = self._new_probe(_P_MULTI, k1, k2, pack, False, carry)
        self.keep.extend([slots, counts, offsets, group_rows])
        p.table = &slots[0]
        p.span = <uint64_t>(slots.shape[0] // 2 - 1)
        p.counts = &counts[0] if counts.shape[0] else NULL
        p.offsets = &offsets[0] if offsets.shape[0] else NULL
        p.group_rows = &group_rows[0] if group_rows.shape[0] else NULL

    cdef int _set_operand(
        self, _Operand* op, const int64_t[::1] vals, int probe,
        const Py_ssize_t[::1] below,
    ) except -1:
        if probe >= self.n_probes:
            raise ValueError("no such probe")
        if probe >= 0 and not self.probes[probe].carry:
            raise ValueError("the probe keeps no build rows")
        self.keep.append(vals)
        op.vals = &vals[0] if vals.shape[0] else NULL
        op.probe = probe
        op.below = NULL
        if below is not None:
            self.keep.append(below)
            op.below = &below[0] if below.shape[0] else NULL
        return 0

    def set_post(
        self, int compare,
        const int64_t[::1] left, int left_probe, const Py_ssize_t[::1] left_below,
        const int64_t[::1] right, int right_probe,
        const Py_ssize_t[::1] right_below,
    ):
        """Keep the joined rows where ``left <compare> right`` (0 ``==``, 1
        ``!=``, 2 ``<``, 3 ``<=``, 4 ``>``, 5 ``>=``). Each side is an int64
        column of the morsel's own table (probe -1) or of a table reached
        through the build rows of probe ``*_probe``, mapped through
        ``*_below`` when given."""
        if compare < 0 or compare > 5:
            raise ValueError("unknown comparison")
        self._set_operand(&self.post_left, left, left_probe, left_below)
        self._set_operand(&self.post_right, right, right_probe, right_below)
        self.post = compare

    cdef void _follow(
        self, Py_ssize_t* ref0, Py_ssize_t stride, const bint* ran, int but,
        const Py_ssize_t* pos, Py_ssize_t m,
    ) noexcept nogil:
        """Keep the places ``pos`` of the build rows of the probes that ``ran``, except
        probe ``but``. (``pos`` ascends and never runs ahead of its place.)"""
        cdef Py_ssize_t i
        cdef Py_ssize_t* ref
        cdef int q
        for q in range(self.n_probes):
            if q == but or not ran[q] or not self.probes[q].carry:
                continue
            ref = ref0 + q * stride
            for i in range(m):
                ref[i] = ref[pos[i]]

    cdef Py_ssize_t _near(
        self, const _Probe* probe, Py_ssize_t lo, Py_ssize_t n, int64_t* keys,
        Py_ssize_t* out,
    ) noexcept nogil:
        """The rows ``lo:lo + n`` whose keys are not below or above all those of the
        build side, in ``out``; gives their number. -1, at the price of a few reads,
        if they may be many. (A table in the order of its dates has long runs without
        one.)"""
        if probe.packed:
            if _outside(probe.k1, probe.stored, probe.lo1, probe.span1, lo, n):
                return _in_range(
                    probe.k1, probe.stored, probe.lo1, probe.span1, lo, n, keys, out
                )
            if _outside(probe.k2, probe.stored2, probe.lo2, probe.span2, lo, n):
                return _in_range(
                    probe.k2, probe.stored2, probe.lo2, probe.span2, lo, n, keys, out
                )
        elif probe.words != NULL and (<StoredWords>probe.words).narrowed:
            return (<StoredWords>probe.words)._near(lo, n, keys, out)
        elif probe.kind in (_P_MEMBER, _P_DENSE, _P_SPARSE):
            if _outside(probe.k1, probe.stored, probe.kmin, probe.span, lo, n):
                return _in_range(
                    probe.k1, probe.stored, probe.kmin, probe.span, lo, n, keys, out
                )
        return -1

    @cython.boundscheck(False)
    @cython.wraparound(False)
    cdef Py_ssize_t _step(
        self,
        const Py_ssize_t* sel,
        Py_ssize_t lo,
        Py_ssize_t n,
        const int32_t* order,
        MorselScratch into,
        int64_t* stats,
        const Py_ssize_t** live,
    ) noexcept nogil:
        """Run ``n`` rows: those of ``sel``, or from ``lo`` on. Gives the number of
        rows left, which are in ``live[0]`` (as ``sel`` if all of them are), with the
        build rows of each carrying probe in ``into``. Minus the length that a
        fan-out probe needs if the buffers are too short."""
        cdef Py_ssize_t cap = into.cap, stride = into.cap
        cdef Py_ssize_t i, m, row
        cdef Py_ssize_t k
        cdef int e, p, q
        cdef bint carried = False
        cdef Py_ssize_t* a = into.buffers
        cdef Py_ssize_t* b = a + cap
        cdef Py_ssize_t* pos = b + cap
        cdef Py_ssize_t* right = pos + cap
        cdef int64_t* keys = <int64_t*>(right + cap)
        cdef Py_ssize_t* ref0 = right + 2 * cap
        cdef Py_ssize_t* out
        cdef Py_ssize_t* out_right
        cdef Py_ssize_t* ref
        cdef const int64_t* pk
        cdef const Py_ssize_t* psel
        cdef Py_ssize_t plo
        cdef _Probe* probe
        cdef bint ran[_MAX_OPS]
        cdef int64_t lv, rv
        cdef bint keep_row

        for p in range(self.n_probes):
            ran[p] = False
        if sel == NULL:
            for e in range(self.n_tests + self.n_probes):
                p = order[e] - self.n_tests
                m = self._near(&self.probes[p], lo, n, keys, a) if p >= 0 else -1
                if m < 0:
                    continue
                stats[2 * order[e]] += n - m
                sel = a
                n = m
                break

        for e in range(self.n_tests + self.n_probes):
            if n == 0:
                break
            if order[e] < self.n_tests:
                out = b if sel == a else a
                m = _run_test(&self.tests[order[e]], sel, lo, n, out)
                stats[2 * order[e]] += n
                stats[2 * order[e] + 1] += m
                if m < n and carried:
                    # both lists ascend: where the rows left were
                    k = 0
                    for i in range(m):
                        while (sel[k] if sel != NULL else lo + k) != out[i]:
                            k += 1
                        pos[i] = k
                        k += 1
                    self._follow(ref0, stride, ran, -1, pos, m)
                sel = out
                n = m
                continue
            p = order[e] - self.n_tests
            probe = &self.probes[p]
            out = b if sel == a else a
            out_right = ref0 + p * stride if probe.carry else right
            if probe.packed and probe.stored != NULL:
                (<StoredKeys>probe.stored)._load(sel, lo, n, keys)
                # (free until the probe)
                (<StoredKeys>probe.stored2)._load(sel, lo, n, <int64_t*>pos)
                _pack2(
                    keys, <int64_t*>pos, NULL, 0, n, probe.lo1, probe.span1,
                    probe.lo2, probe.span2, keys,
                )
                pk = keys
                psel = NULL
                plo = 0
            elif probe.packed:
                _pack2(
                    probe.k1, probe.k2, sel, lo, n, probe.lo1, probe.span1,
                    probe.lo2, probe.span2, keys,
                )
                pk = keys
                psel = NULL
                plo = 0
            elif probe.stored != NULL:
                (<StoredKeys>probe.stored)._load(sel, lo, n, keys)
                pk = keys
                psel = NULL
                plo = 0
            else:
                pk = probe.k1
                psel = sel
                plo = lo
            if probe.kind == _P_MEMBER:
                m = _probe_member(
                    pk, psel, plo, n, <const uint8_t*>probe.table, probe.span,
                    probe.kmin, out, pos,
                )
            elif probe.kind == _P_DENSE:
                m = _probe_dense(
                    pk, psel, plo, n, <const int32_t*>probe.table, probe.span,
                    probe.kmin, out, pos, out_right,
                )
            elif probe.kind == _P_SPARSE:
                m = _probe_sparse(
                    pk, psel, plo, n, <const int32_t*>probe.table, probe.span,
                    probe.kmin, probe.build_keys, probe.n_build, out, pos,
                    out_right,
                )
            elif probe.kind == _P_UNIQUE:
                m = _probe_unique(
                    pk, psel, plo, n, <const int64_t*>probe.table, probe.span,
                    out, pos, out_right,
                )
            elif probe.kind == _P_MULTI:
                m = _probe_multi(
                    pk, psel, plo, n, <const int64_t*>probe.table, probe.span,
                    probe.counts, probe.offsets, probe.group_rows, cap, out,
                    pos, out_right,
                )
                if m < 0:
                    return m
            else:
                m = 0
            ran[p] = True
            carried = carried or probe.carry
            stats[2 * order[e]] += n
            stats[2 * order[e] + 1] += m
            if not (probe.unique and m == n):
                if probe.packed or probe.stored != NULL:
                    # the probe saw the morsel's keys in order: back to rows
                    if sel == NULL:
                        for i in range(m):
                            out[i] = lo + pos[i]
                    else:
                        for i in range(m):
                            out[i] = sel[pos[i]]
                sel = out
                # the earlier probes' build rows follow the surviving rows
                if probe.unique:
                    self._follow(ref0, stride, ran, p, pos, m)
                else:
                    for q in range(self.n_probes):
                        if q == p or not ran[q] or not self.probes[q].carry:
                            continue
                        ref = ref0 + q * stride
                        for i in range(m):
                            right[i] = ref[pos[i]]
                        memcpy(ref, right, m * sizeof(Py_ssize_t))
            n = m

        if n > 0 and self.post >= 0:
            out = b if sel == a else a
            m = 0
            for i in range(n):
                row = sel[i] if sel != NULL else lo + i
                lv = _operand(&self.post_left, row, i, ref0, stride)
                rv = _operand(&self.post_right, row, i, ref0, stride)
                if self.post == _C_EQ:
                    keep_row = lv == rv
                elif self.post == _C_NE:
                    keep_row = lv != rv
                elif self.post == _C_LT:
                    keep_row = lv < rv
                elif self.post == _C_LE:
                    keep_row = lv <= rv
                elif self.post == _C_GT:
                    keep_row = lv > rv
                else:
                    keep_row = lv >= rv
                if keep_row:
                    out[m] = row
                    for q in range(self.n_probes):
                        if ran[q] and self.probes[q].carry:
                            ref0[q * stride + m] = ref0[q * stride + i]
                    m += 1
            if m < n:
                sel = out
                n = m
        live[0] = sel
        return n

    @cython.boundscheck(False)
    @cython.wraparound(False)
    def run(
        self,
        const Py_ssize_t[::1] rows,
        Py_ssize_t lo,
        Py_ssize_t hi,
        const int32_t[::1] order,
        MorselScratch scratch,
    ):
        """Run the morsel ``lo:hi`` (``rows``: its rows when the table came with a
        selection, else None), a few thousand rows at a time. ``order`` lists the
        tests (0 on, as added), and the probes after them, as they are to run; no
        test comes after a fan-out probe.

        Returns ``(n, kept, built, seen)``: the number of rows left, these rows (None:
        all of the morsel's), the build rows of each carrying probe, and for each
        test and probe how many rows it saw and kept, one after the other."""
        cdef Py_ssize_t n = hi - lo, done = 0, total = 0, m, k, i
        cdef int e, p, n_ops = self.n_tests + self.n_probes
        cdef bint listed = False, failed = False, fanned = False
        cdef bint ran[2 * _MAX_OPS]
        cdef int64_t stats[4 * _MAX_OPS]
        cdef const Py_ssize_t* given = NULL
        cdef const Py_ssize_t* sel
        cdef const Py_ssize_t* live = NULL
        cdef Py_ssize_t* to
        cdef PyThreadState* save

        if n < 0:
            raise ValueError("a morsel ends after it begins")
        if scratch.n_probes < self.n_probes:
            raise ValueError("the buffers are for fewer probes")
        if rows is not None:
            if rows.shape[0] != n:
                raise ValueError("rows must hold the morsel's rows")
            given = &rows[0] if n else NULL
        if order.shape[0] != n_ops:
            raise ValueError("order must list every test and probe once")
        for p in range(n_ops):
            ran[p] = False
            stats[2 * p] = 0
            stats[2 * p + 1] = 0
        for e in range(n_ops):
            p = order[e]
            if p < 0 or p >= n_ops or ran[p]:
                raise ValueError("order must list every test and probe once")
            ran[p] = True
            if p >= self.n_tests:
                fanned = fanned or not self.probes[p - self.n_tests].unique
            elif fanned:
                raise ValueError("a test after a fan-out probe")

        save = _release(n)
        while done < n:
            m = min(scratch.rows, n - done)
            sel = given + done if given != NULL else NULL
            k = self._step(
                sel, lo + done, m, &order[0] if n_ops else NULL, scratch,
                stats, &live,
            )
            if k < 0:
                if not scratch.lengthen(-k):
                    failed = True
                    break
                continue  # (the step is run again)
            if total + k > scratch.room and not scratch.make_room(total + k, total):
                failed = True
                break
            to = scratch.kept[0]
            if live != sel and not listed:
                # the first step that did not keep all of its rows
                listed = True
                for i in range(done):
                    to[i] = given[i] if given != NULL else lo + i
            if listed:
                if live != NULL:
                    memcpy(to + total, live, k * sizeof(Py_ssize_t))
                else:
                    for i in range(k):
                        to[total + i] = lo + done + i
            for p in range(self.n_probes):
                if self.probes[p].carry:
                    memcpy(
                        scratch.kept[p + 1] + total,
                        scratch.buffers + (_BUFFERS + p) * scratch.cap,
                        k * sizeof(Py_ssize_t),
                    )
            total += k
            done += m
        _restore(save)
        if failed:
            raise MemoryError
        kept, built = self._copies(total, listed, scratch)
        seen = [stats[p] for p in range(2 * n_ops)]
        return total, kept, built, seen

    cdef tuple _copies(self, Py_ssize_t n, bint listed, MorselScratch scratch):
        """The ``n`` rows kept (None if not ``listed``) and those of the carrying
        probes in arrays of their own, filled under one release of the GIL."""
        cdef int p, k = 0
        cdef Py_ssize_t* targets[_MAX_OPS + 1]
        cdef const Py_ssize_t* sources[_MAX_OPS + 1]
        cdef cnp.ndarray arr
        cdef cnp.npy_intp dims[1]
        cdef PyThreadState* save
        dims[0] = n
        rows = None
        built = []
        for p in range(self.n_probes + 1):
            if not (self.probes[p - 1].carry if p else listed):
                continue
            arr = cnp.PyArray_EMPTY(1, dims, cnp.NPY_INTP, 0)
            if p:
                built.append(arr)
            else:
                rows = arr
            targets[k] = <Py_ssize_t*>cnp.PyArray_DATA(arr)
            sources[k] = scratch.kept[p]
            k += 1
        save = _release(n * k)
        if n:
            for p in range(k):
                memcpy(targets[p], sources[p], n * sizeof(Py_ssize_t))
        _restore(save)
        return rows, built
