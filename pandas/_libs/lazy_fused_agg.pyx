"""Fused filter+aggregate kernel for the lazy engine's hot path.

Single pass over the input: range predicates evaluate into an L1-resident
chunk mask (one tight vectorizable loop per predicate), then accumulators
consume the masked chunk — the filtered intermediate never materializes.
Probe that motivated this (q6 @ SF-3, 18M rows): fused C loop 10.8 ms on
8 threads vs 70 ms through materializing operators and ~26 ms for Polars.

Threading is driven from Python over row slices (the lazy_join pattern);
this kernel releases the GIL. Predicates are closed ranges [lo, hi] over
int64 (datetimes) or float64 columns; open bounds pass INT64_MIN/MAX or
±inf. Aggregations: 0 = sum(a), 1 = sum(a*b), 2 = count, 3 = min(a),
4 = max(a).
"""

cimport cython
from libc.stdint cimport (
    INT64_MIN,
    int64_t as c_int64_t,
)
from libc.string cimport (
    memcpy,
    memset,
)
from libc.stdlib cimport (
    free,
    malloc,
)

import numpy as np

cimport numpy as cnp

from pandas._libs.lazy_sums cimport add_exactly

cnp.import_array()

# The header's int64_t is C's (long long on macOS, where NumPy's is long), so
# int64 columns are passed to it through a cast.
cdef extern from "pandas/lazy_select.h":
    int pandas_lazy_select_simd() noexcept nogil
    int pandas_lazy_select_limit(int most) noexcept nogil
    int pandas_lazy_select_compares() noexcept nogil
    size_t pandas_lazy_range_rows_i64(
        const c_int64_t* vals, size_t start, size_t end,
        c_int64_t lo, c_int64_t hi, cnp.intp_t* out,
    ) noexcept nogil
    size_t pandas_lazy_range_rows_f64(
        const double* vals, size_t start, size_t end, double lo, double hi,
        int lo_strict, int hi_strict, cnp.intp_t* out,
    ) noexcept nogil
    size_t pandas_lazy_range_code_rows_i64(
        const c_int64_t* vals, size_t start, size_t end,
        c_int64_t lo, c_int64_t hi,
        const cnp.uint8_t* codes, const cnp.uint8_t* table, cnp.intp_t* out,
    ) noexcept nogil
    size_t pandas_lazy_range_code_rows_f64(
        const double* vals, size_t start, size_t end, double lo, double hi,
        int lo_strict, int hi_strict,
        const cnp.uint8_t* codes, const cnp.uint8_t* table, cnp.intp_t* out,
    ) noexcept nogil
    size_t pandas_lazy_compare_rows_i64(
        const c_int64_t* a, const c_int64_t* b, size_t start, size_t end,
        int op, int nat, cnp.intp_t* out, size_t room,
    ) noexcept nogil

# Whether the selection kernels below hand their rows to the vector
# implementation (pandas/_libs/simd/lazy_select.cpp, chosen for this CPU at
# run time) or run their portable loops.
cdef bint _simd = pandas_lazy_select_simd() != 0
# The same for the kernels that compare two columns, which not every
# vector implementation speeds up.
cdef bint _simd_compare = pandas_lazy_select_compares() != 0


def simd_available():
    """Does this build have vector selection kernels for this CPU?"""
    return pandas_lazy_select_simd() != 0


def simd_level(most=None):
    """The vector implementation of the selection kernels on this CPU: 2 for
    AVX-512F, 1 for AVX2 or NEON, 0 for none. With an argument, use at most that
    level from now on (for tests and A/B runs) and return the level that
    was in use; a level the CPU lacks is never used."""
    global _simd, _simd_compare
    cdef int before = pandas_lazy_select_simd()
    if most is not None:
        from pandas._libs import (
            lazy_morsel,
            lazy_string,
        )

        pandas_lazy_select_limit(most)
        _simd = pandas_lazy_select_simd() != 0
        _simd_compare = pandas_lazy_select_compares() != 0
        lazy_morsel._limit_simd(most)
        lazy_string._limit_simd(most)
    return before


def use_simd(enable=None):
    """Are the vector selection kernels in use? With an argument, switch
    them (on only where available) and return the previous setting."""
    global _simd, _simd_compare
    cdef bint before = _simd
    if enable is not None:
        from pandas._libs import lazy_morsel

        _simd = bool(enable) and pandas_lazy_select_simd() != 0
        _simd_compare = _simd and pandas_lazy_select_compares() != 0
        lazy_morsel._set_simd(_simd)
    return before


DEF CHUNK = 4096
# Grouped sums over at most LANES_MAX_GROUPS groups keep LANES copies of
# their tables (see ``_run_grouped``).
DEF LANES = 4
DEF LANES_MAX_GROUPS = 4096


@cython.boundscheck(False)
@cython.wraparound(False)
def fused_filter_aggs(
    list i64_cols,
    cnp.ndarray[cnp.int64_t, ndim=1] i64_lo,
    cnp.ndarray[cnp.int64_t, ndim=1] i64_hi,
    list f64_cols,
    cnp.ndarray[cnp.float64_t, ndim=1] f64_lo,
    cnp.ndarray[cnp.float64_t, ndim=1] f64_hi,
    cnp.ndarray[cnp.int64_t, ndim=1] agg_kinds,
    list agg_a,
    list agg_b,
    Py_ssize_t start,
    Py_ssize_t end,
):
    """Return (accumulators: float64[n_aggs], rows_kept: int64) over [start, end)."""
    cdef Py_ssize_t n_i64 = len(i64_cols)
    cdef Py_ssize_t n_f64 = len(f64_cols)
    cdef Py_ssize_t n_aggs = agg_kinds.shape[0]

    # Flatten column pointers into typed memoryview arrays of pointers.
    cdef cnp.int64_t** ip = NULL
    cdef double** fp = NULL
    cdef double** ap = NULL
    cdef double** bp = NULL
    cdef cnp.ndarray arr
    cdef Py_ssize_t k
    cdef cnp.int64_t kept = 0
    cdef cnp.ndarray[cnp.float64_t, ndim=1] out_v

    ip = <cnp.int64_t**>malloc(max(n_i64, 1) * sizeof(cnp.int64_t*))
    fp = <double**>malloc(max(n_f64, 1) * sizeof(double*))
    ap = <double**>malloc(max(n_aggs, 1) * sizeof(double*))
    bp = <double**>malloc(max(n_aggs, 1) * sizeof(double*))
    if ip == NULL or fp == NULL or ap == NULL or bp == NULL:
        free(ip)
        free(fp)
        free(ap)
        free(bp)
        raise MemoryError()

    try:
        for k in range(n_i64):
            arr = i64_cols[k]
            ip[k] = <cnp.int64_t*>arr.data
        for k in range(n_f64):
            arr = f64_cols[k]
            fp[k] = <double*>arr.data
        for k in range(n_aggs):
            arr = agg_a[k]
            ap[k] = <double*>arr.data
            if agg_b[k] is not None:
                arr = agg_b[k]
                bp[k] = <double*>arr.data
            else:
                bp[k] = NULL

        out = np.zeros(n_aggs, dtype=np.float64)
        # min/max slots start "unset": NaN sentinel checked via x != x.
        out[np.isin(np.asarray(agg_kinds), (3, 4))] = np.nan
        out_v = out
        with nogil:
            kept = _run(
                ip, <cnp.int64_t*>i64_lo.data, <cnp.int64_t*>i64_hi.data, n_i64,
                fp, <double*>f64_lo.data, <double*>f64_hi.data, n_f64,
                <cnp.int64_t*>agg_kinds.data, ap, bp, n_aggs,
                start, end, <double*>out_v.data,
            )
        return out, kept
    finally:
        free(ip)
        free(fp)
        free(ap)
        free(bp)


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
cdef cnp.int64_t _run(
    cnp.int64_t** ip, cnp.int64_t* ilo, cnp.int64_t* ihi, Py_ssize_t n_i64,
    double** fp, double* flo, double* fhi, Py_ssize_t n_f64,
    cnp.int64_t* kinds, double** ap, double** bp, Py_ssize_t n_aggs,
    Py_ssize_t start, Py_ssize_t end, double* out,
) noexcept nogil:
    # Kept rows of a chunk travel as positions, not as a byte mask: the
    # first predicate writes them without branching, each further predicate
    # and each aggregate then touches only the survivors.  A reduction over
    # doubles cannot be vectorised without reordering the sum, so the mask
    # form paid a scalar pass over every row per column (q6: 2% kept).
    # Rows are still summed in row order.
    cdef cnp.uint16_t idx[CHUNK]
    # the vector kernel's rows of a chunk, before they shrink to ``idx``
    cdef cnp.intp_t rows[CHUNK]
    cdef bint simd = _simd
    cdef Py_ssize_t c, i, j, k, m, p, a, r
    cdef cnp.int64_t kept = 0
    cdef cnp.int64_t* icol
    cdef double* fcol
    cdef double* acol
    cdef double* bcol
    cdef double acc, mn, mx, v
    cdef cnp.int64_t lo_i, hi_i
    cdef double lo_f, hi_f
    cdef bint first

    for c in range(start, end, CHUNK):
        m = end - c
        if m > CHUNK:
            m = CHUNK
        k = 0
        if n_i64 > 0:
            icol = ip[0] + c
            lo_i = ilo[0]
            hi_i = ihi[0]
            if simd:
                k = pandas_lazy_range_rows_i64(
                    <const c_int64_t*>icol, 0, m, lo_i, hi_i, rows
                )
                for i in range(k):
                    idx[i] = <cnp.uint16_t>rows[i]
            else:
                for i in range(m):
                    idx[k] = <cnp.uint16_t>i
                    k += (icol[i] >= lo_i) & (icol[i] <= hi_i)
        elif n_f64 > 0:
            fcol = fp[0] + c
            lo_f = flo[0]
            hi_f = fhi[0]
            if simd:
                k = pandas_lazy_range_rows_f64(
                    fcol, 0, m, lo_f, hi_f, 0, 0, rows
                )
                for i in range(k):
                    idx[i] = <cnp.uint16_t>rows[i]
            else:
                for i in range(m):
                    idx[k] = <cnp.uint16_t>i
                    k += (fcol[i] >= lo_f) & (fcol[i] <= hi_f)
        else:
            for i in range(m):
                idx[i] = <cnp.uint16_t>i
            k = m
        for p in range(1, n_i64):
            if k == 0:
                break
            icol = ip[p] + c
            lo_i = ilo[p]
            hi_i = ihi[p]
            j = 0
            for i in range(k):
                r = idx[i]
                idx[j] = <cnp.uint16_t>r
                j += (icol[r] >= lo_i) & (icol[r] <= hi_i)
            k = j
        for p in range(0 if n_i64 > 0 else 1, n_f64):
            if k == 0:
                break
            fcol = fp[p] + c
            lo_f = flo[p]
            hi_f = fhi[p]
            j = 0
            for i in range(k):
                r = idx[i]
                idx[j] = <cnp.uint16_t>r
                j += (fcol[r] >= lo_f) & (fcol[r] <= hi_f)
            k = j
        if k == 0:
            continue
        for a in range(n_aggs):
            acol = ap[a] + c if ap[a] != NULL else NULL
            if kinds[a] == 0:  # sum(a)
                acc = 0.0
                for i in range(k):
                    acc += acol[idx[i]]
                out[a] += acc
            elif kinds[a] == 1:  # sum(a*b)
                bcol = bp[a] + c
                acc = 0.0
                for i in range(k):
                    r = idx[i]
                    acc += acol[r] * bcol[r]
                out[a] += acc
            elif kinds[a] == 2:  # count
                pass  # counted once below
            elif kinds[a] == 3:  # min(a)
                first = out[a] != out[a]  # NaN sentinel means "unset"
                mn = out[a]
                for i in range(k):
                    v = acol[idx[i]]
                    if first or v < mn:
                        mn = v
                        first = 0
                out[a] = mn
            elif kinds[a] == 4:  # max(a)
                first = out[a] != out[a]
                mx = out[a]
                for i in range(k):
                    v = acol[idx[i]]
                    if first or v > mx:
                        mx = v
                        first = 0
                out[a] = mx
        kept += k
    for a in range(n_aggs):
        if kinds[a] == 2:
            out[a] = <double>kept
    return kept


@cython.boundscheck(False)
@cython.wraparound(False)
def fused_filter_group_aggs(
    list i64_cols,
    cnp.ndarray[cnp.int64_t, ndim=1] i64_lo,
    cnp.ndarray[cnp.int64_t, ndim=1] i64_hi,
    list f64_cols,
    cnp.ndarray[cnp.float64_t, ndim=1] f64_lo,
    cnp.ndarray[cnp.float64_t, ndim=1] f64_hi,
    cnp.ndarray[cnp.int64_t, ndim=1] agg_kinds,
    list agg_a,
    list agg_b,
    list agg_c,
    object codes,
    Py_ssize_t n_groups,
    Py_ssize_t start,
    Py_ssize_t end,
    list key_bytes=None,
    object key_cards=None,
    list key_luts=None,
    bint exact=False,
):
    """Grouped fused filter+aggregate over [start, end).

    ``codes`` are dense int64 group ids in [0, n_groups); or None, with
    the ids given by ``key_bytes`` (one uint8 array per key) and
    ``key_luts`` (per key, 256 uint8 entries: a byte's dense code) and
    ``key_cards`` (int64, each key's number of codes): the id is the
    codes' mixed-radix number, formed chunk by chunk, so no row-sized id
    column is written or read. A byte whose code is not below the key's
    cardinality raises ValueError. Agg kinds: 0 sum(a), 1 sum(a*b), 2 count, 3
    min(a), 4 max(a), 5 sum(a*(1-b)), 6 sum(a*(1-b)*(1+c)). Returns
    (out[n_aggs, n_groups], counts[n_groups], first[n_groups]), ``first``
    being the first kept row of each group (-1: none): group-by output
    is in order of first appearance, which the ids' order is not.

    A NaN among the kept rows of a summed column makes its group's sum
    NaN (nothing is skipped): callers that need skip-NaN sums check the
    sums and fall back. ``exact``: make up for rounding, as eager pandas does
    (q1 takes a quarter longer).
    """
    cdef Py_ssize_t n_i64 = len(i64_cols)
    cdef Py_ssize_t n_f64 = len(f64_cols)
    cdef Py_ssize_t n_aggs = agg_kinds.shape[0]
    cdef Py_ssize_t n_kb = 0 if key_bytes is None else len(key_bytes)
    cdef Py_ssize_t n_sums = 0
    cdef cnp.int64_t** ip = NULL
    cdef double** fp = NULL
    cdef double** ap = NULL
    cdef double** bp = NULL
    cdef double** cp = NULL
    cdef cnp.uint8_t** kb = NULL
    cdef cnp.uint8_t** kl = NULL
    cdef cnp.int64_t* code_p = NULL
    cdef cnp.int64_t* card_p = NULL
    cdef cnp.ndarray arr
    cdef cnp.ndarray[cnp.int64_t, ndim=1] codes_v
    cdef cnp.ndarray[cnp.int64_t, ndim=1] cards_v
    cdef cnp.ndarray[cnp.uint8_t, ndim=1] kb_v
    cdef Py_ssize_t k, g, s_at
    cdef cnp.int64_t radix = 1
    cdef int failed = 0

    if codes is None:
        if n_kb == 0 or key_cards is None or key_luts is None:
            raise ValueError("group ids need codes or key bytes")
        if len(key_luts) != n_kb:
            raise ValueError("one code table per key")
        cards_v = np.ascontiguousarray(key_cards, dtype=np.int64)
        if cards_v.shape[0] != n_kb:
            raise ValueError("one cardinality per key")
        for k in range(n_kb):
            if cards_v[k] < 1 or cards_v[k] > 256:
                raise ValueError("a byte key's cardinality is 1 to 256")
            radix *= cards_v[k]
        if radix > n_groups:
            raise ValueError("n_groups is too small for the keys")
        card_p = <cnp.int64_t*>cards_v.data
    else:
        codes_v = codes
        code_p = <cnp.int64_t*>codes_v.data
        if end > codes_v.shape[0]:
            raise ValueError("end is past the codes")
    for k in range(n_aggs):
        if agg_kinds[k] in (0, 1, 5, 6):
            n_sums += 1

    ip = <cnp.int64_t**>malloc(max(n_i64, 1) * sizeof(cnp.int64_t*))
    fp = <double**>malloc(max(n_f64, 1) * sizeof(double*))
    ap = <double**>malloc(max(n_aggs, 1) * sizeof(double*))
    bp = <double**>malloc(max(n_aggs, 1) * sizeof(double*))
    cp = <double**>malloc(max(n_aggs, 1) * sizeof(double*))
    kb = <cnp.uint8_t**>malloc(max(n_kb, 1) * sizeof(cnp.uint8_t*))
    kl = <cnp.uint8_t**>malloc(max(n_kb, 1) * sizeof(cnp.uint8_t*))
    if (
        ip == NULL or fp == NULL or ap == NULL or bp == NULL or cp == NULL
        or kb == NULL or kl == NULL
    ):
        free(kl)
        free(ip)
        free(fp)
        free(ap)
        free(bp)
        free(cp)
        free(kb)
        raise MemoryError()
    out = np.zeros((n_aggs, n_groups), dtype=np.float64)
    # ``lanes`` copies of the tables, used in turn by consecutive rows (see
    # ``_run_grouped``); one more slot per copy: rows the filter drops are
    # counted and summed there
    cdef Py_ssize_t lanes = LANES if n_groups <= LANES_MAX_GROUPS else 1
    cdef Py_ssize_t lane
    counts = np.zeros((lanes, n_groups + 1), dtype=np.int64)
    acc = np.zeros((max(n_sums, 1), lanes, n_groups + 1), dtype=np.float64)
    cdef cnp.ndarray[cnp.float64_t, ndim=2] out_v = out
    cdef cnp.ndarray[cnp.int64_t, ndim=2] cnt_v = counts
    cdef cnp.ndarray[cnp.float64_t, ndim=3] acc_v = acc
    cdef cnp.ndarray[cnp.float64_t, ndim=3] lost_v = np.zeros_like(
        acc if exact else acc[:0]
    )
    cdef double* losts = <double*>lost_v.data if exact else NULL
    first = np.full(n_groups + 1, -1, dtype=np.int64)
    cdef cnp.ndarray[cnp.int64_t, ndim=1] first_v = first
    try:
        for k in range(n_i64):
            arr = i64_cols[k]
            ip[k] = <cnp.int64_t*>arr.data
        for k in range(n_f64):
            arr = f64_cols[k]
            fp[k] = <double*>arr.data
        for k in range(n_kb):
            kb_v = key_bytes[k]
            if end > kb_v.shape[0] or kb_v.strides[0] != 1:
                raise ValueError("key bytes must be contiguous and reach end")
            kb[k] = <cnp.uint8_t*>kb_v.data
            kb_v = key_luts[k]
            if kb_v.shape[0] != 256 or kb_v.strides[0] != 1:
                raise ValueError("a code table has 256 contiguous entries")
            kl[k] = <cnp.uint8_t*>kb_v.data
        for k in range(n_aggs):
            if agg_a[k] is not None:
                arr = agg_a[k]
                ap[k] = <double*>arr.data
            else:
                ap[k] = NULL
            if agg_b[k] is not None:
                arr = agg_b[k]
                bp[k] = <double*>arr.data
            else:
                bp[k] = NULL
            if agg_c[k] is not None:
                arr = agg_c[k]
                cp[k] = <double*>arr.data
            else:
                cp[k] = NULL
        if (agg_kinds == 3).any() or (agg_kinds == 4).any():
            for k in range(n_aggs):
                if agg_kinds[k] == 3 or agg_kinds[k] == 4:
                    out[k, :] = np.nan
        with nogil:
            failed = _run_grouped(
                ip, <cnp.int64_t*>i64_lo.data, <cnp.int64_t*>i64_hi.data, n_i64,
                fp, <double*>f64_lo.data, <double*>f64_hi.data, n_f64,
                <cnp.int64_t*>agg_kinds.data, ap, bp, cp, n_aggs,
                code_p, kb, kl, card_p, n_kb,
                n_groups, start, end, <double*>out_v.data,
                <cnp.int64_t*>cnt_v.data, <double*>acc_v.data, n_sums, lanes,
                <cnp.int64_t*>first_v.data, losts,
            )
            if not failed:
                # the lanes' tables, added up in lane order
                for lane in range(1, lanes):
                    for g in range(n_groups):
                        cnt_v[0, g] += cnt_v[lane, g]
                        for k in range(n_sums):
                            if exact:
                                add_exactly(
                                    &acc_v[k, 0, g], &lost_v[k, 0, g], acc_v[k, lane, g]
                                )
                                lost_v[k, 0, g] += lost_v[k, lane, g]
                            else:
                                acc_v[k, 0, g] += acc_v[k, lane, g]
                s_at = 0
                for k in range(n_aggs):
                    if agg_kinds[k] == 2:
                        for g in range(n_groups):
                            out_v[k, g] = <double>cnt_v[0, g]
                    elif agg_kinds[k] != 3 and agg_kinds[k] != 4:
                        for g in range(n_groups):
                            out_v[k, g] = acc_v[s_at, 0, g]
                            if exact:
                                out_v[k, g] -= lost_v[s_at, 0, g]
                        s_at += 1
        if failed == 1:
            raise MemoryError()
        if failed:
            raise ValueError("a key byte is not below its cardinality")
        return out, counts[0, :n_groups], first[:n_groups]
    finally:
        free(ip)
        free(fp)
        free(ap)
        free(bp)
        free(cp)
        free(kb)
        free(kl)


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
cdef int _run_grouped(
    cnp.int64_t** ip, cnp.int64_t* ilo, cnp.int64_t* ihi, Py_ssize_t n_i64,
    double** fp, double* flo, double* fhi, Py_ssize_t n_f64,
    cnp.int64_t* kinds, double** ap, double** bp, double** cp, Py_ssize_t n_aggs,
    cnp.int64_t* codes, cnp.uint8_t** kb, cnp.uint8_t** kl, cnp.int64_t* kcard,
    Py_ssize_t n_kb,
    Py_ssize_t n_groups, Py_ssize_t start, Py_ssize_t end, double* out,
    cnp.int64_t* cnt, double* acc, Py_ssize_t n_sums, Py_ssize_t lanes,
    cnp.int64_t* first, double* losts,
) noexcept nogil:
    """Returns 1 when the scratch buffers could not be had, 2 when a key
    byte is not below its cardinality (the sums are then meaningless), 0
    otherwise.

    Per chunk: the filter's mask; each row's group id, with dropped rows
    sent to the spare group ``n_groups`` (no branch on the mask); then a
    pass per sum that adds each row to its group's slot. Consecutive rows
    of one group wait on each other's store, and with a handful of groups
    that wait was the kernel's whole cost (q1: 18 ns a row for a count and
    7 sums). So with few groups the tables exist ``lanes`` times and row
    ``i`` of a chunk uses copy ``i % lanes`` (the caller adds the copies
    up): about 2x. ``losts`` (NULL: none) holds what rounding has added to
    each of ``acc``. The sums are then added in another order than row by
    row, the same one on every run."""
    cdef cnp.uint8_t mask[CHUNK]
    cdef cnp.int64_t gid[CHUNK]
    cdef Py_ssize_t c, i, m, p, a, s, j
    cdef cnp.int64_t* icol
    cdef double* fcol
    cdef double* acol
    cdef double* bcol
    cdef double* ccol
    cdef double* row
    cdef double* buf
    cdef double* addends = NULL   # a computed sum's addends for the chunk
    cdef Py_ssize_t table = lanes * (n_groups + 1)
    cdef Py_ssize_t lane_mask = lanes - 1
    cdef cnp.uint8_t code
    cdef cnp.uint8_t bad = 0
    cdef cnp.uint8_t* kcol
    cdef cnp.uint8_t* lut
    cdef double v
    cdef cnp.int64_t lo_i, hi_i, g, card
    cdef double lo_f, hi_f
    cdef cnp.int64_t kk
    cdef cnp.int64_t spare = n_groups
    # groups whose first kept row is still to be found; ids that never
    # occur keep this above zero and the check below on for every chunk
    # (a predictable branch per row)
    cdef Py_ssize_t unseen = n_groups

    cdef double* lost

    addends = <double*>malloc(CHUNK * sizeof(double))
    if addends == NULL:
        return 1

    for c in range(start, end, CHUNK):
        m = end - c
        if m > CHUNK:
            m = CHUNK
        for i in range(m):
            mask[i] = 1
        for p in range(n_i64):
            icol = ip[p] + c
            lo_i = ilo[p]
            hi_i = ihi[p]
            for i in range(m):
                mask[i] &= (icol[i] >= lo_i) & (icol[i] <= hi_i)
        for p in range(n_f64):
            fcol = fp[p] + c
            lo_f = flo[p]
            hi_f = fhi[p]
            for i in range(m):
                mask[i] &= (fcol[i] >= lo_f) & (fcol[i] <= hi_f)
        if codes != NULL:
            for i in range(m):
                gid[i] = codes[c + i]
        else:
            kcol = kb[0] + c
            lut = kl[0]
            card = kcard[0]
            for i in range(m):
                code = lut[kcol[i]]
                gid[i] = code
                bad |= code >= card
            for j in range(1, n_kb):
                kcol = kb[j] + c
                lut = kl[j]
                card = kcard[j]
                for i in range(m):
                    code = lut[kcol[i]]
                    gid[i] = gid[i] * card + code
                    bad |= code >= card
            if bad:
                free(addends)
                return 2
        for i in range(m):
            gid[i] = spare + mask[i] * (gid[i] - spare)
        if unseen > 0:
            for i in range(m):
                g = gid[i]
                if first[g] < 0:
                    first[g] = c + i
                    unseen -= g != spare
        if lanes > 1:
            # (``lanes`` is a power of two: a mask, not a division per row)
            for i in range(m):
                gid[i] += (i & lane_mask) * (spare + 1)
        for i in range(m):
            cnt[gid[i]] += 1
        s = 0
        for a in range(n_aggs):
            kk = kinds[a]
            if kk == 2:
                continue
            acol = ap[a] + c
            if kk == 3 or kk == 4:
                row = out + a * n_groups
                if kk == 3:
                    for i in range(m):
                        if mask[i]:
                            g = gid[i] % (spare + 1)
                            v = acol[i]
                            if row[g] != row[g] or v < row[g]:
                                row[g] = v
                else:
                    for i in range(m):
                        if mask[i]:
                            g = gid[i] % (spare + 1)
                            v = acol[i]
                            if row[g] != row[g] or v > row[g]:
                                row[g] = v
                continue
            buf = acol
            if kk == 1:
                bcol = bp[a] + c
                buf = addends
                for i in range(m):
                    buf[i] = acol[i] * bcol[i]
            elif kk == 5:
                bcol = bp[a] + c
                buf = addends
                for i in range(m):
                    buf[i] = acol[i] * (1.0 - bcol[i])
            elif kk == 6:
                bcol = bp[a] + c
                ccol = cp[a] + c
                buf = addends
                for i in range(m):
                    buf[i] = acol[i] * (1.0 - bcol[i]) * (1.0 + ccol[i])
            row = acc + s * table
            if losts != NULL:
                lost = losts + s * table
                for i in range(m):
                    add_exactly(&row[gid[i]], &lost[gid[i]], buf[i])
            else:
                for i in range(m):
                    row[gid[i]] += buf[i]
            s += 1
    free(addends)
    return 0


@cython.boundscheck(False)
@cython.wraparound(False)
def byte_histogram(const cnp.uint8_t[::1] values):
    """How often each byte occurs in ``values``, as 256 int64 counts.
    Four tables in turn, so equal neighbours do not wait on one counter."""
    cdef Py_ssize_t i, n = values.shape[0]
    cdef cnp.int64_t tables[4][256]
    cdef cnp.ndarray[cnp.int64_t, ndim=1] out = np.zeros(256, dtype=np.int64)
    cdef int j
    with nogil:
        memset(tables, 0, sizeof(tables))
        i = 0
        while i + 3 < n:
            tables[0][values[i]] += 1
            tables[1][values[i + 1]] += 1
            tables[2][values[i + 2]] += 1
            tables[3][values[i + 3]] += 1
            i += 4
        while i < n:
            tables[0][values[i]] += 1
            i += 1
        for j in range(256):
            out[j] = tables[0][j] + tables[1][j] + tables[2][j] + tables[3][j]
    return out


# ---------------------------------------------------------------------------
# One-pass range tests: ``lo <= v <= hi`` straight into a boolean mask. As
# separate comparisons a range costs two passes over the column plus an AND
# over two row-sized masks; here it is one read and one write (the loops are
# branch-free, so the compiler vectorizes them).
# ---------------------------------------------------------------------------


cdef int _check_rows_out(
    Py_ssize_t n, Py_ssize_t start, Py_ssize_t end, Py_ssize_t room
) except -1:
    # the kernels write a row number for every row they read
    if start < 0 or end > n or (end > start and room < end - start):
        raise ValueError("bounds or out do not fit the column")
    return 0


@cython.boundscheck(False)
@cython.wraparound(False)
def range_rows_i8(
    const cnp.int64_t[::1] vals,
    Py_ssize_t start,
    Py_ssize_t end,
    cnp.int64_t lo,
    cnp.int64_t hi,
    cnp.intp_t[::1] out,
):
    """Positions ``i`` in ``start:end`` with ``lo <= vals[i] <= hi``, written
    in order to the start of ``out`` (room for ``end - start``); returns
    their count. One pass, no branch: the mask and the scan for its set
    bytes in one."""
    cdef Py_ssize_t i, k = 0
    _check_rows_out(vals.shape[0], start, end, out.shape[0])
    if _simd:
        with nogil:
            k = pandas_lazy_range_rows_i64(
            <const c_int64_t*>&vals[0], start, end, lo, hi, &out[0]
        )
        return k
    with nogil:
        for i in range(start, end):
            out[k] = i
            k += (vals[i] >= lo) & (vals[i] <= hi)
    return k


cdef inline void _compare_chunk(
    const cnp.int64_t* a,
    const cnp.int64_t* b,
    Py_ssize_t m,
    int op,
    bint nat,
    cnp.uint8_t* mask,
) noexcept nogil:
    # one plain loop per operator, so each compiles without branches
    cdef Py_ssize_t i
    cdef cnp.int64_t NAT = INT64_MIN
    if op == 0:
        for i in range(m):
            mask[i] = a[i] < b[i]
    elif op == 1:
        for i in range(m):
            mask[i] = a[i] <= b[i]
    elif op == 2:
        for i in range(m):
            mask[i] = a[i] > b[i]
    elif op == 3:
        for i in range(m):
            mask[i] = a[i] >= b[i]
    elif op == 4:
        for i in range(m):
            mask[i] = a[i] == b[i]
    else:
        for i in range(m):
            mask[i] = a[i] != b[i]
    if nat:
        # NaT compares False to everything, and unequal to everything
        if op == 5:
            for i in range(m):
                mask[i] |= (a[i] == NAT) | (b[i] == NAT)
        else:
            for i in range(m):
                mask[i] &= (a[i] != NAT) & (b[i] != NAT)


@cython.boundscheck(False)
@cython.wraparound(False)
def compare_count_i8(
    const cnp.int64_t[::1] a,
    const cnp.int64_t[::1] b,
    Py_ssize_t start,
    Py_ssize_t end,
    int op,
    bint nat,
):
    """How many rows ``i`` in ``start:end`` satisfy ``a[i] <op> b[i]``
    (``op``: 0 ``<``, 1 ``<=``, 2 ``>``, 3 ``>=``, 4 ``==``, 5 ``!=``).
    With ``nat`` the smallest int64 is NaT (datetime64 / timedelta64
    viewed as int64) and compares as NumPy's does."""
    cdef cnp.uint8_t mask[CHUNK]
    cdef Py_ssize_t c, i, m, k = 0
    if b.shape[0] != a.shape[0] or start < 0 or end > a.shape[0]:
        raise ValueError("columns and bounds must agree")
    if _simd_compare and start < end:
        with nogil:
            k = pandas_lazy_compare_rows_i64(
            <const c_int64_t*>&a[0], <const c_int64_t*>&b[0],
            start, end, op, nat, NULL, 0,
        )
        return k
    with nogil:
        for c in range(start, end, CHUNK):
            m = end - c
            if m > CHUNK:
                m = CHUNK
            _compare_chunk(&a[c], &b[c], m, op, nat, mask)
            for i in range(m):
                k += mask[i]
    return k


@cython.boundscheck(False)
@cython.wraparound(False)
def compare_keep_rows_i8(
    const cnp.int64_t[::1] a,
    const cnp.int64_t[::1] b,
    const cnp.intp_t[::1] rows,
    Py_ssize_t start,
    Py_ssize_t end,
    int op,
    bint nat,
    cnp.intp_t[::1] out,
):
    """Of ``rows[start:end]`` (positions in ``a`` and ``b``), those where
    ``a`` compares true to ``b``, written in order to the front of ``out``
    (room for ``end - start``); returns their count. The two values of each
    row are gathered a chunk at a time, so no row-sized temporary is made."""
    cdef cnp.int64_t av[CHUNK]
    cdef cnp.int64_t bv[CHUNK]
    cdef cnp.uint8_t mask[CHUNK]
    cdef Py_ssize_t c, i, m, r, k = 0
    cdef Py_ssize_t n = a.shape[0]
    cdef bint bad = False
    if b.shape[0] != n or start < 0 or end > rows.shape[0]:
        raise ValueError("columns and bounds must agree")
    if out.shape[0] < end - start:
        raise ValueError("out is too short")
    with nogil:
        for c in range(start, end, CHUNK):
            m = end - c
            if m > CHUNK:
                m = CHUNK
            for i in range(m):
                r = rows[c + i]
                if r < 0 or r >= n:
                    bad = True
                    r = 0
                av[i] = a[r]
                bv[i] = b[r]
            _compare_chunk(av, bv, m, op, nat, mask)
            for i in range(m):
                out[k] = rows[c + i]
                k += mask[i]
    if bad:
        raise IndexError("row outside the columns")
    return k


@cython.boundscheck(False)
@cython.wraparound(False)
def compare_rows_i8(
    const cnp.int64_t[::1] a,
    const cnp.int64_t[::1] b,
    Py_ssize_t start,
    Py_ssize_t end,
    int op,
    bint nat,
    cnp.intp_t[::1] out,
    Py_ssize_t at,
):
    """The rows ``compare_count_i8`` counts, written in order to ``out``
    from position ``at`` on; returns their count. ``out`` needs room for
    exactly that count: threads fill adjacent ranges of one output, so
    each chunk's rows are compacted in a local buffer and copied."""
    cdef cnp.uint8_t mask[CHUNK]
    cdef cnp.intp_t rows[CHUNK + 1]
    cdef Py_ssize_t c, i, m, k, pos = at
    cdef size_t found
    if b.shape[0] != a.shape[0] or start < 0 or end > a.shape[0]:
        raise ValueError("columns and bounds must agree")
    if _simd_compare and start < end and 0 <= at < out.shape[0]:
        with nogil:
            found = pandas_lazy_compare_rows_i64(
                <const c_int64_t*>&a[0], <const c_int64_t*>&b[0],
                start, end, op, nat, &out[at], out.shape[0] - at,
            )
        if found == <size_t>-1:
            raise ValueError("out is too short")
        return found
    with nogil:
        for c in range(start, end, CHUNK):
            m = end - c
            if m > CHUNK:
                m = CHUNK
            _compare_chunk(&a[c], &b[c], m, op, nat, mask)
            k = 0
            for i in range(m):
                rows[k] = c + i
                k += mask[i]
            if k:
                if pos + k > out.shape[0]:
                    with gil:
                        raise ValueError("out is too short")
                memcpy(&out[pos], rows, k * sizeof(cnp.intp_t))
                pos += k
    return pos - at


@cython.boundscheck(False)
@cython.wraparound(False)
def range_code_rows_i8(
    const cnp.int64_t[::1] vals,
    Py_ssize_t start,
    Py_ssize_t end,
    cnp.int64_t lo,
    cnp.int64_t hi,
    const cnp.uint8_t[::1] codes,
    const cnp.uint8_t[::1] table,
    cnp.intp_t[::1] out,
):
    """``range_rows_i8`` restricted to rows whose one-byte code ``table``
    (256 entries) keeps: a range and a test on a dictionary-coded string
    column in one pass.

    Each 4096-row chunk is tested into a byte mask and then compacted:
    three plain loops the compiler keeps free of branches (written as one
    loop, the combined test compiled to branches that mispredict)."""
    cdef cnp.uint8_t mask[CHUNK]
    cdef Py_ssize_t c, i, m, k = 0
    if table.shape[0] < 256:
        raise ValueError("table must have 256 entries")
    _check_rows_out(vals.shape[0], start, end, out.shape[0])
    if codes.shape[0] < end:
        raise ValueError("codes are too short")
    if _simd:
        with nogil:
            k = pandas_lazy_range_code_rows_i64(
            <const c_int64_t*>&vals[0], start, end, lo, hi,
            &codes[0], &table[0], &out[0],
        )
        return k
    with nogil:
        for c in range(start, end, CHUNK):
            m = end - c
            if m > CHUNK:
                m = CHUNK
            for i in range(m):
                mask[i] = (vals[c + i] >= lo) & (vals[c + i] <= hi)
            for i in range(m):
                mask[i] &= table[codes[c + i]]
            for i in range(m):
                out[k] = c + i
                k += mask[i]
    return k


@cython.boundscheck(False)
@cython.wraparound(False)
def range_code_rows_f8(
    const double[::1] vals,
    Py_ssize_t start,
    Py_ssize_t end,
    double lo,
    double hi,
    bint lo_strict,
    bint hi_strict,
    const cnp.uint8_t[::1] codes,
    const cnp.uint8_t[::1] table,
    cnp.intp_t[::1] out,
):
    """``range_code_rows_i8`` for doubles with strict or inclusive bounds;
    NaN is never kept."""
    cdef cnp.uint8_t mask[CHUNK]
    cdef Py_ssize_t c, i, m, k = 0
    if table.shape[0] < 256:
        raise ValueError("table must have 256 entries")
    _check_rows_out(vals.shape[0], start, end, out.shape[0])
    if codes.shape[0] < end:
        raise ValueError("codes are too short")
    if _simd:
        with nogil:
            k = pandas_lazy_range_code_rows_f64(
            &vals[0], start, end, lo, hi, lo_strict, hi_strict,
            &codes[0], &table[0], &out[0]
        )
        return k
    with nogil:
        for c in range(start, end, CHUNK):
            m = end - c
            if m > CHUNK:
                m = CHUNK
            if lo_strict and hi_strict:
                for i in range(m):
                    mask[i] = (vals[c + i] > lo) & (vals[c + i] < hi)
            elif lo_strict:
                for i in range(m):
                    mask[i] = (vals[c + i] > lo) & (vals[c + i] <= hi)
            elif hi_strict:
                for i in range(m):
                    mask[i] = (vals[c + i] >= lo) & (vals[c + i] < hi)
            else:
                for i in range(m):
                    mask[i] = (vals[c + i] >= lo) & (vals[c + i] <= hi)
            for i in range(m):
                mask[i] &= table[codes[c + i]]
            for i in range(m):
                out[k] = c + i
                k += mask[i]
    return k


@cython.boundscheck(False)
@cython.wraparound(False)
def range_rows_f8(
    const double[::1] vals,
    Py_ssize_t start,
    Py_ssize_t end,
    double lo,
    double hi,
    bint lo_strict,
    bint hi_strict,
    cnp.intp_t[::1] out,
):
    """``range_rows_i8`` for doubles with strict or inclusive bounds; NaN
    is never kept."""
    cdef Py_ssize_t i, k = 0
    _check_rows_out(vals.shape[0], start, end, out.shape[0])
    if _simd:
        with nogil:
            k = pandas_lazy_range_rows_f64(
            &vals[0], start, end, lo, hi, lo_strict, hi_strict, &out[0]
        )
        return k
    with nogil:
        if lo_strict and hi_strict:
            for i in range(start, end):
                out[k] = i
                k += (vals[i] > lo) & (vals[i] < hi)
        elif lo_strict:
            for i in range(start, end):
                out[k] = i
                k += (vals[i] > lo) & (vals[i] <= hi)
        elif hi_strict:
            for i in range(start, end):
                out[k] = i
                k += (vals[i] >= lo) & (vals[i] < hi)
        else:
            for i in range(start, end):
                out[k] = i
                k += (vals[i] >= lo) & (vals[i] <= hi)
    return k


@cython.boundscheck(False)
@cython.wraparound(False)
def range_mask_i8(
    const cnp.int64_t[::1] vals,
    Py_ssize_t start,
    Py_ssize_t end,
    cnp.int64_t lo,
    cnp.int64_t hi,
    cnp.uint8_t[::1] out,
):
    """``out[i] = lo <= vals[i] <= hi`` for rows ``start:end``."""
    cdef Py_ssize_t i
    with nogil:
        for i in range(start, end):
            out[i] = (vals[i] >= lo) & (vals[i] <= hi)


@cython.boundscheck(False)
@cython.wraparound(False)
def range_mask_f8(
    const double[::1] vals,
    Py_ssize_t start,
    Py_ssize_t end,
    double lo,
    double hi,
    bint lo_strict,
    bint hi_strict,
    cnp.uint8_t[::1] out,
):
    """``out[i] = lo <(=) vals[i] <(=) hi`` for rows ``start:end``; NaN is
    False, as in the separate comparisons."""
    cdef Py_ssize_t i
    with nogil:
        if lo_strict and hi_strict:
            for i in range(start, end):
                out[i] = (vals[i] > lo) & (vals[i] < hi)
        elif lo_strict:
            for i in range(start, end):
                out[i] = (vals[i] > lo) & (vals[i] <= hi)
        elif hi_strict:
            for i in range(start, end):
                out[i] = (vals[i] >= lo) & (vals[i] < hi)
        else:
            for i in range(start, end):
                out[i] = (vals[i] >= lo) & (vals[i] <= hi)


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
def floor_ticks(
    const cnp.int64_t[::1] ticks,
    cnp.int64_t step,
    cnp.int64_t[::1] out,
    Py_ssize_t start,
    Py_ssize_t stop,
):
    """``out[i] = ticks[i] // step * step`` for ``start <= i < stop``, NaT
    (``INT64_MIN``) kept: ``dt.floor`` of a fixed step. The quotient is
    estimated in float64 and corrected to the exact floor, which costs a
    fraction of an int64 division a row."""
    cdef:
        Py_ssize_t i
        cnp.int64_t t, q, r
        double inv
    if step < 1 or start < 0 or stop > ticks.shape[0] or stop > out.shape[0]:
        raise ValueError("step or rows do not fit")
    inv = 1.0 / <double>step
    with nogil:
        for i in range(start, stop):
            t = ticks[i]
            if t == INT64_MIN:
                out[i] = t
                continue
            # (a step of 1 floors nothing; and its quotient, the tick
            # itself, may not survive the round trip through a double)
            q = t if step == 1 else <cnp.int64_t>(<double>t * inv)
            r = t - q * step
            while r < 0:
                q -= 1
                r += step
            while r >= step:
                q += 1
                r -= step
            out[i] = t - r


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
def clock_field(
    const cnp.int64_t[::1] ticks,
    cnp.int64_t step,
    cnp.int64_t modulus,
    cnp.int32_t[::1] out,
    Py_ssize_t start,
    Py_ssize_t stop,
):
    """``out[i] = ticks[i] // step % modulus`` (floor division and floor
    remainder, as pandas reads an hour, minute or second off the ticks) for
    ``start <= i < stop``; a NaT (``INT64_MIN``) writes 0. Both quotients
    are estimated in float64 and corrected to the exact floor (an int64
    division a row costs several times more). Returns the NaTs seen."""
    cdef:
        Py_ssize_t i, nat = 0
        cnp.int64_t t, q, r, m
        double inv_step, inv_mod
    if (
        step < 1
        or modulus < 1
        or modulus > 2147483647
        or start < 0
        or stop > ticks.shape[0]
        or stop > out.shape[0]
    ):
        raise ValueError("step, modulus or rows do not fit")
    inv_step = 1.0 / <double>step
    inv_mod = 1.0 / <double>modulus
    with nogil:
        for i in range(start, stop):
            t = ticks[i]
            if t == INT64_MIN:
                out[i] = 0
                nat += 1
                continue
            q = t if step == 1 else <cnp.int64_t>(<double>t * inv_step)
            r = t - q * step
            while r < 0:
                q -= 1
                r += step
            while r >= step:
                q += 1
                r -= step
            # q fits a double well enough for an estimate; fixed up below
            m = q - <cnp.int64_t>(<double>q * inv_mod) * modulus
            while m < 0:
                m += modulus
            while m >= modulus:
                m -= modulus
            out[i] = <cnp.int32_t>m
    return nat


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
def stepped_slots(
    const cnp.int64_t[::1] ticks,
    cnp.int64_t least,
    cnp.int64_t step,
    cnp.int64_t[::1] out,
):
    """``out[i] = (ticks[i] - least) // step`` when every value lies on the
    step from ``least`` (no NaT, none below ``least``): True; False as soon
    as one does not. The quotient as in ``floor_ticks``."""
    cdef:
        Py_ssize_t i, n = ticks.shape[0]
        cnp.int64_t off, q, r
        double inv
        bint ok = True
    if step < 1 or out.shape[0] < n:
        raise ValueError("step or rows do not fit")
    inv = 1.0 / <double>step
    with nogil:
        for i in range(n):
            off = ticks[i] - least
            if ticks[i] < least or off < 0:
                # (below the least, or past INT64_MAX from it)
                ok = False
                break
            q = off if step == 1 else <cnp.int64_t>(<double>off * inv)
            r = off - q * step
            while r < 0:
                q -= 1
                r += step
            while r >= step:
                q += 1
                r -= step
            if r != 0:
                ok = False
                break
            out[i] = q
    return ok


ctypedef fused _cmp_t:
    cnp.int8_t
    cnp.int16_t
    cnp.int32_t
    cnp.int64_t
    cnp.uint8_t
    cnp.uint16_t
    cnp.uint32_t
    cnp.float32_t
    cnp.float64_t


cdef inline void _cmp_into(
    const _cmp_t* col,
    Py_ssize_t m,
    int op,
    cnp.int64_t ilit,
    double dlit,
    bint as_double,
    bint first,
    cnp.uint8_t* buf,
) noexcept nogil:
    # ``buf[i] (&)= col[i] <op> literal``, one plain loop per case so each
    # compiles without branches; values widen to int64 (or double)
    cdef Py_ssize_t i
    if as_double:
        if first:
            if op == 0:
                for i in range(m):
                    buf[i] = <double>col[i] < dlit
            elif op == 1:
                for i in range(m):
                    buf[i] = <double>col[i] <= dlit
            elif op == 2:
                for i in range(m):
                    buf[i] = <double>col[i] > dlit
            elif op == 3:
                for i in range(m):
                    buf[i] = <double>col[i] >= dlit
            elif op == 4:
                for i in range(m):
                    buf[i] = <double>col[i] == dlit
            else:
                for i in range(m):
                    buf[i] = <double>col[i] != dlit
        else:
            if op == 0:
                for i in range(m):
                    buf[i] &= <double>col[i] < dlit
            elif op == 1:
                for i in range(m):
                    buf[i] &= <double>col[i] <= dlit
            elif op == 2:
                for i in range(m):
                    buf[i] &= <double>col[i] > dlit
            elif op == 3:
                for i in range(m):
                    buf[i] &= <double>col[i] >= dlit
            elif op == 4:
                for i in range(m):
                    buf[i] &= <double>col[i] == dlit
            else:
                for i in range(m):
                    buf[i] &= <double>col[i] != dlit
        return
    if first:
        if op == 0:
            for i in range(m):
                buf[i] = <cnp.int64_t>col[i] < ilit
        elif op == 1:
            for i in range(m):
                buf[i] = <cnp.int64_t>col[i] <= ilit
        elif op == 2:
            for i in range(m):
                buf[i] = <cnp.int64_t>col[i] > ilit
        elif op == 3:
            for i in range(m):
                buf[i] = <cnp.int64_t>col[i] >= ilit
        elif op == 4:
            for i in range(m):
                buf[i] = <cnp.int64_t>col[i] == ilit
        else:
            for i in range(m):
                buf[i] = <cnp.int64_t>col[i] != ilit
    else:
        if op == 0:
            for i in range(m):
                buf[i] &= <cnp.int64_t>col[i] < ilit
        elif op == 1:
            for i in range(m):
                buf[i] &= <cnp.int64_t>col[i] <= ilit
        elif op == 2:
            for i in range(m):
                buf[i] &= <cnp.int64_t>col[i] > ilit
        elif op == 3:
            for i in range(m):
                buf[i] &= <cnp.int64_t>col[i] >= ilit
        elif op == 4:
            for i in range(m):
                buf[i] &= <cnp.int64_t>col[i] == ilit
        else:
            for i in range(m):
                buf[i] &= <cnp.int64_t>col[i] != ilit


cdef inline bint _any_set(const cnp.uint8_t* buf, Py_ssize_t m) noexcept nogil:
    cdef Py_ssize_t i
    cdef cnp.uint8_t acc = 0
    for i in range(m):
        acc |= buf[i]
    return acc != 0


# The block of rows one conjunction is tested over at a time (in L1)
DEF _CONJ_BLOCK = 2048

# _cmp_t codes of conjunction_mask's ``kinds``
DEF K_I1 = 0
DEF K_I2 = 1
DEF K_I4 = 2
DEF K_I8 = 3
DEF K_U1 = 4
DEF K_U2 = 5
DEF K_U4 = 6
DEF K_F4 = 7
DEF K_F8 = 8


# the column type of each kind code (a column's type must be its code's)
_CONJ_DTYPES = [
    np.dtype(t)
    for t in (
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
        np.uint16,
        np.uint32,
        np.float32,
        np.float64,
    )
]


@cython.boundscheck(False)
@cython.wraparound(False)
def conjunction_mask(
    list cols,
    const cnp.int64_t[::1] kinds,
    const cnp.int64_t[::1] ops,
    const cnp.int64_t[::1] ilits,
    const cnp.float64_t[::1] dlits,
    const cnp.uint8_t[::1] as_double,
    cnp.uint8_t[::1] out,
    Py_ssize_t start,
    Py_ssize_t stop,
    Py_ssize_t piece=0,
    Py_ssize_t every=0,
):
    """``out[start:stop]`` = the AND of tests ``cols[k] <ops[k]> literal``
    (ops 0..5: < <= > >= == !=; the literal ``ilits[k]``, or ``dlits[k]``
    where ``as_double[k]``), block by block in L1: a block's later tests
    are skipped once no row of it is left. ``kinds[k]`` names the column's
    type (int8 .. float64); every column is contiguous and as long as
    ``out``. Same booleans as the NumPy comparisons (NaN fails all but
    !=). With ``piece`` and ``every``, only the rows ``lo:lo + piece`` for
    ``lo`` in ``range(start, stop, every)`` (one thread's share of pieces
    dealt round the threads)."""
    cdef:
        Py_ssize_t n_tests = len(cols), k, lo, m, at, end
        Py_ssize_t n = out.shape[0]
        const void** ptrs = NULL
        cnp.uint8_t* buf
        cnp.ndarray arr
    if (
        n_tests < 1
        or kinds.shape[0] != n_tests
        or ops.shape[0] != n_tests
        or ilits.shape[0] != n_tests
        or dlits.shape[0] != n_tests
        or as_double.shape[0] != n_tests
        or start < 0
        or stop > n
        or piece < 0
        or (piece > 0 and every < piece)
    ):
        raise ValueError("tests, rows or columns do not fit")
    if piece == 0:
        piece = every = max(stop - start, 1)
    for k in range(n_tests):
        arr = cols[k]
        if (
            arr.ndim != 1
            or arr.shape[0] != n
            or not arr.flags.c_contiguous
            or kinds[k] < K_I1
            or kinds[k] > K_F8
            or arr.dtype != _CONJ_DTYPES[kinds[k]]
            or ops[k] < 0
            or ops[k] > 5
        ):
            raise ValueError("tests, rows or columns do not fit")
    ptrs = <const void**>malloc(n_tests * sizeof(void*))
    if ptrs == NULL:
        raise MemoryError
    for k in range(n_tests):
        arr = cols[k]
        ptrs[k] = cnp.PyArray_DATA(arr)
    with nogil:
        at = start
        while at < stop:
            end = min(at + piece, stop)
            lo = at
            at += every
            while lo < end:
                m = min(_CONJ_BLOCK, end - lo)
                buf = &out[lo]
                for k in range(n_tests):
                    if k > 0 and not _any_set(buf, m):
                        break
                    if kinds[k] == K_I1:
                        _cmp_into(<const cnp.int8_t*>ptrs[k] + lo, m, ops[k], ilits[k], dlits[k], as_double[k], k == 0, buf)
                    elif kinds[k] == K_I2:
                        _cmp_into(<const cnp.int16_t*>ptrs[k] + lo, m, ops[k], ilits[k], dlits[k], as_double[k], k == 0, buf)
                    elif kinds[k] == K_I4:
                        _cmp_into(<const cnp.int32_t*>ptrs[k] + lo, m, ops[k], ilits[k], dlits[k], as_double[k], k == 0, buf)
                    elif kinds[k] == K_I8:
                        _cmp_into(<const cnp.int64_t*>ptrs[k] + lo, m, ops[k], ilits[k], dlits[k], as_double[k], k == 0, buf)
                    elif kinds[k] == K_U1:
                        _cmp_into(<const cnp.uint8_t*>ptrs[k] + lo, m, ops[k], ilits[k], dlits[k], as_double[k], k == 0, buf)
                    elif kinds[k] == K_U2:
                        _cmp_into(<const cnp.uint16_t*>ptrs[k] + lo, m, ops[k], ilits[k], dlits[k], as_double[k], k == 0, buf)
                    elif kinds[k] == K_U4:
                        _cmp_into(<const cnp.uint32_t*>ptrs[k] + lo, m, ops[k], ilits[k], dlits[k], as_double[k], k == 0, buf)
                    elif kinds[k] == K_F4:
                        _cmp_into(<const cnp.float32_t*>ptrs[k] + lo, m, ops[k], ilits[k], dlits[k], as_double[k], k == 0, buf)
                    else:
                        _cmp_into(<const cnp.float64_t*>ptrs[k] + lo, m, ops[k], ilits[k], dlits[k], as_double[k], k == 0, buf)
                lo += m
    free(ptrs)


@cython.boundscheck(False)
@cython.wraparound(False)
def codes_mask(
    const cnp.int32_t[::1] codes,
    const cnp.uint8_t[::1] table,
    cnp.uint8_t[::1] out,
    bint narrow,
) -> None:
    """``out[i] = table[codes[i]]``, or ``out[i] &= table[codes[i]]`` with
    ``narrow``, for a table of 0s and 1s (``np.take`` first copies the codes
    to a wider type)."""
    cdef:
        Py_ssize_t i, n = codes.shape[0]
        cnp.uint32_t size = <cnp.uint32_t>table.shape[0]
        cnp.uint32_t code
        bint outside = False
    if out.shape[0] != n:
        raise ValueError("one code for each row of the mask")
    with nogil:
        for i in range(n):
            code = <cnp.uint32_t>codes[i]
            if code >= size:
                outside = True
                break
            if narrow:
                out[i] &= table[code]
            else:
                out[i] = table[code]
    if outside:
        raise IndexError("a code outside the table")


cdef inline bint none_kept(const cnp.uint8_t* mask) noexcept nogil:
    """Whether the 64 bytes from here on are all zero."""
    cdef cnp.uint64_t[8] words
    memcpy(words, mask, 64)
    return not (
        words[0] | words[1] | words[2] | words[3]
        | words[4] | words[5] | words[6] | words[7]
    )


def mask_rows(
    const cnp.uint8_t[::1] mask,
    Py_ssize_t start,
    Py_ssize_t stop,
    cnp.intp_t[::1] out,
    Py_ssize_t at,
) -> int:
    """Write the rows ``i`` in ``start:stop`` where ``mask[i]`` (a bool
    mask viewed as bytes, each 0 or 1) to ``out[at:]`` in order, and return
    how many. ``out`` must have room for them; nothing past the last one is
    written, so threads can fill adjacent ranges of one output
    (``np.flatnonzero`` by slices wrote each slice's rows twice: once to
    its own array, then into the whole)."""
    cdef:
        Py_ssize_t i, j, k = 0, last = stop - 1, room = out.shape[0] - at
        cnp.uint64_t eight, ones = 0x0101010101010101ULL
        bint full = False
    if start < 0 or stop > mask.shape[0] or at < 0:
        raise ValueError("rows do not fit the mask")
    with nogil:
        # (a branch per kept row costs a miss where dropped rows are mixed
        # in: every row is written, and kept by moving on, up to the last
        # kept row)
        while last - 63 >= start and none_kept(&mask[last - 63]):
            last -= 64
        while last >= start and mask[last] == 0:
            last -= 1
        i = start
        while i <= last and not full:
            if i + 63 <= last and none_kept(&mask[i]):
                i += 64
                continue
            if i + 7 <= last:
                # eight rows at once where none is kept, or all are
                memcpy(&eight, &mask[i], 8)
                if eight == 0:
                    i += 8
                    continue
                if eight == ones and k + 8 <= room:
                    for j in range(8):
                        out[at + k + j] = i + j
                    k += 8
                    i += 8
                    continue
            for i in range(i, min(i + 8, last + 1)):
                if k >= room:
                    full = True
                    break
                out[at + k] = i
                k += mask[i] != 0
            i += 1
    if full:
        raise ValueError("out has no room for the rows")
    return k


@cython.boundscheck(False)
@cython.wraparound(False)
def valid_rows(
    cnp.intp_t[::1] rows,
    const cnp.uint8_t[::1] valid,
    Py_ssize_t offset,
    Py_ssize_t first,
) -> int:
    """Keep the rows, 0 or above, that have a bit in ``valid`` (Arrow's bits, from
    ``offset`` on; None: all) and add ``first`` to each, in place; returns how many."""
    cdef:
        Py_ssize_t i, bit, k = 0, n = rows.shape[0]
        Py_ssize_t end = 0 if valid is None else valid.shape[0] * 8
        bint outside = False
    with nogil:
        if valid is None:
            for i in range(n):
                rows[i] += first
            k = n
        else:
            for i in range(n):
                bit = rows[i] + offset
                if bit < 0 or bit >= end:
                    outside = True
                    break
                rows[k] = rows[i] + first
                k += (valid[bit >> 3] >> (bit & 7)) & 1
    if outside:
        raise IndexError("fewer bits than rows")
    return k


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
def float_total(
    const double[::1] values, const cnp.uint8_t[::1] valid, Py_ssize_t offset
):
    """The sum of the values that are not NaN and how many there are. With ``valid``
    (Arrow's bits, from ``offset`` on) those without a bit are missing as well."""
    cdef:
        Py_ssize_t i, at, n = values.shape[0], count = 0
        int j
        bint has_bits = valid is not None
        unsigned int bits
        double value, total = 0
        double sums[8]
        c_int64_t counts[8]
        bint there
    if has_bits and (offset < 0 or valid.shape[0] * 8 < offset + n):
        raise ValueError("fewer bits than values")
    with nogil:
        for j in range(8):
            sums[j] = 0
            counts[j] = 0
        for i in range(n // 8):
            if has_bits:
                at = offset + i * 8
                bits = valid[at >> 3] >> (at & 7)
                if at & 7:
                    bits |= <unsigned int>valid[(at >> 3) + 1] << (8 - (at & 7))
                bits &= 255
                if bits != 255:
                    for j in range(8):
                        value = values[i * 8 + j]
                        there = (value == value) & ((bits >> j) & 1)
                        sums[j] += value if there else 0.0
                        counts[j] += there
                    continue
            for j in range(8):
                value = values[i * 8 + j]
                sums[j] += value if value == value else 0.0
                counts[j] += value == value
        for i in range(n // 8 * 8, n):
            value = values[i]
            there = value == value
            if has_bits:
                at = offset + i
                there = there and (valid[at >> 3] >> (at & 7)) & 1
            if there:
                total += value
                count += 1
        for j in range(8):
            total += sums[j]
            count += counts[j]
    return total, count
