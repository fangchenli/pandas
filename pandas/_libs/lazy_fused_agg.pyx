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
from libc.stdint cimport INT64_MIN
from libc.string cimport memcpy
from libc.stdlib cimport (
    free,
    malloc,
)

import numpy as np

cimport numpy as cnp

cnp.import_array()

DEF CHUNK = 4096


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
            for i in range(m):
                idx[k] = <cnp.uint16_t>i
                k += (icol[i] >= lo_i) & (icol[i] <= hi_i)
        elif n_f64 > 0:
            fcol = fp[0] + c
            lo_f = flo[0]
            hi_f = fhi[0]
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
    cnp.ndarray[cnp.int64_t, ndim=1] codes,
    Py_ssize_t n_groups,
    Py_ssize_t start,
    Py_ssize_t end,
):
    """Grouped fused filter+aggregate over [start, end).

    ``codes`` are dense group ids in [0, n_groups). Agg kinds: 0 sum(a),
    1 sum(a*b), 2 count, 3 min(a), 4 max(a), 5 sum(a*(1-b)),
    6 sum(a*(1-b)*(1+c)). Returns (out[n_aggs, n_groups], counts[n_groups]).
    """
    cdef Py_ssize_t n_i64 = len(i64_cols)
    cdef Py_ssize_t n_f64 = len(f64_cols)
    cdef Py_ssize_t n_aggs = agg_kinds.shape[0]
    cdef cnp.int64_t** ip = NULL
    cdef double** fp = NULL
    cdef double** ap = NULL
    cdef double** bp = NULL
    cdef double** cp = NULL
    cdef cnp.ndarray arr
    cdef Py_ssize_t k

    ip = <cnp.int64_t**>malloc(max(n_i64, 1) * sizeof(cnp.int64_t*))
    fp = <double**>malloc(max(n_f64, 1) * sizeof(double*))
    ap = <double**>malloc(max(n_aggs, 1) * sizeof(double*))
    bp = <double**>malloc(max(n_aggs, 1) * sizeof(double*))
    cp = <double**>malloc(max(n_aggs, 1) * sizeof(double*))
    if ip == NULL or fp == NULL or ap == NULL or bp == NULL or cp == NULL:
        free(ip)
        free(fp)
        free(ap)
        free(bp)
        free(cp)
        raise MemoryError()
    out = np.zeros((n_aggs, n_groups), dtype=np.float64)
    counts = np.zeros(n_groups, dtype=np.int64)
    cdef cnp.ndarray[cnp.float64_t, ndim=2] out_v = out
    cdef cnp.ndarray[cnp.int64_t, ndim=1] cnt_v = counts
    try:
        for k in range(n_i64):
            arr = i64_cols[k]
            ip[k] = <cnp.int64_t*>arr.data
        for k in range(n_f64):
            arr = f64_cols[k]
            fp[k] = <double*>arr.data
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
            _run_grouped(
                ip, <cnp.int64_t*>i64_lo.data, <cnp.int64_t*>i64_hi.data, n_i64,
                fp, <double*>f64_lo.data, <double*>f64_hi.data, n_f64,
                <cnp.int64_t*>agg_kinds.data, ap, bp, cp, n_aggs,
                <cnp.int64_t*>codes.data, n_groups,
                start, end, <double*>out_v.data, <cnp.int64_t*>cnt_v.data,
            )
        return out, counts
    finally:
        free(ip)
        free(fp)
        free(ap)
        free(bp)
        free(cp)


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
cdef void _run_grouped(
    cnp.int64_t** ip, cnp.int64_t* ilo, cnp.int64_t* ihi, Py_ssize_t n_i64,
    double** fp, double* flo, double* fhi, Py_ssize_t n_f64,
    cnp.int64_t* kinds, double** ap, double** bp, double** cp, Py_ssize_t n_aggs,
    cnp.int64_t* codes, Py_ssize_t n_groups,
    Py_ssize_t start, Py_ssize_t end, double* out, cnp.int64_t* cnt,
) noexcept nogil:
    cdef cnp.uint8_t mask[CHUNK]
    cdef Py_ssize_t c, i, m, p, a, g
    cdef cnp.int64_t* icol
    cdef double* fcol
    cdef double* acol
    cdef double* bcol
    cdef double* ccol
    cdef double* row
    cdef double v
    cdef cnp.int64_t lo_i, hi_i
    cdef double lo_f, hi_f
    cdef cnp.int64_t kk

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
        for i in range(m):
            if mask[i]:
                cnt[codes[c + i]] += 1
        for a in range(n_aggs):
            kk = kinds[a]
            if kk == 2:
                continue
            acol = ap[a] + c
            row = out + a * n_groups
            if kk == 0:
                for i in range(m):
                    if mask[i]:
                        row[codes[c + i]] += acol[i]
            elif kk == 1:
                bcol = bp[a] + c
                for i in range(m):
                    if mask[i]:
                        row[codes[c + i]] += acol[i] * bcol[i]
            elif kk == 5:
                bcol = bp[a] + c
                for i in range(m):
                    if mask[i]:
                        row[codes[c + i]] += acol[i] * (1.0 - bcol[i])
            elif kk == 6:
                bcol = bp[a] + c
                ccol = cp[a] + c
                for i in range(m):
                    if mask[i]:
                        row[codes[c + i]] += (
                            acol[i] * (1.0 - bcol[i]) * (1.0 + ccol[i])
                        )
            elif kk == 3:
                for i in range(m):
                    if mask[i]:
                        g = codes[c + i]
                        v = acol[i]
                        if row[g] != row[g] or v < row[g]:
                            row[g] = v
            elif kk == 4:
                for i in range(m):
                    if mask[i]:
                        g = codes[c + i]
                        v = acol[i]
                        if row[g] != row[g] or v > row[g]:
                            row[g] = v
    for a in range(n_aggs):
        if kinds[a] == 2:
            row = out + a * n_groups
            for g in range(n_groups):
                row[g] = <double>cnt[g]


# ---------------------------------------------------------------------------
# One-pass range tests: ``lo <= v <= hi`` straight into a boolean mask. As
# separate comparisons a range costs two passes over the column plus an AND
# over two row-sized masks; here it is one read and one write (the loops are
# branch-free, so the compiler vectorizes them).
# ---------------------------------------------------------------------------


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
    if b.shape[0] != a.shape[0] or start < 0 or end > a.shape[0]:
        raise ValueError("columns and bounds must agree")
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
