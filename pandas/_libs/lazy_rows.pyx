"""
Rows compared to other rows of a table: which are the first of their values
(a distinct), and how each ranks within its group.

(And a table of the keys seen so far, for the rows of the batches to come:
``enter_keys``, ``unseen_rows``.)

Both take 64-bit integers that stand for the values: ``lazy/backends/
numpy/distinct.py`` and ``grouped_rank.py`` make them of any column, equal
where the values are and, for a ranking, in the same order.

A thread takes a part of the hashes or of the groups and passes over all
rows for it, so the threads share nothing but the output, in which each row
is written once.
"""

cimport cython
from cpython.datetime cimport (
    PyDate_CheckExact,
    PyDateTime_GET_DAY,
    PyDateTime_GET_MONTH,
    PyDateTime_GET_YEAR,
    import_datetime,
)
from cpython.float cimport PyFloat_CheckExact
from cpython.ref cimport (
    Py_INCREF,
    Py_XDECREF,
    PyObject,
)
from cython cimport Py_ssize_t
from libc.math cimport (
    NAN,
    fabs,
)
from libc.stdint cimport (
    INT32_MAX,
    INT64_MAX,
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
    realloc,
)
from libc.string cimport (
    memcmp,
    memcpy,
    memset,
)

import numpy as np

cimport numpy as cnp

from pandas._libs.lazy_sums cimport add_exactly

cnp.import_array()
import_datetime()

cdef extern from *:
    """
    #if defined(_MSC_VER) && !defined(__clang__)
    #define lazy_rows_fetch(p) ((void)0)
    #define lazy_rows_load(p) (*(const volatile uint64_t *)(p))
    #define lazy_rows_store(p, v) (*(volatile uint64_t *)(p) = (v))
    #include <intrin.h>
    static uint64_t lazy_rows_set_bits(uint64_t *p, uint64_t bits) {
        #if defined(_M_X64) || defined(_M_ARM64)
        return (uint64_t)_InterlockedOr64((volatile __int64 *)p, (__int64)bits);
        #else
        __int64 old, *at = (__int64 *)p;
        do {
            old = *(volatile __int64 *)at;
        } while (_InterlockedCompareExchange64(at, old | (__int64)bits, old) != old);
        return (uint64_t)old;
        #endif
    }
    #else
    #define lazy_rows_fetch(p) __builtin_prefetch(p)
    /* (a slot of a table that another thread adds to: who sees it sees what was
       written before it) */
    #define lazy_rows_load(p) __atomic_load_n((p), __ATOMIC_ACQUIRE)
    #define lazy_rows_store(p, v) __atomic_store_n((p), (v), __ATOMIC_RELEASE)
    #define lazy_rows_set_bits(p, bits) __atomic_fetch_or((p), (bits), __ATOMIC_RELAXED)
    #endif
    /* Eight bytes, the first the lowest, and the place of the lowest set bit */
    static CYTHON_INLINE uint64_t lazy_rows_eight(const char *p) {
        uint64_t x;
        memcpy(&x, p, 8);
        #if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
        x = __builtin_bswap64(x);
        #endif
        return x;
    }
    static CYTHON_INLINE int lazy_rows_lowest(uint64_t x) {
        #if defined(_MSC_VER) && !defined(__clang__)
        int i = 0;
        while (!(x & 0xFF)) { x >>= 8; i += 8; }
        while (!(x & 1)) { x >>= 1; i++; }
        return i;
        #else
        return __builtin_ctzll(x);
        #endif
    }
    #if defined(__linux__)
    #include <stdlib.h>
    #include <string.h>
    #include <sys/mman.h>
    /* Memory for a table; for a large one on huge pages where the system gives
       them: the threads otherwise wait on one another for each 4 KB page */
    static void *lazy_rows_memory(size_t size) {
        const size_t huge = (size_t)1 << 21;
        void *p = NULL;
        if (size < 2 * huge) return malloc(size);
        if (posix_memalign(&p, huge, size)) return NULL;
        madvise(p, size, MADV_HUGEPAGE);
        return p;
    }
    #else
    #define lazy_rows_memory(size) malloc(size)
    #endif
    #if defined(_WIN32)
    /* (raw_file.py reads there with a lock) */
    static int64_t lazy_rows_pread(int fd, void *out, int64_t size, int64_t at) {
        return -1;
    }
    #else
    #include <errno.h>
    #include <unistd.h>
    /* The bytes read; -1 for an error */
    static int64_t lazy_rows_pread(int fd, void *out, int64_t size, int64_t at) {
        ssize_t done;
        do {
            done = pread(fd, out, (size_t)size, (off_t)at);
        } while (done < 0 && errno == EINTR);
        return (int64_t)done;
    }
    #endif
    """
    int64_t lazy_rows_pread(int fd, void* out, int64_t size, int64_t at) noexcept nogil
    void lazy_rows_fetch(const void* p) noexcept nogil
    uint64_t lazy_rows_load(const uint64_t* p) noexcept nogil
    void lazy_rows_store(uint64_t* p, uint64_t value) noexcept nogil
    uint64_t lazy_rows_set_bits(uint64_t* p, uint64_t bits) noexcept nogil
    void* lazy_rows_memory(size_t size) noexcept nogil
    uint64_t lazy_rows_eight(const char* p) noexcept nogil
    int lazy_rows_lowest(uint64_t x) noexcept nogil

# Rows whose slots are asked of memory together
cdef enum:
    BLOCK = 32
    MAX_COLUMNS = 64

cdef uint64_t LOW32 = 0xFFFFFFFF


cdef inline uint64_t _mix(uint64_t h) noexcept nogil:
    """splitmix64's finaliser."""
    h ^= h >> 30
    h *= 0xBF58476D1CE4E5B9ULL
    h ^= h >> 27
    h *= 0x94D049BB133111EBULL
    return h ^ (h >> 31)


@cython.boundscheck(False)
@cython.wraparound(False)
def hash_column(
    const int64_t[::1] values, uint64_t[::1] hashes, Py_ssize_t lo, Py_ssize_t hi
):
    """Mix ``values`` of rows ``lo`` to ``hi`` into their ``hashes`` (0 for
    the first column)."""
    cdef Py_ssize_t i
    if not 0 <= lo <= hi <= min(values.shape[0], hashes.shape[0]):
        raise ValueError("rows out of bounds")
    with nogil:
        for i in range(lo, hi):
            hashes[i] = _mix(
                (hashes[i] + 0x9E3779B97F4A7C15ULL) ^ <uint64_t>values[i]
            )


@cython.boundscheck(False)
@cython.wraparound(False)
def float_hashes(const double[::1] values, uint64_t missing, uint64_t[::1] out):
    """Put a hash of each of ``values`` in ``out``: for a whole number that of
    the integer (``lazy_groupby.splitmix_i8``), so that rows with equal keys are
    together where a column is integers in some batches and floats in others.
    -0.0 is 0.0, and ``missing`` the hash of every NaN."""
    cdef:
        Py_ssize_t i, n = values.shape[0]
        double value
        int64_t whole
        uint64_t bits
    if out.shape[0] != n:
        raise ValueError("values and out do not have as many rows")
    with nogil:
        for i in range(n):
            value = values[i]
            if value != value:
                out[i] = missing
                continue
            memcpy(&bits, &value, sizeof(double))
            if -9223372036854775808.0 <= value < 9223372036854775808.0:
                whole = <int64_t>value
                if <double>whole == value:
                    bits = <uint64_t>whole
            out[i] = _mix(bits)


cdef uint64_t* _table(uint64_t size) noexcept nogil:
    """A table of free slots; NULL without memory."""
    cdef void* out = lazy_rows_memory(size * sizeof(uint64_t))
    if out != NULL:
        memset(out, 0, size * sizeof(uint64_t))
    return <uint64_t*>out


cdef uint64_t* _grown(
    uint64_t* slots, uint64_t size, uint64_t new_size, const uint64_t* hashes
) noexcept nogil:
    """The table in one of ``new_size`` slots; NULL without memory."""
    cdef:
        uint64_t* out = _table(new_size)
        uint64_t mask = new_size - 1
        uint64_t i, at, slot
    if out == NULL:
        return NULL
    for i in range(size):
        slot = slots[i]
        if slot:
            at = hashes[(slot & LOW32) - 1] & mask
            while out[at]:
                at = (at + 1) & mask
            out[at] = slot
    free(slots)
    return out


@cython.boundscheck(False)
@cython.wraparound(False)
def mark_first_rows(
    list columns,
    const uint64_t[::1] hashes,
    int part,
    int n_parts,
    uint8_t[::1] first,
):
    """Set ``first`` to 1 at the first row of each distinct combination of
    ``columns``' values, among the rows whose hash falls in ``part`` of
    ``n_parts``. The other rows are left as they are.

    The table is open addressing with linear probing (Knuth TAOCP Vol. 3
    6.4). A slot holds the upper 32 bits of a hash and the row plus one;
    rows are entered in order, so it is the first with its values. Rows are
    compared column by column, so the answer is exact."""
    cdef:
        const int64_t** cols
        const int64_t[::1] column
        Py_ssize_t n = hashes.shape[0], i = 0
        int n_cols = len(columns), c, m, j
        uint64_t size = 1 << 12, new_size, mask, held = 0, at, slot, h, tag
        uint64_t rows[BLOCK]
        uint64_t shift = 32
        uint64_t* slots
        uint64_t row, other
        bint same, failed = False
    if n >= <Py_ssize_t>LOW32:
        raise ValueError("too many rows")
    if first.shape[0] < n or not 0 <= part < n_parts:
        raise ValueError("out does not fit")
    for column in columns:
        if column.shape[0] != n:
            raise ValueError("columns of different lengths")
    if n == 0 or n_cols == 0:
        return
    cols = <const int64_t**>malloc(n_cols * sizeof(int64_t*))
    slots = _table(size)
    if cols == NULL or slots == NULL:
        free(cols)
        free(slots)
        raise MemoryError
    for c in range(n_cols):
        column = columns[c]
        cols[c] = &column[0]
    mask = size - 1
    with nogil:
        while i < n:
            m = 0
            while i < n and m < BLOCK:
                h = hashes[i]
                # (the upper half picks the part: the lower ones the slot)
                if ((h >> shift) * <uint64_t>n_parts) >> 32 == <uint64_t>part:
                    lazy_rows_fetch(&slots[h & mask])
                    rows[m] = <uint64_t>i
                    m += 1
                i += 1
            for j in range(m):
                slot = slots[hashes[rows[j]] & mask]
                if slot:
                    lazy_rows_fetch(&cols[0][(slot & LOW32) - 1])
            for j in range(m):
                row = rows[j]
                h = hashes[row]
                tag = h & ~LOW32
                at = h & mask
                while True:
                    slot = slots[at]
                    if slot == 0:
                        slots[at] = tag | (row + 1)
                        first[row] = 1
                        held += 1
                        break
                    if (slot & ~LOW32) == tag:
                        other = (slot & LOW32) - 1
                        same = True
                        for c in range(n_cols):
                            if cols[c][other] != cols[c][row]:
                                same = False
                                break
                        if same:
                            break
                    at = (at + 1) & mask
            if (held + BLOCK) * 2 > size:
                new_size = size * 4
                if held * n_parts * 2 > <uint64_t>i:
                    # most rows are the first of their values so far: a slot
                    # for every row to come
                    while new_size < 2 * (<uint64_t>n // n_parts + BLOCK):
                        new_size *= 2
                slots = _grown(slots, size, new_size, &hashes[0])
                if slots == NULL:
                    failed = True
                    break
                size = new_size
                mask = size - 1
        free(slots)
        free(cols)
    if failed:
        raise MemoryError


ctypedef struct Item:
    uint64_t key
    int64_t row


cdef inline void _sort_few(Item* a, Py_ssize_t n) noexcept nogil:
    """Insertion sort."""
    cdef:
        Py_ssize_t i, j
        Item x
    for i in range(1, n):
        x = a[i]
        j = i
        while j > 0 and a[j - 1].key > x.key:
            a[j] = a[j - 1]
            j -= 1
        a[j] = x


cdef void _merge_sort(Item* a, Item* tmp, Py_ssize_t n) noexcept nogil:
    """Bottom-up merge sort of runs of 16."""
    cdef:
        Py_ssize_t width = 16, lo, mid, hi, i, j, k
        Item* src = a
        Item* dst = tmp
        Item* swap
    lo = 0
    while lo < n:
        _sort_few(&a[lo], min(width, n - lo))
        lo += width
    while width < n:
        lo = 0
        while lo < n:
            mid = min(lo + width, n)
            hi = min(lo + 2 * width, n)
            i, j = lo, mid
            for k in range(lo, hi):
                if i < mid and (j >= hi or src[i].key <= src[j].key):
                    dst[k] = src[i]
                    i += 1
                else:
                    dst[k] = src[j]
                    j += 1
            lo = hi
        swap = src
        src = dst
        dst = swap
        width *= 2
    if src != a:
        memcpy(a, src, n * sizeof(Item))


cdef void _radix_sort(Item* a, Item* tmp, Py_ssize_t n) noexcept nogil:
    """Least significant digit radix sort by bytes (Knuth TAOCP Vol. 3
    5.2.5), without the bytes all keys share."""
    cdef:
        Py_ssize_t counts[256]
        Py_ssize_t i, at, c
        int digit, b
        uint64_t any_set = 0, all_set = ~(<uint64_t>0), differ
        Item* src = a
        Item* dst = tmp
        Item* swap
    for i in range(n):
        any_set |= a[i].key
        all_set &= a[i].key
    differ = any_set & ~all_set
    for digit in range(0, 64, 8):
        if not (differ >> digit) & 0xFF:
            continue
        for b in range(256):
            counts[b] = 0
        for i in range(n):
            counts[(src[i].key >> digit) & 0xFF] += 1
        at = 0
        for b in range(256):
            c = counts[b]
            counts[b] = at
            at += c
        for i in range(n):
            b = (src[i].key >> digit) & 0xFF
            dst[counts[b]] = src[i]
            counts[b] += 1
        swap = src
        src = dst
        dst = swap
    if src != a:
        memcpy(a, src, n * sizeof(Item))


@cython.boundscheck(False)
@cython.wraparound(False)
def rank_groups(
    const int64_t[::1] codes,
    const uint64_t[::1] keys,
    int method,
    int64_t lo,
    int64_t hi,
    double[::1] out,
):
    """The 1-based rank of each row's ``keys`` among the rows with the same
    ``codes``, for the groups ``lo`` to ``hi``; other rows (a code below 0
    has no group) are left as they are. ``method``: 0 min, 1 max, 2
    average, 3 dense."""
    cdef:
        Py_ssize_t n = codes.shape[0], i, start, end, run, last, k
        Py_ssize_t total = 0, largest = 0, c, dense
        int64_t g, width = hi - lo
        int64_t* starts
        Item* items = NULL
        Item* tmp = NULL
        double rank
        bint failed = False
    if keys.shape[0] != n or out.shape[0] != n:
        raise ValueError("columns of different lengths")
    if width <= 0:
        return
    starts = <int64_t*>calloc(width + 2, sizeof(int64_t))
    if starts == NULL:
        raise MemoryError
    with nogil:
        # starts[g + 2] counts group g, and after the sums starts[g + 1] is
        # where its next row goes; when all are placed, where it ends
        for i in range(n):
            g = codes[i] - lo
            if 0 <= g < width:
                starts[g + 2] += 1
        for g in range(width):
            c = starts[g + 2]
            largest = max(largest, c)
            total += c
            starts[g + 2] = total
        if total:
            items = <Item*>lazy_rows_memory(total * sizeof(Item))
            tmp = <Item*>lazy_rows_memory(largest * sizeof(Item))
            failed = items == NULL or tmp == NULL
        if total and not failed:
            for i in range(n):
                g = codes[i] - lo
                if 0 <= g < width:
                    k = starts[g + 1]
                    items[k].key = keys[i]
                    items[k].row = i
                    starts[g + 1] = k + 1
            for g in range(width):
                start = starts[g]
                end = starts[g + 1]
                c = end - start
                if c <= 24:
                    _sort_few(&items[start], c)
                elif c <= 4096:
                    _merge_sort(&items[start], tmp, c)
                else:
                    _radix_sort(&items[start], tmp, c)
                run = start
                dense = 0
                while run < end:
                    last = run
                    while last + 1 < end and items[last + 1].key == items[run].key:
                        last += 1
                    dense += 1
                    if method == 0:
                        rank = <double>(run - start + 1)
                    elif method == 1:
                        rank = <double>(last - start + 1)
                    elif method == 2:
                        rank = <double>((run - start + 1) + (last - start + 1)) / 2.0
                    else:
                        rank = <double>dense
                    for k in range(run, last + 1):
                        out[items[k].row] = rank
                    run = last + 1
        free(items)
        free(tmp)
        free(starts)
    if failed:
        raise MemoryError


@cython.boundscheck(False)
@cython.wraparound(False)
def text_ranges(
    const int64_t[::1] offsets,
    const uint8_t[::1] data,
    const int64_t[::1] cut_at,
    const uint8_t[::1] cuts,
    cnp.intp_t[::1] out,
    Py_ssize_t lo,
    Py_ssize_t hi,
):
    """Set ``out`` of rows ``lo`` to ``hi`` to how many of the rising texts
    ``cuts`` are not above the row's text, by the order of their bytes."""
    cdef:
        Py_ssize_t i, low, high, mid, n_cuts = cut_at.shape[0] - 1
        int64_t size, length
        int cmp
        const uint8_t* text = &data[0] if data.shape[0] else NULL
        const uint8_t* cut = &cuts[0] if cuts.shape[0] else NULL
    if not 0 <= lo <= hi <= min(offsets.shape[0] - 1, out.shape[0]):
        raise ValueError("rows out of bounds")
    if n_cuts < 0:
        raise ValueError("no offsets")
    if lo < hi and not 0 <= offsets[lo] <= offsets[hi] <= data.shape[0]:
        raise ValueError("texts out of bounds")
    if n_cuts and not 0 <= cut_at[0] <= cut_at[n_cuts] <= cuts.shape[0]:
        raise ValueError("cuts out of bounds")
    with nogil:
        for i in range(lo, hi):
            size = offsets[i + 1] - offsets[i]
            low = 0
            high = n_cuts
            while low < high:
                mid = (low + high) // 2
                length = cut_at[mid + 1] - cut_at[mid]
                cmp = 0
                if size and length:
                    cmp = memcmp(
                        text + offsets[i], cut + cut_at[mid], min(size, length)
                    )
                if cmp == 0:
                    cmp = (size > length) - (size < length)
                if cmp >= 0:
                    low = mid + 1
                else:
                    high = mid
            out[i] = low


@cython.boundscheck(False)
@cython.wraparound(False)
def range_parts(
    const int64_t[:] values, int64_t low, int64_t width, Py_ssize_t n_parts
):
    """The part of each of ``values``, of ``n_parts`` that each take ``width``
    values from ``low`` on. Values below go to the first part, those above to
    the last."""
    cdef:
        Py_ssize_t i, n = values.shape[0]
        # (a product with the inverse: a division of integers takes most of
        # the time. The parts still are in the order of the values, and equal
        # values are in one part.)
        double each, part, last = n_parts - 1
        cnp.ndarray[cnp.intp_t, ndim=1] result = np.empty(n, dtype=np.intp)
        cnp.intp_t* out = <cnp.intp_t*>cnp.PyArray_DATA(result)
    if width < 1 or n_parts < 1:
        raise ValueError("parts of no values")
    each = 1.0 / width
    with nogil:
        for i in range(n):
            # (as unsigned numbers, whose difference is right for any two)
            part = (<uint64_t>values[i] - <uint64_t>low) * each
            part = part if values[i] > low else 0
            out[i] = <cnp.intp_t>(part if part < last else last)
    return result


def read_pieces(
    int fd, const int64_t[::1] places, const int64_t[::1] sizes, uint8_t[::1] out
):
    """Fill ``out`` with the pieces of a file that start at ``places`` and have
    ``sizes`` bytes, one after the other; the number of bytes read, fewer when
    the file ends before or cannot be read. The GIL is let go of once for all: a
    read of a few KB takes less time than to get it back from other threads."""
    cdef:
        Py_ssize_t i, n = places.shape[0]
        int64_t at, left, done, filled = 0, total = 0
    if sizes.shape[0] != n:
        raise ValueError("as many sizes as places")
    for i in range(n):
        if sizes[i] < 0:
            raise ValueError("a piece of a negative size")
        total += sizes[i]
    if total != out.shape[0]:
        raise ValueError("the pieces do not have the size of the array")
    if not total:
        return 0
    with nogil:
        for i in range(n):
            at, left = places[i], sizes[i]
            while left:
                done = lazy_rows_pread(fd, &out[filled], left, at)
                if done <= 0:
                    break
                filled += done
                at += done
                left -= done
            if left:
                break
    return filled


@cython.boundscheck(False)
@cython.wraparound(False)
def ranges_of(
    const int64_t[::1] values,
    const int64_t[::1] bounds,
    cnp.intp_t[::1] out,
    Py_ssize_t lo,
    Py_ssize_t hi,
):
    """Put in ``out[lo:hi]`` how many of the rising ``bounds`` are not above
    each of ``values[lo:hi]``: ``np.searchsorted(bounds, values, "right")``
    without a branch that depends on the values."""
    cdef:
        Py_ssize_t i, at, step, n_bounds = bounds.shape[0], size = 1
        int64_t value
        int64_t[::1] padded
        const int64_t* cut
    if not (0 <= lo <= hi <= values.shape[0] and hi <= out.shape[0]):
        raise ValueError("rows out of range")
    # (as many bounds as a search by halves tests)
    while size <= n_bounds:
        size *= 2
    cuts = np.full(size, np.iinfo(np.int64).max, dtype=np.int64)
    cuts[:n_bounds] = bounds
    padded = cuts
    cut = &padded[0]
    with nogil:
        for i in range(lo, hi):
            value = values[i]
            at = 0
            step = size >> 1
            while step:
                at += step & -<Py_ssize_t>(cut[at + step - 1] <= value)
                step >>= 1
            out[i] = at if at < n_bounds else n_bounds


# Rows hashed at once, whose slots are then on their way from memory
cdef enum:
    AHEAD = 32


cdef inline uint64_t _with_key(uint64_t h, int64_t key) noexcept nogil:
    """The hash of a row's keys so far (``h``) and one more."""
    h = (h ^ <uint64_t>key) * 0x9E3779B97F4A7C15ULL
    return h ^ (h >> 32)


cdef uint64_t* _grown_slots(
    uint64_t* slots, uint64_t size, uint64_t new_size
) noexcept nogil:
    """The slots of ``number_keys`` in a table of ``new_size``; frees ``slots``.
    NULL when out of memory."""
    cdef:
        uint64_t i, at, mask = new_size - 1
        uint64_t* out = _table(new_size)
    if out != NULL:
        for i in range(size):
            if slots[i]:
                at = (slots[i] >> 32) & mask
                while out[at]:
                    at = (at + 1) & mask
                out[at] = slots[i]
    free(slots)
    return out


@cython.boundscheck(False)
@cython.wraparound(False)
def number_keys(list keys):
    """Number the rows of the int64 columns ``keys`` by their values, in order
    of first appearance: ``(each row's number, each number's first row, how
    many rows have it)``. One thread, one table that grows with the distinct
    rows. A slot holds half of the hash and the number (from 1), so that a
    row is compared with one whose hash is the same, and tables of many
    distinct rows stay small."""
    cdef:
        Py_ssize_t i, j, k, last, n, n_keys = len(keys)
        const int64_t[::1] column
        const int64_t** cols = NULL
        uint64_t* slots = NULL
        int64_t* values = NULL
        int64_t* first = NULL
        int64_t* sizes = NULL
        int64_t* codes
        int64_t* grown
        int64_t found = 0, room = 1024, number
        uint64_t h, at, size = 4096, mask = 4095
        uint64_t[AHEAD] hashes
        bint failed = False
        cnp.ndarray[int64_t, ndim=1] codes_arr, first_arr, sizes_arr
    if not n_keys:
        raise ValueError("no keys")
    n = len(keys[0])
    if n >= LOW32:
        raise ValueError("too many rows")
    for key in keys:
        column = key
        if column.shape[0] != n:
            raise ValueError("keys of different lengths")
    codes_arr = np.empty(n, dtype=np.int64)
    codes = <int64_t*>cnp.PyArray_DATA(codes_arr)
    cols = <const int64_t**>malloc(n_keys * sizeof(int64_t*))
    slots = _table(size)
    values = <int64_t*>malloc(room * n_keys * sizeof(int64_t))
    first = <int64_t*>malloc(room * sizeof(int64_t))
    sizes = <int64_t*>malloc(room * sizeof(int64_t))
    if (
        cols == NULL or slots == NULL or values == NULL
        or first == NULL or sizes == NULL
    ):
        free(cols)
        free(slots)
        free(values)
        free(first)
        free(sizes)
        raise MemoryError
    for j in range(n_keys):
        column = keys[j]
        cols[j] = &column[0] if n else NULL
    with nogil:
        for i in range(n):
            if i % AHEAD == 0:
                last = min(i + AHEAD, n)
                for k in range(i, last):
                    h = 0
                    for j in range(n_keys):
                        h = _with_key(h, cols[j][k])
                    hashes[k - i] = h & LOW32
                    lazy_rows_fetch(&slots[h & mask])
            if i:
                # (rows with the key of the row before are not looked up again)
                for j in range(n_keys):
                    if cols[j][i] != cols[j][i - 1]:
                        break
                else:
                    codes[i] = codes[i - 1]
                    sizes[codes[i]] += 1
                    continue
            h = hashes[i % AHEAD]
            at = h & mask
            number = -1
            while slots[at]:
                if slots[at] >> 32 == h:
                    number = <int64_t>(slots[at] & LOW32) - 1
                    for j in range(n_keys):
                        if values[number * n_keys + j] != cols[j][i]:
                            number = -1
                            break
                    if number >= 0:
                        break
                at = (at + 1) & mask
            if number >= 0:
                codes[i] = number
                sizes[number] += 1
                continue
            if found == room:
                room *= 2
                grown = <int64_t*>realloc(values, room * n_keys * sizeof(int64_t))
                if grown != NULL:
                    values = grown
                    grown = <int64_t*>realloc(first, room * sizeof(int64_t))
                if grown != NULL:
                    first = grown
                    grown = <int64_t*>realloc(sizes, room * sizeof(int64_t))
                if grown == NULL:
                    failed = True
                    break
                sizes = grown
            for j in range(n_keys):
                values[found * n_keys + j] = cols[j][i]
            codes[i] = found
            first[found] = i
            sizes[found] = 1
            found += 1
            slots[at] = h << 32 | <uint64_t>found
            if <uint64_t>found * 2 > size:
                slots = _grown_slots(slots, size, size * 4)
                if slots == NULL:
                    failed = True
                    break
                size *= 4
                mask = size - 1
    free(cols)
    free(slots)
    free(values)
    if failed:
        free(first)
        free(sizes)
        raise MemoryError
    first_arr = np.empty(found, dtype=np.int64)
    sizes_arr = np.empty(found, dtype=np.int64)
    memcpy(cnp.PyArray_DATA(first_arr), first, found * sizeof(int64_t))
    memcpy(cnp.PyArray_DATA(sizes_arr), sizes, found * sizeof(int64_t))
    free(first)
    free(sizes)
    return codes_arr, first_arr, sizes_arr


ctypedef fused wide_t:
    int64_t
    double


ctypedef fused half_t:
    int32_t
    float


@cython.boundscheck(False)
@cython.wraparound(False)
def halved(const wide_t[::1] values, half_t[::1] out):
    """Write ``values`` to ``out`` in half the space; whether that kept every
    one (a NaN stays one). Stops after a block of rows that it does not."""
    cdef:
        Py_ssize_t i = 0, end, n = values.shape[0]
        half_t half
        uint8_t kept = 1
    if wide_t is double:
        if half_t is not float:
            raise TypeError("whole numbers and floats do not mix")
    elif half_t is float:
        raise TypeError("whole numbers and floats do not mix")
    if out.shape[0] != n:
        raise ValueError("values and out do not have as many rows")
    with nogil:
        while i < n and kept:
            end = min(i + 1024, n)
            while i < end:
                half = <half_t>values[i]
                out[i] = half
                if wide_t is double:
                    kept &= (<double>half == values[i]) | (values[i] != values[i])
                else:
                    kept &= <int64_t>half == values[i]
                i += 1
    return bool(kept)


cdef enum:
    # rows whose places are found before their values are added
    PLACE_BLOCK = 512
    SUMS_AT_ONCE = 4  # (sums of floats, see ``_Steps.begin``)
    BLOCK_BYTES = 64  # (a bit for each)
    # ``add_at_keys``: what is done with the values of a key's rows
    SUM_FLOAT = 0
    SUM_INT = 1
    COUNT_ROWS = 2
    COUNT_FLOAT = 3
    MIN_FLOAT = 4
    MAX_FLOAT = 5
    MIN_INT = 6
    MAX_INT = 7
    ADD_SUMS = 8
    SPREAD = 9


cdef struct Step:
    int kind
    void* into
    const void* values


cdef void _add_block(
    Step* s, const Py_ssize_t* rows, const Py_ssize_t* at, Py_ssize_t m
) noexcept nogil:
    cdef:
        Py_ssize_t j
        int64_t* whole = <int64_t*>s.into
        double* real = <double*>s.into
        const int64_t* v = <const int64_t*>s.values
        const double* f = <const double*>s.values
        double x
        int64_t y
    if s.kind == SUM_FLOAT:
        for j in range(m):
            x = f[rows[j]]
            if x == x:
                real[at[j]] += x
    elif s.kind == SUM_INT:
        for j in range(m):
            # (wraps as NumPy's sum does)
            whole[at[j]] = <int64_t>(<uint64_t>whole[at[j]] + <uint64_t>v[rows[j]])
    elif s.kind == COUNT_ROWS:
        for j in range(m):
            whole[at[j]] += 1
    elif s.kind == COUNT_FLOAT:
        for j in range(m):
            x = f[rows[j]]
            whole[at[j]] += x == x
    elif s.kind == MIN_FLOAT:
        for j in range(m):
            x = f[rows[j]]
            # (NaN until the key's first value)
            if x == x and not real[at[j]] <= x:
                real[at[j]] = x
    elif s.kind == MAX_FLOAT:
        for j in range(m):
            x = f[rows[j]]
            if x == x and not real[at[j]] >= x:
                real[at[j]] = x
    elif s.kind == ADD_SUMS:
        for j in range(m):
            real[at[j]] += f[rows[j]]
    elif s.kind == MIN_INT:
        for j in range(m):
            y = v[rows[j]]
            if y < whole[at[j]]:
                whole[at[j]] = y
    else:
        for j in range(m):
            y = v[rows[j]]
            if y > whole[at[j]]:
                whole[at[j]] = y


@cython.boundscheck(False)
@cython.wraparound(False)
def add_at_keys(
    const int64_t[::1] keys,
    int64_t low,
    Py_ssize_t lo,
    Py_ssize_t hi,
    const uint8_t[::1] selection,
    list steps,
):
    """Add the rows whose key is one of ``low + lo`` to ``low + hi - 1`` to
    the arrays of ``steps`` at ``key - low``. A step is ``(kind, into,
    values)``: ``into`` int64 or float64 by its kind, ``values`` of the same
    type with a value for each row (None to count rows). Rows not in
    ``selection`` (when given) are left out. Threads that take ranges of their
    own share nothing."""
    cdef:
        Py_ssize_t i = 0, j, m, end, n = keys.shape[0], n_steps = len(steps)
        uint64_t place, width = <uint64_t>(hi - lo) if hi > lo else 0
        uint64_t base = <uint64_t>low + <uint64_t>lo
        bint chosen = selection is not None
        Py_ssize_t rows[PLACE_BLOCK]
        Py_ssize_t at[PLACE_BLOCK]
        Step* todo
        const int64_t[::1] whole
        const double[::1] real
    if lo < 0:
        raise ValueError("a place before the first")
    if chosen and selection.shape[0] != n:
        raise ValueError("keys and selection do not have as many rows")
    for kind, into, values in steps:
        if not 0 <= kind <= ADD_SUMS:
            raise ValueError(f"no step {kind}")
        if len(into) < hi:
            raise ValueError("a place past the last")
        if (values is None) != (kind == COUNT_ROWS):
            raise ValueError("rows are counted without values, only")
        if values is not None and len(values) != n:
            raise ValueError("keys and values do not have as many rows")
    todo = <Step*>malloc(max(n_steps, 1) * sizeof(Step))
    if todo == NULL:
        raise MemoryError()
    try:
        for j, (kind, into, values) in enumerate(steps):
            todo[j].kind = kind
            todo[j].values = NULL
            if not into.flags.writeable:
                raise ValueError("into is read-only")
            # (the views check the types; ``steps`` keeps the arrays alive)
            if kind in (SUM_FLOAT, MIN_FLOAT, MAX_FLOAT, ADD_SUMS):
                real = into
                todo[j].into = <void*>&real[0] if len(into) else NULL
            else:
                whole = into
                todo[j].into = <void*>&whole[0] if len(into) else NULL
            if values is None or n == 0:
                continue
            if kind in (
                SUM_FLOAT, MIN_FLOAT, MAX_FLOAT, COUNT_FLOAT, ADD_SUMS
            ):
                real = values
                todo[j].values = <const void*>&real[0]
            else:
                whole = values
                todo[j].values = <const void*>&whole[0]
        with nogil:
            while i < n:
                end = min(i + PLACE_BLOCK, n)
                m = 0
                if chosen:
                    while i < end:
                        place = <uint64_t>keys[i] - base
                        rows[m] = i
                        at[m] = lo + <Py_ssize_t>place
                        m += (place < width) & (selection[i] != 0)
                        i += 1
                else:
                    while i < end:
                        place = <uint64_t>keys[i] - base
                        rows[m] = i
                        at[m] = lo + <Py_ssize_t>place
                        m += place < width
                        i += 1
                for j in range(n_steps):
                    _add_block(&todo[j], rows, at, m)
    finally:
        free(todo)


cdef enum:
    # ``aggregate_at_places``: how the values of a column are stored
    AS_INT8 = 0
    AS_INT16 = 1
    AS_INT32 = 2
    AS_INT64 = 3
    AS_UINT8 = 4
    AS_UINT16 = 5
    AS_UINT32 = 6
    AS_DOUBLE = 7


# Floats below it hold each whole number
cdef double MOST_WHOLE = 2.0 ** 53


cdef struct Stored:
    int kind
    const char* data
    # the bits of the rows with a value, from bit ``offset`` on; NULL: all have one
    const uint8_t* valid
    Py_ssize_t offset


cdef struct PlacedKey:
    Stored values
    uint64_t low
    uint64_t width
    uint64_t unit
    int64_t stride


_STORED = {
    "i1": AS_INT8, "i2": AS_INT16, "i4": AS_INT32, "i8": AS_INT64,
    "u1": AS_UINT8, "u2": AS_UINT16, "u4": AS_UINT32, "u8": AS_INT64,
    "b1": AS_UINT8, "f8": AS_DOUBLE, "M8": AS_INT64, "m8": AS_INT64,
}


cdef Stored _stored(cnp.ndarray values, tuple valid, Py_ssize_t n) except *:
    """``valid``: None, or the bits of Arrow and the place of the first row's."""
    cdef:
        Stored out
        const uint8_t[::1] bits
    if values.ndim != 1 or len(values) != n or not values.flags.c_contiguous:
        raise ValueError("a column is not one piece with a value for each row")
    out.kind = _STORED[f"{values.dtype.kind}{values.dtype.itemsize}"]
    out.data = cnp.PyArray_BYTES(values)
    out.valid = NULL
    out.offset = 0
    if valid is not None:
        bits, out.offset = valid
        if out.offset < 0 or bits.shape[0] * 8 < out.offset + n:
            raise ValueError("fewer bits than rows")
        if n:
            out.valid = &bits[0]
    return out


cdef inline bint _has_value(const Stored* column, Py_ssize_t row) noexcept nogil:
    row += column.offset
    return (column.valid[row >> 3] >> (row & 7)) & 1


cdef bint _have_values(
    const Stored* column, Py_ssize_t start, Py_ssize_t m, uint8_t* out
) noexcept nogil:
    """1 in ``out`` for each of the ``m`` rows from ``start`` on with a value, else 0.
    False when all have one: ``out`` may not be filled then."""
    cdef:
        Py_ssize_t bit = column.offset + start, whole = m >> 3, i, j
        const uint8_t* bits = column.valid + (bit >> 3)
        int shift = bit & 7
        uint64_t eight
        uint8_t some, all_of = 0xFF
        uint8_t eights[BLOCK_BYTES]
    for i in range(whole):
        some = bits[i] >> shift
        if shift:
            some |= <uint8_t>(bits[i + 1] << (8 - shift))
        eights[i] = some
        all_of &= some
    for j in range(whole << 3, m):
        out[j] = _has_value(column, start + j)
        all_of &= 0xFF if out[j] else 0
    if all_of == 0xFF:
        return False
    for i in range(whole):
        # (each of eight bytes takes its bit of the copies, and is 0x80 if it was set)
        eight = (eights[i] * 0x0101010101010101ULL) & 0x8040201008040201ULL
        eight = ((eight + 0x7F7F7F7F7F7F7F7FULL) >> 7) & 0x0101010101010101ULL
        memcpy(out + (i << 3), &eight, 8)
    return True


ctypedef fused stored_t:
    int8_t
    int16_t
    int32_t
    int64_t
    uint8_t
    uint16_t
    uint32_t


ctypedef fused loaded_t:
    int64_t
    double


cdef inline void _load_as(
    const stored_t* values, Py_ssize_t m, loaded_t* out
) noexcept nogil:
    cdef Py_ssize_t j
    for j in range(m):
        out[j] = <loaded_t>values[j]


cdef void _load(
    Stored* column, Py_ssize_t start, Py_ssize_t m, loaded_t* out
) noexcept nogil:
    """The ``m`` values of a column from ``start`` on."""
    if column.kind == AS_INT8:
        _load_as(<const int8_t*>column.data + start, m, out)
    elif column.kind == AS_INT16:
        _load_as(<const int16_t*>column.data + start, m, out)
    elif column.kind == AS_INT32:
        _load_as(<const int32_t*>column.data + start, m, out)
    elif column.kind == AS_INT64:
        _load_as(<const int64_t*>column.data + start, m, out)
    elif column.kind == AS_UINT8:
        _load_as(<const uint8_t*>column.data + start, m, out)
    elif column.kind == AS_UINT16:
        _load_as(<const uint16_t*>column.data + start, m, out)
    elif column.kind == AS_UINT32:
        _load_as(<const uint32_t*>column.data + start, m, out)
    elif loaded_t is double:
        memcpy(out, <const double*>column.data + start, m * sizeof(double))


cdef void _load_rows(
    Stored* column, const int32_t* chosen, Py_ssize_t m, loaded_t* out
) noexcept nogil:
    """The values of a column in the ``m`` rows ``chosen``."""
    cdef Py_ssize_t j
    for j in range(m):
        if column.kind == AS_DOUBLE:
            out[j] = <loaded_t>(<const double*>column.data)[chosen[j]]
        elif column.kind == AS_INT64:
            out[j] = <loaded_t>(<const int64_t*>column.data)[chosen[j]]
        else:
            _load[loaded_t](column, chosen[j], 1, &out[j])


cdef bint _add_float_places(
    PlacedKey* key, Py_ssize_t start, Py_ssize_t m, int64_t* at, uint8_t* dropped
) noexcept nogil:
    """``_add_places`` for a key of floats, in steps that the compiler makes SIMD."""
    cdef:
        const double* values = <const double*>key.values.data + start
        double low = <double><int64_t>key.low, width = <double>key.width
        double d, code
        double codes[PLACE_BLOCK]
        double again[PLACE_BLOCK]
        int32_t whole[PLACE_BLOCK]
        const int64_t* bits = <const int64_t*>codes
        const int64_t* bits_again = <const int64_t*>again
        int64_t unlike = 0
        Py_ssize_t j
    for j in range(m):
        # (0.5 has no place; + 0.0 makes 0.0 of -0.0)
        d = (values[j] - low) + 0.0
        code = d if d < width else 0.5
        code = code if code >= 0.0 else 0.5
        codes[j] = code if d == d else 0.0
    for j in range(m):
        whole[j] = <int32_t>codes[j]
    for j in range(m):
        again[j] = <double>whole[j]
    for j in range(m):
        unlike |= bits[j] ^ bits_again[j]
    for j in range(m):
        dropped[j] |= values[j] != values[j]
    for j in range(m):
        at[j] += whole[j] * key.stride
    return unlike == 0


@cython.cdivision(True)
cdef bint _add_places(
    PlacedKey* key, Py_ssize_t start, Py_ssize_t m, int64_t* at, uint8_t* dropped
) noexcept nogil:
    """Add to ``at`` what each value of ``key`` stands for; False when one has no
    place. ``dropped`` is set for a missing one."""
    cdef:
        int64_t values[PLACE_BLOCK]
        uint8_t present[PLACE_BLOCK]
        const double* real
        double x
        uint64_t d, code
        double share = 1.0 / <double>key.unit
        bint fits = True
        Py_ssize_t j
    if (
        key.values.kind == AS_DOUBLE and key.values.valid == NULL
        and key.unit == 1 and key.width <= INT32_MAX
    ):
        return _add_float_places(key, start, m, at, dropped)
    if key.values.kind == AS_DOUBLE:
        # whole numbers, and NaN for a missing one
        real = <const double*>key.values.data + start
        for j in range(m):
            x = real[j]
            dropped[j] |= x != x
            x = x if x == x else <double><int64_t>key.low
            x = x if -MOST_WHOLE < x < MOST_WHOLE else 0.5
            values[j] = <int64_t>x
            fits &= <double>values[j] == x
    else:
        _load[int64_t](&key.values, start, m, values)
    if key.values.valid != NULL and _have_values(&key.values, start, m, present):
        for j in range(m):
            dropped[j] |= present[j] ^ 1
            values[j] = values[j] if present[j] else <int64_t>key.low
    if key.unit == 1:
        for j in range(m):
            d = <uint64_t>values[j] - key.low
            fits &= d < key.width
            at[j] = <int64_t>(<uint64_t>at[j] + d * <uint64_t>key.stride)
        return fits
    for j in range(m):
        d = <uint64_t>values[j] - key.low
        # (exact for a multiple of ``unit``, which is all that has a place)
        code = <uint64_t><int64_t>(<double><int64_t>d * share + 0.5)
        fits &= (code < key.width) & (code * key.unit == d)
        at[j] = <int64_t>(<uint64_t>at[j] + code * <uint64_t>key.stride)
    return fits


@cython.cdivision(True)
cdef inline void _add_spread(double* place, Py_ssize_t n_places, double x) noexcept nogil:
    """Add ``x`` to the squares of the distances from the mean, that mean and the number
    of values, each ``n_places`` after the other (``moments_add_value``)."""
    cdef:
        double delta = x - place[n_places]
        double n = place[2 * n_places] + 1.0
        double share = delta / n
    place[0] += delta * share * (n - 1.0)
    place[n_places] += share
    place[2 * n_places] = n


cdef const double* _floats_of(
    Stored* column, Py_ssize_t start, const int32_t* chosen, Py_ssize_t m, double* room
) noexcept nogil:
    """The ``m`` values of a column from ``start`` on, or those ``chosen``: where they
    are stored or in ``room``, NaN for a missing one."""
    cdef:
        uint8_t present[PLACE_BLOCK]
        bint gaps = column.valid != NULL
        Py_ssize_t j
    if chosen != NULL:
        _load_rows[double](column, chosen, m, room)
        for j in range(m if gaps else 0):
            room[j] = room[j] if _has_value(column, chosen[j]) else NAN
        return room
    if gaps:
        gaps = _have_values(column, start, m, present)
    if column.kind == AS_DOUBLE and not gaps:
        return <const double*>column.data + start
    _load[double](column, start, m, room)
    if gaps:
        for j in range(m):
            room[j] = room[j] if present[j] else NAN
    return room


cdef void _apply_whole(
    int kind, int64_t* into, const int64_t* at, Stored* column, Py_ssize_t start,
    const int32_t* chosen, Py_ssize_t m
) noexcept nogil:
    """A step of ``aggregate_at_places`` in whole numbers, for the ``m`` rows from
    ``start`` on, or those ``chosen``."""
    cdef:
        int64_t v[PLACE_BLOCK]
        int64_t neutral
        uint8_t present[PLACE_BLOCK]
        bint gaps = column.valid != NULL
        Py_ssize_t j
    if chosen == NULL:
        _load[int64_t](column, start, m, v)
        gaps = gaps and _have_values(column, start, m, present)
    else:
        _load_rows[int64_t](column, chosen, m, v)
        for j in range(m if gaps else 0):
            present[j] = _has_value(column, chosen[j])
    if gaps:
        # (a missing value becomes one that the step does not count)
        neutral = 0
        if kind == MIN_INT:
            neutral = INT64_MAX
        elif kind == MAX_INT:
            neutral = INT64_MIN
        for j in range(m):
            v[j] = v[j] if present[j] else neutral
    if kind == SUM_INT:
        for j in range(m):
            into[at[j]] = <int64_t>(<uint64_t>into[at[j]] + <uint64_t>v[j])
    elif kind == MIN_INT:
        for j in range(m):
            if v[j] < into[at[j]]:
                into[at[j]] = v[j]
    elif kind == MAX_INT:
        for j in range(m):
            if v[j] > into[at[j]]:
                into[at[j]] = v[j]


cdef void _apply_floats(
    int kind, void* into, const int64_t* at, const double* f, Py_ssize_t m,
    Py_ssize_t n_places
) noexcept nogil:
    """A step of ``aggregate_at_places`` for ``m`` floats, NaN for a missing one."""
    cdef:
        int64_t* whole = <int64_t*>into
        double* real = <double*>into
        Py_ssize_t j
    if kind == SUM_FLOAT:
        for j in range(m):
            if f[j] == f[j]:
                add_exactly(&real[at[j]], &real[n_places + at[j]], f[j])
    elif kind == SPREAD:
        for j in range(m):
            if f[j] == f[j]:
                _add_spread(&real[at[j]], n_places, f[j])
    elif kind == COUNT_FLOAT:
        for j in range(m):
            whole[at[j]] += f[j] == f[j]
    elif kind == MIN_FLOAT:
        for j in range(m):
            if f[j] == f[j] and not real[at[j]] <= f[j]:
                real[at[j]] = f[j]
    elif kind == MAX_FLOAT:
        for j in range(m):
            if f[j] == f[j] and not real[at[j]] >= f[j]:
                real[at[j]] = f[j]


cdef void _count_missing(
    int64_t* into, const int64_t* at, const double* f, Py_ssize_t m
) noexcept nogil:
    """Take one from the place of each value that is missing."""
    cdef:
        int64_t missing = 0
        Py_ssize_t j
    for j in range(m):
        missing += f[j] != f[j]
    if missing:
        for j in range(m):
            into[at[j]] -= f[j] != f[j]


def smallest_and_largest(
    values: np.ndarray, tuple valid, Py_ssize_t lo, Py_ssize_t hi
) -> tuple[int, int] | None:
    """Those of the rows ``lo:hi`` of a key as in ``aggregate_at_places``; None if all
    are missing. Floats that are not whole numbers below 2 ** 53 raise ValueError."""
    cdef:
        Stored column = _stored(values, valid, len(values))
        int64_t v[PLACE_BLOCK]
        uint8_t present[PLACE_BLOCK]
        int64_t low = INT64_MAX, high = INT64_MIN
        double x, real_low = MOST_WHOLE, real_high = -MOST_WHOLE
        const double* real
        bint gaps
        Py_ssize_t i, j, m
    if not 0 <= lo <= hi <= len(values):
        raise ValueError("no such rows")
    with nogil:
        i = lo
        while i < hi:
            m = min(PLACE_BLOCK, hi - i)
            gaps = column.valid != NULL and _have_values(&column, i, m, present)
            if column.kind == AS_DOUBLE:
                real = <const double*>column.data + i
                for j in range(m):
                    # (no comparison holds for NaN)
                    x = real[j] if not gaps or present[j] else NAN
                    real_low = x if x < real_low else real_low
                    real_high = x if x > real_high else real_high
            else:
                _load[int64_t](&column, i, m, v)
                for j in range(m):
                    if not gaps or present[j]:
                        low = v[j] if v[j] < low else low
                        high = v[j] if v[j] > high else high
            i += m
    if column.kind == AS_DOUBLE:
        if real_low > real_high:
            return None
        if real_low <= -MOST_WHOLE or real_high >= MOST_WHOLE:
            raise ValueError("not a whole number")
        if real_low != <int64_t>real_low or real_high != <int64_t>real_high:
            raise ValueError("not a whole number")
        return <int64_t>real_low, <int64_t>real_high
    return None if low > high else (low, high)


cdef inline void _add_side_by_side(
    const int64_t* at, const double* const* values, double* places, Py_ssize_t m,
    int width
) noexcept nogil:
    """``add_exactly`` for ``width`` columns at once, in steps that the compiler makes
    SIMD. A place has the totals of all, and then what rounding has added to them."""
    cdef:
        double x[SUMS_AT_ONCE]
        double y, t, c
        double* total
        double* lost
        Py_ssize_t i
        int j
    for i in range(m):
        total = places + at[i] * 2 * width
        lost = total + width
        for j in range(width):
            x[j] = values[j][i]
        for j in range(width):
            y = x[j] - lost[j]
            t = total[j] + y
            c = (t - total[j]) - y
            c = c if fabs(c) < 1e308 else 0.0
            lost[j] = c if x[j] == x[j] else lost[j]
            total[j] = t if x[j] == x[j] else total[j]


cdef class _Places:
    """The keys of ``aggregate_at_places``, as it reads them."""

    cdef:
        PlacedKey* parts
        Py_ssize_t n_keys, n_rows
        int64_t size  # the places that the keys have
        bint gaps  # a key may be missing
        const uint8_t* chosen
        object alive

    def __cinit__(self, list keys, const uint8_t[::1] selection):
        self.n_keys, self.n_rows = len(keys), len(keys[0][0])
        self.size = 1
        self.gaps = False
        self.chosen = NULL
        self.alive = keys, selection
        if selection is not None:
            if selection.shape[0] != self.n_rows:
                raise ValueError("no such rows")
            if self.n_rows:
                self.chosen = &selection[0]
        self.parts = <PlacedKey*>malloc(self.n_keys * sizeof(PlacedKey))
        if self.parts == NULL:
            raise MemoryError()
        for j, (values, valid, low, width, unit, stride) in enumerate(keys):
            if width < 1 or unit < 1 or stride != self.size:
                raise ValueError("the keys do not fill the places")
            self.size *= width
            self.parts[j].values = _stored(values, valid, self.n_rows)
            self.gaps |= self.parts[j].values.valid != NULL
            self.gaps |= self.parts[j].values.kind == AS_DOUBLE
            self.parts[j].low = <uint64_t><int64_t>low
            self.parts[j].width = width
            self.parts[j].unit = unit
            self.parts[j].stride = stride

    def __dealloc__(self):
        free(self.parts)

    cdef bint of_rows(
        self, Py_ssize_t start, Py_ssize_t m, int64_t* at
    ) noexcept nogil:
        """The places of the ``m`` rows from ``start`` on; False when one has none."""
        cdef:
            uint8_t dropped[PLACE_BLOCK]
            Py_ssize_t j
        memset(at, 0, m * sizeof(int64_t))
        if self.gaps:
            memset(dropped, 0, m)
        for j in range(self.n_keys):
            if not _add_places(&self.parts[j], start, m, at, dropped):
                return False
        if self.gaps:
            for j in range(m):
                at[j] = self.size if dropped[j] else at[j]
        if self.chosen != NULL:
            for j in range(m):
                at[j] = at[j] if self.chosen[start + j] else self.size
        return True


cdef class _Steps:
    """The steps of ``aggregate_at_places``, each into an array of ``n_places``."""

    cdef:
        Stored* columns
        int* kinds
        void** into
        Py_ssize_t n_steps, n_places
        object alive
        # Of ``begin``: the sums of floats, whose places lie side by side here,
        # and the rows of each place before those that are added
        int* sums
        Py_ssize_t n_sums
        double* side_by_side
        int64_t* rows_before

    def __cinit__(self, list steps, Py_ssize_t n_rows, Py_ssize_t n_places):
        cdef:
            int64_t[::1] whole
            double[::1] real
        self.n_steps, self.n_places, self.alive = len(steps), n_places, steps
        self.columns = <Stored*>malloc(max(self.n_steps, 1) * sizeof(Stored))
        self.kinds = <int*>malloc(max(self.n_steps, 1) * sizeof(int))
        self.into = <void**>malloc(max(self.n_steps, 1) * sizeof(void*))
        if self.columns == NULL or self.kinds == NULL or self.into == NULL:
            raise MemoryError()
        for j, (kind, out, values, valid) in enumerate(steps):
            if kind not in (
                SUM_FLOAT, SUM_INT, COUNT_FLOAT, MIN_FLOAT, MAX_FLOAT, MIN_INT, MAX_INT,
                SPREAD,
            ):
                raise ValueError(f"no step {kind}")
            self.kinds[j] = kind
            self.columns[j] = _stored(values, valid, n_rows)
            if len(out) != n_places * {SUM_FLOAT: 2, SPREAD: 3}.get(kind, 1):
                raise ValueError("not as many places as the keys have")
            # (the views check the types)
            if kind in (SUM_FLOAT, MIN_FLOAT, MAX_FLOAT, SPREAD):
                real = out
                self.into[j] = &real[0]
            else:
                whole = out
                self.into[j] = &whole[0]
            if self.columns[j].kind == AS_DOUBLE and kind in (
                SUM_INT, MIN_INT, MAX_INT
            ):
                raise TypeError("floats as whole numbers")

    def __dealloc__(self):
        free(self.columns)
        free(self.kinds)
        free(self.into)
        free(self.sums)
        free(self.side_by_side)
        free(self.rows_before)

    cdef Py_ssize_t _summed_at_once(self, Py_ssize_t first) noexcept nogil:
        """How many places side by side the sums from ``first`` on have: one of them
        may be of no column."""
        return 2 if self.n_sums - first <= 2 else SUMS_AT_ONCE

    cdef int begin(self, const int64_t[::1] rows) except -1:
        """Before many rows for each place are added: sums of floats are added up side
        by side, and of floats only the missing ones are counted. ``rows`` has the rows
        of each place so far. (``end`` puts the results where they belong.)"""
        cdef:
            Py_ssize_t j, i, p, width
            const double* places
            double* own
        self.sums = <int*>malloc(max(self.n_steps, 1) * sizeof(int))
        self.rows_before = <int64_t*>malloc(self.n_places * sizeof(int64_t))
        if self.sums == NULL or self.rows_before == NULL:
            raise MemoryError()
        memcpy(self.rows_before, &rows[0], self.n_places * sizeof(int64_t))
        for j in range(self.n_steps):
            if self.kinds[j] == SUM_FLOAT:
                self.sums[self.n_sums] = <int>j
                self.n_sums += 1
        if self.n_sums == 0 or (self.n_sums == 1 and self.n_places > PLACE_BLOCK):
            # (one alone, with many places, is as fast where it is)
            self.n_sums = 0
            return 0
        self.side_by_side = <double*>calloc(
            (self.n_sums + SUMS_AT_ONCE) * 2 * self.n_places, sizeof(double)
        )
        if self.side_by_side == NULL:
            raise MemoryError()
        for j in range(self.n_sums):
            places = <const double*>self.into[self.sums[j]]
            own = self._places_of(j, &width)
            for p in range(self.n_places):
                for i in range(2):
                    own[(2 * p + i) * width] = places[i * self.n_places + p]
        return 0

    cdef double* _places_of(self, Py_ssize_t j, Py_ssize_t* width) noexcept nogil:
        """The total of the ``j``-th sum at the first place; the next number of its is
        ``width`` further."""
        cdef Py_ssize_t first = j - j % SUMS_AT_ONCE
        width[0] = self._summed_at_once(first)
        return self.side_by_side + first * 2 * self.n_places + j - first

    cdef void end(self, const int64_t[::1] rows) noexcept nogil:
        cdef:
            Py_ssize_t j, i, p, width
            double* places
            const double* own
            int64_t* counts
        for j in range(self.n_sums):
            places = <double*>self.into[self.sums[j]]
            own = self._places_of(j, &width)
            for p in range(self.n_places):
                for i in range(2):
                    places[i * self.n_places + p] = own[(2 * p + i) * width]
        for j in range(self.n_steps):
            if self.kinds[j] == COUNT_FLOAT:
                counts = <int64_t*>self.into[j]
                for p in range(self.n_places):
                    counts[p] += rows[p] - self.rows_before[p]

    cdef void _add_sums(
        self, const int64_t* at, Py_ssize_t start, Py_ssize_t m
    ) noexcept nogil:
        """The ``m`` rows from ``start`` on, to the sums side by side."""
        cdef:
            double floats[SUMS_AT_ONCE][PLACE_BLOCK]
            const double* values[SUMS_AT_ONCE]
            double* places
            Py_ssize_t first, j, width
        first = 0
        while first < self.n_sums:
            places = self._places_of(first, &width)
            for j in range(width):
                # (a place too many adds up the first column again)
                values[j] = values[0] if first + j >= self.n_sums else _floats_of(
                    &self.columns[self.sums[first + j]], start, NULL, m, floats[j]
                )
            if width == 2:
                _add_side_by_side(at, values, places, m, 2)
            else:
                _add_side_by_side(at, values, places, m, SUMS_AT_ONCE)
            first += SUMS_AT_ONCE

    cdef void add(
        self, const int64_t* at, Py_ssize_t start, const int32_t* chosen, Py_ssize_t m
    ) noexcept nogil:
        """The ``m`` rows from ``start`` on, or those ``chosen``, to the places ``at``."""
        cdef:
            double floats[PLACE_BLOCK]
            const double* values = NULL
            Stored* loaded = NULL  # the column that they are of
            Stored* column
            int kind
            Py_ssize_t j
        if self.n_sums:
            self._add_sums(at, start, m)
        for j in range(self.n_steps):
            column = &self.columns[j]
            kind = self.kinds[j]
            if kind in (SUM_INT, MIN_INT, MAX_INT):
                _apply_whole(kind, <int64_t*>self.into[j], at, column, start, chosen, m)
                continue
            if kind == SUM_FLOAT and self.n_sums:
                continue
            if (
                loaded == NULL or column.data != loaded.data
                or column.kind != loaded.kind or column.valid != loaded.valid
                or column.offset != loaded.offset
            ):
                values = _floats_of(column, start, chosen, m, floats)
                loaded = column
            if kind == COUNT_FLOAT and self.rows_before != NULL:
                _count_missing(<int64_t*>self.into[j], at, values, m)
            else:
                _apply_floats(kind, self.into[j], at, values, m, self.n_places)


@cython.boundscheck(False)
@cython.wraparound(False)
def aggregate_at_places(
    list keys,
    list steps,
    Py_ssize_t lo,
    Py_ssize_t hi,
    const uint8_t[::1] selection,
    int64_t[::1] rows,
    int64_t[::1] first,
    int64_t before=0,
):
    """Add the rows ``lo:hi`` to the arrays of ``steps``, at a place for each
    combination of the keys. A key is ``(values, valid, low, width, unit, stride)``:
    the value ``low + i * unit``, for ``i`` below ``width``, adds ``i * stride``. It
    may be of floats that are whole numbers, NaN where one is missing. A
    step is as for ``add_at_keys``, with the values as they are stored and ``valid``;
    the places of a float sum come twice, first the totals and then what rounding has
    added to them (see ``add_exactly``), those of a spread three times
    (``_add_spread``).
    ``valid`` is None, or the bits of the rows that have a value and the place of the
    first (Arrow's). ``rows`` gets the rows of each place and ``first`` the first of
    them, counted from ``before``: the rows before those given. All have one more place
    than the keys, for the rows not in ``selection`` or with a missing key. Returns
    False, with the arrays of no use, when a row has no place."""
    cdef:
        _Places places = _Places(keys, selection)
        _Steps todo = _Steps(steps, places.n_rows, places.size + 1)
        Py_ssize_t i, j, m
        int64_t at[PLACE_BLOCK]
        bint fits = True
    if not 0 <= lo <= hi <= places.n_rows:
        raise ValueError("no such rows")
    if rows.shape[0] != places.size + 1 or first.shape[0] != places.size + 1:
        raise ValueError("not as many places as the keys have")
    if hi - lo >= SUMS_AT_ONCE * rows.shape[0]:
        todo.begin(rows)
    with nogil:
        i = lo
        while i < hi:
            m = min(PLACE_BLOCK, hi - i)
            fits = places.of_rows(i, m, at)
            if not fits:
                break
            for j in range(m):
                if rows[at[j]] == 0:
                    first[at[j]] = before + i + j
                rows[at[j]] += 1
            todo.add(at, i, NULL, m)
            i += m
        if todo.rows_before != NULL:
            todo.end(rows)
    return bool(fits)


cdef inline double _smaller(double a, double b) noexcept nogil:
    return a if a <= b or b != b else b


cdef inline double _larger(double a, double b) noexcept nogil:
    return a if a >= b or b != b else b


@cython.boundscheck(False)
@cython.wraparound(False)
cdef void _merge_sums(
    double* total, double* lost, const double* more, const double* more_lost,
    Py_ssize_t n,
) noexcept nogil:
    cdef:
        Py_ssize_t i
        double both, part
    for i in range(n):
        both = total[i] + more[i]
        part = both - total[i]
        # (Knuth's: what ``both`` lacks, whichever of the two is larger)
        lost[i] = (
            lost[i] + more_lost[i]
            - ((total[i] - (both - part)) + (more[i] - part))
        )
        total[i] = both


@cython.boundscheck(False)
@cython.wraparound(False)
def merge_places(
    list steps, list rows, list first, Py_ssize_t lo, Py_ssize_t hi
) -> None:
    """
    Put what several threads found for the places ``lo:hi`` (``aggregate_at_places``)
    into what the first of them found.

    ``steps`` has the kind of each step and its arrays, one of each thread, ``rows``
    and ``first`` one of each thread. The totals of a float sum are final then.
    """
    cdef:
        double[::1] total, more
        int64_t[::1] into, others
        int64_t[::1] own_rows = rows[0], own_first = first[0]
        const int64_t[::1] more_rows, more_first
        Py_ssize_t i, n, size = own_rows.shape[0]
        int kind

    if not 0 <= lo <= hi <= size:
        raise ValueError("no such places")
    for kind, parts in steps:
        if kind in (SUM_INT, COUNT_ROWS, COUNT_FLOAT, MIN_INT, MAX_INT):
            into = parts[0]
            for other in parts[1:]:
                others = other
                if into.shape[0] < size or others.shape[0] < size:
                    raise ValueError("arrays of different sizes")
                with nogil:
                    if kind == MIN_INT:
                        for i in range(lo, hi):
                            into[i] = min(into[i], others[i])
                    elif kind == MAX_INT:
                        for i in range(lo, hi):
                            into[i] = max(into[i], others[i])
                    else:
                        for i in range(lo, hi):
                            into[i] += others[i]
            continue
        n = 2 * size if kind == SUM_FLOAT else size
        if kind not in (SUM_FLOAT, MIN_FLOAT, MAX_FLOAT):
            raise ValueError("not a step whose places can be merged here")
        total = parts[0]
        for other in parts[1:]:
            more = other
            if total.shape[0] < n or more.shape[0] < n:
                raise ValueError("arrays of different sizes")
            if lo == hi:
                continue
            with nogil:
                if kind == MIN_FLOAT:
                    for i in range(lo, hi):
                        total[i] = _smaller(total[i], more[i])
                elif kind == MAX_FLOAT:
                    for i in range(lo, hi):
                        total[i] = _larger(total[i], more[i])
                else:
                    _merge_sums(
                        &total[lo], &total[size + lo], &more[lo], &more[size + lo],
                        hi - lo,
                    )
        if kind == SUM_FLOAT:
            with nogil:
                for i in range(lo, hi):
                    # (infinite totals have nothing that they lost)
                    if total[size + i] - total[size + i] == 0:
                        total[i] -= total[size + i]
    for other_rows, other_first in zip(rows[1:], first[1:], strict=True):
        more_rows, more_first = other_rows, other_first
        if more_rows.shape[0] != size or more_first.shape[0] != size:
            raise ValueError("arrays of different sizes")
        with nogil:
            for i in range(lo, hi):
                if more_rows[i] > 0 and (
                    own_rows[i] == 0 or more_first[i] < own_first[i]
                ):
                    own_first[i] = more_first[i]
                own_rows[i] += more_rows[i]


# The three steps for more places than fit the cache: the place of each row, the rows
# by ranges of ``2 ** shift`` places, and the aggregates of one range


@cython.boundscheck(False)
@cython.wraparound(False)
def places_of_rows(
    list keys,
    const uint8_t[::1] selection,
    int shift,
    int32_t[::1] out,
    int64_t[::1] counts,
):
    """The place of each row, for ``keys`` as in ``aggregate_at_places``. Adds the rows
    of each range of places to ``counts``. Returns False when a row has no place."""
    cdef:
        _Places places = _Places(keys, selection)
        Py_ssize_t i = 0, j, m, n = places.n_rows
        int64_t at[PLACE_BLOCK]
        bint fits = True
    if places.size >= INT32_MAX or not 0 <= shift < 32:
        raise ValueError("too many places")
    if out.shape[0] != n or counts.shape[0] != (places.size >> shift) + 1:
        raise ValueError("not as many rows or ranges as the keys have")
    with nogil:
        while i < n:
            m = min(PLACE_BLOCK, n - i)
            fits = places.of_rows(i, m, at)
            if not fits:
                break
            for j in range(m):
                out[i + j] = <int32_t>at[j]
                counts[at[j] >> shift] += 1
            i += m
    return bool(fits)


@cython.boundscheck(False)
@cython.wraparound(False)
def rows_by_places(
    const int32_t[::1] places,
    int shift,
    Py_ssize_t lo,
    Py_ssize_t hi,
    int64_t[::1] starts,
    int32_t[::1] out_places,
    int32_t[::1] out_rows,
) -> None:
    """Write the rows ``lo:hi`` and their ``places`` from ``starts`` on, which has a
    number for each range of places and is moved past what was written."""
    cdef:
        Py_ssize_t i, n_ranges = starts.shape[0], n = places.shape[0]
        int64_t to
        int32_t place
        bint fits = True
    if not 0 <= lo <= hi <= n or n > INT32_MAX or not 0 <= shift < 32:
        raise ValueError("no such rows")
    if out_places.shape[0] != n or out_rows.shape[0] != n:
        raise ValueError("no room for each row")
    with nogil:
        for i in range(lo, hi):
            place = places[i]
            if not 0 <= place >> shift < n_ranges:
                fits = False
                break
            to = starts[place >> shift]
            if not 0 <= to < n:
                fits = False
                break
            starts[place >> shift] = to + 1
            out_places[to] = place
            out_rows[to] = <int32_t>i
    if not fits:
        raise ValueError("the starts do not fit the places")


@cython.boundscheck(False)
@cython.wraparound(False)
def aggregate_rows_at_places(
    const int32_t[::1] places,
    const int32_t[::1] chosen,
    int64_t low,
    list steps,
    int64_t n_rows,
    int64_t[::1] rows,
    int64_t[::1] first,
) -> None:
    """Add the rows ``chosen``, of columns of ``n_rows``, to the arrays of ``steps`` at
    their ``places``, counted from ``low`` on. The rest is as for
    ``aggregate_at_places``, with an array's place for each of ``rows``."""
    cdef:
        _Steps todo = _Steps(steps, n_rows, rows.shape[0])
        Py_ssize_t i = 0, j, m, n = chosen.shape[0], size = rows.shape[0]
        int64_t at[PLACE_BLOCK]
        bint fits = True
    if places.shape[0] != n or first.shape[0] != size:
        raise ValueError("not as many places as rows")
    with nogil:
        while i < n:
            m = min(PLACE_BLOCK, n - i)
            for j in range(m):
                at[j] = places[i + j] - low
                fits &= (0 <= at[j] < size) & (0 <= chosen[i + j] < n_rows)
            if not fits:
                break
            for j in range(m):
                if rows[at[j]] == 0:
                    first[at[j]] = chosen[i + j]
                rows[at[j]] += 1
            todo.add(at, 0, &chosen[i], m)
            i += m
    if not fits:
        raise ValueError("a row or place past the last")


@cython.boundscheck(False)
@cython.wraparound(False)
def take_groups(const int64_t[::1] rows, list columns, Py_ssize_t start) -> int:
    """For each ``(values, out)`` of ``columns``, both of numbers of eight bytes, write
    the values of the places with any ``rows`` into ``out`` from ``start`` on. Returns
    how many these are."""
    cdef:
        Py_ssize_t i, k = 0, n = rows.shape[0]
        cnp.ndarray values, out
        # (one more, as each place is written before it is known to count)
        int32_t[::1] at = np.empty(n + 1, dtype=np.int32)
        const uint64_t* found
        uint64_t* to
    if n >= INT32_MAX:
        raise ValueError("too many places")
    with nogil:
        for i in range(n):
            at[k] = <int32_t>i
            k += rows[i] != 0
    for values, out in columns:
        if (
            values.itemsize != 8 or out.itemsize != 8 or values.shape[0] < n
            or values.ndim != 1 or out.ndim != 1
            or not 0 <= start <= out.shape[0] - k
            or not values.flags.c_contiguous or not out.flags.carray
        ):
            raise ValueError("columns that do not fit the places")
        found = <const uint64_t*>cnp.PyArray_DATA(values)
        to = <uint64_t*>cnp.PyArray_DATA(out) + start
        with nogil:
            for i in range(k):
                to[i] = found[at[i]]
    return k


# --------------------------------------------------------------------------
# A table of the keys seen. A key is a row of one or two words, the first of which
# is neither of the two below but for a row without one

cdef enum:
    # the table is cut into regions by the upper bits of a hash
    REGIONS = 64

# A free slot, and the key of a row that cannot be one
cdef uint64_t NO_KEY = 0
cdef uint64_t NOT_SEEN = 0xFFFFFFFFFFFFFFFFULL

cdef inline uint64_t _hash_of(const uint64_t* key, int words) noexcept nogil:
    return _mix(key[0] ^ _mix(key[1])) if words == 2 else _mix(key[0])


cdef inline bint _same_key(
    const uint64_t* a, const uint64_t* b, int words
) noexcept nogil:
    return a[0] == b[0] and (words == 1 or a[1] == b[1])


cdef int _words_of(const uint64_t[:, ::1] keys) except -1:
    """The words of each of ``keys``."""
    if not 1 <= keys.shape[1] <= 2:
        raise ValueError("a key has one word or two")
    return <int>keys.shape[1]


ctypedef fused packed_t:
    int32_t
    int64_t
    uint64_t
    float
    double


def values_of_codes(
    codes: np.ndarray, const int64_t[::1] of_code, int64_t[::1] out
) -> None:
    """``of_code[codes]`` into ``out``; the ``codes`` are of any signed type."""
    cdef:
        Py_ssize_t n = len(codes), i
        int64_t size = of_code.shape[0], code
        const int32_t[::1] of_4
        bint fits = True

    if out.shape[0] != n:
        raise ValueError("out must have a place for each code")
    if codes.dtype == np.int32:
        of_4 = codes
        with nogil:
            for i in range(n):
                code = of_4[i]
                if not 0 <= code < size:
                    fits = False
                    break
                out[i] = of_code[code]
    else:
        np.asarray(out)[:] = np.asarray(of_code)[codes]
    if not fits:
        raise IndexError("a code has no value")


@cython.boundscheck(False)
@cython.wraparound(False)
def pack_column(
    const packed_t[::1] values,
    const uint8_t[::1] missing,
    bint nan_is_missing,
    int64_t scale,
    int64_t unit,
    int64_t low,
    uint64_t width,
    uint64_t step,
    uint64_t[:, ::1] keys,
):
    """Add ``step`` times a code of each of ``values`` to the first word of its row
    of ``keys`` (1 for the first column): 0 for a missing value, else ``1 + (value * scale -
    low) / unit``. Where that is not a whole number below ``width``, the row's
    key is the largest of all, which no table holds."""
    cdef:
        Py_ssize_t i, n = values.shape[0]
        packed_t value
        int64_t whole = 0
        uint64_t code
        double real
        # whole numbers below this times ``scale`` are floats one by one
        int64_t limit = (<int64_t>1 << 53) // scale if scale > 0 else 0
        bint ok
        const uint8_t* absent = NULL
    if keys.shape[0] != n or (missing is not None and missing.shape[0] != n):
        raise ValueError("values, missing and keys do not have as many rows")
    if scale < 1 or unit < 1:
        raise ValueError("scale or unit is not positive")
    if missing is not None and n:
        absent = &missing[0]
    with nogil:
        for i in range(n):
            if absent != NULL and absent[i]:
                continue
            value = values[i]
            if packed_t is float or packed_t is double:
                if value != value:
                    if not nan_is_missing:
                        keys[i, 0] = NOT_SEEN
                    continue
                real = <double>value * <double>scale
                # (beyond these, floats are not whole numbers one by one)
                ok = -9007199254740992.0 < real < 9007199254740992.0
                if ok:
                    whole = <int64_t>(real + (0.5 if real >= 0 else -0.5))
                    ok = <double>whole / <double>scale == <double>value
            else:
                ok = True
                if packed_t is uint64_t:
                    ok = value <= 9223372036854775807ULL
                whole = <int64_t>value
                if scale != 1:
                    ok = ok and -limit < whole < limit
                    if ok:
                        whole *= scale
            code = <uint64_t>whole - <uint64_t>low
            if unit != 1:
                ok = ok and code % <uint64_t>unit == 0
                code //= <uint64_t>unit
            if ok and whole >= low and code < width and keys[i, 0] != NOT_SEEN:
                keys[i, 0] += (code + 1) * step
            else:
                keys[i, 0] = NOT_SEEN


cdef inline uint64_t _slot_of(uint64_t h, uint64_t size) noexcept nogil:
    """The slot in its region of a key with hash ``h``."""
    return ((h & LOW32) * size) >> 32


@cython.boundscheck(False)
@cython.wraparound(False)
def unseen_rows(
    const uint64_t[:, ::1] keys, const uint64_t[:, ::1] slots, int64_t[::1] out
):
    """Put the rows of ``keys`` that ``slots`` does not hold in ``out``,
    ascending; how many there are. Another thread may add keys meanwhile."""
    cdef:
        Py_ssize_t n = keys.shape[0], i = 0, j, m, found = 0
        uint64_t size = slots.shape[0] // REGIONS
        uint64_t h, key, at, held
        const uint64_t* row
        const uint64_t* region[BLOCK]
        uint64_t places[BLOCK]
        int words = _words_of(keys)
    if out.shape[0] < n or size < 1 or slots.shape[1] != words:
        raise ValueError("out or slots do not fit")
    with nogil:
        while i < n:
            m = min(<Py_ssize_t>BLOCK, n - i)
            for j in range(m):
                h = _hash_of(&keys[i + j, 0], words)
                region[j] = &slots[0, 0] + (h >> 58) * size * words
                places[j] = _slot_of(h, size)
                lazy_rows_fetch(region[j] + places[j] * words)
            for j in range(m):
                row = &keys[i + j, 0]
                key = row[0]
                at = places[j]
                # (a region always has a free slot)
                while True:
                    held = lazy_rows_load(region[j] + at * words)
                    if held == NO_KEY or (
                        held == key
                        and (words == 1 or region[j][at * 2 + 1] == row[1])
                    ):
                        break
                    at += 1
                    if at == size:
                        at = 0
                # (branch-free: the keys found follow no pattern)
                out[found] = i + j
                found += held != key
            i += m
    return found


@cython.boundscheck(False)
@cython.wraparound(False)
def enter_keys(
    const uint64_t[:, ::1] keys,
    uint64_t[:, ::1] slots,
    int64_t[::1] counts,
    int lo,
    int hi,
    uint8_t[::1] added=None,
):
    """Add the ``keys`` that belong to the regions ``lo:hi`` of ``slots`` where
    it does not hold them; ``counts`` has the keys of each region, and ``added``
    is set to 1 at the rows that were. False when a region is too full, and some
    keys were left out. One thread at a time may add to a region."""
    cdef:
        Py_ssize_t n = keys.shape[0], i = 0, j, m
        uint64_t size = slots.shape[0] // REGIONS
        int64_t most = size - size // 4 - 1
        uint64_t h, at
        const uint64_t* key
        uint64_t* region
        uint64_t* slot
        uint64_t hashes[BLOCK]
        Py_ssize_t rows[BLOCK]
        uint8_t* mark = NULL
        int part, words = _words_of(keys)
        bint full = False
    if added is not None:
        if added.shape[0] != n:
            raise ValueError("keys and added do not have as many rows")
        mark = &added[0] if n else NULL
    if (
        counts.shape[0] != REGIONS
        or not 0 <= lo <= hi <= REGIONS
        or most < 1
        or slots.shape[1] != words
    ):
        raise ValueError("counts, slots or regions do not fit")
    with nogil:
        while i < n:
            m = 0
            while i < n and m < BLOCK:
                key = &keys[i, 0]
                h = _hash_of(key, words)
                part = <int>(h >> 58)
                if (
                    lo <= part
                    and part < hi
                    and key[0] != NO_KEY
                    and key[0] != NOT_SEEN
                ):
                    lazy_rows_fetch(
                        &slots[0, 0] + (part * size + _slot_of(h, size)) * words
                    )
                    hashes[m] = h
                    rows[m] = i
                    m += 1
                i += 1
            for j in range(m):
                h = hashes[j]
                key = &keys[rows[j], 0]
                part = <int>(h >> 58)
                region = &slots[0, 0] + part * size * words
                at = _slot_of(h, size)
                while True:
                    slot = region + at * words
                    if slot[0] == NO_KEY or (
                        slot[0] == key[0] and (words == 1 or slot[1] == key[1])
                    ):
                        break
                    at += 1
                    if at == size:
                        at = 0
                if slot[0] != NO_KEY:
                    continue
                if counts[part] >= most:
                    full = True
                    continue
                if words == 2:
                    slot[1] = key[1]
                lazy_rows_store(slot, key[0])
                counts[part] += 1
                if mark != NULL:
                    mark[rows[j]] = 1
    return not full


cdef inline uint64_t _word_of(uint64_t h, uint64_t size) noexcept nogil:
    """The word of the bits of a key with hash ``h``, of ``size`` words."""
    return ((h >> 32) * size) >> 32


cdef inline uint64_t _bits_of(uint64_t h) noexcept nogil:
    """The bits of a key with hash ``h`` in its word."""
    return (
        (<uint64_t>1 << (h & 63))
        | (<uint64_t>1 << ((h >> 6) & 63))
        | (<uint64_t>1 << ((h >> 12) & 63))
    )


@cython.boundscheck(False)
@cython.wraparound(False)
def set_key_bits(
    const uint64_t[:, ::1] keys, uint64_t[::1] bits, int64_t[::1] out
):
    """Set three bits of a word of ``bits`` for each of ``keys``, and put the
    rows whose bits were all set before in ``out``, ascending; how many there
    are. Of the rows with one key, on any thread, all but one are among them;
    the others there are few while ``bits`` has many for each key (a Bloom
    filter in blocks of a word: Putze, Sanders, Singler 2007)."""
    cdef:
        Py_ssize_t n = keys.shape[0], i = 0, j, m, found = 0
        uint64_t size = bits.shape[0], h, mask
        uint64_t places[BLOCK]
        uint64_t masks[BLOCK]
        int words = _words_of(keys)
    if out.shape[0] < n or not 0 < size <= LOW32:
        raise ValueError("out or bits do not fit")
    with nogil:
        while i < n:
            m = min(<Py_ssize_t>BLOCK, n - i)
            for j in range(m):
                h = _hash_of(&keys[i + j, 0], words)
                places[j] = _word_of(h, size)
                masks[j] = _bits_of(h)
                lazy_rows_fetch(&bits[places[j]])
            for j in range(m):
                mask = masks[j]
                out[found] = i + j
                found += lazy_rows_set_bits(&bits[places[j]], mask) & mask == mask
            i += m
    return found


@cython.boundscheck(False)
@cython.wraparound(False)
def rows_with_bits(
    const uint64_t[:, ::1] keys, const uint64_t[::1] bits, int64_t[::1] out
):
    """Put the rows of ``keys`` whose bits ``set_key_bits`` set in ``bits`` in
    ``out``, ascending; how many there are."""
    cdef:
        Py_ssize_t n = keys.shape[0], i = 0, j, m, found = 0
        uint64_t size = bits.shape[0], h
        uint64_t places[BLOCK]
        uint64_t masks[BLOCK]
        int words = _words_of(keys)
    if out.shape[0] < n or not 0 < size <= LOW32:
        raise ValueError("out or bits do not fit")
    with nogil:
        while i < n:
            m = min(<Py_ssize_t>BLOCK, n - i)
            for j in range(m):
                h = _hash_of(&keys[i + j, 0], words)
                places[j] = _word_of(h, size)
                masks[j] = _bits_of(h)
                lazy_rows_fetch(&bits[places[j]])
            for j in range(m):
                out[found] = i + j
                found += bits[places[j]] & masks[j] == masks[j]
            i += m
    return found


# --------------------------------------------------------------------------
# A table of groups: a packed key, and what is known of its rows

cdef enum:
    # ``add_to_groups``: a count or a row's number held in 32 bits (the steps
    # before are those of ``add_at_keys``)
    ADD_COUNTS = 9
    MIN_ROW = 10
    TAGS_READ = 8

cdef struct Field:
    int kind
    Py_ssize_t offset
    const char* values


cdef struct Region:
    # ``size`` records of ``width`` bytes, and for each a byte: 0 where it is
    # free, else 128 and 7 bits of the hash of its key. The first bytes come
    # again after the last, so that eight can be read from any place on.
    char* records
    char* tags
    uint64_t size

cdef uint64_t EACH = 0x0101010101010101ULL
cdef uint64_t HIGH = 0x8080808080808080ULL


cdef inline bint _has_key(
    const char* record, const uint64_t* key, int words
) noexcept nogil:
    # (records lie at multiples of 4 bytes)
    cdef uint64_t held
    memcpy(&held, record, 8)
    if words == 1 or held != key[0]:
        return held == key[0]
    memcpy(&held, record + 8, 8)
    return held == key[1]


cdef inline uint64_t _tag_of(uint64_t h) noexcept nogil:
    # (the bits above those of the slot, below those of the region)
    return ((h >> 40) & 0x7F) | 0x80


cdef inline Region _region(uint32_t[::1] words, int64_t size, Py_ssize_t width):
    cdef Region region
    if not TAGS_READ <= size <= <int64_t>LOW32 or (
        words.shape[0] * 4 < size * (width + 1) + TAGS_READ
    ):
        raise ValueError("a region does not fit its records")
    region.records = <char*>&words[0]
    region.tags = region.records + size * width
    region.size = <uint64_t>size
    return region


cdef inline char* _likely(
    const Region* region, Py_ssize_t width, uint64_t h
) noexcept nogil:
    """The first record from its slot on that may be that of the key with hash
    ``h``, by its tag, or else the first free one."""
    cdef:
        uint64_t at = _slot_of(h, region.size)
        uint64_t tags = lazy_rows_eight(region.tags + at)
        uint64_t x = tags ^ (EACH * _tag_of(h))
    x = (x - EACH) & ~x & HIGH
    x = x if x else ~tags & HIGH
    # (without either, any will do)
    at += lazy_rows_lowest(x | (<uint64_t>1 << 63)) >> 3
    return region.records + (at if at < region.size else at - region.size) * width


cdef char* _find(
    const Region* region,
    Py_ssize_t width,
    uint64_t h,
    const uint64_t* key,
    int words,
    bint* there,
) noexcept nogil:
    """The record of ``key``, or the free one that it can have."""
    cdef:
        uint64_t at = _slot_of(h, region.size), tag = EACH * _tag_of(h)
        uint64_t tags, x, i
        char* p
    while True:
        tags = lazy_rows_eight(region.tags + at)
        x = tags ^ tag
        x = (x - EACH) & ~x & HIGH
        while x:
            i = at + (lazy_rows_lowest(x) >> 3)
            p = region.records + (i if i < region.size else i - region.size) * width
            if _has_key(p, key, words):
                there[0] = True
                return p
            x &= x - 1
        x = ~tags & HIGH
        if x:
            i = at + (lazy_rows_lowest(x) >> 3)
            there[0] = False
            return region.records + (
                i if i < region.size else i - region.size
            ) * width
        at += TAGS_READ
        if at >= region.size:
            at -= region.size


cdef inline void _tagged(
    const Region* region, Py_ssize_t width, const char* record, uint64_t h
) noexcept nogil:
    """Mark ``record`` as in use."""
    cdef uint64_t at = <uint64_t>((record - region.records) // width)
    region.tags[at] = <char>_tag_of(h)
    if at < TAGS_READ:
        region.tags[region.size + at] = <char>_tag_of(h)


cdef inline void _start(
    char* record, const uint64_t* key, int words, const Field* fields, int n
) noexcept nogil:
    """Make a record of zeros that of ``key``, without rows."""
    cdef:
        int f
        double nan = NAN
        int64_t most = 0x7FFFFFFFFFFFFFFFLL, least = -most - 1
        uint32_t last = 0xFFFFFFFFUL
    memcpy(record, key, 8 * words)
    for f in range(n):
        if fields[f].kind == MIN_FLOAT or fields[f].kind == MAX_FLOAT:
            memcpy(record + fields[f].offset, &nan, 8)
        elif fields[f].kind == MIN_INT:
            memcpy(record + fields[f].offset, &most, 8)
        elif fields[f].kind == MAX_INT:
            memcpy(record + fields[f].offset, &least, 8)
        elif fields[f].kind == MIN_ROW:
            memcpy(record + fields[f].offset, &last, 4)


cdef void _add_field(
    const Field* field, char* const* records, const Py_ssize_t* rows, Py_ssize_t m
) noexcept nogil:
    """Add the values of ``rows`` to their ``records``."""
    cdef:
        Py_ssize_t j, offset = field.offset
        int kind = field.kind
        const double* f = <const double*>field.values
        const int64_t* v = <const int64_t*>field.values
        double x, real
        int64_t y, whole
        uint32_t few
        char* p
    if kind == SUM_FLOAT or kind == ADD_SUMS:
        for j in range(m):
            x = f[rows[j]]
            if kind == SUM_FLOAT and x != x:
                continue
            p = records[j] + offset
            memcpy(&real, p, 8)
            real += x
            memcpy(p, &real, 8)
    elif kind == SUM_INT:
        for j in range(m):
            p = records[j] + offset
            memcpy(&whole, p, 8)
            # (wraps as NumPy's sum does)
            whole = <int64_t>(<uint64_t>whole + <uint64_t>v[rows[j]])
            memcpy(p, &whole, 8)
    elif kind == COUNT_ROWS or kind == COUNT_FLOAT or kind == ADD_COUNTS:
        for j in range(m):
            p = records[j] + offset
            memcpy(&few, p, 4)
            if kind == COUNT_ROWS:
                few += 1
            elif kind == COUNT_FLOAT:
                few += f[rows[j]] == f[rows[j]]
            else:
                few += <uint32_t>v[rows[j]]
            memcpy(p, &few, 4)
    elif kind == MIN_FLOAT or kind == MAX_FLOAT:
        for j in range(m):
            x = f[rows[j]]
            if x != x:
                continue
            p = records[j] + offset
            memcpy(&real, p, 8)
            # (NaN until the first value)
            if (kind == MIN_FLOAT and not real <= x) or (
                kind == MAX_FLOAT and not real >= x
            ):
                memcpy(p, &x, 8)
    elif kind == MIN_ROW:
        for j in range(m):
            p = records[j] + offset
            memcpy(&few, p, 4)
            if <uint32_t>v[rows[j]] < few:
                few = <uint32_t>v[rows[j]]
                memcpy(p, &few, 4)
    else:
        for j in range(m):
            y = v[rows[j]]
            p = records[j] + offset
            memcpy(&whole, p, 8)
            if (y < whole) if kind == MIN_INT else (y > whole):
                memcpy(p, &y, 8)


@cython.boundscheck(False)
@cython.wraparound(False)
def add_to_groups(
    const uint64_t[:, ::1] keys,
    const int64_t[::1] chosen,
    list regions,
    const int64_t[::1] sizes,
    int64_t[::1] counts,
    int64_t[::1] most,
    int lo,
    int hi,
    Py_ssize_t width,
    list steps,
    int64_t[::1] out,
):
    """Add rows to the groups of their ``keys`` in the table ``regions``, of
    which this thread has ``regions[lo:hi]``: a power of two of them, each an
    array of 32-bit words for as many records as ``sizes`` says, of ``width`` bytes
    (a key, 0 where it is free, and the fields of ``steps``), and for ``sizes`` + 8
    bytes that the search uses. A step is ``(kind, offset, values)``, the
    values int64 or float64 by its kind (None to count rows).

    A new key gets a record while its region has fewer than its number in
    ``most``; ``counts`` has the records of each. The rows of the others go to
    ``out``, ascending; returns how many. A key of all ones is that of a row
    without a number: it is left to region 0. ``chosen``: the rows to look at,
    ascending; None for all."""
    cdef:
        Py_ssize_t i = 0, j, m, k, n_keys, row, end, found = 0
        Py_ssize_t n = keys.shape[0] if chosen is None else chosen.shape[0]
        int f, part, shift = 64, n_fields = len(steps), n_regions = len(regions)
        bint every = chosen is None, there = False, mine = False
        uint64_t h
        const uint64_t* key
        const uint64_t* before
        int words = _words_of(keys)
        # the keys of a block, one for equal ones in a row, and which each row has
        uint64_t hashes[PLACE_BLOCK]
        const uint64_t* todo[PLACE_BLOCK]
        char* places[PLACE_BLOCK]
        Py_ssize_t which[PLACE_BLOCK]
        Py_ssize_t rows[PLACE_BLOCK]
        char* records[PLACE_BLOCK]
        Region table[1024]
        Field fields[MAX_COLUMNS]
        uint32_t[::1] memory
        const double[::1] real
        const int64_t[::1] whole
    if (
        not 0 <= lo <= hi <= n_regions
        or not 2 <= n_regions <= 1024
        or n_regions & (n_regions - 1)
        or counts.shape[0] != n_regions
        or sizes.shape[0] != n_regions
        or most.shape[0] != n_regions
        or n_fields > MAX_COLUMNS
        or width < 8 * words
        or width % 4
    ):
        raise ValueError("the regions or steps do not fit")
    while n_regions >> (64 - shift) > 1:
        shift -= 1
    for part in range(lo, hi):
        memory = regions[part]
        table[part] = _region(memory, sizes[part], width)
        if most[part] >= sizes[part]:
            raise ValueError("a region without a free record")
    for f, (kind, offset, values) in enumerate(steps):
        k = 4 if kind in (COUNT_ROWS, COUNT_FLOAT, ADD_COUNTS, MIN_ROW) else 8
        if not 0 <= kind <= MIN_ROW or not 8 * words <= offset <= width - k:
            raise ValueError(f"no step {kind} at {offset}")
        if (values is None) != (kind == COUNT_ROWS):
            raise ValueError("rows are counted without values, only")
        if values is not None and len(values) != keys.shape[0]:
            raise ValueError("keys and values do not have as many rows")
        fields[f].kind = kind
        fields[f].offset = offset
        fields[f].values = NULL
        if values is None or not len(values):
            continue
        # (the views check the types; ``steps`` keeps the arrays alive)
        if kind in (SUM_FLOAT, MIN_FLOAT, MAX_FLOAT, COUNT_FLOAT, ADD_SUMS):
            real = values
            fields[f].values = <const char*>&real[0]
        else:
            whole = values
            fields[f].values = <const char*>&whole[0]
    if not every and n and not (0 <= chosen[0] and chosen[n - 1] < keys.shape[0]):
        raise ValueError("a row past the last")
    with nogil:
        while i < n:
            m = n_keys = 0
            before = NULL
            end = min(i + PLACE_BLOCK, n)
            while i < end:
                row = i if every else chosen[i]
                i += 1
                key = &keys[row, 0]
                if before == NULL or not _same_key(key, before, words):
                    before = key
                    h = _hash_of(key, words)
                    part = <int>(h >> shift)
                    if key[0] == NOT_SEEN or key[0] == NO_KEY:
                        part = 0
                    mine = (part >= lo) & (part < hi)
                    hashes[n_keys] = h
                    todo[n_keys] = key
                    n_keys += mine
                # (branch-free: which rows are this thread's follows no pattern)
                which[m] = n_keys - 1
                rows[m] = row
                m += mine
            # the tags are asked of memory first, then the record they lead to
            for j in range(n_keys):
                part = <int>(hashes[j] >> shift)
                if part >= lo and part < hi:
                    lazy_rows_fetch(
                        table[part].tags + _slot_of(hashes[j], table[part].size)
                    )
            for j in range(n_keys):
                if todo[j][0] == NOT_SEEN or todo[j][0] == NO_KEY:
                    places[j] = NULL
                    continue
                places[j] = _likely(&table[hashes[j] >> shift], width, hashes[j])
                lazy_rows_fetch(places[j])
                lazy_rows_fetch(places[j] + width - 1)
            for j in range(n_keys):
                if places[j] == NULL or _has_key(places[j], todo[j], words):
                    continue
                h = hashes[j]
                part = <int>(h >> shift)
                places[j] = _find(&table[part], width, h, todo[j], words, &there)
                if not there:
                    if counts[part] >= most[part]:
                        places[j] = NULL
                        continue
                    counts[part] += 1
                    _tagged(&table[part], width, places[j], h)
                    _start(places[j], todo[j], words, fields, n_fields)
            k = 0
            for j in range(m):
                if places[which[j]] == NULL:
                    out[found] = rows[j]
                    found += 1
                    continue
                records[k] = places[which[j]]
                rows[k] = rows[j]
                k += 1
            for f in range(n_fields):
                _add_field(&fields[f], records, rows, k)
    return found


@cython.boundscheck(False)
@cython.wraparound(False)
def rows_by_region(
    const uint64_t[:, ::1] keys,
    const int64_t[::1] chosen,
    Py_ssize_t start,
    const int64_t[::1] cuts,
    int64_t[::1] out,
):
    """Put the rows of ``keys`` (those of ``chosen``, or all; the first of ``keys``
    is row ``start``) in ``out`` by the threads that ``add_to_groups`` has for them:
    thread ``i`` has the regions ``cuts[i]:cuts[i + 1]``, of a power of two in all.
    Returns where the rows of each thread end, in their order before."""
    cdef:
        Py_ssize_t i, row, n = keys.shape[0] if chosen is None else chosen.shape[0]
        Py_ssize_t n_threads = cuts.shape[0] - 1
        int64_t n_regions = cuts[n_threads] if n_threads > 0 else 0
        int64_t region = 0, thread
        int shift = 64
        bint every = chosen is None
        const uint64_t* key
        const uint64_t* before = NULL
        int words = _words_of(keys)
        int64_t[::1] ends = np.zeros(max(n_threads, 0) + 2, dtype=np.int64)
        int64_t[::1] thread_of
    if (
        not 1 <= n_threads <= n_regions
        or cuts[0] != 0
        or n_regions < 2
        or n_regions & (n_regions - 1)
        or out.shape[0] != n
    ):
        raise ValueError("the cuts or rows do not fit")
    if not every and n and not (
        start <= chosen[0] and chosen[n - 1] < start + keys.shape[0]
    ):
        raise ValueError("a row past the last")
    thread_of = np.repeat(np.arange(n_threads), np.diff(cuts))
    if thread_of.shape[0] != n_regions:
        raise ValueError("the cuts do not ascend")
    while n_regions >> (64 - shift) > 1:
        shift -= 1
    with nogil:
        # (the rows without a number are left to region 0)
        for i in range(n):
            key = &keys[i if every else chosen[i] - start, 0]
            if before == NULL or not _same_key(key, before, words):
                before = key
                region = <int64_t>(_hash_of(key, words) >> shift)
                region *= key[0] != NOT_SEEN
            ends[thread_of[region] + 2] += 1
        for thread in range(1, n_threads + 1):
            ends[thread + 1] += ends[thread]
        before = NULL
        for i in range(n):
            row = i if every else chosen[i] - start
            key = &keys[row, 0]
            if before == NULL or not _same_key(key, before, words):
                before = key
                region = <int64_t>(_hash_of(key, words) >> shift)
                region *= key[0] != NOT_SEEN
            thread = thread_of[region] + 1
            out[ends[thread]] = row + start
            ends[thread] += 1
    return np.asarray(ends)[1 : n_threads + 1].copy()


@cython.boundscheck(False)
@cython.wraparound(False)
def move_groups(
    uint32_t[::1] region,
    int64_t size,
    uint32_t[::1] into,
    int64_t new_size,
    Py_ssize_t width,
    int words=1,
):
    """Put the records of ``region`` (``size``) in the larger ``into``, which has
    none. A key has ``words``."""
    cdef:
        int64_t i
        uint64_t key[2]
        uint64_t h
        Region old, new
        const char* p
        char* to
        bint there
    if not 1 <= words <= 2 or width < 8 * words or width % 4 or new_size <= size:
        raise ValueError("the regions do not fit")
    old = _region(region, size, width)
    new = _region(into, new_size, width)
    with nogil:
        p = old.records
        for i in range(size):
            if old.tags[i]:
                memcpy(key, p, 8 * words)
                h = _hash_of(key, words)
                to = _find(&new, width, h, key, words, &there)
                memcpy(to, p, width)
                _tagged(&new, width, to, h)
            p += width


ctypedef fused word_t:
    uint32_t
    uint64_t


@cython.boundscheck(False)
@cython.wraparound(False)
def read_field(
    const uint32_t[::1] region,
    Py_ssize_t width,
    Py_ssize_t offset,
    const int64_t[::1] at,
    word_t[::1] out,
):
    """The 4 or 8 bytes at ``offset`` of the records ``at`` of a region of
    ``add_to_groups``, each of ``width`` bytes."""
    cdef:
        Py_ssize_t i, n = at.shape[0], size = sizeof(word_t)
        int64_t row, last
        const char* records
        bint bad = False
    if (
        width < 8
        or width % 4
        or not 0 <= offset <= width - size
        or out.shape[0] != n
    ):
        raise ValueError("the field or rows do not fit")
    if n == 0:
        return
    last = region.shape[0] * 4 // width
    records = <const char*>&region[0] + offset
    with nogil:
        for i in range(n):
            row = at[i]
            if not 0 <= row < last:
                bad = True
                break
            memcpy(&out[i], records + row * width, size)
    if bad:
        raise ValueError("a row past the last")


@cython.boundscheck(False)
@cython.wraparound(False)
def put_objects(
    const int32_t[::1] places,
    int32_t low,
    cnp.ndarray table,
    cnp.ndarray out,
    Py_ssize_t start,
) -> None:
    """``out[start + i] = table[places[i] - low]`` for arrays of objects, where ``out``
    is new from ``np.empty``. (Half the time of NumPy's ``take``.)"""
    cdef:
        Py_ssize_t i, n = places.shape[0]
        PyObject **values = <PyObject **>cnp.PyArray_DATA(table)
        PyObject **target = <PyObject **>cnp.PyArray_DATA(out) + start
        PyObject *value

    assert table.dtype == object and out.dtype == object
    assert cnp.PyArray_IS_C_CONTIGUOUS(table) and cnp.PyArray_IS_C_CONTIGUOUS(out)
    assert start >= 0 and start + n <= len(out)
    for i in range(n):
        value = values[<int64_t>places[i] - low]
        Py_INCREF(<object>value)
        Py_XDECREF(target[i])
        target[i] = value


@cython.boundscheck(False)
@cython.wraparound(False)
def first_of_groups(
    const int64_t[::1] codes,
    const uint64_t[::1] order,
    Py_ssize_t k,
    Py_ssize_t n_groups,
    uint8_t[::1] out,
) -> None:
    """Whether each row is among the first ``k`` of its group by ``order``, the smallest
    first; so are all rows that tie with the last of them, and rows without a group
    (code -1). A heap of ``k`` values for each group, the largest on top."""
    cdef:
        Py_ssize_t i, at, child, n = codes.shape[0], size = n_groups * k
        int64_t code
        uint64_t value, other
        uint64_t* heap
        int64_t* count
        bint bad = False
    if k < 1 or n_groups < 0 or order.shape[0] != n or out.shape[0] != n:
        raise ValueError("the arrays do not fit")
    heap = <uint64_t*>malloc(max(size, 1) * sizeof(uint64_t))
    count = <int64_t*>calloc(max(n_groups, 1), sizeof(int64_t))
    if heap == NULL or count == NULL:
        free(heap)
        free(count)
        raise MemoryError
    with nogil:
        for i in range(n):
            code = codes[i]
            if code < 0:
                continue
            if code >= n_groups:
                bad = True
                break
            value = order[i]
            if count[code] < k:
                # up from the new end
                at = count[code]
                count[code] += 1
                while at:
                    child = (at - 1) // 2
                    other = heap[code * k + child]
                    if other >= value:
                        break
                    heap[code * k + at] = other
                    at = child
                heap[code * k + at] = value
            elif value < heap[code * k]:
                # down from the top, which goes
                at = 0
                while True:
                    child = 2 * at + 1
                    if child >= k:
                        break
                    other = heap[code * k + child]
                    if child + 1 < k and heap[code * k + child + 1] > other:
                        child += 1
                        other = heap[code * k + child]
                    if other <= value:
                        break
                    heap[code * k + at] = other
                    at = child
                heap[code * k + at] = value
        if not bad:
            for i in range(n):
                code = codes[i]
                out[i] = code < 0 or count[code] < k or order[i] <= heap[code * k]
    free(heap)
    free(count)
    if bad:
        raise ValueError("a code past the last")


@cython.boundscheck(False)
@cython.wraparound(False)
def object_addresses(cnp.ndarray values):
    """The address of the object in each row of ``values``, as int64."""
    if values.dtype != object or values.ndim != 1:
        raise ValueError("not a column of objects")
    cdef:
        cnp.ndarray rows = np.ascontiguousarray(values)
        PyObject **objects = <PyObject **>cnp.PyArray_DATA(rows)
        Py_ssize_t i, n = rows.shape[0]
        cnp.ndarray[int64_t, ndim=1] out = np.empty(n, dtype=np.int64)
    for i in range(n):
        out[i] = <int64_t><Py_ssize_t>objects[i]
    return out


@cython.boundscheck(False)
@cython.wraparound(False)
def numbers_of_dates(cnp.ndarray values):
    """``datetime.date`` objects as int32 numbers in their order, 0 for None or NaN.
    None if there are other objects."""
    if values.dtype != object or values.ndim != 1:
        raise ValueError("not a column of objects")
    cdef:
        cnp.ndarray rows = np.ascontiguousarray(values)
        PyObject **objects = <PyObject **>cnp.PyArray_DATA(rows)
        Py_ssize_t i, n = rows.shape[0]
        cnp.ndarray[int32_t, ndim=1] out = np.empty(n, dtype=np.int32)
        object value
    for i in range(n):
        value = <object>objects[i]
        if PyDate_CheckExact(value):
            out[i] = (
                PyDateTime_GET_YEAR(value) << 9
                | PyDateTime_GET_MONTH(value) << 5
                | PyDateTime_GET_DAY(value)
            )
        elif value is None or (PyFloat_CheckExact(value) and value != value):
            out[i] = 0
        else:
            return None
    return out


@cython.boundscheck(False)
@cython.wraparound(False)
def distinct_in_order(const int64_t[::1] rows, Py_ssize_t lo, Py_ssize_t hi):
    """How many different ones there are of ``rows[lo:hi]``, which ascend."""
    cdef:
        Py_ssize_t i, found = 0
    if lo < 0 or hi > rows.shape[0]:
        raise ValueError("the part is outside of the rows")
    with nogil:
        for i in range(lo + 1, hi):
            found += rows[i] != rows[i - 1]
    return found + (hi > lo)


@cython.boundscheck(False)
@cython.wraparound(False)
def left_join_rows(
    const int64_t[::1] left,
    const int64_t[::1] right,
    Py_ssize_t first,
    Py_ssize_t last,
    int64_t lo,
    int64_t hi,
    int64_t[::1] out_left,
    int64_t[::1] out_right,
):
    """The row pairs of a left join for its left rows ``lo`` to ``hi``: the pairs
    ``first`` to ``last`` of the inner join, whose ``left`` rows ascend, and -1 as the
    right row of a left row that has none. ``out_left`` may be empty."""
    cdef:
        Py_ssize_t i = first, at = 0, n = out_right.shape[0]
        int64_t row
        bint wants_left = out_left.shape[0] > 0
    if (
        first < 0
        or last > left.shape[0]
        or last > right.shape[0]
        or (wants_left and out_left.shape[0] < n)
    ):
        raise ValueError("arrays do not fit")
    with nogil:
        for row in range(lo, hi):
            if i < last and left[i] == row:
                while i < last and left[i] == row and at < n:
                    if wants_left:
                        out_left[at] = row
                    out_right[at] = right[i]
                    at += 1
                    i += 1
            elif at < n:
                if wants_left:
                    out_left[at] = row
                out_right[at] = -1
                at += 1
    if at != n or i != last:
        raise ValueError("the pairs are not those of these rows")
