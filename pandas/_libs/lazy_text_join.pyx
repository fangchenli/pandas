"""
Hash tables of the keys of one side of a join.

``TextTable`` gives every distinct text of an Arrow string column a number,
the row of one of its occurrences, and finds the number of any other text,
or that it has none. A join on text is then a join on integers, which the
lazy engine's join kernels do (``lazy_join.pyx``, ``lazy_morsel.pyx``).

The table is open addressing with linear probing (Knuth TAOCP Vol. 3 6.4).
A slot is one 64-bit word: 32 bits of the text's hash and the row plus one, 0
when free. A text is compared, byte by byte, only to one whose 32 bits agree,
so the answer is exact. Threads insert disjoint rows into one table: a free
slot is taken with a compare-and-swap, and nothing is ever removed, so two
threads that insert the same text meet at the same slot. ``NumberTable`` does
the same for integers that are too far apart to pack several into one.

Rows are handled in blocks: first all their hashes, then all their slots, then
the texts these point at, each asked of memory ahead of its use. The table and
the texts are much larger than the caches, and the misses then overlap.
"""

cimport cython
from cython cimport Py_ssize_t
from libc.stdint cimport (
    int32_t,
    int64_t,
    uint8_t,
    uint32_t,
    uint64_t,
)
from libc.string cimport (
    memcmp,
    memcpy,
)

import numpy as np

cimport numpy as cnp

cnp.import_array()

cdef extern from *:
    """
    #if defined(_MSC_VER) && !defined(__clang__)
    #include <intrin.h>
    static inline uint64_t lazy_load_slot(const uint64_t *p) {
        return *(const volatile uint64_t *)p;
    }
    static inline uint64_t lazy_take_slot(uint64_t *p, uint64_t v) {
        return (uint64_t)_InterlockedCompareExchange64(
            (volatile __int64 *)p, (__int64)v, 0);
    }
    #define lazy_fetch(p) ((void)0)
    #else
    static inline uint64_t lazy_load_slot(const uint64_t *p) {
        return __atomic_load_n(p, __ATOMIC_RELAXED);
    }
    /* what the slot held: 0 when it was free and is now v */
    static inline uint64_t lazy_take_slot(uint64_t *p, uint64_t v) {
        uint64_t seen = 0;
        __atomic_compare_exchange_n(p, &seen, v, 0, __ATOMIC_RELAXED,
                                    __ATOMIC_RELAXED);
        return seen;
    }
    #define lazy_fetch(p) __builtin_prefetch(p)
    #endif
    """
    uint64_t lazy_load_slot(const uint64_t* p) noexcept nogil
    uint64_t lazy_take_slot(uint64_t* p, uint64_t v) noexcept nogil
    void lazy_fetch(const void* p) noexcept nogil

# Rows whose memory accesses overlap.
cdef enum:
    BLOCK = 64

# The word mixing of MurmurHash64A (Appleby).
cdef uint64_t M = <uint64_t>0xC6A4A7935BD1E995ULL
cdef uint64_t SEED = <uint64_t>0x8445D61A4E774912ULL


cdef inline uint64_t _word(const uint8_t* p) noexcept nogil:
    cdef uint64_t w
    memcpy(&w, p, 8)
    return w


cdef inline uint64_t _tail(const uint8_t* p, Py_ssize_t n) noexcept nogil:
    """The last ``n`` < 8 bytes as one word, by loads that may overlap."""
    cdef uint32_t a, b
    if n >= 4:
        memcpy(&a, p, 4)
        memcpy(&b, p + n - 4, 4)
        return (<uint64_t>a << 32) | b
    if n == 0:
        return 0
    return (<uint64_t>p[0] << 16) | (<uint64_t>p[n >> 1] << 8) | p[n - 1]


cdef inline uint64_t _mixed(uint64_t h, uint64_t w) noexcept nogil:
    w *= M
    w ^= w >> 47
    w *= M
    return (h ^ w) * M


cdef inline uint64_t _hash(const uint8_t* p, Py_ssize_t n) noexcept nogil:
    cdef:
        uint64_t h = SEED ^ (<uint64_t>n * M)
        Py_ssize_t i = 0
    while i + 8 <= n:
        h = _mixed(h, _word(p + i))
        i += 8
    if i < n:
        # (the last eight bytes, some of them again, when there are eight)
        h = _mixed(h, _word(p + n - 8) if n >= 8 else _tail(p, n))
    h ^= h >> 47
    h *= M
    h ^= h >> 47
    return h


cdef struct Texts:
    # an Arrow string column: its offsets, 32 or 64 bits wide, bytes and
    # validity bits (NULL when no row is missing)
    const uint8_t* offsets
    bint wide
    const uint8_t* data
    const uint8_t* valid
    Py_ssize_t valid_from


cdef inline int64_t _offset(const Texts* t, Py_ssize_t i) noexcept nogil:
    if t.wide:
        return (<const int64_t*>t.offsets)[i]
    return (<const int32_t*>t.offsets)[i]


cdef inline const uint8_t* _offset_at(const Texts* t, Py_ssize_t i) noexcept nogil:
    return t.offsets + i * (8 if t.wide else 4)


cdef inline bint _is_valid(const Texts* t, Py_ssize_t i) noexcept nogil:
    if t.valid == NULL:
        return True
    i += t.valid_from
    return (t.valid[i >> 3] >> (i & 7)) & 1


cdef class TextColumn:
    """An Arrow string array's buffers, as ``TextTable`` reads them:
    ``offsets`` (int32 or int64, one more than the rows), ``data`` and, if
    rows are missing, the ``valid`` bits, the first row's at ``valid_from``."""

    cdef:
        Texts texts
        object held
    cdef readonly Py_ssize_t n

    def __init__(self, offsets, data, valid=None, Py_ssize_t valid_from=0):
        cdef:
            const uint8_t[::1] off = offsets.view(np.uint8)
            const uint8_t[::1] raw = data
            const uint8_t[::1] bits
        if offsets.dtype not in (np.int32, np.int64) or len(offsets) < 1:
            raise ValueError("offsets must be int32 or int64, one per row and one")
        self.n = len(offsets) - 1
        if self.n and not 0 <= offsets[0] <= offsets[-1] <= len(data):
            raise ValueError("offsets outside the data")
        self.held = (offsets, data, valid)
        self.texts.offsets = &off[0]
        self.texts.wide = offsets.dtype == np.int64
        self.texts.data = &raw[0] if raw.shape[0] else NULL
        self.texts.valid = NULL
        self.texts.valid_from = valid_from
        if valid is not None:
            bits = valid
            if valid_from < 0 or (valid_from + self.n + 7) // 8 > bits.shape[0]:
                raise ValueError("fewer validity bits than rows")
            if self.n:
                self.texts.valid = &bits[0]


cdef class TextTable:
    """The numbers of the texts of ``column`` (see the module): rows are
    numbered by ``insert``, in any split over threads, before ``find``.
    A missing value among those gets the number ``own_null``, and one that is
    looked for ``found_null``."""

    cdef:
        TextColumn column
        uint64_t[::1] slots
        uint64_t n_slots
        int64_t own_null
        int64_t found_null

    def __init__(
        self,
        TextColumn column,
        uint64_t[::1] slots,
        int64_t own_null,
        int64_t found_null,
    ):
        # (free slots must remain: that ends the search for a new text)
        if slots.shape[0] <= column.n or slots.shape[0] >= 2**32:
            raise ValueError("the table needs more slots than rows, under 2**32")
        self.column = column
        self.slots = slots
        self.n_slots = slots.shape[0]
        self.own_null = own_null
        self.found_null = found_null

    def insert(self, Py_ssize_t lo, Py_ssize_t hi, int64_t[::1] out):
        """The numbers of the column's own rows ``lo:hi`` into
        ``out[lo:hi]``, their texts entered into the table."""
        if lo < 0 or hi > self.column.n or hi > out.shape[0]:
            raise ValueError("rows outside the column")
        if lo < hi:
            with nogil:
                self._run(&self.column.texts, lo, hi, &out[0], True)

    def find(
        self, TextColumn other, Py_ssize_t lo, Py_ssize_t hi, int64_t[::1] out
    ):
        """The numbers of rows ``lo:hi`` of another column into
        ``out[lo:hi]``, -1 for a text the table does not have."""
        if lo < 0 or hi > other.n or hi > out.shape[0]:
            raise ValueError("rows outside the column")
        if lo < hi:
            with nogil:
                self._run(&other.texts, lo, hi, &out[0], False)

    @cython.boundscheck(False)
    @cython.wraparound(False)
    @cython.initializedcheck(False)
    cdef void _run(
        self, const Texts* rows, Py_ssize_t lo, Py_ssize_t hi, int64_t* out, bint add
    ) noexcept nogil:
        cdef:
            const Texts* own = &self.column.texts
            uint64_t* slots = &self.slots[0]
            uint64_t n_slots = self.n_slots
            uint64_t h, slot, seen, tag
            uint64_t at[BLOCK]
            uint64_t tags[BLOCK]
            Py_ssize_t start, stop, i, k, size, row
            int64_t begin, other
            const uint8_t* text
        stop = lo
        while stop < hi:
            start = stop
            stop = min(start + BLOCK, hi)
            for i in range(start, stop):
                k = i - start
                begin = _offset(rows, i)
                h = _hash(rows.data + begin, _offset(rows, i + 1) - begin)
                at[k] = ((h >> 32) * n_slots) >> 32
                tags[k] = h << 32
                lazy_fetch(&slots[at[k]])
            for k in range(stop - start):
                seen = lazy_load_slot(&slots[at[k]])
                if seen and (seen ^ tags[k]) >> 32 == 0:
                    row = <Py_ssize_t><uint32_t>seen - 1
                    lazy_fetch(_offset_at(own, row))
            for k in range(stop - start):
                seen = lazy_load_slot(&slots[at[k]])
                if seen and (seen ^ tags[k]) >> 32 == 0:
                    row = <Py_ssize_t><uint32_t>seen - 1
                    lazy_fetch(own.data + _offset(own, row))
            for i in range(start, stop):
                if not _is_valid(rows, i):
                    out[i] = self.own_null if add else self.found_null
                    continue
                k = i - start
                begin = _offset(rows, i)
                size = _offset(rows, i + 1) - begin
                text = rows.data + begin
                slot = at[k]
                tag = tags[k]
                while True:
                    seen = lazy_load_slot(&slots[slot])
                    if seen == 0:
                        if not add:
                            out[i] = -1
                            break
                        seen = lazy_take_slot(&slots[slot], tag | <uint64_t>(i + 1))
                        if seen == 0:
                            out[i] = i
                            break
                    if (seen ^ tag) >> 32 == 0:
                        row = <Py_ssize_t><uint32_t>seen - 1
                        other = _offset(own, row)
                        if _offset(own, row + 1) - other == size and (
                            size == 0 or memcmp(own.data + other, text, size) == 0
                        ):
                            out[i] = row
                            break
                    slot += 1
                    if slot == n_slots:
                        slot = 0


cdef class NumberTable:
    """The numbers of the integers ``values``, as ``TextTable`` has those of
    texts."""

    cdef:
        const int64_t[::1] values
        uint64_t[::1] slots

    def __init__(self, const int64_t[::1] values, uint64_t[::1] slots):
        if slots.shape[0] <= values.shape[0] or slots.shape[0] >= 2**32:
            raise ValueError("the table needs more slots than rows, under 2**32")
        self.values = values
        self.slots = slots

    def insert(self, Py_ssize_t lo, Py_ssize_t hi, int64_t[::1] out):
        """The numbers of the table's own rows ``lo:hi`` into
        ``out[lo:hi]``, their values entered into the table."""
        self._checked_run(self.values, lo, hi, out, True)

    def find(
        self,
        const int64_t[::1] other,
        Py_ssize_t lo,
        Py_ssize_t hi,
        int64_t[::1] out,
    ):
        """The numbers of rows ``lo:hi`` of other values into ``out[lo:hi]``,
        -1 for one that the table does not have."""
        self._checked_run(other, lo, hi, out, False)

    cdef _checked_run(
        self,
        const int64_t[::1] rows,
        Py_ssize_t lo,
        Py_ssize_t hi,
        int64_t[::1] out,
        bint add,
    ):
        if lo < 0 or hi > rows.shape[0] or hi > out.shape[0]:
            raise ValueError("rows outside the column")
        if lo < hi:
            with nogil:
                self._run(&rows[0], lo, hi, &out[0], add)

    @cython.boundscheck(False)
    @cython.wraparound(False)
    @cython.initializedcheck(False)
    cdef void _run(
        self,
        const int64_t* rows,
        Py_ssize_t lo,
        Py_ssize_t hi,
        int64_t* out,
        bint add,
    ) noexcept nogil:
        cdef:
            const int64_t* own = &self.values[0] if self.values.shape[0] else NULL
            uint64_t* slots = &self.slots[0]
            uint64_t n_slots = self.slots.shape[0]
            uint64_t h, slot, seen, tag
            uint64_t at[BLOCK]
            uint64_t tags[BLOCK]
            Py_ssize_t start, stop, i, k, row
        stop = lo
        while stop < hi:
            start = stop
            stop = min(start + BLOCK, hi)
            for i in range(start, stop):
                k = i - start
                h = _mixed(SEED, <uint64_t>rows[i])
                h ^= h >> 47
                h *= M
                h ^= h >> 47
                at[k] = ((h >> 32) * n_slots) >> 32
                tags[k] = h << 32
                lazy_fetch(&slots[at[k]])
            for k in range(stop - start):
                seen = lazy_load_slot(&slots[at[k]])
                if seen and (seen ^ tags[k]) >> 32 == 0:
                    lazy_fetch(&own[<Py_ssize_t><uint32_t>seen - 1])
            for i in range(start, stop):
                k = i - start
                slot = at[k]
                tag = tags[k]
                while True:
                    seen = lazy_load_slot(&slots[slot])
                    if seen == 0:
                        if not add:
                            out[i] = -1
                            break
                        seen = lazy_take_slot(&slots[slot], tag | <uint64_t>(i + 1))
                        if seen == 0:
                            out[i] = i
                            break
                    if (seen ^ tag) >> 32 == 0:
                        row = <Py_ssize_t><uint32_t>seen - 1
                        if own[row] == rows[i]:
                            out[i] = row
                            break
                    slot += 1
                    if slot == n_slots:
                        slot = 0
