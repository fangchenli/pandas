"""
Several columns of whole numbers held as one 64-bit word a row
(``lazy/backends/numpy/words.py``), and the first row of each distinct word.

The rows are parted by a hash of their word first, so that the table of a part stays
in the processor's cache: the radix partitioning of Shatdal, Kant & Naughton, "Cache
Conscious Algorithms for Relational Query Processing", VLDB 1994, and Boncz, Manegold &
Kersten, "Database Architecture Optimized for the New Bottleneck: Memory Access", VLDB
1999. One table for all rows misses the cache once for each.
"""

cimport cython
from cython cimport Py_ssize_t
from libc.stdint cimport (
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
    free,
    malloc,
)
from libc.string cimport memset

ctypedef fused number_t:
    int8_t
    int16_t
    int32_t
    int64_t
    uint8_t
    uint16_t
    uint32_t
    double

# (every whole number below it is a double)
cdef double MOST_WHOLE = 2.0 ** 53


@cython.boundscheck(False)
@cython.wraparound(False)
def ends(const number_t[::1] values, Py_ssize_t lo, Py_ssize_t hi):
    """The smallest and the largest of the rows ``lo`` to ``hi`` without NaN, the first
    above the second if there are none. None if a float is not a whole number."""
    cdef:
        Py_ssize_t i
        number_t value
        int64_t whole, least = INT64_MAX, most = INT64_MIN
        bint fits = True
    if not 0 <= lo <= hi <= values.shape[0]:
        raise ValueError("rows out of bounds")
    with nogil:
        for i in range(lo, hi):
            value = values[i]
            if number_t is double:
                if value != value:
                    continue
                if not -MOST_WHOLE < value < MOST_WHOLE:
                    fits = False
                    break
                whole = <int64_t>value
                if <double>whole != value:
                    fits = False
                    break
            else:
                whole = value
            if whole < least:
                least = whole
            if whole > most:
                most = whole
    return (least, most) if fits else None


@cython.boundscheck(False)
@cython.wraparound(False)
def append(
    const number_t[::1] values,
    uint64_t[::1] words,
    Py_ssize_t lo,
    Py_ssize_t hi,
    int bits,
    int64_t least,
    int64_t most,
    bint descending,
):
    """Move the ``words`` of the rows ``lo`` to ``hi`` up by ``bits`` and put the
    numbers from ``least`` to ``most`` below them, in the wanted order; NaN is last."""
    cdef:
        Py_ssize_t i
        number_t value
        uint64_t code, missing = <uint64_t>(most - least + 1)
    if not 0 <= lo <= hi <= min(values.shape[0], words.shape[0]) or bits > 63:
        raise ValueError("rows out of bounds")
    with nogil:
        for i in range(lo, hi):
            value = values[i]
            if number_t is double and value != value:
                code = missing
            elif descending:
                code = <uint64_t>(most - <int64_t>value)
            else:
                code = <uint64_t>(<int64_t>value - least)
            words[i] = (words[i] << bits) | code


cdef inline uint64_t _mix(uint64_t h) noexcept nogil:
    """splitmix64's finaliser."""
    h ^= h >> 30
    h *= 0xBF58476D1CE4E5B9ULL
    h ^= h >> 27
    h *= 0x94D049BB133111EBULL
    return h ^ (h >> 31)


@cython.boundscheck(False)
@cython.wraparound(False)
def count_parts(
    const uint64_t[::1] words,
    Py_ssize_t lo,
    Py_ssize_t hi,
    int part_bits,
    int64_t[::1] counts,
):
    """Add how many of the rows ``lo`` to ``hi`` fall in each of the
    ``2 ** part_bits`` parts to ``counts``."""
    cdef:
        Py_ssize_t i
        int shift = 64 - part_bits
    if not 0 <= lo <= hi <= words.shape[0] or not 0 < part_bits < 32:
        raise ValueError("rows out of bounds")
    if counts.shape[0] != <Py_ssize_t>1 << part_bits:
        raise ValueError("counts for other parts")
    with nogil:
        for i in range(lo, hi):
            counts[_mix(words[i]) >> shift] += 1


@cython.boundscheck(False)
@cython.wraparound(False)
def to_parts(
    const uint64_t[::1] words,
    Py_ssize_t lo,
    Py_ssize_t hi,
    int part_bits,
    int64_t[::1] places,
    uint64_t[::1] out_words,
    uint32_t[::1] out_rows,
):
    """Put the words of the rows ``lo`` to ``hi``, and the rows, at the ``places`` of
    their parts, each of which is moved on by as many. The places come from
    ``count_parts`` for these rows."""
    cdef:
        Py_ssize_t i
        int64_t at, n = out_words.shape[0]
        uint64_t word, part
        int shift = 64 - part_bits
    if not 0 <= lo <= hi <= words.shape[0] or not 0 < part_bits < 32:
        raise ValueError("rows out of bounds")
    if places.shape[0] != <Py_ssize_t>1 << part_bits or out_rows.shape[0] != n:
        raise ValueError("places for other parts")
    with nogil:
        for i in range(lo, hi):
            word = words[i]
            part = _mix(word) >> shift
            at = places[part]
            if at < n:
                out_words[at] = word
                out_rows[at] = <uint32_t>i
            places[part] = at + 1


@cython.boundscheck(False)
@cython.wraparound(False)
def mark_first(
    const uint64_t[::1] words,
    const uint32_t[::1] rows,
    const int64_t[::1] starts,
    Py_ssize_t lo,
    Py_ssize_t hi,
    uint8_t[::1] first,
):
    """Set ``first`` to 1 at the first of the ``rows`` of each distinct word in the
    parts ``lo`` to ``hi``, where part ``p`` lies from ``starts[p]`` to
    ``starts[p + 1]`` with its rows ascending. Words are below ``2 ** 63``."""
    cdef:
        Py_ssize_t p, i, most = 0, n = words.shape[0], n_first = first.shape[0]
        uint64_t size, mask, at, word
        uint64_t* slots
    if not 0 <= lo <= hi < starts.shape[0] or rows.shape[0] != n:
        raise ValueError("parts out of bounds")
    for p in range(lo, hi):
        if not 0 <= starts[p] <= starts[p + 1] <= n:
            raise ValueError("parts out of bounds")
        most = max(most, starts[p + 1] - starts[p])
    size = 2
    while size < <uint64_t>(2 * most):
        size *= 2
    slots = <uint64_t*>malloc(size * sizeof(uint64_t))
    if slots == NULL:
        raise MemoryError
    with nogil:
        for p in range(lo, hi):
            size = 2
            while size < <uint64_t>(2 * (starts[p + 1] - starts[p])):
                size *= 2
            mask = size - 1
            memset(slots, 0, size * sizeof(uint64_t))
            for i in range(starts[p], starts[p + 1]):
                # (0 is a free slot)
                word = words[i] + 1
                at = _mix(words[i]) & mask
                while slots[at] and slots[at] != word:
                    at = (at + 1) & mask
                if not slots[at]:
                    slots[at] = word
                    if rows[i] < n_first:
                        first[rows[i]] = 1
    free(slots)
