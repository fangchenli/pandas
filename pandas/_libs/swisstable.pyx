# cython: language_level=3, boundscheck=False, wraparound=False
"""
Swiss tables for the numeric dtypes, an experimental alternative to khash
(see the option ``compute.use_swisstable``).

The tables are in the headers in swisstable/, which need a C++ compiler for
xsimd. This wraps them in a class with the ``unique`` and ``factorize`` of
khash's ``HashTable``, in the functions ismember_*, match_*, value_count_* and
duplicated_*, and in a ``Swiss<Name>Locations`` class for the index engines,
for each dtype. The variants *_range are for integers that cover a small
range, and are used by the others.
"""

from libc.math cimport isnan
from libc.stdint cimport (
    SIZE_MAX,
    UINT32_MAX,
    int8_t,
    int16_t,
    int32_t,
    int64_t,
    uint8_t,
    uint16_t,
    uint32_t,
    uint64_t,
)

import numpy as np

from pandas._libs.hashtable cimport HashTable

cimport cython
cimport numpy as cnp
from numpy cimport (
    intp_t,
    ndarray,
)

cnp.import_array()


cdef extern from "swisstable/swisstable_core.h" nogil:
    size_t swiss_capacity_for(size_t n)
    size_t swiss_capacity_hint(size_t n)
    size_t swiss_start_capacity(size_t n)
    size_t swiss_sparse_capacity(size_t n, size_t lookups)
    void swiss_prefetch_values(const void *ptr)


cdef ndarray shrink(ndarray arr, Py_ssize_t count):
    """
    Cut a result array that was made for the largest possible result to the
    count elements that were written, without a copy.

    The caller made the array and holds the only reference besides its own
    memoryview, which it must not use afterwards (as the Vector classes of
    hashtable.pyx do).
    """
    if count < len(arr):
        arr.resize(count, refcheck=False)
    return arr


# Integers get an array instead of a hash table if they cover a range of at
# most this many times their number
cdef enum:
    RANGE_LIMIT = 4

# Keys ahead whose memory a loop asks for if the table is large, see
# swiss_prefetch in swisstable_generic.h. From 8 to 32 keys measure alike.
cdef enum:
    PREFETCH_AHEAD = 16

# Values ahead that such a loop asks for as well. The requests for the table
# crowd out the processor's own reading ahead in the values, and the loop then
# waits for them: duplicated on a large table was 30% to 60% slower without.
cdef enum:
    VALUES_AHEAD = 128


cdef class SwissMap:
    """
    Base class of the tables of all dtypes.
    """


include "swisstable_helper.pxi"
