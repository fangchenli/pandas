# cython: language_level=3, boundscheck=False, wraparound=False
"""
Swiss tables for the numeric dtypes, an experimental alternative to khash
(see the option ``compute.use_swisstable``).

The tables are in C, in swisstable/. This wraps them in a class with khash's
``HashTable`` methods, and in the functions ismember_*, value_count_* and
duplicated_*, for each dtype.
"""

from libc.math cimport isnan
from libc.stdint cimport (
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

cimport numpy as cnp
from numpy cimport (
    intp_t,
    ndarray,
)

cnp.import_array()


cdef extern from "swisstable/swisstable_core.h" nogil:
    size_t swiss_capacity_for(size_t n)
    size_t swiss_capacity_hint(size_t n)


include "swisstable_helper.pxi"
