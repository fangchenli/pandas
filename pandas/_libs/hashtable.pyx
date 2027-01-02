cimport cython
from cpython.ref cimport (
    Py_DECREF,
    Py_INCREF,
    PyObject,
)
from libc.stdint cimport UINT32_MAX
from libc.stdlib cimport (
    free,
    malloc,
)
from libc.string cimport memcpy

import numpy as np

cimport numpy as cnp
from numpy cimport ndarray

cnp.import_array()


from pandas._libs.dtypes cimport numeric_object_t
from pandas._libs.khash cimport (
    KHASH_TRACE_DOMAIN,
    are_equivalent_float32_t,
    are_equivalent_float64_t,
    are_equivalent_khcomplex64_t,
    are_equivalent_khcomplex128_t,
    kh_needed_n_buckets,
    kh_python_hash_equal,
    kh_python_hash_func,
    kh_strview,
    khash_set_alloc_fail_countdown,
    khiter_t,
)
from pandas._libs.missing cimport (
    checknull,
    is_matching_na,
)


def get_hashtable_trace_domain():
    return KHASH_TRACE_DOMAIN


def object_hash(obj):
    return kh_python_hash_func(obj)


def objects_are_equal(a, b):
    return kh_python_hash_equal(a, b)


def _set_khash_alloc_fail_countdown(int countdown) -> int:
    # for tests: fail the khash allocation in this module that takes this to 0
    return khash_set_alloc_fail_countdown(countdown)


SIZE_HINT_LIMIT = (1 << 20) + 7


cdef Py_ssize_t _INIT_VEC_CAP = 128

include "hashtable_class_helper.pxi"
include "hashtable_func_helper.pxi"


# map derived hash-map types onto basic hash-map types:
if np.dtype(np.intp) == np.dtype(np.int64):
    IntpHashTable = Int64HashTable
    unique_label_indices = _unique_label_indices_int64
elif np.dtype(np.intp) == np.dtype(np.int32):
    IntpHashTable = Int32HashTable
    unique_label_indices = _unique_label_indices_int32
else:
    raise ValueError(np.dtype(np.intp))


cdef class Factorizer:
    cdef readonly:
        Py_ssize_t count

    def __cinit__(self, size_hint: int, uses_mask: bool = False):
        self.count = 0

    def get_count(self) -> int:
        return self.count

    def factorize(self, values, na_sentinel=-1, na_value=None, mask=None) -> np.ndarray:
        raise NotImplementedError

    def hash_inner_join(self, values, mask=None):
        raise NotImplementedError


cdef class ObjectFactorizer(Factorizer):
    cdef public:
        PyObjectHashTable table
        ObjectVector uniques

    def __cinit__(self, size_hint: int, uses_mask: bool = False):
        self.table = PyObjectHashTable(size_hint)
        self.uniques = ObjectVector()

    def factorize(
        self, ndarray[object] values, na_sentinel=-1, na_value=None, mask=None
    ) -> np.ndarray:
        """

        Returns
        -------
        np.ndarray[np.intp]

        Examples
        --------
        Factorize values with nans replaced by na_sentinel

        >>> fac = ObjectFactorizer(3)
        >>> fac.factorize(np.array([1,2,np.nan], dtype='O'), na_sentinel=20)
        array([ 0,  1, 20])
        """
        cdef:
            ndarray[intp_t] labels

        if mask is not None:
            raise NotImplementedError("mask not supported for ObjectFactorizer.")

        if self.uniques.external_view_exists:
            uniques = ObjectVector()
            uniques.extend(self.uniques.to_array())
            self.uniques = uniques
        labels = self.table.get_labels(values, self.uniques,
                                       self.count, na_sentinel, na_value)
        self.count = len(self.uniques)
        return labels

# -----------------------------------------------------------------------------
# Integers that cover a small range
#
# Each integer of the range has a slot in an array: there is nothing to hash, and
# no other key to compare with. The callers try these functions first.
#
# The values are read again after their range was found, without the GIL. Another
# thread may have written to them in between, so each slot is checked: the
# functions then return None, as if the range was not small.

# Integers are looked up in an array if they cover a range of at most this many
# times the number of values. The array of factorize_range then takes up to 16
# bytes for each value, which a hash table for all distinct values takes as well,
# but one for few distinct values does not.
cdef enum:
    RANGE_LIMIT = 4
    RANGE_FIRST_BLOCK = 64


ctypedef fused range_int_t:
    int8_t
    int16_t
    int32_t
    int64_t
    uint8_t
    uint16_t
    uint32_t
    uint64_t


@cython.wraparound(False)
@cython.boundscheck(False)
cdef uint64_t find_range(
    const range_int_t[:] values, uint64_t limit, range_int_t *low
) noexcept nogil:
    """
    Number of integers from the smallest to the largest value, 0 if over limit.

    low is set to the smallest value. Returns after RANGE_FIRST_BLOCK values
    if they are scattered. The values must be contiguous.
    """
    cdef:
        Py_ssize_t i, start = 0, stop, block = RANGE_FIRST_BLOCK, n = len(values)
        const range_int_t *data
        range_int_t val, lo, hi
        uint64_t width = 0

    # The slots hold positions as uint32
    if n == 0 or n >= UINT32_MAX:
        return 0
    data = &values[0]
    lo = hi = data[0]
    while start < n:
        stop = min(start + block, n)
        for i in range(start, stop):
            val = data[i]
            lo = val if val < lo else lo
            hi = val if val > hi else hi
        width = <uint64_t>hi - <uint64_t>lo
        if width >= limit:
            return 0
        start = stop
        block = 4096
    low[0] = lo
    return width + 1


@cython.wraparound(False)
@cython.boundscheck(False)
def factorize_range(
    const range_int_t[:] values,
    object na_value=None,
    const uint8_t[:] mask=None,
    bint ignore_na=True,
):
    """
    Codes and uniques as of HashTable.factorize, None if the range is not small.
    """
    cdef:
        Py_ssize_t i, n = len(values), count = 0
        range_int_t val, low = 0, na_val = 0
        const range_int_t[:] head
        uint64_t size
        uint64_t slot, base
        bint use_mask = mask is not None and ignore_na
        bint use_na_value = na_value is not None and ignore_na and mask is None
        bint changed = False
        # position in the uniques + 1, 0 if not seen yet
        uint32_t[::1] table
        uint32_t position
        range_int_t[::1] uniques
        intp_t[::1] codes

    if values.strides[0] != sizeof(range_int_t):
        # One copy is faster than reading the values twice through their
        # stride. Scattered values show in the first few, which saves them
        # the copy (3-10% of their time in the hash table).
        head = np.ascontiguousarray(values[:RANGE_FIRST_BLOCK])
        if find_range(head, RANGE_LIMIT * <uint64_t>n, &low) == 0:
            return None
        try:
            values = np.ascontiguousarray(values)
        except MemoryError:
            # the hash table reads through the stride
            return None
    with nogil:
        size = find_range(values, RANGE_LIMIT * <uint64_t>n, &low)
    if size == 0:
        return None
    if use_na_value:
        na_val = na_value
    try:
        table = np.zeros(size, dtype=np.uint32)
        uniques = np.empty(min(<uint64_t>n, size), dtype=np.asarray(values).dtype)
        codes = np.empty(n, dtype=np.intp)
    except (MemoryError, ValueError):
        # The hash table needs less for few distinct values. NumPy raises
        # ValueError for an array too large for a 32-bit platform.
        return None
    base = <uint64_t>low

    with nogil:
        for i in range(n):
            # read once: another thread may write to the values
            val = values[i]
            if (use_mask and mask[i]) or (use_na_value and val == na_val):
                codes[i] = -1
                continue
            slot = <uint64_t>val - base
            if slot >= size:
                changed = True
                break
            position = table[slot]
            if position == 0:
                uniques[count] = val
                count += 1
                position = <uint32_t>count
                table[slot] = position
            codes[i] = <intp_t>position - 1

    if changed:
        return None
    return _shrink(uniques.base, count), codes.base


@cython.wraparound(False)
@cython.boundscheck(False)
def unique_range(const range_int_t[:] values, const uint8_t[:] mask=None):
    """
    Uniques as of HashTable.unique, None if the range is not small.
    """
    cdef:
        Py_ssize_t i, n = len(values), count = 0, na_pos = -1
        range_int_t val, low = 0
        const range_int_t[:] head
        uint64_t size
        uint64_t slot, base
        bint use_mask = mask is not None
        bint changed = False
        uint8_t[::1] seen
        range_int_t[::1] uniques

    if values.strides[0] != sizeof(range_int_t):
        # One copy is faster than reading the values twice through their
        # stride. Scattered values show in the first few, which saves them
        # the copy (3-10% of their time in the hash table).
        head = np.ascontiguousarray(values[:RANGE_FIRST_BLOCK])
        if find_range(head, RANGE_LIMIT * <uint64_t>n, &low) == 0:
            return None
        try:
            values = np.ascontiguousarray(values)
        except MemoryError:
            # the hash table reads through the stride
            return None
    with nogil:
        size = find_range(values, RANGE_LIMIT * <uint64_t>n, &low)
    if size == 0:
        return None
    try:
        seen = np.zeros(size, dtype=np.uint8)
        # one more for a missing value
        uniques = np.empty(
            min(<uint64_t>n, size + 1), dtype=np.asarray(values).dtype
        )
    except (MemoryError, ValueError):
        # The hash table needs less for few distinct values. NumPy raises
        # ValueError for an array too large for a 32-bit platform.
        return None
    base = <uint64_t>low

    with nogil:
        for i in range(n):
            # read once: another thread may write to the values
            val = values[i]
            if use_mask and mask[i]:
                if na_pos < 0:
                    na_pos = count
                    uniques[count] = val
                    count += 1
                continue
            slot = <uint64_t>val - base
            if slot >= size:
                changed = True
                break
            if not seen[slot]:
                seen[slot] = True
                uniques[count] = val
                count += 1

    if changed:
        return None
    result = _shrink(uniques.base, count)
    if not use_mask:
        return result
    result_mask = np.zeros(count, dtype=np.uint8)
    if na_pos >= 0:
        result_mask[na_pos] = 1
    return result, result_mask


cdef ndarray _shrink(ndarray arr, Py_ssize_t size):
    """
    Cut arr in place. Nothing else may refer to arr, and the caller must not
    use its memoryview of arr afterwards: the data can move.
    """
    if size < len(arr):
        arr.resize(size, refcheck=False)
    return arr
