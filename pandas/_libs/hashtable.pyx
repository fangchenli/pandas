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
    kh_estimated_n_buckets,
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


# Number of elements of the table that many values start with
cdef Py_ssize_t START_SIZE = 200_000


# Number of values from which on a table may start with START_SIZE elements, and
# the number of values that are looked at to decide, see get_start_size_hint
cdef Py_ssize_t MANY_VALUES = 2_000_000
cdef Py_ssize_t N_SAMPLE = 8192


def get_start_size_hint(ndarray values) -> int:
    """
    Number of elements to make room for before the values are looked at.

    There may be far fewer distinct values than values. A table for all of many
    values is then slow, as it does not fit in the CPU cache: if a sample from
    all over the values repeats itself, start with a table that does. It grows
    to the size that seems needed, see kh_estimated_n_buckets.
    """
    cdef Py_ssize_t n = len(values), step, n_repeated

    if n < MANY_VALUES or values.dtype == object:
        return n
    # Positions in no order, so that it does not matter if the values are sorted
    step = <Py_ssize_t>(0.6180339887 * n) | 1
    sample = values[(np.arange(N_SAMPLE, dtype=np.intp) * step) % n]
    n_repeated = N_SAMPLE - len(np.unique(sample))
    # Of N_SAMPLE values drawn from d distinct ones, about N_SAMPLE**2 / (2 * d)
    # repeat an earlier one: this many if d is about 260,000
    return START_SIZE if n_repeated >= N_SAMPLE // 64 else n


cdef Py_ssize_t _INIT_VEC_CAP = 128

# Number of distinct values from which on a table grows to an estimated size
cdef Py_ssize_t LARGE_SIZE = 100_000

# Integers are looked up in an array instead of a hash table if they cover a range
# of at most this many times the number of values, see hashtable_range_helper.pxi
cdef enum:
    RANGE_LIMIT = 4

include "hashtable_class_helper.pxi"
include "hashtable_range_helper.pxi"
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
