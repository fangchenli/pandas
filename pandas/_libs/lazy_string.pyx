"""
Literal-chain substring search over Arrow string buffers.

Used by the lazy engine's ``str.contains`` for regexes that are plain
literals joined by ``.*`` (TPC-H q13's ``special.*requests``, q16's
``Customer.*Complaints``) or a single literal with the regex flag left on.
RE2 scans every row with the full automaton; finding the literals in order
with ``memchr`` + ``memcmp`` is several times faster and runs without the
GIL, so the caller splits the rows across threads.

Leftmost-greedy matching is exact for an ordered chain of literals: if any
placement exists, placing each literal at its first occurrence after the
previous one also succeeds. ``.`` does not match a newline, so a row whose
match spans one is reported as undecided (2) for the caller to recheck with
the real regex.
"""

cimport cython
from cython cimport Py_ssize_t
from libc.stdint cimport (
    int64_t,
    uint8_t,
)
from libc.string cimport (
    memchr,
    memcmp,
)

import numpy as np

cimport numpy as cnp

cnp.import_array()


cdef inline const uint8_t* _find(
    const uint8_t* h, Py_ssize_t n, const uint8_t* needle, Py_ssize_t m
) noexcept nogil:
    cdef const uint8_t* p
    cdef const uint8_t* end
    if m == 0:
        return h
    if n < m:
        return NULL
    end = h + n - m + 1
    while h < end:
        p = <const uint8_t*>memchr(h, needle[0], end - h)
        if p == NULL:
            return NULL
        if memcmp(p, needle, m) == 0:
            return p
        h = p + 1
    return NULL


@cython.boundscheck(False)
@cython.wraparound(False)
def literal_chain_match(
    const int64_t[::1] offsets,
    const uint8_t[::1] data,
    list literals,
    Py_ssize_t start,
    Py_ssize_t stop,
    uint8_t[::1] out,
    bint dotted,
) -> None:
    """Write, for rows ``start:stop``, 1 where the literals occur in order,
    0 where they do not, and 2 (``dotted`` chains only) where the only
    match found spans a newline."""
    cdef:
        Py_ssize_t k = len(literals), i, j, row_len
        const uint8_t* base = &data[0] if data.shape[0] else NULL
        const uint8_t* row
        const uint8_t* pos
        const uint8_t* hit
        const uint8_t* first
        const uint8_t* row_end
        uint8_t status
        cnp.ndarray[object] lits = np.empty(k, dtype=object)
        int64_t[::1] lens = np.empty(k, dtype=np.int64)
        const uint8_t** ptrs
        bytes b
    if k == 0 or k > 16:
        raise ValueError("1 to 16 literals")
    cdef const uint8_t* ptr_buf[16]
    ptrs = ptr_buf
    for j in range(k):
        b = literals[j]
        lits[j] = b
        lens[j] = len(b)
        ptrs[j] = <const uint8_t*><char*>b
    with nogil:
        for i in range(start, stop):
            row = base + offsets[i]
            row_len = offsets[i + 1] - offsets[i]
            row_end = row + row_len
            pos = row
            status = 1
            first = NULL
            for j in range(k):
                hit = _find(pos, row_end - pos, ptrs[j], lens[j])
                if hit == NULL:
                    status = 0
                    break
                if j == 0:
                    first = hit
                pos = hit + lens[j]
            if status == 1 and dotted and memchr(first, 10, pos - first) != NULL:
                status = 2
            out[i] = status
