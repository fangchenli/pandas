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
    uint64_t,
)
from libc.string cimport (
    memchr,
    memcmp,
    memcpy,
    memset,
)

import numpy as np

cimport numpy as cnp

cnp.import_array()

cdef extern from "pandas/lazy_strfind.h":
    int pandas_lazy_strfind_simd() noexcept nogil
    void pandas_lazy_literal_chain_match(
        const int64_t* offsets, const uint8_t* data,
        const uint8_t** literals, const int64_t* lengths, size_t k,
        size_t start, size_t stop, uint8_t* out, int dotted,
    ) noexcept nogil

# Whether ``literal_chain_match`` searches the rows' bytes as one run with
# the vector kernel (pandas/_libs/simd/lazy_strfind.cpp) or row by row.
cdef bint _simd = pandas_lazy_strfind_simd() != 0


def simd_available():
    """Does this build have the vector literal search?"""
    return pandas_lazy_strfind_simd() != 0


def use_simd(enable=None):
    """Is the vector literal search in use? With an argument, switch it
    (on only where available) and return the previous setting."""
    global _simd
    cdef bint before = _simd
    if enable is not None:
        _simd = bool(enable) and pandas_lazy_strfind_simd() != 0
    return before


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
        bint plain = not _simd
    if k == 0 or k > 16:
        raise ValueError("1 to 16 literals")
    cdef const uint8_t* ptr_buf[16]
    ptrs = ptr_buf
    for j in range(k):
        b = literals[j]
        lits[j] = b
        lens[j] = len(b)
        ptrs[j] = <const uint8_t*><char*>b
        if lens[j] == 0:
            plain = True
    if stop <= start:
        return
    if start < 0 or stop > out.shape[0] or stop >= offsets.shape[0]:
        raise ValueError("rows do not fit the column")
    if not plain:
        # offsets of a string column are in order and inside ``data``
        with nogil:
            pandas_lazy_literal_chain_match(
                &offsets[0], base, ptrs, &lens[0], k, start, stop, &out[0],
                dotted,
            )
        return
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


@cython.boundscheck(False)
@cython.wraparound(False)
def literals_equal_masked(
    const int64_t[::1] offsets,
    const uint8_t[::1] data,
    list literals,
    Py_ssize_t start,
    Py_ssize_t stop,
    uint8_t[::1] mask,
    bint dense,
) -> None:
    """For rows ``start:stop`` where ``mask`` is set, keep it set only if
    the string equals one of ``literals`` (bytes); the result lands in the
    NumPy mask directly.

    A row is tested by its length and its first eight bytes as one word,
    so most rows are decided without a call or a data-dependent branch
    (literals longer than eight bytes compare the rest on a prefix hit).
    ``dense=False`` skips rows already unset without reading them: a string
    test late in a filter costs in proportion to the rows still kept.
    ``dense=True`` tests every row and ANDs, with no branch on the mask,
    which is faster while most rows are still kept.
    """
    cdef:
        Py_ssize_t k = len(literals), i, j
        const uint8_t* base = &data[0] if data.shape[0] else NULL
        int64_t row_len, o
        int64_t limit = <int64_t>data.shape[0] - 8
        uint8_t hit
        uint64_t w
        bint all_short = True
        int64_t lens[16]
        uint64_t words[16]
        uint64_t wmasks[16]
        const uint8_t* ptrs[16]
        uint8_t pad[8]
        Py_ssize_t m
        bytes b
        list keep = []
    if k == 0 or k > 16:
        raise ValueError("1 to 16 literals")
    for j in range(k):
        b = literals[j]
        keep.append(b)
        lens[j] = len(b)
        ptrs[j] = <const uint8_t*><char*>b
        m = min(lens[j], 8)
        if lens[j] > 8:
            all_short = False
        memset(pad, 0, 8)
        memcpy(pad, ptrs[j], m)
        memcpy(&words[j], pad, 8)
        memset(pad, 0, 8)
        memset(pad, 0xFF, m)
        memcpy(&wmasks[j], pad, 8)
    with nogil:
        for i in range(start, stop):
            if not dense and not mask[i]:
                continue
            o = offsets[i]
            row_len = offsets[i + 1] - o
            hit = 0
            if o > limit:
                # fewer than eight bytes left in the buffer: compare plainly
                for j in range(k):
                    if row_len == lens[j] and (
                        row_len == 0
                        or memcmp(base + o, ptrs[j], <size_t>row_len) == 0
                    ):
                        hit = 1
                        break
            else:
                memcpy(&w, base + o, 8)
                if all_short:
                    for j in range(k):
                        hit |= (row_len == lens[j]) & ((w & wmasks[j]) == words[j])
                else:
                    for j in range(k):
                        if (row_len == lens[j]) & ((w & wmasks[j]) == words[j]):
                            if lens[j] <= 8 or memcmp(
                                base + o + 8, ptrs[j] + 8, <size_t>(lens[j] - 8)
                            ) == 0:
                                hit = 1
                                break
            mask[i] &= hit


@cython.boundscheck(False)
@cython.wraparound(False)
def lookup_u8(
    const uint8_t[::1] codes,
    Py_ssize_t start,
    Py_ssize_t stop,
    const uint8_t[::1] table,
    uint8_t[::1] out,
):
    """``out[i] = table[codes[i]]`` for rows ``start:stop``; ``table`` has
    256 entries. A test on a dictionary-coded string column: one byte read
    per row in place of a string compare."""
    cdef Py_ssize_t i
    if table.shape[0] < 256:
        raise ValueError("table must have 256 entries")
    with nogil:
        for i in range(start, stop):
            out[i] = table[codes[i]]


cdef inline int64_t _continuation_bytes(const uint8_t* p, Py_ssize_t n) noexcept nogil:
    """The UTF-8 continuation bytes (``10xxxxxx``) among ``p[0:n]``, eight
    bytes a step: a byte is one when its top bit is set and the next is
    not. The hits add up per byte lane and the lanes are summed by a
    multiply every 31 steps, before a lane can pass 255."""
    cdef:
        Py_ssize_t j = 0, steps = 0
        uint64_t w, lanes = 0
        int64_t count = 0
    while j + 8 <= n:
        memcpy(&w, p + j, 8)
        lanes += (w & ~(w << 1) & <uint64_t>0x8080808080808080ULL) >> 7
        j += 8
        steps += 1
        if steps == 31:
            count += <int64_t>((lanes * <uint64_t>0x0101010101010101ULL) >> 56)
            lanes = 0
            steps = 0
    count += <int64_t>((lanes * <uint64_t>0x0101010101010101ULL) >> 56)
    while j < n:
        count += (p[j] & 0xC0) == 0x80
        j += 1
    return count


@cython.boundscheck(False)
@cython.wraparound(False)
def utf8_char_lengths(
    const int64_t[::1] offsets,
    const uint8_t[::1] data,
    Py_ssize_t start,
    Py_ssize_t stop,
    int64_t[::1] out,
) -> None:
    """Write the length in characters (code points) of rows
    ``start:stop`` of a valid UTF-8 string column: its bytes less its
    continuation bytes. Without the GIL, so callers split the rows across
    threads."""
    cdef:
        Py_ssize_t i
        const uint8_t* base = &data[0] if data.shape[0] else NULL
        int64_t lo, hi
    if stop <= start:
        return
    if start < 0 or stop > out.shape[0] or stop >= offsets.shape[0]:
        raise ValueError("rows do not fit the column")
    with nogil:
        for i in range(start, stop):
            lo = offsets[i]
            hi = offsets[i + 1]
            out[i] = (hi - lo) - _continuation_bytes(base + lo, hi - lo)
