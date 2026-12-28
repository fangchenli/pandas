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
from cpython.mem cimport (
    PyMem_RawFree,
    PyMem_RawMalloc,
)
from libc.stdint cimport (
    int8_t,
    int16_t,
    int32_t,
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

import sys

import numpy as np

cimport numpy as cnp

cnp.import_array()

ctypedef fused offset_t:
    int32_t
    int64_t

cdef extern from "pandas/lazy_select.h":
    int pandas_lazy_select_limit(int most) noexcept nogil
    int pandas_lazy_utf8_char_lengths(
        const int64_t* offsets, const uint8_t* data, size_t size,
        size_t start, size_t stop, int64_t* out,
    ) noexcept nogil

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


cdef bint _LITTLE_ENDIAN = sys.byteorder == "little"

cdef enum:
    # Slots of the hash table of ``codes_of_texts``, four or more for each text
    CODE_SLOTS = 1024


cdef inline uint64_t _first_word(
    const uint8_t* data, int64_t start, int64_t length, int64_t size
) noexcept nogil:
    """The first eight bytes of a text, zeros after its end."""
    cdef uint64_t word = 0
    if length >= 8:
        memcpy(&word, data + start, 8)
    elif length > 0:
        if start + 8 <= size and _LITTLE_ENDIAN:
            # (reads into the next text)
            memcpy(&word, data + start, 8)
            word <<= 64 - 8 * length
        else:
            memcpy(&word, data + start, length)
            if _LITTLE_ENDIAN:
                word <<= 64 - 8 * length
    return word


cdef inline int64_t _code_slot(uint64_t word, int64_t length) noexcept nogil:
    cdef uint64_t h = (word ^ <uint64_t>length) * <uint64_t>0x9E3779B97F4A7C15ULL
    h ^= h >> 32
    return <int64_t>((h * <uint64_t>0xD6E8FEB86659FD93ULL) >> 54)


@cython.boundscheck(False)
@cython.wraparound(False)
def codes_of_texts(
    const offset_t[::1] offsets,
    const uint8_t[::1] data,
    const uint8_t[::1] valid,
    Py_ssize_t first,
    Py_ssize_t start,
    Py_ssize_t stop,
    const int64_t[::1] known_offsets,
    const uint8_t[::1] known_data,
    uint8_t[::1] out,
) -> int:
    """The number of each text among up to 255 known ones, into ``out[start:stop]``.

    Row ``i`` is row ``first + i`` of an Arrow column (``offsets``, ``data``, and the
    bits of ``valid``, none for a column without missing values). A missing text gets
    255, and so does one that is not known. Returns how many are not known.
    """
    cdef:
        Py_ssize_t i, row, n_known = known_offsets.shape[0] - 1
        int64_t slot, begin, length, size = data.shape[0], code
        int64_t known_size = known_data.shape[0]
        uint64_t word
        uint64_t words[255]
        int64_t lengths[255]
        int16_t slots[CODE_SLOTS]
        const uint8_t* texts = &data[0] if size else NULL
        const uint8_t* known = &known_data[0] if known_size else NULL
        bint has_missing = valid.shape[0] > 0
        Py_ssize_t unknown = 0
    if n_known > 255:
        raise ValueError("more than 255 texts")
    if (
        start < 0
        or stop > out.shape[0]
        or first < 0
        or first + stop > offsets.shape[0] - 1
        or (has_missing and first + stop > 8 * valid.shape[0])
    ):
        raise ValueError("rows outside the column")
    with nogil:
        memset(slots, 255, sizeof(slots))
        for i in range(n_known):
            begin = known_offsets[i]
            length = known_offsets[i + 1] - begin
            words[i] = _first_word(known, begin, length, known_size)
            lengths[i] = length
            slot = _code_slot(words[i], length)
            while slots[slot] >= 0:
                slot = (slot + 1) & (CODE_SLOTS - 1)
            slots[slot] = <int16_t>i
        for i in range(start, stop):
            row = first + i
            if has_missing and not (valid[row >> 3] >> (row & 7)) & 1:
                out[i] = 255
                continue
            begin = offsets[row]
            length = offsets[row + 1] - begin
            word = _first_word(texts, begin, length, size)
            slot = _code_slot(word, length)
            while True:
                code = slots[slot]
                if code < 0:
                    unknown += 1
                    out[i] = 255
                    break
                if (
                    words[code] == word
                    and lengths[code] == length
                    and (
                        length <= 8
                        or memcmp(
                            texts + begin + 8,
                            known + known_offsets[code] + 8,
                            length - 8,
                        ) == 0
                    )
                ):
                    out[i] = <uint8_t>code
                    break
                slot = (slot + 1) & (CODE_SLOTS - 1)
    return unknown


def _limit_simd(most):
    # this module links its own copy of the kernels' run-time choice
    # (lazy_fused_agg.simd_level sets it)
    pandas_lazy_select_limit(most)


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
    cdef const uint8_t* base = &data[0] if data.shape[0] else NULL
    if stop <= start:
        return
    if start < 0 or stop > out.shape[0] or stop >= offsets.shape[0]:
        raise ValueError("rows do not fit the column")
    if not 0 <= offsets[start] <= offsets[stop] <= data.shape[0]:
        raise ValueError("rows do not fit the column")
    cdef int ok
    with nogil:
        ok = pandas_lazy_utf8_char_lengths(
            &offsets[0], base, data.shape[0], start, stop, &out[0]
        )
    if not ok:
        raise ValueError("offsets step down")


# ---------------------------------------------------------------------------
# A small backtracking matcher for the head of an anchored regex
# (``regex_tail.compile_head``): literal bytes, byte-class tests on one code
# point, any code point but a newline, prefer-first splits, jumps and group
# marks. Each row is matched at its start only. A row holding a newline,
# or one that takes more than ``budget`` steps, is left undecided for the
# caller to answer with the regex engine.

cdef enum:
    OP_MATCH = 0
    OP_CHAR = 1
    OP_SET = 2
    OP_ANY = 3
    OP_SPLIT = 4
    OP_JMP = 5
    OP_SAVE = 6
    OP_SETREP = 7


cdef inline Py_ssize_t _utf8_width(uint8_t b) noexcept nogil:
    if b < 0x80:
        return 1
    if b < 0xE0:
        return 2
    if b < 0xF0:
        return 3
    return 4


cdef int _run_program(
    const uint8_t* s,
    Py_ssize_t n,
    const int32_t* prog,
    const uint8_t* sets,
    int64_t* caps,
    Py_ssize_t n_caps,
    int64_t* stack,
    Py_ssize_t stack_cap,
    int64_t budget,
) noexcept nogil:
    """1 when the program matches ``s`` from its start (``caps`` holds the
    group marks), 0 when it does not, 2 when undecided (budget or stack
    spent). Stack entries are four numbers: (0, pc, position) to resume
    at; (1, slot, old value) to restore a group mark; (2, pc, position,
    lowest position) to give back one character of a greedy run of a
    class (``OP_SETREP``) and resume."""
    cdef:
        Py_ssize_t pc = 0, sp = 0, top = 0, k, e, lowest
        int32_t op
        int64_t steps = 0, kind
        const uint8_t* table
    for k in range(n_caps):
        caps[k] = -1
    while True:
        steps += 1
        if steps > budget:
            return 2
        op = prog[3 * pc]
        if op == OP_MATCH:
            return 1
        elif op == OP_CHAR:
            if sp < n and s[sp] == prog[3 * pc + 1]:
                sp += 1
                pc += 1
                continue
        elif op == OP_SET:
            if sp < n and sets[256 * prog[3 * pc + 1] + s[sp]]:
                sp += _utf8_width(s[sp])
                pc += 1
                continue
        elif op == OP_ANY:
            if sp < n and s[sp] != 10:
                sp += _utf8_width(s[sp])
                pc += 1
                continue
        elif op == OP_SETREP:
            # the longest run of the class, then shorter ones on failure
            table = sets + 256 * prog[3 * pc + 1]
            lowest = sp
            e = sp
            while e < n and table[s[e]]:
                e += _utf8_width(s[e])
            if e > n:
                e = n
            steps += (e - sp) >> 4
            if e > lowest:
                if top + 4 > stack_cap:
                    return 2
                stack[top] = 2
                stack[top + 1] = pc + 1
                stack[top + 2] = e
                stack[top + 3] = lowest
                top += 4
            sp = e
            pc += 1
            continue
        elif op == OP_SPLIT:
            if top + 4 > stack_cap:
                return 2
            stack[top] = 0
            stack[top + 1] = prog[3 * pc + 2]
            stack[top + 2] = sp
            top += 4
            pc = prog[3 * pc + 1]
            continue
        elif op == OP_JMP:
            pc = prog[3 * pc + 1]
            continue
        elif op == OP_SAVE:
            if top + 4 > stack_cap:
                return 2
            k = prog[3 * pc + 1]
            stack[top] = 1
            stack[top + 1] = k
            stack[top + 2] = caps[k]
            top += 4
            caps[k] = sp
            pc += 1
            continue
        # failed here: back to the newest choice, undoing group marks
        while True:
            if top == 0:
                return 0
            kind = stack[top - 4]
            if kind == 1:
                caps[stack[top - 3]] = stack[top - 2]
                top -= 4
            elif kind == 0:
                pc = stack[top - 3]
                sp = stack[top - 2]
                top -= 4
                break
            else:
                # give back the run's last character (skip its
                # continuation bytes back to where it starts)
                e = stack[top - 2] - 1
                while e > stack[top - 1] and (s[e] & 0xC0) == 0x80:
                    e -= 1
                pc = stack[top - 3]
                sp = e
                if e > stack[top - 1]:
                    stack[top - 2] = e
                else:
                    top -= 4
                break


@cython.boundscheck(False)
@cython.wraparound(False)
def head_program_match(
    const int64_t[::1] offsets,
    const uint8_t[::1] data,
    Py_ssize_t start,
    Py_ssize_t stop,
    const int32_t[::1] prog,
    const uint8_t[::1] sets,
    int64_t[:, ::1] caps,
    int8_t[::1] state,
    int64_t budget,
) -> None:
    """For rows ``start:stop`` of a UTF-8 string column, run ``prog`` from
    each row's start: ``state`` 1 (``caps`` holds the row's group marks,
    as offsets into the row), 0 (no match) or 2 (undecided: a newline in
    the row, or the budget spent). Without the GIL."""
    cdef:
        Py_ssize_t i, n_caps = caps.shape[1], stack_cap = 4096
        const uint8_t* base = &data[0] if data.shape[0] else NULL
        const uint8_t* row
        int64_t lo, hi
        int64_t* stack
        int64_t* marks
        int found
    if stop <= start:
        return
    if (
        start < 0
        or stop > state.shape[0]
        or stop > caps.shape[0]
        or stop >= offsets.shape[0]
        or prog.shape[0] % 3
    ):
        raise ValueError("rows do not fit the column")
    stack = <int64_t*>PyMem_RawMalloc(stack_cap * sizeof(int64_t))
    marks = <int64_t*>PyMem_RawMalloc((n_caps + 1) * sizeof(int64_t))
    if stack == NULL or marks == NULL:
        PyMem_RawFree(stack)
        PyMem_RawFree(marks)
        raise MemoryError()
    try:
        with nogil:
            for i in range(start, stop):
                lo = offsets[i]
                hi = offsets[i + 1]
                row = base + lo
                if hi > lo and memchr(row, 10, hi - lo) != NULL:
                    state[i] = 2
                    continue
                found = _run_program(
                    row, hi - lo, &prog[0], &sets[0] if sets.shape[0] else NULL,
                    marks, n_caps, stack, stack_cap, budget,
                )
                state[i] = found
                if found == 1:
                    memcpy(&caps[i, 0], marks, n_caps * sizeof(int64_t))
    finally:
        PyMem_RawFree(stack)
        PyMem_RawFree(marks)


@cython.boundscheck(False)
@cython.wraparound(False)
def head_program_fill(
    const int64_t[::1] offsets,
    const uint8_t[::1] data,
    Py_ssize_t start,
    Py_ssize_t stop,
    const int8_t[::1] state,
    const int64_t[:, ::1] caps,
    const int32_t[::1] pieces,
    const uint8_t[::1] literals,
    const int64_t[::1] literal_offsets,
    const int64_t[::1] out_offsets,
    uint8_t[::1] out,
) -> None:
    """Write rows ``start:stop`` of the replaced column: a matched row
    (``state`` 1) as ``pieces`` (a group number from 1, or ``-1 - k`` for
    literal ``k``) filled from its group marks, an undecided one (2) not
    at all, any other row as it is.
    ``out_offsets`` are the result's offsets. Without the GIL."""
    cdef:
        Py_ssize_t i, p, g, k
        const uint8_t* base = &data[0] if data.shape[0] else NULL
        uint8_t* dst
        int64_t lo, a, b
        Py_ssize_t n_pieces = pieces.shape[0]
    if stop <= start:
        return
    if (
        start < 0
        or stop >= offsets.shape[0]
        or stop >= out_offsets.shape[0]
        or stop > state.shape[0]
        or out_offsets[stop] > out.shape[0]
    ):
        raise ValueError("rows do not fit the column")
    with nogil:
        for i in range(start, stop):
            lo = offsets[i]
            dst = &out[0] + out_offsets[i] if out.shape[0] else NULL
            if state[i] == 2:
                continue  # undecided: the caller writes it
            if state[i] != 1:
                if offsets[i + 1] > lo:
                    memcpy(dst, base + lo, offsets[i + 1] - lo)
                continue
            for p in range(n_pieces):
                g = pieces[p]
                if g >= 0:
                    a = caps[i, 2 * g - 2]
                    b = caps[i, 2 * g - 1]
                    if a >= 0 and b > a:
                        memcpy(dst, base + lo + a, b - a)
                        dst += b - a
                else:
                    k = -1 - g
                    a = literal_offsets[k]
                    b = literal_offsets[k + 1]
                    if b > a:
                        memcpy(dst, &literals[0] + a, b - a)
                        dst += b - a


cdef inline int _bytes_cmp(
    const uint8_t* a, int64_t na, const uint8_t* b, int64_t nb
) noexcept nogil:
    cdef int64_t m = na if na < nb else nb
    cdef int c = memcmp(a, b, m) if m > 0 else 0
    if c != 0:
        return c
    return (na > nb) - (na < nb)


@cython.boundscheck(False)
@cython.wraparound(False)
def grouped_text_extreme(
    const int64_t[::1] offsets,
    const uint8_t[::1] data,
    const uint8_t[::1] valid,
    const int64_t[::1] codes,
    Py_ssize_t start,
    Py_ssize_t stop,
    int64_t row_base,
    int64_t[::1] best,
    uint64_t[::1] best_ptr,
    int64_t[::1] best_len,
    bint want_max,
) -> None:
    """Fold rows ``start:stop`` of one chunk of a UTF-8 string column into
    each group's smallest (``want_max``: largest) value by byte order, the
    first such row on a tie. A row's group is ``codes[i]``; one out of
    ``0..len(best)-1`` is dropped. ``best`` holds row numbers from
    ``row_base`` (-1: none yet), ``best_ptr`` / ``best_len`` their bytes.
    ``valid`` is one byte a row, or empty when every row is valid. Without
    the GIL."""
    cdef:
        Py_ssize_t i
        int64_t g, n_groups = best.shape[0], lo, hi, c
        const uint8_t* base = &data[0] if data.shape[0] else NULL
        bint check = valid.shape[0] != 0
    if stop <= start:
        return
    if (
        start < 0
        or offsets.shape[0] < stop + 1
        or codes.shape[0] < stop
        or (check and valid.shape[0] < stop)
    ):
        raise ValueError("rows do not fit the column")
    if best_ptr.shape[0] != n_groups or best_len.shape[0] != n_groups:
        raise ValueError("group arrays differ in length")
    with nogil:
        for i in range(start, stop):
            g = codes[i]
            if g < 0 or g >= n_groups:
                continue
            if check and not valid[i]:
                continue
            lo = offsets[i]
            hi = offsets[i + 1]
            if best[g] >= 0:
                c = _bytes_cmp(
                    base + lo, hi - lo,
                    <const uint8_t*>best_ptr[g], best_len[g],
                )
                if (c <= 0) if want_max else (c >= 0):
                    continue
            best[g] = row_base + i
            best_ptr[g] = <uint64_t>(base + lo)
            best_len[g] = hi - lo


@cython.boundscheck(False)
@cython.wraparound(False)
def merge_text_extremes(
    int64_t[:, ::1] best,
    const uint64_t[:, ::1] best_ptr,
    const int64_t[:, ::1] best_len,
    bint want_max,
) -> None:
    """Merge the per-part results of ``grouped_text_extreme`` into
    ``best[0]``: the smallest (largest) value of each group over the
    parts, the lowest row number on a tie. Without the GIL."""
    cdef:
        Py_ssize_t p, g, n_parts = best.shape[0], n_groups = best.shape[1]
        int64_t c
        const uint8_t* keep_ptr
        int64_t keep_len, keep_row
    with nogil:
        for g in range(n_groups):
            keep_row = best[0, g]
            keep_ptr = <const uint8_t*>best_ptr[0, g]
            keep_len = best_len[0, g]
            for p in range(1, n_parts):
                if best[p, g] < 0:
                    continue
                if keep_row >= 0:
                    c = _bytes_cmp(
                        <const uint8_t*>best_ptr[p, g], best_len[p, g],
                        keep_ptr, keep_len,
                    )
                    if want_max:
                        c = -c
                    if c > 0 or (c == 0 and best[p, g] > keep_row):
                        continue
                keep_row = best[p, g]
                keep_ptr = <const uint8_t*>best_ptr[p, g]
                keep_len = best_len[p, g]
            best[0, g] = keep_row


cdef inline int _rows_cmp(
    const int64_t* offsets, const uint8_t* base, int64_t a, int64_t b
) noexcept nogil:
    """The texts of two rows by byte order; a row below 0 is an empty text."""
    cdef:
        int64_t a_lo = 0, a_len = 0, b_lo = 0, b_len = 0
    if a >= 0:
        a_lo = offsets[a]
        a_len = offsets[a + 1] - a_lo
    if b >= 0:
        b_lo = offsets[b]
        b_len = offsets[b + 1] - b_lo
    return _bytes_cmp(base + a_lo, a_len, base + b_lo, b_len)


@cython.boundscheck(False)
@cython.wraparound(False)
cdef int _check_rows(const int64_t[::1] offsets, const int64_t[::1] rows) except -1:
    cdef:
        Py_ssize_t i, n = offsets.shape[0] - 1
        bint fits = True
    with nogil:
        for i in range(rows.shape[0]):
            if rows[i] >= n:
                fits = False
                break
    if not fits:
        raise ValueError("rows do not fit the column")
    return 0


@cython.boundscheck(False)
@cython.wraparound(False)
def first_texts(
    const int64_t[::1] offsets,
    const uint8_t[::1] data,
    const int64_t[::1] rows,
    Py_ssize_t k,
):
    """Positions in ``rows`` of ``k`` of them (or of all) whose texts come
    first by byte order, in no order. The texts of a UTF-8 column without
    missing values are read where they lie; a row below 0 is an empty text.
    One pass with a heap whose root comes last of those kept. Without the GIL."""
    cdef:
        Py_ssize_t i, j, child, parent, size = 0, n = rows.shape[0]
        int64_t tmp
        const int64_t* off
        const uint8_t* base = &data[0] if data.shape[0] else NULL
        cnp.ndarray[int64_t, ndim=1] out_arr
        int64_t[::1] out
    if k < 0:
        raise ValueError("k is negative")
    k = min(k, n)
    out_arr = np.empty(k, dtype=np.int64)
    if k == 0:
        return out_arr
    _check_rows(offsets, rows)
    out = out_arr
    off = &offsets[0]
    with nogil:
        for i in range(n):
            if size < k:
                j = size
                size += 1
                out[j] = i
                while j > 0:
                    parent = (j - 1) >> 1
                    if _rows_cmp(off, base, rows[out[parent]], rows[out[j]]) >= 0:
                        break
                    tmp = out[parent]
                    out[parent] = out[j]
                    out[j] = tmp
                    j = parent
            elif _rows_cmp(off, base, rows[i], rows[out[0]]) < 0:
                out[0] = i
                j = 0
                while True:
                    child = 2 * j + 1
                    if child >= k:
                        break
                    if (
                        child + 1 < k
                        and _rows_cmp(
                            off, base, rows[out[child + 1]], rows[out[child]]
                        ) > 0
                    ):
                        child += 1
                    if _rows_cmp(off, base, rows[out[child]], rows[out[j]]) <= 0:
                        break
                    tmp = out[j]
                    out[j] = out[child]
                    out[child] = tmp
                    j = child
    return out_arr


@cython.boundscheck(False)
@cython.wraparound(False)
def compare_texts(
    const int64_t[::1] offsets,
    const uint8_t[::1] data,
    const int64_t[::1] rows,
    int64_t with_row,
    int8_t[::1] out,
) -> None:
    """Write whether the text of each of ``rows`` comes before that of
    ``with_row`` (-1), equals it (0) or comes after it (1). Columns and rows as
    for ``first_texts``. Without the GIL."""
    cdef:
        Py_ssize_t i, n = rows.shape[0]
        int c
        const int64_t* off
        const uint8_t* base = &data[0] if data.shape[0] else NULL
    if out.shape[0] != n or with_row >= offsets.shape[0] - 1:
        raise ValueError("rows do not fit the column")
    if n == 0:
        return
    _check_rows(offsets, rows)
    off = &offsets[0]
    with nogil:
        for i in range(n):
            c = _rows_cmp(off, base, rows[i], with_row)
            out[i] = (c > 0) - (c < 0)


@cython.boundscheck(False)
@cython.wraparound(False)
def size_of_codes(
    const int64_t[::1] offsets, const int32_t[::1] codes, const uint8_t[::1] valid
) -> int:
    """The bytes of the texts that ``codes`` stand for, where ``valid`` (empty: all
    of them). ``offsets``: where each text of the dictionary starts."""
    cdef:
        Py_ssize_t i, n = codes.shape[0]
        int64_t known = offsets.shape[0] - 1, size = 0, code
        bint all_valid = valid.shape[0] == 0, fits = True

    if not all_valid and valid.shape[0] != n:
        raise ValueError("valid must have a place for each code")
    with nogil:
        for i in range(n):
            if all_valid or valid[i]:
                code = codes[i]
                if not 0 <= code < known:
                    fits = False
                    break
                size += offsets[code + 1] - offsets[code]
    if not fits:
        raise IndexError("a code has no text")
    return size


@cython.boundscheck(False)
@cython.wraparound(False)
def texts_of_codes(
    const int64_t[::1] offsets,
    const uint8_t[::1] data,
    const int32_t[::1] codes,
    const uint8_t[::1] valid,
    int64_t[::1] out_offsets,
    uint8_t[::1] out,
    int64_t start,
    int64_t stop,
) -> None:
    """Write the texts that ``codes`` stand for to ``out`` between ``start`` and
    ``stop`` (``size_of_codes`` apart), and where each starts to ``out_offsets``.
    Faster where ``data`` goes on for 16 bytes after a text."""
    cdef:
        Py_ssize_t i, n = codes.shape[0]
        int64_t at = start, first, length, k, code
        int64_t known = offsets.shape[0] - 1, size = data.shape[0]
        bint all_valid = valid.shape[0] == 0
        const uint8_t* source
        uint8_t* to

    if out_offsets.shape[0] != n or not 0 <= start <= stop <= out.shape[0]:
        raise ValueError("no room for the texts")
    if not all_valid and valid.shape[0] != n:
        raise ValueError("valid must have a place for each code")
    with nogil:
        for i in range(n):
            out_offsets[i] = at
            if not all_valid and not valid[i]:
                continue
            code = codes[i]
            if not 0 <= code < known:
                at = -1
                break
            first = offsets[code]
            length = offsets[code + 1] - first
            if length > stop - at or first + length > size:
                at = -1
                break
            source = &data[0] + first
            to = &out[0] + at
            if (
                length <= 64
                and at + length + 16 <= stop
                and first + length + 16 <= size
            ):
                # (in steps of 16 bytes, over what is written next)
                k = 0
                while k < length:
                    memcpy(to + k, source + k, 16)
                    k += 16
            else:
                memcpy(to, source, length)
            at += length
    if at != stop:
        raise ValueError("the texts do not fill the room")


@cython.boundscheck(False)
@cython.wraparound(False)
def words_of_texts(
    const int64_t[::1] offsets,
    const uint8_t[::1] data,
    const int64_t[::1] rows,
    Py_ssize_t depth,
    uint64_t[::1] out,
    Py_ssize_t lo,
    Py_ssize_t hi,
):
    """Write to ``out[lo:hi]`` the eight bytes from ``depth`` of the texts of
    ``rows[lo:hi]`` (of the rows ``lo`` to ``hi`` if ``rows`` is empty) as numbers that
    are in the order of the bytes, with zeros past the end. Returns the length of the
    longest of these texts."""
    cdef:
        Py_ssize_t i, j, row, left, longest = 0
        bint every = rows.shape[0] == 0
        uint64_t key
        const uint8_t* at
        const uint8_t* base = NULL
    if data.shape[0]:
        base = &data[0]
    with nogil:
        for i in range(lo, hi):
            row = i if every else rows[i]
            left = offsets[row + 1] - offsets[row]
            if left > longest:
                longest = left
            left -= depth
            key = 0
            if left > 0:
                at = base + offsets[row] + depth
                for j in range(min(left, 8)):
                    key |= (<uint64_t>at[j]) << (56 - 8 * j)
            out[i] = key
    return longest
