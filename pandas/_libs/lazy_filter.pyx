"""
The rows that pass an AND or OR of tests, a block of rows at a time without the GIL.

``ColumnTest`` compares the values of a column, or looks up those of its codes, where
they lie. ``run_tests`` joins the results of several.
"""

cimport cython
from cpython.mem cimport (
    PyMem_Calloc,
    PyMem_Free,
    PyMem_Malloc,
)
from libc.stdint cimport uint64_t
from libc.string cimport memcpy

cimport numpy as cnp

cnp.import_array()

cdef enum:
    BLOCK = 2048

ctypedef fused number:
    double
    cnp.int64_t
    cnp.int32_t

# Steps of ``run_tests`` other than the number of a test.
AND = -1
OR = -2

_COMPARISONS = {
    "equal": 0, "less": 1, "less_equal": 2, "greater": 3, "greater_equal": 4
}

_KINDS = {"float64": "d", "int64": "q", "int32": "i", "uint8": "B"}

# Eight bits, lowest first, as eight bytes of 0 or 1.
cdef cnp.uint8_t[256][8] _bytes_of_bits


cdef void _fill_bytes_of_bits() noexcept:
    cdef int value, bit
    for value in range(256):
        for bit in range(8):
            _bytes_of_bits[value][bit] = (value >> bit) & 1


_fill_bytes_of_bits()


cdef struct Piece:
    Py_ssize_t start  # its first row in the column
    const void* values
    const cnp.uint8_t* valid  # NULL: no value is missing
    Py_ssize_t offset  # the bit of its first row


cdef struct Test:
    Piece* pieces
    Py_ssize_t n_pieces, n_rows
    int how  # the comparison
    char kind  # of the values: d(ouble), q (int64), i(nt32), B (codes)
    double as_double
    cnp.int64_t as_int
    const cnp.uint8_t* table


cdef inline void _compare(
    const number* values, number other, int how, Py_ssize_t n, cnp.uint8_t* out
) noexcept nogil:
    # one plain loop per comparison, so each compiles without branches
    cdef Py_ssize_t i
    if how == 0:
        for i in range(n):
            out[i] = values[i] == other
    elif how == 1:
        for i in range(n):
            out[i] = values[i] < other
    elif how == 2:
        for i in range(n):
            out[i] = values[i] <= other
    elif how == 3:
        for i in range(n):
            out[i] = values[i] > other
    else:
        for i in range(n):
            out[i] = values[i] >= other


cdef void _drop_missing(
    const cnp.uint8_t* valid, Py_ssize_t bit, Py_ssize_t n, cnp.uint8_t* out
) noexcept nogil:
    """0 in ``out`` where the bit of the row is not set."""
    cdef Py_ssize_t i = 0
    cdef cnp.uint8_t bits
    cdef uint64_t kept, there
    while i < n and (bit + i) & 7:
        out[i] &= (valid[(bit + i) >> 3] >> ((bit + i) & 7)) & 1
        i += 1
    while i + 8 <= n:
        bits = valid[(bit + i) >> 3]
        # (always: which have a missing value cannot be foreseen)
        memcpy(&kept, out + i, 8)
        memcpy(&there, _bytes_of_bits[bits], 8)
        kept &= there
        memcpy(out + i, &kept, 8)
        i += 8
    while i < n:
        out[i] &= (valid[(bit + i) >> 3] >> ((bit + i) & 7)) & 1
        i += 1


cdef class ColumnTest:
    """
    A test of each value of a column.

    Parameters
    ----------
    pieces : list of (ndarray, ndarray or None, int)
        The values of each piece in place, Arrow's bits of those that are not missing
        and the place of the first one's.
    comparison : str
        Of a value with ``other``. "in": the value is a code, ``other`` its result
        (256 booleans as uint8).
    """
    cdef:
        Test test
        list arrays  # that ``test`` points into

    def __cinit__(self, list pieces, str comparison, other):
        cdef cnp.ndarray values, valid
        cdef const cnp.uint8_t[::1] bits, table
        cdef Py_ssize_t offset, i
        cdef Piece* piece
        self.arrays = [pieces, other]
        self.test.pieces = <Piece*>PyMem_Calloc(max(len(pieces), 1), sizeof(Piece))
        if self.test.pieces == NULL:
            raise MemoryError
        for i, (values, valid, offset) in enumerate(pieces):
            if values.ndim != 1 or not values.flags.c_contiguous:
                raise ValueError("values must be one contiguous column")
            if values.dtype != pieces[0][0].dtype:
                raise ValueError("pieces of several types")
            piece = &self.test.pieces[i]
            piece.start = self.test.n_rows
            piece.values = cnp.PyArray_DATA(values)
            self.test.n_rows += values.shape[0]
            if valid is not None and values.shape[0]:
                bits = valid
                if offset < 0 or bits.shape[0] * 8 < offset + values.shape[0]:
                    raise ValueError("bits are too short")
                piece.valid = &bits[0]
                piece.offset = offset
        self.test.n_pieces = len(pieces)
        self.test.kind = b"d"
        if pieces:
            dtype = pieces[0][0].dtype
            if not dtype.isnative or dtype.name not in _KINDS:
                raise TypeError(f"no tests of {dtype}")
            self.test.kind = ord(_KINDS[dtype.name])
        if comparison == "in":
            if pieces and self.test.kind != b"B":
                raise TypeError("codes must be uint8")
            table = other
            if table.shape[0] < 256:
                raise ValueError("table must have 256 entries")
            self.test.table = &table[0]
            return
        if self.test.kind == b"B":
            raise TypeError("codes have no order")
        self.test.how = _COMPARISONS[comparison]
        if self.test.kind == b"d":
            self.test.as_double = other
        else:
            self.test.as_int = other
            if self.test.kind == b"i" and not -(2**31) <= other < 2**31:
                raise OverflowError(f"{other} is no int32")

    def __dealloc__(self):
        PyMem_Free(self.test.pieces)


cdef void _run(
    const Test* test, Py_ssize_t start, Py_ssize_t n, cnp.uint8_t* out
) noexcept nogil:
    """The result for ``n`` rows from ``start`` on."""
    cdef:
        Py_ssize_t low = 0, high = test.n_pieces, middle, first, m, i, end
        const Piece* piece
        const cnp.uint8_t* codes
    while high - low > 1:
        middle = (low + high) // 2
        if test.pieces[middle].start <= start:
            low = middle
        else:
            high = middle
    while n > 0:
        piece = &test.pieces[low]
        low += 1
        end = test.pieces[low].start if low < test.n_pieces else test.n_rows
        m = min(end - start, n)
        if m <= 0:
            continue
        first = start - piece.start
        if test.kind == b"d":
            _compare(
                <const double*>piece.values + first, test.as_double, test.how, m, out
            )
        elif test.kind == b"q":
            _compare(
                <const cnp.int64_t*>piece.values + first,
                test.as_int, test.how, m, out,
            )
        elif test.kind == b"i":
            _compare(
                <const cnp.int32_t*>piece.values + first,
                <cnp.int32_t>test.as_int, test.how, m, out,
            )
        else:
            codes = <const cnp.uint8_t*>piece.values + first
            for i in range(m):
                out[i] = test.table[codes[i]]
        if piece.valid != NULL:
            _drop_missing(piece.valid, piece.offset + first, m, out)
        out += m
        start += m
        n -= m


def _depth(steps):
    """The most results that ``steps`` hold at once; an error unless one is left."""
    cdef Py_ssize_t held = 0, most = 0
    for step in steps:
        if step >= 0:
            held += 1
        elif held < 2 or step not in (AND, OR):
            raise ValueError("steps do not fit")
        else:
            held -= 1
        most = max(most, held)
    if held != 1:
        raise ValueError("steps do not fit")
    return most


@cython.boundscheck(False)
@cython.wraparound(False)
def run_tests(
    list tests, list steps, Py_ssize_t start, Py_ssize_t stop, cnp.uint8_t[::1] out
):
    """
    ``out[i] = 1`` for the rows of ``start:stop`` that pass.

    ``steps`` are the numbers of tests and ``AND`` / ``OR``, each after the two
    results it joins.
    """
    cdef:
        Py_ssize_t n_steps = len(steps), held, k, i, n, at
        cnp.uint8_t* room = NULL
        cnp.uint8_t* top
        cnp.uint8_t* below
        const Test** test_of = NULL
        int* step_of = NULL
        ColumnTest one
    if not 0 <= start <= stop <= out.shape[0]:
        raise ValueError("rows out of bounds")
    most = _depth(steps)
    for one in tests:
        if one.test.n_rows < stop:
            raise ValueError("a column is too short")
    try:
        # the first result is made in ``out`` itself
        room = <cnp.uint8_t*>PyMem_Malloc(most * BLOCK)
        test_of = <const Test**>PyMem_Calloc(n_steps, sizeof(Test*))
        step_of = <int*>PyMem_Calloc(n_steps, sizeof(int))
        if room == NULL or test_of == NULL or step_of == NULL:
            raise MemoryError
        for k in range(n_steps):
            step_of[k] = steps[k]
            if step_of[k] >= 0:
                if step_of[k] >= len(tests):
                    raise ValueError("no such test")
                one = tests[step_of[k]]
                test_of[k] = &one.test
        with nogil:
            at = start
            while at < stop:
                n = min(stop - at, BLOCK)
                held = 0
                for k in range(n_steps):
                    if step_of[k] >= 0:
                        top = &out[at] if held == 0 else room + held * BLOCK
                        _run(test_of[k], at, n, top)
                        held += 1
                        continue
                    held -= 1
                    top = room + held * BLOCK
                    below = &out[at] if held == 1 else room + (held - 1) * BLOCK
                    if step_of[k] == -1:
                        for i in range(n):
                            below[i] &= top[i]
                    else:
                        for i in range(n):
                            below[i] |= top[i]
                at += n
    finally:
        PyMem_Free(room)
        PyMem_Free(test_of)
        PyMem_Free(step_of)


@cython.boundscheck(False)
@cython.wraparound(False)
def choose(
    const cnp.uint8_t[::1] condition,
    const cnp.int64_t[::1] value,
    const cnp.int64_t[::1] other,
    cnp.int64_t[::1] out,
):
    """``out`` is ``value`` where ``condition`` is true and ``other`` elsewhere: values
    of eight bytes, whatever they are. Either may be one value for all rows."""
    cdef Py_ssize_t i, n = out.shape[0]
    cdef cnp.int64_t one, two, mask
    if condition.shape[0] != n or not (
        value.shape[0] in (1, n) and other.shape[0] in (1, n)
    ):
        raise ValueError("columns of different lengths")
    if n == 0:
        return
    with nogil:
        if value.shape[0] == n and other.shape[0] == n:
            for i in range(n):
                mask = -<cnp.int64_t>(condition[i] != 0)
                out[i] = other[i] ^ (mask & (value[i] ^ other[i]))
        elif value.shape[0] == n:
            two = other[0]
            for i in range(n):
                mask = -<cnp.int64_t>(condition[i] != 0)
                out[i] = two ^ (mask & (value[i] ^ two))
        elif other.shape[0] == n:
            one = value[0]
            for i in range(n):
                mask = -<cnp.int64_t>(condition[i] != 0)
                out[i] = other[i] ^ (mask & (one ^ other[i]))
        else:
            one, two = value[0] ^ other[0], other[0]
            for i in range(n):
                out[i] = two ^ (-<cnp.int64_t>(condition[i] != 0) & one)
