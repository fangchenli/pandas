"""
Arrow columns in several pieces, read in place by the lazy engine.

``read_parquet`` gives a column as one array for each group of rows. Arrow's kernels
join them first or go over them one by one, a call for each. Here one loop without the
GIL looks up the piece of each row.
"""

cimport cython
from cpython.buffer cimport (
    PyBUF_SIMPLE,
    PyBuffer_Release,
    PyObject_GetBuffer,
)
from cython cimport Py_ssize_t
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
from libc.stdlib cimport (
    calloc,
    free,
)

ctypedef fused integer_t:
    int8_t
    int16_t
    int32_t
    int64_t
    uint8_t
    uint16_t
    uint32_t
    uint64_t

ctypedef fused word_t:
    uint8_t
    uint16_t
    uint32_t
    uint64_t


cdef inline bint _is_set(const uint8_t* bits, Py_ssize_t i) noexcept nogil:
    return (bits[i >> 3] >> (i & 7)) & 1


ctypedef fused value_t:
    float
    double
    int64_t
    uint8_t


@cython.boundscheck(False)
@cython.wraparound(False)
def fill_missing(
    const uint8_t[::1] valid, Py_ssize_t offset, value_t[::1] out, value_t fill
) -> None:
    """Write ``fill`` to ``out`` where the bit of ``valid`` is not set; the bit of the
    first value is number ``offset``."""
    cdef:
        Py_ssize_t i = 0, n = len(out)
        const uint8_t* bits

    if n == 0:
        return
    if (offset + n + 7) // 8 > len(valid):
        raise ValueError("validity is shorter than the values")
    bits = &valid[0]
    with nogil:
        while i < n:
            if not (offset + i) & 7:
                # (few are missing)
                while i + 8 <= n and bits[(offset + i) >> 3] == 0xFF:
                    i += 8
                if i == n:
                    break
            if not _is_set(bits, offset + i):
                out[i] = fill
            i += 1


@cython.boundscheck(False)
@cython.wraparound(False)
def copy_integers(
    const integer_t[::1] values,
    const uint8_t[::1] valid,
    Py_ssize_t offset,
    int64_t fill,
    int64_t[::1] out,
) -> None:
    """
    ``values`` as int64 in ``out``, ``fill`` where one is missing.

    ``valid`` has a bit for each value, from bit ``offset`` on.
    """
    cdef:
        Py_ssize_t i, n = values.shape[0]
        const uint8_t* bits
        int64_t keep

    if out.shape[0] != n or valid.shape[0] * 8 < offset + n:
        raise ValueError("values, validity and result differ in length")
    if not n:
        return
    bits = &valid[0]
    with nogil:
        for i in range(n):
            # (without a branch: which are missing cannot be foreseen)
            keep = -<int64_t>_is_set(bits, offset + i)
            out[i] = (<int64_t>values[i] & keep) | (fill & ~keep)


cdef struct Piece:
    const char* values
    const uint8_t* valid  # NULL: none is missing
    Py_ssize_t offset
    int64_t start  # its first row in the column


cdef class Pieces:
    """The pieces of a column of numbers: ``values``, ``valid`` (or None) and
    ``offset`` of each are its two buffers and the place of its first value there.
    Pieces have at least one row."""

    cdef:
        Piece* pieces
        Py_buffer* held
        Py_ssize_t n_pieces, n_held
        int64_t n
        Py_ssize_t width
        bint any_missing

    def __cinit__(self, Py_ssize_t width, list pieces):
        cdef:
            Py_ssize_t i, offset, length

        if width not in (1, 2, 4, 8):
            raise ValueError("values of 1, 2, 4 or 8 bytes")
        self.width = width
        self.n_pieces = len(pieces)
        # (one more, whose start ends the last)
        self.pieces = <Piece*>calloc(self.n_pieces + 1, sizeof(Piece))
        self.held = <Py_buffer*>calloc(2 * self.n_pieces + 1, sizeof(Py_buffer))
        if self.pieces is NULL or self.held is NULL:
            raise MemoryError()
        for i, (values, valid, offset, length) in enumerate(pieces):
            if length < 1 or offset < 0:
                raise ValueError("a piece without rows")
            self.pieces[i].start = self.n
            self.pieces[i].offset = offset
            self.pieces[i].values = (
                self._hold(values, (offset + length) * width) + offset * width
            )
            if valid is not None:
                self.any_missing = True
                self.pieces[i].valid = <const uint8_t*>self._hold(
                    valid, (offset + length + 7) // 8
                )
            self.n += length
        self.pieces[self.n_pieces].start = self.n

    cdef const char* _hold(self, object data, Py_ssize_t size) except NULL:
        cdef Py_buffer* view = &self.held[self.n_held]
        PyObject_GetBuffer(data, view, PyBUF_SIMPLE)
        self.n_held += 1
        if view.len < size:
            raise ValueError("a buffer is shorter than its piece")
        return <const char*>view.buf

    def __dealloc__(self):
        cdef Py_ssize_t i
        if self.held is not NULL:
            for i in range(self.n_held):
                PyBuffer_Release(&self.held[i])
        free(self.held)
        free(self.pieces)

    def take(self, const int64_t[::1] rows, uint8_t[::1] out, uint8_t[::1] out_valid):
        """
        The values at ``rows`` into ``out``, and into ``out_valid`` a bit for each
        that is not missing (all others are cleared).

        A row -1 is a missing value. Returns how many are missing, or -1 if another
        row is not in the column.
        """
        if (
            out.shape[0] != rows.shape[0] * self.width
            or out_valid.shape[0] < (rows.shape[0] + 7) // 8
        ):
            raise ValueError("the results are not as long as the rows")
        if not rows.shape[0]:
            return 0
        if self.width == 8:
            return _take[uint64_t](self, rows, <uint64_t*>&out[0], &out_valid[0])
        if self.width == 4:
            return _take[uint32_t](self, rows, <uint32_t*>&out[0], &out_valid[0])
        if self.width == 2:
            return _take[uint16_t](self, rows, <uint16_t*>&out[0], &out_valid[0])
        return _take[uint8_t](self, rows, &out[0], &out_valid[0])


@cython.cdivision(True)
@cython.boundscheck(False)
@cython.wraparound(False)
cdef Py_ssize_t _take(
    Pieces column, const int64_t[::1] rows, word_t* out, uint8_t* out_valid
) noexcept:
    cdef:
        const Piece* pieces = column.pieces
        const word_t* values = NULL
        const uint8_t* valid = NULL
        Py_ssize_t i, low, high, middle, offset = 0
        Py_ssize_t n = rows.shape[0], missing = 0, k = 0
        int64_t row, start = 0, length = 0, n_rows = column.n
        uint8_t bits = 0
        bint there

    with nogil:
        for i in range(n):
            row = rows[i]
            if <uint64_t>(row - start) >= <uint64_t>length:
                # another piece: the next one, or any
                if row < 0 or row >= n_rows:
                    if row != -1:
                        missing = -1
                        break
                    out[i] = 0
                    missing += 1
                    if i & 7 == 7:
                        out_valid[i >> 3] = bits
                        bits = 0
                    continue
                if length and k + 1 < column.n_pieces and (
                    pieces[k + 1].start <= row < pieces[k + 2].start
                ):
                    k += 1
                else:
                    low, high = 0, column.n_pieces
                    while high - low > 1:
                        middle = (low + high) // 2
                        if pieces[middle].start <= row:
                            low = middle
                        else:
                            high = middle
                    k = low
                start = pieces[k].start
                length = pieces[k + 1].start - start
                values = <const word_t*>pieces[k].values
                valid = pieces[k].valid
                offset = pieces[k].offset - start
            out[i] = values[row - start]
            there = valid is NULL or _is_set(valid, offset + row)
            missing += not there
            bits |= <uint8_t>(there << (i & 7))
            if i & 7 == 7:
                out_valid[i >> 3] = bits
                bits = 0
        if n & 7:
            out_valid[n >> 3] = bits
    return missing
