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
from libc.string cimport memcpy

from pandas._libs.lazy_bits cimport (
    eight_bytes,
    fill_unset,
    lowest_bit,
)


cdef extern from *:
    """
    #if defined(_MSC_VER) && !defined(__clang__)
    #include <xmmintrin.h>
    #define PANDAS_READ_SOON(p) _mm_prefetch((const char *)(p), _MM_HINT_T0)
    #else
    #define PANDAS_READ_SOON(p) __builtin_prefetch((const void *)(p))
    #endif
    """
    void READ_SOON "PANDAS_READ_SOON" (const void* p) noexcept nogil


ctypedef fused integer_t:
    int8_t
    int16_t
    int32_t
    int64_t
    uint8_t
    uint16_t
    uint32_t
    uint64_t

ctypedef fused offset_t:
    int32_t
    int64_t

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
        uint64_t missing

    if n == 0:
        return
    if (offset + n + 7) // 8 > len(valid):
        raise ValueError("validity is shorter than the values")
    bits = &valid[0]
    with nogil:
        while i < n and (offset + i) & 7:
            if not _is_set(bits, offset + i):
                out[i] = fill
            i += 1
        while i + 64 <= n:
            missing = ~eight_bytes(&bits[(offset + i) >> 3])
            while missing:
                out[i + lowest_bit(missing)] = fill
                missing &= missing - 1
            i += 64
        while i < n:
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

    if out.shape[0] != n or valid.shape[0] * 8 < offset + n:
        raise ValueError("values, validity and result differ in length")
    if not n:
        return
    with nogil:
        for i in range(n):
            out[i] = <int64_t>values[i]
        fill_unset(&valid[0], offset, n, fill, &out[0])


cdef struct Piece:
    const char* values
    const char* data  # of texts, whose offsets are the values
    const uint8_t* valid  # NULL: none is missing
    Py_ssize_t offset
    int64_t start  # its first row in the column


cdef class Pieces:
    """The pieces of a column of numbers: ``values``, ``valid`` (or None) and
    ``offset`` of each are its two buffers and the place of its first value there.
    Pieces have at least one row. For a column of texts ``values`` are their offsets,
    and ``data`` has the buffer of each piece with the texts themselves (or None)."""

    cdef:
        Piece* pieces
        Py_buffer* held
        Py_ssize_t n_pieces, n_held
        int64_t n
        double per_row  # pieces for a row, about
        Py_ssize_t width
        bint any_missing, texts

    def __cinit__(self, Py_ssize_t width, list pieces, list data=None):
        cdef:
            Py_ssize_t i, offset, length

        if width not in (1, 2, 4, 8):
            raise ValueError("values of 1, 2, 4 or 8 bytes")
        self.width = width
        self.texts = data is not None
        if self.texts and (width < 4 or len(data) != len(pieces)):
            raise ValueError("texts have offsets of 4 or 8 bytes and data")
        self.n_pieces = len(pieces)
        # (one more, whose start ends the last)
        self.pieces = <Piece*>calloc(self.n_pieces + 1, sizeof(Piece))
        self.held = <Py_buffer*>calloc(3 * self.n_pieces + 1, sizeof(Py_buffer))
        if self.pieces is NULL or self.held is NULL:
            raise MemoryError()
        for i, (values, valid, offset, length) in enumerate(pieces):
            if length < 1 or offset < 0:
                raise ValueError("a piece without rows")
            self.pieces[i].start = self.n
            self.pieces[i].offset = offset
            self.pieces[i].values = (
                self._hold(values, (offset + length + self.texts) * width)
                + offset * width
            )
            if self.texts:
                self.pieces[i].data = self._texts_of(i, length, data[i])
            if valid is not None:
                self.any_missing = True
                self.pieces[i].valid = <const uint8_t*>self._hold(
                    valid, (offset + length + 7) // 8
                )
            self.n += length
        self.pieces[self.n_pieces].start = self.n
        # (a piece of a file is a group of rows, all as long as each other but for the
        # last: the length of the first tells more than the average)
        if self.n_pieces > 1:
            self.per_row = 1 / <double>self.pieces[1].start
        else:
            self.per_row = 0

    cdef const char* _hold(self, object data, Py_ssize_t size) except NULL:
        cdef Py_buffer* view = &self.held[self.n_held]
        PyObject_GetBuffer(data, view, PyBUF_SIMPLE)
        self.n_held += 1
        if view.len < size:
            raise ValueError("a buffer is shorter than its piece")
        return <const char*>view.buf

    cdef const char* _texts_of(
        self, Py_ssize_t i, Py_ssize_t length, object data
    ) except? NULL:
        cdef:
            const char* offsets = self.pieces[i].values
            int64_t end

        if self.width == 4:
            end = (<const int32_t*>offsets)[length]
        else:
            end = (<const int64_t*>offsets)[length]
        if not end:
            return NULL
        if data is None:
            raise ValueError("texts without data")
        return self._hold(data, end)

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
        if self.texts:
            raise ValueError("a column of texts")
        if not rows.shape[0]:
            return 0
        if self.width == 8:
            return _take[uint64_t](self, rows, <uint64_t*>&out[0], &out_valid[0])
        if self.width == 4:
            return _take[uint32_t](self, rows, <uint32_t*>&out[0], &out_valid[0])
        if self.width == 2:
            return _take[uint16_t](self, rows, <uint16_t*>&out[0], &out_valid[0])
        return _take[uint8_t](self, rows, &out[0], &out_valid[0])


    @cython.boundscheck(False)
    @cython.wraparound(False)
    def find_texts(
        self,
        const int64_t[::1] rows,
        int64_t[::1] places,
        offset_t[::1] ends,
        uint8_t[::1] out_valid,
    ):
        """
        Where the texts at ``rows`` are, into ``places``, and where each ends in the
        result, into ``ends``, counted from the first; a bit into ``out_valid`` as in
        ``take``.

        Returns the bytes of the texts and how many are missing (-1: a row is not in
        the column). ``ends`` are of use if the bytes fit into them.
        """
        cdef:
            Py_ssize_t i, k = 0, n = rows.shape[0], missing = 0
            const Piece* piece
            const offset_t* offsets
            int64_t row, begin, size, total = 0
            uint8_t bits = 0
            bint there

        if (
            places.shape[0] != n
            or ends.shape[0] != n
            or out_valid.shape[0] < (n + 7) // 8
        ):
            raise ValueError("the results are not as long as the rows")
        if not self.texts or self.width != sizeof(offset_t):
            raise ValueError("not a column of texts with such offsets")
        with nogil:
            for i in range(n):
                row = rows[i]
                there = 0 <= row < self.n
                if there:
                    piece = &self.pieces[k]
                    if not piece.start <= row < self.pieces[k + 1].start:
                        k = _piece_of(self, row)
                        piece = &self.pieces[k]
                    row -= piece.start
                    there = piece.valid is NULL or _is_set(
                        piece.valid, piece.offset + row
                    )
                elif row != -1:
                    missing = -1
                    break
                if there:
                    offsets = <const offset_t*>piece.values
                    begin = offsets[row]
                    size = offsets[row + 1] - begin
                    if size > 0:
                        places[i] = <int64_t>(piece.data + begin)
                        total += size
                missing += not there
                ends[i] = <offset_t>total
                bits |= <uint8_t>(there << (i & 7))
                if i & 7 == 7:
                    out_valid[i >> 3] = bits
                    bits = 0
            if n & 7 and missing >= 0:
                out_valid[n >> 3] = bits
        return total, missing

    @cython.boundscheck(False)
    @cython.wraparound(False)
    def copy_texts(
        self, const int64_t[::1] places, offset_t[::1] ends, int64_t start,
        uint8_t[::1] out,
    ):
        """
        Copy the texts that ``find_texts`` has found to ``out`` from ``start`` on, and
        count their ``ends`` from there.
        """
        cdef:
            Py_ssize_t i, n = places.shape[0]
            int64_t begin = start, end

        if ends.shape[0] != n:
            raise ValueError("places and ends differ in length")
        if n and not 0 <= start <= start + ends[n - 1] <= out.shape[0]:
            raise ValueError("the texts do not fit")
        with nogil:
            for i in range(n):
                end = start + ends[i]
                if end > begin:
                    if i + 12 < n and ends[i + 12] > ends[i + 11]:
                        READ_SOON(<const char*>places[i + 12])
                    memcpy(&out[begin], <const char*>places[i], end - begin)
                    begin = end
                ends[i] = <offset_t>end


@cython.cdivision(True)
cdef inline Py_ssize_t _piece_of(Pieces column, int64_t row) noexcept nogil:
    """The piece of a ``row`` of the column."""
    cdef:
        const Piece* pieces = column.pieces
        Py_ssize_t middle, low = 0, high = column.n_pieces

    # (the groups of rows of a file are as long as each other, but for the last)
    middle = <Py_ssize_t>(row * column.per_row)
    if middle < high and pieces[middle].start <= row < pieces[middle + 1].start:
        return middle
    if 0 < middle <= high and pieces[middle - 1].start <= row < pieces[middle].start:
        return middle - 1
    while high - low > 1:
        middle = (low + high) // 2
        if pieces[middle].start <= row:
            low = middle
        else:
            high = middle
    return low


# Rows whose places are found, and read soon, before the first of them is read
cdef enum:
    BLOCK = 64

# Bytes of a column that no longer fit in a core's own cache, and of steps that the
# processor does not foresee
cdef enum:
    LONG = 1 << 20
    PAGE = 4096

cdef uint8_t THERE = 255


@cython.boundscheck(False)
@cython.wraparound(False)
cdef Py_ssize_t _take_scattered(
    Pieces column, const int64_t[::1] rows, word_t* out, uint8_t* out_valid
) noexcept:
    """``_take`` of rows in no order from several pieces: where the next ones are is
    found before they are read, so that the processor waits for many at a time."""
    cdef:
        const Piece* piece
        const word_t* at[BLOCK]
        const uint8_t* bits_at[BLOCK]
        uint8_t shift[BLOCK]
        Py_ssize_t i = 0, j, m, bit, n = rows.shape[0], missing = 0
        int64_t row, n_rows = column.n
        uint8_t bits, there
        word_t nothing = 0
        uint8_t none = 0

    with nogil:
        while i < n:
            m = min(n - i, BLOCK)
            for j in range(m):
                row = rows[i + j]
                if row < 0 or row >= n_rows:
                    if row != -1:
                        return -1
                    at[j] = &nothing
                    bits_at[j] = &none
                    shift[j] = 0
                    continue
                piece = &column.pieces[_piece_of(column, row)]
                row -= piece.start
                at[j] = <const word_t*>piece.values + row
                READ_SOON(at[j])
                shift[j] = 0
                if piece.valid is NULL:
                    bits_at[j] = &THERE
                else:
                    bit = piece.offset + row
                    bits_at[j] = &piece.valid[bit >> 3]
                    shift[j] = bit & 7
                    READ_SOON(bits_at[j])
            bits = 0
            for j in range(m):
                out[i + j] = at[j][0]
                there = (bits_at[j][0] >> shift[j]) & 1
                missing += not there
                bits |= <uint8_t>(there << (j & 7))
                if j & 7 == 7:
                    out_valid[(i + j) >> 3] = bits
                    bits = 0
            if m & 7:
                out_valid[(i + m) >> 3] = bits
            i += BLOCK
    return missing


@cython.boundscheck(False)
@cython.wraparound(False)
cdef bint _scattered(Pieces column, const int64_t[::1] rows) noexcept nogil:
    """Whether many rows are far from the row before, by a sample: in another piece,
    or in a column that is longer than the cache."""
    cdef:
        Py_ssize_t i, step, n = rows.shape[0], far = 0
        int64_t a, b
        bint long = column.n * column.width >= LONG

    if n < 1024 or (column.n_pieces < 2 and not long):
        return False
    step = n // 64
    for i in range(1, 65):
        a, b = rows[i * step - 2], rows[i * step - 1]
        if 0 <= a < column.n and 0 <= b < column.n:
            if long and not -PAGE < (b - a) * column.width < PAGE:
                far += 1
            else:
                far += _piece_of(column, a) != _piece_of(column, b)
    return far > 8


@cython.boundscheck(False)
@cython.wraparound(False)
cdef Py_ssize_t _take(
    Pieces column, const int64_t[::1] rows, word_t* out, uint8_t* out_valid
) noexcept:
    cdef:
        const Piece* pieces = column.pieces
        const word_t* values = NULL
        const uint8_t* valid = NULL
        Py_ssize_t i, offset = 0
        Py_ssize_t n = rows.shape[0], missing = 0, k = 0
        int64_t row, start = 0, length = 0, n_rows = column.n
        uint8_t bits = 0
        bint there

    if _scattered(column, rows):
        return _take_scattered[word_t](column, rows, out, out_valid)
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
                    k = _piece_of(column, row)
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
