"""A chunked Arrow column joined into one array, on all cores.

A Parquet file read whole comes back with one chunk per row group, and the
engine's kernels take one array. ``ChunkedArray.combine_chunks`` copies on
one thread: for the text columns of a wide file that is as long as the read
itself (4 GB of ClickBench titles and URLs, 1.6 s). Here the result's
buffers are allocated once and each chunk's values, offsets and validity
are copied into their place by a worker (NumPy releases the GIL for the
copies).
"""

from __future__ import annotations

from typing import TYPE_CHECKING
import weakref

import numpy as np
import pyarrow as pa

from pandas._libs.lazy_pieces import Pieces

from pandas.lazy.backends.ledger import copied_to_numpy
from pandas.lazy.threads import (
    elementwise_pool,
    on_elementwise_thread,
    shared_pool,
    thread_count,
    threads_for,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from pandas.lazy.backends.types import ArrayDict

# Below this many bytes one thread copies as fast.
_PARALLEL_MIN_BYTES = 16 << 20


def _one_dictionary(arr: pa.ChunkedArray) -> pa.Array:
    """``arr`` with one dictionary, under wider codes where its type has too
    few: files of a categorical may each have values that fit into 8 bits and
    have more than that together."""
    if not arr.num_chunks:
        return pa.nulls(0, arr.type)
    try:
        return arr.combine_chunks()
    except pa.ArrowInvalid:
        wide = pa.dictionary(pa.int32(), arr.type.value_type, arr.type.ordered)
        chunks = [
            pa.DictionaryArray.from_arrays(
                chunk.indices.cast(pa.int32()),
                chunk.dictionary,
                ordered=arr.type.ordered,
            )
            for chunk in arr.chunks
        ]
        return pa.chunked_array(chunks, type=wide).combine_chunks()


def one_chunk(arr: pa.ChunkedArray | pa.Array) -> pa.Array:
    """``arr`` as one array (the chunk itself when there is only one)."""
    if isinstance(arr, pa.Array):
        return arr
    if arr.num_chunks == 1:
        return arr.chunk(0)
    if pa.types.is_dictionary(arr.type):
        return _one_dictionary(arr)
    if arr.num_chunks == 0 or thread_count() <= 1 or arr.nbytes < _PARALLEL_MIN_BYTES:
        return arr.combine_chunks()
    typ = arr.type
    if pa.types.is_large_string(typ) or pa.types.is_large_binary(typ):
        return _joined_variable(arr, np.int64)
    if pa.types.is_string(typ) or pa.types.is_binary(typ):
        if sum(_data_size(ch, np.int32) for ch in arr.chunks) < 2**31:
            return _joined_variable(arr, np.int32)
        return arr.combine_chunks()  # raises Arrow's offset overflow
    if _fixed_width(typ):
        return _joined_fixed(arr)
    return arr.combine_chunks()


def unsliced(arr: pa.ChunkedArray | pa.Array) -> pa.Array:
    """``arr`` as one array that starts where its buffers do."""
    whole = one_chunk(arr)
    return whole if whole.offset == 0 else pa.concat_arrays([whole])


def in_one_piece(arrays: ArrayDict) -> ArrayDict:
    """``arrays`` with every column in one chunk."""
    return {
        name: one_chunk(arr) if isinstance(arr, pa.ChunkedArray) else arr
        for name, arr in arrays.items()
    }


def joined_as_large(arr: pa.ChunkedArray) -> pa.Array | None:
    """The chunks of ``string`` as one of ``large_string``, without joining them
    first; None where that is not worth threads."""
    if arr.num_chunks < 2 or thread_count() <= 1 or arr.nbytes < _PARALLEL_MIN_BYTES:
        return None
    return _joined_variable(arr, np.int32, pa.large_string())


def _fixed_width(typ: pa.DataType) -> bool:
    return (
        pa.types.is_integer(typ)
        or pa.types.is_floating(typ)
        or pa.types.is_timestamp(typ)
        or pa.types.is_duration(typ)
        or pa.types.is_date(typ)
        or pa.types.is_time(typ)
    )


def _offsets(ch: pa.Array, dtype: type[np.integer]) -> np.ndarray:
    """The ``len(ch) + 1`` offsets of a string / binary chunk."""
    buf = ch.buffers()[1]
    if buf is None:
        return np.zeros(len(ch) + 1, dtype=dtype)
    return np.frombuffer(buf, dtype=dtype)[ch.offset : ch.offset + len(ch) + 1]


def _data_size(ch: pa.Array, dtype: type[np.integer]) -> int:
    offsets = _offsets(ch, dtype)
    return int(offsets[-1] - offsets[0])


def _starts(sizes: list[int]) -> list[int]:
    out = [0]
    for size in sizes[:-1]:
        out.append(out[-1] + size)
    return out


def _run(tasks: list[tuple[int, ...]], fn: object) -> None:
    pool = shared_pool("lazy-chunks", takes_turns=True)
    for _ in pool.map(fn, tasks):  # type: ignore[arg-type]
        pass


def _validity(arr: pa.ChunkedArray, rows: list[int]) -> pa.Buffer | None:
    """The joined validity bitmap; None without missing values."""
    if arr.null_count == 0:
        return None
    n = len(arr)
    valid = np.empty(n, dtype=bool)
    chunks = arr.chunks

    def fill(task: tuple[int, ...]) -> None:
        i = task[0]
        ch = chunks[i]
        valid[rows[i] : rows[i] + len(ch)] = copied_to_numpy(ch.is_valid(), "mask")

    _run([(i,) for i in range(len(chunks))], fill)
    return pa.py_buffer(np.packbits(valid, bitorder="little"))


def _joined_variable(
    arr: pa.ChunkedArray, dtype: type[np.integer], large: pa.DataType | None = None
) -> pa.Array:
    """The strings or bytes ``arr``, whose offsets are of ``dtype``, as one array, or
    one of the type ``large``, whose offsets are of 64 bits."""
    chunks = arr.chunks
    lengths = [len(ch) for ch in chunks]
    rows = _starts(lengths)
    sizes = [_data_size(ch, dtype) for ch in chunks]
    bytes_at = _starts(sizes)
    n = sum(lengths)
    out_dtype = dtype if large is None else np.int64
    offsets = np.empty(n + 1, dtype=out_dtype)
    offsets[n] = sum(sizes)
    data = np.empty(sum(sizes), dtype=np.uint8)

    def copy(task: tuple[int, ...]) -> None:
        i = task[0]
        ch = chunks[i]
        own = _offsets(ch, dtype)
        start = int(own[0])
        np.add(
            own[:-1],
            out_dtype(bytes_at[i] - start),
            out=offsets[rows[i] : rows[i] + lengths[i]],
        )
        if sizes[i]:
            data[bytes_at[i] : bytes_at[i] + sizes[i]] = np.frombuffer(
                ch.buffers()[2], dtype=np.uint8
            )[start : start + sizes[i]]

    _run([(i,) for i in range(len(chunks))], copy)
    return pa.Array.from_buffers(
        large or arr.type,
        n,
        [_validity(arr, rows), pa.py_buffer(offsets), pa.py_buffer(data)],
        null_count=arr.null_count,
    )


def _joined_fixed(arr: pa.ChunkedArray) -> pa.Array:
    chunks = arr.chunks
    lengths = [len(ch) for ch in chunks]
    rows = _starts(lengths)
    width = arr.type.bit_width // 8
    n = sum(lengths)
    values = np.empty(n * width, dtype=np.uint8)

    def copy(task: tuple[int, ...]) -> None:
        i = task[0]
        ch = chunks[i]
        buf = ch.buffers()[1]
        if buf is None or not lengths[i]:
            return
        own = np.frombuffer(buf, dtype=np.uint8)[
            ch.offset * width : (ch.offset + lengths[i]) * width
        ]
        values[rows[i] * width : (rows[i] + lengths[i]) * width] = own

    _run([(i,) for i in range(len(chunks))], copy)
    return pa.Array.from_buffers(
        arr.type,
        n,
        [_validity(arr, rows), pa.py_buffer(values)],
        null_count=arr.null_count,
    )


# id(column) -> (weak reference to it, its pieces). A morsel asks for a few thousand
# rows of a column, and to look at 100 pieces takes as long as to read them.
_PIECES: dict[int, tuple[weakref.ref[pa.ChunkedArray], Pieces]] = {}
# Rows that one thread takes, of numbers and of texts.
_TAKE_ROWS = 1 << 18
# A column larger than the cache is worth threads for fewer rows: each waits for memory.
_BIG_SOURCE = 16 << 20  # bytes
_TAKE_ROWS_OF_BIG = 20_000
# Fewer rows Arrow takes as fast from one chunk with missing values.
_TAKE_MIN_ROWS = 2_000
_TAKE_TEXTS = 1 << 15
_TEXT_OFFSETS: dict[pa.DataType, np.dtype[np.signedinteger]] = {
    pa.string(): np.dtype(np.int32),
    pa.binary(): np.dtype(np.int32),
    pa.large_string(): np.dtype(np.int64),
    pa.large_binary(): np.dtype(np.int64),
}


def _pieces_of(chunks: list[pa.Array], typ: pa.DataType) -> Pieces:
    parts, data = [], []
    for chunk in chunks:
        if len(chunk):
            valid, values, *texts = chunk.buffers()
            valid = valid if chunk.null_count else None
            parts.append((values, valid, chunk.offset, len(chunk)))
            data.extend(texts)
    if typ in _TEXT_OFFSETS:
        return Pieces(_TEXT_OFFSETS[typ].itemsize, parts, data)
    return Pieces(typ.bit_width // 8, parts)


def _pieces(arr: pa.ChunkedArray) -> Pieces:
    known = _PIECES.get(id(arr))
    if known is not None and known[0]() is arr:
        return known[1]
    made = _pieces_of(arr.chunks, arr.type)
    weakref.finalize(arr, _PIECES.pop, id(arr), None)
    _PIECES[id(arr)] = weakref.ref(arr), made
    return made


def pieces_of_numbers(arr: pa.ChunkedArray | pa.Array) -> Pieces:
    """The buffers of a column of numbers, for ``Pieces.take``."""
    if isinstance(arr, pa.ChunkedArray):
        return _pieces(arr)
    return _pieces_of([arr], arr.type)


def _on_threads[T](fn: Callable[[int], T], items: range) -> list[T]:
    if len(items) < 2 or on_elementwise_thread() or thread_count() < 2:
        return [fn(item) for item in items]
    return list(elementwise_pool().map(fn, items))


def worth_taking(arr: pa.ChunkedArray | pa.Array, n: int) -> bool:
    """Whether ``take_numbers`` is faster than Arrow for ``n`` rows of an array in one
    piece: Arrow goes over missing values one by one, and has one thread."""
    if n < _TAKE_MIN_ROWS or not _fixed_width(arr.type):
        return False
    return bool(arr.null_count) or (
        _rows_for_a_thread(arr, n) < n and not on_elementwise_thread()
    )


def _rows_for_a_thread(arr: pa.ChunkedArray | pa.Array, n: int) -> int:
    if n == 0 or n >= _TAKE_ROWS or len(arr) * (arr.type.bit_width // 8) < _BIG_SOURCE:
        return _TAKE_ROWS
    # (whole bytes of the bits that tell which values are missing)
    return -(-n // threads_for(n, _TAKE_ROWS_OF_BIG) // 8) * 8


def take_numbers[A: (pa.Array, pa.ChunkedArray)](arr: A, rows: np.ndarray) -> A | None:
    """The numbers, dates or times at the int64 ``rows`` of ``arr``, whose chunks are
    read in place; -1 is a missing value. None for other types and other rows that are
    not in the column."""
    if not _fixed_width(arr.type):
        return None
    pieces = pieces_of_numbers(arr)
    n, width = len(rows), arr.type.bit_width // 8
    rows = np.ascontiguousarray(rows)
    values = np.empty(n * width, dtype=np.uint8)
    valid = np.empty((n + 7) // 8, dtype=np.uint8)
    step = _rows_for_a_thread(arr, n)

    def take(lo: int) -> int:
        hi = min(lo + step, n)
        return pieces.take(
            rows[lo:hi], values[lo * width : hi * width], valid[lo // 8 : (hi + 7) // 8]
        )

    missing = _on_threads(take, range(0, n, step))
    if -1 in missing:
        return None
    gaps = sum(missing)
    buffers = [pa.py_buffer(valid) if gaps else None, pa.py_buffer(values)]
    taken = pa.Array.from_buffers(arr.type, n, buffers, null_count=gaps)
    return taken if isinstance(arr, pa.Array) else pa.chunked_array([taken])


def takes_texts(arr: pa.ChunkedArray | pa.Array) -> bool:
    """Whether ``take_texts`` is for the type of ``arr``."""
    return arr.type in _TEXT_OFFSETS


def worth_threads(n: int) -> bool:
    """Whether ``take_texts`` shares ``n`` rows among threads, if it is called here.
    (On one thread Arrow is as fast on an array in one piece.)"""
    return n >= 2 * _TAKE_TEXTS and thread_count() > 1 and not on_elementwise_thread()


def take_texts(arr: pa.ChunkedArray | pa.Array, rows: np.ndarray) -> pa.Array | None:
    """The texts at the int64 ``rows`` of ``arr`` (``takes_texts``), read and written
    in place by all threads; -1 is a missing value. None for other rows that are not in
    the column and for more bytes than the type can hold."""
    if isinstance(arr, pa.ChunkedArray):
        pieces = _pieces(arr)
    else:
        pieces = _pieces_of([arr], arr.type)
    n, offset = len(rows), _TEXT_OFFSETS[arr.type]
    rows = np.ascontiguousarray(rows)
    places = np.empty(n, dtype=np.int64)
    ends = np.empty(n + 1, dtype=offset)
    ends[0] = 0
    valid = np.empty((n + 7) // 8, dtype=np.uint8)

    def find(lo: int) -> tuple[int, int]:
        hi = min(lo + _TAKE_TEXTS, n)
        return pieces.find_texts(
            rows[lo:hi],
            places[lo:hi],
            ends[lo + 1 : hi + 1],
            valid[lo // 8 : (hi + 7) // 8],
        )

    found = _on_threads(find, range(0, n, _TAKE_TEXTS))
    size = sum(part[0] for part in found)
    if any(part[1] < 0 for part in found) or size > np.iinfo(offset).max:
        return None
    starts = _starts([part[0] for part in found])
    data = np.empty(size, dtype=np.uint8)

    def copy(lo: int) -> None:
        hi = min(lo + _TAKE_TEXTS, n)
        start = starts[lo // _TAKE_TEXTS]
        pieces.copy_texts(places[lo:hi], ends[lo + 1 : hi + 1], start, data)

    _on_threads(copy, range(0, n, _TAKE_TEXTS))
    gaps = sum(part[1] for part in found)
    buffers = [valid if gaps else None, ends, data]
    return pa.Array.from_buffers(
        arr.type,
        n,
        [None if part is None else pa.py_buffer(part) for part in buffers],
        null_count=gaps,
    )
