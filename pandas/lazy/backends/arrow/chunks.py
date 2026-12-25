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

import numpy as np
import pyarrow as pa

from pandas.lazy.threads import (
    shared_pool,
    thread_count,
)

# Below this many bytes one thread copies as fast.
_PARALLEL_MIN_BYTES = 64 << 20


def _one_dictionary(arr: pa.ChunkedArray) -> pa.Array:
    """``arr`` with one dictionary, under wider codes where its type has too
    few: files of a categorical may each have values that fit into 8 bits and
    have more than that together."""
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
    pool = shared_pool("lazy-chunks")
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
        valid[rows[i] : rows[i] + len(ch)] = ch.is_valid().to_numpy(
            zero_copy_only=False
        )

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
