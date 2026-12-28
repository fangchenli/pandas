"""Texts written from their codes: what an Arrow dictionary array of text stands for.

Arrow's ``take`` appends one text after the other to a builder. Here the size of the
texts is added up first, so threads can write them straight to their place in the
result.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas._libs.lazy_string import (
    size_of_codes,
    texts_of_codes,
)

from pandas.lazy.threads import (
    on_engine_thread,
    shared_pool,
    thread_count,
)

# Rows that a thread writes at once
_ROWS = 1 << 18

# Bytes of a dictionary that is copied
_SMALL_DICTIONARY = 1 << 16

_ALL = np.empty(0, dtype=np.uint8)


@dataclass
class _Piece:
    """Codes that one thread writes, with the texts they stand for."""

    offsets: np.ndarray
    data: np.ndarray
    codes: np.ndarray
    valid: np.ndarray
    row: int


def _dictionary(texts: pa.Array) -> tuple[np.ndarray, np.ndarray]:
    """The offsets and bytes of ``texts``; those of a small one with some room after
    the last text, which most codes may stand for (see ``texts_of_codes``)."""
    texts = texts.cast(pa.large_string())
    _, places, buffer = texts.buffers()
    n = len(texts)
    if places is None or not n:
        return np.zeros(1, dtype=np.int64), _ALL
    offsets = np.frombuffer(places, np.int64)[texts.offset : texts.offset + n + 1]
    data = _ALL if buffer is None else np.frombuffer(buffer, np.uint8)
    if offsets[-1] - offsets[0] < _SMALL_DICTIONARY:
        data = np.append(data[offsets[0] : offsets[-1]], np.zeros(16, dtype=np.uint8))
        offsets = offsets - offsets[0]
    return offsets, data


def _pieces(chunks: list[pa.DictionaryArray]) -> list[_Piece]:
    out = []
    row = 0
    for chunk in chunks:
        indices = chunk.indices
        valid = _ALL
        if chunk.dictionary.null_count:
            # (a code may stand for a missing text)
            indices = pc.if_else(
                pc.take(pc.is_valid(chunk.dictionary), indices), indices, None
            )
        if indices.null_count:
            valid = np.asarray(indices.is_valid()).view(np.uint8)
            indices = indices.fill_null(0)
        codes = indices.cast(pa.int32()).to_numpy()
        offsets, data = _dictionary(chunk.dictionary)
        for i in range(0, len(codes), _ROWS):
            rows = slice(i, i + _ROWS)
            out.append(_Piece(offsets, data, codes[rows], valid[rows], row + i))
        row += len(codes)
    return out


def texts_of(chunks: list[pa.DictionaryArray]) -> pa.Array:
    """The texts that ``chunks`` stand for, one after the other, as one array of large
    strings. (Their dictionaries may differ.)"""
    pieces = _pieces(chunks)
    n = sum(map(len, chunks))
    run = map
    if n > _ROWS and thread_count() > 1 and not on_engine_thread():
        run = shared_pool("lazy-chunks", takes_turns=True).map  # type: ignore[assignment]
    sizes = list(run(lambda p: size_of_codes(p.offsets, p.codes, p.valid), pieces))
    ends = np.cumsum([0, *sizes]).tolist()
    offsets = np.empty(n + 1, dtype=np.int64)
    offsets[n] = ends[-1]
    data = np.empty(ends[-1], dtype=np.uint8)
    valid = None
    if any(len(piece.valid) for piece in pieces):
        valid = np.ones(n, dtype=np.uint8)

    def write(piece: _Piece, start: int, stop: int) -> None:
        rows = slice(piece.row, piece.row + len(piece.codes))
        texts_of_codes(
            piece.offsets,
            piece.data,
            piece.codes,
            piece.valid,
            offsets[rows],
            data,
            start,
            stop,
        )
        if valid is not None and len(piece.valid):
            valid[rows] = piece.valid

    for _ in run(write, pieces, ends[:-1], ends[1:]):
        pass
    bits = None if valid is None else np.packbits(valid, bitorder="little")
    return pa.Array.from_buffers(
        pa.large_string(),
        n,
        [
            None if bits is None else pa.py_buffer(bits),
            *map(pa.py_buffer, (offsets, data)),
        ],
    )
