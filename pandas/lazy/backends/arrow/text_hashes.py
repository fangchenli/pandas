"""Hashes of the texts of an Arrow column, read where they lie."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa

if TYPE_CHECKING:
    from pandas.lazy.backends.types import PyArrowArray


def text_hashes(texts: PyArrowArray, rows: np.ndarray | None = None) -> np.ndarray:
    """A 64-bit hash of each text of a ``large_string`` column that is not missing, or
    of those at ``rows``, which are in order."""
    from pandas._libs.lazy_groupby import hash_string_col_rows

    n = len(texts) if rows is None else len(rows)
    hashes, others = np.empty((2, n), dtype=np.uint64)
    present = start = low = 0
    for chunk in texts.chunks if isinstance(texts, pa.ChunkedArray) else [texts]:
        start, begin = start + len(chunk), start
        if rows is None:
            at = np.arange(chunk.offset, chunk.offset + len(chunk))
        else:
            low, first = int(np.searchsorted(rows, start)), low
            at = rows[first:low] + (chunk.offset - begin)
        if not len(at):
            continue
        valid, offsets, data = chunk.buffers()
        if chunk.null_count:
            bits = np.frombuffer(valid, np.uint8)
            at = at[(bits[at >> 3] >> (at & 7)) & 1 == 1]
        end = present + len(at)
        hash_string_col_rows(
            np.frombuffer(offsets, np.int64),
            np.frombuffer(data or b"", np.uint8),
            at,
            hashes[present:end],
            others[present:end],
            True,
            0,
            len(at),
        )
        present = end
    return hashes[:present]
