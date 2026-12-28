"""
Rows of a file kept by the keys of the tables it is joined to.

Most joins keep few rows of a large file: TPC-DS joins its sales to the days of a month
or the items of a brand. The small tables are read first, and the threads that read the
file look the keys up as they decode them (``engine/key_filters.py`` says which). A row
group whose statistics rule out every key is not read at all.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa

from pandas.lazy.backends.join_keys import (
    int_values,
    is_number_key,
    whole_keys,
)
from pandas.lazy.backends.numpy.join import KeyMembers

if TYPE_CHECKING:
    import pyarrow.parquet as pq

    from pandas.lazy.backends.types import ArrayLike

# The most values between the least and the greatest key (a byte each)
_MOST_SPAN = 1 << 26


@dataclass(frozen=True, eq=False)
class KeyFilter:
    """Keeps the rows of a file whose whole number in ``column`` is among ``members``
    (the others have no match in a join)."""

    column: str
    members: KeyMembers

    @classmethod
    def of(cls, column: str, keys: ArrayLike) -> KeyFilter | None:
        """That for the join keys ``keys``; None if they are not whole numbers, or
        too far apart."""
        if not is_number_key(keys):
            return None
        whole = whole_keys(keys)
        if whole is None:
            return None
        missing = 0 if isinstance(whole, np.ndarray) else whole.null_count
        if missing:
            assert not isinstance(whole, np.ndarray)
            whole = whole.drop_null()
        members: KeyMembers | None = KeyMembers(0, 0)
        if len(whole):
            members = KeyMembers.of(int_values(whole, 0), _MOST_SPAN)
        if members is None:
            return None
        members.missing = missing > 0
        return cls(column, members)

    def share(self, low: float, high: float) -> float:
        """The share of the whole numbers from ``low`` to ``high`` that are keys."""
        return int(np.count_nonzero(self._between(low, high))) / (high - low + 1)

    def _between(self, low: float, high: float) -> np.ndarray:
        """Whether each whole number from ``low`` to ``high`` is a key (without those
        below the least key and above the greatest)."""
        table, start = self.members.table, self.members.low
        first = min(max(low - start, 0), len(table))
        last = min(max(high - start + 1, 0), len(table))
        return table[int(first) : int(last)].view(bool)

    def rules_out(self, column: pq.ColumnChunkMetaData) -> bool:
        """Whether the statistics of a row group tell that none of its rows is kept."""
        stats = column.statistics
        if stats is None or not stats.has_min_max:
            return False
        if self.members.missing and (
            # (that of a column of floats does not count the NaNs)
            column.physical_type == "DOUBLE"
            or not stats.has_null_count
            or stats.null_count
        ):
            return False
        return not self._between(stats.min, stats.max).any()

    def mask(self, column: pa.ChunkedArray) -> np.ndarray:
        """The rows kept, as a mask. (Of floats that are not whole some more: the join
        leaves them out.)"""
        from pandas._libs.lazy_join import dense_member_chunk
        from pandas._libs.lazy_pieces import fill_missing

        out = np.empty(len(column), dtype=np.uint8)
        members, start = self.members, 0
        for chunk in column.chunks:
            n = len(chunk)
            if not n:
                continue
            place = out[start : start + n]
            valid, data = chunk.buffers()
            # (what is where a value is missing does not matter)
            values = np.frombuffer(
                data,
                chunk.type.to_pandas_dtype(),
                n,
                chunk.offset * chunk.type.bit_width // 8,
            )
            with np.errstate(invalid="ignore"):
                keys = values.astype(np.int64, copy=False)
            dense_member_chunk(keys, 0, n, members.low, members.table, place)
            if members.missing and values.dtype.kind == "f":
                place[np.isnan(values)] = 1
            if chunk.null_count:
                bits = np.frombuffer(valid, np.uint8)
                fill_missing(bits, chunk.offset, place, members.missing)
            start += n
        return out.view(bool)


def takes_key_filters(kind: pa.DataType) -> bool:
    """Whether a file's column of the type ``kind`` can have a ``KeyFilter``."""
    return kind in (pa.int64(), pa.int32(), pa.float64())
