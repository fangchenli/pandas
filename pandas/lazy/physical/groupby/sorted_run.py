"""
A streamed group-by whose input comes in the order of its first key, as a
table is often written (TPC-H's line items by order).

The groups of a batch then end with it, except those of its last key, which
the next batch may go on with. So the rows, or partial tables, are cut there
into pieces that hold whole groups, in first-appearance order: each is
finished on its own, and past the budget they are written one after the
other, with no split by the hash of the keys and no order to restore.
"""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
)

import numpy as np

from pandas.lazy.backends.types import n_rows
from pandas.lazy.physical.base import concat_batches

if TYPE_CHECKING:
    from collections.abc import Callable

    from pandas.lazy.backends.types import (
        ArrayDict,
        ArrayLike,
    )

# A key with more rows than this, and none beside it in a batch, ends the run:
# they would be held, and joined to each batch, until the next key
_LONG_KEY = 1 << 17


def _ordered_key(arr: ArrayLike) -> np.ndarray | None:
    """The key ``arr`` as integers when its values never go down."""
    if not isinstance(arr, np.ndarray) or arr.dtype.kind not in "iumM":
        return None
    key = arr.view(np.int64) if arr.dtype.kind in "mM" else arr
    return key if (key[1:] >= key[:-1]).all() else None


class SortedRun:
    """The cuts of one such input. ``merge`` makes the partial tables of some
    of the same groups one; None when input rows are held."""

    def __init__(
        self, key: str, merge: Callable[[list[ArrayDict]], ArrayDict] | None
    ) -> None:
        self.key = key
        self.merge = merge
        # the rows of the last key so far, whose groups may go on
        self.rest: ArrayDict | None = None

    def cut(self, arrays: ArrayDict) -> ArrayDict | None:
        """The rows of ``arrays``, and those left before, whose groups are
        complete (maybe none); None when ``arrays`` is not in order, which
        then changes nothing here."""
        key = _ordered_key(arrays[self.key])
        if key is None:
            return None
        if not len(key):
            return arrays
        if self.rest is not None:
            last = _ordered_key(self.rest[self.key])
            assert last is not None
            if key[0] < last[-1]:
                return None
            joined = self._go_on(
                self.rest, arrays, int(np.searchsorted(key, last[-1], "right"))
            )
            key = _ordered_key(joined[self.key])
            assert key is not None
            arrays = joined
        at = int(np.searchsorted(key, key[-1], "left"))
        if not at and len(key) > _LONG_KEY:
            return None
        self.rest = _rows(arrays, at, len(key))
        return _rows(arrays, 0, at)

    def _go_on(self, rest: ArrayDict, arrays: ArrayDict, n: int) -> ArrayDict:
        """``rest`` and ``arrays``, whose first ``n`` rows have the same key."""
        if self.merge is None or not n:
            return concat_batches([rest, arrays], None)
        same = self.merge([rest, _rows(arrays, 0, n)])
        return concat_batches([same, _rows(arrays, n, n_rows(arrays))], None)


def _rows(arrays: ArrayDict, lo: int, hi: int) -> ArrayDict:
    return {name: arr[lo:hi] for name, arr in arrays.items()}
