"""
Dictionary-encoding cache for string aggregation keys.

acero hash-aggregates dictionary keys ~5x faster than raw strings
(13 ms vs 67 ms at 10M rows), but dictionary-encoding costs ~84 ms —
losing for a single query, winning from the second on. This cache
amortizes the encode across queries against the same source column.

Safety rests on Arrow immutability: a ``pa.ChunkedArray`` /
``pa.Array`` never changes after construction, so an identity-keyed
entry can never serve stale data. Entries hold a strong reference to
the source array, which both keeps the dictionary's parent alive and
prevents ``id()`` reuse; the cache is a small bounded LRU so the
strong references cannot grow unboundedly.

Policy: encode on the SECOND occurrence of the same key array at or
above MIN_ENCODE_ROWS. One-shot queries never pay the encode; repeated
workloads (dashboards, notebooks re-running cells, benchmark loops)
hit the fast path from the second query on.
"""

from __future__ import annotations

from collections import OrderedDict
import threading
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.compute as pc

from pandas.lazy.cost import MIN_ENCODE_ROWS

if TYPE_CHECKING:
    from pandas.lazy.backends.types import PyArrowArray


MAX_ENTRIES = 32

# Identity is keyed on BUFFER ADDRESSES, not Python object identity:
# pa.Table.column() returns a fresh Python wrapper per call around the
# same immutable C++ buffers, so id() differs across queries while the
# data is provably identical. A buffer address cannot be recycled while
# an entry pins its source array. Every chunk's offset, length and buffer
# addresses are in the key: two slices of one array share their buffers,
# and two chunked arrays can share their first chunk.
_Key = tuple[tuple[int, ...], ...]
_cache: OrderedDict[_Key, tuple[object, object]] = OrderedDict()
_seen: OrderedDict[_Key, object] = OrderedDict()
# (queries collected on several threads at once share the cache)
_lock = threading.Lock()


def _identity_key(arr: PyArrowArray) -> _Key | None:
    chunks = arr.chunks if isinstance(arr, pa.ChunkedArray) else [arr]
    if not len(arr):
        return None
    return tuple(
        (
            chunk.offset,
            len(chunk),
            *(0 if b is None else b.address for b in chunk.buffers()),
        )
        for chunk in chunks
    )


def maybe_dictionary_encode(arr: PyArrowArray) -> pa.ChunkedArray:
    """Return a dictionary-encoded version of a string key array when
    the cache policy says it pays; otherwise return ``arr`` unchanged.
    """
    if not isinstance(arr, (pa.Array, pa.ChunkedArray)):
        return arr
    if not (pa.types.is_string(arr.type) or pa.types.is_large_string(arr.type)):
        return arr
    if pa.types.is_dictionary(arr.type):
        return arr
    if len(arr) < MIN_ENCODE_ROWS:
        return arr
    if isinstance(arr, pa.ChunkedArray) and arr.num_chunks == 0:
        return arr

    key = _identity_key(arr)
    if key is None:
        return arr

    with _lock:
        hit = _cache.get(key)
        if hit is not None:
            _cache.move_to_end(key)
            return hit[1]
        if key not in _seen:
            # First occurrence: register the candidate, pinning the source
            # so the buffer addresses stay valid for the identity check.
            _seen[key] = arr
            while len(_seen) > MAX_ENTRIES:
                _seen.popitem(last=False)
            return arr

    # Second occurrence: encode and cache.
    encoded = pc.dictionary_encode(arr)
    with _lock:
        source = _seen.pop(key, arr)
        _cache[key] = (source, encoded)
        while len(_cache) > MAX_ENTRIES:
            _cache.popitem(last=False)
    return encoded


def cache_stats() -> dict[str, int]:
    """Introspection for tests and diagnostics."""
    with _lock:
        return {"encoded": len(_cache), "candidates": len(_seen)}


def clear_cache() -> None:
    with _lock:
        _cache.clear()
        _seen.clear()
