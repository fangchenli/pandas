"""
Row pairs of a join: the keys they are found by, made comparable, and the rows
without a match.
"""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    cast,
)

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas.lazy import (
    engine_entry,
    threads,
)
from pandas.lazy.backends.join_keys import (
    as_i8,
    int_values,
    is_i64_key,
    key_packing,
    packed_keys,
    paired_keys,
)
from pandas.lazy.backends.numpy.join import (
    dense_unique_join,
    inner_join_indexers_i8,
    key_member_mask,
)
from pandas.lazy.backends.numpy.slices import (
    joined,
    nonzero_rows,
)
from pandas.lazy.backends.numpy.sort import stable_argsort
from pandas.lazy.backends.numpy.words import (
    int_range,
    shared_words,
)
from pandas.lazy.physical.gather import (
    chunks_of,
    is_arrow,
    parallel_index,
    stable_row_order,
    take_column,
)
from pandas.lazy.threads import (
    in_parts,
    on_threads,
)

if TYPE_CHECKING:
    from pandas.api.extensions import ExtensionArray
    from pandas.lazy.backends.join_keys import Packing
    from pandas.lazy.backends.types import (
        ArrayDict,
        ArrayLike,
        PyArrowArray,
    )


def _without_missing_keys(
    left: list[PyArrowArray], right: list[PyArrowArray]
) -> tuple[pa.Table, pa.Table]:
    """The key columns of two tables such that missing keys match each other,
    which Arrow's joins never let them do: with a key of both sides that has
    any goes a column that tells which, and they get some one value."""
    columns: tuple[ArrayDict, ArrayDict] = ({}, {})
    for i, keys in enumerate(zip(left, right, strict=True)):
        filled = keys
        if all(key.null_count for key in keys):
            present = [key for key in keys if key.null_count < len(key)]
            value = pc.drop_null(present[0])[0] if present else None
            for out, key in zip(columns, keys, strict=True):
                out[f"missing{i}"] = pc.is_null(key)
            if value is None:
                continue
            filled = tuple(pc.fill_null(key, value) for key in keys)
        for out, key in zip(columns, filled, strict=True):
            out[f"key{i}"] = key
    return pa.table(columns[0]), pa.table(columns[1])


def _dense_membership_keep(
    left: ArrayLike, right: ArrayLike, semi: bool
) -> np.ndarray | None:
    """Positions of ``left`` whose value is (semi) / is not (anti) in
    ``right``, through a byte table over ``right``'s value range; None
    unless both are NumPy integer arrays and that range is small next to
    the inputs."""
    if not (
        isinstance(left, np.ndarray)
        and isinstance(right, np.ndarray)
        and left.dtype.kind in "iu"
        and right.dtype.kind in "iu"
    ):
        return None
    n = len(left)
    if len(right) == 0:
        return np.empty(0, dtype=np.intp) if semi else np.arange(n, dtype=np.intp)
    if n == 0:
        return np.empty(0, dtype=np.intp)
    # A byte table over the build side's value range, probed by row slices
    # on the join pool, then the kept positions by row slices as well (q4:
    # 6M lineitem keys against 57K orders, 17 ms when min/max, the bitmap
    # gather and flatnonzero each ran on one core).

    max_span = max(4 * (n + len(right)), 1 << 16)
    member = key_member_mask(left, right, max_span)
    if member is None:
        # a stray build value far from the rest: only the build values
        # inside the probe's own range can match
        lmin, lmax = left.min(), left.max()
        inside = right[(right >= lmin) & (right <= lmax)]
        if len(inside) == 0:
            member = np.zeros(n, dtype=bool)
        else:
            member = key_member_mask(left, inside, max_span)
            if member is None:
                return None
    if not semi:
        np.logical_not(member, out=member)
    return nonzero_rows(member)


def _membership_keep(left: np.ndarray, right: np.ndarray, semi: bool) -> np.ndarray:
    """``_dense_membership_keep`` of int64 keys in any range, by a hash table."""
    from pandas._libs.lazy_morsel import probe_unique

    # (a repeated key has one slot, like the others)
    slots = engine_entry.hash_build(as_i8(right))[0]
    left = as_i8(left)

    def part(lo: int, hi: int) -> np.ndarray:
        kept = np.empty(hi - lo, dtype=np.intp)
        rows, *unread = np.empty((3, threads.SLICE_ROWS), dtype=np.intp)
        n_kept = 0
        for at in range(lo, hi, threads.SLICE_ROWS):
            n = min(threads.SLICE_ROWS, hi - at)
            found = rows[: probe_unique(left, None, at, n, slots, rows, *unread)]
            if not semi:
                alone = np.ones(n, dtype=bool)
                alone[found - at] = False
                found = np.flatnonzero(alone) + at
            kept[n_kept : n_kept + len(found)] = found
            n_kept += len(found)
        return kept[:n_kept]

    return joined(in_parts(len(left), part, _PROBED_ON_THREADS_MIN_ROWS))


# Keys looked up in a hash table by several threads, from so many on
_PROBED_ON_THREADS_MIN_ROWS = 100_000


def same_type(a: ArrayLike, b: ArrayLike) -> bool:
    """Whether two columns have one dtype, in the same storage."""
    return getattr(a, "dtype", None) == getattr(b, "dtype", None) and (
        getattr(a, "type", None) == getattr(b, "type", None)
    )


def _one_key(
    left: list[ArrayLike], right: list[ArrayLike]
) -> tuple[np.ndarray, np.ndarray] | None:
    """The key columns of two tables with rows as one int64 column each.

    One pair of NumPy keys passes through. Two are packed over the range of
    both sides, so a side's distinct keys stay distinct. What does not fit,
    and the other kinds, are numbered by one side's keys, -1 for any that it
    does not have."""
    pairs = [
        (a, b) for a, b in zip(left, right, strict=True) if not _one_value(a, b)
    ] or [(left[0], right[0])]
    left, right = [a for a, _ in pairs], [b for _, b in pairs]
    if len(left) == 1 and is_i64_key(left[0]) and is_i64_key(right[0]):
        return as_i8(left[0]), as_i8(right[0])
    if len(left) == 2 and all(map(is_i64_key, [*left, *right])):
        cols = cast("list[np.ndarray]", left), cast("list[np.ndarray]", right)
        packing = _shared_packing(*cols)
        if packing is not None:
            return packed_keys(cols[0], packing), packed_keys(cols[1], packing)
    if len(left) > 2:
        words = shared_words(left, right)
        if words is not None:
            return words
    return paired_keys(left, right)


def _one_value(a: ArrayLike, b: ArrayLike) -> bool:
    """Whether whole numbers are the same one in all rows of two tables."""
    if not (is_i64_key(a) and is_i64_key(b) and len(a) and len(b) and a[0] == b[0]):
        return False
    ends = int_range(a)
    return ends[0] == ends[1] and ends == int_range(b)


def _shared_packing(left: list[np.ndarray], right: list[np.ndarray]) -> Packing | None:
    """``key_packing`` of two key columns over the rows of both tables."""
    first, second = (
        np.array([*int_range(a), *int_range(b)])
        for a, b in zip(left, right, strict=True)
    )
    return key_packing(first, second)


def inner_pairs(
    left: np.ndarray,
    right: np.ndarray,
    info: dict[str, bool] | None = None,
    keep_order: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """The row pairs of an inner join on int64 keys, left rows in order and
    each one's matches in the right's order, as ``pd.merge`` has them; in any
    order without ``keep_order``. ``info`` as in ``inner_join_indexers_i8``."""
    large = len(right) > 4 * len(left)
    if large and len(right) <= 8 * len(left):
        # A large right side with unique, dense keys (a primary key such
        # as o_orderkey) still builds cheaply as a position array, and the
        # natural direction needs no order-restoring sort. Only up to 8x:
        # past that the hash build on the small left wins (q3, q5).
        dense = dense_unique_join(left, right)
        if dense is not None:
            if info is not None:
                info["right_unique"] = True
            return dense
    if not keep_order and len(left) <= 8 * len(right):
        # a unique, dense left key (q5's customer keys) builds a position
        # array and the right side probes it, skipping the hash build over
        # the duplicated right keys. Also when the left is the larger side
        # (q10: 150K customers against 57K filtered orders, 6 ms hashed and
        # 0.2 ms this way).
        swapped = dense_unique_join(right, left)
        if swapped is not None:
            right_rows, left_rows = swapped
            return left_rows, right_rows
    if not large:
        return inner_join_indexers_i8(left, right, info=info)
    # Right side much larger: build on the (small) left and probe with the
    # right, then restore the order of the left.
    right_rows, left_rows = inner_join_indexers_i8(right, left)
    if keep_order:
        order = stable_row_order(left_rows, len(left))
        left_rows, right_rows = left_rows[order], right_rows[order]
    return left_rows, right_rows


def with_unmatched(
    left_rows: np.ndarray, right_rows: np.ndarray, n_left: int
) -> tuple[np.ndarray | None, np.ndarray]:
    """The row pairs of a left join from those of the inner join, left rows in order:
    each of the ``n_left`` left rows without a match at its place, with right row -1.
    None for the left rows when they are all rows, each once."""
    from pandas._libs.lazy_rows import (
        distinct_in_order,
        left_join_rows,
    )

    left_rows, right_rows = (
        np.ascontiguousarray(rows, dtype=np.int64) for rows in (left_rows, right_rows)
    )

    def count(lo: int, hi: int) -> tuple[int, int, int, int, int]:
        first, last = np.searchsorted(left_rows, (lo, hi)).tolist()
        alone = hi - lo - distinct_in_order(left_rows, first, last)
        return lo, hi, first, last, last - first + alone

    parts = in_parts(n_left, count, threads.SLICED_MIN_ROWS)
    ends = np.cumsum([part[-1] for part in parts]).tolist()
    n = ends[-1]
    once = n == n_left
    if n == len(left_rows):  # each left row has a match
        return None if once else left_rows, right_rows
    of_left = np.empty(0 if once else n, dtype=np.int64)
    of_right = np.empty(n, dtype=np.int64)

    def fill(at: tuple[tuple[int, int, int, int, int], int]) -> None:
        (lo, hi, first, last, rows), end = at
        here = slice(end - rows, end)
        left_join_rows(
            left_rows, right_rows, first, last, lo, hi, of_left[here], of_right[here]
        )

    on_threads(fill, zip(parts, ends, strict=True))
    return None if once else of_left, of_right


def _order_by(keys: list[np.ndarray]) -> np.ndarray:
    """The stable order of rows by ``keys``, the first the most telling."""
    order = None
    while keys:
        key = keys.pop()
        packing = key_packing(keys[-1], key) if keys else None
        if packing is not None:
            keys[-1] = packed_keys([keys[-1], key], packing)
            continue
        if order is None:
            order = stable_argsort(key)
        else:
            order = parallel_index(order, stable_argsort(parallel_index(key, order)))
    assert order is not None
    return order


def _from_either(
    left: ArrayLike, left_rows: np.ndarray, right: ArrayLike, right_rows: np.ndarray
) -> ArrayLike:
    """A key column of an outer join: ``left`` at ``left_rows``, ``right`` at
    ``right_rows`` where that is -1."""
    there = left_rows >= 0
    if isinstance(left, np.ndarray) and isinstance(right, np.ndarray):
        out = np.empty(len(left_rows), dtype=left.dtype)
        out[there] = parallel_index(left, left_rows[there])
        out[~there] = parallel_index(right, right_rows[~there])
        return out
    assert not isinstance(left, np.ndarray) and not isinstance(right, np.ndarray)
    both = pa.chunked_array([*chunks_of(left), *chunks_of(right)], type=left.type)
    rows = np.where(there, left_rows, right_rows + len(left))
    return take_column(both, rows)


_UNITS = ("s", "ms", "us", "ns")


def _bool_or_time(key: ArrayLike, other: ArrayLike) -> PyArrowArray | None:
    """A key of booleans, times or durations as an Arrow array, else None."""
    types = pa.types
    if isinstance(key, np.ndarray):
        if key.dtype == object:
            # (times with a zone are Timestamp objects in the engine)
            if isinstance(other, np.ndarray) or not types.is_timestamp(other.type):
                return None
            import pandas as pd

            key = pd.array(key)
        if getattr(key.dtype, "kind", "") not in ("b", "m", "M"):
            return None
        key = pa.array(key, from_pandas=True)
    of = key.type
    known = types.is_boolean(of) or types.is_timestamp(of) or types.is_duration(of)
    return key if known else None


def in_one_storage(left: ArrayLike, right: ArrayLike) -> tuple[ArrayLike, ArrayLike]:
    """A pair of keys as Arrow arrays of one type if they are booleans or times in
    different storage or units (which pandas and Arrow refuse to join, or never
    find equal); other keys as they are."""
    if not (is_arrow(left) or is_arrow(right)):
        return left, right
    a, b = _bool_or_time(left, right), _bool_or_time(right, left)
    if a is None or b is None:
        return left, right
    if a.type != b.type and not pa.types.is_boolean(a.type):
        if type(a.type) is not type(b.type) or (
            pa.types.is_timestamp(a.type) and (a.type.tz is None) != (b.type.tz is None)
        ):
            return left, right
        finer = max(a.type, b.type, key=lambda t: _UNITS.index(t.unit))
        try:
            return a.cast(finer), b.cast(finer)
        except pa.ArrowInvalid:
            pass  # (a time that the finer unit cannot hold)
    return a, b


def values_of_pair(left: ArrayLike, right: ArrayLike) -> tuple[ArrayLike, ArrayLike]:
    """A pair of keys, of Arrow categoricals the values if their types differ or have
    no category. A side without any value gets the type of the other."""
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        return left, right
    kinds = [
        key.type.value_type if pa.types.is_dictionary(key.type) else key.type
        for key in (left, right)
    ]
    if left.type == right.type and not pa.types.is_null(kinds[0]):
        return left, right
    a, b = left.cast(kinds[0]), right.cast(kinds[1])
    if kinds[0] != kinds[1]:
        if a.null_count == len(a):
            a = pa.nulls(len(a), kinds[1])
        elif b.null_count == len(b):
            b = pa.nulls(len(b), kinds[0])
    if pa.types.is_null(a.type) and pa.types.is_null(b.type):
        a, b = a.cast(pa.int8()), b.cast(pa.int8())
    return a, b


def in_storage_of(key: ArrayLike, joined: ArrayLike) -> ArrayLike:
    """``joined``, made of the times or booleans ``key`` by ``in_one_storage``, in the
    storage and type of ``key``."""
    if isinstance(joined, np.ndarray):
        return joined
    if not isinstance(key, np.ndarray):
        return joined.cast(key.type)
    if key.dtype.kind not in "mM":
        return joined
    return joined.to_numpy(zero_copy_only=False).astype(key.dtype)


def _masked_integers(arr: pa.Array | pa.ChunkedArray) -> ExtensionArray:
    """An Arrow integer column as a pandas nullable one (``pandas.array`` goes
    through floats when some are missing)."""
    from pandas.arrays import IntegerArray

    values = int_values(arr, 1).astype(arr.type.to_pandas_dtype(), copy=False)
    return IntegerArray(values, np.asarray(arr.is_null()))
