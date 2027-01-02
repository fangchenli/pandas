"""Which worker each row goes to, and putting the received rows together."""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas._libs import lib
from pandas._libs.lazy_groupby import hash_string_col
from pandas._libs.lazy_rows import (
    float_hashes,
    rows_with_bits,
    set_key_bits,
)

from pandas.core.dtypes.common import (
    is_bool_dtype,
    is_datetime64_any_dtype,
    is_numeric_dtype,
)
from pandas.core.dtypes.dtypes import CategoricalDtype

import pandas as pd
from pandas import (
    DataFrame,
    RangeIndex,
)
from pandas.core.util.hashing import hash_array
from pandas.lazy.backends.convert import (
    extract_array,
    selection_to_numpy,
)
from pandas.lazy.backends.ledger import copied_to_numpy
from pandas.lazy.backends.types import (
    is_arrow,
    is_text,
)
from pandas.lazy.distributed.frames import together
from pandas.lazy.threads import shared_pool

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Hashable,
        Iterable,
        Sequence,
    )

    from pandas import Series
    from pandas.lazy.backends.types import ArrayLike

# nanoseconds per unit; 10**9 // _NS_PER[unit] is units per second
_NS_PER = {"s": 10**9, "ms": 10**6, "us": 10**3, "ns": 1}

_SPREAD = np.uint64(0x9E3779B97F4A7C15)
# rows that a thread takes at a time
SLICE = 1 << 17
# how many rows of a partition decide where the ranges end
_SAMPLE = 1024
_WEIGHT = "__sample_weight__"
# the hash of a missing value
_MISSING = np.uint64(0)


def in_order(frames: list[DataFrame], positions: tuple[str, ...]) -> DataFrame:
    """The rows of ``frames`` by their positions, or one frame after the
    other when they have none."""
    whole = together(frames)
    if not positions:
        return whole
    order = order_of([whole[name].to_numpy() for name in positions])
    return whole if order is None else taken(whole, order)


def order_of(positions: list[np.ndarray]) -> np.ndarray | None:
    """Which rows come one after the other, by their positions, or None when they
    are in that order."""
    if len(positions) == 1 and bool((positions[0][1:] >= positions[0][:-1]).all()):
        return None
    # stable, for the rows that share a position: they are on one worker
    return np.lexsort(positions[::-1])


def by_hash(
    frame: DataFrame, keys: tuple[str, ...], n: int, moved: DataFrame | None = None
) -> tuple[list[DataFrame], np.ndarray]:
    """The rows for each of ``n`` workers, in their order, and the worker that
    each row of ``frame`` goes to. Keys that a join or a group-by takes as
    equal go to the same one, whatever their types. With ``moved``, the same
    rows of it."""
    columns = [frame[key] for key in keys]
    worker = np.empty(len(frame), dtype=np.min_scalar_type(n - 1))

    def place(lo: int, hi: int) -> None:
        combined = _hashes(columns, lo, hi)
        # (the engine's tables are by the same hash: of the rows that it puts on one
        # worker, a remainder of it would leave most places in them empty)
        combined *= _SPREAD
        combined >>= np.uint64(32)
        worker[lo:hi] = combined % np.uint64(n)

    in_slices(place, len(frame))
    order, ends = _by_worker(worker, n)
    return _cut(frame if moved is None else moved, order, ends), worker


def _hashes(columns: list[Series], lo: int, hi: int) -> np.ndarray:
    """A hash of the keys in ``columns`` of each row from ``lo`` to ``hi``."""
    combined = np.zeros(hi - lo, dtype=np.uint64)
    for column in columns:
        combined *= np.uint64(1_000_003)
        combined += _hash_key(column.iloc[lo:hi])
    return combined


def _by_worker(worker: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """The rows of each worker, in their order, one worker after the other, and
    where those of each end."""

    def sort(lo: int, hi: int) -> tuple[np.ndarray, np.ndarray]:
        part = worker[lo:hi]
        # stable, and linear in the number of rows for so small a type
        return np.argsort(part, kind="stable"), np.bincount(part, minlength=n)

    runs = in_slices(sort, len(worker))
    counts = np.array([count for _, count in runs])
    ends = counts.sum(axis=0).cumsum()
    # where the rows of a worker in a slice go: after those of the slices before
    starts = ends - counts.sum(axis=0) + counts.cumsum(axis=0) - counts
    order = np.empty(len(worker), dtype=np.intp)

    def place(lo: int, hi: int) -> None:
        rows, count = runs[lo // SLICE]
        rows += lo
        at = 0
        for start, size in zip(starts[lo // SLICE], count, strict=True):
            order[start : start + size] = rows[at : at + size]
            at += size

    in_slices(place, len(worker))
    return order, ends


def _cut(rows: DataFrame, order: np.ndarray, ends: np.ndarray) -> list[DataFrame]:
    """``rows`` in ``order``, in one frame up to each of ``ends``."""
    shares = np.split(order, ends[:-1])

    def column(name: Hashable) -> Sequence[ArrayLike | Series]:
        values = rows[name]
        if isinstance(values.dtype, np.dtype):
            whole = np.split(values_at(values.to_numpy(), order), ends[:-1])
            if values.dtype != object:
                return whole
            # (a frame would make texts among them of another type)
            return [pd.Series(part, dtype=object, copy=False) for part in whole]
        return list(on_threads(values.array.take, shares))

    columns = {name: column(name) for name in rows.columns}
    result = []
    for i, share in enumerate(shares):
        parts = {name: parts[i] for name, parts in columns.items()}
        frame = DataFrame(parts, index=RangeIndex(len(share)), copy=False)
        frame.columns = rows.columns
        result.append(frame)
    return result


def taken(rows: DataFrame, order: np.ndarray) -> DataFrame:
    """``rows`` in ``order``, with new row labels."""
    return _cut(rows, order, np.array([len(order)]))[0]


def values_at(values: np.ndarray, order: np.ndarray) -> np.ndarray:
    """``values.take(order)``, on all threads."""
    out = np.empty(len(order), dtype=values.dtype)

    def take(lo: int, hi: int) -> None:
        # (every place exists; "raise" would take them into a buffer first)
        values.take(order[lo:hi], out=out[lo:hi], mode="clip")

    if len(values):
        in_slices(take, len(order))
    return out


def in_slices[T](work: Callable[[int, int], T], n: int) -> list[T]:
    """``work`` on rows ``lo`` to ``hi`` of ``n``, for slices of ``SLICE`` rows that
    stay in the processor's cache, on all threads."""
    starts = range(0, max(n, 1), SLICE)
    return list(on_threads(lambda lo: work(lo, min(lo + SLICE, n)), starts))


def on_threads[T, U](work: Callable[[T], U], of: Sequence[T]) -> Iterable[U]:
    if len(of) < 2:
        return map(work, of)
    return shared_pool("lazy-exchange").map(work, of)


def _hash_key(column: Series) -> np.ndarray:
    """A hash of each value, the same for values that are equal, in whatever
    way the column stores them."""
    if isinstance(column.dtype, CategoricalDtype):
        categories = column.cat.categories
        if is_numeric_dtype(categories.dtype) or is_bool_dtype(categories.dtype):
            return _hash_key(column.astype("float64"))
        if is_datetime64_any_dtype(categories.dtype):
            return _hash_key(column.astype(categories.dtype))
        of_category = _hash_key(categories.to_series())
        return np.append(of_category, _MISSING)[column.cat.codes.to_numpy()]
    values = extract_array(column)
    numbers = _as_hashed_numbers(values)
    if numbers is not None:
        hashes = np.empty(len(numbers), np.uint64)
        float_hashes(numbers, int(_MISSING), hashes)
        return hashes
    if is_text(values):
        return _hash_text(values)
    values = column.astype(object).to_numpy()
    # each value for itself: another partition can have only text in the column
    hashes = np.full(len(values), _MISSING)
    missing = np.asarray(pd.isna(values))
    if lib.infer_dtype(values, skipna=True) == "string":
        text = ~missing
    else:
        text = np.fromiter((isinstance(v, str) for v in values), bool, len(values))
        other = ~(text | missing)
        if other.any():
            hashes[other] = hash_array(values[other])
    if text.any():
        hashes[text] = _hash_text(_utf8(values[text]))
    return hashes


def _utf8(values: np.ndarray) -> pa.Array:
    try:
        return pa.array(values, type=pa.large_string())
    except UnicodeEncodeError:
        # half of a surrogate pair, which Arrow does not take as text
        encoded = [value.encode("utf-8", "surrogatepass") for value in values]
        return pa.array(encoded, type=pa.large_binary())


def _hash_text(values: pa.Array | pa.ChunkedArray) -> np.ndarray:
    """A hash of the bytes of each text."""
    hashes = np.empty(len(values), dtype=np.uint64)
    unused = np.empty_like(hashes)
    chunks = values.chunks if isinstance(values, pa.ChunkedArray) else [values]
    start = 0
    for chunk in chunks:
        end = start + len(chunk)
        if len(chunk):
            _, ends, data = chunk.buffers()
            wide = not pa.types.is_string(chunk.type)
            size = np.int64 if wide else np.int32
            offsets = np.frombuffer(
                ends, size, len(chunk) + 1, chunk.offset * size().itemsize
            ).astype(np.int64, copy=False)
            text = np.frombuffer(b"" if data is None else data, np.uint8)
            into, beside = hashes[start:end], unused[start:end]
            hash_string_col(offsets, text, into, beside, True, 0, len(chunk))
            if chunk.null_count:
                into[copied_to_numpy(chunk.is_null(), "mask")] = _MISSING
        start = end
    return hashes


# -- which keys there are ----------------------------------------------------


def keys_in(frame: DataFrame, keys: tuple[str, ...]) -> np.ndarray:
    """What ``KeyFilter`` needs to know of the keys of each row: half of their hash."""
    columns = [frame[key] for key in keys]
    halves = np.empty(len(frame), np.uint32)

    def write(lo: int, hi: int) -> None:
        halves[lo:hi] = _hashes(columns, lo, hi) >> np.uint64(32)

    in_slices(write, len(frame))
    return halves


class KeyFilter:
    """The keys of some rows, in a few bits for each of them (a Bloom filter): says
    of other rows that their keys may be among them, or that they are not. Equal keys
    are those that ``by_hash`` takes as equal."""

    _BITS = 12  # for each key: about 1 in 100 of the other keys pass

    def __init__(self, parts: Sequence[np.ndarray]) -> None:
        """``parts``: from ``keys_in``."""
        n = sum(len(part) for part in parts)
        self._bits = np.zeros(n * self._BITS // 64 + 1, np.uint64)
        for part in parts:

            def add(lo: int, hi: int, part: np.ndarray = part) -> None:
                keys = part[lo:hi].astype(np.uint64).reshape(-1, 1)
                set_key_bits(keys, self._bits, np.empty(hi - lo, np.int64))

            in_slices(add, len(part))

    def rows(self, frame: DataFrame, keys: tuple[str, ...]) -> np.ndarray:
        """The rows of ``frame`` whose ``keys`` may be among those."""
        columns = [frame[key] for key in keys]

        def look(lo: int, hi: int) -> np.ndarray:
            hashes = (_hashes(columns, lo, hi) >> np.uint64(32)).reshape(-1, 1)
            rows = np.empty(hi - lo, np.int64)
            return rows[: rows_with_bits(hashes, self._bits, rows)] + lo

        return np.concatenate(in_slices(look, len(frame)))


def before_hash(rows: DataFrame, worker: np.ndarray) -> DataFrame:
    """The frame that ``by_hash`` made ``worker`` from, whose shares one after
    the other are ``rows``."""
    order = np.argsort(worker, kind="stable")
    place = np.empty_like(order)
    place[order] = np.arange(len(order))
    return taken(rows, place)


# -- ranges ------------------------------------------------------------------


def sample(frame: DataFrame, names: list[str]) -> DataFrame:
    """Some rows of ``names``, and how many rows each of them stands for."""
    n = min(len(frame), _SAMPLE)
    chosen = np.arange(n) * len(frame) // max(n, 1)
    rows = frame[names].take(chosen).reset_index(drop=True)
    return rows.assign(**{_WEIGHT: len(frame) / max(n, 1)})


def range_ends(samples: list[DataFrame], n: int) -> DataFrame:
    """The first row, in ascending order, of each range but the first, for
    ``n`` ranges of about equal length. Fewer when there are no rows."""
    names = [name for name in samples[0].columns if name != _WEIGHT]
    for name in names:
        _check_categories([rows[name] for rows in samples])
    rows = together(samples).dropna(subset=names).sort_values(names)
    if not len(rows):
        return rows[names]
    below = np.cumsum(rows[_WEIGHT].to_numpy())
    wanted = below[-1] * np.arange(1, n) / n
    at = np.minimum(np.searchsorted(below, wanted), len(rows) - 1)
    return rows[names].take(at).reset_index(drop=True)


def _check_categories(columns: list[Series]) -> None:
    categories = [
        column.dtype.categories
        for column in columns
        if len(column) and isinstance(column.dtype, CategoricalDtype)
    ]
    if not all(each.equals(categories[0]) for each in categories):
        raise NotImplementedError("partitions with different categories to sort by")


def by_range(
    frame: DataFrame, values: Series, descending: bool, ends: Series, n: int
) -> list[DataFrame]:
    """The rows for each of ``n`` workers, by the ``values`` that the first
    key of the sort has in them: the first rows of the sort go to the first
    one. Rows with equal keys share a worker, where the other keys of the sort
    order them, and missing keys go last."""
    if isinstance(values.dtype, CategoricalDtype):
        # in the order of the categories
        missing = (values.cat.codes == -1).to_numpy()
        values, ends = values.cat.codes, ends.cat.codes
    else:
        missing = values.isna().to_numpy()
    if isinstance(values.dtype, np.dtype) and values.dtype.kind in "biufmM":
        worker = np.searchsorted(ends.to_numpy(), values.to_numpy(), side="right")
    else:
        codes, uniques = pd.factorize(values)
        known = np.asarray(uniques, dtype=object)
        of_unique = np.searchsorted(ends.to_numpy(dtype=object), known, side="right")
        worker = np.append(of_unique, 0)[codes]
    if descending:
        worker = n - 1 - worker
    worker = np.where(missing, n - 1, worker)
    return [frame[worker == i] for i in range(n)]


def by_position(
    frame: DataFrame, positions: tuple[str, ...], ends: DataFrame, n: int
) -> list[DataFrame]:
    """The same for rows that are in the order of their ``positions``."""
    columns = [frame[name].to_numpy() for name in positions]
    cuts = [0]
    for end in ends[list(positions)].itertuples(index=False):
        low, high = 0, len(frame)
        for column, value in zip(columns, end, strict=True):
            within = column[low:high]
            high = low + int(np.searchsorted(within, value, side="right"))
            low += int(np.searchsorted(within, value, side="left"))
        cuts.append(low)
    cuts += [len(frame)] * (n + 1 - len(cuts))
    return [frame[a:b] for a, b in itertools.pairwise(cuts)]


def _as_hashed_numbers(arr: ArrayLike) -> np.ndarray | None:
    """A NumPy hash input on which merge-equal keys are equal, or None to hash
    the key as is (strings, objects).

    Numbers (int, uint, float, bool, NumPy or Arrow) become float64 with one
    NaN for every missing value, and so do datetimes, as whole seconds since the
    epoch (floor), so ns and us keys of the same instant agree. Distinct values
    may collide; partitions only need equal keys together.
    """
    if is_arrow(arr):
        t = arr.type
        if pa.types.is_dictionary(t):
            return None
        if pa.types.is_integer(t) or pa.types.is_floating(t) or pa.types.is_boolean(t):
            f = pc.cast(arr, pa.float64(), safe=False).fill_null(np.nan)
            vals = selection_to_numpy(f).astype(np.float64, copy=False)
            return np.ascontiguousarray(vals)
        if pa.types.is_timestamp(t):
            ints = pc.cast(arr, pa.int64())
            nat = selection_to_numpy(pc.is_null(ints))
            vals = selection_to_numpy(ints.fill_null(0)).astype(np.int64, copy=False)
            out = np.floor_divide(vals, 10**9 // _NS_PER[t.unit]).astype(np.float64)
            out[nat] = np.nan
            return out
        return None
    if not isinstance(arr, np.ndarray):
        return None
    kind = arr.dtype.kind
    if kind in "iubf":
        return np.ascontiguousarray(arr.astype(np.float64, copy=False))
    if kind == "M":
        unit = np.datetime_data(arr.dtype)[0]
        if unit not in _NS_PER:
            return None
        vals = arr.view(np.int64)
        out = np.floor_divide(vals, 10**9 // _NS_PER[unit]).astype(np.float64)
        out[np.isnat(arr)] = np.nan
        return out
    return None
