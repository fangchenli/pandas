"""
The rows of a table in the order of some keys: a stable sort, missing values last in
either direction.

Each key is read in its own storage. A key alone goes to the sort kernel of that.
Several become numbers that sort upwards (``_number_key``), which the radix sort of
backends/numpy/sort.py orders as one word where they fit; only Arrow keys that are not
whole numbers go to Arrow's sort of a table.
"""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas._libs import lazy_groupby as lg

from pandas.lazy.backends import dispatch_kernel
from pandas.lazy.backends.array_eval import ArrayEvaluator
from pandas.lazy.backends.arrow.chunks import one_chunk
from pandas.lazy.backends.arrow.codes import index_codes
from pandas.lazy.backends.arrow.gaps import floats_with_nan
from pandas.lazy.backends.arrow.sort import row_numbers
from pandas.lazy.backends.arrow.text_sort import text_ranks
from pandas.lazy.backends.convert import (
    get_array_backend,
    missing_values,
    selection_to_numpy,
)
from pandas.lazy.backends.ledger import copied_to_numpy
from pandas.lazy.backends.numpy.join import join_pool
from pandas.lazy.backends.numpy.objects import factorized
from pandas.lazy.backends.numpy.slices import (
    any_row,
    by_slices,
    where,
)
from pandas.lazy.backends.numpy.sort import (
    numpy_sort_indices,
    numpy_top_k,
    radix_lexsort,
)
from pandas.lazy.backends.types import (
    is_arrow,
    is_text,
    is_text_type,
)
from pandas.lazy.cost import RADIX_MIN_ROWS
from pandas.lazy.ir import (
    FieldRef,
    unaliased,
)
from pandas.lazy.physical.gather import take_column
from pandas.lazy.physical.numbered_texts import as_ranks
from pandas.lazy.threads import in_parts

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pandas.lazy.backends.types import (
        ArrayDict,
        ArrayLike,
        PyArrowArray,
    )
    from pandas.lazy.expr import Expr
    from pandas.lazy.types import Schema


def sort_keys(
    arrays: ArrayDict, by: tuple[Expr, ...], schema: Schema, ranks: bool = False
) -> list[ArrayLike]:
    """The keys ``by`` for the rows of ``arrays``. ``ranks``: numbers in the same order
    will do, which are not to be compared with those of other rows."""
    evaluator = None
    keys = []
    for expr in by:
        ir = unaliased(expr._ir)
        if isinstance(ir, FieldRef) and ir.name in arrays:
            ranked = as_ranks(dict.get(arrays, ir.name)) if ranks else None
            keys.append(arrays[ir.name] if ranked is None else ranked)
            continue
        if evaluator is None:
            evaluator = ArrayEvaluator(arrays, schema=schema)
        keys.append(evaluator.evaluate(ir))
    return keys


def row_order(keys: list[ArrayLike], descending: tuple[bool, ...]) -> ArrayLike:
    """The rows in the order of ``keys``, the first one first."""
    keys = list(map(_floats_in_numpy, keys))
    if len(keys) == 1:
        return _order_by_one(keys[0], descending[0])
    if all(is_arrow(key) and not _is_dictionary(key) for key in keys):
        order = _arrow_order(keys, descending)
        if order is not None:
            return order
    numbers = [_number_key(key, d) for key, d in zip(keys, descending, strict=True)]
    return radix_lexsort(numbers, (False,) * len(numbers))


def order_by_columns(arrays: ArrayDict, by: Sequence[tuple[str, bool]]) -> np.ndarray:
    """The rows of ``arrays`` in the order of some of its columns, given as (name,
    descending)."""
    keys = [arrays[name] for name, _ in by]
    return np.asarray(row_order(keys, tuple(descending for _, descending in by)))


def first_in_order(
    keys: list[ArrayLike], descending: tuple[bool, ...], k: int
) -> ArrayLike:
    """The first ``k`` rows of ``row_order``."""
    if k <= 0:
        return np.empty(0, dtype=np.int64)
    keys = list(map(_floats_in_numpy, keys))
    first = keys[0]
    if k < len(first):
        if len(keys) == 1 and isinstance(first, np.ndarray):
            return numpy_top_k(first, k, descending[0])
        rows = _candidates(keys, descending, k)
        if rows is not None:
            order = row_order([take_column(key, rows) for key in keys], descending)
            return rows[np.asarray(order[:k])]
    return row_order(keys, descending)[:k]


def _order_by_one(key: ArrayLike, descending: bool) -> ArrayLike:
    if _is_dictionary(key):
        return numpy_sort_indices(_number_key(key, descending))
    if is_arrow(key) and len(key) >= RADIX_MIN_ROWS:
        numbers = _whole_numbers(key, descending)
        if numbers is not None:
            return numpy_sort_indices(numbers)
    return dispatch_kernel(
        "sort_indices", get_array_backend(key), key, descending=descending
    )


def _arrow_order(keys: list[ArrayLike], descending: tuple[bool, ...]) -> Any:
    """``row_order`` of Arrow keys: many rows of whole numbers as NumPy's are, others
    by Arrow; None if Arrow has no order for them."""
    if len(keys[0]) >= RADIX_MIN_ROWS:
        numbers = []
        for key, down in zip(keys, descending, strict=True):
            values = _whole_numbers(key, down)
            if values is None:
                break
            numbers.append(values)
        else:
            return radix_lexsort(numbers, (False,) * len(numbers))
    names = [str(i) for i in range(len(keys))]
    directions = ["descending" if down else "ascending" for down in descending]
    try:
        rows = pc.sort_indices(
            pa.table(dict(zip(names, keys, strict=True))),
            sort_keys=list(zip(names, directions, strict=True)),
        )
    except (pa.ArrowInvalid, pa.ArrowNotImplementedError, pa.ArrowTypeError):
        return None
    return row_numbers(rows)


# -- keys as numbers ---------------------------------------------------------


def _floats_in_numpy(key: ArrayLike) -> ArrayLike:
    """An Arrow key of floats with NaN for a missing one, unless there is NaN besides,
    which goes before those that are missing. Other keys as they are. (Arrow sorts 6M
    prices in 1.3 s, the kernel for NumPy keys in 0.2.)"""
    if not (is_arrow(key) and pa.types.is_floating(key.type)) or len(key) < (
        RADIX_MIN_ROWS
    ):
        return key
    if pa.types.is_float16(key.type):
        return key
    values = floats_with_nan(key, "key")
    if key.null_count:
        missing = by_slices(len(values), bool, lambda lo, hi: np.isnan(values[lo:hi]))
        if np.count_nonzero(missing) != key.null_count:
            return key
    return values


def _number_key(key: ArrayLike, descending: bool) -> np.ndarray:
    """Numbers that sort upwards as ``key`` does in the wanted direction, missing ones
    last."""
    if isinstance(key, np.ndarray):
        if key.dtype == bool:
            return _upwards(key.view(np.uint8), descending)
        if key.dtype.kind == "f":
            # (NaN stays NaN)
            if not descending:
                return key
            return by_slices(len(key), key.dtype, lambda lo, hi: -key[lo:hi])
        if key.dtype.kind in "iu":
            return _upwards(key, descending)
        if key.dtype.kind in "mM":
            days = _whole_days(key)
            if days is not None:
                return _upwards(days, descending)
            ticks = key.view(np.int64)
            missing = by_slices(
                len(ticks), bool, lambda lo, hi: ticks[lo:hi] == np.iinfo(np.int64).min
            )
            numbers = _upwards(ticks, descending, missing)
            if numbers is not None:
                return numbers
        codes = factorized(key, sort=True)[0]
        return _codes_upwards(codes, int(codes.max(initial=-1)) + 1, descending)
    if pa.types.is_dictionary(key.type):
        # a categorical: in the order of its categories
        return _codes_upwards(*dictionary_codes(key), descending)
    numbers = _whole_numbers(key, descending)
    return _arrow_ranks(key, descending) if numbers is None else numbers


def _whole_days(times: np.ndarray) -> np.ndarray | None:
    """The day of each time, if all are at midnight and none is missing: small numbers
    sort faster."""
    unit, count = np.datetime_data(times.dtype)
    if unit not in _PER_DAY or count != 1:
        return None
    ticks, per_day = times.view(np.int64), _PER_DAY[unit]

    def rests(lo: int, hi: int) -> np.ndarray:
        # (that of a missing one, the smallest int64, is not 0 either)
        return ticks[lo:hi] % per_day != 0

    if rests(0, 1024).any() or any_row(len(ticks), rests):
        return None
    return by_slices(len(ticks), np.int64, lambda lo, hi: ticks[lo:hi] // per_day)


_PER_DAY = {u: 86_400 * 1000**i for i, u in enumerate(("s", "ms", "us", "ns"))}


def _upwards(
    values: np.ndarray, descending: bool, missing: np.ndarray | None = None
) -> Any:
    """Whole numbers as those that sort upwards in the wanted direction, the ``missing``
    ones last; None if no number is left for these."""
    n = len(values)
    if descending:
        # (~x == -x - 1: the negative of the smallest number is not there)
        upwards = by_slices(n, values.dtype, lambda lo, hi: ~values[lo:hi])
    else:
        upwards = values
    if missing is None or not missing.any():
        return upwards
    last, gaps = np.iinfo(values.dtype).max, missing
    if any_row(n, lambda lo, hi: (upwards[lo:hi] == last) & ~gaps[lo:hi]):
        return None
    return where(gaps, last, upwards)


def _codes_upwards(codes: np.ndarray, n_codes: int, descending: bool) -> np.ndarray:
    """``_upwards`` for codes below ``n_codes``, -1 for a missing value."""

    def values(lo: int, hi: int) -> np.ndarray:
        part = codes[lo:hi]
        return np.where(
            part < 0, 1 if descending else n_codes, -part if descending else part
        )

    return by_slices(len(codes), np.int64, values)


def dictionary_codes(arr: PyArrowArray) -> tuple[np.ndarray, int]:
    """The codes of a dictionary column in one dictionary for all its chunks, -1 for a
    missing value, and how many values that has."""
    chunked = arr if isinstance(arr, pa.ChunkedArray) else pa.chunked_array([arr])
    if chunked.num_chunks == 0:
        return np.empty(0, dtype=np.int64), 0
    combined = chunked.unify_dictionaries().combine_chunks()
    return index_codes(combined.indices), len(combined.dictionary)


def _is_dictionary(arr: ArrayLike) -> bool:
    return is_arrow(arr) and pa.types.is_dictionary(arr.type)


def _whole_numbers(arr: PyArrowArray, descending: bool) -> np.ndarray | None:
    """``_number_key`` of an Arrow key of whole numbers, dates or times; None for
    another. (Arrow itself takes ten times longer.)"""
    kind = arr.type
    if pa.types.is_temporal(kind) and not pa.types.is_interval(kind):
        kind = pa.int32() if kind.bit_width == 32 else pa.int64()
    elif not pa.types.is_integer(kind):
        return None
    numbers = one_chunk(arr).view(kind)
    missing = missing_values(numbers)
    values = selection_to_numpy(numbers.fill_null(0))
    if values.dtype != np.uint64:
        values = values.astype(np.int64, copy=False)
    return _upwards(values, descending, missing)


# Text of few values is ranked by the ranks of these (q16: 18K rows, 25 brands and 150
# types)
_RANK_BY_VALUE_MIN_ROWS = 1024
_RANK_BY_VALUE_MAX_DISTINCT = 0.25


def _arrow_ranks(arr: PyArrowArray, descending: bool) -> np.ndarray:
    """The dense ranks of an Arrow key, NaN and then nulls last."""
    order = "descending" if descending else "ascending"

    def ranks(values: PyArrowArray) -> np.ndarray:
        if not len(values):  # (Arrow 16 fails for no chunks)
            return np.empty(0, np.int64)
        found = pc.rank(values, sort_keys=order, tiebreaker="dense")
        return selection_to_numpy(found).astype(np.int64, copy=False)

    if is_text_type(arr.type) and len(arr) >= _RANK_BY_VALUE_MIN_ROWS:
        whole = isinstance(arr, pa.Array) or arr.num_chunks == 1
        if whole:
            encoded = pc.dictionary_encode(one_chunk(arr))
            n_values = len(encoded.dictionary)
            if n_values <= _RANK_BY_VALUE_MAX_DISTINCT * len(arr):
                codes = selection_to_numpy(encoded.indices.fill_null(n_values))
                found = ranks(encoded.dictionary)
                return np.concatenate((found, [n_values + 1]), dtype=np.int64)[codes]
    by_words = text_ranks(arr, descending)
    return ranks(arr) if by_words is None else by_words


# -- the first rows ----------------------------------------------------------

# Fewer rows are sorted whole, and so are those that are not this many times as many as
# are wanted
_TOPK_PREFILTER_MIN_ROWS = 2_000
_TOPK_PREFILTER_MIN_RATIO = 16
_TOPK_PREFILTER_CHUNK_ROWS = 262_144


def _candidates(
    keys: list[ArrayLike], descending: tuple[bool, ...], k: int
) -> np.ndarray | None:
    """The rows that are no later than the ``k``-th by the first key, or by what
    ``_coarse_key`` has of it, in their order: the first ``k`` by all keys are among
    them (q3 at SF-10: 10 of 1.1M groups by revenue, then date). By the next key where
    most rows have the first value of this one (SQL's ``is null`` before a key). None if
    they are too many to be worth it."""
    n = len(keys[0])
    if n < _TOPK_PREFILTER_MIN_ROWS or n < k * _TOPK_PREFILTER_MIN_RATIO:
        return None
    rows = None
    for key, down in zip(keys, descending, strict=True):
        part = key if rows is None else take_column(key, rows)
        numbers = _coarse_key(part, down)
        if is_text(part):
            # (ids often begin alike)
            if numbers is None or _begin_alike(numbers):
                kept = _texts_up_to(part, down, k)
                few = kept is not None and len(kept) * 2 <= n
                return (kept if rows is None else rows[kept]) if few else None
        if numbers is None:
            return None
        kth = _kth_smallest(numbers, k)
        if kth != kth:
            return None
        kept = np.flatnonzero(numbers <= kth)
        if len(kept) < len(numbers):
            rows = kept if rows is None else rows[kept]
        if len(kept) * 2 <= n:
            return rows
        if is_text(key) or (numbers < kth).any():
            return None
    return None


def _begin_alike(beginnings: np.ndarray) -> bool:
    """Whether texts seem to have the same first bytes, by a few of them."""
    some = beginnings[:: max(1, len(beginnings) // 64)]
    return bool((some == some[0]).all())


def _texts_up_to(key: PyArrowArray, descending: bool, k: int) -> np.ndarray | None:
    """The rows whose text is no later than the ``k``-th, in their order; None if not
    so many have one."""
    direction = "descending" if descending else "ascending"
    first = pc.select_k_unstable(key, k, sort_keys=[("", direction)])
    kth = key[first[-1].as_py()]
    if not kth.is_valid:
        return None
    kept = pc.greater_equal(key, kth) if descending else pc.less_equal(key, kth)
    mask = copied_to_numpy(pc.fill_null(kept, False), "mask")
    return np.flatnonzero(mask)


def _kth_smallest(key: np.ndarray, k: int) -> Any:
    """The ``k``-th smallest value of ``key``: it is among the ``k`` smallest of each
    part of the rows."""
    # (each part has to have many more than k)
    part = max(_TOPK_PREFILTER_CHUNK_ROWS, 4 * k)
    parts = in_parts(
        len(key),
        lambda lo, hi: np.partition(key[lo:hi], min(k, hi - lo) - 1)[:k],
        2 * part,
        join_pool,
        part,
    )
    return np.partition(np.concatenate(parts), k - 1)[k - 1]


def _coarse_key(first: ArrayLike, descending: bool) -> np.ndarray | None:
    """Numbers that sort upwards about as the key does: a row with a larger one sorts
    later, rows with the same one may still differ. None if there are none that take
    one pass to find.

    Text without a missing value has its first eight bytes, as a whole number."""
    if isinstance(first, np.ndarray):
        return _number_key(first, descending) if first.dtype.kind in "biufmM" else None
    if pa.types.is_floating(first.type):
        # (missing values and NaN come last in either direction)
        values = selection_to_numpy(pc.fill_null(first, np.nan))
        return by_slices(
            len(values),
            np.float64,
            lambda lo, hi: np.nan_to_num(
                -values[lo:hi] if descending else values[lo:hi],
                nan=np.inf,
                posinf=np.inf,
                neginf=-np.inf,
            ),
        )
    if pa.types.is_boolean(first.type):
        first = first.cast(pa.uint8())
    if not is_text(first):
        return _whole_numbers(first, descending)
    if first.null_count:
        return None
    first = one_chunk(first)
    bufs = first.buffers()
    if first.offset != 0 or len(bufs) < 3 or bufs[1] is None:
        return None
    n = len(first)
    width = np.int64 if pa.types.is_large_string(first.type) else np.int32
    offsets = np.ascontiguousarray(
        np.frombuffer(bufs[1], dtype=width, count=n + 1).astype(np.int64, copy=False)
    )
    data = (
        np.zeros(0, dtype=np.uint8)
        if bufs[2] is None
        else np.frombuffer(bufs[2], dtype=np.uint8)
    )
    keys = np.empty(n, dtype=np.uint64)
    in_parts(
        n,
        lambda lo, hi: lg.string_prefix_keys(offsets, data, keys, lo, hi),
        2 * _TOPK_PREFILTER_CHUNK_ROWS,
        join_pool,
    )
    return np.invert(keys, out=keys) if descending else keys
