"""
The key columns of a join as one or two integer columns.

The join kernels take NumPy int64 columns. ``JoinKeys`` makes such columns of
the keys of one table, the one that is held, and finds the same numbers for
the rows of the other:

- integers stand for themselves; a missing one, in an Arrow column (where
  pandas' nullable integers are kept), is a number that no other row has;
- floats, such as integers of a NumPy column with missing values, are made integers
  first (``comparable``);
- times, dates and durations are their ticks (``as_ticks``);
- texts are numbered (``TextKeys``);
- more than two keys, or two whose ranges are too wide, are packed into one
  number. Where that does not fit an int64 either, the values of a key are
  numbered first.

Missing keys match each other, as in ``pd.merge``.
"""

from __future__ import annotations

from bisect import bisect_right
from time import perf_counter
from typing import (
    TYPE_CHECKING,
    NamedTuple,
    TypeGuard,
    cast,
)

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas.lazy.backends.arrow.gaps import outer_ends
from pandas.lazy.backends.arrow.text_keys import (
    TextKeys,
    key_slots,
    ranked_codes,
)
from pandas.lazy.backends.convert import arrow_values
from pandas.lazy.backends.ledger import (
    copied_to_arrow,
    copied_to_numpy,
    counted_in_numpy,
)
from pandas.lazy.backends.numpy.join import (
    KeyMembers,
    by_slices,
)
from pandas.lazy.backends.numpy.objects import shared_codes
from pandas.lazy.backends.numpy.slices import min_max
from pandas.lazy.backends.numpy.words import whole_range
from pandas.lazy.backends.types import (
    is_arrow,
    is_text,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pandas._libs.lazy_morsel import (
        StoredKeys,
        StoredWords,
    )

    from pandas.lazy.backends.types import (
        ArrayLike,
        PyArrowArray,
    )

_INT64 = np.iinfo(np.int64)
# How two key columns of a held table make one number: ``(least, width)`` of
# each.
Packing = tuple[int, int, int, int]


def is_i64_key(arr: ArrayLike | None) -> TypeGuard[np.ndarray]:
    """Whether a join key column is NumPy integers that an int64 holds."""
    return (
        isinstance(arr, np.ndarray)
        and arr.ndim == 1
        and arr.dtype.kind in "iu"
        and arr.dtype != np.dtype("uint64")
    )


def is_arrow_i64_key(arr: ArrayLike | None) -> TypeGuard[PyArrowArray]:
    """Whether a join key column is Arrow integers that an int64 holds."""
    return is_arrow(arr) and is_arrow_i64(arr.type)


def is_arrow_i64(typ: pa.DataType | None) -> bool:
    return typ is not None and pa.types.is_integer(typ) and typ != pa.uint64()


def is_int_key(arr: ArrayLike | None) -> bool:
    """Either of the two."""
    return is_i64_key(arr) or is_arrow_i64_key(arr)


def joinable(a: ArrayLike | None, b: ArrayLike | None) -> bool:
    """Whether key columns ``a`` and ``b`` can be numbered alike: both
    integers, in either storage, both text, or both times of one kind and unit."""
    if (is_int_key(a) and is_int_key(b)) or (is_text(a) and is_text(b)):
        return True
    kind = time_kind(a)
    return kind is not None and kind == time_kind(b)


class TimeKind(NamedTuple):
    """What two columns of times have in common if their ticks can be compared."""

    kind: str  # "date", "time" (a moment without a zone), "moment", "duration"
    unit: str


def kind_of_time(dtype: pa.DataType | np.dtype | None) -> TimeKind | None:
    """The kind of times of a storage type, None for other types."""
    if isinstance(dtype, np.dtype):
        if dtype.kind not in "mM":
            return None
        unit, count = np.datetime_data(dtype)
        if unit not in _PER_SECOND or count != 1:
            return None
        return TimeKind("time" if dtype.kind == "M" else "duration", unit)
    if dtype is None:
        return None
    if pa.types.is_date32(dtype):
        return TimeKind("date", "D")
    if pa.types.is_timestamp(dtype):
        return TimeKind("time" if dtype.tz is None else "moment", dtype.unit)
    if pa.types.is_duration(dtype):
        return TimeKind("duration", dtype.unit)
    return None


def time_kind(arr: ArrayLike | None) -> TimeKind | None:
    if arr is None or (isinstance(arr, np.ndarray) and arr.ndim != 1):
        return None
    return kind_of_time(arr.dtype if isinstance(arr, np.ndarray) else arr.type)


_PER_SECOND = {"s": 1, "ms": 10**3, "us": 10**6, "ns": 10**9}


def as_ticks(arr: ArrayLike) -> ArrayLike:
    """A column of times as integers, in its memory; in Arrow if some are missing."""
    if not isinstance(arr, np.ndarray):
        return arr.cast(pa.int32() if pa.types.is_date32(arr.type) else pa.int64())
    ticks = arr.view(np.int64)
    if len(ticks) and ticks.min() == _INT64.min:
        return copied_to_arrow(ticks, "key", mask=ticks == _INT64.min)
    return ticks


def _in_unit(ticks: ArrayLike, times: int) -> ArrayLike | None:
    """``ticks`` in a unit ``times`` as fine; None if one does not fit an int64."""
    if times == 1:
        return ticks
    column = copied_to_arrow(ticks, "key") if isinstance(ticks, np.ndarray) else ticks
    try:
        finer = pc.multiply_checked(column, times)
    except pa.ArrowInvalid:
        return None
    return finer if finer.null_count else finer.to_numpy()


def _ticks_of_pair(
    a: ArrayLike, b: ArrayLike, first: TimeKind, second: TimeKind
) -> tuple[ArrayLike, ArrayLike]:
    """Two columns of times as integers of the finer unit; as they are if they cannot
    be compared."""
    if first.kind != second.kind:
        return a, b
    if first.unit == second.unit:
        return as_ticks(a), as_ticks(b)
    per = _PER_SECOND[first.unit], _PER_SECOND[second.unit]
    left = _in_unit(as_ticks(a), max(per) // per[0])
    right = _in_unit(as_ticks(b), max(per) // per[1])
    return (a, b) if left is None or right is None else (left, right)


def is_float_key(arr: ArrayLike | None) -> TypeGuard[ArrayLike]:
    """Whether a join key column is floats, in either storage."""
    if isinstance(arr, np.ndarray):
        return arr.ndim == 1 and arr.dtype in (np.float64, np.float32)
    return arr is not None and arr.type in (pa.float64(), pa.float32())


def comparable(
    a: ArrayLike, b: ArrayLike, ordered: bool = False
) -> tuple[ArrayLike, ArrayLike]:
    """A pair of key columns, times, floats and repeated objects as integers that are
    equal where the keys are (and with ``ordered`` in their order, missing ones last);
    as they are if that cannot be. A missing float gets a number that no value of the
    pair has."""
    times = time_kind(a), time_kind(b)
    if times[0] is not None and times[1] is not None:
        return _ticks_of_pair(a, b, times[0], times[1])
    if _are_objects(a) and _are_objects(b):
        return shared_codes(a, b) or (a, b)
    floats = is_float_key(a), is_float_key(b)
    if not any(floats) or not all(
        is_float or is_int_key(arr)
        for is_float, arr in zip(floats, (a, b), strict=True)
    ):
        return a, b
    pair = _whole_pair(a, b, floats)
    if pair is not None:
        return pair
    if all(floats) and not ordered:
        return _bits(a), _bits(b)
    return a, b


def _are_objects(arr: ArrayLike) -> TypeGuard[np.ndarray]:
    return isinstance(arr, np.ndarray) and arr.dtype == object


def _whole_pair(
    a: ArrayLike, b: ArrayLike, floats: tuple[bool, bool]
) -> tuple[ArrayLike, ArrayLike] | None:
    """``comparable`` of floats that are whole numbers; None if some are not."""
    from pandas._libs.lazy_join import MISSING

    out = [a, b]
    gaps = []
    largest = _INT64.min
    # (the shorter first: it tells sooner that there are others)
    for i in sorted((0, 1), key=lambda i: len(out[i])):
        if not floats[i]:
            continue
        found = _whole_numbers(out[i])
        if found is None:
            return None
        out[i], missing, high = found
        largest = max(largest, high)
        if missing:
            gaps.append(i)
    if not gaps:
        return out[0], out[1]
    if not all(floats):
        other = out[floats.index(False)]
        high = _largest(other)
        if not isinstance(other, np.ndarray) and other.null_count:
            numbers = cast("np.ndarray", out[gaps[0]])
            out[gaps[0]] = copied_to_arrow(numbers, "key", mask=numbers == MISSING)
            return out[0], out[1]
        if high == _INT64.max:
            return None
        largest = max(largest, high)
    for i in gaps:
        _fill_missing(cast("np.ndarray", out[i]), largest + 1)
    return out[0], out[1]


def _fill_missing(numbers: np.ndarray, fill: int) -> None:
    from pandas._libs.lazy_join import fill_missing_chunk

    by_slices(len(numbers), lambda lo, hi: fill_missing_chunk(numbers[lo:hi], fill))


def _whole_numbers(arr: ArrayLike) -> tuple[np.ndarray, int, int] | None:
    """A column of floats as integers, how many are missing and the largest; None if
    one is not a whole number."""
    from pandas._libs.lazy_join import whole_numbers_chunk

    values = _floats(arr)
    first = values[:_FIRST_ROWS]
    if whole_numbers_chunk(first, np.empty(len(first), dtype=np.int64)) is None:
        return None
    out = np.empty(len(values), dtype=np.int64)
    found: list[tuple[int, int, int] | None] = []
    by_slices(
        len(values),
        lambda lo, hi: found.append(whole_numbers_chunk(values[lo:hi], out[lo:hi])),
    )
    missing, largest = 0, _INT64.min
    for part in found:
        if part is None:
            return None
        missing += part[0]
        largest = max(largest, part[2])
    return out, missing, largest


# Rows tested before the whole column is
_FIRST_ROWS = 1024


def _bits(arr: ArrayLike) -> ArrayLike:
    """A column of floats as the integers of their bits, missing ones in Arrow."""
    values = _floats(arr) + 0.0  # (-0.0 is 0.0)
    missing = np.isnan(values)
    bits = values.view(np.int64)
    return copied_to_arrow(bits, "key", mask=missing) if missing.any() else bits


def _floats(arr: ArrayLike) -> np.ndarray:
    """The float64 values, NaN for a missing one."""
    if isinstance(arr, (pa.ChunkedArray, pa.Array)):
        arr = copied_to_numpy(arr, "key")
    return arr.astype(np.float64, copy=False)


def is_number_key(arr: ArrayLike | None) -> bool:
    """Whether a join key column is integers or floats, in either storage."""
    return is_int_key(arr) or is_float_key(arr)


# The table of ``has_match`` has at most this many places for each row it is read with.
_PLACES_PER_ROW = 4
_MIN_PLACES = 1 << 16


def as_i8(arr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.int64)


def int_values(arr: ArrayLike, fill: int) -> np.ndarray:
    """The integers of a key column, ``fill`` where one is missing; not to
    be written to (they may be the column's own)."""
    if isinstance(arr, np.ndarray):
        return arr
    chunks = arr.chunks if isinstance(arr, pa.ChunkedArray) else [arr]
    if len(chunks) == 1 and not arr.null_count and arr.type == pa.int64():
        return counted_in_numpy(arrow_values(chunks[0]), "key", copied=False)
    start = perf_counter()
    out = np.empty(len(arr), dtype=np.int64)
    starts = np.cumsum([0, *map(len, chunks)]).tolist()

    def copy(lo: int, hi: int) -> None:
        # (a thread copies its share of all chunks)
        first = bisect_right(starts, lo) - 1
        for chunk, start in zip(chunks[first:], starts[first:], strict=False):
            if start >= hi:
                break
            a, b = max(lo, start), min(hi, start + len(chunk))
            _copy(chunk, a - start, b - start, fill, out[a:b])

    by_slices(len(out), copy)
    return counted_in_numpy(out, "key", copied=True, since=start)


def _copy(chunk: pa.Array, lo: int, hi: int, fill: int, out: np.ndarray) -> None:
    from pandas._libs.lazy_pieces import copy_integers

    values = arrow_values(chunk)[lo:hi]
    if chunk.null_count and hi > lo:
        valid = np.frombuffer(chunk.buffers()[0], np.uint8)
        copy_integers(values, valid, chunk.offset + lo, fill, out)
    else:
        out[:] = values


def _missing(arr: PyArrowArray) -> np.ndarray:
    return np.asarray(arr.is_null())


class _Integers:
    """A held integer key column; ``codes`` are its rows' numbers."""

    def __init__(self, arr: ArrayLike) -> None:
        self._arr = arr
        self._has_missing = is_arrow_i64_key(arr) and arr.null_count > 0
        self._spare: tuple[int, int] | None = None
        fill = self._spares()[0] if self._has_missing else 0
        self.codes = int_values(arr, fill)

    def _spares(self) -> tuple[int, int]:
        """Two numbers that no row has: that of a missing value of the
        column, and that of a row of another one that matches nothing."""
        if self._spare is None:
            self._spare = _unused(self._arr)
        return self._spare

    def stored(self, arr: ArrayLike) -> StoredKeys | None:
        """The numbers of another column, made as they are asked for."""
        return stored_keys(arr, *self._spares())

    def find(self, arr: ArrayLike) -> np.ndarray:
        """The numbers of another key column."""
        if not self._has_missing:
            if isinstance(arr, np.ndarray) or not arr.null_count:
                return int_values(arr, 0)
            return int_values(arr, self._spares()[1])
        missing, nowhere = self._spares()
        out = int_values(arr, nowhere)
        alike = out == missing
        if alike.any():
            out = np.where(alike, nowhere, as_i8(out))
        if not isinstance(arr, np.ndarray) and arr.null_count:
            # (a column with missing values was copied)
            out[_missing(arr)] = missing
        return out


def stored_keys(arr: ArrayLike, missing: int, nowhere: int) -> StoredKeys | None:
    """The keys of a column that a table with whole numbers for keys is asked for, in
    the memory of the column; ``missing`` for a missing one, ``nowhere`` for one that
    the table does not have. None for a type without a kernel."""
    from pandas._libs.lazy_morsel import StoredKeys

    if isinstance(arr, np.ndarray):
        if arr.dtype not in _STORED:
            return None
        return StoredKeys([(np.ascontiguousarray(arr), None, 0)], missing, nowhere)
    if arr.type not in (pa.int64(), pa.int32(), pa.float64()):
        return None
    pieces = []
    for chunk in arr.chunks if isinstance(arr, pa.ChunkedArray) else [arr]:
        valid = None
        if chunk.null_count:
            valid = np.frombuffer(chunk.buffers()[0], np.uint8)
        values = counted_in_numpy(arrow_values(chunk), "key", copied=False)
        pieces.append((values, valid, chunk.offset))
    return StoredKeys(pieces, missing, nowhere)


def stored_words(
    held: Sequence[ArrayLike],
    probed: Sequence[ArrayLike],
    known: dict[int, tuple[int, int] | None],
) -> tuple[StoredWords, StoredWords] | None:
    """The number keys of two tables as one number for each row, made as the rows are
    read; missing keys match each other. A row with a key that the shorter table cannot
    have gets -1, and matches nothing. None if the numbers do not fit an int64, or a key
    of that table is no whole number. ``known``: the ranges of columns by their id."""
    from pandas._libs.lazy_morsel import StoredWords

    sides = StoredWords([], 0, 0), StoredWords([], 0, 0)
    shorter = probed if len(probed[0]) < len(held[0]) else held
    space = 1
    for own, other, column in zip(held, probed, shorter, strict=True):
        if id(column) not in known:
            known[id(column)] = _whole_ends(column)
        ends = known[id(column)]
        if ends is None:
            return None
        low, high = ends
        # (one more for a missing key)
        width = high - low + 2
        space *= width
        if space > 2**62 or high > _INT64.max - 2:
            return None
        for side, arr in zip(sides, (own, other), strict=True):
            keys = stored_keys(arr, high + 1, high + 2)
            if keys is None:
                return None
            side.add(keys, low, width)
    return sides


def _whole_ends(arr: ArrayLike) -> tuple[int, int] | None:
    """The least and the greatest of a column of whole numbers; None for others."""
    if isinstance(arr, np.ndarray):
        return whole_range(arr)
    if not is_arrow_i64_key(arr):
        return None
    ends = pc.min_max(arr)
    low, high = ends["min"].as_py(), ends["max"].as_py()
    return None if low is None else (low, high)


_STORED = (np.dtype(np.float64), np.dtype(np.int64), np.dtype(np.int32))


def whole_keys(arr: ArrayLike) -> ArrayLike | None:
    """A key column of floats or integers as integers that a float holds exactly, in
    Arrow if some are missing; None if one is not."""
    from pandas._libs.lazy_join import MISSING

    if is_float_key(arr):
        found = _whole_numbers(arr)
        if found is None:
            return None
        numbers, missing, _ = found
        return (
            copied_to_arrow(numbers, "key", mask=numbers == MISSING)
            if missing
            else numbers
        )
    if isinstance(arr, np.ndarray):
        low, high = min_max(arr) if len(arr) else (0, 0)
    else:
        ends = pc.min_max(arr)
        low, high = ends["min"].as_py() or 0, ends["max"].as_py() or 0
    return arr if -(2**53) < low and high < 2**53 else None


def _unused(arr: ArrayLike) -> tuple[int, int]:
    """Two numbers that are not in ``arr``."""
    if not len(arr) or (not isinstance(arr, np.ndarray) and arr.null_count == len(arr)):
        return 0, 1
    if isinstance(arr, np.ndarray):
        low, high = min_max(arr)
    else:
        low, high = outer_ends(arr)
    # (next to the others: a lookup by position stays as short)
    if high <= _INT64.max - 2:
        return high + 1, high + 2
    if low >= _INT64.min + 2:
        return low - 1, low - 2
    some = np.setdiff1d(np.arange(len(arr) + 2), int_values(arr, 0))
    return int(some[0]), int(some[1])


class _Numbers:
    """The distinct values of an int64 column numbered, for values too far
    apart to be packed; ``codes`` are its rows'."""

    def __init__(self, values: np.ndarray) -> None:
        from pandas._libs.lazy_text_join import NumberTable

        self.codes = np.empty(len(values), dtype=np.int64)
        self._table = NumberTable(values, key_slots(len(values)))
        by_slices(len(values), lambda lo, hi: self._table.insert(lo, hi, self.codes))

    def find(self, values: np.ndarray) -> np.ndarray:
        """The number of each of ``values``, -1 for one that is not there."""
        out = np.empty(len(values), dtype=np.int64)
        by_slices(len(values), lambda lo, hi: self._table.find(values, lo, hi, out))
        return out


class _Pair:
    """Two int64 columns made one, ``codes``."""

    def __init__(self, first: np.ndarray, second: np.ndarray) -> None:
        self._numbers: list[_Numbers | None] = [None, None]
        cols = [first, second]
        packing = key_packing(*cols)
        # (the numbers of two columns, below 2**31 each, always fit)
        for i in sorted((0, 1), key=lambda i: -_width(cols[i])):
            if packing is not None:
                break
            numbers = self._numbers[i] = _Numbers(cols[i])
            cols[i] = numbers.codes
            packing = key_packing(*cols)
        assert packing is not None
        self._packing = packing
        self.codes = packed_keys(cols, packing)
        for made in self._numbers:
            if made is not None:
                # (asked for once, and as long as the table)
                del made.codes

    def find(self, first: np.ndarray, second: np.ndarray) -> np.ndarray:
        """The number of each row of two other columns, -1 for one that
        the held ones do not have."""
        cols = [
            col if numbers is None else numbers.find(as_i8(col))
            for numbers, col in zip(self._numbers, (first, second), strict=True)
        ]
        return packed_keys(cols, self._packing)


def _width(arr: np.ndarray) -> int:
    if not len(arr):
        return 0
    low, high = min_max(arr)
    return high - low


def key_packing(k1: np.ndarray, k2: np.ndarray) -> Packing | None:
    """How two key columns of a held table make one number; None when no
    int64 holds it."""
    if not len(k1):
        return (0, 1, 0, 1)
    (lo1, hi1), (lo2, hi2) = min_max(k1), min_max(k2)
    span1, span2 = hi1 - lo1 + 1, hi2 - lo2 + 1
    if span1 > (2**62) // span2:
        return None
    return (lo1, span1, lo2, span2)


def packed_keys(cols: Sequence[np.ndarray], packing: Packing) -> np.ndarray:
    """The two key columns ``cols`` as one; -1, which matches nothing, where
    either is outside its range in ``packing``."""
    from pandas._libs.lazy_morsel import pack2

    first, second = map(as_i8, cols)
    out = np.empty(len(first), dtype=np.int64)
    by_slices(
        len(out),
        lambda lo, hi: pack2(
            first[lo:hi], second[lo:hi], None, 0, hi - lo, *packing, out[lo:hi]
        ),
    )
    return out


class JoinKeys:
    """The key columns of a held table as integers, ``cols``: at most two
    columns, which ``key_packing`` can make one, or with ``single`` one."""

    def __init__(self, keys: Sequence[ArrayLike], single: bool = False) -> None:
        self._times = [time_kind(key) for key in keys]
        self._each: list[TextKeys | _Integers] = [
            TextKeys(key)
            if is_text(key)
            else _Integers(key if kind is None else as_ticks(key))
            for key, kind in zip(keys, self._times, strict=True)
        ]
        self._pairs: list[_Pair] = []
        cols = [each.codes for each in self._each]
        if len(cols) > 2 or (
            len(cols) == 2 and (single or key_packing(cols[0], cols[1]) is None)
        ):
            for col in cols[1:]:
                self._pairs.append(_Pair(cols[0], as_i8(col)))
                cols[0] = self._pairs[-1].codes
                del self._pairs[-1].codes
            for each in self._each:
                del each.codes
            del cols[1:]
        self.cols = cols

    @classmethod
    def of(cls, keys: Sequence[ArrayLike]) -> JoinKeys | None:
        """None when a key is neither integers, times nor text."""
        if not all(joinable(key, key) for key in keys):
            return None
        return cls(keys)

    def in_place(self, keys: Sequence[ArrayLike]) -> list[StoredKeys] | None:
        """``numbered`` for the keys of a large table, whose numbers are made as they
        are asked for; None where that cannot be."""
        if self._pairs or any(kind is not None for kind in self._times):
            return None
        found = []
        for each, key in zip(self._each, keys, strict=True):
            if not (isinstance(each, _Integers) and is_number_key(key)):
                return None
            stored = each.stored(key)
            if stored is None:
                return None
            found.append(stored)
        return found

    def numbered(self, keys: Sequence[ArrayLike]) -> list[np.ndarray] | None:
        """The key columns of the other table, or of a batch of it, as the
        same integers; None when they are of another kind."""
        cols = []
        for each, key, kind in zip(self._each, keys, self._times, strict=True):
            if time_kind(key) != kind:
                return None
            if kind is not None:
                cols.append(each.find(as_ticks(key)))
            elif isinstance(each, TextKeys):
                if not is_text(key):
                    return None
                cols.append(each.find(key))
            elif is_int_key(key):
                cols.append(each.find(key))
            else:
                return None
        if self._pairs:
            one = cols[0]
            for pair, col in zip(self._pairs, cols[1:], strict=True):
                one = pair.find(one, col)
            return [one]
        return cols


def has_match(left: ArrayLike, right: ArrayLike) -> np.ndarray | None:
    """Whether the key of each row of ``left`` is in ``right``, for two columns of
    integers or floats. The shorter one is held, as a table with a place for each number
    in its range, and the other read in its memory; None if that range is large, or a
    held value no whole number."""
    held, other = (left, right) if len(left) < len(right) else (right, left)
    if not len(held) or not (is_number_key(held) and is_number_key(other)):
        return None
    if is_float_key(held) or is_float_key(other):
        whole = whole_keys(held)
        if whole is None:
            return None
        held = whole
    keys = _Integers(held)
    asked = keys.stored(other)
    if asked is None:
        return None
    codes = as_i8(keys.codes)
    low, high = min_max(codes)
    if high - low >= max(_PLACES_PER_ROW * len(other), _MIN_PLACES):
        return None
    members = KeyMembers(low, high - low + 1)
    table = members.table
    if len(left) < len(right):
        by_slices(len(other), lambda lo, hi: asked.mark(lo, hi, low, table))
        return members.mask(codes)
    members.mark(codes)
    out = np.empty(len(other), dtype=np.uint8)
    by_slices(len(out), lambda lo, hi: asked.marked(lo, hi, low, table, out))
    return out.view(bool)


def paired_keys(
    left: Sequence[ArrayLike], right: Sequence[ArrayLike]
) -> tuple[np.ndarray, np.ndarray] | None:
    """The key columns of two tables as one integer column each, equal where
    all the keys are; None when a pair is neither integers, times nor text."""
    if not all(joinable(a, b) for a, b in zip(left, right, strict=True)):
        return None
    swap = len(left[0]) < len(right[0])
    held, other = (left, right) if swap else (right, left)
    keys = JoinKeys(held, single=True)
    found = cast("list[np.ndarray]", keys.numbered(other))
    pair = as_i8(found[0]), as_i8(keys.cols[0])
    return pair[::-1] if swap else pair


def ranked_keys(
    left: ArrayLike, right: ArrayLike
) -> tuple[np.ndarray, np.ndarray] | None:
    """A key column of each of two tables as integers in the keys' order,
    missing ones last; None when no int64 is left for these."""
    if is_text(left) and is_text(right):
        return ranked_codes(left, right)
    top = max(_largest(left), _largest(right))
    if top == _INT64.max:
        return None
    return int_values(left, top + 1), int_values(right, top + 1)


def _largest(arr: ArrayLike) -> int:
    """The largest of a column of integers, 0 when there is none."""
    if isinstance(arr, np.ndarray):
        return min_max(arr)[1] if len(arr) else 0
    return pc.max(arr).as_py() or 0
