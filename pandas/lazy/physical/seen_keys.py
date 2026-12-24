"""
The keys seen so far, for a distinct over batches (lazy_dev/docs/
LARGER_THAN_MEMORY.md).

A row whose key came before never counts. Where many rows repeat, finding
them as a batch is read saves putting them in parts and comparing them there.
The keys of a row are packed into one 64-bit number, which tells them apart
exactly, so the table is that and nothing else (``lazy_rows.enter_keys``). What
does not fit a number is not in the table: such a row stays and is compared
later, with the rest of its part. A row may always stay.
"""

from __future__ import annotations

from dataclasses import dataclass
import functools
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas._libs.lazy_rows import (
    enter_keys,
    pack_column,
    unseen_rows,
)
from pandas.lazy.backends.arrow.chunks import one_chunk
from pandas.lazy.physical.join import take_all_columns
from pandas.lazy.physical.late import n_rows
from pandas.lazy.threads import (
    shared_pool,
    thread_count,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from pandas.lazy.backends.types import (
        ArrayDict,
        ArrayLike,
    )

# (as in lazy_rows.pyx)
_REGIONS = 64
# The slots for each key a table is made for
_ROOM = 1.6
_MIN_SLOTS = 32
# What floats are multiplied by to be whole numbers (amounts in cents)
_SCALES = (1, 100, 10_000)
# Text is packed while a column has at most so many values
_MAX_TEXTS = 1 << 12
_MOST = (1 << 64) - 2
_INT64 = np.iinfo(np.int64)
# The table goes when, over this many rows, fewer than this share were in it
_TRIAL_ROWS = 1 << 22
_PAYS = 0.1


@dataclass(frozen=True)
class _Column:
    """How a key column is packed: a code, 0 for a missing value or else
    ``1 + value * scale - low``, below ``width + 1``, times ``step``. The value
    of a text is its place in ``texts``."""

    name: str
    family: object
    scale: int
    low: int
    width: int
    step: int
    texts: pa.Array | None = None


def _family(arr: ArrayLike) -> object:
    """Values of columns of one family are equal where their codes are."""
    if isinstance(arr, np.ndarray):
        return "number" if arr.dtype.kind in "iuf" else arr.dtype
    t = arr.type
    if pa.types.is_integer(t) or pa.types.is_floating(t):
        return "arrow number"
    return "text" if _is_text(t) else t


def _is_text(t: pa.DataType) -> bool:
    return bool(pa.types.is_string(t) or pa.types.is_large_string(t))


def _few_texts(arr: ArrayLike) -> pa.Array | None:
    """The values of the text column ``arr``; None when they are many."""
    if isinstance(arr, np.ndarray) or not _is_text(arr.type):
        return None
    sample = arr.slice(0, 4 * _MAX_TEXTS)
    for rows in (sample, arr) if len(arr) > len(sample) else (arr,):
        texts = rows.unique().drop_null()
        if len(texts) > _MAX_TEXTS:
            return None
    return texts


def _places(
    arr: pa.Array | pa.ChunkedArray, texts: pa.Array
) -> tuple[np.ndarray, np.ndarray | None]:
    """The place in ``texts`` of each value of ``arr``, -1 for one that is not
    there, and which are missing."""
    arr = one_chunk(arr) if isinstance(arr, pa.ChunkedArray) else arr
    missing = None
    if arr.null_count:
        missing = arr.is_null().to_numpy(zero_copy_only=False).view(np.uint8)
    coded = arr.dictionary_encode()
    at = pc.index_in(coded.dictionary, texts.cast(coded.dictionary.type))
    at = at.fill_null(-1).to_numpy(zero_copy_only=False)
    if not len(at):
        at = np.array([-1], dtype=np.int32)
    codes = coded.indices.fill_null(0) if missing is not None else coded.indices
    return at[codes.to_numpy(zero_copy_only=False)], missing


def _plain(
    arr: ArrayLike,
) -> tuple[np.ndarray, np.ndarray | None, bool] | None:
    """``arr`` as int32, int64, uint64, float32 or float64, where it is
    missing, and whether a NaN is; None for a type that has no such form."""
    missing = None
    nan_is_missing = True
    if not isinstance(arr, np.ndarray):
        t = arr.type
        if not (
            pa.types.is_integer(t)
            or pa.types.is_floating(t)
            or pa.types.is_boolean(t)
            or (pa.types.is_temporal(t) and t.bit_width in (32, 64))
        ):
            return None
        nan_is_missing = False
        arr = one_chunk(arr) if isinstance(arr, pa.ChunkedArray) else arr
        if arr.null_count:
            missing = arr.is_null().to_numpy(zero_copy_only=False).view(np.uint8)
        if pa.types.is_boolean(t):
            arr = arr.cast(pa.int32())
        elif pa.types.is_temporal(t):
            arr = arr.view(pa.int64() if t.bit_width == 64 else pa.int32())
        if missing is not None:
            arr = arr.fill_null(0)
        arr = arr.to_numpy(zero_copy_only=False)
    kind, size = arr.dtype.kind, arr.dtype.itemsize
    if kind in "mM":
        missing = np.isnat(arr).view(np.uint8)
        arr = arr.view(np.int64)
        missing = missing if missing.any() else None
    elif kind in "iu" and size < 8 and arr.dtype != np.int32:
        arr = arr.astype(np.int64)
    elif kind == "b":
        arr = arr.astype(np.int32)
    elif kind == "f" and size < 4:
        arr = arr.astype(np.float32)
    elif kind not in "iuf" or size > 8:
        return None
    return np.ascontiguousarray(arr), missing, nan_is_missing


def _range(values: np.ndarray, missing: np.ndarray | None) -> tuple[int, int, int]:
    """The scale at which ``values`` are whole numbers, their least and their
    greatest then; a scale of 0 when there is none."""
    if missing is not None:
        values = values[missing == 0]
    scale = 1
    if values.dtype.kind == "f":
        values = values[~np.isnan(values)].astype(np.float64, copy=False)
        for scale in _SCALES:
            with np.errstate(over="ignore", invalid="ignore"):
                if (np.rint(values * scale) / scale == values).all():
                    break
        else:
            return 0, 0, 0
    if not len(values):
        return scale, 0, 0
    low, high = values.min().item(), values.max().item()
    if not -(2**63) < low <= high < 2**63:  # (an infinity, a large uint64)
        return 0, 0, 0
    return scale, round(low * scale), round(high * scale)


def _plan(arrays: ArrayDict, keys: list[str]) -> list[_Column] | None:
    """How ``keys`` are packed, by the values they have in ``arrays``; None
    when one has no code or 64 bits are too few."""
    ranges = []
    texts = {name: _few_texts(arrays[name]) for name in keys}
    for name in keys:
        known = texts[name]
        if known is not None:
            ranges.append((name, 1, 0, max(len(known) - 1, 0)))
            continue
        plain = _plain(arrays[name])
        if plain is None:
            return None
        scale, low, high = _range(plain[0], plain[1])
        if not scale or not _INT64.min < low <= high < _INT64.max:
            return None
        ranges.append((name, scale, low, high))
    space = 1
    for _, _, low, high in ranges:
        space *= high - low + 2
    if space > _MOST:
        return None
    # the values to come may lie outside the range of those seen: what is
    # left of the 64 bits is shared by the columns (a text not known has no code)
    numbers = max(sum(known is None for known in texts.values()), 1)
    spare = 1 << ((_MOST // space).bit_length() - 1) // numbers
    columns = []
    step = 1
    for name, scale, low, high in ranges:
        width = high - low + 1
        if texts[name] is None:
            low = max(low - width * (spare - 1) // 2, int(_INT64.min))
            width = min(width * spare, int(_INT64.max) - low + 1)
        columns.append(
            _Column(name, _family(arrays[name]), scale, low, width, step, texts[name])
        )
        step *= width + 1
    return columns


def _packed(arrays: ArrayDict, columns: list[_Column]) -> np.ndarray:
    """The key of each row, the largest of all where it has none."""
    keys = np.ones(n_rows(arrays), dtype=np.uint64)
    for column in columns:
        arr = arrays[column.name]
        if _family(arr) != column.family:
            plain = None
        elif column.texts is not None and not isinstance(arr, np.ndarray):
            plain = (*_places(arr, column.texts), True)
        else:
            plain = _plain(arr)
        if plain is None:
            keys[:] = np.iinfo(np.uint64).max
            return keys
        values, missing, nan_is_missing = plain
        pack_column(
            values,
            missing,
            nan_is_missing,
            column.scale,
            column.low,
            column.width,
            column.step,
            keys,
        )
    return keys


class SeenKeys:
    """The keys of the rows ``add``ed. ``unseen`` may run on several threads,
    beside an ``add``.

    ``reserve`` is asked for the bytes of a larger table; when it has none, also
    after ``make_room``, no more keys are added. ``release`` gives them back."""

    def __init__(
        self,
        columns: list[_Column],
        reserve: Callable[[int], bool],
        release: Callable[[int], None],
        make_room: Callable[[], bool],
    ) -> None:
        self.columns = columns
        self._make_room = make_room
        self._reserve = reserve
        self._release = release
        self._slots = np.zeros(0, dtype=np.uint64)
        self._counts = np.zeros(_REGIONS, dtype=np.int64)
        self._full = False
        self._rows = self._found = 0

    @classmethod
    def of(
        cls,
        arrays: ArrayDict,
        keys: list[str],
        reserve: Callable[[int], bool],
        release: Callable[[int], None],
        make_room: Callable[[], bool],
    ) -> SeenKeys | None:
        """A table of the ``keys`` of ``arrays``; None when they do not fit a
        number, or the table the budget."""
        columns = _plan(arrays, keys)
        if columns is None:
            return None
        seen = cls(columns, reserve, release, make_room)
        # (as many again are sure to come, or the table would not be made)
        if not seen._resize(2 * n_rows(arrays)):
            return None
        seen._enter(_packed(arrays, columns))
        return seen

    def unseen(self, arrays: ArrayDict) -> tuple[ArrayDict, np.ndarray]:
        """The rows of ``arrays`` whose key is not in the table, and their
        keys."""
        keys = _packed(arrays, self.columns)
        slots = self._slots
        if not len(slots):  # (closed meanwhile)
            return arrays, keys
        rows = np.empty(len(keys), dtype=np.int64)
        rows = rows[: unseen_rows(keys, slots, rows)]
        if len(rows) == len(keys):
            return arrays, keys
        return dict(take_all_columns(arrays, rows, late=False)), keys[rows]

    def add(self, keys: np.ndarray, n_before: int) -> bool:
        """Add ``keys``, those left of ``n_before`` rows; False when the table
        no longer pays and is gone."""
        self._rows += n_before
        self._found += n_before - len(keys)
        if self._rows >= _TRIAL_ROWS:
            if self._found < _PAYS * self._rows:
                self.close()
                return False
            self._rows = self._found = 0
        if not self._full:
            self._enter(keys)
        return True

    def _enter(self, keys: np.ndarray) -> None:
        while not self._put(keys):
            held = int(self._counts.sum())
            if not (
                self._resize(2 * held)
                or self._resize(held * 3 // 2)
                or (self._make_room() and self._resize(2 * held))
            ):
                self._full = True
                return

    def _put(self, keys: np.ndarray) -> bool:
        """Add ``keys``; whether there was room for all."""
        n_tasks = thread_count() if len(keys) >= 1 << 17 else 1
        bounds = np.linspace(0, _REGIONS, n_tasks + 1).astype(int).tolist()
        put = functools.partial(enter_keys, keys, self._slots, self._counts)
        done = shared_pool("lazy-seen").map(put, bounds[:-1], bounds[1:])
        return all(list(done))

    def _resize(self, n_keys: int) -> bool:
        """Move to a table with room for ``n_keys``; False when there is no
        memory for it."""
        size = max(int(n_keys * _ROOM) // _REGIONS, _MIN_SLOTS)
        old = self._slots
        nbytes = 8 * size * _REGIONS
        # (no larger: the hashes of the keys crowd one region)
        if nbytes <= old.nbytes or not self._reserve(nbytes):
            return False
        slots = np.zeros(size * _REGIONS, dtype=np.uint64)
        counts = np.zeros(_REGIONS, dtype=np.int64)
        per_region = len(old) // _REGIONS

        def move(i: int) -> bool:
            held = old[i * per_region : (i + 1) * per_region]
            return enter_keys(held, slots, counts, i, i + 1)

        fits = not len(old) or all(
            list(shared_pool("lazy-seen").map(move, range(_REGIONS)))
        )
        if not fits:
            self._release(nbytes)
            return False
        # (threads that look rows up go on with the table they have)
        self._slots, self._counts = slots, counts
        self._release(old.nbytes)
        return True

    def close(self) -> None:
        """Let go of the table."""
        self._release(self._slots.nbytes)
        self._slots = np.zeros(0, dtype=np.uint64)
        self._full = True
