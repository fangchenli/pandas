"""
The keys seen so far, for a distinct over batches (lazy_dev/docs/
LARGER_THAN_MEMORY.md).

A row whose key came before never counts. Where many rows repeat, finding
them as a batch is read saves putting them in parts and comparing them there.
The keys of a row are packed into one 64-bit number, which tells them apart
exactly, so the table is that and nothing else (``lazy_rows.enter_keys``). A number
too wide to be packed with the others has a second word to itself. Texts, and more
such numbers, can be numbered first (``pack_plan``'s ``numbered``).
What does not fit a number is not in the table: such a row stays and is compared
later, with the rest of its part. A row may always stay.
"""

from __future__ import annotations

from dataclasses import (
    dataclass,
    replace,
)
import math
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas._libs.lazy_rows import (
    enter_keys,
    pack_column,
    unseen_rows,
    values_of_codes,
)
from pandas._libs.lazy_text_join import (
    TextColumn,
    TextIds,
)

from pandas.lazy.backends.arrow.chunks import one_chunk
from pandas.lazy.backends.arrow.text_keys import text_column
from pandas.lazy.backends.convert import missing_values
from pandas.lazy.backends.ledger import (
    copied_to_arrow,
    copied_to_numpy,
)
from pandas.lazy.backends.types import (
    is_text_type,
    n_rows,
)
from pandas.lazy.physical.gather import take_all_columns
from pandas.lazy.threads import (
    shared_pool,
    threads_for,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from pandas.lazy.backends.types import (
        ArrayDict,
        ArrayLike,
    )

# (as in lazy_rows.pyx)
_REGIONS = 64
# Values that are numbered: so many at most, and the least there is room for
_NUMBERS = (1 << 32) - 1
_FEWEST_NUMBERS = (1 << 28) - 1
# The slots for each key a table is made for
_ROOM = 1.6
_MIN_SLOTS = 32
# What floats are multiplied by to be whole numbers (amounts in cents)
_SCALES = (1, 100, 10_000)
# Values looked at for the unit they are multiples of
_SAMPLED = 1 << 14
# Text is packed while a column has at most so many values
_MAX_TEXTS = 1 << 12
_MOST = (1 << 64) - 2
_INT64 = np.iinfo(np.int64)
# Fewer keys are added by one thread
_PARALLEL_KEYS = 1 << 17
# How many times the range of the values seen a number has room for, or else it has a
# word of its own
_ROOM_TO_COME = 4
# (the largest of all: NOT_SEEN there)
NO_KEY = np.iinfo(np.uint64).max
# The table goes when, over this many rows, fewer than this share were in it
TRIAL_ROWS = 1 << 22
PAYS = 0.1


# Values, where they are missing, and whether a NaN is (``_plain``)
type _Plain = tuple[np.ndarray, np.ndarray | None, bool]


@dataclass(frozen=True)
class PackedColumn:
    """How a key column is packed: a code, 0 for a missing value or else
    ``1 + (value * scale - low) / unit``, below ``width + 1``, times ``step``.
    The value of a text is its place in ``texts``, or its number in ``ids``, which
    has the bytes of numbers of type ``dtype`` too.

    If ``alone``, its value, of ``dtype``, is the second word of the key as it is,
    and the code says only whether there is one."""

    name: str
    family: object
    scale: int
    unit: int
    low: int
    width: int
    step: int
    texts: pa.Array | None = None
    ids: TextIds | None = None
    dtype: np.dtype | None = None
    alone: bool = False


def _family(arr: ArrayLike) -> object:
    """Values of columns of one family are equal where their codes are."""
    if isinstance(arr, np.ndarray):
        return "number" if arr.dtype.kind in "iuf" else arr.dtype
    t = arr.type
    if pa.types.is_integer(t) or pa.types.is_floating(t):
        return "arrow number"
    return "text" if is_text_type(_value_type(t)) else t


def _value_type(t: pa.DataType) -> pa.DataType:
    return t.value_type if pa.types.is_dictionary(t) else t


def _few_texts(arr: pa.Array | pa.ChunkedArray) -> pa.Array | None:
    """The values of the text column ``arr``; None when they are many."""
    if pa.types.is_dictionary(arr.type):
        arr = pa.chunked_array([c.dictionary for c in _chunks(arr)])
    sample = arr.slice(0, 4 * _MAX_TEXTS)
    for rows in (sample, arr) if len(arr) > len(sample) else (arr,):
        texts = rows.unique().drop_null()
        if len(texts) > _MAX_TEXTS:
            return None
    return texts


def _chunks(arr: pa.Array | pa.ChunkedArray) -> list[pa.Array]:
    return arr.chunks if isinstance(arr, pa.ChunkedArray) else [arr]


def text_numbers(
    arr: pa.Array | pa.ChunkedArray, ids: TextIds
) -> tuple[np.ndarray, np.ndarray | None]:
    """The number in ``ids`` of each value of ``arr``, below 0 for a missing one
    (``TextIds.ids``), and which are missing."""
    out = numbers_of_texts(arr, ids)
    missing = (out < 0).view(np.uint8)
    return out, missing if missing.any() else None


def numbers_of_texts(arr: pa.Array | pa.ChunkedArray, ids: TextIds) -> np.ndarray:
    """The first of ``text_numbers``."""
    out = np.empty(len(arr), dtype=np.int64)
    at = 0
    for chunk in _chunks(arr):
        part = out[at : at + len(chunk)]
        at += len(chunk)
        if not pa.types.is_dictionary(chunk.type):
            ids.ids(text_column(chunk), part)
        elif len(chunk.dictionary) > len(chunk):
            ids.ids(text_column(chunk.dictionary.take(chunk.indices)), part)
        else:
            # (one more for the missing)
            of_value = np.full(len(chunk.dictionary) + 1, -1, dtype=np.int64)
            ids.ids(text_column(chunk.dictionary), of_value)
            indices = chunk.indices
            if indices.null_count:
                indices = indices.cast(pa.int64()).fill_null(-1)
                part[:] = of_value[copied_to_numpy(indices, "codes")]
            else:
                values_of_codes(indices.to_numpy(), of_value, part)
    return out


def _value_numbers(
    plain: _Plain, ids: TextIds, dtype: np.dtype | None
) -> _Plain | None:
    """As ``_plain``, with the numbers in ``ids`` of the values; None when they are
    not of type ``dtype``."""
    values, missing, nan_is_missing = plain
    if values.dtype != dtype:
        return None
    nans = None
    if values.dtype.kind == "f":
        values = values + 0.0  # (-0.0 is 0.0)
        nans = np.isnan(values)
    n, width = len(values), values.dtype.itemsize
    ends = np.arange(0, width * n + 1, width, dtype=np.int64)
    out = np.empty(n, dtype=np.int64)
    ids.ids(TextColumn(ends, values.view(np.uint8)), out)
    if nans is not None and nans.any():
        out[nans] = -1  # (no code, if it is not a missing value)
        if nan_is_missing:
            missing = nans.view(np.uint8)
    return out, missing, nan_is_missing


def _missing(arr: pa.Array) -> np.ndarray | None:
    found = missing_values(arr)
    return None if found is None else found.view(np.uint8)


def _places(
    arr: pa.Array | pa.ChunkedArray, texts: pa.Array
) -> tuple[np.ndarray, np.ndarray | None]:
    """The place in ``texts`` of each value of ``arr``, -1 for one that is not
    there, and which are missing."""
    arr = one_chunk(arr)
    missing = _missing(arr)
    coded = arr.dictionary_encode()
    at = pc.index_in(coded.dictionary, texts.cast(coded.dictionary.type))
    at = copied_to_numpy(at.fill_null(-1), "codes")
    if not len(at):
        at = np.array([-1], dtype=np.int32)
    codes = coded.indices.fill_null(0) if missing is not None else coded.indices
    return at[copied_to_numpy(codes, "codes")], missing


def _plain(arr: ArrayLike) -> _Plain | None:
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
        arr = one_chunk(arr)
        missing = _missing(arr)
        if pa.types.is_boolean(t):
            arr = arr.cast(pa.int32())
        elif pa.types.is_temporal(t):
            arr = arr.view(pa.int64() if t.bit_width == 64 else pa.int32())
        if missing is not None:
            arr = arr.fill_null(0)
        arr = copied_to_numpy(arr, "key")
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
    # (beyond 2**53 floats are not whole numbers one by one)
    limit = 2**53 // scale if values.dtype.kind == "f" else 2**63
    if not -limit < low <= high < limit:  # (an infinity, a large uint64)
        return 0, 0, 0
    return scale, round(low * scale), round(high * scale)


def _unit(values: np.ndarray, missing: np.ndarray | None, low: int) -> int:
    """The largest number that divides the whole ``values`` less ``low`` (days
    are 86,400,000,000 microseconds apart)."""
    if values.dtype.kind == "f":
        return 1
    if missing is not None:
        values = values[missing == 0]
    apart = values.astype(np.uint64) - np.uint64(low % 2**64)
    # (a sample, and then whether it holds for all)
    unit = np.gcd.reduce(apart[:: len(apart) // _SAMPLED + 1])
    if unit > 1 and (apart % unit).any():
        unit = np.gcd.reduce(apart)
    return max(int(unit), 1)


def _alone(name: str, family: object, values: np.ndarray) -> PackedColumn:
    """A column of values such as ``values``, each in a word of its own."""
    dtype = _wide(values).dtype
    return PackedColumn(name, family, 1, 1, 0, 1, 1, dtype=dtype, alone=True)


def _wide(values: np.ndarray) -> np.ndarray:
    """``values`` (of ``_plain``) in 64 bits, equal ones with equal bits."""
    if values.dtype.kind == "f":
        return values.astype(np.float64) + 0.0  # (-0.0 is 0.0)
    return values.astype(np.int64) if values.dtype.kind == "i" else values


def pack_plan(
    arrays: ArrayDict, keys: list[str], numbered: bool = False
) -> list[PackedColumn] | None:
    """How ``keys`` are packed, by the values they have in ``arrays``; None
    when one has no code or there are too few bits. If ``numbered``, a text column is
    packed as the numbers of its values (``TextIds``), and so are others that would
    not fit: that takes any values to come, and holds all of them."""
    columns: list[PackedColumn] = []
    plains: list[_Plain | None] = []
    for name in keys:
        arr = arrays[name]
        family = _family(arr)
        if family == "text":
            texts = None if numbered else _few_texts(arr)
            if texts is None and not numbered:
                return None
            columns.append(_text_column(name, texts))
            plains.append(None)
            continue
        plain = _plain(arr)
        if plain is None:
            return None
        scale, low, high = _range(plain[0], plain[1])
        if scale and _INT64.min < low <= high < _INT64.max:
            column = PackedColumn(name, family, scale, 1, low, high - low + 1, 1)
            columns.append(column)
            plains.append(plain)
        elif not any(column.alone for column in columns):
            columns.append(_alone(name, family, plain[0]))
            plains.append(None)
        elif numbered:
            columns.append(_numbered(name, family, plain[0]))
            plains.append(None)
        else:
            return None
    if _space(columns) > _MOST:
        for i, (column, plain) in enumerate(zip(columns, plains, strict=True)):
            if plain is not None:
                unit = _unit(plain[0], plain[1], column.low)
                width = (column.width - 1) // unit + 1
                columns[i] = replace(column, unit=unit, width=width)
            elif column.dtype is None and column.ids is not None:
                columns[i] = _text_column(column.name, _few_texts(arrays[column.name]))
    if _ROOM_TO_COME * _space(columns) > _MOST:
        _set_alone(columns, plains)
    if numbered and not _numbers_fit(columns, plains):
        return None
    space = _space(columns)
    if space > _MOST:
        return None
    # the values to come may lie outside the range of those seen: what is
    # left of the 64 bits is shared by the columns (a text not known has no code)
    numbers = max(sum(plain is not None for plain in plains), 1)
    spare = 1 << ((_MOST // space).bit_length() - 1) // numbers
    step = 1
    for i, column in enumerate(columns):
        low, width, unit = column.low, column.width, column.unit
        if plains[i] is not None:
            below = (low - int(_INT64.min)) // unit
            low -= min(width * (spare - 1) // 2, below) * unit
            width = min(width * spare, (int(_INT64.max) - low) // unit + 1)
        columns[i] = replace(column, low=low, width=width, step=step)
        step *= width + 1
    return columns


def _set_alone(columns: list[PackedColumn], plains: list[_Plain | None]) -> None:
    """Give the widest of ``columns``, if one is wide, a word of its own."""
    wide = [
        (column.width, i)
        for i, (column, plain) in enumerate(zip(columns, plains, strict=True))
        if plain is not None and column.width > _NUMBERS
    ]
    if wide and not any(column.alone for column in columns):
        _, i = max(wide)
        plain = plains[i]
        assert plain is not None
        columns[i] = _alone(columns[i].name, columns[i].family, plain[0])
        plains[i] = None


def _text_column(name: str, texts: pa.Array | None) -> PackedColumn:
    if texts is None:
        return PackedColumn(name, "text", 1, 1, 0, _NUMBERS, 1, ids=TextIds())
    return PackedColumn(name, "text", 1, 1, 0, max(len(texts), 1), 1, texts)


def _numbered(name: str, family: object, values: np.ndarray) -> PackedColumn:
    """A column of values such as ``values``, as their numbers."""
    ids, dtype = TextIds(), values.dtype
    return PackedColumn(name, family, 1, 1, 0, _NUMBERS, 1, ids=ids, dtype=dtype)


def _numbers_fit(columns: list[PackedColumn], plains: list[_Plain | None]) -> bool:
    """Make ``columns`` fit 64 bits: with fewer numbers for those that have them,
    and numbers for the widest that have none; False when that cannot be."""
    while True:
        # (at most 32 bits each)
        with_ids = [i for i, column in enumerate(columns) if column.ids is not None]
        others = _space([column for column in columns if column.ids is None])
        if others <= _MOST:
            bits = (_MOST // others).bit_length() - 1
            width = (1 << min(bits // max(len(with_ids), 1), 32)) - 1
            if not with_ids or width >= _FEWEST_NUMBERS:
                for i in with_ids:
                    columns[i] = replace(columns[i], width=width)
                return True
        widths = [
            0 if plain is None else column.width
            for column, plain in zip(columns, plains, strict=True)
        ]
        i = int(np.argmax(np.array(widths, dtype=np.float64)))
        plain = plains[i]
        if plain is None or widths[i] <= _FEWEST_NUMBERS:
            return False
        columns[i] = _numbered(columns[i].name, columns[i].family, plain[0])
        plains[i] = None


def _space(columns: list[PackedColumn]) -> int:
    """How many keys ``columns`` can have."""
    return math.prod(column.width + 1 for column in columns)


def key_words(columns: list[PackedColumn]) -> int:
    """How many words a key has."""
    return 2 if any(column.alone for column in columns) else 1


def without_key(keys: np.ndarray) -> np.ndarray:
    """Which of the rows of ``packed`` have none."""
    return np.asarray(keys[:, 0] == NO_KEY)


def packed(
    arrays: ArrayDict, columns: list[PackedColumn], missing_has_key: bool = True
) -> np.ndarray:
    """The key of each row, one or two words; the first is ``NO_KEY`` where it has
    none, or where a value is missing if not ``missing_has_key``."""
    n = n_rows(arrays)
    keys = np.ones((n, key_words(columns)), dtype=np.uint64)
    for column in columns:
        arr = arrays[column.name]
        if _family(arr) != column.family:
            plain = None
        elif column.texts is not None and not isinstance(arr, np.ndarray):
            plain = (*_places(arr, column.texts), True)
        elif column.ids is not None and column.dtype is None:
            assert not isinstance(arr, np.ndarray)
            plain = (*text_numbers(arr, column.ids), True)
        else:
            plain = _plain(arr)
            if plain is not None and column.ids is not None:
                plain = _value_numbers(plain, column.ids, column.dtype)
            elif plain is not None and column.alone:
                plain = _second_word(plain, column.dtype, keys)
        if plain is None:
            keys[:, 0] = NO_KEY
            return keys
        values, missing, nan_is_missing = plain
        pack_column(
            values,
            missing,
            nan_is_missing and missing_has_key,
            column.scale,
            column.unit,
            column.low,
            column.width,
            column.step,
            keys,
        )
        if missing is not None and not missing_has_key:
            keys[missing != 0, 0] = NO_KEY
    return keys


def _second_word(
    plain: _Plain, dtype: np.dtype | None, keys: np.ndarray
) -> _Plain | None:
    """Put the values into the second word of ``keys``; what is left to pack is
    whether there is one. None when they are not of type ``dtype``."""
    values, missing, nan_is_missing = plain
    values = _wide(values)
    if values.dtype != dtype:
        return None
    keys[:, 1] = values.view(np.uint64)
    codes = np.zeros(len(values), dtype=np.int32)
    if values.dtype.kind == "f":
        nans = np.isnan(values)
        if nans.any():
            keys[nans, 1] = 0
            codes[nans] = -1  # (no code, if it is not a missing value)
            if nan_is_missing:
                missing = nans.view(np.uint8)
    if missing is not None:
        keys[missing != 0, 1] = 0
    return codes, missing, nan_is_missing


def unpacked(
    words: list[np.ndarray], columns: list[PackedColumn], like: ArrayDict
) -> ArrayDict:
    """The values that ``packed`` made keys of, none missing, in the types of
    ``like``. ``words``: the first word of each key, and the second if they have
    two."""
    out: ArrayDict = {}
    first = words[0] - np.uint64(1)
    for column in columns:
        codes = first // np.uint64(column.step) % np.uint64(column.width + 1)
        at = (codes - np.uint64(1)).astype(np.int64)
        arr = like[column.name]
        if column.texts is not None:
            assert not isinstance(arr, np.ndarray)
            out[column.name] = column.texts.take(pa.array(at)).cast(arr.type)
            continue
        values: np.ndarray = at * column.unit + column.low
        if column.alone:
            assert column.dtype is not None
            values = words[1].view(column.dtype)
        if column.scale != 1:
            values = values / column.scale
        if isinstance(arr, np.ndarray):
            out[column.name] = (
                values.view(arr.dtype)
                if arr.dtype.kind in "mM"
                else values.astype(arr.dtype, copy=False)
            )
        elif pa.types.is_temporal(arr.type):
            wide = arr.type.bit_width == 64
            held = copied_to_arrow(values if wide else values.astype(np.int32), "key")
            out[column.name] = held.view(arr.type)
        else:
            out[column.name] = copied_to_arrow(values, "key").cast(arr.type)
    return out


class KeyTable:
    """A set of packed keys of ``words``, with room for about ``n_keys`` of them."""

    def __init__(self, n_keys: int, words: int = 1) -> None:
        self.per_region = max(int(n_keys * _ROOM) // _REGIONS, _MIN_SLOTS)
        self.words = words
        self.slots = np.zeros((self.per_region * _REGIONS, words), dtype=np.uint64)
        self.counts = np.zeros(_REGIONS, dtype=np.int64)

    @staticmethod
    def size_for(n_keys: int, words: int = 1) -> int:
        """The bytes a table for ``n_keys`` keys takes."""
        return 8 * words * _REGIONS * max(int(n_keys * _ROOM) // _REGIONS, _MIN_SLOTS)

    def larger(self) -> KeyTable:
        """The keys in a table twice the size."""
        n_keys = int(2 * len(self.slots) / _ROOM) + 1
        while True:
            out = KeyTable(n_keys, self.words)
            if out.enter_all(self):
                return out
            n_keys *= 2

    @property
    def nbytes(self) -> int:
        return self.slots.nbytes

    def __len__(self) -> int:
        return int(self.counts.sum())

    def enter(self, keys: np.ndarray, added: np.ndarray | None = None) -> bool:
        """Add ``keys``, and set ``added`` to 1 at the first row of each that
        was not there; whether there was room for all."""
        n_tasks = threads_for(len(keys), _PARALLEL_KEYS)
        if n_tasks == 1:
            return enter_keys(keys, self.slots, self.counts, 0, _REGIONS, added)
        bounds = np.linspace(0, _REGIONS, n_tasks + 1).astype(int).tolist()

        def put(lo: int, hi: int) -> bool:
            return enter_keys(keys, self.slots, self.counts, lo, hi, added)

        done = shared_pool("lazy-seen").map(put, bounds[:-1], bounds[1:])
        return all(list(done))

    def enter_all(self, other: KeyTable) -> bool:
        """Add the keys of ``other``."""
        n = other.per_region

        def move(i: int) -> bool:
            held = other.slots[i * n : (i + 1) * n]
            return enter_keys(held, self.slots, self.counts, i, i + 1)

        return all(list(shared_pool("lazy-seen").map(move, range(_REGIONS))))


class SeenKeys:
    """The keys of the rows ``add``ed. ``unseen`` may run on several threads,
    beside an ``add``.

    ``reserve`` is asked for the bytes of a larger table; when it has none, also
    after ``make_room``, no more keys are added. ``release`` gives them back."""

    def __init__(
        self,
        columns: list[PackedColumn],
        reserve: Callable[[int], bool],
        release: Callable[[int], None],
        make_room: Callable[[], bool],
    ) -> None:
        self.columns = columns
        self.words = key_words(columns)
        self._make_room = make_room
        self._reserve = reserve
        self._release = release
        self._table: KeyTable | None = None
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
        columns = pack_plan(arrays, keys)
        if columns is None:
            return None
        seen = cls(columns, reserve, release, make_room)
        # (as many again are sure to come, or the table would not be made)
        if not seen._resize(2 * n_rows(arrays)):
            return None
        seen._enter(packed(arrays, columns))
        return seen

    @classmethod
    def of_table(
        cls,
        table: KeyTable,
        columns: list[PackedColumn],
        reserve: Callable[[int], bool],
        release: Callable[[int], None],
        make_room: Callable[[], bool],
    ) -> SeenKeys | None:
        """The keys in ``table``; None when that does not fit the budget."""
        if not reserve(table.nbytes):
            return None
        seen = cls(columns, reserve, release, make_room)
        seen._table = table
        return seen

    def unseen(self, arrays: ArrayDict) -> tuple[ArrayDict, np.ndarray]:
        """The rows of ``arrays`` whose key is not in the table, and their
        keys."""
        keys = packed(arrays, self.columns)
        table = self._table
        if table is None:  # (closed meanwhile)
            return arrays, keys
        rows = np.empty(len(keys), dtype=np.int64)
        rows = rows[: unseen_rows(keys, table.slots, rows)]
        if len(rows) == len(keys):
            return arrays, keys
        return dict(take_all_columns(arrays, rows, late=False)), keys.take(rows, axis=0)

    def add(self, keys: np.ndarray, n_before: int) -> bool:
        """Add ``keys``, those left of ``n_before`` rows; False when the table
        no longer pays and is gone."""
        self._rows += n_before
        self._found += n_before - len(keys)
        if self._rows >= TRIAL_ROWS:
            if self._found < PAYS * self._rows:
                self.close()
                return False
            self._rows = self._found = 0
        if not self._full:
            self._enter(keys)
        return True

    def _enter(self, keys: np.ndarray) -> None:
        while self._table is not None and not self._table.enter(keys):
            held = len(self._table)
            if not (
                self._resize(2 * held)
                or self._resize(held * 3 // 2)
                or (self._make_room() and self._resize(2 * held))
            ):
                self._full = True
                return

    def _resize(self, n_keys: int) -> bool:
        """Move to a table with room for ``n_keys``; False when there is no
        memory for it."""
        old, nbytes = self._table, KeyTable.size_for(n_keys, self.words)
        # (no larger: the hashes of the keys crowd one region)
        if (old is not None and nbytes <= old.nbytes) or not self._reserve(nbytes):
            return False
        table = KeyTable(n_keys, self.words)
        if old is not None and not table.enter_all(old):
            self._release(nbytes)
            return False
        # (threads that look rows up go on with the table they have)
        self._table = table
        self._release(old.nbytes if old is not None else 0)
        return True

    def close(self) -> None:
        """Let go of the table."""
        if self._table is not None:
            self._release(self._table.nbytes)
        self._table = None
        self._full = True
