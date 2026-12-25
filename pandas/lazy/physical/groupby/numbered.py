"""
Text keys of a streamed group-by as whole numbers (lazy_dev/docs/
LARGER_THAN_MEMORY.md).

Each text gets a number as a batch is read (``TextIds``), the groups are made by
the numbers, in any of the ways there are for whole numbers, and the groups that
are kept get their texts back at the end. Where the file stores a text as a
dictionary, it is numbered once for a batch, however many rows have it.

The texts take their share of the budget. When that is used up, no new text gets a
number: rows with one are handed out apart, as they are, for a group-by of their
own. A text has a number in all batches or in none, so no group is in both.
"""

from __future__ import annotations

from dataclasses import dataclass
import functools
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa

from pandas._libs.lazy_text_join import TextIds

from pandas.lazy.backends.arrow.text_keys import is_text_type
from pandas.lazy.backends.budget import arrays_nbytes
from pandas.lazy.physical.base import SELECTION_COL
from pandas.lazy.physical.by_parts import INPUT_ROW
from pandas.lazy.physical.gather import take_all_columns
from pandas.lazy.physical.late import (
    LateColumn,
    n_rows,
    with_late,
)
from pandas.lazy.physical.partitions import bounded_map
from pandas.lazy.physical.seen_keys import text_numbers
from pandas.lazy.physical.text_codes import codes_at
from pandas.lazy.threads import shared_pool

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
        Mapping,
    )

    from pandas.lazy.backends.types import (
        AggSpec,
        ArrayDict,
        ArrayLike,
    )

# (as in lazy_text_join.pyx)
_REGIONS = 64
_REGION_BITS = 6
_MISSING = -1
_NO_NUMBER = -2


@dataclass
class NumberedBatch:
    """A batch with numbers for its text keys, and which of its rows count
    (``SELECTION_COL``), or if ``grouped`` a partial table; ``others`` is what
    ``NumberedKeys.apart`` made of the rows with a text that has no number."""

    arrays: ArrayDict
    others: ArrayDict | None
    grouped: bool = False


class NumberedKeys:
    """The numbers of the text columns ``kinds`` (name -> the type of the text).
    ``coded`` are the columns that come as codes. ``reserve`` is asked for the
    bytes of the texts, ``most`` at most, and ``release`` gives them back; before
    there is no memory for them, ``make_room`` is to find some.
    ``apart`` gets the rows with a text that has no number, and their input rows
    (``INPUT_ROW``), on the thread that numbers the batch."""

    def __init__(
        self,
        kinds: Mapping[str, pa.DataType],
        coded: Mapping[str, pa.DataType],
        most: int | None,
        reserve: Callable[[int], bool],
        release: Callable[[int], None],
        make_room: Callable[[], None],
        apart: Callable[[ArrayDict], ArrayDict],
    ) -> None:
        self.kinds = kinds
        self.coded = coded
        self._most = most
        self._reserve = reserve
        self._release = release
        self._make_room = make_room
        self._apart = apart
        # makes the partial table of the rows of a batch, with their input rows, on
        # the thread that numbers it; None: the caller takes the rows
        self.partial: Callable[[ArrayDict], ArrayDict] | None = None
        self._ids = {name: TextIds() for name in kinds}
        self.nbytes = 0
        # rows of the batches so far
        self.n_input = 0
        self._closed = False
        # the texts at the end, and where each region's begin there
        self._texts: dict[str, tuple[pa.Array, np.ndarray]] = {}

    def batches(
        self, batches: Iterator[ArrayDict], limit: int | None
    ) -> Iterator[NumberedBatch]:
        """``batches`` with numbers, some at once: of ``limit`` bytes together."""
        yield from bounded_map(self._tasks(batches), limit)

    def _tasks(
        self, batches: Iterator[ArrayDict]
    ) -> Iterator[tuple[int, Callable[[], NumberedBatch]]]:
        for batch in batches:
            self._take_memory()
            # (once it is set, all batches to come are made partial tables)
            partial = self.partial
            task = functools.partial(self._numbered, batch, self.n_input, partial)
            self.n_input += n_rows(batch)
            yield arrays_nbytes(batch), task

    def _take_memory(self) -> None:
        if self._closed:
            return
        more = sum(ids.nbytes for ids in self._ids.values()) - self.nbytes
        if more > 0:
            fits = self._most is None or self.nbytes + more <= self._most
            took = fits and self._reserve(more)
            if fits and not took:
                self._make_room()
                took = self._reserve(more)
            if took:
                self.nbytes += more
            else:
                self._closed = True
                for ids in self._ids.values():
                    ids.close()

    def _numbered(
        self,
        arrays: ArrayDict,
        start: int,
        partial: Callable[[ArrayDict], ArrayDict] | None,
    ) -> NumberedBatch:
        n = n_rows(arrays)
        rows = None  # (all count)
        if SELECTION_COL in arrays:
            chosen = np.asarray(arrays[SELECTION_COL], dtype=bool)
            if not chosen.all():
                rows = np.flatnonzero(chosen)
        out = dict(arrays)
        numbers = []
        for name, ids in self._ids.items():
            numbers.append(_numbers_at(arrays[name], rows, ids, name in self.coded))
            if rows is None:
                out[name] = numbers[-1]
            else:
                out[name] = np.zeros(n, dtype=np.int64)
                np.asarray(out[name])[rows] = numbers[-1]
        least = functools.reduce(np.minimum, numbers)
        least_all = least
        if rows is not None:
            least_all = np.full(n, _MISSING, dtype=np.int64)
            least_all[rows] = least
        out[SELECTION_COL] = least_all >= 0
        others = None
        if self._closed and len(least) and least.min() == _NO_NUMBER:
            # (a row with a missing key is in no group)
            has_all = functools.reduce(np.logical_and, (x != _MISSING for x in numbers))
            at = np.flatnonzero((least == _NO_NUMBER) & has_all)
            at = at if rows is None else rows[at]
            if len(at):
                codes = {name: codes_at(arrays[name], at) for name in self.coded}
                plain = {
                    name: arr
                    for name, arr in arrays.items()
                    if name not in codes and name != SELECTION_COL
                }
                if plain:
                    plain = dict(take_all_columns(plain, at, late=False))
                others = self._apart({**plain, **codes, INPUT_ROW: at + start})
        if partial is None:
            return NumberedBatch(out, others)
        counted = out.pop(SELECTION_COL)
        out[INPUT_ROW] = np.arange(start, start + n, dtype=np.int64)
        if not counted.all():
            out = dict(take_all_columns(out, np.flatnonzero(counted), late=False))
        return NumberedBatch(partial(out), others, grouped=True)

    def let_go(self) -> None:
        """Give the memory back."""
        self._release(self.nbytes)
        self.nbytes = 0

    def with_texts(self, arrays: ArrayDict, late: bool = False) -> ArrayDict:
        """``arrays`` with the texts of the numbers in it, once all batches are
        taken. If ``late``, they need not be gathered yet."""
        out: dict[str, LateColumn | ArrayLike] = dict(arrays)
        for name, kind in self.kinds.items():
            texts, starts = self._all_texts(name)
            numbers = np.asarray(arrays[name], dtype=np.int64)
            rows = starts[numbers & (_REGIONS - 1)] + (numbers >> _REGION_BITS)
            if late and pa.types.is_large_string(kind):
                out[name] = LateColumn(texts, rows)
                continue
            column = LateColumn(texts, rows).gather()
            out[name] = column.cast(kind)
        return with_late(out)

    def _all_texts(self, name: str) -> tuple[pa.Array, np.ndarray]:
        """The texts of ``name`` one region after the other, and the rows where the
        regions begin."""
        if name not in self._texts:
            ids = self._ids.pop(name)
            sizes = ids.sizes()
            starts = np.zeros((_REGIONS + 1, 2), dtype=np.int64)
            np.cumsum(sizes, axis=0, out=starts[1:])
            rows, size = starts[-1].tolist()
            ends = np.zeros(rows + 1, dtype=np.int64)
            data = np.empty(size, dtype=np.uint8)

            def move(r: int) -> None:
                (lo, begin), (hi, end) = starts[r : r + 2].tolist()
                ids.move_out(r, ends[lo + 1 : hi + 1], data[begin:end], begin)

            list(shared_pool("lazy-parts").map(move, range(_REGIONS)))
            buffers = [None, pa.py_buffer(ends), pa.py_buffer(data)]
            texts = pa.Array.from_buffers(pa.large_string(), rows, buffers)
            self._texts[name] = texts, starts[:-1, 0]
        return self._texts[name]


def _numbers_at(
    arr: ArrayLike, rows: np.ndarray | None, ids: TextIds, coded: bool
) -> np.ndarray:
    """The numbers of the texts ``arr``, or of its ``rows``."""
    assert not isinstance(arr, np.ndarray)
    if rows is not None:
        # (no text that only other rows have)
        arr = _used(codes_at(arr, rows)) if coded else arr.take(pa.array(rows))
    return text_numbers(arr, ids)[0]


def _used(arr: pa.ChunkedArray) -> pa.ChunkedArray:
    """The codes ``arr`` without the values of dictionaries that no row has."""
    kind = arr.type.value_type
    out = []
    for chunk in arr.chunks:
        codes = chunk.indices.dictionary_encode()
        values = chunk.dictionary.take(codes.dictionary)
        out.append(pa.DictionaryArray.from_arrays(codes.indices, values))
    return pa.chunked_array(out, pa.dictionary(pa.int32(), kind))


def text_keys(
    arrays: ArrayDict,
    group_cols: list[str],
    specs: list[AggSpec],
    coded: Mapping[str, pa.DataType],
) -> dict[str, pa.DataType]:
    """The text columns among the keys that numbers can stand for, with their
    types: no aggregate reads them, but to count them."""
    read = {col for _, col, func in specs if func != "count"}
    out = {}
    for name in group_cols:
        arr = arrays[name]
        kind = coded.get(name) or getattr(arr, "type", None)
        if name not in read and is_text_type(kind):
            out[name] = kind
    return out
