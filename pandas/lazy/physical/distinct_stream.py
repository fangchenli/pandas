"""
A distinct over batches (lazy_dev/docs/LARGER_THAN_MEMORY.md).

Keeping the first of each row is decomposable: the distinct rows of a
prefix, followed by the rest, give the same rows in the same order. So the
batches are held until they pass a share of the budget, then made distinct
and kept as one. When some of them repeat, one table of the keys then finds the
new rows of each batch (physical/distinct_one_table.py), as long as they fit in
memory. Texts of many values are numbered for it, and read as the codes of the
file where it has them. After that the rows are split by a hash of the columns compared
(physical/by_parts.py), without those whose key was seen (physical/seen_keys.py),
and each part is made distinct alone. Where they hardly repeat and the input can
be read again, it is read twice instead (physical/distinct_two_passes.py).

A distinct right above a sort of a large table keeps the first row by the
sort's keys, which come as columns (``over_sorts`` in groupby/over_sort.py),
and sorts only the rows it keeps, where their order is seen.
"""

from __future__ import annotations

import functools
import itertools
import operator
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa

from pandas.lazy.backends.arrow.text_keys import is_text
from pandas.lazy.backends.budget import arrays_nbytes
from pandas.lazy.backends.convert import concat_parts
from pandas.lazy.backends.numpy.distinct import first_rows
from pandas.lazy.backends.types import is_index_col
from pandas.lazy.naming import fresh_name
from pandas.lazy.physical.base import (
    Again,
    concat_batches,
)
from pandas.lazy.physical.by_parts import (
    INPUT_ROW,
    KeyParts,
    in_input_order,
    with_input_rows,
    without_input_rows,
)
from pandas.lazy.physical.distinct_one_table import (
    OneTable,
)
from pandas.lazy.physical.distinct_two_passes import distinct_in_two_passes
from pandas.lazy.physical.gather import take_all_columns
from pandas.lazy.physical.late import n_rows
from pandas.lazy.physical.partitions import (
    key_hashes,
    storable,
)
from pandas.lazy.physical.sort_limit import (
    equality_columns,
    multikey_sort_indices,
)
from pandas.lazy.physical.sort_stream import sorted_stream
from pandas.lazy.physical.text_codes import (
    rows_at,
    text_codes,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
        Mapping,
    )

    from pandas.lazy.backends.budget import MemoryBudget
    from pandas.lazy.backends.types import (
        ArrayDict,
        ArrayLike,
    )
    from pandas.lazy.physical.seen_keys import (
        KeyTable,
        PackedColumn,
    )

# The batches held are made distinct when they pass this share of the budget
_HELD_SHARE = 0.15
# ... or this many rows, which tell how many stay
_SAMPLE_ROWS = 1 << 21
# They are split by key when more than this share of them stays
_MANY = 0.5
# Batches are looked up in a table of the keys seen when more than this share
# of the rows so far were repeats of others, and more than so many were not
_REPEATS = 0.03
_FEW = 1 << 16
# Repeats within a batch are left out while at most this share of it stays
_FEWER = 0.8
# Making a part distinct takes about this many times its size
_WORK_FACTOR = 3


def distinct_batches(
    batches: Iterator[ArrayDict],
    distinct: Callable[[ArrayDict], ArrayDict],
    subset: tuple[str, ...] | None,
    budget: MemoryBudget | None,
    ordered: bool,
    sorted_by: tuple[tuple[str, bool], ...] = (),
    again: Again | None = None,
    coded: Mapping[str, pa.DataType] | None = None,
) -> tuple[Iterator[ArrayDict], bool]:
    """``distinct`` of all rows of ``batches``, which keeps the first row of
    each value of ``subset`` (None: of all columns), in batches; and whether
    they come in another order than that of the input (never if
    ``ordered``). The input counts as sorted by ``sorted_by`` (name,
    descending). ``again`` reads the batches once more. Those in ``coded`` are
    text columns that come as codes, with the type to have in the result."""
    coded = coded or {}
    batches = (batch for batch in batches if n_rows(batch))
    if sorted_by:
        assert subset is not None
        distinct = functools.partial(_first_sorted, distinct, subset, sorted_by)
    else:
        held, more = _first_batches(batches, budget)
        keys = _keys(held[0], subset) if held else []
        texts = any(_is_text(held[0][name]) for name in keys)
        table = None
        if (
            keys
            and (more or texts)
            and all(
                name in coded or storable(arr, name in keys)
                for batch in held[:1]
                for name, arr in batch.items()
            )
        ):
            n_input = None if again is None else again.rows
            sample = _in_one({name: [b[name] for b in held] for name in keys})
            table = OneTable.of(sample, keys, budget, n_input, coded)
        if table is not None:
            # (when there is no more, nothing is to be read again)
            done = _by_table(
                table,
                held,
                batches,
                distinct,
                keys,
                budget,
                ordered,
                again if more else None,
            )
            if done is not None:
                return done
        batches = itertools.chain(held, batches)
    if coded:
        batches = (rows_at(batch, None, coded) for batch in batches)
        if again is not None:
            again = _as_text(again, coded)
    return _by_halves(batches, distinct, subset, budget, ordered, sorted_by, again)


def _first_batches(
    batches: Iterator[ArrayDict], budget: MemoryBudget | None
) -> tuple[list[ArrayDict], bool]:
    """The first of ``batches``, two or more, that tell how many rows stay; and
    whether there may be others."""
    cap = None if budget is None else budget.share(_HELD_SHARE)
    held: list[ArrayDict] = []
    size = rows = 0
    for batch in batches:
        held.append(batch)
        size += arrays_nbytes(batch)
        rows += n_rows(batch)
        if len(held) > 1 and (rows >= _SAMPLE_ROWS or (cap is not None and size > cap)):
            return held, True
    return held, False


def _in_one(parts: dict[str, list[ArrayLike]]) -> ArrayDict:
    """Columns in one piece, those of codes in chunks."""
    return {
        name: pa.chunked_array(arrs)
        if isinstance(arrs[0], pa.DictionaryArray)
        else concat_parts(arrs, "stream")
        for name, arrs in parts.items()
    }


def _by_table(
    table: OneTable,
    held: list[ArrayDict],
    batches: Iterator[ArrayDict],
    distinct: Callable[[ArrayDict], ArrayDict],
    keys: list[str],
    budget: MemoryBudget | None,
    ordered: bool,
    again: Again | None,
) -> tuple[Iterator[ArrayDict], bool] | None:
    """As ``distinct_batches``, of the batches ``held`` and those after them, while
    they fit in ``table``, and then another way; None, and nothing is read, when
    not even ``held`` fits and its keys need no numbers for values."""
    first = iter(held)
    fits = table.read(first, trial=False)
    if not fits and table.packs_without(held[0]):
        table.close()
        return None
    repeats = table.repeats
    # (two passes cannot number values)
    once = repeats > _REPEATS or again is None or not table.packs_without(held[0])
    if fits and once:
        fits = table.read(batches)
        if fits:
            return table.results(), False
    total = table.total
    handed_on = table.handed_on()
    kept = concat_batches(list(table.results(with_rows=ordered)), None)
    # (there are none when the first batch does not fit)
    drop_seen = bool(kept) and table.pays and repeats > _REPEATS
    coded = table.coded
    if fits:
        assert again is not None
        whole = concat_batches([rows_at(b, None, coded) for b in held], None)
        again = _as_text(again, coded)
        rest = (rows_at(batch, None, coded) for batch in batches)
        in_order = distinct_in_two_passes(whole, repeats, rest, again, keys, budget)
        if in_order is not None:
            return in_order, False
        batches, coded = _after(again.batches(), total), {}
    batches = itertools.chain(table.left, first, batches)
    parts = _by_parts(
        kept,
        batches,
        total,
        distinct,
        keys,
        budget,
        ordered,
        (),
        drop_seen,
        handed_on,
        coded,
    )
    return parts, not ordered


def _as_text(again: Again, coded: Mapping[str, pa.DataType]) -> Again:
    if not coded:
        return again
    return Again(
        lambda: (rows_at(batch, None, coded) for batch in again.batches()), again.rows
    )


def _by_halves(
    batches: Iterator[ArrayDict],
    distinct: Callable[[ArrayDict], ArrayDict],
    subset: tuple[str, ...] | None,
    budget: MemoryBudget | None,
    ordered: bool,
    sorted_by: tuple[tuple[str, bool], ...],
    again: Again | None,
) -> tuple[Iterator[ArrayDict], bool]:
    """As ``distinct_batches``: the rows held are made distinct each time there are
    twice as many, and split by key once that leaves too many."""
    cap = None if budget is None else budget.share(_HELD_SHARE)
    held: list[ArrayDict] = []
    size = total = rows = 0
    sample = _SAMPLE_ROWS
    for batch in batches:
        batch = with_input_rows(batch, total) if ordered else dict(batch.items())
        total += n_rows(batch)
        held.append(batch)
        size += arrays_nbytes(batch)
        rows += n_rows(batch)
        if ((cap is None or size <= cap) and rows < sample) or len(held) == 1:
            continue
        whole = concat_batches(held, None)
        kept = distinct(whole)
        held = [kept]
        repeats = 1 - n_rows(kept) / rows
        before, size = size, arrays_nbytes(kept)
        keys = _keys(kept, subset)
        # (rows after a sort may come before those seen)
        seen = not sorted_by and n_rows(kept) > _FEW and repeats > _REPEATS
        if (size > before * _MANY or seen) and all(
            storable(arr, name in keys) for name, arr in kept.items()
        ):
            if (
                again is not None
                and not sorted_by
                and repeats <= _REPEATS
                and rows == total  # (none were left out before)
            ):
                in_order = distinct_in_two_passes(
                    without_input_rows(whole), repeats, batches, again, keys, budget
                )
                if in_order is not None:
                    return in_order, False
                batches = _after(again.batches(), total)
            del whole
            parts = _by_parts(
                kept, batches, total, distinct, keys, budget, ordered, sorted_by, seen
            )
            return parts, not ordered
        # what stays is not made distinct again until as much comes after it
        rows = n_rows(kept)
        sample = max(sample, 2 * rows)
        if cap is not None:
            cap = max(cap, 2 * size)
    if not held:
        return iter(()), False
    kept = distinct(concat_batches(held, None))
    if sorted_by and ordered:
        order = _sort_order((*sorted_by, (INPUT_ROW, False)), kept)
        kept = dict(take_all_columns(kept, order, late=False))
    return iter([without_input_rows(kept)]), bool(sorted_by) and not ordered


def _after(batches: Iterator[ArrayDict], rows: int) -> Iterator[ArrayDict]:
    """``batches`` without their first ``rows`` rows."""
    for batch in batches:
        n = n_rows(batch)
        if n > rows:
            yield {name: arr[rows:] for name, arr in batch.items()} if rows else batch
        rows = max(rows - n, 0)


def _sort_order(by: tuple[tuple[str, bool], ...], arrays: ArrayDict) -> np.ndarray:
    keys = [arrays[name] for name, _ in by]
    return np.asarray(multikey_sort_indices(keys, tuple(down for _, down in by)))


def _first_sorted(
    distinct: Callable[[ArrayDict], ArrayDict],
    subset: tuple[str, ...],
    sorted_by: tuple[tuple[str, bool], ...],
    arrays: ArrayDict,
) -> ArrayDict:
    """The first row of each value of ``subset`` by ``sorted_by``, ties in the
    order of ``arrays``, as are the rows returned."""
    # (rows with the same value do not differ in these)
    within = tuple(by for by in sorted_by if by[0] not in subset)
    if not within or not n_rows(arrays):
        return distinct(arrays)
    at = _sort_order(within, arrays)
    compared = {name: arrays[name] for name in subset}
    compared = dict(take_all_columns(compared, at, late=False))
    row = fresh_name("__row__", set(subset))
    compared[row] = at
    rows = np.sort(np.asarray(distinct(compared)[row]))
    return dict(take_all_columns(arrays, rows, late=False))


def _keys(arrays: ArrayDict, subset: tuple[str, ...] | None) -> list[str]:
    return list(subset or (name for name in arrays if not is_index_col(name)))


def _by_parts(
    kept: ArrayDict,
    batches: Iterator[ArrayDict],
    total: int,
    distinct: Callable[[ArrayDict], ArrayDict],
    keys: list[str],
    budget: MemoryBudget | None,
    ordered: bool,
    sorted_by: tuple[tuple[str, bool], ...],
    drop_seen: bool = False,
    table: tuple[KeyTable, list[PackedColumn]] | None = None,
    coded: Mapping[str, pa.DataType] | None = None,
) -> Iterator[ArrayDict]:
    """The distinct rows of ``kept`` (of the first ``total`` input rows) and
    the ``batches`` after them, part by part. ``table`` has the keys of
    ``kept``, or ``drop_seen`` makes one, to leave out later rows with them."""
    hashes = functools.partial(key_hashes, keys=keys)
    with KeyParts(hashes, budget, reduce=distinct) as split:
        if table is not None:
            split.start_from(kept, *table)
            del table
        else:
            split.add(kept)
            if drop_seen:
                split.drop_seen(kept, keys)
        del kept
        to_split = _ToSplit(keys, coded or {})
        for batch in batches:
            start = total if ordered else None
            split.add(batch, functools.partial(to_split, start=start))
            total += n_rows(batch)
        results = split.results(distinct, _WORK_FACTOR)
        if ordered and sorted_by and budget is not None:
            by = (*sorted_by, (INPUT_ROW, False))
            names = [name for name, _ in by]
            order = functools.partial(_sort_order, by)
            lead = (operator.itemgetter(names[0]), by[0][1])
            for piece in sorted_stream(results, order, budget, None, names, lead):
                yield without_input_rows(piece)
            return
        if ordered:
            results = in_input_order(results, budget, total, lambda: split.done)
        yield from results


class _ToSplit:
    """A batch as it is split by key: codes as text, but for rows that the codes
    show to repeat others of the batch, while these are many."""

    def __init__(self, keys: list[str], coded: Mapping[str, pa.DataType]) -> None:
        self.keys = keys
        self.coded = coded
        self.pays = any(name in coded for name in keys)

    def __call__(self, arrays: ArrayDict, start: int | None) -> ArrayDict:
        """``arrays``, with its input rows, that begin at ``start``, if not None."""
        if start is not None:
            arrays = with_input_rows(arrays, start)
        if not self.coded:
            return arrays
        rows = None
        if self.pays:
            rows = first_rows(
                [c for name in self.keys for c in self._codes(arrays[name])]
            )
            self.pays = len(rows) < _FEWER * n_rows(arrays)
        return rows_at(arrays, rows, self.coded)

    @staticmethod
    def _codes(arr: ArrayLike) -> list[np.ndarray]:
        if not isinstance(arr, np.ndarray) and pa.types.is_dictionary(arr.type):
            return [text_codes(arr)]
        return equality_columns(arr)


def _is_text(arr: ArrayLike) -> bool:
    if isinstance(arr, np.ndarray):
        return False
    return pa.types.is_dictionary(arr.type) or is_text(arr)
