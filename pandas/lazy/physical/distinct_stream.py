"""
A distinct over batches (lazy_dev/docs/LARGER_THAN_MEMORY.md).

Keeping the first of each row is decomposable: the distinct rows of a
prefix, followed by the rest, give the same rows in the same order. So the
batches are held until they pass a share of the budget, then made distinct
and kept as one. When some of them repeat, one table of the keys then finds the
new rows of each batch (physical/distinct_one_table.py), as long as they fit in
memory. After that the rows are split by a hash of the columns compared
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

from pandas.lazy.backends.budget import arrays_nbytes
from pandas.lazy.backends.types import is_index_col
from pandas.lazy.naming import fresh_name
from pandas.lazy.physical.base import concat_batches
from pandas.lazy.physical.by_parts import (
    INPUT_ROW,
    KeyParts,
    in_input_order,
    with_input_rows,
    without_input_rows,
)
from pandas.lazy.physical.distinct_one_table import OneTable
from pandas.lazy.physical.distinct_two_passes import distinct_in_two_passes
from pandas.lazy.physical.gather import take_all_columns
from pandas.lazy.physical.late import n_rows
from pandas.lazy.physical.partitions import (
    key_hashes,
    storable,
)
from pandas.lazy.physical.sort_limit import multikey_sort_indices
from pandas.lazy.physical.sort_stream import sorted_stream

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )

    from pandas.lazy.backends.budget import MemoryBudget
    from pandas.lazy.backends.types import ArrayDict
    from pandas.lazy.physical.base import Again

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
) -> tuple[Iterator[ArrayDict], bool]:
    """``distinct`` of all rows of ``batches``, which keeps the first row of
    each value of ``subset`` (None: of all columns), in batches; and whether
    they come in another order than that of the input (never if
    ``ordered``). The input counts as sorted by ``sorted_by`` (name,
    descending). ``again`` reads the batches once more."""
    if sorted_by:
        assert subset is not None
        distinct = functools.partial(_first_sorted, distinct, subset, sorted_by)
    cap = None if budget is None else budget.share(_HELD_SHARE)
    held: list[ArrayDict] = []
    size = total = rows = 0
    sample = _SAMPLE_ROWS
    tried = False
    batches = (batch for batch in batches if n_rows(batch))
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
        repeat = not sorted_by and repeats > _REPEATS
        seen = repeat and n_rows(kept) > _FEW
        can_split = all(storable(arr, name in keys) for name, arr in kept.items())
        table = None
        if repeat and can_split and not tried:
            tried = True
            n_input = None if again is None else again.rows
            table = OneTable.of(kept, total, keys, budget, n_input)
        if table is not None:
            if table.read(batches):
                return table.results(with_rows=False), False
            # (the split goes on from there)
            total = table.total
            batches = itertools.chain(table.left, batches)
            kept = concat_batches(list(table.results(with_rows=True)), None)
            seen = table.pays
        if table is not None or ((size > before * _MANY or seen) and can_split):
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
            return (
                _by_parts(
                    kept,
                    batches,
                    total,
                    distinct,
                    keys,
                    budget,
                    ordered,
                    sorted_by,
                    seen,
                    table if table and table.exact and table.pays else None,
                ),
                not ordered,
            )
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
    drop_seen: bool,
    table: OneTable | None,
) -> Iterator[ArrayDict]:
    """The distinct rows of ``kept`` (of the first ``total`` input rows) and
    the ``batches`` after them, part by part."""
    hashes = functools.partial(key_hashes, keys=keys)
    with KeyParts(hashes, budget, reduce=distinct) as split:
        if table is not None:
            split.start_from(kept, table.table, table.columns)
            del table
        else:
            split.add(kept)
            if drop_seen:
                split.drop_seen(kept, keys)
        del kept
        for batch in batches:
            rows_of = functools.partial(with_input_rows, start=total)
            split.add(batch, rows_of if ordered else None)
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
