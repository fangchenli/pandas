"""
A distinct over batches (lazy_dev/docs/LARGER_THAN_MEMORY.md).

Keeping the first of each row is decomposable: the distinct rows of a
prefix, followed by the rest, give the same rows in the same order. So the
batches are held until they pass a share of the budget, then made distinct
and kept as one. When most of the rows stay, that does not help: they are
split by a hash of the columns compared (physical/by_parts.py), and each
part is made distinct alone.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pandas.lazy.backends.budget import arrays_nbytes
from pandas.lazy.backends.types import is_index_col
from pandas.lazy.physical.base import concat_batches
from pandas.lazy.physical.by_parts import (
    KeyParts,
    in_input_order,
    with_input_rows,
    without_input_rows,
)
from pandas.lazy.physical.groupby_stream import (
    _storable,
)
from pandas.lazy.physical.late import n_rows
from pandas.lazy.physical.partitions import (
    key_hashes,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )

    from pandas.lazy.backends.budget import MemoryBudget
    from pandas.lazy.backends.types import ArrayDict

# The batches held are made distinct when they pass this share of the budget
_HELD_SHARE = 0.15
# ... or this many rows, which tell how many stay
_SAMPLE_ROWS = 1 << 21
# They are split by key when more than this share of them stays
_MANY = 0.5
# Making a part distinct takes about this many times its size
_WORK_FACTOR = 3


def distinct_batches(
    batches: Iterator[ArrayDict],
    distinct: Callable[[ArrayDict], ArrayDict],
    subset: tuple[str, ...] | None,
    budget: MemoryBudget | None,
    ordered: bool,
) -> tuple[Iterator[ArrayDict], bool]:
    """``distinct`` of all rows of ``batches``, which keeps the first row of
    each value of ``subset`` (None: of all columns), in batches; and whether
    they come in another order than that of the input (never if
    ``ordered``)."""
    cap = None if budget is None else budget.share(_HELD_SHARE)
    held: list[ArrayDict] = []
    size = total = rows = 0
    sample = _SAMPLE_ROWS
    batches = (batch for batch in batches if n_rows(batch))
    for batch in batches:
        batch = with_input_rows(batch, total) if ordered else dict(batch.items())
        total += n_rows(batch)
        held.append(batch)
        size += arrays_nbytes(batch)
        rows += n_rows(batch)
        if ((cap is None or size <= cap) and rows < sample) or len(held) == 1:
            continue
        kept = distinct(concat_batches(held, None))
        held = [kept]
        before, size = size, arrays_nbytes(kept)
        keys = _keys(kept, subset)
        if size > before * _MANY and all(
            _storable(arr, name in keys) for name, arr in kept.items()
        ):
            return (
                _by_parts(kept, batches, total, distinct, keys, budget, ordered),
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
    return iter([without_input_rows(kept)]), False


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
) -> Iterator[ArrayDict]:
    """The distinct rows of ``kept`` (of the first ``total`` input rows) and
    the ``batches`` after them, part by part."""
    split = KeyParts(lambda arrays: key_hashes(arrays, keys), budget, reduce=distinct)
    split.add(kept)
    del kept
    for batch in batches:
        split.add(with_input_rows(batch, total) if ordered else dict(batch.items()))
        total += n_rows(batch)
    results = split.results(distinct, _WORK_FACTOR)
    if ordered:
        results = in_input_order(results, budget, total, lambda: split.done)
    yield from results
