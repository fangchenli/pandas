"""
A left, semi or anti join whose tables come batch by batch.

Such a join gives its rows in the left table's order, each left row with its
matches in the right table's order (or once, or not at all), so its result
is that of the left table's batches one after the other. When the left table
is a Parquet scan too big to read whole, or itself the result of a join that
streams, the join takes it batch by batch: the right table is held, with one
lookup of its keys that every batch goes through (``HeldSide``).

A semi or anti join only asks whether a key is among the right table's. When
that table is a Parquet scan too big to read whole, its batches are marked in
a table of one byte per value of the key's range, which the footers give, and
let go (``backends.numpy.join.KeyMembers``).

Which sides come in batches is decided from the footers
(``join_memory.streamed_sides``).
"""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    cast,
)

import numpy as np

from pandas.lazy import engine_entry
from pandas.lazy.backends.numpy.join import KeyMembers
from pandas.lazy.backends.types import is_index_col
from pandas.lazy.physical.base import (
    StreamedBatches,
    empty_schema_arrays,
)
from pandas.lazy.physical.fused import nonzero_rows
from pandas.lazy.physical.join import (
    is_i64_key,
    materialized,
    take_all_columns,
    take_or_missing,
    takes_missing,
    with_unmatched,
)
from pandas.lazy.physical.late import (
    raw_items,
    raw_update,
    with_late,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterable,
        Iterator,
    )

    from pandas.lazy.backends.types import ArrayDict
    from pandas.lazy.physical.base import ExecutionContext
    from pandas.lazy.physical.join import PhysicalHashJoin

# A byte per value of the right table's key range, up to this many values,
# answers a semi or anti join; past it (or 32 a row) the keys are hashed
_MEMBER_MIN_SPAN = 1 << 24
_MEMBER_SPAN_PER_ROW = 32


def side_batches(
    join: PhysicalHashJoin, context: ExecutionContext
) -> Iterator[ArrayDict]:
    """``join``'s result, one part per batch of its left table (one in all
    when that is not streamed)."""
    context.index_names = [None]
    context.index_is_multi = False
    left = join.left
    batches: Iterable[ArrayDict]
    if isinstance(left, StreamedBatches):
        batches = left.execute_batches(context)
    else:
        batches = [materialized(left.execute(context.clone_for_subplan()))]
    held = HeldSide(join, context)
    budget = context.memory_budget
    given = False
    try:
        for batch in batches:
            if not batch or not len(next(iter(dict.values(batch)))):
                continue
            given = True
            yield held.joined_to(batch)
            if budget is not None:
                # (see join_stream.chain_batches)
                budget.trim()
        if not given:
            yield held.joined_to(empty_schema_arrays(left.output_schema))
    finally:
        held.release()


class HeldSide:
    """The right table of ``join`` with the lookup of its keys, for the left
    table's batches."""

    def __init__(self, join: PhysicalHashJoin, context: ExecutionContext) -> None:
        self.join = join
        self.context = context
        pairs = join.key_pairs()
        assert pairs is not None
        self.left_keys = [left for left, _ in pairs]
        self.right_keys = [right for _, right in pairs]
        self.arrays: ArrayDict = {}
        self.lookup = None
        self.members: KeyMembers | None = None
        right = join.right
        if isinstance(right, StreamedBatches):
            self.members = self._marked(right)
            return
        arrays = materialized(right.execute(context.clone_for_subplan()))
        # (every batch gathers from its columns: no late ones)
        self.arrays = dict(without_index(arrays).items())
        self._build()

    def _marked(self, right: StreamedBatches) -> KeyMembers:
        """The keys of a right table that is not held."""
        assert right.key_range is not None
        low, high = right.key_range
        members = KeyMembers(low, high - low + 1)
        (key,) = self.right_keys
        for batch in right.execute_batches(self.context):
            keys = batch[key]
            assert is_i64_key(keys), "the key is planned as integers"
            members.mark(cast("np.ndarray", keys))
        return members

    def _build(self) -> None:
        """The lookup of the held keys; none when they are not the integers
        planned, and each batch then runs the join by itself."""
        keys = [self.arrays[k] for k in self.right_keys]
        if not all(map(is_i64_key, keys)) or not len(keys[0]):
            return
        cols = cast("list[np.ndarray]", keys)
        only_asks = self.join.how != "left"
        if only_asks and len(cols) == 1:
            span = max(_MEMBER_MIN_SPAN, _MEMBER_SPAN_PER_ROW * len(cols[0]))
            self.members = KeyMembers.of(cols[0], span)
            if self.members is not None:
                self.arrays = {}
                return
        try:
            self.lookup = engine_entry.key_lookup(cols, distinct=only_asks)
        except OverflowError:
            pass

    def joined_to(self, left: ArrayDict) -> ArrayDict:
        """The join of one batch of the left table."""
        left = without_index(materialized(left))
        join = self.join
        keys = [left[k] for k in self.left_keys]
        out = None
        if all(map(is_i64_key, keys)):
            cols = cast("list[np.ndarray]", keys)
            if join.how != "left":
                keep = self._kept_rows(cols)
                out = None if keep is None else take_all_columns(left, keep)
            elif self.lookup is not None:
                out = self._left_join(left, cols)
        if out is None:
            out = join._join_arrays(self.context, left, self._right_arrays())
        return join.widened(out)

    def _right_arrays(self) -> ArrayDict:
        """The right table for a batch that does not go through its lookup:
        where only the keys were marked, each of them once."""
        if not self.arrays and self.members is not None:
            (key,) = self.right_keys
            self.arrays = {key: self.members.keys()}
        return self.arrays

    def _kept_rows(self, cols: list[np.ndarray]) -> np.ndarray | None:
        """The rows of a batch that a semi or anti join keeps."""
        semi = self.join.how == "semi"
        if self.members is not None:
            mask = self.members.mask(cols[0])
            return nonzero_rows(mask if semi else ~mask)
        if self.lookup is None:
            return None
        rows, _ = self.lookup.matches(cols)
        if semi:
            return rows
        mask = np.ones(len(cols[0]), dtype=bool)
        mask[rows] = False
        return nonzero_rows(mask)

    def _left_join(self, left: ArrayDict, cols: list[np.ndarray]) -> ArrayDict | None:
        """A batch's left join; None when it needs ``pd.merge``'s rules."""
        shared = {
            a for a, b in zip(self.left_keys, self.right_keys, strict=True) if a == b
        }
        if any(left[k].dtype != self.arrays[k].dtype for k in shared):
            return None
        renamed = self.join._suffixed_columns(left, self.arrays, shared)
        if renamed is None:
            return None
        left, right = renamed
        wanted = with_late({n: a for n, a in raw_items(right) if n not in shared})
        if not all(map(takes_missing, wanted.values())):
            return None
        assert self.lookup is not None
        n_left = len(cols[0])
        left_rows, right_rows = self.lookup.matches(cols)
        matches = None
        if not self.lookup.unique:
            matches = np.bincount(left_rows, minlength=n_left)
        left_rows, right_rows = with_unmatched(left_rows, right_rows, n_left, matches)
        out: ArrayDict = {}
        raw_update(out, take_all_columns(left, left_rows))
        raw_update(out, take_or_missing(wanted, right_rows))
        return self.join._reorder_columns(with_late(out))

    def release(self) -> None:
        if self.lookup is not None:
            self.lookup.release()


def without_index(arrays: ArrayDict) -> ArrayDict:
    """``arrays`` without the columns of a source's index: nobody reads the
    index of a join that streams."""
    if not any(map(is_index_col, dict.keys(arrays))):
        return arrays
    return with_late({n: a for n, a in raw_items(arrays) if not is_index_col(n)})
