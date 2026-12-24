"""
A left, semi or anti join whose tables come batch by batch.

Such a join gives its rows in the left table's order, each left row with its
matches in the right table's order (or once, or not at all), so its result
is that of the left table's batches one after the other. When the left table
is a Parquet scan too big to read whole, or itself the result of a join that
streams, the join takes it batch by batch: the right table is held, with one
lookup of its keys that every batch goes through (``HeldSide``).

A right table that is a Parquet scan too big to read whole is not held:

- A semi or anti join only asks whether a key is among the right table's. Its
  batches are marked in a table of one byte per value of the key's range,
  which the footers give, and let go (``backends.numpy.join.KeyMembers``).
- With a left table that is held, the right one's batches go through a lookup
  of the left's keys (``_through_left``): a left join gives the matches as they
  come, then the left rows that had none.
- When both stream, both are split by key into files and joined group by group
  (``_part_by_part``, physical/join_split.py), unless the right table proves to
  fit.

The last two leave a left join's rows in another order, so they need a
consumer that does not see it (``PhysicalHashJoin.order_free``).

Which sides come in batches is decided from the footers
(``join_memory.streamed_sides``).
"""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
    cast,
)

import numpy as np

from pandas.lazy import engine_entry
from pandas.lazy.backends.arrow.text_keys import (
    TextKeys,
    is_text,
)
from pandas.lazy.backends.numpy.join import KeyMembers
from pandas.lazy.backends.types import is_index_col
from pandas.lazy.physical.base import (
    StreamedBatches,
    empty_schema_arrays,
)
from pandas.lazy.physical.fused import nonzero_rows
from pandas.lazy.physical.groupby_stream import in_one_piece
from pandas.lazy.physical.join import (
    is_i64_key,
    same_type,
    materialized,
    take_all_columns,
    take_or_missing,
    takes_missing,
    with_unmatched,
)
from pandas.lazy.physical.join_split import split_runs
from pandas.lazy.physical.late import (
    n_rows,
    raw_items,
    raw_update,
    with_late,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterable,
        Iterator,
    )

    from pandas.lazy.backends.types import (
        ArrayDict,
        ArrayLike,
    )
    from pandas.lazy.physical.base import (
        ExecutionContext,
        PhysicalPlan,
    )
    from pandas.lazy.physical.join import PhysicalHashJoin

# A byte per value of the right table's key range, up to this many values,
# answers a semi or anti join; past it (or 32 a row) the keys are hashed
_MEMBER_MIN_SPAN = 1 << 24
_MEMBER_SPAN_PER_ROW = 32


def side_batches(
    join: PhysicalHashJoin, context: ExecutionContext
) -> Iterator[ArrayDict]:
    """``join``'s result in parts: one per batch of its left table, or of its
    right one when only that streams."""
    context.index_names = [None]
    context.index_is_multi = False
    left, right = join.left, join.right
    parts: Iterator[ArrayDict]
    if not isinstance(right, StreamedBatches):
        arrays = materialized(right.execute(context.clone_for_subplan()))
        parts = _joined(HeldSide(join, context, arrays), _batches(left, context))
    elif right.key_range is not None:
        members = _marked(join, right, context)
        held = HeldSide(join, context, members=members)
        parts = _joined(held, _batches(left, context))
    elif not isinstance(left, StreamedBatches):
        arrays = materialized(left.execute(context.clone_for_subplan()))
        left_arrays = in_one_piece(without_index(arrays))
        parts = _through_left(join, context, left_arrays, right)
    elif right.split is not None:
        parts = _part_by_part(join, context, left, right)
    else:
        held = HeldSide(join, context, right.execute(context))
        parts = _joined(held, left.execute_batches(context))
    budget = context.memory_budget
    given = False
    for part in parts:
        given = True
        yield part
        if budget is not None:
            # (see join_stream.chain_batches)
            budget.trim()
    if not given:
        # no left rows
        yield join.widened(
            join._join_arrays(
                context,
                empty_schema_arrays(left.output_schema),
                empty_schema_arrays(right.output_schema),
            )
        )


def _batches(side: PhysicalPlan, context: ExecutionContext) -> Iterator[ArrayDict]:
    if isinstance(side, StreamedBatches):
        yield from side.execute_batches(context)
    else:
        yield materialized(side.execute(context.clone_for_subplan()))


def _joined(held: HeldSide, batches: Iterable[ArrayDict]) -> Iterator[ArrayDict]:
    """Each batch of the left table joined to the held right one."""
    try:
        for batch in batches:
            if n_rows(batch):
                yield held.joined_to(batch)
    finally:
        held.release()


def _marked(
    join: PhysicalHashJoin, right: StreamedBatches, context: ExecutionContext
) -> KeyMembers:
    """The keys of a right table that is not held."""
    assert right.key_range is not None
    low, high = right.key_range
    members = KeyMembers(low, high - low + 1)
    [(_, key)] = join.key_pairs() or []
    for batch in right.execute_batches(context):
        keys = batch[key]
        assert is_i64_key(keys), "the key is planned as integers"
        members.mark(cast("np.ndarray", keys))
    return members


def _part_by_part(
    join: PhysicalHashJoin,
    context: ExecutionContext,
    left: StreamedBatches,
    right: StreamedBatches,
) -> Iterator[ArrayDict]:
    """Both tables stream: the right one is held if it fits after all, else
    both are split by key and joined group by group."""
    assert right.split is not None
    runs = split_runs(
        None,
        context,
        [left, right],
        0,
        {1: right.split},
        keep_unmatched=join.how != "semi",
    )
    for i, run in enumerate(runs):
        if i:
            join.order_dropped.seen = True
        # (one group's rows are let go before the next one's are read)
        yield from _joined(HeldSide(join, context, run.tables[1]()), run.batches)


def _through_left(
    join: PhysicalHashJoin,
    context: ExecutionContext,
    left: ArrayDict,
    right: StreamedBatches,
) -> Iterator[ArrayDict]:
    """The right table's batches through a lookup of the left one's keys. A
    semi or anti join notes which keys were seen; a left join gives the
    matches as they come and last the left rows without one."""
    pairs = join.key_pairs() or []
    shared = {a for a, b in pairs if a == b}
    empty = empty_schema_arrays(right.output_schema)
    lookup = own = None
    if n_rows(left) and join._suffixed_columns(left, empty, shared) is not None:
        own = _Keys.of([left[a] for a, _ in pairs], join)
        if own is not None:
            lookup = _key_lookup(own.cols, distinct=join.how != "left")
    if lookup is None or own is None:
        held = HeldSide(join, context, right.execute(context))
        yield from _joined(held, [left])
        return

    def matches(batch: ArrayDict) -> tuple[np.ndarray, np.ndarray]:
        keys = own.numbered([batch[b] for _, b in pairs])
        assert keys is not None, "the keys are planned as the left's"
        return lookup.matches(keys)

    try:
        if join.how != "left":
            found = np.zeros(lookup.n, dtype=bool)
            for batch in right.execute_batches(context):
                found[matches(batch)[1]] = True
            rows, at = lookup.matches(own.cols)
            keep = np.zeros(n_rows(left), dtype=bool)
            keep[rows] = found[at]
            if join.how == "anti":
                keep = ~keep
            yield take_all_columns(left, nonzero_rows(keep))
            return
        join.order_dropped.seen = True
        alone = np.ones(n_rows(left), dtype=bool)
        given = False
        for batch in right.execute_batches(context):
            batch = without_index(materialized(batch))
            empty = {n: a[:0] for n, a in batch.items()}
            right_rows, left_rows = matches(batch)
            if len(left_rows):
                alone[left_rows] = False
                given = True
                yield _row_pairs(join, left, left_rows, batch, right_rows)
        rest = nonzero_rows(alone)
        if len(rest) or not given:
            nowhere = np.full(len(rest), -1, dtype=np.int64)
            yield _row_pairs(join, left, rest, empty, nowhere)
    finally:
        lookup.release()


class _Keys:
    """The key columns of a table that is held as the integers its lookup
    takes, ``cols``: text by its number (``TextKeys``)."""

    def __init__(self, cols: list[np.ndarray], texts: list[TextKeys | None]) -> None:
        self.cols = cols
        self.texts = texts

    @classmethod
    def of(cls, keys: list[ArrayLike], join: PhysicalHashJoin) -> _Keys | None:
        """None when a key is neither integers nor text."""
        cols: list[np.ndarray] = []
        texts: list[TextKeys | None] = []
        for key in keys:
            text = None
            if is_text(key):
                text = TextKeys(key, match_missing=join.how == "left")
                key = text.codes
            elif not is_i64_key(key):
                return None
            cols.append(cast("np.ndarray", key))
            texts.append(text)
        return cls(cols, texts)

    def numbered(self, keys: list[ArrayLike]) -> list[np.ndarray] | None:
        """The key columns of a batch that is joined to the table as the
        same integers; None when they are of another kind."""
        cols = []
        for key, text in zip(keys, self.texts, strict=True):
            if text is not None and is_text(key):
                key = text.find(key)
            elif text is not None or not is_i64_key(key):
                return None
            cols.append(cast("np.ndarray", key))
        return cols


def _key_lookup(cols: list[np.ndarray], distinct: bool) -> Any:
    """The lookup of the key columns ``cols``; None when two of them do not
    fit one number."""
    try:
        return engine_entry.key_lookup(cols, distinct=distinct)
    except OverflowError:
        return None


def _row_pairs(
    join: PhysicalHashJoin,
    left: ArrayDict,
    left_rows: np.ndarray,
    right: ArrayDict,
    right_rows: np.ndarray,
) -> ArrayDict:
    """The rows of a left join from its row pairs, right row -1 for none."""
    shared = {a for a, b in join.key_pairs() or [] if a == b}
    renamed = join._suffixed_columns(left, right, shared)
    assert renamed is not None
    left, right = renamed
    wanted = with_late({n: a for n, a in raw_items(right) if n not in shared})
    out: ArrayDict = {}
    raw_update(out, take_all_columns(left, left_rows))
    raw_update(out, take_or_missing(wanted, right_rows))
    return join.widened(join._reorder_columns(with_late(out)))


class HeldSide:
    """The right table of ``join``, ``arrays`` or just the ``members`` that
    its keys are, with the lookup of its keys, for the left table's
    batches."""

    def __init__(
        self,
        join: PhysicalHashJoin,
        context: ExecutionContext,
        arrays: ArrayDict | None = None,
        members: KeyMembers | None = None,
    ) -> None:
        self.join = join
        self.context = context
        pairs = join.key_pairs()
        assert pairs is not None
        self.left_keys = [left for left, _ in pairs]
        self.right_keys = [right for _, right in pairs]
        self.arrays: ArrayDict = {}
        self.keys: _Keys | None = None
        self.lookup = None
        self.members = members
        if arrays is not None:
            # (every batch gathers from its columns: no late ones, and none
            # in many chunks)
            self.arrays = in_one_piece(dict(without_index(arrays).items()))
            self._build()

    def _build(self) -> None:
        """The lookup of the held keys; none when they are not of the kinds
        planned, and each batch then runs the join by itself."""
        self.keys = _Keys.of([self.arrays[k] for k in self.right_keys], self.join)
        if self.keys is None:
            return
        cols = self.keys.cols
        only_asks = self.join.how != "left"
        if only_asks and len(cols) == 1 and len(cols[0]):
            span = max(_MEMBER_MIN_SPAN, _MEMBER_SPAN_PER_ROW * len(cols[0]))
            self.members = KeyMembers.of(cols[0], span)
            if self.members is not None:
                if is_i64_key(self.arrays[self.right_keys[0]]):
                    # (``_right_arrays`` has the keys from the members)
                    self.arrays = {}
                return
        self.lookup = _key_lookup(cols, only_asks)

    def joined_to(self, left: ArrayDict) -> ArrayDict:
        """The join of one batch of the left table."""
        left = without_index(materialized(left))
        join = self.join
        keys = [left[k] for k in self.left_keys]
        out = None
        cols = None
        if self.keys is not None:
            cols = self.keys.numbered(keys)
        elif self.members is not None and all(map(is_i64_key, keys)):
            # (the keys of a table that was only marked)
            cols = cast("list[np.ndarray]", keys)
        if cols is not None:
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
        if not all(same_type(left[k], self.arrays[k]) for k in shared):
            return None
        if self.join._suffixed_columns(left, self.arrays, shared) is None:
            return None
        if not all(map(takes_missing, self.arrays.values())):
            return None
        assert self.lookup is not None
        n_left = len(cols[0])
        left_rows, right_rows = self.lookup.matches(cols)
        matches = None
        if not self.lookup.unique:
            matches = np.bincount(left_rows, minlength=n_left)
        left_rows, right_rows = with_unmatched(left_rows, right_rows, n_left, matches)
        return _row_pairs(self.join, left, left_rows, self.arrays, right_rows)

    def release(self) -> None:
        if self.lookup is not None:
            self.lookup.release()


def without_index(arrays: ArrayDict) -> ArrayDict:
    """``arrays`` without the columns of a source's index: nobody reads the
    index of a join that streams."""
    if not any(map(is_index_col, dict.keys(arrays))):
        return arrays
    return with_late({n: a for n, a in raw_items(arrays) if not is_index_col(n)})
