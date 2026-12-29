"""The operator of a sort of which only the first rows are wanted."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from pandas.lazy.backends.types import (
    n_rows,
    slice_rows,
)
from pandas.lazy.physical.base import (
    ExecutionContext,
    PhysicalUnary,
    StreamedBatches,
    TiesSeen,
    concat_batches,
)
from pandas.lazy.physical.gather import take_all_columns
from pandas.lazy.physical.late import LateColumns
from pandas.lazy.physical.sort.order import (
    first_in_order,
    sort_keys,
)
from pandas.lazy.physical.sort.sort import sorts_in_parts
from pandas.lazy.physical.sort.ties import (
    check_tied,
    checks_ties,
    tied_rows,
)

if TYPE_CHECKING:
    from pandas.lazy.backends.types import ArrayDict
    from pandas.lazy.expr import Expr
    from pandas.lazy.physical.distinct.distinct import PhysicalDistinct
    from pandas.lazy.physical.groupby.aggregate import PhysicalHashAggregate
    from pandas.lazy.physical.join.hash_join import PhysicalHashJoin
    from pandas.lazy.types import Schema

# Rows that tie at the cut of a top-k: so many times more rows are looked at until all
# are seen, and at most so many
_MORE_TIES = 8
_MOST_TIES = 1 << 16
# Of a larger ``k`` the batches are not cut one by one
_MOST_OF_BATCHES = 10_000


@dataclass
class PhysicalTopK(PhysicalUnary):
    """The first ``k`` rows of a sort, which is not done: only rows that can be among
    them are sorted (``first_in_order``). Of batches, the first ``k`` rows of each are
    kept."""

    k: int
    by: tuple[Expr, ...]
    descending: tuple[bool, ...]
    schema: Schema
    any_ties: bool = False  # as ``PhysicalSort.any_ties``
    # Set by the decision layer when the order of the input was not kept
    # (engine/decisions.py): raise ``TiesSeen`` if two rows tie that decide
    # which rows are kept or their order
    check_ties: bool = False
    # as ``PhysicalSort.tie_sources``
    tie_sources: tuple[
        PhysicalHashAggregate | PhysicalHashJoin | PhysicalDistinct, ...
    ] = dataclasses.field(default=(), compare=False)

    def execute(self, context: ExecutionContext) -> ArrayDict:
        if not (self.check_ties or self.tie_sources) or self.k < 1:
            return self._execute(context)
        # one row more: a tie at the cut decides which rows are kept
        k = self.k + 1
        while True:
            wider = dataclasses.replace(self, k=k, check_ties=False, tie_sources=())
            out = wider._execute(context)
            if not checks_ties(self):
                break
            tied = tied_rows(out, self.by, self.schema)
            # the rows from the last one kept on that do not tie with the next
            ends = np.flatnonzero(~tied[self.k - 1 :])
            if len(tied) + 1 < k or len(ends):
                check_tied(out, tied[: self.k - 1 + ends[0]] if len(ends) else tied)
                break
            # all that tie with it have to be seen, whether they are the same row
            k *= _MORE_TIES
            if k > _MOST_TIES or isinstance(self.input, StreamedBatches):
                raise TiesSeen
        out = dict(out.items())
        return slice_rows(out, 0, self.k) if n_rows(out) > self.k else out

    def _execute(self, context: ExecutionContext) -> ArrayDict:
        if (
            0 < self.k <= _MOST_OF_BATCHES
            and self.input.supports_streaming
            and sorts_in_parts(self)
        ):
            first = [self._first(b) for b in self.input.execute_batches(context) if b]
            whole = concat_batches(first, self.schema)
            return whole if len(first) == 1 else self._first(whole)
        arrays = self.input.execute(context)
        return self._first(arrays)

    def _first(self, arrays: ArrayDict) -> ArrayDict:
        """The first ``k`` rows of ``arrays`` in the order of the sort: late columns
        (physical/late.py) that the sort does not read are taken at these only."""
        keys = sort_keys(arrays, self.by, self.input.output_schema, ranks=True)
        rows = first_in_order(keys, self.descending, self.k)
        return take_all_columns(arrays, rows, late=isinstance(arrays, LateColumns))
