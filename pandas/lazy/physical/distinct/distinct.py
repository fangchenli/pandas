"""The operator of a distinct."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    ClassVar,
)

import numpy as np

from pandas.lazy.backends.numpy.distinct import first_rows
from pandas.lazy.backends.types import is_index_col
from pandas.lazy.physical.base import (
    ExecutionContext,
    OrderDropped,
    PhysicalUnary,
    StreamedBatches,
    concat_batches,
)
from pandas.lazy.physical.distinct.equality import (
    equality_columns,
    first_rows_of_numbers,
)
from pandas.lazy.physical.distinct.stream import distinct_batches
from pandas.lazy.physical.gather import take_all_columns
from pandas.lazy.physical.sort.order import order_by_columns

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pandas.lazy.backends.types import ArrayDict
    from pandas.lazy.types import Schema


@dataclass
class PhysicalDistinct(PhysicalUnary):
    """The first of the rows that are the same in ``subset``, or in all columns."""

    is_pipeline_breaker: ClassVar[bool] = True

    subset: tuple[str, ...] | None
    schema: Schema
    # Set by the decision layer: nothing sees the order of its rows, or
    # only sorts that check for ties when ``order_dropped`` says that it
    # gave them in another
    order_free: bool = False
    order_dropped: OrderDropped = dataclasses.field(
        default_factory=OrderDropped, compare=False, repr=False
    )
    # That is so only as long as the sorts above find no ties
    ties_checked: bool = False
    # The rows count as in the order of these columns (name, descending): the
    # sort that sat right below, of a table too large to hold (set by the
    # pipeline engine: physical/groupby/over_sort.py). The input has them
    # besides the columns of ``schema``.
    sorted_by: tuple[tuple[str, bool], ...] = ()

    def execute(self, context: ExecutionContext) -> ArrayDict:
        if isinstance(self.input, StreamedBatches):
            return concat_batches(list(self.execute_batches(context)), self.schema)
        arrays = self.input.execute(context)
        if self.sorted_by and arrays:
            order = order_by_columns(arrays, self.sorted_by)
            arrays = take_all_columns(arrays, order, late=False)
        return self._without_keys(self._distinct(arrays))

    def _without_keys(self, arrays: ArrayDict) -> ArrayDict:
        """``arrays`` without the columns only ``sorted_by`` needs."""
        if not self.sorted_by:
            return arrays
        names = set(self.schema.names)
        return {n: arr for n, arr in arrays.items() if n in names or is_index_col(n)}

    def execute_batches(self, context: ExecutionContext) -> Iterator[ArrayDict]:
        """The distinct rows of a file scan's or join's batches, in batches
        when they are many (physical/distinct/stream.py)."""
        if not isinstance(self.input, StreamedBatches):
            yield self.execute(context)
            return
        order_seen = not self.order_free
        rows, dropped = distinct_batches(
            self.input.execute_batches(context),
            self._distinct,
            self.subset,
            context.memory_budget,
            order_seen,
            self.sorted_by,
            self.input.again,
            self.input.coded,
        )
        if dropped:
            self.order_dropped.seen = True
        empty = True
        for part in rows:
            empty = False
            yield self._without_keys(part)
        if empty:
            none = concat_batches([], self.input.schema)
            yield self._without_keys(self._distinct(none))

    def _distinct(self, arrays: ArrayDict) -> ArrayDict:
        names = self.subset or [name for name in arrays if not is_index_col(name)]
        if not arrays or not names:
            # (an empty input may have no columns)
            return dict(arrays)
        rows = None
        first = arrays[names[0]]
        if len(names) == 1 and isinstance(first, np.ndarray):
            rows = first_rows_of_numbers(first)
        if rows is None:
            rows = first_rows(
                [c for name in names for c in equality_columns(arrays[name])]
            )
        return take_all_columns(arrays, rows, late=False)
