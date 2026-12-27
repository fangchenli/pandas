"""The first, last or middle rows of a table, and the first of each group."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    ClassVar,
)

from pandas.lazy.backends.convert import (
    array_to_pandas,
    frame_of_arrays,
)
from pandas.lazy.backends.types import (
    n_rows,
    slice_rows,
)
from pandas.lazy.physical.base import (
    ExecutionContext,
    PhysicalUnary,
    concat_batches,
)
from pandas.lazy.physical.gather import take_all_columns

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pandas.lazy.backends.types import ArrayDict
    from pandas.lazy.types import Schema


@dataclass
class PhysicalLimit(PhysicalUnary):
    """``n`` rows from row ``offset`` on, or the last ``n`` (offset -1). Batches are
    read until there are enough."""

    n: int
    offset: int
    schema: Schema

    @property
    def supports_streaming(self) -> bool:
        return self.offset != -1 and self.input.supports_streaming

    def execute(self, context: ExecutionContext) -> ArrayDict:
        if self.supports_streaming:
            return concat_batches(list(self.execute_batches(context)), self.schema)
        arrays = self.input.execute(context)
        n = n_rows(arrays)
        start = max(0, n - self.n) if self.offset == -1 else min(self.offset, n)
        return slice_rows(arrays, start, min(start + self.n, n))

    def execute_batches(self, context: ExecutionContext) -> Iterator[ArrayDict]:
        if self.offset == -1:
            yield from self._tail_batches(context)
            return
        skip, left = self.offset, self.n
        # a file scan below reads batch by batch while the limit draws
        before, context.stop_early = context.stop_early, True
        try:
            for batch in self.input.execute_batches(context):
                n = n_rows(batch)
                end = min(n, skip + left)
                if end > skip:
                    yield slice_rows(batch, skip, end)
                    left -= end - skip
                skip = max(0, skip - n)
                if left <= 0:
                    return
        finally:
            context.stop_early = before

    def _tail_batches(self, context: ExecutionContext) -> Iterator[ArrayDict]:
        """The last ``n`` rows, holding only the batches that can still have them."""
        kept: deque[ArrayDict] = deque()
        rows = 0
        for batch in self.input.execute_batches(context):
            if not n_rows(batch):
                continue
            kept.append(batch)
            rows += n_rows(batch)
            while kept and rows - n_rows(kept[0]) >= self.n:
                rows -= n_rows(kept.popleft())
        for batch in kept:
            n = n_rows(batch)
            yield slice_rows(batch, max(0, rows - self.n), n)
            rows = self.n


@dataclass
class PhysicalGroupByHead(PhysicalUnary):
    """The first ``n`` rows of each group, in the order of the input."""

    is_pipeline_breaker: ClassVar[bool] = True

    group_keys: tuple[str, ...]
    n: int
    schema: Schema

    def execute(self, context: ExecutionContext) -> ArrayDict:
        arrays = self.input.execute(context)
        names = list(self.group_keys)
        keys = frame_of_arrays({name: array_to_pandas(arrays[name]) for name in names})
        rows = keys.groupby(names, sort=False).head(self.n).index.to_numpy()
        return take_all_columns(arrays, rows, late=False)
