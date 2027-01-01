"""
How many rows the nodes of a plan return, for deciding how rows move.

The engine takes an inner join to return as many rows as its smaller input,
which is good enough to pick a build side. Here a join between a large table
and a small one would then count as small and be sent to every worker. So a
join is taken to look up, for each row of the table with more rows, a row of
the other one, of which filters may have removed some.

``known`` has the sizes that are not estimates: those of finished stages.
"""

from __future__ import annotations

from copy import copy
from dataclasses import (
    dataclass,
    replace,
)
from typing import TYPE_CHECKING

from pandas.lazy.optimize.equal_keys import share_of_repeated
from pandas.lazy.plan import (
    CSVSource,
    Filter,
    Join,
    LogicalPlan,
    ParquetSource,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pandas.lazy.optimize.cardinality import ColumnStats
    from pandas.lazy.types import Schema


@dataclass(frozen=True)
class Size:
    """A number of rows, and how many there would be without filters."""

    rows: float
    unfiltered: float

    @property
    def kept(self) -> float:
        """The share of the rows that filters left."""
        return min(self.rows / self.unfiltered, 1.0) if self.unfiltered else 1.0


class Sizes:
    """``before``: the sizes of the same plan with less of it known."""

    def __init__(self, known: Mapping[int, int], before: Sizes | None = None) -> None:
        # by the id of the node
        self.known = known
        # of files, which do not change while a query runs (with the node, so that
        # its id stays its own)
        self._files: dict[int, tuple[LogicalPlan, Size | None]] = (
            {} if before is None else before._files
        )
        self._sizes: dict[int, Size | None] = {}

    def rows(self, node: LogicalPlan) -> int | None:
        size = self.of(node)
        return None if size is None else round(size.rows)

    def of(self, node: LogicalPlan) -> Size | None:
        """The size of ``node``'s output, None when nothing is known."""
        if id(node) not in self._sizes:
            if isinstance(node, (ParquetSource, CSVSource)):
                if id(node) not in self._files:
                    self._files[id(node)] = node, self._estimated(node)
                _, size = self._files[id(node)]
            else:
                size = self._estimated(node)
            if (rows := self.known.get(id(node))) is not None:
                size = Size(rows, max(rows, size.unfiltered if size else 0))
            self._sizes[id(node)] = size
        return self._sizes[id(node)]

    def _estimated(self, node: LogicalPlan) -> Size | None:
        if isinstance(node, ParquetSource) and node.predicate is not None:
            whole = replace(node, predicate=None)
            return self._estimated(Filter(whole, node.predicate))
        inputs = [self.of(child) for child in node.children()]
        if isinstance(node, Join):
            left, right = inputs
            if left is None or right is None:
                return None
            return _joined(node.how, left, right, share_of_repeated(node))
        # what the node itself makes of its inputs' sizes
        sized = copy(node)
        for name, value in vars(node).items():
            if isinstance(value, LogicalPlan):
                setattr(sized, name, _Sized(value, self.rows(value)))
            elif name == "inputs":
                several = tuple(_Sized(child, self.rows(child)) for child in value)
                setattr(sized, name, several)
        rows = sized.estimate_row_count()
        if rows is None:
            return None
        if isinstance(node, Filter) and inputs[0] is not None:
            return Size(rows, inputs[0].unfiltered)
        if len(inputs) == 1 and inputs[0] is not None and rows == round(inputs[0].rows):
            # a row for each row
            return inputs[0]
        return Size(rows, rows)


def _joined(how: str, left: Size, right: Size, repeated: float) -> Size:
    """``repeated``: the share of rows that conditions which both sides have kept."""
    if how == "cross":
        rows = left.rows * right.rows
        return Size(rows, rows)
    if left.unfiltered >= right.unfiltered:
        matches = left.rows * min(right.kept / repeated, 1.0)
    else:
        matches = right.rows * min(left.kept / repeated, 1.0)
    unfiltered = max(left.unfiltered, right.unfiltered)
    if how == "inner":
        return Size(max(matches, 1), unfiltered)
    if how == "semi":
        return Size(max(min(matches, left.rows), 1), left.unfiltered)
    if how == "anti":
        return left
    if how == "left":
        return Size(max(matches, left.rows), unfiltered)
    if how == "right":
        return Size(max(matches, right.rows), unfiltered)
    return Size(max(matches, left.rows, right.rows), unfiltered)


@dataclass
class _Sized(LogicalPlan):
    """``node`` with a given number of rows."""

    node: LogicalPlan
    n: int | None

    def children(self) -> list[LogicalPlan]:
        return []

    def _resolve_schema_impl(self) -> Schema:
        return self.node.resolve_schema()

    def _estimate_row_count_impl(self) -> int | None:
        return self.n

    def column_statistics(self, name: str) -> ColumnStats | None:
        return self.node.column_statistics(name)
