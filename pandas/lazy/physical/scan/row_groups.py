"""
Row groups that a comparison rules out by their statistics.

Arrow's own test (``split_by_row_group``) does this from pyarrow 27 on. Before, it keeps
every row group with a missing value in the column that is compared.
"""

from __future__ import annotations

from dataclasses import dataclass
import datetime
from typing import (
    TYPE_CHECKING,
    Any,
    Protocol,
)

import numpy as np

from pandas.lazy.expr_props import split_conjuncts
from pandas.lazy.ir import (
    Call,
    FieldRef,
    Literal,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pyarrow.parquet as pq

    from pandas.lazy.expr import Expr

# What a comparison is with its sides turned
_TURNED = {
    "less": "greater",
    "less_equal": "greater_equal",
    "greater": "less",
    "greater_equal": "less_equal",
    "equal": "equal",
}
# (the numbers compared as they are: eager rounds a value to compare it with a float32)
_NUMBERS = (int, float, np.integer)
_PLAIN_TYPES = ("INT32", "INT64", "DOUBLE")


class RowGroupTest(Protocol):
    """A condition on one column of a file."""

    @property
    def column(self) -> str: ...

    def rules_out(self, column: pq.ColumnChunkMetaData) -> bool:
        """Whether the statistics of the column in a row group tell that no row of it
        meets the condition."""
        ...


@dataclass(frozen=True)
class Comparison:
    """``column`` compared with a number or a time."""

    column: str
    function: str
    value: Any

    def rules_out(self, column: pq.ColumnChunkMetaData) -> bool:
        stats = column.statistics
        if (
            stats is None
            or not stats.has_min_max
            or column.physical_type not in _PLAIN_TYPES
        ):
            return False
        low, high, value = stats.min, stats.max, self.value
        try:
            if self.function == "less":
                return bool(low >= value)
            if self.function == "less_equal":
                return bool(low > value)
            if self.function == "greater":
                return bool(high <= value)
            if self.function == "greater_equal":
                return bool(high < value)
            return bool(low > value or high < value)
        except TypeError:
            # (a time compared with a number, or without its zone)
            return False


def comparisons(predicate: Expr | None) -> list[Comparison]:
    """The comparisons with a value that all rows kept by ``predicate`` meet."""
    found = []
    for part in [] if predicate is None else split_conjuncts(predicate._ir):
        if not (isinstance(part, Call) and part.function in _TURNED):
            continue
        left, right = part.args
        function = part.function
        if isinstance(left, Literal):
            left, right, function = right, left, _TURNED[function]
        if (
            isinstance(left, FieldRef)
            and isinstance(right, Literal)
            and isinstance(right.value, (*_NUMBERS, datetime.date))
            and not isinstance(right.value, bool)
        ):
            found.append(Comparison(left.name, function, right.value))
    return found


def groups_left(
    metadata: pq.FileMetaData, groups: set[int], tests: Sequence[RowGroupTest]
) -> set[int]:
    """The row groups of a file, among ``groups``, that none of the ``tests`` rules
    out."""
    if not tests:
        return groups
    columns = {metadata.schema.column(i).path: i for i in range(metadata.num_columns)}
    placed = [(columns[t.column], t) for t in tests if t.column in columns]
    left = set()
    for number in groups:
        group = metadata.row_group(number)
        if not any(test.rules_out(group.column(place)) for place, test in placed):
            left.add(number)
    return left
