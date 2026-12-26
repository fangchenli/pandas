"""A row for each bin of time, for plans that are only written as SQL."""

from __future__ import annotations

from dataclasses import dataclass

from pandas.lazy.plan import LogicalPlan
from pandas.lazy.types import Schema


@dataclass
class AllBins(LogicalPlan):
    """Each bin between the first and the last one of each row of ``input``.

    ``input`` has the bins in its columns ``first`` and ``last``. Those become one,
    ``time``, and the row is there once for each of its values. ``step`` says how far
    apart they are: a number and a unit, such as ``(15, "MINUTE")``. A row without
    bins has none. The engine cannot run this step.
    """

    input: LogicalPlan
    first: str
    last: str
    time: str
    step: tuple[int, str]

    def __post_init__(self) -> None:
        self._cached_schema = None

    def _resolve_schema_impl(self) -> Schema:
        schema = self.input.resolve_schema()
        ends = (self.first, self.last)
        columns = {name: schema[name] for name in schema.names if name not in ends}
        return Schema({**columns, self.time: schema[self.first]})

    def children(self) -> list[LogicalPlan]:
        return [self.input]

    def _estimate_row_count_impl(self) -> int | None:
        return None

    def __repr__(self) -> str:
        number, unit = self.step
        return f"AllBins({self.first} to {self.last} by {number} {unit})"
