"""
Results that stay on the workers for later queries.

``keep`` of the workers runs a query like ``run`` does, but leaves the rows
where the last stage stored them. A ``KeptSource`` reads them in the plan of
another query, with each partition on the worker that its placement says.

Two queries that read the same kept rows see the same values. When each
computed them again, a sum of floats could differ in its last digits, because
it depends on how the rows were divided.
"""

from __future__ import annotations

from dataclasses import (
    dataclass,
    fields,
    replace,
)
from typing import TYPE_CHECKING
import uuid

from pandas.lazy.distributed.exchange import in_order
from pandas.lazy.plan import (
    DataFrameSource,
    LogicalPlan,
)
from pandas.lazy.types import Schema

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )

    from pandas import DataFrame
    from pandas.lazy.distributed.plan import Placement
    from pandas.lazy.distributed.tasks import Stored
    from pandas.lazy.frame import LazyDataFrame


class Kept:
    """The rows of a result, one stored value per partition.

    They are freed with this object.

    Parameters
    ----------
    names : list of str
        What the store of a runtime calls each partition.
    held : object
        What the runtime needs to bring them to a query, and keeps them.
    get : callable
        Reads a partition in the calling process.
    runtime : type
        The runtime that stored them. Others cannot read them.
    """

    def __init__(
        self,
        names: list[str],
        placement: Placement,
        schema: Schema,
        n_rows: int,
        *,
        held: object,
        get: Callable[[str], Stored],
        runtime: type,
    ) -> None:
        self.names = names
        self.placement = placement
        self.schema = schema
        self._n_rows = n_rows
        self.held = held
        self._get = get
        self.runtime = runtime

    def __len__(self) -> int:
        return self._n_rows

    def __getstate__(self) -> dict[str, object]:
        # a worker gets the partition it needs through its store
        here = ("held", "_get", "runtime")
        return {k: v for k, v in self.__dict__.items() if k not in here}

    def frame(self) -> DataFrame:
        """All rows in their order, in the calling process."""
        parts = [self._get(name) for name in self.names]
        positions = parts[0].positions
        whole = in_order([part.frame for part in parts], positions)
        return whole.drop(columns=list(positions))


@dataclass
class KeptSource(LogicalPlan):
    """Source node for rows that workers kept. ``columns`` narrows it."""

    kept: Kept
    columns: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        self._cached_schema = None

    def _resolve_schema_impl(self) -> Schema:
        if self.columns is None:
            return self.kept.schema
        return Schema({name: self.kept.schema[name] for name in self.columns})

    def children(self) -> list[LogicalPlan]:
        return []

    def _estimate_row_count_impl(self) -> int:
        return len(self.kept)

    def __repr__(self) -> str:
        return f"KeptSource({len(self.kept)} rows)"


def kept_names(n: int) -> list[str]:
    """New names for the partitions of a result, unlike those of any other."""
    result = uuid.uuid4().hex
    return [f"kept-{result}-{i}" for i in range(n)]


def kept_in(root: LogicalPlan) -> Iterator[Kept]:
    """The kept rows that ``root`` reads."""
    if isinstance(root, KeptSource):
        yield root.kept
    for child in root.children():
        yield from kept_in(child)


def with_rows_here(query: LazyDataFrame) -> LazyDataFrame:
    """``query`` for this process: it reads DataFrames, not kept rows."""
    if next(kept_in(query._plan), None) is None:
        return query
    new: dict[int, LogicalPlan] = {}
    frames: dict[int, DataFrame] = {}

    def visit(node: LogicalPlan) -> LogicalPlan:
        if id(node) not in new:
            new[id(node)] = _here(node) if isinstance(node, KeptSource) else _with(node)
        return new[id(node)]

    def _here(node: KeptSource) -> DataFrameSource:
        if id(node.kept) not in frames:
            frames[id(node.kept)] = node.kept.frame()
        return DataFrameSource(frames[id(node.kept)], node.columns)

    def _with(node: LogicalPlan) -> LogicalPlan:
        changed: dict[str, object] = {}
        for field in fields(node):  # type: ignore[arg-type]
            value = getattr(node, field.name)
            if isinstance(value, LogicalPlan):
                changed[field.name] = visit(value)
            elif field.name == "inputs":
                changed[field.name] = tuple(map(visit, value))
        return replace(node, **changed) if changed else node  # type: ignore[type-var]

    return type(query)(visit(query._plan), query._schema)
