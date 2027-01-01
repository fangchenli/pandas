"""Into how many parts to divide the rows of a query."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from pandas.lazy.distributed.kept import KeptSource
from pandas.lazy.plan import CSVSource

if TYPE_CHECKING:
    from pandas.lazy.distributed.plan import (
        DistributedPlan,
        Exchange,
    )

# What a task holds of the largest rows that move. Smaller parts would make tasks
# cheaper in memory only, and the engine is slower on few rows.
PART_BYTES = 2 << 30
# the rows that move are stored apart for each pair of parts
MOST_PARTS = 128
# of a text in memory, and of any other value
_TEXT_BYTES, _VALUE_BYTES = 20, 8


def parts_for(plan: DistributedPlan, at_a_time: int) -> int:
    """A multiple of ``at_a_time``, the tasks that run at the same time: one part
    for each, or several when the rows that move are many."""
    for step in plan.steps:
        if isinstance(step.node, KeptSource):
            # its rows are divided already
            return len(step.node.kept.names)
    read, dropped = 0, 1.0
    for step in plan.steps:
        if step.inputs:
            continue
        rows = step.rows or 0
        if isinstance(step.node, CSVSource) and step.node.predicate is not None:
            # nothing is known about the values, perhaps the filter drops no row
            whole = replace(step.node, predicate=None).estimate_row_count() or 0
            dropped = max(dropped, whole / max(rows, 1))
            rows = max(rows, whole)
        read += rows
    # (an estimate for several joins can be far more than what the files have)
    largest = max(
        (
            min((e.input.rows or 0) * dropped, read) * _width(e)
            for e in plan.exchanges
            if e.kind in ("hash", "range")
        ),
        default=0,
    )
    most = max(MOST_PARTS // at_a_time, 1)
    times = round(largest / PART_BYTES / at_a_time)
    return at_a_time * min(max(times, 1), most)


def _width(exchange: Exchange) -> int:
    """About how many bytes a row has that ``exchange`` moves."""
    schema = exchange.input.node.resolve_schema()
    return sum(
        _TEXT_BYTES if schema[name].is_string() else _VALUE_BYTES
        for name in schema.names
    )
