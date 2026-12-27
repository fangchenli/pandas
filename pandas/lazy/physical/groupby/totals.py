"""
Aggregates of a whole table made of parts of its rows.

An aggregate without keys above a join reads every joined row once. A chain of joins
runs in morsels, so each morsel's rows can be reduced to one, which holds its sums,
counts, minima and maxima, and no column of the joined table is ever put together
(``MorselTotals``, handed to ``PhysicalJoinChain.partial`` by the planner). The partial
results are planned and merged as those of a file read in batches (``partials.py``).
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa

from pandas.lazy.physical.base import PrecomputedInput
from pandas.lazy.physical.groupby.partials import (
    _MERGES,
    _plan,
    _with_floats,
    merged,
    shaped,
    takes_batches,
)

if TYPE_CHECKING:
    from pandas.lazy.backends.types import (
        AggSpec,
        ArrayDict,
        ArrayLike,
    )
    from pandas.lazy.physical.base import ExecutionContext
    from pandas.lazy.physical.groupby.aggregate import PhysicalHashAggregate
    from pandas.lazy.physical.groupby.partials import _Plan


# Before the name of a column of partial results (no name a frame's column can have)
_PART = "\0part:"
_FUNCTIONS = {*_MERGES, "mean"} - {"first", "last"}


class MorselTotals:
    """The aggregates of ``node``, which has no keys, for some rows at a time."""

    keys: tuple[str, ...] = ()

    def __init__(self, node: PhysicalHashAggregate) -> None:
        # (not the plan below it, of which this becomes a part)
        nothing = PrecomputedInput({}, schema=node.input.output_schema)
        self._node = dataclasses.replace(node, input=nothing, totals=None)
        _, self._specs = node._keys_and_specs()
        self.columns = tuple(dict.fromkeys(col for _, col, _ in self._specs))
        self._plan: _Plan | None = None

    @classmethod
    def of(cls, node: PhysicalHashAggregate) -> MorselTotals | None:
        """None if an aggregate cannot be merged, or no column is read."""
        if node.group_by or not takes_batches(node) or node._agg_arguments():
            return None
        _, specs = node._keys_and_specs()
        if not specs or any(func not in _FUNCTIONS for _, _, func in specs):
            return None
        return cls(node)

    def plan_for(self, rows: ArrayDict) -> bool:
        """Settle on the partial results for columns of these types; False if there
        are none for one of them."""
        self._plan = _plan(self._node, [], self._specs, rows)
        return self._plan is not None and self._plan.partial is not None

    def _of(self, rows: ArrayDict, specs: list[AggSpec]) -> ArrayDict:
        return self._node._execute_global_aggregation(rows, specs)

    def is_exact(self, rows: ArrayDict) -> bool:
        """Whether the totals do not depend on which rows are added up first."""
        plan = self._plan
        assert plan is not None and plan.partial is not None
        return not any(
            function not in ("count", "min", "max")
            and (column in plan.floats or not _is_whole(rows[column]))
            for _, column, function in plan.partial
        )

    def reduced(
        self, rows: ArrayDict, n: int, order: np.ndarray | None
    ) -> tuple[ArrayDict, None]:
        """The one row for ``rows``."""
        plan = self._plan
        assert plan is not None and plan.partial is not None
        rows = _with_floats(rows, plan.floats)
        found = _of_floats(rows, plan.partial)
        others = [spec for spec in plan.partial if spec[0] not in found]
        if others:
            found.update(self._of(rows, others))
        return {_PART + name: arr for name, arr in found.items()}, None

    @staticmethod
    def made(arrays: ArrayDict) -> bool:
        """Whether ``arrays`` are partial results: a chain that did not run in
        morsels gives its rows."""
        return any(isinstance(name, str) and name.startswith(_PART) for name in arrays)

    def merged(self, arrays: ArrayDict, context: ExecutionContext) -> ArrayDict:
        """The aggregates of all rows from the partial results."""
        plan = self._plan
        assert plan is not None and plan.merge is not None
        parts = {name.removeprefix(_PART): arr for name, arr in arrays.items()}
        return shaped(self._node, plan, merged(parts, plan.merge, self._of), context)


def _of_floats(rows: ArrayDict, specs: list[AggSpec]) -> ArrayDict:
    """The sums and counts of the float64 columns, a pass for each column."""
    totals = {}
    found: ArrayDict = {}
    for name, column, function in specs:
        values = rows[column]
        if function not in ("sum", "count") or not _is_float64(values):
            continue
        if column not in totals:
            totals[column] = _total(values)
        value = totals[column][function == "count"]
        in_numpy = isinstance(values, np.ndarray)
        found[name] = np.array([value]) if in_numpy else pa.array([value])
    return found


def _is_whole(values: ArrayLike) -> bool:
    if isinstance(values, np.ndarray):
        return values.dtype.kind in "iub"
    return pa.types.is_integer(values.type)


def _is_float64(values: ArrayLike) -> bool:
    if isinstance(values, np.ndarray):
        return values.dtype == np.float64 and values.flags.c_contiguous
    return values.type == pa.float64()


def _total(values: ArrayLike) -> tuple[float, int]:
    from pandas._libs.lazy_fused_agg import float_total

    if isinstance(values, np.ndarray):
        return float_total(values, None, 0)
    total, count = 0.0, 0
    for chunk in values.chunks if isinstance(values, pa.ChunkedArray) else [values]:
        valid, data = chunk.buffers()
        if not len(chunk) or data is None:
            continue
        found = float_total(
            np.frombuffer(data, np.float64, len(chunk), chunk.offset * 8),
            np.frombuffer(valid, np.uint8) if chunk.null_count else None,
            chunk.offset,
        )
        total, count = total + found[0], count + found[1]
    return total, count
