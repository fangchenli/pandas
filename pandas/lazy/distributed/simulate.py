"""
Running a distributed plan in one process, one partition after another.

This is for checking plans, not for speed: every stage runs on every
partition with the single-node engine, and an exchange cuts and concatenates
the frames the stages return. What it cannot run yet raises
``NotImplementedError`` with the reason; it never runs a step on fewer
workers than the plan says.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from pandas.core.util.hashing import hash_array

import pandas as pd
from pandas.lazy.backends.convert import extract_array
from pandas.lazy.backends.spill import canonical_hash_input
from pandas.lazy.distributed.plan import (
    ROW_POSITION,
    Exchange,
    Step,
)
from pandas.lazy.distributed.split import split_node
from pandas.lazy.frame import LazyDataFrame
from pandas.lazy.parquet_pieces import find_pieces
from pandas.lazy.plan import (
    Aggregate,
    AsofJoin,
    Concat,
    CSVSource,
    DataFrameSource,
    Distinct,
    Filter,
    GroupByHead,
    Join,
    Limit,
    ParquetSource,
    Project,
    ResetIndex,
    SetIndex,
    Sort,
    TimeRolling,
    TopK,
)

if TYPE_CHECKING:
    from pandas import DataFrame
    from pandas.lazy.distributed.plan import DistributedPlan
    from pandas.lazy.parquet_pieces import ParquetPieces
    from pandas.lazy.plan import LogicalPlan

_ONE_INPUT = (
    Aggregate,
    Distinct,
    Filter,
    GroupByHead,
    Limit,
    Project,
    Sort,
    TimeRolling,
    TopK,
)


def simulate(plan: DistributedPlan, n_partitions: int) -> DataFrame:
    """The result of ``plan`` run on ``n_partitions`` workers.

    Parameters
    ----------
    plan : DistributedPlan
    n_partitions : int
        How many partitions every split stage has.

    Returns
    -------
    DataFrame
    """
    if n_partitions < 1:
        raise ValueError("n_partitions must be at least 1")
    run = _Run(plan, n_partitions)
    for stage in plan.stages:
        run.stage(stage.root)
    if plan.result is not None:
        (result,) = run.exchanged(plan.result)
        return result
    (result,) = run.outputs[id(plan.root)]
    return result


class _Run:
    def __init__(self, plan: DistributedPlan, n_partitions: int) -> None:
        self.n = n_partitions
        self.stage_roots = {id(stage.root) for stage in plan.stages}
        # what each finished stage returned, one frame per partition
        self.outputs: dict[int, list[DataFrame]] = {}
        self._moved: dict[int, list[DataFrame]] = {}
        self._pieces: dict[str, list[ParquetPieces]] = {}

    def stage(self, root: Step) -> None:
        """Run the stage that ends in ``root`` on each of its partitions."""
        frames = []
        for partition in range(self.n if root.placement.split else 1):
            fragment = self._fragment(root, partition)
            frames.append(_run_plan(fragment))
        self.outputs[id(root)] = frames

    # -- a stage as a logical plan -----------------------------------------

    def _fragment(self, step: Step, partition: int) -> LogicalPlan:
        """The plan of ``step`` and the steps before it in its stage, reading
        this partition's share of what the stage reads."""
        node = step.node
        if isinstance(node, ParquetSource):
            return node.part(self._parts(node)[partition])
        if isinstance(node, DataFrameSource):
            return node
        if isinstance(node, CSVSource):
            raise NotImplementedError("a CSV file read in parts")
        if isinstance(node, (SetIndex, ResetIndex)):
            raise NotImplementedError("an index carried between workers")
        inputs = [self._input(step, item, partition) for item in step.inputs]
        if step.role == "whole":
            return _with_inputs(node, inputs)
        halves = split_node(node)
        assert halves is not None
        (source,) = inputs
        return (
            halves.partial(source) if step.role == "partial" else halves.merge(source)
        )

    def _input(self, step: Step, item: Step | Exchange, partition: int) -> LogicalPlan:
        if isinstance(item, Exchange):
            return DataFrameSource(self.exchanged(item)[partition])
        if item.placement.split != step.placement.split:
            raise NotImplementedError("an input on one worker beside split ones")
        if id(item) in self.stage_roots:
            return DataFrameSource(self.outputs[id(item)][partition])
        return self._fragment(item, partition)

    def _parts(self, source: ParquetSource) -> list[ParquetPieces]:
        """The share of the file that each partition reads."""
        if source.path not in self._pieces:
            self._pieces[source.path] = find_pieces(source.path).split(self.n)
        return self._pieces[source.path]

    # -- exchanges ---------------------------------------------------------

    def exchanged(self, exchange: Exchange) -> list[DataFrame]:
        """What each partition receives."""
        if id(exchange) not in self._moved:
            self._moved[id(exchange)] = self._exchange(exchange)
        return self._moved[id(exchange)]

    def _exchange(self, exchange: Exchange) -> list[DataFrame]:
        frames = self.outputs[id(exchange.input)]
        kind = exchange.kind
        if kind == "summary" or ROW_POSITION in exchange.keys:
            raise NotImplementedError("a summary passed between partitions")
        # frames are put together in the order of their partitions, which is
        # the row order when each is a run of consecutive rows
        in_order = kind != "hash" and exchange.input.placement.in_order
        if exchange.with_positions and not in_order:
            raise NotImplementedError("rows that carry their positions")
        if kind == "gather":
            return [_together(frames)]
        if kind == "broadcast":
            return [_together(frames)] * self.n
        if kind == "range":
            key = exchange.keys[0]
            return _by_range(_together(frames), key, exchange.descending[0], self.n)
        shares = [_by_hash(frame, exchange.keys, self.n) for frame in frames]
        return [_together(list(parts)) for parts in zip(*shares, strict=True)]


def _run_plan(plan: LogicalPlan) -> DataFrame:
    frame = LazyDataFrame(plan, plan.resolve_schema())
    # the plan was optimized before it was cut
    result = frame.collect(use_physical_planner=True, optimize=False)
    assert isinstance(result, pd.DataFrame)
    return result


def _with_inputs(node: LogicalPlan, inputs: list[LogicalPlan]) -> LogicalPlan:
    if isinstance(node, (Join, AsofJoin)):
        left, right = inputs
        return replace(node, left=left, right=right)
    if isinstance(node, Concat):
        return replace(node, inputs=tuple(inputs))
    if not isinstance(node, _ONE_INPUT):
        raise NotImplementedError(f"the inputs of {type(node).__name__}")
    return replace(node, input=inputs[0])


def _together(frames: list[DataFrame]) -> DataFrame:
    """The rows of ``frames``, one frame after the other."""
    # a frame without rows may not have the types that values would give it
    filled = [frame for frame in frames if len(frame)]
    if len(filled) <= 1:
        return (filled or frames)[0].reset_index(drop=True)
    first = filled[0].dtypes
    for frame in filled[1:]:
        if not frame.dtypes.equals(first):
            differ = [
                f"{name!r}: {first[name]} and {frame.dtypes[name]}"
                for name in first.index
                if frame.dtypes[name] != first[name]
            ]
            raise TypeError(
                f"partitions disagree about the types of {', '.join(differ)}"
            )
    return pd.concat(filled, ignore_index=True)


def _by_hash(frame: DataFrame, keys: tuple[str, ...], n: int) -> list[DataFrame]:
    """The rows for each of ``n`` workers, in their order. Keys that a join
    or a group-by takes as equal go to the same one, whatever their types."""
    combined = np.zeros(len(frame), dtype=np.uint64)
    for key in keys:
        values = canonical_hash_input(extract_array(frame[key]))
        if values is None:
            values = frame[key].astype(object).to_numpy()
        combined = combined * np.uint64(1_000_003) + hash_array(values)
    worker = combined % np.uint64(n)
    return [frame[worker == i] for i in range(n)]


def _by_range(frame: DataFrame, key: str, descending: bool, n: int) -> list[DataFrame]:
    """The rows for each of ``n`` workers, in their order: the first ones of
    the sort by ``key`` to the first worker. Rows with equal keys share a
    worker, where the other keys of the sort order them."""
    if key not in frame.columns:
        raise NotImplementedError("a range of a computed key")
    codes, uniques = pd.factorize(frame[key])
    rank = pd.Series(uniques).rank(method="first", ascending=not descending)
    worker = (rank.to_numpy(dtype=np.float64) - 1) * n // max(len(uniques), 1)
    # missing keys sort last
    of_row = np.append(worker, n - 1)[codes]
    return [frame[of_row == i] for i in range(n)]
