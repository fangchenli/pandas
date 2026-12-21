"""
Running a distributed plan in one process, one partition after another.

This is for checking plans, not for speed: every stage runs on every
partition with the single-node engine, and an exchange cuts and concatenates
the frames the stages return. What it cannot run yet raises
``NotImplementedError`` with the reason; it never runs a step on fewer
workers than the plan says.
"""

from __future__ import annotations

import itertools
from dataclasses import (
    dataclass,
    replace,
)
from typing import TYPE_CHECKING

import numpy as np

from pandas.core.util.hashing import hash_array

import pandas as pd
from pandas.lazy.backends.convert import extract_array
from pandas.lazy.backends.spill import canonical_hash_input
from pandas.lazy.distributed.frames import together
from pandas.lazy.distributed.plan import (
    ROW_POSITION,
    Exchange,
    Step,
)
from pandas.lazy.distributed.positions import (
    Rows,
    computed,
    first_position,
    position_names,
)
from pandas.lazy.distributed.summary import (
    Received,
    Summary,
    summary_of,
)
from pandas.lazy.frame import LazyDataFrame
from pandas.lazy.parquet_pieces import find_pieces
from pandas.lazy.plan import (
    CSVSource,
    DataFrameSource,
    ParquetSource,
    Project,
    ResetIndex,
    SetIndex,
)

if TYPE_CHECKING:
    from pandas import DataFrame
    from pandas.lazy.distributed.plan import DistributedPlan
    from pandas.lazy.parquet_pieces import ParquetPieces
    from pandas.lazy.plan import LogicalPlan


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
        (result,) = run.exchanged(plan.result).frames
        return result
    (result,) = run.outputs[id(plan.root)].frames
    return result


@dataclass
class _Frames:
    """One frame per partition, and the columns that are row positions."""

    frames: list[DataFrame]
    positions: tuple[str, ...] = ()

    def rows(self, partition: int) -> Rows:
        return Rows(DataFrameSource(self.frames[partition]), self.positions)


class _Run:
    def __init__(self, plan: DistributedPlan, n_partitions: int) -> None:
        self.n = n_partitions
        self.stage_roots = {id(stage.root) for stage in plan.stages}
        # what each finished stage returned
        self.outputs: dict[int, _Frames] = {}
        self._moved: dict[int, _Frames] = {}
        self._summed_up: dict[int, tuple[Summary, list[Received]]] = {}
        self._pieces: dict[str, list[ParquetPieces]] = {}

    def stage(self, root: Step) -> None:
        """Run the stage that ends in ``root`` on each of its partitions."""
        frames = []
        positions: tuple[str, ...] = ()
        for partition in range(self.n if root.placement.split else 1):
            rows = self._fragment(root, partition)
            positions = rows.positions
            frames.append(_run_plan(rows.plan))
        self.outputs[id(root)] = _Frames(frames, positions)

    # -- a stage as a logical plan -----------------------------------------

    def _fragment(self, step: Step, partition: int) -> Rows:
        """The plan of ``step`` and the steps before it in its stage, reading
        this partition's share of what the stage reads."""
        node = step.node
        if isinstance(node, ParquetSource):
            return Rows(node.part(self._parts(node)[partition]))
        if isinstance(node, DataFrameSource):
            return Rows(node)
        if isinstance(node, CSVSource):
            raise NotImplementedError("a CSV file read in parts")
        if isinstance(node, (SetIndex, ResetIndex)):
            raise NotImplementedError("an index carried between workers")
        (item, *others) = step.inputs
        if isinstance(item, Exchange) and item.kind == "summary":
            assert not others
            return self._with_summary(step, item, partition)
        inputs = [self._input(step, item, partition) for item in step.inputs]
        return computed(step, inputs, partition)

    def _with_summary(self, step: Step, exchange: Exchange, partition: int) -> Rows:
        """``step`` over the partition's rows, which stay where they are, and
        what it receives for the summary of them."""
        sent = self.outputs[id(exchange.input)]
        if id(exchange) not in self._summed_up:
            self._summed_up[id(exchange)] = _sum_up(step.node, sent)
        summary, received = self._summed_up[id(exchange)]
        rows, back = sent.rows(partition), received[partition]
        if summary.reads_neighbours:
            return Rows(summary.computed(rows.plan, back))
        # each row from itself and the aggregates, positions included
        exprs = summary.with_values(back.values)
        node = summary.node
        if isinstance(node, Project):
            typed = summary.typed(exprs, summary.schema)
            node = replace(node, exprs=tuple(typed))
        else:
            node = replace(node, predicate=exprs[0])
        return computed(replace(step, node=node), [rows], partition)

    def _input(self, step: Step, item: Step | Exchange, partition: int) -> Rows:
        if isinstance(item, Exchange):
            rows = self.exchanged(item).rows(partition)
            return replace(rows, everywhere=not item.placement.split)
        if item.placement.split != step.placement.split:
            raise NotImplementedError("an input on one worker beside split ones")
        if id(item) in self.stage_roots:
            return self.outputs[id(item)].rows(partition)
        return self._fragment(item, partition)

    def _parts(self, source: ParquetSource) -> list[ParquetPieces]:
        """The share of the file that each partition reads."""
        if source.path not in self._pieces:
            self._pieces[source.path] = find_pieces(source.path).split(self.n)
        return self._pieces[source.path]

    # -- exchanges ---------------------------------------------------------

    def exchanged(self, exchange: Exchange) -> _Frames:
        """What each partition receives."""
        if id(exchange) not in self._moved:
            self._moved[id(exchange)] = self._exchange(exchange)
        return self._moved[id(exchange)]

    def _exchange(self, exchange: Exchange) -> _Frames:
        kind = exchange.kind
        sent = self.outputs[id(exchange.input)]
        if kind in ("gather", "broadcast"):
            whole = _in_order(sent.frames, sent.positions)
            whole = whole.drop(columns=list(sent.positions))
            return _Frames([whole] * (self.n if kind == "broadcast" else 1))
        if exchange.with_positions and not sent.positions:
            sent = _numbered(sent.frames)
        if ROW_POSITION in exchange.keys:
            whole = _in_order(sent.frames, sent.positions)
            whole = whole.drop(columns=list(sent.positions))
            return _Frames(_runs(whole, self.n))
        if kind == "hash":
            shares = [_by_hash(frame, exchange.keys, self.n) for frame in sent.frames]
        else:
            # where the ranges end depends on all rows
            cut = _range_worker(sent.frames, exchange, self.n)
            shares = [
                [frame[of_row == i] for i in range(self.n)]
                for frame, of_row in zip(sent.frames, cut, strict=True)
            ]
        received = [
            _in_order(list(parts), sent.positions)
            for parts in zip(*shares, strict=True)
        ]
        return _Frames(received, sent.positions)


def _sum_up(node: LogicalPlan, sent: _Frames) -> tuple[Summary, list[Received]]:
    """The summary for ``node`` over the partitions ``sent``, and what each
    of them gets back."""
    summary = summary_of(node)
    assert summary is not None
    summaries = [
        {
            name: _run_plan(plan)
            for name, plan in summary.summaries(sent.rows(partition).plan).items()
        }
        for partition in range(len(sent.frames))
    ]
    aggregates = None
    if summary.aggregates:
        aggregates = _run_plan(summary.merged_aggregates(summaries))
    return summary, summary.received(summaries, aggregates)


def _runs(whole: DataFrame, n: int) -> list[DataFrame]:
    """``n`` runs of consecutive rows of about equal length."""
    ends = [len(whole) * i // n for i in range(n + 1)]
    return [whole[a:b].reset_index(drop=True) for a, b in itertools.pairwise(ends)]


def _numbered(frames: list[DataFrame]) -> _Frames:
    """Partitions of consecutive rows with a position for each row."""
    (name,) = names = position_names(1)
    numbered = [
        frame.assign(**{name: first_position(i) + np.arange(len(frame))})
        for i, frame in enumerate(frames)
    ]
    return _Frames(numbered, names)


def _in_order(frames: list[DataFrame], positions: tuple[str, ...]) -> DataFrame:
    """The rows of ``frames`` by their positions, or one frame after the
    other when they have none."""
    whole = together(frames)
    if not positions:
        return whole
    # stable, for the rows that share a position: they are on one worker
    order = np.lexsort([whole[name].to_numpy() for name in reversed(positions)])
    return whole.take(order).reset_index(drop=True)


def _run_plan(plan: LogicalPlan) -> DataFrame:
    frame = LazyDataFrame(plan, plan.resolve_schema())
    # the plan was optimized before it was cut
    result = frame.collect(use_physical_planner=True, optimize=False)
    assert isinstance(result, pd.DataFrame)
    return result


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


def _range_worker(
    frames: list[DataFrame], exchange: Exchange, n: int
) -> list[np.ndarray]:
    """The worker of each row of each frame: the first rows of the sort go to
    the first worker. Rows with equal first keys share a worker, where the
    other keys of the sort order them."""
    key, descending = exchange.keys[0], exchange.descending[0]
    if key not in frames[0].columns:
        raise NotImplementedError("a range of a computed key")
    codes, uniques = pd.factorize(together(frames)[key])
    rank = pd.Series(uniques).rank(method="first", ascending=not descending)
    worker = (rank.to_numpy(dtype=np.float64) - 1) * n // max(len(uniques), 1)
    # missing keys sort last
    of_row = np.append(worker, n - 1)[codes]
    return np.split(of_row, np.cumsum([len(frame) for frame in frames])[:-1])
