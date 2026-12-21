"""
The work that one worker does for a distributed plan.

A runtime decides where tasks run and where rows are kept (``run.py`` decides
when). This is everything else, so that the simulator and real workers do the
same:

1. ``run_stage`` runs a stage on one partition and stores its rows, whatever
   will read them.
2. Before a stage starts, its exchanges get ready. ``cut`` divides a
   partition's rows among those that receive them. A range and a summary need
   to hear from all partitions first: ``report`` on each, then ``decide`` on
   the coordinator.
3. The stage fetches its share itself.

A task names stages, exchanges and partitions by number, and rows are passed
through a ``Store``.
"""

from __future__ import annotations

from dataclasses import (
    dataclass,
    replace,
)
import time
from typing import (
    TYPE_CHECKING,
    Protocol,
    TypeAlias,
)

import numpy as np

import pandas as pd
from pandas.lazy.distributed.exchange import (
    by_hash,
    by_position,
    by_range,
    in_order,
    range_ends,
    sample,
)
from pandas.lazy.distributed.plan import (
    ROW_POSITION,
    Exchange,
    Stage,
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

    # what a partition tells the coordinator about its rows
    Report: TypeAlias = dict[str, DataFrame]


@dataclass(frozen=True)
class Stored:
    """A partition's rows, and the columns that are row positions."""

    frame: DataFrame
    positions: tuple[str, ...] = ()

    def rows(self) -> Rows:
        return Rows(DataFrameSource(self.frame), self.positions)


class Store(Protocol):
    """Where rows are between tasks, by name."""

    def put(self, name: str, value: Stored | Received) -> None: ...

    def get(self, name: str) -> Stored | Received: ...


@dataclass(frozen=True)
class StageRun:
    """How long a stage took on one partition, and the rows it returned."""

    stage: int
    partition: int
    seconds: float
    rows: int


class Tasks:
    """The tasks of ``plan`` with ``n`` partitions.

    A query can be planned again while it runs (``version``). Stages keep
    their numbers then, exchanges do not.
    """

    def __init__(
        self,
        plan: DistributedPlan,
        n: int,
        store: Store,
        version: int = 0,
        before: Tasks | None = None,
    ) -> None:
        self.plan = plan
        self.n = n
        self.store = store
        self.version = version
        self._stages = {id(stage.root): stage for stage in plan.stages}
        self._by_number = {stage.number: stage for stage in plan.stages}
        self._numbers = {id(e): i for i, e in enumerate(plan.exchanges)}
        self._pieces: dict[str, list[ParquetPieces]] = {}
        # by stage, rows that every partition gets, for the next one here
        self._everywhere: dict[int, Stored] = {}
        if before is not None:
            self._pieces, self._everywhere = before._pieces, before._everywhere

    def partitions(self, stage: Stage) -> range:
        return range(self.n if stage.split else 1)

    def number(self, exchange: Exchange) -> int:
        """The place of ``exchange`` in ``plan.exchanges``."""
        return self._numbers[id(exchange)]

    def sender(self, exchange: Exchange) -> Stage:
        """The stage whose rows ``exchange`` moves."""
        return self.stage_of(exchange.input)

    def stage_of(self, step: Step) -> Stage:
        """The stage that ends in ``step``."""
        return self._stages[id(step)]

    def exchanges_into(self, stage: Stage) -> list[Exchange]:
        """The exchanges that ``stage`` reads."""
        found: list[Exchange] = []

        def visit(step: Step) -> None:
            for item in step.inputs:
                if isinstance(item, Exchange):
                    found.append(item)
                elif id(item) not in self._stages:
                    visit(item)

        visit(stage.root)
        return found

    # -- tasks -------------------------------------------------------------

    def run_stage(self, number: int, partition: int) -> StageRun:
        """Run a stage on a partition and store its rows."""
        start = time.perf_counter()
        rows = self._fragment(self._by_number[number].root, partition)
        result = Stored(run_plan(rows.plan), rows.positions)
        self.store.put(f"stage-{number}-{partition}", result)
        seconds = time.perf_counter() - start
        return StageRun(number, partition, seconds, len(result.frame))

    def report(self, number: int, partition: int) -> Report:
        """What the coordinator needs to know about a partition's rows."""
        exchange = self.plan.exchanges[number]
        sent = self._sent(exchange, partition)
        if exchange.kind == "summary":
            summary = summary_of(self._reader(exchange).node)
            assert summary is not None
            plans = summary.summaries(sent.rows().plan)
            return {name: run_plan(plan) for name, plan in plans.items()}
        if exchange.keys == (ROW_POSITION,):
            sent = _numbered(sent, partition)
            return {"sample": sample(sent.frame, list(sent.positions))}
        if exchange.keys[0] not in sent.frame.columns:
            raise NotImplementedError("a range of a computed key")
        return {"sample": sample(sent.frame, [exchange.keys[0]])}

    def decide(self, number: int, reports: list[Report]) -> DataFrame | None:
        """Combine the reports of all partitions, on the coordinator. Returns
        where the ranges end; what a summary gives each partition is stored."""
        exchange = self.plan.exchanges[number]
        if exchange.kind == "range":
            return range_ends([report["sample"] for report in reports], self.n)
        summary = summary_of(self._reader(exchange).node)
        assert summary is not None
        aggregates = None
        if summary.aggregates:
            aggregates = run_plan(summary.merged_aggregates(reports))
        for i, received in enumerate(summary.received(reports, aggregates)):
            self.store.put(self._name(exchange, i), received)
        return None

    def cut(self, number: int, ends: DataFrame | None, partition: int) -> None:
        """Store a partition's rows apart for each that receives some."""
        exchange = self.plan.exchanges[number]
        sent = self._sent(exchange, partition)
        if exchange.with_positions or exchange.keys == (ROW_POSITION,):
            sent = _numbered(sent, partition)
        if exchange.kind == "hash":
            shares = by_hash(sent.frame, exchange.keys, self.n)
        else:
            assert ends is not None
            shares = self._by_range(exchange, sent, ends)
        for to, share in enumerate(shares):
            stored = Stored(share, sent.positions)
            self.store.put(self._name(exchange, partition, to), stored)

    def received(self, exchange: Exchange, partition: int) -> Stored:
        """The rows that a partition receives."""
        sender = self.sender(exchange)
        senders = self.partitions(sender)
        if exchange.kind in ("hash", "range"):
            parts = [self._stored(self._name(exchange, i, partition)) for i in senders]
            positions = parts[0].positions
            whole = in_order([part.frame for part in parts], positions)
            if exchange.keys != (ROW_POSITION,):
                return Stored(whole, positions)
            # a run of rows: their order is that of the frame
            return Stored(whole.drop(columns=list(positions)))
        # every row, straight from where the stage left them
        if sender.number in self._everywhere:
            return self._everywhere[sender.number]
        parts = [self._sent(exchange, i) for i in senders]
        positions = parts[0].positions
        whole = in_order([part.frame for part in parts], positions)
        received = Stored(whole.drop(columns=list(positions)))
        if exchange.kind == "broadcast":
            self._everywhere[sender.number] = received
        return received

    def result(self) -> DataFrame:
        """The rows of the query, once every stage has run."""
        if self.plan.result is not None:
            return self.received(self.plan.result, 0).frame
        stage = self._stages[id(self.plan.root)]
        return self._stored(f"stage-{stage.number}-0").frame

    # -- rows sent ---------------------------------------------------------

    def _name(self, exchange: Exchange, *partitions: int) -> str:
        return "-".join(
            map(str, ("sent", self.version, self.number(exchange), *partitions))
        )

    def _reader(self, exchange: Exchange) -> Step:
        (step,) = (s for s in self.plan.steps if exchange in s.inputs)
        return step

    def _stored(self, name: str) -> Stored:
        stored = self.store.get(name)
        assert isinstance(stored, Stored)
        return stored

    def _sent(self, exchange: Exchange, partition: int) -> Stored:
        return self._stored(f"stage-{self.sender(exchange).number}-{partition}")

    def _by_range(
        self, exchange: Exchange, sent: Stored, ends: DataFrame
    ) -> list[DataFrame]:
        if exchange.keys == (ROW_POSITION,):
            return by_position(sent.frame, sent.positions, ends, self.n)
        key = exchange.keys[0]
        return by_range(sent.frame, key, exchange.descending[0], ends[key], self.n)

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
        summary = summary_of(step.node)
        assert summary is not None
        back = self.store.get(self._name(exchange, partition))
        assert isinstance(back, Received)
        rows = self._sent(exchange, partition).rows()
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
            rows = self.received(item, partition).rows()
            return replace(rows, everywhere=not item.placement.split)
        if item.placement.split != step.placement.split:
            raise NotImplementedError("an input on one worker beside split ones")
        if (stage := self._stages.get(id(item))) is not None:
            return self._stored(f"stage-{stage.number}-{partition}").rows()
        return self._fragment(item, partition)

    def _parts(self, source: ParquetSource) -> list[ParquetPieces]:
        """The share of the file that each partition reads."""
        if source.path not in self._pieces:
            self._pieces[source.path] = find_pieces(source.path).split(self.n)
        return self._pieces[source.path]


def _numbered(sent: Stored, partition: int) -> Stored:
    """A partition of consecutive rows with a position for each row."""
    if sent.positions:
        return sent
    (name,) = names = position_names(1)
    numbers = first_position(partition) + np.arange(len(sent.frame))
    return Stored(sent.frame.assign(**{name: numbers}), names)


def run_plan(plan: LogicalPlan) -> DataFrame:
    frame = LazyDataFrame(plan, plan.resolve_schema())
    # the plan was optimized before it was cut
    result = frame.collect(use_physical_planner=True, optimize=False)
    assert isinstance(result, pd.DataFrame)
    return result
