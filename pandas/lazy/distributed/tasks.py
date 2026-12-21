"""
The work that one worker does for a distributed plan.

A runtime decides where and when tasks run and where rows are kept; this is
everything else, so that the simulator and real workers do the same:

1. ``run_stage``: a stage on one partition, then its rows cut into what each
   receiving partition gets.
2. For an exchange that needs to hear from all partitions first (a range or a
   summary), ``report`` on each partition and ``decide`` on the coordinator.
   A range is cut afterwards, with ``cut``.
3. The stages that read it fetch their share themselves.

A task names stages, exchanges and partitions by number, and rows are passed
through a ``Store``.
"""

from __future__ import annotations

from dataclasses import (
    dataclass,
    replace,
)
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


class Tasks:
    """The tasks of ``plan`` with ``n`` partitions."""

    def __init__(self, plan: DistributedPlan, n: int, store: Store) -> None:
        self.plan = plan
        self.n = n
        self.store = store
        self._stages = {id(stage.root): stage for stage in plan.stages}
        self._numbers = {id(e): i for i, e in enumerate(plan.exchanges)}
        self._pieces: dict[str, list[ParquetPieces]] = {}
        # rows that every partition gets, for the next one on this worker
        self._everywhere: dict[int, Stored] = {}

    def partitions(self, stage: Stage) -> int:
        return self.n if stage.split else 1

    def exchanges_of(self, stage: Stage) -> list[Exchange]:
        """The exchanges that move the rows ``stage`` returns."""
        return [e for e in self.plan.exchanges if e.input is stage.root]

    def number(self, exchange: Exchange) -> int:
        """The place of ``exchange`` in ``plan.exchanges``."""
        return self._numbers[id(exchange)]

    # -- tasks -------------------------------------------------------------

    def run_stage(self, stage: Stage, partition: int) -> int:
        """Run ``stage`` on a partition and store its rows for what reads
        them. Returns their number."""
        rows = self._fragment(stage.root, partition)
        result = Stored(run_plan(rows.plan), rows.positions)
        exchanges = self.exchanges_of(stage)
        if self._read_in_place(stage) or any(e.kind in _ASKS for e in exchanges):
            self.store.put(f"stage-{stage.number}-{partition}", result)
        for exchange in exchanges:
            if exchange.kind not in _ASKS:
                self._cut(exchange, partition, result, None)
        return len(result.frame)

    def report(self, exchange: Exchange, partition: int) -> Report:
        """What the coordinator needs to know about a partition's rows."""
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

    def decide(self, exchange: Exchange, reports: list[Report]) -> DataFrame | None:
        """Combine the reports of all partitions, on the coordinator. Returns
        where the ranges end; what a summary gives each partition is stored."""
        if exchange.kind == "range":
            return range_ends([report["sample"] for report in reports], self.n)
        summary = summary_of(self._reader(exchange).node)
        assert summary is not None
        aggregates = None
        if summary.aggregates:
            aggregates = run_plan(summary.merged_aggregates(reports))
        number = self._numbers[id(exchange)]
        for i, received in enumerate(summary.received(reports, aggregates)):
            self.store.put(f"summary-{number}-{i}", received)
        return None

    def cut(self, exchange: Exchange, partition: int, ends: DataFrame) -> None:
        """Store a partition's rows by the range they are in."""
        self._cut(exchange, partition, self._sent(exchange, partition), ends)

    def received(self, exchange: Exchange, partition: int) -> Stored:
        """The rows that a partition receives."""
        number = self._numbers[id(exchange)]
        if exchange.kind == "broadcast":
            if number not in self._everywhere:
                self._everywhere[number] = self._received(exchange, 0)
            return self._everywhere[number]
        return self._received(exchange, partition)

    def _received(self, exchange: Exchange, partition: int) -> Stored:
        number = self._numbers[id(exchange)]
        senders = self.partitions(self._stages[id(exchange.input)])
        # a sender has one share when all its rows go to the same place
        to = partition if exchange.kind in ("hash", "range") else 0
        parts = [
            self._stored(f"exchange-{number}-{sender}-{to}")
            for sender in range(senders)
        ]
        positions = parts[0].positions
        whole = in_order([part.frame for part in parts], positions)
        if exchange.kind == "hash" or exchange.descending:
            return Stored(whole, positions)
        # all rows, or a run of them: their order is that of the frame
        return Stored(whole.drop(columns=list(positions)))

    def result(self) -> DataFrame:
        """The rows of the query, once every stage has run."""
        if self.plan.result is not None:
            return self.received(self.plan.result, 0).frame
        stage = self._stages[id(self.plan.root)]
        return self._stored(f"stage-{stage.number}-0").frame

    # -- rows sent ---------------------------------------------------------

    def _read_in_place(self, stage: Stage) -> bool:
        """Whether a stage, or the caller, reads the rows without moving
        them."""
        if stage.root is self.plan.root and self.plan.result is None:
            return True
        return any(stage.root in step.inputs for step in self.plan.steps)

    def _reader(self, exchange: Exchange) -> Step:
        (step,) = (s for s in self.plan.steps if exchange in s.inputs)
        return step

    def _stored(self, name: str) -> Stored:
        stored = self.store.get(name)
        assert isinstance(stored, Stored)
        return stored

    def _sent(self, exchange: Exchange, partition: int) -> Stored:
        stage = self._stages[id(exchange.input)]
        return self._stored(f"stage-{stage.number}-{partition}")

    def _cut(
        self,
        exchange: Exchange,
        partition: int,
        sent: Stored,
        ends: DataFrame | None,
    ) -> None:
        if exchange.kind in ("gather", "broadcast"):
            shares = [sent.frame]
        else:
            if exchange.with_positions or exchange.keys == (ROW_POSITION,):
                sent = _numbered(sent, partition)
            if exchange.kind == "hash":
                shares = by_hash(sent.frame, exchange.keys, self.n)
            else:
                assert ends is not None
                shares = self._by_range(exchange, sent, ends)
        number = self._numbers[id(exchange)]
        for to, share in enumerate(shares):
            name = f"exchange-{number}-{partition}-{to}"
            self.store.put(name, Stored(share, sent.positions))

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
        back = self.store.get(f"summary-{self._numbers[id(exchange)]}-{partition}")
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


# exchanges that need to hear from all partitions before rows can move
_ASKS = ("range", "summary")


def asks(exchange: Exchange) -> bool:
    return exchange.kind in _ASKS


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
