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
    TypeAlias,
    cast,
)

import numpy as np

import pandas as pd
from pandas.lazy import cost
from pandas.lazy.distributed.exchange import (
    before_hash,
    by_hash,
    by_position,
    by_range,
    KeyFilter,
    in_order,
    keys_in,
    range_ends,
    sample,
    taken,
)
from pandas.lazy.distributed.kept import KeptSource
from pandas.lazy.distributed.output import Written
from pandas.lazy.distributed.packed import (
    packed,
    unpacked,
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
)
from pandas.lazy.distributed.properties import plain_columns
from pandas.lazy.distributed.stored import (
    Cut,
    Stored,
    cut_as,
    numbered,
)
from pandas.lazy.distributed.summary import (
    Received,
    summary_of,
)
from pandas.lazy.expr import col
from pandas.lazy.files import look_again
from pandas.lazy.frame import LazyDataFrame
from pandas.lazy.parquet_pieces import find_pieces
from pandas.lazy.physical.scan.parquet import PhysicalParquetScan
from pandas.lazy.plan import (
    CSVSource,
    DataFrameSource,
    Join,
    ParquetSource,
    Project,
    ResetIndex,
    SetIndex,
    Sort,
)

if TYPE_CHECKING:
    import pyarrow as pa

    from pandas import DataFrame
    from pandas.lazy.csv_pieces import CSVPieces
    from pandas.lazy.distributed.kept import Kept
    from pandas.lazy.distributed.output import Output
    from pandas.lazy.distributed.packed import Packing
    from pandas.lazy.distributed.plan import DistributedPlan
    from pandas.lazy.distributed.stored import (
        Store,
    )
    from pandas.lazy.parquet_pieces import ParquetPieces
    from pandas.lazy.plan import LogicalPlan

    # what a partition tells the coordinator about its rows
    Report: TypeAlias = dict[str, DataFrame]


_SORT_KEY = "__sort_key__"

# The joins that do not need the rows of one input without a match in the other
_LEFT_MAY_DROP = ("inner", "right", "semi")
_RIGHT_MAY_DROP = ("inner", "left", "semi", "anti")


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
        self._files: dict[str, ParquetPieces] = {}
        # by the identity of the source, which is kept alive beside them
        self._pieces: dict[int, tuple[ParquetSource, list[ParquetPieces]]] = {}
        self._csv_pieces: dict[CSVPieces, list[CSVPieces]] = {}
        # by stage, rows that every partition gets, for the next one here
        self._everywhere: dict[int, Stored] = {}
        # the exchange that a stage stored its rows for; only the coordinator
        # knows
        self._cut_for: dict[int, Exchange] = {}
        # in a worker, the keys last looked for (``_with_keys``)
        self._filters: dict[str, KeyFilter] = {}
        # in a worker, the exchanges whose rows were cut like that
        self._ready: set[int] = set()
        if before is None:
            # (an earlier query may have written what this one reads)
            look_again()
        else:
            self._files = before._files
            self._pieces, self._everywhere = before._pieces, before._everywhere
            self._csv_pieces = before._csv_pieces
            self._cut_for = before._cut_for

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

    def _read_in_place(self, stage: Stage, step: Step) -> Stage | None:
        """The stage that has stored the rows of ``step``, an input in
        ``stage``; None when ``stage`` computes them itself. It does that for
        a scan also when an exchange moves the same rows somewhere else."""
        read = self._stages.get(id(step))
        return read if read in stage.reads else None

    def exchanges_into(self, stage: Stage) -> list[Exchange]:
        """The exchanges that ``stage`` reads."""
        return self._inputs(stage)[0]

    def _inputs(self, stage: Stage) -> tuple[list[Exchange], list[Stage]]:
        """The exchanges that ``stage`` reads, and the stages whose rows it
        reads where they are."""
        exchanges: list[Exchange] = []
        in_place: list[Stage] = []

        def visit(step: Step) -> None:
            for item in step.inputs:
                if isinstance(item, Exchange):
                    exchanges.append(item)
                elif (read := self._read_in_place(stage, item)) is not None:
                    in_place.append(read)
                else:
                    visit(item)

        visit(stage.root)
        return exchanges, in_place

    def _kept(self, stage: Stage) -> list[Kept]:
        """The rows kept by earlier queries that ``stage`` reads."""
        kept: list[Kept] = []

        def visit(step: Step) -> None:
            if isinstance(step.node, KeptSource):
                kept.append(step.node.kept)
            for item in step.inputs:
                if isinstance(item, Step) and self._read_in_place(stage, item) is None:
                    visit(item)

        visit(stage.root)
        return kept

    # -- names -------------------------------------------------------------

    def stored_as(self, stage: Stage) -> list[str]:
        """What the rows of the last stage are stored as, by partition."""
        assert stage.number not in self._cut_for
        return [f"stage-{stage.number}-{i}" for i in self.partitions(stage)]

    def reads(self, task: str, args: tuple[object, ...], partition: int) -> list[str]:
        """What the method ``task`` may get from the store, for a store that
        has to bring it there first."""
        if task == "keys":
            exchange = self.plan.exchanges[cast("int", args[0])]
            names = self._stage_names(self.sender(exchange), partition)
            return [name for name in names if not name.endswith("-worker")]
        if task not in ("run_stage", "write_stage"):
            exchange = self.plan.exchanges[cast("int", args[0])]
            return self._stage_names(self.sender(exchange), partition)
        stage = self._by_number[cast("int", args[0])]
        exchanges, in_place = self._inputs(stage)
        names = [kept.names[partition] for kept in self._kept(stage)]
        for exchange in exchanges:
            sender = self.sender(exchange)
            if exchange.kind == "summary":
                names.append(self._name(exchange, partition))
                in_place.append(sender)
                continue
            for i in self.partitions(sender):
                if exchange.kind in ("gather", "broadcast"):
                    names += self._stage_names(sender, i)
                elif self.is_cut(exchange):
                    name = f"stage-{sender.number}-{i}"
                    names += [name, f"{name}-{partition}"]
                else:
                    names.append(self._name(exchange, i, partition))
        for read in in_place:
            names += self._stage_names(read, partition if read.split else 0)
        if task == "run_stage" and (keys_of := cast("int | None", args[2])) is not None:
            senders = self.partitions(self.sender(self.plan.exchanges[keys_of]))
            names += [self._keys_name(keys_of, i) for i in senders]
        return list(dict.fromkeys(names))

    def writes(self, task: str, args: tuple[object, ...], partition: int) -> list[str]:
        """What the method ``task`` puts in the store."""
        number = cast("int", args[0])
        if task in ("report", "write_stage"):
            return []
        if task == "keys":
            return [self._keys_name(number, partition)]
        if task == "run_stage":
            name = f"stage-{number}-{partition}"
            return [name] if args[-1] is None else self._cut_names(name)
        exchange = self.plan.exchanges[number]
        names = self._cut_names(self._name(exchange, partition))
        # a range has only the shares
        return names if exchange.kind == "hash" else names[: self.n]

    def _cut_names(self, name: str) -> list[str]:
        shares = [f"{name}-{to}" for to in range(self.n)]
        return [*shares, f"{name}-worker", name]

    def _stage_names(self, stage: Stage, partition: int) -> list[str]:
        """Where all that a stage returned for a partition is."""
        name = f"stage-{stage.number}-{partition}"
        return self._cut_names(name) if stage.number in self._cut_for else [name]

    def cut_at_once(self, stage: Stage, finished: set[int] | None = None) -> int | None:
        """The hash exchange that ``stage`` cuts its rows for when it stores
        them, so that they are not written twice. If a later plan moves them
        in another way, they can be put back in their order.

        That costs more than it saves, so nothing is cut when the rows are
        likely to stay: when the other input of a join is not in ``finished``
        and could be broadcast. None for a plan that will not change."""
        moved = [
            exchange
            for exchange in self.plan.exchanges
            if exchange.input is stage.root
            and exchange.kind == "hash"
            and (finished is None or not self._may_stay(exchange, finished))
        ]
        if not moved:
            return None
        # others with the same keys can use the rows too, without positions
        same = [exchange for exchange in moved if exchange.keys == moved[0].keys]
        chosen = max(same, key=lambda exchange: exchange.with_positions)
        self._cut_for[stage.number] = chosen
        return self.number(chosen)

    def cut_before(self, stage: Stage) -> tuple[int, ...]:
        """The exchanges that ``stage`` reads and that were cut at once."""
        return tuple(
            self.number(exchange)
            for exchange in self.exchanges_into(stage)
            if self.is_cut(exchange)
        )

    def _may_stay(self, exchange: Exchange, finished: set[int]) -> bool:
        most = cost.BROADCAST_MAX_ROWS * cost.BROADCAST_MAX_FACTOR
        return any(
            isinstance(other, Exchange)
            and other.input is not exchange.input
            and self.sender(other).number not in finished
            and other.input.rows is not None
            and other.input.rows <= most
            for other in self._reader(exchange).inputs
        )

    def is_cut(self, exchange: Exchange) -> bool:
        """Whether the stage has stored its rows cut for ``exchange``."""
        if self.number(exchange) in self._ready:
            return True
        earlier = self._cut_for.get(self.sender(exchange).number)
        return earlier is not None and cut_as(earlier).serves(exchange)

    # -- tasks -------------------------------------------------------------

    def run_stage(
        self,
        number: int,
        cut_before: tuple[int, ...],
        keys_of: int | None,
        cut_for: int | None,
        partition: int,
    ) -> StageRun:
        """Run a stage on a partition and store its rows, cut for the
        exchange ``cut_for``. ``cut_before`` has the exchanges whose rows the
        stage before has stored cut. Of the rows only those are stored whose keys
        are among those of the exchange ``keys_of`` (``keys``)."""
        start = time.perf_counter()
        self._ready.update(cut_before)
        stage = self._by_number[number]
        rows = self._fragment(stage, stage.root, partition)
        result = Stored(self._run(rows.plan), rows.positions)
        if keys_of is not None and cut_for is not None:
            result = self._with_keys(result, cut_for, keys_of, partition)
        n_rows = len(result.frame)
        name = f"stage-{number}-{partition}"
        if cut_for is None:
            self.store.put(name, result)
        else:
            self._put_cut(name, self.plan.exchanges[cut_for], result, partition)
        seconds = time.perf_counter() - start
        return StageRun(number, partition, seconds, n_rows)

    def keys(self, number: int, partition: int) -> None:
        """Store what the keys of a partition's rows are, by which the exchange
        ``number`` moves them, for the rows that are joined to them."""
        exchange = self.plan.exchanges[number]
        name = f"stage-{self.sender(exchange).number}-{partition}"
        names = [name]
        if isinstance(self.store.get(name), Cut):
            names = [f"{name}-{to}" for to in range(self.n)]
        found = []
        for part in map(self._stored, names):
            wanted = list(exchange.keys)
            packing = {k: part.packing[k] for k in wanted if k in part.packing}
            only = Stored(part.frame[wanted], packing=packing)
            found.append(keys_in(unpacked([only], ()), exchange.keys))
        self.store.put(self._keys_name(number, partition), np.concatenate(found))

    def keys_as(self, number: int) -> str:
        """What the names that ``keys`` stores start with."""
        return f"keys-{self.version}-{number}-"

    def _keys_name(self, number: int, partition: int) -> str:
        return f"{self.keys_as(number)}{partition}"

    def _with_keys(
        self, rows: Stored, cut_for: int, keys_of: int, partition: int
    ) -> Stored:
        """Those of ``rows`` that have a match, by what ``keys`` stored."""
        name = self._keys_name(keys_of, 0)
        if name not in self._filters:
            senders = self.partitions(self.sender(self.plan.exchanges[keys_of]))
            parts = [self.store.get(self._keys_name(keys_of, i)) for i in senders]
            self._filters = {name: KeyFilter(cast("list[np.ndarray]", parts))}
        exchange = self.plan.exchanges[cut_for]
        chosen = self._filters[name].rows(rows.frame, exchange.keys)
        # (the same positions as without this)
        cut = cut_as(exchange, not rows.positions)
        if cut.numbered:
            rows = numbered(rows, partition)
        return Stored(taken(rows.frame, chosen), rows.positions)

    def may_drop(self, stage: Stage, cut_for: int, finished: set[int]) -> int | None:
        """The exchange that brings the rows that those of ``stage`` are joined to, if
        they are known already, and if a row without a match among them is not needed:
        they move only for this join."""
        exchange = self.plan.exchanges[cut_for]
        root = stage.root
        readers = [
            item
            for step in self.plan.steps
            for item in step.inputs
            if item is root or (isinstance(item, Exchange) and item.input is root)
        ]
        if root is self.plan.root or len(readers) != 1:
            return None
        reader = self._reader(exchange)
        node = reader.node
        if not isinstance(node, Join) or len(reader.inputs) != 2:
            return None
        left, right = reader.inputs
        other = right if left is exchange else left
        hows = _LEFT_MAY_DROP if left is exchange else _RIGHT_MAY_DROP
        if (
            node.how not in hows
            or not isinstance(other, Exchange)
            or other.kind != "hash"
            or other.input is root
            or self.sender(other).number not in finished
        ):
            return None
        return self.number(other)

    def write_stage(
        self,
        number: int,
        cut_before: tuple[int, ...],
        output: Output,
        types: pa.Schema | None,
        partition: int,
    ) -> Written:
        """Run the last stage on a partition and write its rows to a file, in
        ``types`` or else their own."""
        start = time.perf_counter()
        self._ready.update(cut_before)
        stage = self._by_number[number]
        rows = self._fragment(stage, stage.root, partition)
        plan = rows.plan
        if rows.positions:
            plan = Project(plan, tuple(map(col, rows.names())))
        path = output.path(partition)
        written = LazyDataFrame(plan, plan.resolve_schema())._write_parquet(
            path,
            compression=output.compression,
            row_group_size=output.row_group_size,
            strict=self.plan.strict,
            types=types,
        )
        seconds = time.perf_counter() - start
        return Written(path, written.rows, seconds, written.schema)

    def report(self, number: int, partition: int) -> Report:
        """What the coordinator needs to know about a partition's rows."""
        exchange = self.plan.exchanges[number]
        sent = self._sent(exchange, partition)
        if exchange.kind == "summary":
            summary = summary_of(self._reader(exchange).node)
            assert summary is not None
            if len(sent.frame):
                summary.check_types(sent.rows().plan.resolve_schema())
            plans = summary.summaries(sent.rows().plan)
            return {name: self._run(plan) for name, plan in plans.items()}
        if exchange.keys == (ROW_POSITION,):
            sent = numbered(sent, partition)
            return {"sample": sample(sent.frame, list(sent.positions))}
        return {"sample": sample(self._sort_key(exchange, sent), [_SORT_KEY])}

    def _sort_key(self, exchange: Exchange, sent: Stored) -> DataFrame:
        """The values that decide which range a row is in: those of the first
        key of the sort, which may be an expression."""
        node = self._reader(exchange).node
        assert isinstance(node, Sort)
        for column, _ in plain_columns(node.by[:1]):
            return pd.DataFrame({_SORT_KEY: sent.frame[column]}, copy=False)
        key = node.by[0].alias(_SORT_KEY)
        return self._run(Project(DataFrameSource(sent.frame), (key,)))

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
            aggregates = self._run(summary.merged_aggregates(reports))
        for i, received in enumerate(summary.received(reports, aggregates)):
            self.store.put(self._name(exchange, i), received)
        return None

    def cut(self, number: int, ends: DataFrame | None, partition: int) -> None:
        """Store a partition's rows apart for each that receives some."""
        exchange = self.plan.exchanges[number]
        sent = self._sent(exchange, partition)
        if exchange.kind == "hash":
            name = self._name(exchange, partition)
            self._put_cut(name, exchange, sent, partition)
            return
        if exchange.with_positions or exchange.keys == (ROW_POSITION,):
            sent = numbered(sent, partition)
        assert ends is not None
        shares, packing = self._by_range(exchange, sent, ends)
        for to, share in enumerate(shares):
            stored = Stored(share, sent.positions, packing)
            self.store.put(self._name(exchange, partition, to), stored)

    def received(self, exchange: Exchange, partition: int) -> Stored:
        """The rows that a partition receives."""
        sender = self.sender(exchange)
        senders = self.partitions(sender)
        if exchange.kind in ("hash", "range"):
            parts = [self._share(exchange, i, partition) for i in senders]
            positions = parts[0].positions
            whole = unpacked(parts, positions)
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
        return self._stage_rows(stage, 0).frame

    def _run(self, plan: LogicalPlan) -> DataFrame:
        frame = LazyDataFrame(plan, plan.resolve_schema())
        # the plan was optimized before it was cut
        result = frame.collect(
            use_physical_planner=True, optimize=False, strict=self.plan.strict
        )
        assert isinstance(result, pd.DataFrame)
        return result

    # -- rows sent ---------------------------------------------------------

    def _name(self, exchange: Exchange, *partitions: int) -> str:
        return "-".join(
            map(str, ("sent", self.version, self.number(exchange), *partitions))
        )

    def sent_as(self, exchange: Exchange) -> str:
        """What the names of the rows stored for ``exchange`` start with."""
        return f"{self._name(exchange)}-"

    def reads_in_place(self, reader: Stage, sender: Stage) -> bool:
        """Whether ``reader`` reads rows of ``sender`` as it returned them."""
        exchanges, in_place = self._inputs(reader)
        return sender in in_place or any(
            self.sender(exchange) is sender
            and (exchange.kind not in ("hash", "range") or self.is_cut(exchange))
            for exchange in exchanges
        )

    def _reader(self, exchange: Exchange) -> Step:
        (step,) = (s for s in self.plan.steps if exchange in s.inputs)
        return step

    def _stored(self, name: str) -> Stored:
        stored = self.store.get(name)
        assert isinstance(stored, Stored)
        return stored

    def _sent(self, exchange: Exchange, partition: int) -> Stored:
        return self._stage_rows(self.sender(exchange), partition)

    def _stage_rows(self, stage: Stage, partition: int) -> Stored:
        """The rows that a stage returned, as it returned them."""
        name = f"stage-{stage.number}-{partition}"
        stored = self.store.get(name)
        if not isinstance(stored, Cut):
            assert isinstance(stored, Stored)
            return stored
        shares = [self._stored(f"{name}-{to}") for to in range(self.n)]
        positions = shares[0].positions
        worker = self.store.get(f"{name}-worker")
        assert isinstance(worker, np.ndarray)
        frame = before_hash(unpacked(shares, ()), worker)
        if stored.numbered:
            return Stored(frame.drop(columns=list(positions)))
        return Stored(frame, positions)

    def _share(self, exchange: Exchange, sender: int, partition: int) -> Stored:
        """The rows that a partition of the stage before sends to another."""
        if exchange.kind == "range":
            return self._stored(self._name(exchange, sender, partition))
        if not self.is_cut(exchange):
            return self._stored(self._name(exchange, sender, partition))
        name = f"stage-{self.sender(exchange).number}-{sender}"
        cut = self.store.get(name)
        assert isinstance(cut, Cut)
        share = self._stored(f"{name}-{partition}")
        if cut.numbered and not exchange.with_positions:
            packing = {
                name: how
                for name, how in share.packing.items()
                if name not in share.positions
            }
            frame = share.frame.drop(columns=list(share.positions))
            return Stored(frame, packing=packing)
        return share

    def _put_cut(
        self, name: str, exchange: Exchange, sent: Stored, partition: int
    ) -> None:
        """Store rows apart for each partition that ``exchange`` sends them
        to, and what puts them back in their order."""
        cut = cut_as(exchange, not sent.positions)
        if cut.numbered:
            sent = numbered(sent, partition)
        moved, packing = packed(sent.frame, self.n)
        shares, worker = by_hash(sent.frame, exchange.keys, self.n, moved)
        for to, share in enumerate(shares):
            self.store.put(f"{name}-{to}", Stored(share, sent.positions, packing))
        self.store.put(f"{name}-worker", worker)
        self.store.put(name, cut)

    def _by_range(
        self, exchange: Exchange, sent: Stored, ends: DataFrame
    ) -> tuple[list[DataFrame], Packing]:
        if exchange.keys == (ROW_POSITION,):
            return by_position(sent.frame, sent.positions, ends, self.n), {}
        key = self._sort_key(exchange, sent)[_SORT_KEY]
        moved, packing = packed(sent.frame, self.n)
        descending = exchange.descending[0]
        return by_range(moved, key, descending, ends[_SORT_KEY], self.n), packing

    # -- a stage as a logical plan -----------------------------------------

    def _fragment(self, stage: Stage, step: Step, partition: int) -> Rows:
        """The plan of ``step`` and the steps before it in its stage, reading
        this partition's share of what the stage reads."""
        node = step.node
        if isinstance(node, ParquetSource):
            return Rows(node.part(self._parts(node)[partition]))
        if isinstance(node, CSVSource) and step.placement.split:
            return Rows(node.part(self._csv_parts(node)[partition]))
        if isinstance(node, (DataFrameSource, CSVSource)):
            return Rows(node)
        if isinstance(node, KeptSource):
            stored = self._stored(node.kept.names[partition])
            if node.columns is None:
                return stored.rows()
            names = [*node.columns, *stored.positions]
            return Stored(stored.frame[names], stored.positions).rows()
        if isinstance(node, (SetIndex, ResetIndex)):
            raise NotImplementedError("an index carried between workers")
        (item, *others) = step.inputs
        if isinstance(item, Exchange) and item.kind == "summary":
            assert not others
            return self._with_summary(step, item, partition)
        inputs = [self._input(stage, step, item, partition) for item in step.inputs]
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

    def _input(
        self, stage: Stage, step: Step, item: Step | Exchange, partition: int
    ) -> Rows:
        if isinstance(item, Exchange):
            rows = self.received(item, partition).rows()
            return replace(rows, everywhere=not item.placement.split)
        read = self._read_in_place(stage, item)
        if item.placement.split != step.placement.split:
            if read is None or read.split:
                raise NotImplementedError("an input on one worker beside split ones")
            # the first partition has its rows
            stored = self._stage_rows(read, 0)
            if partition:
                stored = Stored(stored.frame.iloc[:0], stored.positions)
            return stored.rows()
        if read is not None:
            return self._stage_rows(read, partition).rows()
        return self._fragment(stage, item, partition)

    def _parts(self, source: ParquetSource) -> list[ParquetPieces]:
        """The share of the file that each partition reads. Row groups in
        which nothing passes the filter are left out before the rest is
        divided: in a sorted file the others would all go to a few."""
        if id(source) not in self._pieces:
            if source.path not in self._files:
                self._files[source.path] = find_pieces(source.path)
            scan = PhysicalParquetScan(
                source.path,
                source.resolve_schema(),
                predicate=source.predicate,
                limit=source.limit,
                dtype_backend=source.dtype_backend,
                pieces=self._files[source.path],
            )
            parts = scan.pieces_that_can_match().split(self.n)
            self._pieces[id(source)] = (source, parts)
        return self._pieces[id(source)][1]

    def _csv_parts(self, source: CSVSource) -> list[CSVPieces]:
        pieces = source.pieces
        if pieces is None:
            raise NotImplementedError(f"reading {source.path} in parts")
        if pieces not in self._csv_pieces:
            self._csv_pieces[pieces] = pieces.split(self.n)
        return self._csv_pieces[pieces]
