"""
Running the stages of a query, in an order and with exchanges that depend on
how many rows the finished ones returned.

A stage starts when all that it reads have finished. Only then is it decided
how their rows move: the planner plans the rest of the query again after each
stage, with that stage's number of rows. A join whose input was expected to be
large sends it to every worker if it is not, and the other way round.

Of two inputs that are both to be moved for a join, the one expected to be
smaller runs first, and so does one that is already where the other would move
to. The other one may not have to move, or to be stored at all, once that one's
size is known. Little is lost by waiting: a stage keeps every worker busy by
itself.
"""

from __future__ import annotations

from concurrent.futures import (
    FIRST_COMPLETED,
    Future,
    wait,
)
import pickle
from typing import (
    TYPE_CHECKING,
    Protocol,
    cast,
)

from pandas.lazy.backends.csv_reader import (
    OtherTypesInPart,
    remember_types,
)
from pandas.lazy.csv_pieces import ColumnHasNulls
from pandas.lazy.distributed.kept import KeptSource
from pandas.lazy.distributed.output import common_types
from pandas.lazy.distributed.plan import (
    Exchange,
    Step,
)
from pandas.lazy.distributed.planner import plan_distributed
from pandas.lazy.distributed.tasks import (
    StageRun,
    Tasks,
)

from pandas.lazy.optimize.find_missing import WithTypes

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Sequence,
    )

    import pyarrow as pa

    from pandas import DataFrame
    from pandas.lazy.distributed.kept import Kept
    from pandas.lazy.distributed.output import (
        Output,
        Written,
    )
    from pandas.lazy.distributed.placement import Placement
    from pandas.lazy.distributed.plan import (
        DistributedPlan,
        Stage,
    )
    from pandas.lazy.distributed.planner import Planner
    from pandas.lazy.distributed.stored import Store
    from pandas.lazy.distributed.tasks import Report
    from pandas.lazy.plan import LogicalPlan
    from pandas.lazy.types import Schema

# of a query over CSV files with missing values that show late
_MOST_STARTS = 5


class Runtime(Protocol):
    """Where tasks run."""

    store: Store

    def planned(self, tasks: Tasks) -> None:
        """Called with each plan, before any task of it."""

    def on_all(
        self,
        tasks: Tasks,
        task: str,
        args: tuple[object, ...],
        partitions: Sequence[int],
    ) -> list[object]:
        """The results of the method ``task`` of ``tasks`` on each partition."""

    def beside(self, work: Callable[[], int]) -> Future[int]:
        """Do ``work``, which mostly waits for ``on_all``, beside other work."""

    def bring(self, kept: Kept) -> None:
        """Make the rows of ``kept`` readable for the tasks of this query."""

    def keep(
        self, names: list[str], placement: Placement, schema: Schema, n: int
    ) -> Kept:
        """The ``n`` rows stored as ``names``, for after this query."""


class Workers(Protocol):
    """What ``collect`` can run a query on."""

    def run(self, plan: DistributedPlan) -> DataFrame: ...

    def keep(self, plan: DistributedPlan) -> DataFrame | Kept:
        """The result of ``plan``, left on the workers if it is on several."""

    def write(self, plan: DistributedPlan, output: Output) -> list[Written]:
        """Write the result of ``plan``, each worker the rows it has."""

    def steady(self) -> Workers:
        """These workers, dividing every query into the same number of parts.

        A sum of floats depends in its last digits on how the rows were
        divided. Code that compares the results of two queries needs both
        divided alike, also when a machine is lost between them.
        """


def collect_on(
    workers: Workers, plan: LogicalPlan, ordered: bool, strict: bool
) -> DataFrame | None:
    """The result of ``plan``, or None when nothing in it can be divided."""
    return _on(workers.run, plan, ordered, strict)


def keep_on(workers: Workers, plan: LogicalPlan) -> DataFrame | Kept | None:
    """The same, with a large result left on the workers."""
    return _on(workers.keep, plan, ordered=True, strict=False)


def write_on(
    workers: Workers, plan: LogicalPlan, output: Output, strict: bool
) -> list[Written] | None:
    """Write the result of ``plan``; None when nothing in it can be divided."""

    def write(staged: DistributedPlan) -> list[Written]:
        return workers.write(staged, output)

    # (a sort at the end puts the ranges of its key in order, one a partition)
    return _on(write, plan, ordered=False, strict=strict)


def _on[T](
    run: Callable[[DistributedPlan], T],
    plan: LogicalPlan,
    ordered: bool,
    strict: bool,
) -> T | None:
    """``run`` of the staged ``plan``.

    Starts again when a CSV file has a value that the types it was planned
    with do not allow, now with the right types.
    """
    nulls: dict[str, frozenset[str]] = {}
    reason: NotImplementedError
    for _ in range(_MOST_STARTS):
        staged = plan_distributed(
            plan, ordered=ordered, strict=strict, null_columns=nulls
        )
        if not any(stage.split for stage in staged.stages):
            return None
        try:
            return run(staged)
        except ColumnHasNulls as error:
            nulls[error.path] = nulls.get(error.path, frozenset()) | error.columns
            reason = error
        except OtherTypesInPart as error:
            remember_types(error.key, error.types)
            plan = WithTypes(error.key, error.types).optimize(plan)
            reason = error
    raise reason


class Run:
    """One run of a query."""

    def __init__(self, plan: DistributedPlan, n: int, runtime: Runtime) -> None:
        if n < 1:
            raise ValueError("n_partitions must be at least 1")
        self.plan = plan
        self.n = n
        self.runtime = runtime
        self.stage_runs: list[StageRun] = []
        self._output: Output | None = None
        self._written: list[Written] = []
        self._finished_stages: set[int] = set()
        # names of stored rows, by the stage they are from, that are not dropped yet
        self._held: dict[int, set[str]] = {}
        for step in plan.steps:
            if isinstance(step.node, KeptSource):
                kept = step.node.kept
                if kept.runtime is not type(runtime) or len(kept.names) != n:
                    raise NotImplementedError("rows that other workers kept")
                runtime.bring(kept)

    def result(self, adapt: bool = True) -> DataFrame:
        """Run the query. Without ``adapt`` as it was planned."""
        return self._finished(adapt).result()

    def kept(self, adapt: bool = True) -> DataFrame | Kept:
        """Run the query and leave the rows where they are if they are on
        several workers."""
        tasks = self._finished(adapt)
        root = self.plan.root
        stage = tasks.stage_of(root)
        if not stage.split:
            return tasks.result()
        n_rows = sum(run.rows for run in self.stage_runs if run.stage == stage.number)
        return self.runtime.keep(
            tasks.stored_as(stage), root.placement, root.node.resolve_schema(), n_rows
        )

    def written(self, output: Output, adapt: bool = True) -> list[Written]:
        """Run the query and have the workers write the rows."""
        self._output = output
        self._finished(adapt)
        return self._written

    def _finished(self, adapt: bool) -> Tasks:
        """The tasks of the last plan, once every stage has run."""
        planner = None
        if adapt and self.plan.planner is not None:
            planner = self.plan.planner.again(self.n)
            self.plan = planner.plan()
        tasks = self._planned(None)
        started: set[int] = set()
        finished = self._finished_stages
        running: dict[Future[int], Stage] = {}
        while True:
            ready = [
                stage
                for stage in self.plan.stages
                if stage.number not in started
                and all(read.number in finished for read in stage.reads)
            ]
            if planner is not None:
                waiting = _better_later(tasks, finished)
                now = [stage for stage in ready if stage.number not in waiting]
                # what they wait for can be waiting for them
                ready = now if now or running else ready[:1]
            for stage in ready:
                started.add(stage.number)
                if planner is not None:
                    planner.start(stage)
                running[self._start(tasks, stage, planner)] = stage
            if not running:
                return tasks
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            future = min(done, key=lambda future: running[future].number)
            stage = running.pop(future)
            rows = future.result()
            finished.add(stage.number)
            if planner is not None:
                planner.finish(stage, rows)
                self.plan = planner.plan()
                tasks = self._planned(tasks)
            self._drop_unread(tasks, finished)

    def _planned(self, before: Tasks | None) -> Tasks:
        version = 0 if before is None else before.version + 1
        tasks = Tasks(self.plan, self.n, self.runtime.store, version, before)
        try:
            self.runtime.planned(tasks)
        except (pickle.PicklingError, AttributeError, TypeError) as error:
            # such as a lambda in ``rolling_apply``
            raise NotImplementedError(f"cannot be sent to them: {error}") from error
        return tasks

    def _start(
        self, tasks: Tasks, stage: Stage, planner: Planner | None
    ) -> Future[int]:
        finished = self._finished_stages
        cut_for = tasks.cut_at_once(stage, None if planner is None else finished)
        keys_of = None
        if planner is not None and cut_for is not None:
            keys_of = tasks.may_drop(stage, cut_for, finished)
        if planner is not None and keys_of is not None:
            other = self.plan.exchanges[keys_of].input
            if planner.few_match(stage.root, other):
                self._held[tasks.stage_of(other).number].add(tasks.keys_as(keys_of))
            else:
                keys_of = None
        return self.runtime.beside(
            lambda: self._run_stage(tasks, stage, keys_of, cut_for)
        )

    def _run_stage(
        self, tasks: Tasks, stage: Stage, keys_of: int | None, cut_for: int | None
    ) -> int:
        """Get the exchanges ready that ``stage`` reads, and run it. Returns
        the number of its rows."""
        if keys_of is not None:
            senders = tasks.partitions(tasks.sender(tasks.plan.exchanges[keys_of]))
            self.runtime.on_all(tasks, "keys", (keys_of,), senders)
        for exchange in tasks.exchanges_into(stage):
            self._prepare(tasks, exchange)
        self._drop_cut(tasks, stage)
        partitions = tasks.partitions(stage)
        if self._output is not None and stage.root is tasks.plan.root:
            return self._write_stage(tasks, stage, self._output)
        work = (stage.number, tasks.cut_before(stage), keys_of, cut_for)
        runs = self.runtime.on_all(tasks, "run_stage", work, partitions)
        self._held[stage.number] = {f"stage-{stage.number}-"}
        done = cast("list[StageRun]", runs)
        self.stage_runs += done
        return sum(run.rows for run in done)

    def _drop_unread(self, tasks: Tasks, finished: set[int]) -> None:
        """Free the rows that no stage reads from now on."""
        read = {tasks.stage_of(self.plan.root).number}
        for stage in self.plan.stages:
            if stage.number not in finished:
                read |= {other.number for other in stage.reads}
        for number in [n for n in list(self._held) if n in finished - read]:
            for prefix in self._held.pop(number):
                self.runtime.store.drop(prefix)

    def _drop_cut(self, tasks: Tasks, reader: Stage) -> None:
        """Free rows as a stage returned them, once they are stored again apart for
        each partition of ``reader``, if nothing else reads them."""
        apart = {
            tasks.sender(exchange).number
            for exchange in tasks.exchanges_into(reader)
            if exchange.kind in ("hash", "range") and not tasks.is_cut(exchange)
        }
        for sent in reader.reads:
            whole = f"stage-{sent.number}-"
            others = [
                stage
                for stage in tasks.plan.stages
                if sent in stage.reads
                and stage is not reader
                and stage.number not in self._finished_stages
            ]
            if (
                sent.number in apart
                and not others
                and not tasks.reads_in_place(reader, sent)
                and whole in self._held.get(sent.number, ())
            ):
                self._held[sent.number].remove(whole)
                self.runtime.store.drop(whole)

    def _write_stage(self, tasks: Tasks, stage: Stage, output: Output) -> int:
        cut_before = tasks.cut_before(stage)

        def write(partitions: Sequence[int], types: pa.Schema | None) -> list[Written]:
            work = (stage.number, cut_before, output, types)
            done = self.runtime.on_all(tasks, "write_stage", work, partitions)
            return cast("list[Written]", done)

        partitions = tasks.partitions(stage)
        written = write(partitions, None)
        # (a file without rows has the types only as far as they are planned)
        schemas = [part.schema for part in written if part.rows]
        if schemas and any(schema != schemas[0] for schema in schemas):
            types = common_types(schemas)
            others = [
                i
                for i, part in enumerate(written)
                if part.rows and not part.schema.equals(types)
            ]
            for i, part in zip(others, write(others, types), strict=True):
                written[i] = part
        self._written = written
        self.stage_runs += [
            StageRun(stage.number, i, part.seconds, part.rows)
            for i, part in enumerate(written)
        ]
        return sum(part.rows for part in written)

    def _prepare(self, tasks: Tasks, exchange: Exchange) -> None:
        if exchange.kind in ("gather", "broadcast") or tasks.is_cut(exchange):
            return
        number = tasks.number(exchange)
        senders = tasks.partitions(tasks.sender(exchange))
        ends = None
        if exchange.kind in ("range", "summary"):
            reports = self.runtime.on_all(tasks, "report", (number,), senders)
            ends = tasks.decide(number, cast("list[Report]", reports))
        if exchange.kind != "summary":
            self.runtime.on_all(tasks, "cut", (number, ends), senders)
        self._held[tasks.sender(exchange).number].add(tasks.sent_as(exchange))


def _better_later(tasks: Tasks, finished: set[int]) -> set[int]:
    """The stages whose rows a join may not have to move, depending on the
    size of its other input, which is not known yet."""
    later = set()
    for step in tasks.plan.steps:
        moved = [
            item
            for item in step.inputs
            if isinstance(item, Exchange) and item.kind == "hash"
        ]
        if len(moved) == 2:
            small, large = sorted(moved, key=_expected_rows)
            first, second = tasks.sender(small), tasks.sender(large)
            if first is not second and first.number not in finished:
                later.add(second.number)
        elif len(moved) == 1 and len(step.inputs) == 2:
            (stays,) = (item for item in step.inputs if item is not moved[0])
            if (
                isinstance(stays, Step)
                and stays in tasks.plan.apart
                and tasks.stage_of(stays).number not in finished
            ):
                later.add(tasks.sender(moved[0]).number)
    return later


def _expected_rows(exchange: Exchange) -> float:
    rows = exchange.input.rows
    return float("inf") if rows is None else rows
