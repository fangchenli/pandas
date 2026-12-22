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

from pandas.lazy.csv_pieces import ColumnHasNulls
from pandas.lazy.distributed.plan import (
    Exchange,
    Step,
)
from pandas.lazy.distributed.planner import plan_distributed
from pandas.lazy.distributed.tasks import (
    StageRun,
    Store,
    Tasks,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

    from pandas import DataFrame
    from pandas.lazy.distributed.plan import (
        DistributedPlan,
        Stage,
    )
    from pandas.lazy.distributed.tasks import Report
    from pandas.lazy.plan import LogicalPlan

# of a query over CSV files with missing values that show late
_MOST_STARTS = 5


class Runtime(Protocol):
    """Where tasks run."""

    store: Store

    def planned(self, tasks: Tasks) -> None:
        """Called with each plan, before any task of it."""

    def on_all(
        self, tasks: Tasks, task: str, args: tuple[object, ...], partitions: range
    ) -> list[object]:
        """The results of the method ``task`` of ``tasks`` on each partition."""

    def beside(self, work: Callable[[], int]) -> Future[int]:
        """Do ``work``, which mostly waits for ``on_all``, beside other work."""


class Workers(Protocol):
    """What ``collect`` can run a query on."""

    def run(self, plan: DistributedPlan) -> DataFrame: ...

    def steady(self) -> Workers:
        """These workers, dividing every query into the same number of parts.

        A sum of floats depends in its last digits on how the rows were
        divided. Code that compares the results of two queries needs both
        divided alike, also when a machine is lost between them.
        """


def collect_on(
    workers: Workers, plan: LogicalPlan, ordered: bool, strict: bool
) -> DataFrame | None:
    """The result of ``plan``, or None when nothing in it can be divided.

    Starts again when a CSV file has a missing value that the types it was
    planned with do not allow, now with the right types.
    """
    nulls: dict[str, frozenset[str]] = {}
    for _ in range(_MOST_STARTS):
        staged = plan_distributed(
            plan, ordered=ordered, strict=strict, null_columns=nulls
        )
        if not any(stage.split for stage in staged.stages):
            return None
        try:
            return workers.run(staged)
        except ColumnHasNulls as error:
            nulls[error.path] = nulls.get(error.path, frozenset()) | error.columns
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

    def result(self, adapt: bool = True) -> DataFrame:
        """Run the query. Without ``adapt`` as it was planned."""
        planner = None
        if adapt and self.plan.planner is not None:
            planner = self.plan.planner.again(self.n)
            self.plan = planner.plan()
        tasks = self._planned(None)
        started: set[int] = set()
        finished: set[int] = set()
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
                known = None if planner is None else finished
                running[self._start(tasks, stage, known)] = stage
            if not running:
                return tasks.result()
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            future = min(done, key=lambda future: running[future].number)
            stage = running.pop(future)
            rows = future.result()
            finished.add(stage.number)
            if planner is not None:
                planner.finish(stage, rows)
                self.plan = planner.plan()
                tasks = self._planned(tasks)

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
        self, tasks: Tasks, stage: Stage, finished: set[int] | None
    ) -> Future[int]:
        cut_for = tasks.cut_at_once(stage, finished)
        return self.runtime.beside(lambda: self._run_stage(tasks, stage, cut_for))

    def _run_stage(self, tasks: Tasks, stage: Stage, cut_for: int | None) -> int:
        """Get the exchanges ready that ``stage`` reads, and run it. Returns
        the number of its rows."""
        for exchange in tasks.exchanges_into(stage):
            self._prepare(tasks, exchange)
        partitions = tasks.partitions(stage)
        work = (stage.number, tasks.cut_before(stage), cut_for)
        runs = self.runtime.on_all(tasks, "run_stage", work, partitions)
        done = cast("list[StageRun]", runs)
        self.stage_runs += done
        return sum(run.rows for run in done)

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
