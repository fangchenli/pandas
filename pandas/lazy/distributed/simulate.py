"""
Running a distributed plan in one process, one partition after another.

This is for checking plans, not for speed: every stage runs on every
partition with the single-node engine, and an exchange cuts and concatenates
the frames the stages return. What it cannot run yet raises
``NotImplementedError`` with the reason; it never runs a step on fewer
workers than the plan says.
"""

from __future__ import annotations

from concurrent.futures import Future
from typing import (
    TYPE_CHECKING,
    cast,
)

from pandas.lazy.distributed.kept import (
    Kept,
    kept_names,
)
from pandas.lazy.distributed.run import Run

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Sequence,
    )

    from pandas import DataFrame
    from pandas.lazy.distributed.output import (
        Output,
        Written,
    )
    from pandas.lazy.distributed.placement import Placement
    from pandas.lazy.distributed.plan import DistributedPlan
    from pandas.lazy.distributed.stored import (
        Store,
        Stored,
        Value,
    )
    from pandas.lazy.distributed.tasks import Tasks
    from pandas.lazy.types import Schema


def simulate(plan: DistributedPlan, n_partitions: int, adapt: bool = True) -> DataFrame:
    """The result of ``plan`` run on ``n_partitions`` workers.

    Parameters
    ----------
    plan : DistributedPlan
    n_partitions : int
        How many partitions every split stage has.
    adapt : bool, default True
        Plan again after each stage, with the number of its rows.

    Returns
    -------
    DataFrame
    """
    return Run(plan, n_partitions, _InTurn()).result(adapt)


def simulate_keep(plan: DistributedPlan, n_partitions: int) -> DataFrame | Kept:
    """The same, with rows on several workers kept for another query."""
    return Run(plan, n_partitions, _InTurn()).kept()


def simulate_write(
    plan: DistributedPlan, n_partitions: int, output: Output
) -> list[Written]:
    """The same, with the rows written to files."""
    return Run(plan, n_partitions, _InTurn()).written(output)


class _InTurn:
    """Every task in this process, when it is asked for."""

    def __init__(self) -> None:
        self.store: Store = _Memory()

    def planned(self, tasks: Tasks) -> None:
        pass

    def on_all(
        self,
        tasks: Tasks,
        task: str,
        args: tuple[object, ...],
        partitions: Sequence[int],
    ) -> list[object]:
        return [getattr(tasks, task)(*args, i) for i in partitions]

    def beside(self, work: Callable[[], int]) -> Future[int]:
        done: Future[int] = Future()
        done.set_result(work())
        return done

    def bring(self, kept: Kept) -> None:
        for name, value in cast("dict[str, Value]", kept.held).items():
            self.store.put(name, value)

    def keep(
        self, names: list[str], placement: Placement, schema: Schema, n: int
    ) -> Kept:
        new = kept_names(len(names))
        values = [cast("Stored", self.store.get(name)) for name in names]
        held = dict(zip(new, values, strict=True))
        get = held.__getitem__
        return Kept(new, placement, schema, n, held=held, get=get, runtime=type(self))


class _Memory:
    """The rows of all partitions, in this process."""

    def __init__(self) -> None:
        self._values: dict[str, Value] = {}

    def put(self, name: str, value: Value) -> None:
        self._values[name] = value

    def get(self, name: str) -> Value:
        return self._values[name]
