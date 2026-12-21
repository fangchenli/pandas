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
)

from pandas.lazy.distributed.run import Run

if TYPE_CHECKING:
    from collections.abc import Callable

    from pandas import DataFrame
    from pandas.lazy.distributed.plan import DistributedPlan
    from pandas.lazy.distributed.summary import Received
    from pandas.lazy.distributed.tasks import (
        Store,
        Stored,
        Tasks,
    )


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


class _InTurn:
    """Every task in this process, when it is asked for."""

    def __init__(self) -> None:
        self.store: Store = _Memory()

    def planned(self, tasks: Tasks) -> None:
        pass

    def on_all(
        self, tasks: Tasks, task: str, args: tuple[object, ...], partitions: range
    ) -> list[object]:
        return [getattr(tasks, task)(*args, i) for i in partitions]

    def beside(self, work: Callable[[], int]) -> Future[int]:
        done: Future[int] = Future()
        done.set_result(work())
        return done


class _Memory:
    """The rows of all partitions, in this process."""

    def __init__(self) -> None:
        self._values: dict[str, Stored | Received] = {}

    def put(self, name: str, value: Stored | Received) -> None:
        self._values[name] = value

    def get(self, name: str) -> Stored | Received:
        return self._values[name]
