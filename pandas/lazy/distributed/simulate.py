"""
Running a distributed plan in one process, one partition after another.

This is for checking plans, not for speed: every stage runs on every
partition with the single-node engine, and an exchange cuts and concatenates
the frames the stages return. What it cannot run yet raises
``NotImplementedError`` with the reason; it never runs a step on fewer
workers than the plan says.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from pandas.lazy.distributed.tasks import (
    Tasks,
    asks,
)

if TYPE_CHECKING:
    from pandas import DataFrame
    from pandas.lazy.distributed.plan import DistributedPlan
    from pandas.lazy.distributed.summary import Received
    from pandas.lazy.distributed.tasks import Stored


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
    tasks = Tasks(plan, n_partitions, _Memory())
    for stage in plan.stages:
        partitions = range(tasks.partitions(stage))
        for partition in partitions:
            tasks.run_stage(stage, partition)
        for exchange in filter(asks, tasks.exchanges_of(stage)):
            reports = list(map(partial(tasks.report, exchange), partitions))
            ends = tasks.decide(exchange, reports)
            if ends is not None:
                for partition in partitions:
                    tasks.cut(exchange, partition, ends)
    return tasks.result()


class _Memory:
    """The rows of all partitions, in this process."""

    def __init__(self) -> None:
        self._values: dict[str, Stored | Received] = {}

    def put(self, name: str, value: Stored | Received) -> None:
        self._values[name] = value

    def get(self, name: str) -> Stored | Received:
        return self._values[name]
