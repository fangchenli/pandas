"""The machines of the Ray cluster that run tasks."""

from __future__ import annotations

import time
from typing import (
    TYPE_CHECKING,
    Any,
)

import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

if TYPE_CHECKING:
    from collections.abc import Callable

    from pandas.lazy.distributed.on_ray import RayWorkers


def machines(expected: int, patience: float = 1800) -> list[dict[str, Any]]:
    """The machines that have CPUs for tasks, once ``expected`` of them are there."""
    end = time.monotonic() + patience
    while True:
        alive = [
            node
            for node in ray.nodes()
            if node["Alive"] and node["Resources"].get("CPU")
        ]
        if len(alive) >= expected:
            return alive
        if time.monotonic() > end:
            raise TimeoutError(f"{len(alive)} of {expected} machines are there")
        print(f"{len(alive)} of {expected} machines are there, waiting", flush=True)
        time.sleep(15)


def on_each(
    nodes: list[dict[str, Any]], work: Callable[..., Any], *args: object
) -> list[Any]:
    """What ``work(*args)`` returns on each of ``nodes``."""
    task = ray.remote(num_cpus=0, max_retries=0)(work)
    return ray.get(
        [
            task.options(
                scheduling_strategy=NodeAffinitySchedulingStrategy(
                    node["NodeID"], soft=False
                )
            ).remote(*args)
            for node in nodes
        ]
    )


def places(nodes: list[dict[str, Any]], threads: int) -> int:
    """How many tasks run at a time."""
    return sum(int(node["Resources"]["CPU"]) // threads for node in nodes)


def workers(expected: int, threads: int | None, partitions: int | None) -> RayWorkers:
    """The engine on ``expected`` machines, with pandas imported in every process."""
    from pandas.lazy.distributed.on_ray import RayWorkers

    threads = threads or 4
    tasks = places(machines(expected), threads)
    ready = ray.remote(num_cpus=threads)(_ready)
    ray.get([ready.remote() for _ in range(tasks)])
    return RayWorkers(threads, partitions)


def _ready() -> None:
    import pandas.lazy.distributed.tasks  # noqa: F401

    # long enough that no process gets two of these
    time.sleep(2)
