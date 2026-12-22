"""Running a function once on every machine of the Ray cluster."""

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


def machines(expected: int, patience: float = 1800) -> list[dict[str, Any]]:
    """The machines, once ``expected`` of them are there."""
    end = time.monotonic() + patience
    while True:
        alive = [node for node in ray.nodes() if node["Alive"]]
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
