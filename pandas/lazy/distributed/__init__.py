"""
Planning a query for several workers.

This package sits above the engine and nothing in the engine imports it
(``tests/lazy/test_distributed_plan.py``). It takes the optimized logical plan and
cuts it into stages: a stage runs on every worker over that worker's share
of the rows, with the ordinary single-node engine, and rows move only
between stages. ``local`` runs the stages on several processes of this
machine, ``on_ray`` on a Ray cluster, and ``simulate`` in this process, to
check that plans give the right rows.

- ``properties``: what an expression or a plan node needs from the way rows
  are split (all rows of a key together, the preceding rows, ...).
- ``plan``: the result, steps and exchanges, and its cut into stages.
- ``placement``: where the rows of a step are, and which rows share a worker.
- ``planner``: the strategy of each logical node.
- ``sizes``: how many rows a node returns, from estimates and known sizes.
- ``split``: a node as a first half per partition and a second that merges.
- ``stored``: the rows that tasks leave for each other.
- ``tasks``: what a worker does for a stage or an exchange, in any runtime.
- ``run``: the order of the stages, planning again when one has finished.
- ``kept``: results that stay on the workers for later queries.
- ``simulate``, ``local``, ``on_ray``: the runtimes.

``collect(workers=...)`` runs a query on ``LocalWorkers`` or ``RayWorkers``.
"""

from pandas.lazy.distributed.local import LocalWorkers
from pandas.lazy.distributed.on_ray import RayWorkers
from pandas.lazy.distributed.placement import Placement
from pandas.lazy.distributed.plan import (
    DistributedPlan,
    Exchange,
    Stage,
    Step,
)
from pandas.lazy.distributed.planner import plan_distributed

__all__ = [
    "DistributedPlan",
    "Exchange",
    "LocalWorkers",
    "Placement",
    "RayWorkers",
    "Stage",
    "Step",
    "plan_distributed",
]
