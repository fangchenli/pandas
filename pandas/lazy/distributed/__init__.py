"""
Planning a query for several workers.

This package sits above the engine and nothing in the engine imports it
(``tests/lazy/test_layering.py``). It takes the optimized logical plan and
cuts it into stages: a stage runs on every worker over that worker's share
of the rows, with the ordinary single-node engine, and rows move only
between stages. There is no runtime for several processes yet: ``simulate``
runs the stages in this one, to check that plans give the right rows.

- ``properties``: what an expression or a plan node needs from the way rows
  are split (all rows of a key together, the preceding rows, ...).
- ``plan``: the result, steps and exchanges, and its cut into stages.
- ``planner``: the strategy of each logical node.
- ``split``: a node as a first half per partition and a second that merges.
- ``simulate``: runs a plan in one process (not imported here).
"""

from pandas.lazy.distributed.plan import (
    DistributedPlan,
    Exchange,
    Placement,
    Stage,
    Step,
)
from pandas.lazy.distributed.planner import plan_distributed

__all__ = [
    "DistributedPlan",
    "Exchange",
    "Placement",
    "Stage",
    "Step",
    "plan_distributed",
]
