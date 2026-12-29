"""
From an optimized logical plan to its result.

- ``planner``: an operator for each step (:class:`PhysicalPlanner`).
- ``fusion``: neighbouring operators as one.
- ``join_chains``, ``kept_rows``, ``group_filters``: what an operator is told of those
  around it, so that columns are gathered once, late, and for the rows that stay.
- ``run``: the plan run, its result as a frame or handed on in batches.
"""

from pandas.lazy.planning.planner import PhysicalPlanner
from pandas.lazy.planning.run import (
    execute_physical_plan,
    stream_physical_plan,
    write_physical_plan,
)

__all__ = [
    "PhysicalPlanner",
    "execute_physical_plan",
    "stream_physical_plan",
    "write_physical_plan",
]
