"""
The engine's entry points, for the layers below it.

The layers are, bottom up: kernels (``backends``), physical operators
(``physical``), the pipeline engine (``engine``), then the planner and the
user-facing frame. Imports go downwards only. Six operations go the other
way at run time, because a lower layer has work that only the engine can
schedule:

- ``execute_plan``: a cached subplan runs its inner plan through the
  pipelines (``PhysicalCachedSubplan``);
- ``run_chain``: a join chain runs as morsel pipelines
  (``PhysicalJoinChain``);
- ``hash_build``: a large join build side is hashed across the engine's
  threads (``backends.numpy.join``);
- ``lookup_bytes``: the size a join's lookup will have, for the check of a
  query's joins against its memory budget (``physical.join.memory``);
- ``kept_tables``: the lookups a join chain keeps from batch to batch of
  a table that streams through it (``physical.join.stream``);
- ``key_lookup``: the lookup of the right table of a left, semi or anti
  join whose left table streams (``physical.join.side``).

The engine assigns them when it is imported, which ``import pandas.lazy``
does (the frame imports the engine), so they are set before any query runs.
"""

from __future__ import annotations

from typing import Any


def _not_loaded(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError("the pipeline engine (pandas.lazy.engine) is not imported")


# engine.pipeline.execute_as_pipelines(plan, context, any_order) -> ArrayDict
execute_plan: Any = _not_loaded
# engine.morsel.jointree.run_chain(steps, base_arrays, ...)
run_chain: Any = _not_loaded
# engine.morsel.jointree.hash_build(keys)
hash_build: Any = _not_loaded
# engine.morsel.jointree.lookup_bytes(n, span, member) -> int
lookup_bytes: Any = _not_loaded
# engine.morsel.jointree.KeptTables()
kept_tables: Any = _not_loaded
# engine.morsel.jointree.KeyLookup(key columns)
key_lookup: Any = _not_loaded
