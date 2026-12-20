"""
Morsel-driven pipelines: one worker pool, selection-vector morsels and
sinks that take morsels as they come (lazy_dev/docs/ENGINE_DESIGN.md).
"""

from pandas.lazy.engine.morsel.scheduler import (
    MorselPipeline,
    on_worker,
    run_pipelines,
    worker_count,
)

__all__ = ["MorselPipeline", "on_worker", "run_pipelines", "worker_count"]
