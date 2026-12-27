"""
Pipeline execution engine (lazy_dev/docs/ENGINE_DESIGN.md).

M1: every physical plan compiles to an explicit PipelineGraph —
streaming operator chains between breaker Sinks — executed single-morsel
with behavior identical to the recursive executor.
"""

from pandas.lazy.engine.graph import (
    CollectSink,
    Morsel,
    NodeSink,
    Pipeline,
    PipelineCompiler,
    PipelineGraph,
    Sink,
)
from pandas.lazy.engine.morsel import jointree  # noqa: F401  (sets engine_entry)
from pandas.lazy.engine.pipeline import (
    PipelineExecutor,
    execute_as_pipelines,
    render_pipelines,
    write_as_pipelines,
)

__all__ = [
    "CollectSink",
    "Morsel",
    "NodeSink",
    "Pipeline",
    "PipelineCompiler",
    "PipelineExecutor",
    "PipelineGraph",
    "Sink",
    "execute_as_pipelines",
    "render_pipelines",
    "write_as_pipelines",
]
