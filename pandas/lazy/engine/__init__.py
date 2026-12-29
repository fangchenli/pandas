"""
Pipeline execution engine (lazy_dev/docs/ENGINE_DESIGN.md).

- ``graph`` -- a plan as pipelines: chains of operators between sinks.
- ``pipeline`` -- runs them, those that do not wait for each other side by side.
- ``run`` -- runs one of them.
- ``batches``, ``group_batches``, ``batch_ops`` -- which take their rows in batches.
- ``decisions`` -- which operators may give their rows in another order.
- ``key_filters`` -- files read at the keys that a join leaves.
- ``small_reads`` -- small files read side by side.
- ``morsel`` -- join chains, run in morsels by all threads.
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
