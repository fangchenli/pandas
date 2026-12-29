"""The pipelines that a physical plan is compiled to.

A ``Pipeline`` is a source, the operators that its rows go through and a ``Sink``.
What needs all its input first (a sort, a group-by, a join) is a sink, and its result
the source of the pipelines after it.
"""

from __future__ import annotations

from abc import (
    ABC,
    abstractmethod,
)
from collections.abc import Generator
import dataclasses
from dataclasses import (
    dataclass,
    field,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

from pandas.lazy.engine.parallel import concat_morsel_results
from pandas.lazy.physical import (
    ExecutionContext,
    PhysicalCSVScan,
    PhysicalFilter,
    PhysicalFusedPipeline,
    PhysicalLimit,
    PhysicalMaterialize,
    PhysicalParquetScan,
    PhysicalPlan,
    PhysicalProject,
    PhysicalScan,
)
from pandas.lazy.physical.base import (
    Again,
    OnEachBatch,
    PrecomputedInput,
    StreamedBatches,
)
from pandas.lazy.physical.children import with_inputs

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )

    import pyarrow as pa

    from pandas.lazy.backends.types import ArrayDict
    from pandas.lazy.engine.decisions import PipelineDecisions
    from pandas.lazy.physical.join.memory import SplitTable
    from pandas.lazy.physical.range_parts import KeySample
    from pandas.lazy.types import Schema


# Nodes that are pipeline sources (no plan inputs).
FILE_SCANS = (PhysicalParquetScan, PhysicalCSVScan)


SOURCE_TYPES = (PhysicalScan, *FILE_SCANS)


# Nodes that stream morsel-by-morsel and therefore chain inside one
# pipeline. Everything else terminates a pipeline as a sink.
# PhysicalMaterialize is included: with a PrecomputedInput input its
# execute() is a pass-through plus bookkeeping, identical to today.
STREAMING_TYPES = (
    PhysicalFilter,
    PhysicalProject,
    PhysicalFusedPipeline,
    PhysicalLimit,
    PhysicalMaterialize,
)


@dataclass
class Morsel:
    """A unit of data flowing through a pipeline.

    M1 uses a single morsel per pipeline (the whole input); ``seq``
    exists for the order-preserving merges of M3+. Index metadata rides
    along when the producing pipeline ran in an isolated sub-context
    (multi-input sinks), mirroring how join/concat capture each side's
    metadata from their per-side cloned contexts.
    """

    arrays: ArrayDict
    seq: int = 0
    # G4: when set, the producing pipeline skipped concatenation and the
    # consuming (aggregate) sink streams these batches instead.
    batches: list[Any] | None = None
    # a file scan's batches, read as the consuming group-by asks for them
    stream: Iterator[ArrayDict] | None = None
    # how the join it goes to splits this table
    split: SplitTable | None = None
    # the range of the key, when a semi or anti join only marks it
    key_range: tuple[int, int] | None = None
    # values of the key of ``stream``, for a join in ranges of it
    sample_key: Callable[[], list[KeySample]] | None = None
    # the text columns of ``stream`` that are codes
    coded: dict[str, pa.DataType] | None = None
    # how ``stream`` is read once more
    again: Again | None = None
    # what is done with each batch of ``stream`` where it is read
    on_each: OnEachBatch | None = None
    index_names: list[Any] | None = None
    index_is_multi: bool = False
    user_set_index: bool = False


@dataclasses.dataclass
class PrecomputedBatches:
    """Adapter: a plan input whose result is a list of ready batches.

    ``supports_streaming`` is True, so PhysicalHashAggregate's existing
    streaming (map/reduce) path consumes the batches via
    ``execute_batches`` — partial-aggregating each instead of requiring
    one materialized input (the G4 win: no full-width concatenation of a
    filtered 17M-row intermediate). Batches are coalesced to ~2M rows per
    yield to amortize per-batch aggregation overhead.
    """

    batches: list[Any]
    schema: Schema | None = None
    COALESCE_ROWS = 2_000_000

    supports_streaming = True

    def execute(self, context: ExecutionContext) -> ArrayDict:

        return concat_morsel_results(self.batches) if self.batches else {}

    def execute_batches(self, context: ExecutionContext) -> Iterator[Any]:

        group: list[ArrayDict] = []
        rows = 0
        for b in self.batches:
            group.append(b)
            rows += len(next(iter(b.values()))) if b else 0
            if rows >= self.COALESCE_ROWS:
                yield concat_morsel_results(group)
                group, rows = [], 0
        if group:
            yield concat_morsel_results(group)

    def children(self) -> list[PhysicalPlan]:
        return []

    @property
    def output_schema(self) -> Schema:
        return self.schema  # type: ignore[return-value]


class Sink(ABC):
    """A pipeline terminator: consumes morsels, produces a result."""

    @abstractmethod
    def consume(self, morsel: Morsel, slot: int, context: ExecutionContext) -> None:
        """Accept a morsel from the pipeline feeding input ``slot``."""

    @abstractmethod
    def finalize(self, context: ExecutionContext) -> ArrayDict:
        """Produce the sink's output after all inputs are consumed."""


class CollectSink(Sink):
    """Terminal sink: the query result."""

    def __init__(self) -> None:
        self._arrays: ArrayDict | None = None

    def consume(self, morsel: Morsel, slot: int, context: ExecutionContext) -> None:
        self._arrays = morsel.arrays

    def finalize(self, context: ExecutionContext) -> ArrayDict:
        assert self._arrays is not None, "CollectSink finalized before consume"
        return self._arrays


class BatchSink(CollectSink):
    """Terminal sink that hands the result on batch by batch
    (``LazyFrame.sink_parquet``): ``write`` is called for each, and
    nothing is kept. The last pipeline streams into it where it can: from
    a file scan, a join chain that streams, or a sort that merges spilled
    runs."""

    def __init__(self, write: Callable[[ArrayDict], None]) -> None:
        super().__init__()
        self._write = write

    def consume(self, morsel: Morsel, slot: int, context: ExecutionContext) -> None:
        if morsel.stream is not None:
            stream = morsel.stream
            try:
                for batch in stream:
                    self._write(batch)
            finally:
                # (an error of ``write`` keeps it alive in its traceback)
                if isinstance(stream, Generator):
                    stream.close()
        elif morsel.batches is not None:
            for batch in morsel.batches:
                self._write(batch)
        else:
            self._write(morsel.arrays)

    def finalize(self, context: ExecutionContext) -> ArrayDict:
        return {}


class NodeSink(Sink):
    """A pipeline breaker, wrapping the node's existing execution logic.

    M1 form: collect each input pipeline's (single) morsel into its
    slot, then run the node with PrecomputedInput inputs. M4/M5 replace
    specific NodeSinks with truly parallel accumulate/merge sinks
    behind this same interface.
    """

    def __init__(self, node: PhysicalPlan, n_slots: int) -> None:
        self.node = node
        self.n_slots = n_slots
        self._slots: list[Morsel | None] = [None] * n_slots
        self._result: ArrayDict | None = None
        # a sort whose consumer takes its result in batches
        self.stream_out = False
        # a concat whose consumer takes its result in batches
        self.gives_batches = False
        # and whether that comes from the batches of the scans it reads
        self.scans_stream = False

    def consume(self, morsel: Morsel, slot: int, context: ExecutionContext) -> None:
        self._slots[slot] = morsel

    def taken(self, slot: int) -> Morsel | None:
        """What came for the input ``slot``, if that has run."""
        return self._slots[slot]

    def morsels(self) -> list[Morsel]:
        """What came for each input."""
        return [m for m in self._slots if m is not None]

    @property
    def streams(self) -> bool:
        """Whether an input is a file scan's batches, read as they are
        asked for."""
        return any(m is not None and m.stream is not None for m in self._slots)

    def finalize(self, context: ExecutionContext) -> ArrayDict:
        if self._result is None:
            self._result = self.bound().execute(context)
            # the inputs are not needed again
            self._slots = [None] * self.n_slots
        return self._result

    def take(self, context: ExecutionContext) -> ArrayDict:
        """The result, for the one pipeline that reads it: the sink keeps
        nothing after (a finished input of a later operator would stay
        held until the query ends)."""
        result = self.finalize(context)
        self._result = None
        return result

    def bound(self) -> PhysicalPlan:
        """The node over its inputs as they came."""
        children = self.node.children()
        # PrecomputedBatches stands in for a plan without being one
        inputs: list[Any] = [
            (
                StreamedBatches(
                    batches=m.stream,  # type: ignore[union-attr]
                    schema=child.output_schema,
                    split=m.split,  # type: ignore[union-attr]
                    key_range=m.key_range,  # type: ignore[union-attr]
                    coded=m.coded,  # type: ignore[union-attr]
                    sample_key=m.sample_key,  # type: ignore[union-attr]
                    again=m.again,  # type: ignore[union-attr]
                    on_each=m.on_each,  # type: ignore[union-attr]
                )
                if m.stream is not None  # type: ignore[union-attr]
                else PrecomputedBatches(
                    batches=m.batches,  # type: ignore[union-attr]
                    schema=child.output_schema,
                )
                if m.batches is not None  # type: ignore[union-attr]
                else PrecomputedInput(
                    arrays=m.arrays,  # type: ignore[union-attr]
                    schema=child.output_schema,
                    index_names=m.index_names,  # type: ignore[union-attr]
                    index_is_multi=m.index_is_multi,  # type: ignore[union-attr]
                    user_set_index=m.user_set_index,  # type: ignore[union-attr]
                )
            )
            for m, child in zip(self._slots, children, strict=True)
        ]
        return with_inputs(self.node, inputs)


@dataclass
class Pipeline:
    """source → [streaming operators] → sink (one input slot of it)."""

    pid: int
    # Exactly one of the two sources is set:
    source_node: PhysicalPlan | None  # a scan
    source_sink: Sink | None  # upstream breaker's output
    operators: list[PhysicalPlan]
    sink: Sink
    sink_slot: int
    # Set by the decision layer (engine/decisions.py)
    decisions: PipelineDecisions | None = None
    # whether nothing sees the order of the rows it hands its sink
    hides_order: bool = False
    # whether its operators can do without the order of its rows, once that is known
    order_transparent: bool | None = None

    def describe(self) -> str:
        if self.source_node is not None:
            src = type(self.source_node).__name__
        else:
            src = f"sink:{type(self.source_sink).__name__}"
            if isinstance(self.source_sink, NodeSink):
                src = f"sink:{type(self.source_sink.node).__name__}"
        ops = " -> ".join(type(op).__name__ for op in self.operators) or "(passthrough)"
        dst = type(self.sink).__name__
        if isinstance(self.sink, NodeSink):
            dst = f"{type(self.sink.node).__name__}Sink"
        text = f"P{self.pid}: {src} -> [{ops}] -> {dst}[slot {self.sink_slot}]"
        if self.decisions is not None:
            text += f"\n      {self.decisions.describe()}"
        return text


@dataclass
class PipelineGraph:
    """All pipelines of a query, in execution (topological) order."""

    pipelines: list[Pipeline] = field(default_factory=list)
    collect_sink: CollectSink | None = None

    def describe(self) -> str:
        lines = ["Pipeline graph:"]
        lines += [f"  {p.describe()}" for p in self.pipelines]
        return "\n".join(lines)


@dataclass
class _OpenPipeline:
    """Compiler state: a pipeline whose sink is not yet assigned."""

    source_node: PhysicalPlan | None
    source_sink: Sink | None
    operators: list[PhysicalPlan]


class PipelineCompiler:
    """Compile a physical plan tree into a PipelineGraph."""

    def __init__(self) -> None:
        self._graph = PipelineGraph()
        self._next_pid = 1

    def compile(self, plan: PhysicalPlan) -> PipelineGraph:
        open_pipeline = self._compile(plan)
        sink = CollectSink()
        self._close(open_pipeline, sink, slot=0)
        self._graph.collect_sink = sink
        return self._graph

    def _compile(self, node: PhysicalPlan) -> _OpenPipeline:
        if isinstance(node, SOURCE_TYPES):
            return _OpenPipeline(source_node=node, source_sink=None, operators=[])

        if isinstance(node, STREAMING_TYPES):
            open_pipeline = self._compile(node.children()[0])
            open_pipeline.operators.append(node)
            return open_pipeline

        # Breaker (or any node without special handling): terminate each
        # input's pipeline into a NodeSink wrapping this node.
        children = node.children()
        if not children:
            # Leaf node we don't recognize as a source (defensive):
            # treat as a source.
            return _OpenPipeline(source_node=node, source_sink=None, operators=[])
        sink = NodeSink(node, n_slots=len(children))
        for slot, child in enumerate(children):
            self._close(self._compile(child), sink, slot)
        return _OpenPipeline(source_node=None, source_sink=sink, operators=[])

    def _close(self, open_pipeline: _OpenPipeline, sink: Sink, slot: int) -> None:
        self._graph.pipelines.append(
            Pipeline(
                pid=self._next_pid,
                source_node=open_pipeline.source_node,
                source_sink=open_pipeline.source_sink,
                operators=open_pipeline.operators,
                sink=sink,
                sink_slot=slot,
            )
        )
        self._next_pid += 1
