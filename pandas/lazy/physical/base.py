"""Physical plan base classes: PhysicalPlan, ExecutionContext, PhysicalMaterialize."""

from __future__ import annotations

from abc import (
    ABC,
    abstractmethod,
)
from dataclasses import (
    dataclass,
    field,
)
import threading
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    TypeAlias,
)

import numpy as np
import pyarrow as pa

from pandas.lazy.backends.convert import concat_parts
from pandas.lazy.backends.spill import (
    SpillConfig,
    SpillManager,
)
from pandas.lazy.types import arrow_type_of_times

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )

    from pandas.lazy.backends.budget import MemoryBudget
    from pandas.lazy.backends.types import (
        ArrayDict,
        ArrayLike,
    )
    from pandas.lazy.expr import Expr
    from pandas.lazy.physical.join.memory import SplitTable
    from pandas.lazy.physical.range_parts import KeySample
    from pandas.lazy.types import Schema


class TiesSeen(Exception):
    """A sort that checks for ties (``check_ties``) found two rows with
    equal keys: the order of its input decides theirs, and it was not
    kept. The query runs again keeping it (engine/pipeline.py)."""


def empty_schema_arrays(schema: Schema) -> ArrayDict:
    """Zero-row arrays, each as the engine holds its column."""
    arrays: ArrayDict = {}
    for col_name, dt in schema.fields.items():
        in_arrow = dt.arrow_type or arrow_type_of_times(dt)
        if in_arrow is not None:
            arrays[col_name] = pa.array([], type=in_arrow)
        else:
            dtype = dt.numpy_dtype if dt.numpy_dtype is not None else object
            empty: ArrayLike = np.array([], dtype=dtype)
            if dt.na_semantics == "na" and dt.numpy_dtype is not None:
                empty = pa.array(empty)  # (a masked column is held in Arrow)
            arrays[col_name] = empty
    return arrays


def get_ordered_columns(batches: list[ArrayDict]) -> list[str]:
    """
    Get column names in deterministic order from a list of batches.

    When concatenating batches, we need to iterate over columns in a
    consistent order. Simply using `set()` would produce non-deterministic
    ordering because set iteration order depends on hash values.

    This function preserves the column order from the first batch that
    contains each column, ensuring deterministic output column order.

    Parameters
    ----------
    batches : list of ArrayDict
        List of batches to get column names from.

    Returns
    -------
    list of str
        Column names in deterministic order (preserving first occurrence order).
    """
    seen: set[str] = set()
    ordered: list[str] = []
    for batch in batches:
        for col_name in batch.keys():
            if col_name not in seen:
                seen.add(col_name)
                ordered.append(col_name)
    return ordered


# =============================================================================
# Physical Plan Nodes
# =============================================================================


# The projections stacked above a node, innermost first: each level is its
# expressions and the backend that evaluates them.
ProjectionLevels: TypeAlias = "tuple[tuple[Expr, ...], ...]"


@dataclass
class PhysicalPlan(ABC):
    """
    Base class for physical plan nodes.

    Physical plans represent concrete execution strategies with backend
    and algorithm choices already made.

    Streaming Execution
    -------------------
    Physical plan nodes can support streaming execution through the
    `execute_batches()` method. This enables:

    - Memory efficiency: Process data larger than RAM
    - Early termination: Stop reading when limit is satisfied
    - Better cache locality: Process in L3-cache-friendly batches

    Operators that support streaming should override `execute_batches()`
    and set `supports_streaming` to True. The default implementation
    calls `execute()` and yields a single batch.
    """

    # True for a node that only hands on arrays it already holds: executing
    # it is not worth a thread
    result_is_ready: ClassVar[bool] = False

    def projection_levels(self) -> ProjectionLevels | None:
        """The projections this node applies, innermost first, as
        ``(exprs, ...)``; None when it is not a plain projection
        (or a fused run of projections)."""
        return None

    @abstractmethod
    def execute(self, context: ExecutionContext) -> ArrayDict:
        """
        Execute this physical plan node and return all results at once.

        Parameters
        ----------
        context : ExecutionContext
            Execution context with runtime state.

        Returns
        -------
        ArrayDict
            The result as a dictionary mapping column names to arrays.
            Index columns are stored as "__index__" or "__index_N__".
        """
        ...

    def execute_batches(self, context: ExecutionContext) -> Iterator[ArrayDict]:
        """
        Execute this physical plan node and yield batches of results.

        This method enables streaming execution for memory efficiency
        and early termination. Override this method for operators that
        can process data in batches (e.g., scan, filter, project, limit).

        The default implementation calls execute() and yields a single batch.
        Operators that need all data (e.g., sort, aggregate) should use
        the default implementation.

        Parameters
        ----------
        context : ExecutionContext
            Execution context with runtime state.

        Yields
        ------
        ArrayDict
            Batches of results, each as a dictionary mapping column names
            to arrays.

        Notes
        -----
        Streaming operators should:
        1. Override this method to yield batches from input
        2. Set `supports_streaming` property to True
        3. Check `context.batch_size` for suggested batch size

        Pipeline breakers (sort, aggregate, distinct) should use the
        default implementation which materializes all data.
        """
        yield self.execute(context)

    @property
    def supports_streaming(self) -> bool:
        """
        Whether this operator supports batch-by-batch streaming execution.

        Returns True if this operator can process data incrementally
        without needing all input data at once. Pipeline breakers
        (sort, aggregate, distinct, join) return False.

        Returns
        -------
        bool
            True if streaming is supported, False otherwise.
        """
        return False

    @property
    def is_pipeline_breaker(self) -> bool:
        """
        Whether this operator breaks the streaming pipeline.

        Pipeline breakers are operators that must consume ALL input data
        before producing ANY output. This creates a materialization boundary
        in the execution pipeline.

        The physical planner wraps inputs to breaker operators with explicit
        PhysicalMaterialize nodes, making boundaries visible in the plan.

        Returns
        -------
        bool
            True if this operator requires all input before producing output.
        """
        return False

    def _materialize_input(
        self, input_plan: PhysicalPlan, context: ExecutionContext
    ) -> ArrayDict:
        """
        Materialize input from a potentially streaming source.

        This helper should be used by pipeline breakers (sort, aggregate,
        distinct, join) that need all data before processing.

        Parameters
        ----------
        input_plan : PhysicalPlan
            The input plan to execute.
        context : ExecutionContext
            Execution context.

        Returns
        -------
        ArrayDict
            Materialized data from the input.
        """
        return input_plan.execute(context)

    @abstractmethod
    def children(self) -> list[PhysicalPlan]:
        """Return child plan nodes."""
        ...

    @property
    @abstractmethod
    def output_schema(self) -> Schema:
        """Return the output schema of this node."""
        ...


# Boolean row-selection column a fused pipeline with ``defer_selection`` adds
# for its grouped-aggregate consumer (see PhysicalFusedPipeline).
SELECTION_COL = "__lazy_selection__"


@dataclass
class ExecutionContext:
    """
    Runtime context for physical plan execution.

    Holds state needed during execution, like intermediate results
    and configuration.
    """

    # Whether to use strict mode (fail on fallbacks)
    strict: bool = False

    # Cache for intermediate results (for CSE)
    cache: dict[int, Any] = field(default_factory=dict)

    # Results of common (shared) subplans, computed once per collect and
    # reused by every consumer (see PhysicalCachedSubplan). Unlike the CSE
    # cache this is deliberately SHARED across clone_for_subplan contexts -
    # concurrent feeders of different breakers may request the same shared
    # subplan; the lock serializes its first computation.
    subplan_cache: dict[Any, Any] = field(default_factory=dict)
    subplan_lock: Any = field(default_factory=threading.Lock)

    # Index metadata (populated by PhysicalScan)
    index_names: list[str | None] = field(default_factory=list)
    index_is_multi: bool = False
    # Whether to preserve index during operations (for groupby, join)
    preserve_index: bool = False
    # Whether user explicitly set an index via set_index()
    # When True, index is always reconstructed regardless of preserve_index
    user_set_index: bool = False
    # Whether anything reads a source frame's own index: the result keeps
    # it (preserve_index) or a reset_index turns it into a column. When not,
    # a frame scan leaves it out (a RangeIndex would be built as an int64
    # array of every row: 46 MB for TPC-H's lineitem at SF-1). Set by
    # ``execute_physical_plan``; True (keep it) elsewhere.
    source_index_read: bool = True
    # The file being written, "" for one that is not known by name: a query may
    # write the file it reads, which cannot be read again then
    writes_to: str | None = None

    # Relaxed output ordering (collect(order="relaxed")). When True, the
    # final result's row order is unspecified, so no
    # operator has to put its rows back in order.
    # Intermediate order-dependent values (shift/cum_*) are still computed
    # over a well-defined order; only the terminal output order is relaxed.
    order_relaxed: bool = False

    # Columns a join chain left ungathered for the aggregate above it
    # ((chain, name) -> (base array, row indices or None)); see
    # PhysicalJoinChain.deferred.
    deferred_columns: dict[tuple[int, str], Any] = field(default_factory=dict)

    # Dictionaries of the string group keys a join chain gathered as int
    # codes for the aggregate above it ((chain, column) -> Arrow dictionary);
    # see PhysicalJoinChain.coded.
    key_dictionaries: dict[tuple[int, str], Any] = field(default_factory=dict)

    # Group keys that a join chain numbered on their tables for the aggregate above
    # it (chain -> ``join.table_keys.TableKeys`` of each table)
    table_keys: dict[int, list[Any]] = field(default_factory=dict)

    # Parallelism configuration
    # Number of workers for parallel execution (None = auto based on CPU count)
    n_workers: int | None = None
    # Minimum number of expressions before parallelizing (overhead threshold)
    # ThreadPoolExecutor has ~1-2ms overhead per submission, so only parallelize
    # when there are enough heavy expressions to amortize this cost
    parallel_threshold: int = 8

    # Streaming configuration
    # Batch size for streaming execution (64K rows is L3 cache friendly)
    batch_size: int = 65536
    # Whether streaming execution is enabled
    streaming_enabled: bool = False
    # Set by a limit while it draws batches from its input: a file scan
    # below then yields batches, so that the read stops with the limit
    stop_early: bool = False

    # Spill configuration for out-of-core processing
    # When enabled, intermediate results can be spilled to disk under memory pressure
    _spill_manager: SpillManager | None = field(default=None, repr=False)
    _spill_config: SpillConfig | None = field(default=None, repr=False)

    # The query's memory budget (backends/budget.py): operators that keep
    # state reserve from it and spill to disk when it says no. None when
    # the free memory is not known.
    memory_budget: MemoryBudget | None = field(default=None, repr=False)

    def clone_for_subplan(self) -> ExecutionContext:
        """
        Create an independent context for executing a subplan concurrently.

        Configuration (strict mode, parallelism,
        streaming, thresholds, spill settings) is carried over; mutable
        per-execution state (CSE cache, index metadata, user_set_index)
        starts fresh so concurrent subplans cannot race on it. Callers
        decide which subplan's index metadata to propagate back.
        """
        return ExecutionContext(
            strict=self.strict,
            preserve_index=self.preserve_index,
            source_index_read=self.source_index_read,
            order_relaxed=self.order_relaxed,
            n_workers=self.n_workers,
            parallel_threshold=self.parallel_threshold,
            batch_size=self.batch_size,
            streaming_enabled=self.streaming_enabled,
            _spill_manager=self._spill_manager,
            _spill_config=self._spill_config,
            memory_budget=self.memory_budget,
            subplan_cache=self.subplan_cache,
            subplan_lock=self.subplan_lock,
        )

    @property
    def spill_manager(self) -> SpillManager | None:
        """
        Get the spill manager, creating one if spill config is set.

        The spill manager handles disk spilling of intermediate results
        when memory pressure is detected. Used by memory-intensive operators
        like sort, join, and groupby.
        """
        if self._spill_manager is not None:
            return self._spill_manager

        if self._spill_config is not None and self._spill_config.enabled:
            self._spill_manager = SpillManager(self._spill_config)
            return self._spill_manager

        return None

    @property
    def spill_enabled(self) -> bool:
        """Check if spilling is enabled."""
        return self._spill_config is not None and self._spill_config.enabled

    def check_memory_pressure(self) -> bool:
        """
        Check memory pressure and spill if needed.

        Returns True if spilling occurred.
        """
        manager = self.spill_manager
        if manager is None:
            return False

        spilled = manager.check_memory_pressure()
        return len(spilled) > 0


# =============================================================================
# Materialization Boundary
# =============================================================================


@dataclass
class PhysicalMaterialize(PhysicalPlan):
    """
    Explicit materialization boundary in the execution pipeline.

    This node forces full materialization of its input, converting a streaming
    iterator into a complete in-memory (or spilled) dataset. It serves as an
    explicit boundary between streaming pipelines.

    Purpose
    -------
    Making materialization explicit enables:

    1. **Clear pipeline boundaries**: The plan clearly shows where streaming
       stops and full data access is required.

    2. **Centralized spill management**: All spill logic happens here, not
       scattered across operator implementations.

    3. **Operator fusion boundaries**: Fusion can safely combine operators
       within a pipeline but knows not to cross Materialize nodes.

    4. **Explain/debug clarity**: Query plans clearly show where data
       is fully buffered.

    When Materialize is Inserted
    ----------------------------
    The physical planner inserts Materialize nodes before:

    - **Sort**: Needs all rows to determine global order
    - **Distinct**: Needs all values to deduplicate globally
    - **Aggregate**: Needs all rows per group (without partial agg)
    - **HashJoin build side**: Must build complete hash table before probe

    Example
    -------
    Before (implicit materialization inside Sort):
        Sort(input=Filter(Project(Scan)))

    After (explicit boundary):
        Sort(input=Materialize(Filter(Project(Scan)), reason="sort"))

    The execution result is identical, but now:
    - Spill decisions are centralized in Materialize
    - explain() shows the boundary clearly
    - Fusion knows not to cross it

    Parameters
    ----------
    input : PhysicalPlan
        The input plan to materialize.
    reason : str
        Why materialization is required. Used for debugging and explain().
        Common values: "sort", "distinct", "aggregate", "hash_join_build",
        "backend_convert".

    Attributes
    ----------
    is_pipeline_breaker : bool
        Always True - this node is the pipeline breaker.
    supports_streaming : bool
        Always False - output is fully materialized.
    """

    input: PhysicalPlan
    reason: str

    def execute(self, context: ExecutionContext) -> ArrayDict:
        """
        Materialize all input batches into a single result.

        This consumes the entire input (via execute_batches if streaming,
        otherwise via execute) and returns the complete dataset.
        """

        # If input doesn't support streaming, just execute directly
        if not self.input.supports_streaming:
            return self.input.execute(context)

        # Consume all batches from streaming input
        batches: list[ArrayDict] = list(self.input.execute_batches(context))

        if not batches:
            # nothing passed (a filter matched no row): the columns stay
            return empty_schema_arrays(self.output_schema)

        if len(batches) == 1:
            return batches[0]

        # Concatenate all batches
        columns = get_ordered_columns(batches)
        result: ArrayDict = {}

        for col in columns:
            arrays_to_concat = [batch[col] for batch in batches if col in batch]
            if not arrays_to_concat:
                continue

            # Arrow parts stay a ChunkedArray: combine_chunks on string
            # columns overflows int32 offsets past 2 GB (TPC-H q13's
            # o_comment at SF-100), and downstream kernels accept chunks.
            result[col] = concat_parts(arrays_to_concat, "materialize")

        return result

    def children(self) -> list[PhysicalPlan]:
        return [self.input]

    @property
    def output_schema(self) -> Schema:
        return self.input.output_schema

    @property
    def is_pipeline_breaker(self) -> bool:
        """Materialize is always a pipeline breaker by definition."""
        return True

    @property
    def supports_streaming(self) -> bool:
        """Materialize does not support streaming output."""
        return False


class Projected(dict[Any, Any]):
    """The finished output of the projection ``levels`` (see
    ``PhysicalPlan.projection_levels``), handed over by the operator below
    it."""

    levels: ProjectionLevels = ()


def same_levels(a: ProjectionLevels | None, b: ProjectionLevels | None) -> bool:
    return (
        a is not None
        and b is not None
        and len(a) == len(b)
        and all(x is y for x, y in zip(a, b, strict=True))
    )


def take_finished(node: PhysicalPlan, arrays: ArrayDict) -> ArrayDict | None:
    """``arrays`` as ``node``'s output when it is the ``Projected`` result
    of exactly ``node``'s projections; None for ordinary input."""
    if not isinstance(arrays, Projected):
        return None
    if not same_levels(arrays.levels, node.projection_levels()):
        raise RuntimeError("a finished projection reached the wrong operator")
    from pandas.lazy.physical.late import with_late

    return with_late(dict(arrays))


def concat_batches(parts: list[ArrayDict], schema: Schema | None) -> ArrayDict:
    """Batches of one stream as one, skipping empty ones (``schema``'s
    empty columns when all are)."""
    parts = [p for p in parts if p and len(next(iter(dict.values(p))))]
    if not parts:
        return empty_schema_arrays(schema) if schema is not None else {}
    if len(parts) == 1:
        return parts[0]
    return {
        name: concat_parts([p[name] for p in parts], "stream")
        for name in parts[0]
        if all(name in p for p in parts)
    }


@dataclass
class OrderDropped:
    """Whether an operator that may leave its rows in another order than
    eager's (``order_free``) did so as it ran: a streamed group-by, a left
    join part by part. The sorts above then check for ties
    (``PhysicalSort.tie_sources``). One for the node and the copies made of
    it to run."""

    seen: bool = False


@dataclass(frozen=True)
class Again:
    """How the batches of a file scan are read once more, from the first, and
    no fewer than the rows they have."""

    batches: Callable[[], Iterator[ArrayDict]]
    rows: int


@dataclass
class StreamedBatches(PhysicalPlan):
    """Adapter: the batches of a file-scan pipeline, read as they are
    asked for (once). Stands in for the input of a group-by or a join
    chain (physical/groupby/stream.py, physical/join/stream.py)."""

    supports_streaming: ClassVar[bool] = True

    batches: Iterator[ArrayDict]
    schema: Schema | None = None
    # how a join chain splits this table by key, when it is one of those
    # that would not fit (physical/join/memory.py); None for the table that
    # streams through the chain
    split: SplitTable | None = None
    # the range of its key when a semi or anti join only marks the keys of
    # this table (physical/join/side.py)
    key_range: tuple[int, int] | None = None
    # its text columns that come as codes, for a sort or a distinct
    # (physical/text_codes.py)
    coded: dict[str, pa.DataType] | None = None
    # values of its key, for an outer join in ranges (physical/join/ranges.py)
    sample_key: Callable[[], list[KeySample]] | None = None
    # set where reading them once more is cheap (distinct_two_passes.py)
    again: Again | None = None

    def execute(self, context: ExecutionContext) -> ArrayDict:
        return concat_batches(list(self.batches), self.schema)

    def execute_batches(self, context: ExecutionContext) -> Iterator[ArrayDict]:
        yield from self.batches

    def children(self) -> list[PhysicalPlan]:
        return []

    @property
    def output_schema(self) -> Schema:
        return self.schema  # type: ignore[return-value]


@dataclass
class PrecomputedInput(PhysicalPlan):
    """Adapter: a plan node whose execution result is already known.

    Any existing node runs inside the pipeline engine by replacing its plan
    input(s) with one
    of these, reusing the node's own execute() unchanged. When the
    producing pipeline ran in an isolated sub-context, the captured
    index metadata is replayed into whatever context this adapter is
    executed under — multi-input nodes execute their inputs inside
    per-side context clones and then merge metadata by their own rules
    (join: left wins; concat: first input wins), so replaying here lets
    that existing merge logic run unchanged.
    """

    result_is_ready: ClassVar[bool] = True

    arrays: ArrayDict
    schema: Schema | None = None
    index_names: list[Any] | None = None
    index_is_multi: bool = False
    user_set_index: bool = False

    def execute(self, context: ExecutionContext) -> ArrayDict:
        if self.index_names is not None:
            context.index_names = self.index_names
            context.index_is_multi = self.index_is_multi
        if self.user_set_index:
            context.user_set_index = True
        return self.arrays

    def children(self) -> list[PhysicalPlan]:
        return []

    @property
    def output_schema(self) -> Schema:
        return self.schema  # type: ignore[return-value]
