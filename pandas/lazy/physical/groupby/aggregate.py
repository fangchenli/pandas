"""Physical plan: the hash aggregate operator (``PhysicalHashAggregate``) and
its execution paths. Key coding, reductions, sorted keys and the coded
group-by live in the ``groupby_*`` modules beside it."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas.lazy.backends import (
    dispatch_kernel,
)
from pandas.lazy.backends.convert import (
    array_to_pandas,
    extract_array,
    get_array_backend,
    mask_nan_to_null,
    record_fallback,
    selection_to_arrow,
    selection_to_numpy,
    to_arrow,
)
from pandas.lazy.backends.grouped import (
    NamedAggregates,
    QuantileInterpolation,
    Quantiles,
    grouped_in_pandas,
    quantile_arguments,
)
from pandas.lazy.backends.numpy.core import sliced_reduce
from pandas.lazy.backends.numpy.distinct import distinct_count
from pandas.lazy.backends.types import (
    INDEX_COL_NAME,
    AggSpec,
    ArrayDict,
    index_col_name,
    is_index_col,
)
from pandas.lazy.expr import (
    Expr,
    extract_output_name,
)
from pandas.lazy.expr_props import is_row_wise
from pandas.lazy.ir import (
    Alias,
    Call,
    FieldRef,
    Literal,
)
from pandas.lazy.naming import (
    fresh_name,
    fresh_names,
)
from pandas.lazy.physical import late as late_columns
from pandas.lazy.physical.base import (
    SELECTION_COL,
    ExecutionContext,
    OrderDropped,
    PhysicalPlan,
    PrecomputedInput,
    StreamedBatches,
    empty_schema_arrays,
)
from pandas.lazy.physical.gather import (
    parallel_index,
    take_all_columns,
)
from pandas.lazy.physical.groupby import gates
from pandas.lazy.physical.groupby.coded import (
    TopGroups,
    _coded_beats_acero,
    _coded_grouped_arrays,
    _is_text,
    _keys_beside_values,
    _quantiles_together,
)
from pandas.lazy.physical.groupby.keys import (
    _combine_key_codes,
    _combine_partition_keys,
    _dense_value_codes,
    _first_appearance_key_codes,
    _partition_key_arrays,
    _string_hash_grouped_table,
    few_text_distinct_count,
    groupby_pool,
    hashed_text_distinct_count,
)
from pandas.lazy.physical.groupby.reduce import (
    _CODED_DISTINCT_AGGS,
    _apply_selection,
    _arrow_sum_in_eager_type,
    _arrow_value_codes,
    _direct_address_grouped_arrays,
    _grouped_nunique,
    _one_zero_distinct,
    _selected_counts,
    _source_key_unique,
)
from pandas.lazy.physical.groupby.sorted_keys import (
    _HAVING_OPS,
    _GroupsFiltered,
    _sorted_key_aggs,
    _sorted_key_aggs_selected,
    _sorted_key_having,
)
from pandas.lazy.physical.groupby.stream import (
    execute_streamed,
    streamed_batches,
)
from pandas.lazy.physical.join.composite import SelectedArrays
from pandas.lazy.physical.late import (
    BlankedText,
    LateColumn,
    late_source,
    with_late,
)
from pandas.lazy.physical.string_keys import decode_group_keys
from pandas.lazy.threads import (
    on_engine_thread,
    thread_count,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )

    import pandas as pd
    from pandas.lazy.backends.types import ArrayLike
    from pandas.lazy.physical.late import LateColumns
    from pandas.lazy.types import Schema


# =============================================================================
# Aggregation Nodes
# =============================================================================

# Merge functions for two-phase streaming aggregation
# Maps: original_agg -> merge_agg (to combine partial results)
_STREAMING_MERGE_FUNCS: dict[str, str] = {
    "sum": "sum",  # sum of partial sums
    "count": "sum",  # sum of partial counts
    "min": "min",  # min of partial mins
    "max": "max",  # max of partial maxes
    "first": "first",  # first of firsts (batch order preserved)
    "last": "last",  # last of lasts (batch order preserved)
    # mean handled specially: track (sum, count), then divide
}


# Parallel partitioned grouped-aggregate (lazy_dev/docs/PARALLEL_GROUPBY_SCOPE.md).
# Arrow's Table.group_by is single-threaded but has the best serial hash-agg
# kernel measured (2.4x Polars' serial). Polars wins high-cardinality group-bys
# purely by parallelism. So: hash-partition rows by the group key so every group
# lands wholly in one bucket, run Arrow's group_by on each bucket on its own
# thread (pyarrow releases the GIL), then concat — no cross-bucket merge. Beats
# Polars ~1.9x on q20's shape (52 vs 102 ms SF-3) and is bit-exact vs the single
# Arrow group_by. Module toggle for controlled A/B.
_PARALLEL_GROUPBY = True
# rows from which a whole-column n_unique of text uses the group-by's key codes
_TEXT_DISTINCT_MIN_ROWS = 100_000


# ---------------------------------------------------------------------------
# Parallel string-key group-by via the lazy_groupby factorize kernel
# (lazy_dev/docs/STRING_HASH_AGGREGATE_KERNEL.md). Arrow's group_by on raw string
# keys is single-threaded and ~2x Polars on high-cardinality string groups; dictionary-
# encoding doesn't pay when keys are near-unique. So factorize the mixed
# (string + numeric/temporal) key into dense int64 codes IN PARALLEL, aggregate
# on the cheap codes via the existing Arrow kernel (covers every agg func, null
# semantics, decode), then attach the real key columns at each group's
# representative row. Reaches Polars parity on q10's group (~30 vs ~57 ms).
# Module toggle for controlled A/B.
_STRING_HASH_GROUPBY = True


def relevant_storage(storages: set[str]) -> str:
    """Summarize the storage of a groupby's keys and value columns.

    Returns ``"arrow"`` or ``"numpy"`` when every relevant column shares that
    format, ``"mixed"`` otherwise (``"numpy"`` when there are none). Storage
    decides the path: Arrow inputs aggregate in Arrow (acero), NumPy values
    through the coded group-by, anything else through eager pandas. No column
    is converted.
    """
    if not storages:
        return "numpy"
    if len(storages) > 1:
        return "mixed"
    return next(iter(storages))


def _with_arguments(func: str, arguments: dict[str, int]) -> Callable[..., Any]:
    """A pandas aggregation by name, called with keyword arguments."""

    def aggregate(values: pd.Series) -> float:
        return getattr(values, func)(**arguments)

    aggregate.__name__ = func
    return aggregate


# Aggregations the pandas groupby path runs, as pandas names.
_PANDAS_AGG_NAMES = {
    "sum": "sum",
    "mean": "mean",
    "min": "min",
    "max": "max",
    "count": "count",
    "first": "first",
    "last": "last",
    "std": "std",
    "var": "var",
    "median": "median",
    "prod": "prod",
    "product": "prod",
    "any": "any",
    "all": "all",
    "nunique": "nunique",
    "n_unique": "nunique",
    "count_distinct": "nunique",
}


# Hidden streaming-aggregation column: each group's first input position.
_FIRST_ROW = "__first_row__"


def _first_row_name(
    columns: ArrayDict, group_cols: list[str], agg_specs: list[AggSpec]
) -> str:
    """A name for the first-input-row helper column that no input column,
    key or aggregate output has (``__first_row__`` is a label a user may
    use too)."""
    return fresh_name(
        _FIRST_ROW, {*columns, *group_cols, *(out for out, _, _ in agg_specs)}
    )


def _rebatch_fixed(batches: Any, block_rows: int = 2_000_000) -> Iterator[Any]:
    """Re-slice a batch stream into EXACT fixed-size blocks.

    Parquet scanner batch boundaries vary run to run (readahead-dependent),
    so per-batch partial float sums were nondeterministic — measured at
    SF-300: 1.8M of 3M group sums differed between two identical runs,
    which broke TPC-H q15's ``total_revenue == max`` equality when its
    shared subquery was computed twice. Fixed block boundaries make the
    summation order a pure function of the row stream.
    """
    buf: list[Any] = []
    rows = 0

    def emit(n: int) -> ArrayDict:
        nonlocal buf, rows
        names = buf[0].keys()
        merged = {}
        for name in names:
            parts = [b[name] for b in buf]
            if isinstance(parts[0], (pa.Array, pa.ChunkedArray)):
                chunks: list[pa.Array] = []
                for p in parts:
                    chunks.extend(p.chunks if isinstance(p, pa.ChunkedArray) else [p])
                merged[name] = pa.chunked_array(chunks)
            else:
                merged[name] = np.concatenate(parts) if len(parts) > 1 else parts[0]
        out = {
            k: v.slice(0, n) if hasattr(v, "slice") else v[:n]
            for k, v in merged.items()
        }
        rest = {
            k: v.slice(n) if hasattr(v, "slice") else v[n:] for k, v in merged.items()
        }
        buf = [rest] if rows - n > 0 else []
        rows = rows - n
        return out

    for b in batches:
        if not b:
            continue
        n = len(next(iter(b.values())))
        if n == 0:
            continue
        buf.append(b)
        rows += n
        while rows >= block_rows:
            yield emit(block_rows)
    if rows:
        yield emit(rows)


@dataclass
class PhysicalHashAggregate(PhysicalPlan):
    """
    Hash-based aggregation.

    Uses hash table for grouping - good for high cardinality.
    Uses kernel dispatch for efficient aggregation on Arrow or NumPy arrays.

    Arrow GroupBy Optimization
    --------------------------
    When input data is Arrow-backed (e.g., from Parquet scan), this operator
    uses PyArrow's native group_by() function which provides:

    - Zero-copy aggregation on Arrow tables
    - Multi-threaded execution for most aggregations
    - Efficient memory usage through Arrow's columnar format
    - Hardware-optimized SIMD operations in Arrow's C++ backend

    The Arrow path is automatically selected when:
    1. Input arrays are PyArrow arrays (from Parquet scan or Arrow-backed DataFrame)
    2. All aggregation functions are supported by PyArrow

    Supported Arrow aggregations: sum, mean, min, max, count, first, last,
    std, var, any, all, count_distinct/nunique, prod
    """

    input: PhysicalPlan
    group_by: tuple[Expr, ...]
    agg_exprs: tuple[Expr, ...]
    schema: Schema
    # Group keys determined by another key (a source primary key and what
    # joins carry along with it, found by the planner): grouping uses the
    # other keys and these are gathered at each group's first row, once the
    # ``fd_guards`` (source frame, column) pairs check out as unique.
    dependent_keys: tuple[str, ...] = ()
    # Keep the group keys as columns even when the index is preserved:
    # something above reads them (pandas/lazy/index_keys.py)
    keys_as_columns: bool = False
    fd_guards: tuple[Any, ...] = ()
    # The join chain below leaves the dependent keys ungathered (see
    # PhysicalJoinChain.deferred); they arrive via the context.
    deferred_keys: bool = False
    # (group key, chain column) pairs the join chain below may hand over as
    # int codes (PhysicalJoinChain.coded); a key whose dictionary is in the
    # context after the input ran is decoded in the result.
    coded_keys: tuple[tuple[str, str], ...] = ()
    # A filter on the aggregates' outputs that sat right above (moved here
    # by the planner): the result holds the groups that pass it. A path
    # that can skip the other groups as it goes does so
    # (``_sorted_key_having``); every other path filters its result.
    having: Expr | None = None
    # With ``having``: nothing above reads the aggregates' outputs (set by
    # the planner, which then lists only the keys in ``schema``), so the
    # result has the group keys only.
    keys_only: bool = False
    # The groups the top-k or limit right above keeps (set by the planner):
    # the coded path returns only those, in that order, and need not number
    # the groups by first appearance. The top-k or limit still runs above.
    top_groups: TopGroups | None = None
    # The rows count as in the order of these columns (name, descending), ties
    # in their own order: the sort that sat right below, of a table too large
    # to hold (set by the pipeline engine: physical/groupby/over_sort.py)
    sorted_by: tuple[tuple[str, bool], ...] = ()
    # Nothing downstream sees the order of the groups (set by the decision
    # layer, engine/decisions.py): a streamed group-by need not keep each
    # group's first row to put them in first-appearance order.
    order_free: bool = False
    # Set when a streamed run made use of ``order_free`` and the groups came
    # out in another order: the sorts above then check for ties
    # (``PhysicalSort.tie_sources``). One flag for the node and the
    # copies made of it to run.
    order_dropped: OrderDropped = dataclasses.field(
        default_factory=OrderDropped, compare=False
    )

    def _relevant_columns(
        self, group_cols: list[str], agg_specs: list[AggSpec]
    ) -> list[str]:
        return list(dict.fromkeys(list(group_cols) + [c for _, c, _ in agg_specs]))

    def _schema_storage(self, group_cols: list[str], agg_specs: list[AggSpec]) -> str:
        """Storage of the relevant columns, from the input schema."""
        schema = self.input.output_schema
        if schema is None:
            return "mixed"
        names = [
            c for c in self._relevant_columns(group_cols, agg_specs) if c in schema
        ]
        return relevant_storage({schema[c].storage_backend for c in names})

    def execute(self, context: ExecutionContext) -> ArrayDict:
        result = self._execute(context)
        if self.having is not None:
            result = self._apply_having(result, context)
        dictionaries = self._taken_dictionaries(context)
        return decode_group_keys(result, dictionaries) if dictionaries else result

    def execute_batches(self, context: ExecutionContext) -> Iterator[ArrayDict]:
        """The groups of a streamed input as its parts are finished."""
        if not isinstance(self.input, StreamedBatches) or not (
            self.having is None or is_row_wise(self.having._ir)
        ):
            yield self.execute(context)
            return
        group_cols, agg_specs = self._keys_and_specs()
        dictionaries = None
        for piece in streamed_batches(self, group_cols, agg_specs, context):
            if dictionaries is None:
                # (there once the input ran)
                dictionaries = self._taken_dictionaries(context)
            if self.having is not None:
                piece = self._apply_having(piece, context)
            yield decode_group_keys(piece, dictionaries) if dictionaries else piece

    def _taken_dictionaries(self, context: ExecutionContext) -> ArrayDict:
        """The dictionaries of the keys that came as codes."""
        return {
            key: context.key_dictionaries.pop(src)
            for key, src in self.coded_keys
            if src in context.key_dictionaries
        }

    def _apply_having(self, result: ArrayDict, context: ExecutionContext) -> ArrayDict:
        """Keep the groups that pass ``having`` (unless the path that made
        ``result`` already did) and drop the aggregates' outputs when only
        the keys are read."""
        if not isinstance(result, _GroupsFiltered):
            # the filter that sat above, run as it would have been
            from pandas.lazy.physical.fused import (
                FusedOperation,
                PhysicalFusedPipeline,
            )

            assert self.having is not None
            result = PhysicalFusedPipeline(
                input=PrecomputedInput(result, schema=self.schema),
                operations=(FusedOperation("filter", predicate=self.having),),
                schema=self.schema,
            ).execute(context)
        if self.keys_only:
            outputs = {extract_output_name(e) for e in self.agg_exprs}
            result = {k: v for k, v in result.items() if k not in outputs}
        return result

    def _having_test(self, agg_specs: list[AggSpec]) -> tuple[int, int] | None:
        """``(op, bound)`` when ``having`` compares the one ``n_unique``
        aggregate with an integer (the shape ``_sorted_key_having`` runs)."""
        if self.having is None or len(agg_specs) != 1 or len(self.agg_exprs) != 1:
            return None
        out_name, _, func = agg_specs[0]
        ir = self.having._ir
        if not (
            func in _CODED_DISTINCT_AGGS
            and isinstance(ir, Call)
            and ir.function in _HAVING_OPS
            and not ir.kwargs
            and len(ir.args) == 2
            and isinstance(ir.args[0], FieldRef)
            and ir.args[0].name == out_name
            and isinstance(ir.args[1], Literal)
            and type(ir.args[1].value) is int
            and abs(ir.args[1].value) < 2**62
        ):
            return None
        return _HAVING_OPS[ir.function], ir.args[1].value

    def _try_sorted_having(
        self,
        arrays: LateColumns | SelectedArrays | ArrayDict,
        group_cols: list[str],
        agg_specs: list[AggSpec],
        rows: np.ndarray | None,
        context: ExecutionContext,
    ) -> ArrayDict | None:
        """The result through ``_sorted_key_having``, or None."""
        test = self._having_test(agg_specs)
        if test is None or len(group_cols) != 1:
            return None
        out_name, in_col, _ = agg_specs[0]
        got = _sorted_key_having(
            arrays.get(group_cols[0]),
            arrays.get(in_col),
            rows,
            test[0],
            test[1],
            with_counts=not self.keys_only,
        )
        if got is None:
            return None
        keys, counts = got
        result: ArrayDict = {group_cols[0]: keys}
        if counts is not None:
            result[out_name] = counts
        return _GroupsFiltered(self._place_group_keys(result, group_cols, context))

    def _keys_and_specs(self) -> tuple[list[str], list[AggSpec]]:
        """The group columns, and ``(output, input column, aggregate)`` of
        each aggregate."""
        group_cols = [extract_output_name(e) for e in self.group_by]
        agg_specs: list[AggSpec] = []
        for expr in self.agg_exprs:
            output_name = extract_output_name(expr)
            ir = expr._ir
            if isinstance(ir, Alias):
                ir = ir.arg
            if isinstance(ir, Call) and ir.is_aggregate:
                if ir.args and isinstance(ir.args[0], FieldRef):
                    col_name = ir.args[0].name
                    agg_func = ir.function
                    agg_specs.append((output_name, col_name, agg_func))
        return group_cols, agg_specs

    def _execute(self, context: ExecutionContext) -> ArrayDict:
        group_cols, agg_specs = self._keys_and_specs()

        if isinstance(self.input, StreamedBatches):
            # a file scan's batches as they are read (groupby/stream.py)
            return execute_streamed(self, group_cols, agg_specs, context)
        if self.sorted_by:
            from pandas.lazy.physical.sort_limit import PhysicalSort

            schema = self.input.output_schema
            ordered = PhysicalSort(
                self.input,
                by=tuple(Expr(FieldRef(name)) for name, _ in self.sorted_by),
                descending=tuple(descending for _, descending in self.sorted_by),
                schema=schema,
            )
            return dataclasses.replace(
                self,
                input=PrecomputedInput(ordered.execute(context), schema=schema),
                sorted_by=(),
            )._execute(context)

        # Try streaming aggregation for memory-efficient processing of large inputs
        # (e.g., Concat nodes that scan multiple files).
        #
        # Streaming is only possible for "mergeable" aggregations where partial
        # results can be combined algebraically:
        # - sum: sum of partial sums
        # - count: sum of partial counts
        # - min/max: min/max of partial min/max
        # - mean: sum of sums / sum of counts
        # - first/last: first of firsts / last of lasts (requires ordering)
        #
        # Non-mergeable aggregations (nunique, std, var) require full materialization
        # because there's no algebraic way to merge partial results without
        # maintaining per-group state that can grow unbounded.
        #
        # Trade-off: Streaming uses less peak memory but has ~2x merge overhead.
        # For data that fits in RAM, non-streaming is faster.
        # For data exceeding RAM, streaming prevents OOM errors.
        # Streaming partials aggregate in Arrow, so they are only an option
        # when every relevant column is Arrow-stored.
        if (
            not self.deferred_keys
            and not self.coded_keys
            and self.input.supports_streaming
            and group_cols
            and self._can_stream_aggregation(agg_specs)
            and self._schema_storage(group_cols, agg_specs) == "arrow"
        ):
            return self._execute_streaming_aggregation(group_cols, agg_specs, context)

        input_arrays = self.input.execute(context)

        if isinstance(input_arrays, SelectedArrays):
            # a shared filter's columns in place plus its kept rows
            grouped = self._execute_selected(
                input_arrays, group_cols, agg_specs, context
            )
            if grouped is not None:
                return grouped
            input_arrays = input_arrays.materialize()
        deferred = {}
        if self.deferred_keys:
            deferred = {
                d: context.deferred_columns.pop(d)
                for d in self.dependent_keys
                if d in context.deferred_columns and d not in input_arrays
            }
        selection = None
        if SELECTION_COL in input_arrays:
            # a deferred filter (PhysicalFusedPipeline.defer_selection)
            selection = input_arrays[SELECTION_COL]
            # the filter kept every column in place; only these are read
            keep = set(self._relevant_columns(group_cols, agg_specs))
            input_arrays = {
                k: v
                for k, v in input_arrays.items()
                if k in keep or (is_index_col(k) and k != SELECTION_COL)
            }
            if not group_cols:
                counted = _selected_counts(input_arrays, agg_specs, selection)
                if counted is not None:
                    return counted
            if selection.all():
                # (a filter that gathered its rows already: every row is
                # kept, and gathering them again copied every column)
                selection = None
            elif not group_cols:
                input_arrays = _apply_selection(input_arrays, selection)
                selection = None

        if any(isinstance(dict.get(input_arrays, k), BlankedText) for k in group_cols):
            grouped = self._group_blanked(
                input_arrays, group_cols, agg_specs, selection, context
            )
            if grouped is not None:
                return grouped
            # built after all, for every row
            input_arrays = {
                k: v.gather() if isinstance(v, BlankedText) else v
                for k, v in dict.items(input_arrays)
            }

        # Storage decides: the relevant columns' own format picks the path.
        present = [
            c
            for c in self._relevant_columns(group_cols, agg_specs)
            if c in input_arrays
        ]
        backend = relevant_storage(
            {get_array_backend(input_arrays[c]) for c in present}
        )

        if not group_cols:
            # Global aggregation - no grouping keys
            return self._execute_global_aggregation(input_arrays, agg_specs)

        if self.dependent_keys and not context.preserve_index:
            reduced = self._execute_dependent_keys(
                input_arrays, group_cols, agg_specs, selection, deferred
            )
            if reduced is not None:
                return reduced
        if deferred:
            # regular path: gather the deferred keys for every row after all

            for d, (arr, idx) in deferred.items():
                input_arrays[d] = (
                    arr if idx is None else take_all_columns({d: arr}, idx)[d]
                )

        # Grouped aggregation - prefer Arrow table-based groupby for efficiency
        return self._execute_grouped_aggregation(
            input_arrays, group_cols, agg_specs, backend, context, selection
        )

    def _group_blanked(
        self,
        input_arrays: ArrayDict,
        group_cols: list[str],
        agg_specs: list[AggSpec],
        selection: np.ndarray | None,
        context: ExecutionContext,
    ) -> ArrayDict | None:
        """Group by keys some of which are ``BlankedText`` without building
        them: the coded group-by hashes the kept rows where they lie, and
        the keys are taken at each group's first row unbuilt (a top-k above
        builds the few groups it keeps). None when that does not apply."""
        if (
            selection is None
            or self.dependent_keys
            or self.deferred_keys
            or self.coded_keys
            or self._agg_arguments()
            or self._quantiles()
        ):
            return None
        coded = _coded_grouped_arrays(
            input_arrays, group_cols, agg_specs, selection=selection
        )
        if coded is None:
            return None
        values, reps = coded
        keys = take_all_columns(
            {
                k: dict.get(input_arrays, k)
                if isinstance(input_arrays, dict)
                else input_arrays[k]
                for k in group_cols
            },
            reps,
        )
        return self._place_group_keys(
            _keys_beside_values(keys, values), group_cols, context
        )

    def takes_selection(self) -> bool:
        """Whether a shared filter may hand this aggregate its kept rows
        (``SelectedArrays``) in place of gathered columns. Anything
        ``_execute_selected`` then declines is gathered here."""
        return bool(
            len(self.group_by) == 1 and not self.deferred_keys and not self.coded_keys
        )

    def _execute_selected(
        self,
        selected: SelectedArrays,
        group_cols: list[str],
        agg_specs: list[AggSpec],
        context: ExecutionContext,
    ) -> Any:
        """Group the rows a shared filter kept without gathering the
        columns first: one sorted int key (``_sorted_key_aggs``). None when
        that shape does not apply."""
        if (
            len(group_cols) != 1
            or self.deferred_keys
            or (self.dependent_keys and not context.preserve_index)
        ):
            return None
        relevant = self._relevant_columns(group_cols, agg_specs)
        if not all(isinstance(selected.get(c), np.ndarray) for c in relevant):
            return None
        rows = selected.rows
        kept = self._try_sorted_having(selected, group_cols, agg_specs, rows, context)
        if kept is not None:
            return kept
        fast = _sorted_key_aggs(selected, group_cols, agg_specs, rows=rows)
        if fast is None:
            return None
        return self._sorted_key_result(selected, group_cols, fast, context)

    def _execute_dependent_keys(
        self,
        input_arrays: ArrayDict,
        group_cols: list[str],
        agg_specs: list[AggSpec],
        selection: Any,
        deferred: dict[str, tuple[ArrayLike, np.ndarray]],
    ) -> LateColumns | ArrayDict | None:
        """Group by the determining keys only; gather the dependent keys at
        each group's first row. None (regular path) when a guard fails or
        the coded path does not apply. ``deferred`` keys come as (base
        array, row indices) from the join chain and are gathered at the
        first rows only."""
        if not all(_source_key_unique(df, c) for df, c in self.fd_guards):
            return None
        deps = set(self.dependent_keys)
        reduced = [c for c in group_cols if c not in deps]
        if not reduced or any(
            c not in input_arrays and c not in deferred for c in group_cols
        ):
            return None
        coded = _coded_grouped_arrays(
            input_arrays,
            reduced,
            agg_specs,
            selection,
            self._quantiles(),
            arguments=self._agg_arguments(),
        )
        if coded is None:
            return None
        values, reps = coded

        keys = take_all_columns(
            {k: input_arrays[k] for k in group_cols if k not in deferred}, reps
        )
        # one parallel gather per chain base (columns sharing an index)
        by_base: dict[int, tuple[Any, ...]] = {}
        for d, (arr, idx) in deferred.items():
            entry = by_base.setdefault(id(idx), (idx, {}))
            entry[1][d] = arr

        put_off = set()
        for idx, cols in by_base.values():
            rows = reps if idx is None else idx[reps]
            if len(rows) >= late_columns._LATE_MIN_ROWS:
                # a string key with no missing value needs no check below:
                # its gather waits for a reader (q10 keeps 20 of 38K groups)
                for d in [d for d, a in cols.items() if late_source(a)]:
                    if cols[d].null_count == 0:
                        keys[d] = LateColumn(cols.pop(d), rows)
                        put_off.add(d)
            if cols:
                keys.update(take_all_columns(cols, rows))
        # eager drops a group whose key tuple has a missing value; a
        # dependent key is constant per group, so its first row decides
        import pandas as pd

        keep = None
        for c in self.dependent_keys:
            if c in put_off:
                continue
            arr = keys[c]
            miss = None
            if isinstance(arr, (pa.Array, pa.ChunkedArray)):
                if pa.types.is_floating(arr.type):
                    return None  # Arrow NaN is a value, unlike pandas'
                if arr.null_count:
                    miss = selection_to_numpy(pc.is_null(arr))
            else:
                m = np.asarray(pd.isna(arr))
                if m.any():
                    miss = m
            if miss is not None:
                keep = ~miss if keep is None else keep & ~miss
        out = with_late({**keys, **values})
        if keep is not None:
            idx = np.flatnonzero(keep)
            out = take_all_columns(out, idx)
        raw = dict.__getitem__  # late keys stay late
        return with_late(
            {
                **{k: raw(out, k) for k in group_cols},
                **{k: raw(out, k) for k in values},
            }
        )

    def _execute_global_aggregation(
        self,
        input_arrays: ArrayDict,
        agg_specs: list[AggSpec],
    ) -> ArrayDict:
        """Execute aggregation without grouping (global aggregates)."""

        result: ArrayDict = {}
        arguments = self._agg_arguments()
        quantiles = self._quantiles()
        together = _quantiles_together(input_arrays, agg_specs, quantiles)

        def one(spec: AggSpec) -> ArrayLike:
            output_name, col_name, agg_func = spec
            if output_name in together:
                return np.array([together[output_name]])
            arr = input_arrays[col_name]
            given: dict[str, Any] = dict(arguments.get(output_name, {}))
            if output_name in quantiles:
                q, interpolation = quantiles[output_name]
                given = {**given, "q": q, "interpolation": interpolation}
            # Backend must follow the column's actual array, not a single
            # frame-wide choice: a mixed frame (NumPy numerics + Arrow strings)
            # would otherwise route a NumPy column to an Arrow kernel (whose
            # NaN-skip helper expects ``arr.type``).
            arr_backend = get_array_backend(arr)

            if (
                agg_func in _CODED_DISTINCT_AGGS
                and isinstance(arr, (pa.Array, pa.ChunkedArray))
                and _is_text(arr)
                and len(arr) >= _TEXT_DISTINCT_MIN_ROWS
            ):
                # the group-by's text key codes (parallel hashing) count the
                # distinct values; Arrow's count_distinct of a nearly unique
                # column is slow (300K dates as text: 73 ms, these 12)
                few = few_text_distinct_count(arr)
                if few is not None:
                    return self._one_arrow_row(output_name, few)
                counted = hashed_text_distinct_count(arr)
                if counted is not None:
                    return self._one_arrow_row(output_name, counted)
                coded = _first_appearance_key_codes(arr, False)
                if coded is not None:
                    return self._one_arrow_row(output_name, coded[1])
            kernel_name = agg_func  # e.g., "sum", "mean", "min", "max"
            if arr_backend == "numpy" and not given:
                sliced = sliced_reduce(kernel_name, arr)
                if sliced is not None:
                    return np.array([sliced])
            try:
                value = dispatch_kernel(kernel_name, arr_backend, arr, **given)
                # Scalar results - wrap in single-element array
                if isinstance(value, (pa.Scalar,)):
                    value = value.as_py()
                if arr_backend == "arrow":
                    return self._one_arrow_row(output_name, value)
                return np.array([value])
            except NotImplementedError:
                # No kernel for this storage: eager pandas reduces the column.
                import pandas as pd

                record_fallback(agg_func, f"no {arr_backend} kernel")
                ser = pd.Series(array_to_pandas(arr), copy=False)
                value = ser.agg(_PANDAS_AGG_NAMES.get(agg_func, agg_func), **given)
                return extract_array(pd.Series([value]))

        n_rows = len(next(iter(input_arrays.values()), ()))
        if (
            len(agg_specs) > 1
            and n_rows >= gates.GLOBAL_AGGREGATES_PARALLEL_ROWS
            and thread_count() > 1
            and not on_engine_thread()
        ):
            # the columns side by side (a frame's n_unique of 8 columns:
            # Arrow's count_distinct and pandas' unique each on one core)
            values = list(groupby_pool().map(one, agg_specs))
        else:
            values = [one(spec) for spec in agg_specs]
        for spec, value in zip(agg_specs, values, strict=True):
            result[spec[0]] = value
        return result

    def _one_arrow_row(self, output_name: str, value: object) -> pa.Array:
        """A whole-column aggregate of an Arrow column as one row, in the
        planned Arrow type where the plan has one (a missing result alone
        would be Arrow's untyped null)."""
        planned = self.schema.fields.get(output_name)
        if planned is not None and planned.arrow_type is not None:
            try:
                return pa.array([value], type=planned.arrow_type)
            except (TypeError, ValueError, OverflowError, pa.ArrowInvalid):
                pass
        return pa.array([value])

    def _execute_grouped_aggregation(
        self,
        input_arrays: ArrayDict,
        group_cols: list[str],
        agg_specs: list[AggSpec],
        backend: str,
        context: ExecutionContext,
        selection: np.ndarray | None = None,
    ) -> ArrayDict:
        """
        Execute grouped aggregation using kernel dispatch.

        ``selection`` is a deferred filter's row mask. The coded group-by
        drops unselected rows itself; every other path gathers the selected
        rows first.

        When data is Arrow-backed, uses PyArrow's native Table.group_by()
        for both single-key and multi-key groupby. This provides:
        - Zero-copy aggregation (no conversion overhead)
        - Multi-threaded execution
        - Efficient SIMD operations from Arrow's C++ backend

        When preserve_index is enabled in context, group keys are stored
        as index columns (using __index__ naming convention) rather than
        as regular data columns, mimicking pandas groupby behavior.
        """

        quantiles = self._quantiles()
        arguments = self._agg_arguments()
        if quantiles or arguments:
            # quantiles and a std's ddof on the group codes, with pandas'
            # own kernels
            coded = _coded_grouped_arrays(
                input_arrays,
                group_cols,
                agg_specs,
                selection,
                quantiles,
                arguments=arguments,
            )
            if coded is not None:
                return self._coded_result(input_arrays, group_cols, coded, context)
            # keys or columns the codes do not take: pandas groups, with
            # the arguments
            if selection is not None:
                input_arrays = _apply_selection(input_arrays, selection)
            return self._execute_pandas_groupby(
                input_arrays, group_cols, agg_specs, context
            )
        if selection is not None:
            done = self._grouped_selected(
                input_arrays, group_cols, agg_specs, backend, context, selection
            )
            if done is not None:
                return done
            input_arrays = _apply_selection(input_arrays, selection)
        if backend == "arrow":
            return self._grouped_arrow(input_arrays, group_cols, agg_specs, context)
        if backend == "numpy":
            # one sorted int key: fused, parallel per key range
            kept = self._try_sorted_having(
                input_arrays, group_cols, agg_specs, None, context
            )
            if kept is not None:
                return kept
            fast = _sorted_key_aggs(input_arrays, group_cols, agg_specs)
            if fast is not None:
                return self._sorted_key_result(input_arrays, group_cols, fast, context)
            # Dense single-int-key sum/count/mean over high-card groups:
            # np.bincount on the NumPy columns, NumPy out (lazy_dev/docs/Q18_DECOMP.md).
            da = _direct_address_grouped_arrays(input_arrays, group_cols, agg_specs)
            if da is not None:
                return self._place_group_keys(da, group_cols, context)
        coded = _coded_grouped_arrays(
            input_arrays, group_cols, agg_specs, top=self.top_groups
        )
        if coded is not None:
            return self._coded_result(input_arrays, group_cols, coded, context)
        # NumPy or mixed storage: pandas' Cython groupby over a zero-copy
        # frame of the relevant columns (each stays in its own format).
        return self._execute_pandas_groupby(
            input_arrays, group_cols, agg_specs, context
        )

    def _grouped_selected(
        self,
        input_arrays: ArrayDict,
        group_cols: list[str],
        agg_specs: list[AggSpec],
        backend: str,
        context: ExecutionContext,
        selection: np.ndarray,
    ) -> ArrayDict | None:
        """The paths that read a deferred filter's mask themselves; None
        when none applies (the kept rows are then gathered)."""
        if backend != "arrow":
            fast = _sorted_key_aggs_selected(
                input_arrays, group_cols, agg_specs, selection
            )
            if fast is not None:
                return self._sorted_key_result(input_arrays, group_cols, fast, context)
        if backend == "numpy":
            da = _direct_address_grouped_arrays(
                input_arrays, group_cols, agg_specs, selection=selection
            )
            if da is not None:
                return self._place_group_keys(da, group_cols, context)
        if backend == "arrow" and not _coded_beats_acero(
            input_arrays, group_cols, agg_specs
        ):
            return None
        coded = _coded_grouped_arrays(
            input_arrays,
            group_cols,
            agg_specs,
            selection=selection,
            top=self.top_groups,
        )
        if coded is None:
            return None
        return self._coded_result(input_arrays, group_cols, coded, context)

    def _grouped_arrow(
        self,
        input_arrays: ArrayDict,
        group_cols: list[str],
        agg_specs: list[AggSpec],
        context: ExecutionContext,
    ) -> ArrayDict:
        """Grouped aggregation of Arrow columns: on group codes when that
        beats acero, else acero (Table.group_by), else pandas."""
        if _coded_beats_acero(input_arrays, group_cols, agg_specs):
            coded = _coded_grouped_arrays(
                input_arrays, group_cols, agg_specs, top=self.top_groups
            )
            if coded is not None:
                return self._coded_result(input_arrays, group_cols, coded, context)
        if self._can_use_arrow_groupby(agg_specs):
            # count-distinct: acero's hash_count_distinct is slow; the
            # hybrid path factorizes in Arrow and counts by codes.
            try:
                if any(spec[2] in _CODED_DISTINCT_AGGS for spec in agg_specs):
                    return self._execute_hybrid_groupby(
                        input_arrays, group_cols, agg_specs, context
                    )
                return self._execute_arrow_table_groupby(
                    input_arrays, group_cols, agg_specs, context
                )
            except pa.ArrowNotImplementedError:
                # no acero kernel for this column type (the sum of a
                # duration, any() of an integer): pandas groups it
                pass
        # An aggregation acero lacks (e.g. median): on the group codes,
        # else pandas groups the Arrow columns itself.
        coded = _coded_grouped_arrays(
            input_arrays, group_cols, agg_specs, top=self.top_groups
        )
        if coded is not None:
            return self._coded_result(input_arrays, group_cols, coded, context)
        return self._execute_pandas_groupby(
            input_arrays, group_cols, agg_specs, context
        )

    def _sorted_key_result(
        self,
        input_arrays: ArrayDict,
        group_cols: list[str],
        fast: tuple[ArrayDict, np.ndarray],
        context: ExecutionContext,
    ) -> ArrayDict:
        """A sorted-key group-by's values beside its key at ``reps``."""
        values, reps = fast
        keys = {group_cols[0]: parallel_index(input_arrays[group_cols[0]], reps)}
        return self._place_group_keys({**keys, **values}, group_cols, context)

    def _coded_result(
        self,
        input_arrays: ArrayDict,
        group_cols: list[str],
        coded: tuple[ArrayDict, np.ndarray],
        context: ExecutionContext,
    ) -> ArrayDict:
        """A coded group-by's values beside the group keys at ``reps``."""
        values, reps = coded
        # (a late key stays late: only the groups' rows are taken)
        keys = take_all_columns(
            {k: dict.get(input_arrays, k) for k in group_cols}, reps
        )
        return self._place_group_keys(
            _keys_beside_values(keys, values), group_cols, context
        )

    def _keys_to_index(self, context: ExecutionContext) -> bool:
        """Whether the group keys become the index: when the index is
        preserved, unless something above reads them as columns
        (``keys_as_columns``, see pandas/lazy/index_keys.py)."""
        return context.preserve_index and not self.keys_as_columns

    def _place_group_keys(
        self, result: ArrayDict, group_cols: list[str], context: ExecutionContext
    ) -> ArrayDict:
        """Move group-key columns to index slots when preserve_index is on."""
        if not self._keys_to_index(context):
            return result
        is_multi = len(group_cols) > 1
        out: ArrayDict = {}
        for i, col in enumerate(group_cols):
            out[index_col_name(i) if is_multi else INDEX_COL_NAME] = result[col]
        context.index_names = list(group_cols)
        context.index_is_multi = is_multi
        for name, arr in result.items():
            if name not in group_cols:
                out[name] = arr
        return out

    def _agg_arguments(self) -> dict[str, dict[str, int]]:
        """Per output, the arguments of its aggregate that differ from the
        defaults the kernels compute with (``ddof`` other than 1)."""
        found: dict[str, dict[str, int]] = {}
        for expr in self.agg_exprs:
            ir = expr._ir
            if isinstance(ir, Alias):
                ir = ir.arg
            if not (isinstance(ir, Call) and ir.is_aggregate):
                continue
            ddof = ir.kwargs.get("ddof", 1) if ir.kwargs else 1
            if ir.function in ("std", "var") and ddof != 1:
                found[extract_output_name(expr)] = {"ddof": ddof}
        return found

    def _quantiles(self) -> dict[str, tuple[float, QuantileInterpolation]]:
        """Per quantile output, its ``(q, interpolation)``."""
        found = {}
        for expr in self.agg_exprs:
            ir = expr._ir
            if isinstance(ir, Alias):
                ir = ir.arg
            if isinstance(ir, Call) and ir.function == "quantile":
                found[extract_output_name(expr)] = quantile_arguments(ir)
        return found

    def _execute_pandas_groupby(
        self,
        input_arrays: ArrayDict,
        group_cols: list[str],
        agg_specs: list[AggSpec],
        context: ExecutionContext,
    ) -> ArrayDict:
        """
        Grouped aggregation through pandas' groupby (eager semantics).

        The relevant columns are wrapped zero-copy: NumPy columns aggregate in
        pandas' Cython kernels, Arrow keys factorize in Arrow, Arrow values
        aggregate through ``ArrowExtensionArray``'s own groupby. Group order is
        first appearance and null keys are dropped, as ``df.groupby(keys,
        sort=False)`` does.
        """
        import pandas as pd

        needed = self._relevant_columns(group_cols, agg_specs)
        storage = relevant_storage(
            {
                "arrow"
                if isinstance(input_arrays[c], (pa.Array, pa.ChunkedArray))
                else "numpy"
                for c in needed
            }
        )
        aggs = ",".join(sorted({f for _, _, f in agg_specs}))
        if needed and len(input_arrays[needed[0]]):
            # (no rows: pandas only shapes the empty result in the planned
            # types, so a partition or filter that leaves nothing does not
            # count as a fallback, and strict mode does not depend on it)
            record_fallback(
                "groupby",
                f"no {storage} group-by kernel for {aggs}",
                "coercion" if storage == "mixed" else "coverage",
            )
        fields = self.input.output_schema.fields
        df = pd.DataFrame(
            {c: array_to_pandas(input_arrays[c], fields.get(c)) for c in needed},
            copy=False,
        )
        named: NamedAggregates = {}
        quantiles: Quantiles = {}
        for output_name, col_name, agg_func in agg_specs:
            if agg_func == "quantile":
                quantiles[output_name] = (
                    col_name,
                    *self._quantiles()[output_name],
                )
                continue
            func = _PANDAS_AGG_NAMES.get(agg_func)
            if func is None:
                raise NotImplementedError(
                    f"groupby aggregation not supported: {agg_func}"
                )
            arguments = self._agg_arguments().get(output_name)
            if arguments:
                named[output_name] = (col_name, _with_arguments(func, arguments))
            else:
                named[output_name] = (col_name, func)
        planned = {
            name: field.to_pandas_dtype() for name, field in self.schema.fields.items()
        }
        grouped = grouped_in_pandas(df, group_cols, named, quantiles, planned)

        result: ArrayDict = {}
        index = grouped.index
        for i, col in enumerate(group_cols):
            level = index._get_level_values(i) if len(group_cols) > 1 else index
            result[col] = extract_array(level)
        for output_name, _, _ in agg_specs:
            values = extract_array(grouped[output_name])
            # (a streamed group-by's helper columns are not in the schema)
            planned_field = self.schema.fields.get(output_name)
            wanted = None if planned_field is None else planned_field.arrow_type
            if (
                wanted is not None
                and isinstance(values, (pa.Array, pa.ChunkedArray))
                and pa.types.is_null(values.type)
            ):
                values = values.cast(wanted)  # every group is missing
            result[output_name] = values
        return self._place_group_keys(result, group_cols, context)

    def _can_use_arrow_groupby(self, agg_specs: list[AggSpec]) -> bool:
        """Check if all aggregations are supported by Arrow's group_by."""
        # PyArrow's hash aggregation supports these functions
        arrow_supported_aggs = {
            "sum",
            "mean",
            "min",
            "max",
            "count",
            "first",
            "last",
            "std",
            "var",
            "any",
            "all",
            "count_distinct",
            "nunique",
            "n_unique",
            "prod",
        }
        return all(agg_func in arrow_supported_aggs for _, _, agg_func in agg_specs)

    @staticmethod
    def _string_key_bytes(input_arrays: ArrayDict, group_cols: list[str]) -> int:
        """Total bytes of string-typed group-key columns, any container."""
        total = 0
        for c in group_cols:
            arr = input_arrays.get(c)
            if isinstance(arr, (pa.Array, pa.ChunkedArray)):
                if (
                    pa.types.is_string(arr.type)
                    or pa.types.is_binary(arr.type)
                    or pa.types.is_large_string(arr.type)
                ):
                    total += arr.nbytes
            else:
                dt = str(getattr(arr, "dtype", "")).lower()
                if "string" in dt or "object" in dt or "binary" in dt:
                    total += int(getattr(arr, "nbytes", 0))
        return total

    def _grouped_arrow_table(
        self, table: pa.Table, group_cols: list[str], agg_specs: list[AggSpec]
    ) -> pa.Table:
        """Run the Arrow group_by, parallel-partitioned when it pays off.

        Returns the result ``pa.Table`` (group keys + aggregate columns), with
        identical schema to the single ``group_by`` kernel either way. Falls
        back to the single kernel on small inputs, non-packable keys, count-
        distinct (Arrow's is slow; handled by the hybrid path), or any error.
        """

        def single() -> pa.Table:
            return dispatch_kernel("group_by", "arrow", table, group_cols, agg_specs)

        n_rows = table.num_rows
        _nuniq = {"nunique", "n_unique", "count_distinct"}
        if (
            not _PARALLEL_GROUPBY
            or n_rows < gates.PARALLEL_GROUPBY_MIN_ROWS
            or any(f in _nuniq for _, _, f in agg_specs)
        ):
            return single()

        # String-keyed groups: the int partition path below can't pack string
        # keys, so they would fall to the single-threaded kernel. Route them to
        # the parallel factorize kernel instead (no-op/fall-through for all-
        # numeric keys, which _partition_key_arrays handles).
        if _STRING_HASH_GROUPBY:
            res = _string_hash_grouped_table(table, group_cols, agg_specs)
            if res is not None:
                return res

        key_arrays = _partition_key_arrays(table, group_cols)
        if key_arrays is None:
            return single()

        # Cardinality gate FIRST, on a cheap strided sample — before building the
        # full combined key. Parallel partitioning only pays with many groups;
        # for few groups Arrow's single group_by is already fast and the full
        # comb + partition would be pure overhead (the q1 low-card case).
        n = len(key_arrays[0])
        if n == 0:
            return single()
        step = max(1, n // 8192)
        samp = _combine_partition_keys([a[::step] for a in key_arrays])
        if distinct_count(samp) / len(samp) < gates.PARALLEL_GROUPBY_MIN_RATIO:
            return single()

        try:
            from pandas._libs.lazy_groupby import partition_by_key

            comb = _combine_partition_keys(key_arrays)

            # Narrow to just the columns group_by touches before the per-bucket
            # take — otherwise wide (post-join) inputs pay to copy every payload
            # column into each of the T buckets (the q17/q18 regression).
            needed = list(dict.fromkeys(group_cols + [c for _, c, _ in agg_specs]))
            if len(needed) < table.num_columns:
                table = table.select(needed)

            t_buckets = gates.PARALLEL_GROUPBY_BUCKETS
            perm, off = partition_by_key(np.ascontiguousarray(comb), t_buckets)
            perm_pa = pa.array(perm)

            def _bucket(i: int) -> pa.Table | None:
                lo = int(off[i])
                hi = int(off[i + 1])
                if hi == lo:
                    return None
                sub = table.take(perm_pa[lo:hi])
                return dispatch_kernel("group_by", "arrow", sub, group_cols, agg_specs)

            parts = [
                p
                for p in groupby_pool().map(_bucket, range(t_buckets))
                if p is not None and p.num_rows
            ]
            if not parts:
                return single()
            # Groups are disjoint across buckets, so a plain concat is the full
            # result — no re-aggregation/merge needed.
            return pa.concat_tables(parts)
        except (pa.ArrowInvalid, pa.ArrowNotImplementedError):
            # a kernel Arrow lacks for a bucket's types: the one-table call
            # reports it (or handles what the bucketed form could not)
            return single()

    def _execute_arrow_table_groupby(
        self,
        input_arrays: ArrayDict,
        group_cols: list[str],
        agg_specs: list[AggSpec],
        context: ExecutionContext,
    ) -> ArrayDict:
        """
        Execute groupby using Arrow's native table group_by.

        Every arrow-groupby route MUST pass through here: acero's
        hash_aggregate row table ABORTS the process (uncatchable C++
        std::length_error) when group-key string payload nears int32
        limits (q10 at SF-300: ~20M rows x 7 customer key columns incl.
        comments). Such inputs fall back to the pandas groupby path.

        This is the preferred path for Arrow data because:
        1. Zero-copy table construction from existing Arrow arrays
        2. Multi-threaded aggregation (except first/last)
        3. Vectorized SIMD operations in Arrow's C++ backend
        4. Memory-efficient columnar processing
        """

        # Build Arrow table from arrays (excluding index columns)
        if self._string_key_bytes(input_arrays, group_cols) >= 1_500_000_000:
            return self._execute_pandas_groupby(
                input_arrays, group_cols, agg_specs, context
            )

        # Only the relevant (all Arrow-stored) columns enter the table.
        columns = {
            c: input_arrays[c] for c in self._relevant_columns(group_cols, agg_specs)
        }
        agg_specs = _one_zero_distinct(columns, group_cols, agg_specs)
        # Each group's first input position: Arrow's threaded hash aggregate
        # and the partitioned parallel paths do not keep eager's
        # first-appearance group order, so it is restored from this.
        n = len(next(iter(columns.values()))) if columns else 0
        first_row = _first_row_name(columns, group_cols, agg_specs)
        columns[first_row] = pa.array(np.arange(n, dtype=np.int64))
        table = pa.table(columns)

        # Execute groupby using Arrow's native group_by (single-threaded), or the
        # parallel partitioned path on large high-cardinality inputs.
        result_table = self._grouped_arrow_table(
            table, group_cols, [*agg_specs, (first_row, first_row, "min")]
        )
        order = pc.sort_indices(result_table.column(first_row))
        result_table = result_table.take(order).drop_columns([first_row])

        # Convert result table back to ArrayDict
        # Combine chunks for consistency (Table.column returns ChunkedArray)
        result: ArrayDict = {}

        if self._keys_to_index(context):
            # Store group keys as index columns for index reconstruction
            is_multi = len(group_cols) > 1
            for i, col in enumerate(group_cols):
                chunked = result_table.column(col)
                # Use INDEX_COL_NAME for single key, index_col_name(i) for multi-key
                idx_col = index_col_name(i) if is_multi else INDEX_COL_NAME
                if isinstance(chunked, pa.ChunkedArray):
                    result[idx_col] = chunked.combine_chunks()
                else:
                    result[idx_col] = chunked
            context.index_names = list(group_cols)
            context.index_is_multi = is_multi

            # Add aggregation result columns (skip group cols)
            for col_name in result_table.column_names:
                if col_name not in group_cols:
                    chunked = result_table.column(col_name)
                    if isinstance(chunked, pa.ChunkedArray):
                        result[col_name] = chunked.combine_chunks()
                    else:
                        result[col_name] = chunked
        else:
            # Default: store group keys as regular data columns
            for col_name in result_table.column_names:
                chunked = result_table.column(col_name)
                if isinstance(chunked, pa.ChunkedArray):
                    result[col_name] = chunked.combine_chunks()
                else:
                    result[col_name] = chunked

        # acero's hash_sum returns null for a group whose values are all null;
        # pandas sum (min_count=0) returns 0 there. Fill so the two agree.
        # Infinities of both signs add up to NaN, which is missing there.
        for out_name, in_col, func in agg_specs:
            if func == "sum" and out_name in result:
                result[out_name] = _arrow_sum_in_eager_type(
                    pc.fill_null(result[out_name], 0), table.schema.field(in_col).type
                )
            if out_name in result:
                result[out_name] = mask_nan_to_null(result[out_name])

        return result

    def _execute_hybrid_groupby(
        self,
        input_arrays: ArrayDict,
        group_cols: list[str],
        agg_specs: list[AggSpec],
        context: ExecutionContext,
    ) -> ArrayDict:
        """All-Arrow group-by with count-distinct aggregations.

        acero's ``hash_count_distinct`` is slow, so the keys are factorized in
        Arrow into first-appearance group ids (selection data) and each
        distinct count comes from (group, value-code) pairs. The other
        aggregations run in acero keyed by the group id and are reordered by
        it. Null keys are dropped and groups come in first-appearance order,
        as eager ``groupby(keys, sort=False)``. Falls back to acero for keys
        or values the codes cannot represent (float, dictionary keys).
        """
        n = len(input_arrays[group_cols[0]])
        code_list, n_list = [], []
        for k in group_cols:
            res = _first_appearance_key_codes(input_arrays[k], len(group_cols) == 1)
            if res is None:
                break
            code_list.append(res[0])
            n_list.append(res[1])
        combined = (
            _combine_key_codes(code_list, n_list, n)
            if len(code_list) == len(group_cols) and n
            else None
        )
        distinct = [s for s in agg_specs if s[2] in _CODED_DISTINCT_AGGS]
        value_codes = {}
        if combined is not None:
            for _, col_name, _ in distinct:
                if col_name in value_codes:
                    continue
                arr = input_arrays[col_name]
                vc = (
                    _arrow_value_codes(arr)
                    if isinstance(arr, (pa.Array, pa.ChunkedArray))
                    else _dense_value_codes(arr)
                )
                if vc is None:
                    combined = None
                    break
                value_codes[col_name] = vc
        if combined is None or combined[1] == 0:
            return self._execute_arrow_table_groupby(
                input_arrays, group_cols, agg_specs, context
            )
        gid, n_groups = combined
        valid = gid >= 0
        all_valid = bool(valid.all())

        rows = np.arange(n, dtype=np.int64)
        reps = np.full(n_groups, n, dtype=np.int64)
        g_valid = gid if all_valid else gid[valid]
        r_valid = rows if all_valid else rows[valid]
        reps[g_valid[::-1]] = r_valid[::-1]  # first row of each group

        values: ArrayDict = {}
        for out_name, col_name, _ in distinct:
            vcodes, n_values = value_codes[col_name]
            counted = _grouped_nunique(gid, valid, vcodes, n_values, n_groups)
            if counted is None:
                return self._execute_arrow_table_groupby(
                    input_arrays, group_cols, agg_specs, context
                )
            values[out_name] = counted

        other = [s for s in agg_specs if s[2] not in _CODED_DISTINCT_AGGS]
        if other:
            gid_name = fresh_name(
                "__gid__", {name for out, col, _ in other for name in (out, col)}
            )
            cols = {gid_name: selection_to_arrow(gid)}
            for _, col_name, _ in other:
                cols[col_name] = input_arrays[col_name]
            table = pa.table(cols)
            if not all_valid:
                table = table.filter(selection_to_arrow(valid))
            grouped = dispatch_kernel("group_by", "arrow", table, [gid_name], other)
            grouped = grouped.take(pc.sort_indices(grouped.column(gid_name)))
            for out_name, _, _ in other:
                values[out_name] = grouped.column(out_name)

        keys = take_all_columns({k: input_arrays[k] for k in group_cols}, reps)
        result: ArrayDict = dict(keys)
        for out_name, _, _ in agg_specs:  # eager's column order
            result[out_name] = values[out_name]
        return self._place_group_keys(result, group_cols, context)

    # =========================================================================
    # Streaming Aggregation (v2) - Array-based, uses optimized kernels
    # =========================================================================

    def can_preaggregate(self) -> bool:
        """True when this aggregation can consume unconcatenated morsel
        batches (G4) through its streaming map/reduce path: grouped, every
        agg expr a simple mergeable Call(FieldRef). The map phase runs on
        the calling thread after the morsel workers finish."""
        group_cols = [extract_output_name(e) for e in self.group_by]
        if not group_cols or self.sorted_by:
            return False
        specs: list[AggSpec] = []
        for expr in self.agg_exprs:
            ir = expr._ir
            if isinstance(ir, Alias):
                ir = ir.arg
            if (
                isinstance(ir, Call)
                and ir.is_aggregate
                and ir.args
                and isinstance(ir.args[0], FieldRef)
            ):
                specs.append((extract_output_name(expr), ir.args[0].name, ir.function))
            else:
                return False  # non-simple agg: streaming would drop it
        return (
            self._can_stream_aggregation(specs)
            and self._schema_storage(group_cols, specs) == "arrow"
        )

    def _can_stream_aggregation(self, agg_specs: list[AggSpec]) -> bool:
        """
        Check if all aggregations can be computed in streaming mode.

        Streaming requires that partial results can be merged algebraically.
        Non-mergeable aggregations (nunique, std, var) require full data.

        Parameters
        ----------
        agg_specs : list[AggSpec]
            Aggregation specs: (output_name, input_col, agg_func)

        Returns
        -------
        bool
            True if all aggregations are streaming-compatible.
        """
        mergeable_aggs = set(_STREAMING_MERGE_FUNCS.keys()) | {"mean"}
        return all(agg_func in mergeable_aggs for _, _, agg_func in agg_specs)

    def _arrow_batch_table(
        self,
        batch: ArrayDict,
        group_cols: list[str],
        agg_specs: list[AggSpec],
        row_offset: int | None = None,
        first_row: str = "",
    ) -> pa.Table:
        """The relevant columns of a streamed batch as an Arrow table.

        Streaming is planned only for all-Arrow inputs (from the schema); a
        NumPy column here means the schema and the data disagree, so it is
        converted through the ledger, where tests flag it as a defect.

        A deferred filter (``SELECTION_COL``) is applied here, so every
        streamed batch (file scans, G4 morsel batches) contributes only
        its selected rows to the map phase.
        """
        columns = {
            c: to_arrow(batch[c]) for c in self._relevant_columns(group_cols, agg_specs)
        }
        if row_offset is not None:
            # input positions, so the merged result can restore eager's
            # first-appearance group order (Arrow's threaded hash
            # aggregate does not keep it across chunks or partials)
            n = len(next(iter(batch.values())))
            columns[first_row] = pa.array(
                np.arange(row_offset, row_offset + n, dtype=np.int64)
            )
        table = pa.table(columns)
        selection = batch.get(SELECTION_COL)
        if selection is not None:
            table = table.filter(pa.array(np.asarray(selection, dtype=bool)))
        return table

    def _execute_streaming_aggregation(
        self,
        group_cols: list[str],
        agg_specs: list[AggSpec],
        context: ExecutionContext,
    ) -> ArrayDict:
        """
        Execute aggregation in streaming mode using two-phase map-reduce.

        This method keeps data as Arrow arrays throughout and uses the same
        optimized Arrow group_by kernel for both phases:

        Phase 1 (Map): For each batch, compute partial aggregates per group
        Phase 2 (Reduce): Concatenate partials and re-aggregate with merge funcs

        This enables memory-efficient aggregation for streaming sources like
        ConcatNode (multi-file scans) without materializing all data at once.

        Parameters
        ----------
        group_cols : list[str]
            Column names to group by.
        agg_specs : list[AggSpec]
            Aggregation specs: (output_name, input_col, agg_func)
        context : ExecutionContext
            Execution context.

        Returns
        -------
        ArrayDict
            Aggregated result with group keys and aggregated values.
        """

        # Separate mean aggregations (need special handling)
        mean_aggs: list[tuple[str, str]] = []  # (output_name, input_col)
        direct_aggs: list[AggSpec] = []  # (output_name, input_col, agg)

        for output_name, col_name, agg_func in agg_specs:
            if agg_func == "mean":
                mean_aggs.append((output_name, col_name))
            else:
                direct_aggs.append((output_name, col_name, agg_func))

        # Build per-batch aggregation specs
        # For mean, we need to compute sum and count, then divide at the end
        batch_agg_specs: list[AggSpec] = list(direct_aggs)
        # helper columns of this operator, under names no input column,
        # key or output has: each mean's partial sum and count, and each
        # group's first input row
        taken = {
            *self._relevant_columns(group_cols, agg_specs),
            *group_cols,
            *(out for out, _, _ in agg_specs),
        }
        mean_parts: dict[str, tuple[str, str]] = {}
        for output_name, col_name in mean_aggs:
            sum_name, count_name = fresh_names(
                [f"__sum_{output_name}__", f"__count_{output_name}__"], taken
            )
            taken.update((sum_name, count_name))
            mean_parts[output_name] = (sum_name, count_name)
            batch_agg_specs.append((sum_name, col_name, "sum"))
            batch_agg_specs.append((count_name, col_name, "count"))
        first_row = fresh_name(_FIRST_ROW, taken)

        batch_agg_specs.append((first_row, first_row, "min"))

        # Phase 1: Per-batch aggregation
        partial_tables: list[pa.Table] = []
        rows_seen = 0

        for batch in _rebatch_fixed(self.input.execute_batches(context)):
            # Skip empty batches
            first_arr = next(iter(batch.values()))
            if len(first_arr) == 0:
                continue

            batch_table = self._arrow_batch_table(
                batch,
                group_cols,
                agg_specs,
                row_offset=rows_seen,
                first_row=first_row,
            )
            rows_seen += len(first_arr)

            # Aggregate this batch using Arrow's optimized group_by
            partial = dispatch_kernel(
                "group_by", "arrow", batch_table, group_cols, batch_agg_specs
            )

            # Reduction-quality bail (G4): with a high-cardinality group key
            # the partials barely shrink, so map/reduce re-aggregates nearly
            # the full input twice (measured: q3's ~3M-group key regressed
            # 1.07x). When the input is pre-batched in memory (the G4
            # adapter — materializing is an option there, unlike file
            # streams), a poor first reduction falls back to one-shot
            # aggregation over the concatenated input.
            if (
                not partial_tables
                and getattr(self.input, "batches", None) is not None
                and partial.num_rows * 2 > batch_table.num_rows
            ):
                arrays = self.input.execute(context)
                # the one-shot path takes a deferred filter's mask as an
                # explicit selection, never as a data column
                selection = arrays.pop(SELECTION_COL, None)
                present = [
                    c
                    for c in self._relevant_columns(group_cols, agg_specs)
                    if c in arrays
                ]
                return self._execute_grouped_aggregation(
                    arrays,
                    group_cols,
                    agg_specs,
                    relevant_storage({get_array_backend(arrays[c]) for c in present}),
                    context,
                    selection,
                )
            partial_tables.append(partial)

        return self._merge_streaming_partials(
            partial_tables,
            group_cols,
            agg_specs,
            mean_aggs,
            direct_aggs,
            context,
            mean_parts,
            first_row,
        )

    def _merge_streaming_partials(
        self,
        partial_tables: list[pa.Table],
        group_cols: list[str],
        agg_specs: list[AggSpec],
        mean_aggs: list[tuple[str, str]],
        direct_aggs: list[AggSpec],
        context: ExecutionContext,
        mean_parts: dict[str, tuple[str, str]],
        first_row: str,
    ) -> ArrayDict:
        """Phase 2 of streaming aggregation: merge partials and finish.
        ``mean_parts`` names each mean's partial sum and count columns and
        ``first_row`` the first-input-row column of the partials."""
        helpers = {first_row, *(n for pair in mean_parts.values() for n in pair)}
        # Handle empty result
        if not partial_tables:
            return self._make_empty_aggregate_result(group_cols, agg_specs, context)

        # Single batch - no merge needed
        if len(partial_tables) == 1:
            result_table = partial_tables[0]
        else:
            # Phase 2: Merge partial results
            # Concatenate all partial tables
            merged_table = pa.concat_tables(partial_tables)

            # Build merge aggregation specs
            merge_specs: list[AggSpec] = []
            for output_name, _, agg_func in direct_aggs:
                merge_func = _STREAMING_MERGE_FUNCS[agg_func]
                merge_specs.append((output_name, output_name, merge_func))
            for output_name, _ in mean_aggs:
                # Sum the partial sums, sum the partial counts
                sum_name, count_name = mean_parts[output_name]
                merge_specs.append((sum_name, sum_name, "sum"))
                merge_specs.append((count_name, count_name, "sum"))
            merge_specs.append((first_row, first_row, "min"))

            # Re-aggregate with merge functions
            result_table = dispatch_kernel(
                "group_by", "arrow", merged_table, group_cols, merge_specs
            )

        # first-appearance group order, as every other group-by path
        order = pc.sort_indices(result_table.column(first_row))
        result_table = result_table.take(order).drop_columns([first_row])

        # Post-process: compute mean from sum/count
        if mean_aggs:
            # We need to compute mean = sum / count and remove intermediate columns
            result_columns = {
                name: result_table.column(name)
                for name in result_table.column_names
                if name not in helpers
            }

            for output_name, _ in mean_aggs:
                sum_name, count_name = mean_parts[output_name]
                sum_col = result_table.column(sum_name)
                count_col = result_table.column(count_name)
                # Compute mean (handle chunked arrays)

                mean_arr = pc.divide(
                    pc.cast(sum_col, pa.float64()), pc.cast(count_col, pa.float64())
                )
                if isinstance(mean_arr, pa.ChunkedArray):
                    mean_arr = mean_arr.combine_chunks()
                result_columns[output_name] = mean_arr

            # Rebuild table with correct column order
            final_columns = []
            final_names = []
            for col in group_cols:
                final_columns.append(result_columns[col])
                final_names.append(col)
            for output_name, _, _ in agg_specs:
                final_columns.append(result_columns[output_name])
                final_names.append(output_name)
            result_table = pa.table(dict(zip(final_names, final_columns, strict=True)))

        # Convert result table to ArrayDict
        result: ArrayDict = {}

        if self._keys_to_index(context):
            is_multi = len(group_cols) > 1
            for i, col in enumerate(group_cols):
                idx_col = index_col_name(i) if is_multi else INDEX_COL_NAME
                chunked = result_table.column(col)
                if isinstance(chunked, pa.ChunkedArray):
                    result[idx_col] = chunked.combine_chunks()
                else:
                    result[idx_col] = chunked
            context.index_names = list(group_cols)
            context.index_is_multi = is_multi
        else:
            for col in group_cols:
                chunked = result_table.column(col)
                if isinstance(chunked, pa.ChunkedArray):
                    result[col] = chunked.combine_chunks()
                else:
                    result[col] = chunked

        for output_name, _, _ in agg_specs:
            chunked = result_table.column(output_name)
            if isinstance(chunked, pa.ChunkedArray):
                result[output_name] = chunked.combine_chunks()
            else:
                result[output_name] = chunked

        return result

    def _make_empty_aggregate_result(
        self,
        group_cols: list[str],
        agg_specs: list[AggSpec],
        context: ExecutionContext,
    ) -> ArrayDict:
        """Create empty result for aggregation with no input rows."""

        # zero-row arrays in the output schema's storage
        empty = empty_schema_arrays(self.schema)
        missing = np.array([], dtype=object)
        result: ArrayDict = {}

        if self._keys_to_index(context):
            is_multi = len(group_cols) > 1
            for i, col in enumerate(group_cols):
                idx_col = index_col_name(i) if is_multi else INDEX_COL_NAME
                result[idx_col] = empty.get(col, missing)
            context.index_names = list(group_cols)
            context.index_is_multi = is_multi
        else:
            for col in group_cols:
                result[col] = empty.get(col, missing)

        for output_name, _, _ in agg_specs:
            result[output_name] = empty.get(output_name, missing)

        return result

    def children(self) -> list[PhysicalPlan]:
        return [self.input]

    @property
    def output_schema(self) -> Schema:
        if self.keys_only:
            outputs = {extract_output_name(e) for e in self.agg_exprs}
            return dataclasses.replace(
                self.schema,
                fields={
                    n: t for n, t in self.schema.fields.items() if n not in outputs
                },
            )
        return self.schema

    @property
    def is_pipeline_breaker(self) -> bool:
        """Aggregate requires all rows per group before emitting results."""
        return True


# windows over partitions (backends/numpy/grouped_window.py) code their keys
# as the group-by does
