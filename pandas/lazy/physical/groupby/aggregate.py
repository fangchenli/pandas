"""Physical plan: the hash aggregate operator (``PhysicalHashAggregate``) and
its execution paths. Key coding, reductions, sorted keys and the coded
group-by live in the ``groupby_*`` modules beside it."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
)

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas.core.dtypes.missing import isna

from pandas.lazy.backends.array_eval import ArrayEvaluator
from pandas.lazy.backends.convert import (
    array_to_pandas,
    broadcast_scalar,
    extract_array,
    frame_of_arrays,
    get_array_backend,
    mask_nan_to_null,
    record_fallback,
    selection_to_numpy,
)
from pandas.lazy.backends.grouped import (
    NamedAggregates,
    QuantileInterpolation,
    Quantiles,
    grouped_in_pandas,
    quantile_arguments,
)
from pandas.lazy.backends.numpy.reductions import sliced_reduce
from pandas.lazy.backends.types import (
    AggSpec,
    ArrayDict,
    is_arrow,
    is_index_col,
    is_text,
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
    unaliased,
)
from pandas.lazy.optimize.utils import (
    get_referenced_columns,
    substitute_columns,
)
from pandas.lazy.physical import late as late_columns
from pandas.lazy.physical.base import (
    SELECTION_COL,
    ExecutionContext,
    OrderDropped,
    PhysicalUnary,
    PrecomputedInput,
    StreamedBatches,
)
from pandas.lazy.physical.gather import (
    parallel_index,
    take_all_columns,
)
from pandas.lazy.physical.groupby import (
    acero,
    acero_batches,
    gates,
)
from pandas.lazy.physical.groupby.coded import (
    _coded_beats_acero,
    _coded_grouped_arrays,
    _keys_beside_values,
    _quantiles_together,
    grouped_by_place,
)
from pandas.lazy.physical.groupby.in_place import (
    group_views,
    in_arrow_types,
)
from pandas.lazy.physical.groupby.keys import (
    _first_appearance_key_codes,
    few_text_distinct_count,
    groupby_pool,
    hashed_text_distinct_count,
)
from pandas.lazy.physical.groupby.reduce import (
    _CODED_DISTINCT_AGGS,
    _apply_selection,
    _direct_address_grouped_arrays,
    _selected_counts,
    _source_key_unique,
)
from pandas.lazy.physical.groupby.sorted_keys import (
    _HAVING_OPS,
    _GroupsFiltered,
    _LateGroupsFiltered,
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
    LateColumns,
    late_source,
    raw_items,
    with_late,
)
from pandas.lazy.physical.numbered_texts import (
    decode_group_keys,
    keys_as_numbers,
)
from pandas.lazy.threads import (
    on_engine_thread,
    thread_count,
)
from pandas.lazy.types import (
    LazyDtype,
    Schema,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )

    import pandas as pd
    from pandas.lazy.backends.types import ArrayLike
    from pandas.lazy.physical.groupby.top_groups import TopGroups
    from pandas.lazy.physical.groupby.totals import MorselTotals
    from pandas.lazy.physical.join.table_keys import TableKeys


# =============================================================================
# Aggregation Nodes
# =============================================================================

# rows from which a whole-column n_unique of text uses the group-by's key codes
_TEXT_DISTINCT_MIN_ROWS = 100_000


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


def _put_counts_in_arrow(
    values: ArrayDict, input_arrays: ArrayDict, agg_specs: list[AggSpec]
) -> None:
    """The counts of Arrow columns in Arrow, so that what is computed with them is in
    one storage."""
    for name, column, func in agg_specs:
        if func == "count" and isinstance(values[name], np.ndarray):
            counted = dict.get(input_arrays, column)
            if isinstance(counted, LateColumn) or is_arrow(counted):
                values[name] = pa.array(values[name])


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


def _known_complete(column: ArrayLike) -> bool:
    """Whether a column is known to be complete, after a look at floats."""
    if is_arrow(column):
        return column.null_count == 0 and not pa.types.is_floating(column.type)
    if not isinstance(column, np.ndarray):
        return False
    return column.dtype.kind in "iub" or (
        column.dtype.kind == "f" and not np.isnan(column).any()
    )


@dataclass
class PhysicalHashAggregate(PhysicalUnary):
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

    is_pipeline_breaker: ClassVar[bool] = True

    group_by: tuple[Expr, ...]
    agg_exprs: tuple[Expr, ...]
    schema: Schema
    # Group keys determined by another key (a source primary key and what
    # joins carry along with it, found by the planner): grouping uses the
    # other keys and these are gathered at each group's first row, once the
    # ``fd_guards`` (source frame, column) pairs check out as unique.
    dependent_keys: tuple[str, ...] = ()
    fd_guards: tuple[Any, ...] = ()
    # The join chain below leaves the dependent keys ungathered (see
    # PhysicalJoinChain.deferred); they arrive via the context.
    deferred_keys: bool = False
    # (group key, chain column) pairs the join chain below may hand over as
    # int codes (PhysicalJoinChain.coded); a key whose dictionary is in the
    # context after the input ran is decoded in the result.
    coded_keys: tuple[tuple[str, str], ...] = ()
    # The join chain below may hand over keys as the rows of their tables
    # (PhysicalJoinChain.group_keys, join/table_keys.py)
    table_keys: bool = False
    # The number of that join chain, 0 for none
    chain_number: int = 0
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
    # That is so only as long as the sorts above find no ties
    ties_checked: bool = False
    # Set when a streamed run made use of ``order_free`` and the groups came
    # out in another order: the sorts above then check for ties
    # (``PhysicalSort.tie_sources``). One flag for the node and the
    # copies made of it to run.
    order_dropped: OrderDropped = dataclasses.field(
        default_factory=OrderDropped, compare=False
    )
    # What the join chain below may hand over in place of its rows, for an aggregate
    # without keys (set by the planner: physical/groupby/totals.py)
    totals: MorselTotals | None = dataclasses.field(default=None, compare=False)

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
        texts: dict[str, pa.Array] = {}
        result = self._execute(context, texts)
        if self.having is not None:
            result = self._apply_having(result, context)
        dictionaries = {**self._taken_dictionaries(context), **texts}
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
            key: context.key_dictionaries.pop((self.chain_number, src))
            for key, src in self.coded_keys
            if (self.chain_number, src) in context.key_dictionaries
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
            result = with_late({k: v for k, v in raw_items(result) if k not in outputs})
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
        return _GroupsFiltered(result)

    def _keys_and_specs(self) -> tuple[list[str], list[AggSpec]]:
        """The group columns, and ``(output, input column, aggregate)`` of
        each aggregate."""
        group_cols = [extract_output_name(e) for e in self.group_by]
        agg_specs: list[AggSpec] = []
        for expr in self.agg_exprs:
            output_name = extract_output_name(expr)
            ir = unaliased(expr._ir)
            if isinstance(ir, Call) and ir.is_aggregate:
                if ir.args and isinstance(ir.args[0], FieldRef):
                    col_name = ir.args[0].name
                    agg_func = ir.function
                    agg_specs.append((output_name, col_name, agg_func))
        return group_cols, agg_specs

    def _execute(
        self, context: ExecutionContext, texts: dict[str, pa.Array] | None = None
    ) -> ArrayDict:
        """The groups. Keys that come as numbers of texts are left so if ``texts`` is
        given, which these texts are then added to."""
        group_cols, agg_specs = self._keys_and_specs()

        if isinstance(self.input, StreamedBatches):
            # a file scan's batches as they are read (groupby/stream.py)
            return execute_streamed(self, group_cols, agg_specs, context)
        if self.sorted_by:
            return self._execute_sorted(context)
        if (
            self.input.supports_streaming
            and not self.deferred_keys
            and not self.coded_keys
            and not self.table_keys
            and acero_batches.takes_batches(self, group_cols, agg_specs)
        ):
            return acero_batches.group_batches(self, group_cols, agg_specs, context)

        input_arrays = self.input.execute(context)
        if self.totals is not None and self.totals.made(input_arrays):
            return self.totals.merged(input_arrays, context)

        if self.table_keys and self.chain_number in context.table_keys:
            found = context.table_keys.pop(self.chain_number)
            return self._over_table_keys(input_arrays, found, context)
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
                d: context.deferred_columns.pop((self.chain_number, d))
                for d in self.dependent_keys
                if (self.chain_number, d) in context.deferred_columns
                and d not in input_arrays
            }
        selection = None
        if SELECTION_COL in input_arrays:
            # a deferred filter (PhysicalFusedPipeline.defer_selection)
            if not group_cols:
                return self._totals_of_selected(input_arrays, agg_specs)
            input_arrays, selection = self._kept_in_place(
                input_arrays, group_cols, agg_specs
            )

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

        if not group_cols:
            return self._execute_global_aggregation(input_arrays, agg_specs)

        if texts is not None and self._takes_numbers(input_arrays, context):
            read = {column for _, column, _ in agg_specs}
            input_arrays, numbered = keys_as_numbers(input_arrays, group_cols, read)
            texts.update(numbered)

        # Storage decides: the relevant columns' own format picks the path.
        present = [
            c
            for c in self._relevant_columns(group_cols, agg_specs)
            if c in input_arrays
        ]
        backend = relevant_storage(
            {get_array_backend(input_arrays[c]) for c in present}
        )

        if self.dependent_keys:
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

    def _takes_numbers(self, arrays: ArrayDict, context: ExecutionContext) -> bool:
        """Whether keys may be numbers of texts for now: nothing reads the texts."""
        return (
            isinstance(arrays, LateColumns)
            and self.top_groups is None
            and not self._agg_arguments()
            and (
                self.having is None
                or get_referenced_columns(self.having).isdisjoint(
                    extract_output_name(key) for key in self.group_by
                )
            )
        )

    def _execute_sorted(self, context: ExecutionContext) -> ArrayDict:
        """The groups of the input sorted by ``sorted_by`` first."""
        from pandas.lazy.physical.sort.sort import PhysicalSort

        schema = self.input.output_schema
        ordered = PhysicalSort(
            self.input,
            by=tuple(Expr(FieldRef(name)) for name, _ in self.sorted_by),
            descending=tuple(descending for _, descending in self.sorted_by),
            schema=schema,
        )
        rows = PrecomputedInput(ordered.execute(context), schema=schema)
        return dataclasses.replace(self, input=rows, sorted_by=())._execute(context)

    def _kept_in_place(
        self, arrays: ArrayDict, group_cols: list[str], agg_specs: list[AggSpec]
    ) -> tuple[ArrayDict, np.ndarray | None]:
        """The columns read, each with every row, and which rows a filter kept: None
        for all (one that gathered its rows already: to gather them again would copy
        every column)."""
        selection = arrays[SELECTION_COL]
        keep = set(self._relevant_columns(group_cols, agg_specs))
        columns = {
            k: v
            for k, v in arrays.items()
            if k in keep or (is_index_col(k) and k != SELECTION_COL)
        }
        return columns, None if selection.all() else selection

    def _totals_of_selected(
        self, arrays: ArrayDict, agg_specs: list[AggSpec]
    ) -> ArrayDict:
        """The totals, without keys, of the rows that a filter kept."""
        mask = arrays[SELECTION_COL]
        columns, selection = self._kept_in_place(arrays, [], agg_specs)
        counted = _selected_counts(columns, agg_specs, mask)
        if counted is not None:
            return counted
        if selection is not None:
            columns = _apply_selection(columns, selection)
        return self._execute_global_aggregation(columns, agg_specs)

    def _over_table_keys(
        self,
        input_arrays: ArrayDict,
        tables: list[TableKeys],
        context: ExecutionContext,
    ) -> ArrayDict:
        """Group by the number of keys in their table, and take them from there."""
        first = {table.names[0]: table for table in tables}
        others = {name: t.names[0] for t in tables for name in t.names[1:]}
        row = LazyDtype("numeric", np.dtype(np.int64), None, False)

        def with_rows(schema: Schema) -> Schema:
            fields = {n: t for n, t in schema.fields.items() if n not in others}
            return Schema({**fields, **dict.fromkeys(first, row)})

        # (groups that a condition on the aggregates drops need no keys)
        filtered = self.having is not None and get_referenced_columns(
            self.having
        ).isdisjoint(extract_output_name(e) for e in self.group_by)
        below = self.input.output_schema
        numbered = dataclasses.replace(
            self,
            input=PrecomputedInput(
                input_arrays, schema=None if below is None else with_rows(below)
            ),
            group_by=tuple(
                e for e in self.group_by if extract_output_name(e) not in others
            ),
            # (keys are at most counted: the rows of the group)
            agg_exprs=tuple(
                Expr(Alias(substitute_columns(ir, others), extract_output_name(e)))
                for e in self.agg_exprs
                for ir in [e._ir.arg if isinstance(e._ir, Alias) else e._ir]
            ),
            coded_keys=(),
            table_keys=False,
            having=self.having if filtered else None,
            keys_only=self.keys_only and filtered,
            top_groups=None,
            schema=with_rows(self.schema),
        )
        result = numbered.execute(context)
        kept = np.ones(len(next(iter(dict.values(result)))), dtype=bool)
        for name in first:
            # (a group with a missing key is dropped)
            kept &= np.asarray(result[name]) >= 0
        if not kept.all():
            result = take_all_columns(result, np.flatnonzero(kept))
        keys: ArrayDict = {}
        for name, table in first.items():
            keys.update(raw_items(table.at(np.asarray(result[name], dtype=np.intp))))
        ordered = [extract_output_name(e) for e in self.group_by]
        ordered += [name for name in result if name not in ordered]
        raw = dict.__getitem__  # (late columns stay late)
        out = {n: raw(keys if n in keys else result, n) for n in ordered}
        return _LateGroupsFiltered(out) if filtered else with_late(out)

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
            input_arrays,
            group_cols,
            agg_specs,
            selection=selection,
            top=self.top_groups,
            ordered=self._keeps_order(),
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
        return _keys_beside_values(keys, values)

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
        if len(group_cols) != 1 or self.deferred_keys or self.dependent_keys:
            return None
        views = group_views(selected, group_cols, agg_specs)
        if views is not None:
            done = self._execute_selected(
                SelectedArrays(views, selected.rows), group_cols, agg_specs, context
            )
            return None if done is None else in_arrow_types(done, selected, agg_specs)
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
        # (a group with a missing dependent key is dropped below, so only when
        # there can be none are the top groups known here)
        complete = all(
            _known_complete(deferred[c][0] if c in deferred else input_arrays[c])
            for c in self.dependent_keys
        )
        views = group_views(input_arrays, reduced, agg_specs)
        coded = _coded_grouped_arrays(
            input_arrays if views is None else views,
            reduced,
            agg_specs,
            selection,
            self._quantiles(),
            top=self.top_groups if complete else None,
            ordered=self._keeps_order(),
            arguments=self._agg_arguments(),
        )
        if coded is None:
            return None
        values, reps = coded
        if views is None:
            _put_counts_in_arrow(values, input_arrays, agg_specs)
        else:
            values = in_arrow_types(values, input_arrays, agg_specs)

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
            if is_arrow(arr):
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

        def on_all_threads(spec: AggSpec) -> np.ndarray | None:
            output_name, col_name, agg_func = spec
            arr = input_arrays[col_name]
            if output_name in arguments or not isinstance(arr, np.ndarray):
                return None
            if agg_func == "count" and arr.dtype.kind in "iub":
                return np.array([len(arr)])
            total = sliced_reduce(agg_func, arr)
            return None if total is None else np.array([total])

        def one(spec: AggSpec) -> ArrayLike:
            output_name, col_name, agg_func = spec
            if output_name in together:
                return np.array([together[output_name]])
            arr = input_arrays[col_name]
            given: dict[str, Any] = dict(arguments.get(output_name, {}))
            if output_name in quantiles:
                q, interpolation = quantiles[output_name]
                given = {**given, "q": q, "interpolation": interpolation}
            if (
                agg_func in _CODED_DISTINCT_AGGS
                and is_arrow(arr)
                and is_text(arr)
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
            if not given:
                sliced = on_all_threads(spec)
                if sliced is not None:
                    return sliced
            # as the same aggregate in ``select``, repeated over one row
            call = Call(agg_func, (FieldRef(col_name),), given, is_aggregate=True)
            evaluator = ArrayEvaluator({col_name: arr}, schema=self.input.output_schema)
            value = evaluator.evaluate(call)
            planned = self.schema.fields.get(output_name)
            if isinstance(arr, np.ndarray):
                return broadcast_scalar(value, 1, planned)
            if planned is not None and isna(value):
                value = None  # (the sum of both infinities is no number)
            if planned is None:
                # (of one batch, to be merged: a sum is missing if it is no number)
                if isinstance(value, pa.Scalar):
                    value = value.as_py()
                if isna(value):
                    value = float("nan") if agg_func in ("sum", "product") else None
                if value is None:  # (the least of no value has the column's type)
                    return pa.nulls(1, arr.type)
                return self._one_arrow_row(output_name, value)
            return broadcast_scalar(value, 1, planned)

        n_rows = len(next(iter(input_arrays.values()), ()))
        if (
            len(agg_specs) > 1
            and n_rows >= gates.GLOBAL_AGGREGATES_PARALLEL_ROWS
            and thread_count() > 1
            and not on_engine_thread()
        ):
            # the columns side by side (a frame's n_unique of 8 columns:
            # Arrow's count_distinct and pandas' unique each on one core)
            if len(agg_specs) < thread_count():
                # fewer columns than threads: each cut into slices, if it can be
                result = {s[0]: v for s in agg_specs if (v := on_all_threads(s))}
            rest = [spec for spec in agg_specs if spec[0] not in result]
            run = map if len(rest) == 1 else groupby_pool().map
            values = list(run(one, rest))
            result.update(zip((spec[0] for spec in rest), values, strict=True))
            return {spec[0]: result[spec[0]] for spec in agg_specs}
        return {spec[0]: one(spec) for spec in agg_specs}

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
                return self._coded_result(
                    input_arrays, group_cols, agg_specs, coded, context
                )
            # keys or columns the codes do not take: pandas groups, with
            # the arguments
            if selection is not None:
                input_arrays = _apply_selection(input_arrays, selection)
            return self._execute_pandas_groupby(
                input_arrays, group_cols, agg_specs, context
            )
        if backend == "arrow":
            done = self._grouped_in_place(
                input_arrays, group_cols, agg_specs, context, selection
            )
            if done is not None:
                return done
        if selection is not None:
            done = self._grouped_selected(
                input_arrays, group_cols, agg_specs, backend, context, selection
            )
            if done is not None:
                return done
            input_arrays = _apply_selection(input_arrays, selection)
            if backend == "arrow":
                # (the rows kept, now in one chunk)
                done = self._grouped_in_place(
                    input_arrays, group_cols, agg_specs, context
                )
                if done is not None:
                    return done
        if backend == "arrow":
            return self._grouped_arrow(input_arrays, group_cols, agg_specs, context)
        done = self._grouped_numpy(
            input_arrays, group_cols, agg_specs, backend, context
        )
        if done is not None:
            return done
        # NumPy or mixed storage: pandas' Cython groupby over a zero-copy
        # frame of the relevant columns (each stays in its own format).
        return self._execute_pandas_groupby(
            input_arrays, group_cols, agg_specs, context
        )

    def _grouped_in_place(
        self,
        input_arrays: ArrayDict,
        group_cols: list[str],
        agg_specs: list[AggSpec],
        context: ExecutionContext,
        selection: np.ndarray | None = None,
    ) -> ArrayDict | None:
        """Arrow columns through the kernels for NumPy columns, which read them where
        they lie. None if they cannot, or have none for these aggregates."""
        views = group_views(input_arrays, group_cols, agg_specs)
        if views is None:
            return None
        if selection is None:
            done = self._grouped_numpy(views, group_cols, agg_specs, "numpy", context)
        else:
            done = self._grouped_selected(
                views, group_cols, agg_specs, "numpy", context, selection
            )
        return None if done is None else in_arrow_types(done, input_arrays, agg_specs)

    def _grouped_numpy(
        self,
        input_arrays: ArrayDict,
        group_cols: list[str],
        agg_specs: list[AggSpec],
        backend: str,
        context: ExecutionContext,
    ) -> ArrayDict | None:
        """The kernels for NumPy columns, some of them beside Arrow ones. None when
        none applies."""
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
                return da
        coded = _coded_grouped_arrays(
            input_arrays,
            group_cols,
            agg_specs,
            top=self.top_groups,
            ordered=self._keeps_order(),
        )
        if coded is None:
            return None
        return self._coded_result(input_arrays, group_cols, agg_specs, coded, context)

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
                return da
        if backend == "arrow":
            placed = grouped_by_place(
                input_arrays,
                group_cols,
                agg_specs,
                selection,
                self.top_groups,
                self._keeps_order(),
            )
            if placed is not None:
                return self._coded_result(
                    input_arrays, group_cols, agg_specs, placed, context
                )
            if not _coded_beats_acero(input_arrays, group_cols, agg_specs):
                return None
        coded = _coded_grouped_arrays(
            input_arrays,
            group_cols,
            agg_specs,
            selection=selection,
            top=self.top_groups,
            ordered=self._keeps_order(),
        )
        if coded is None:
            return None
        return self._coded_result(input_arrays, group_cols, agg_specs, coded, context)

    def _grouped_arrow(
        self,
        input_arrays: ArrayDict,
        group_cols: list[str],
        agg_specs: list[AggSpec],
        context: ExecutionContext,
    ) -> ArrayDict:
        """Grouped aggregation of Arrow columns: by places or on group codes when
        that beats acero, else acero (Table.group_by), else pandas."""
        placed = grouped_by_place(
            input_arrays,
            group_cols,
            agg_specs,
            None,
            self.top_groups,
            self._keeps_order(),
        )
        if placed is not None:
            return self._coded_result(
                input_arrays, group_cols, agg_specs, placed, context
            )
        if _coded_beats_acero(input_arrays, group_cols, agg_specs):
            coded = _coded_grouped_arrays(
                input_arrays,
                group_cols,
                agg_specs,
                top=self.top_groups,
                ordered=self._keeps_order(),
            )
            if coded is not None:
                return self._coded_result(
                    input_arrays, group_cols, agg_specs, coded, context
                )
        if acero.takes(input_arrays, group_cols, agg_specs):
            try:
                return acero.group_table(
                    self, input_arrays, group_cols, agg_specs, context
                )
            except pa.ArrowNotImplementedError:
                # no acero kernel for this column type (the sum of a
                # duration, any() of an integer): pandas groups it
                pass
        # An aggregation acero lacks (e.g. median): on the group codes,
        # else pandas groups the Arrow columns itself.
        coded = _coded_grouped_arrays(
            input_arrays,
            group_cols,
            agg_specs,
            top=self.top_groups,
            ordered=self._keeps_order(),
        )
        if coded is not None:
            return self._coded_result(
                input_arrays, group_cols, agg_specs, coded, context
            )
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
        return {**keys, **values}

    def _coded_result(
        self,
        input_arrays: ArrayDict,
        group_cols: list[str],
        agg_specs: list[AggSpec],
        coded: tuple[ArrayDict, np.ndarray],
        context: ExecutionContext,
    ) -> ArrayDict:
        """A coded group-by's values beside the group keys at ``reps``."""
        values, reps = coded
        _put_counts_in_arrow(values, input_arrays, agg_specs)
        # (a late key stays late: only the groups' rows are taken)
        keys = take_all_columns(
            {k: dict.get(input_arrays, k) for k in group_cols}, reps
        )
        return _keys_beside_values(keys, values)

    def _keeps_order(self) -> bool:
        """Whether the groups must come in the order of their first rows."""
        return not self.order_free or self.ties_checked

    def _agg_arguments(self) -> dict[str, dict[str, int]]:
        """Per output, the arguments of its aggregate that differ from the
        defaults the kernels compute with (``ddof`` other than 1)."""
        found: dict[str, dict[str, int]] = {}
        for expr in self.agg_exprs:
            ir = unaliased(expr._ir)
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
            ir = unaliased(expr._ir)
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

        needed = self._relevant_columns(group_cols, agg_specs)
        storage = relevant_storage(
            {"arrow" if is_arrow(input_arrays[c]) else "numpy" for c in needed}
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
        columns = {c: input_arrays[c] for c in needed}
        for c, arr in columns.items():
            if c not in group_cols and is_arrow(arr):
                # (NaN in an Arrow column is a missing value to every kernel here,
                # and a number to eager pandas)
                columns[c] = mask_nan_to_null(arr)
        df = frame_of_arrays(
            {c: array_to_pandas(arr, fields.get(c)) for c, arr in columns.items()}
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
                and is_arrow(values)
                and pa.types.is_null(values.type)
            ):
                values = values.cast(wanted)  # every group is missing
            result[output_name] = values
        return result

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


# windows over partitions (backends/numpy/grouped_window.py) code their keys
# as the group-by does
