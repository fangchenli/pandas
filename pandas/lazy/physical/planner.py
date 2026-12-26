"""Physical plan — planner operators (split from physical.py)."""

from __future__ import annotations

import dataclasses
import itertools
from types import SimpleNamespace
from typing import (
    TYPE_CHECKING,
    Any,
    TypeGuard,
)

import numpy as np
import pyarrow as pa

from pandas.lazy.backends.budget import MemoryBudget
from pandas.lazy.backends.convert import arrays_to_dataframe
from pandas.lazy.engine import (
    execute_as_pipelines,
    write_as_pipelines,
)
from pandas.lazy.engine.morsel.project import (
    partial_sums,
    projection_levels,
)
from pandas.lazy.expr import (
    Expr,
    col,
    extract_output_name,
)
from pandas.lazy.expr_props import is_row_wise
from pandas.lazy.ir import (
    Alias,
    Call,
    FieldRef,
    Literal as IRLiteral,
)
from pandas.lazy.naming import renamed_column
from pandas.lazy.optimize.fd import dependent_group_keys
from pandas.lazy.optimize.utils import (
    counted_column,
    get_referenced_columns,
)
from pandas.lazy.physical.base import (
    ExecutionContext,
    PhysicalMaterialize,
    PhysicalPlan,
    empty_schema_arrays,
)
from pandas.lazy.physical.children import with_rewritten_children
from pandas.lazy.physical.footer_agg import (
    PhysicalFooterAggregate,
    footer_specs,
)
from pandas.lazy.physical.fused import (
    FusedOperation,
    PhysicalFusedFilterAgg,
    PhysicalFusedJoinAgg,
    PhysicalFusedPipeline,
    blanked_text_parts,
    projected_schema,
    runs_on_dropped_rows,
)
from pandas.lazy.physical.fused_translate import translate
from pandas.lazy.physical.groupby.aggregate import PhysicalHashAggregate
from pandas.lazy.physical.groupby.reduce import _CODED_DISTINCT_AGGS
from pandas.lazy.physical.groupby.sorted_keys import _HAVING_OPS
from pandas.lazy.physical.groupby.top_groups import TopGroups
from pandas.lazy.physical.groupby.totals import MorselTotals
from pandas.lazy.physical.join import memory as join_memory
from pandas.lazy.physical.join.chain import PhysicalJoinChain
from pandas.lazy.physical.join.hash_join import PhysicalHashJoin
from pandas.lazy.physical.project_filter import (
    PhysicalFilter,
    PhysicalProject,
)
from pandas.lazy.physical.reshape import (
    PhysicalAsofJoin,
    PhysicalCachedSubplan,
    PhysicalConcat,
    PhysicalResetIndex,
    PhysicalSetIndex,
    PhysicalTimeRolling,
)
from pandas.lazy.physical.scans import (
    PhysicalCSVScan,
    PhysicalParquetScan,
    PhysicalScan,
)
from pandas.lazy.physical.shared_reads import share_reads
from pandas.lazy.physical.sort_limit import (
    PhysicalDistinct,
    PhysicalGroupByHead,
    PhysicalLimit,
    PhysicalSort,
    PhysicalTopK,
)
from pandas.lazy.physical.text_codes import as_text
from pandas.lazy.plan import (
    Aggregate,
    AsofJoin,
    Concat,
    CSVSource,
    DataFrameSource,
    Distinct,
    Filter,
    GroupByHead,
    Join,
    Limit,
    LogicalPlan,
    ParquetSource,
    Project,
    ResetIndex,
    SetIndex,
    Sort,
    TimeRolling,
    TopK,
    join_merged_keys,
)
from pandas.lazy.types import Schema

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )

    import pandas as pd
    from pandas import DataFrame
    from pandas.lazy.backends.spill import SpillConfig
    from pandas.lazy.backends.types import ArrayDict
    from pandas.lazy.physical.fused import FusedAggSpec
    from pandas.lazy.types import LazyDtype


def _unwrap_materialize(plan: PhysicalPlan) -> PhysicalPlan:
    """Look through the PhysicalMaterialize bookkeeping wrapper."""
    if isinstance(plan, PhysicalMaterialize):
        return plan.input
    return plan


# =============================================================================
# Physical Planner
# =============================================================================


def _numbers_of_categories(join: Join) -> Join:
    """``join`` with the merged keys of both sides in the type of the result, where
    that is a number and a side has them as categories: pandas and Arrow cannot join
    categories of numbers that differ."""
    if join.how in ("semi", "anti", "cross"):
        return join
    fields = join.resolve_schema().fields
    sides = [join.left, join.right]
    schemas = [side.resolve_schema() for side in sides]
    types = {
        name: fields[name].numpy_dtype
        for name in join_merged_keys(join)
        if fields[name].is_numeric()
        and fields[name].categorical is None
        and any(schema[name].categorical is not None for schema in schemas)
    }
    if not types:
        return join
    for i, schema in enumerate(schemas):
        columns = [
            Expr(FieldRef(name)).cast(types[name]).alias(name)
            if name in types
            else Expr(FieldRef(name))
            for name in schema.names
        ]
        sides[i] = Project(sides[i], tuple(columns))
    return dataclasses.replace(join, left=sides[0], right=sides[1])


class PhysicalPlanner:
    """
    Converts optimized logical plans to physical plans.

    The planner picks each operator's algorithm (fused pipelines, joins
    by side and key, group-bys by key kind, top-k, footer and partial
    aggregates) from the plan and the statistics it knows. It does not pick
    a backend: storage decides, so each kernel runs on the column as the
    data stores it (NumPy or Arrow) and no column is converted to reach one
    (lazy_dev/docs/STORAGE_DECIDES.md).

    Pipeline Boundaries
    -------------------
    The planner inserts explicit PhysicalMaterialize nodes before pipeline
    breaker operators (sort, aggregate, distinct, join build side). This
    makes materialization points visible in the physical plan for:

    - Clear debugging and explain output
    - Centralized spill management
    - Correct fusion boundaries
    """

    def __init__(
        self,
        keys_as_columns: frozenset[int] = frozenset(),
        memory_budget: int | str | MemoryBudget | None = None,
        preserve_index: bool = False,
    ) -> None:
        # ids of the logical Aggregate nodes whose keys stay columns when the
        # index is preserved (pandas/lazy/index_keys.py)
        self.keys_as_columns = keys_as_columns
        # what the query will run under (see ``collect``)
        self.memory_budget = memory_budget
        self._parquet_scans: list[PhysicalParquetScan] = []
        # the caller reads the row index, which joins take from their left
        self.preserve_index = preserve_index

    def _materialize_for_breaker(
        self,
        logical_input: LogicalPlan,
        reason: str,
    ) -> PhysicalPlan:
        """
        Plan an input and wrap in Materialize node for a pipeline breaker.

        This ensures inputs to pipeline breakers (sort, aggregate, distinct,
        join) are explicitly materialized, making the boundary visible in
        the plan.

        Parameters
        ----------
        logical_input : LogicalPlan
            The logical input to plan and materialize.
        reason : str
            Why materialization is needed (for debugging/explain).

        Returns
        -------
        PhysicalPlan
            The input wrapped in PhysicalMaterialize.
        """
        physical_input = self._plan_recursive(logical_input)
        return PhysicalMaterialize(input=physical_input, reason=reason)

    def plan(
        self, logical_plan: LogicalPlan, *, enable_fusion: bool = True
    ) -> PhysicalPlan:
        """
        Convert a logical plan to a physical plan.

        Parameters
        ----------
        logical_plan : LogicalPlan
            The optimized logical plan.
        enable_fusion : bool, default True
            If True, apply operator fusion as a post-processing step.
            Fusion combines chains of Filter/Project/Limit into single
            fused operators for better performance.

        Returns
        -------
        PhysicalPlan
            The physical execution plan.
        """
        # Common-subplan detection: LazyFrame reuse makes the logical plan a
        # DAG (preserved through optimization by PlanVisitor's visit memo);
        # shared non-source subtrees can be planned once and wrapped in an
        # execute-once PhysicalCachedSubplan.
        self._shared_ids = self._find_shared_subplans(logical_plan)
        self._shared_wrappers: dict[int, PhysicalCachedSubplan] = {}
        self._parquet_scans = []
        self._index_seen = self.preserve_index or _sets_index(logical_plan)

        physical_plan = self._plan_recursive(logical_plan)
        share_reads(self._parquet_scans)

        if enable_fusion:
            physical_plan = self._apply_fusion(physical_plan)

        physical_plan = self._collapse_join_chains(physical_plan)
        physical_plan = self._fuse_filter_aggregates(physical_plan)
        physical_plan = self._fuse_join_aggregates(physical_plan)
        physical_plan = self._collapse_join_chains(physical_plan, alone=True)
        _mark_deferred_selections(physical_plan)
        _mark_deferred_key_gathers(physical_plan)
        _mark_chain_prefilters(physical_plan)
        _mark_chain_outputs(physical_plan)
        _mark_chain_selections(physical_plan)
        _mark_coded_key_gathers(physical_plan)
        _mark_chain_projections(physical_plan)
        _mark_chain_partials(physical_plan)
        _mark_table_keys(physical_plan)
        physical_plan = _push_group_filters(physical_plan)

        # PhysicalCachedSubplan is childless (the pipeline compiler must
        # treat it as a source), so the tree-walking post-passes above never
        # see its inner subtree — without this, a shared subtree loses
        # operator fusion and chain collapse (measured: q15's shared filter
        # ran unfused at 663 ms vs 44 ms fused). Apply them to each wrapper's
        # inner explicitly; nested shared wrappers are in the dict too.
        for wrapper in getattr(self, "_shared_wrappers", {}).values():
            inner = wrapper.inner
            if enable_fusion:
                inner = self._apply_fusion(inner)
            inner = self._collapse_join_chains(inner)
            inner = self._fuse_filter_aggregates(inner)
            inner = self._fuse_join_aggregates(inner)
            wrapper.inner = self._collapse_join_chains(inner, alone=True)
            _mark_deferred_selections(wrapper.inner)
            _mark_deferred_key_gathers(wrapper.inner)
            _mark_chain_prefilters(wrapper.inner)
            _mark_chain_outputs(wrapper.inner)
            _mark_chain_selections(wrapper.inner)
            _mark_shared_selection(wrapper.inner)
            _mark_coded_key_gathers(wrapper.inner)
            _mark_chain_projections(wrapper.inner)
            _mark_chain_partials(wrapper.inner)
            _mark_table_keys(wrapper.inner)
            wrapper.inner = _push_group_filters(wrapper.inner)

        return physical_plan

    @staticmethod
    def _find_shared_subplans(plan: LogicalPlan) -> set[int]:
        """ids of non-source logical nodes referenced by 2+ parents."""
        counts: dict[int, int] = {}

        def walk(node: LogicalPlan) -> None:
            nid = id(node)
            counts[nid] = counts.get(nid, 0) + 1
            if counts[nid] == 1:  # recurse each subtree once (DAG-safe)
                for child in node.children():
                    walk(child)

        walk(plan)
        shared: set[int] = set()
        seen: set[int] = set()

        def collect(node: LogicalPlan) -> None:
            nid = id(node)
            if nid in seen:
                return
            seen.add(nid)
            if counts.get(nid, 0) >= 2 and not isinstance(
                node,
                (DataFrameSource, ParquetSource, CSVSource),
            ):
                # Aggregates were once excluded here (q15 anomaly hunt — the
                # real cause was the childless wrapper hiding its inner from
                # the fusion post-passes, since fixed). The exclusion later
                # turned HARMFUL: in scan mode q15's shared root optimizes to
                # the Aggregate itself, sharing silently failed, `rev` was
                # computed twice with ULP-different float sums, and the
                # total_revenue == mx equality returned EMPTY at SF-300.
                shared.add(nid)
            for child in node.children():
                collect(child)

        collect(plan)
        return shared

    def _fuse_filter_aggregates(self, plan: PhysicalPlan) -> PhysicalPlan:
        """Collapse ungrouped scan->filter/project->aggregate subtrees onto
        the fused single-pass Cython kernel (PhysicalFusedFilterAgg).

        Conservative: every predicate conjunct must be a numeric/datetime
        range over a source column and every aggregate must resolve
        (through the fused projections) to sum/sum-of-product/count/min/
        max/mean of source columns; anything else leaves the plan
        untouched. The original subtree rides along as runtime fallback.
        """
        plan = with_rewritten_children(plan, self._fuse_filter_aggregates)

        # Shape A: scan -> fused(filter/project) -> HashAggregate.
        if isinstance(plan, PhysicalHashAggregate):
            node = plan.input
            if isinstance(node, PhysicalMaterialize):
                node = node.input
            if not isinstance(node, PhysicalFusedPipeline):
                return plan
            if not isinstance(node.input, PhysicalScan):
                return plan
            spec = self._translate_fused_agg(node, plan)
            if spec is None:
                return plan
            return PhysicalFusedFilterAgg(
                scan=node.input,
                spec=spec,
                fallback=plan,
                schema=plan.output_schema,
            )

        # Shape B: scan -> fused(filter/project, ..., scalar-agg project).
        # An ungrouped `select(col.sum())` lowers to a reducing project at
        # the tail of the fused pipeline rather than a HashAggregate node, so
        # Shape A misses it and it falls to the row-compacting generic
        # pipeline (measured 5x slower than the kernel — see
        # lazy_dev/docs/MATERIALIZATION_EXPERIMENT.md). Peel the terminal aggregate
        # project off, reuse the same translator with a no-group shim.
        if isinstance(plan, PhysicalFusedPipeline) and isinstance(
            plan.input, PhysicalScan
        ):
            ops = plan.operations
            if not ops or ops[-1].op_type != "project":
                return plan
            term_exprs = list(ops[-1].exprs or ())

            def _is_agg_expr(e: Expr) -> bool:
                ir = e._ir.arg if isinstance(e._ir, Alias) else e._ir
                return isinstance(ir, Call) and ir.is_aggregate

            if not term_exprs or not all(_is_agg_expr(e) for e in term_exprs):
                return plan
            prefix = dataclasses.replace(plan, operations=ops[:-1])
            shim = SimpleNamespace(group_by=[], agg_exprs=term_exprs)
            spec = self._translate_fused_agg(prefix, shim)
            if spec is None:
                return plan
            # a projection of aggregates broadcasts them to the filtered rows
            # (the eager select and the fallback pipeline both do)
            return PhysicalFusedFilterAgg(
                scan=plan.input,
                spec=spec,
                fallback=plan,
                schema=plan.output_schema,
                broadcast=True,
            )

        return plan

    @staticmethod
    def _has_string_group_key(
        agg: PhysicalHashAggregate, join: PhysicalHashJoin
    ) -> bool:
        """Whether a group key is a plain Arrow string column of the join."""
        fields = {**join.right.output_schema.fields}
        fields.update(join.left.output_schema.fields)
        for e in agg.group_by:
            dt = fields.get(e._ir.name) if isinstance(e._ir, FieldRef) else None
            at = getattr(dt, "arrow_type", None)
            if at is not None and (
                pa.types.is_string(at) or pa.types.is_large_string(at)
            ):
                return True
        return False

    @staticmethod
    def _join_keys_integer(join: PhysicalHashJoin) -> bool:
        """Whether the join's key columns are int (packable by the kernel).

        Static gate so we only build a fused node for joins whose keys the
        Cython indexer can actually pack — string/datetime-keyed joins would
        always fall back at runtime (re-running the sides), a regression.
        """
        if join.on is not None:
            lkeys, rkeys = list(join.on), list(join.on)
        elif join.left_on is not None and join.right_on is not None:
            lkeys, rkeys = list(join.left_on), list(join.right_on)
        else:
            return False
        if len(lkeys) not in (1, 2) or len(lkeys) != len(rkeys):
            return False
        try:
            ls, rs = join.left.output_schema, join.right.output_schema
            for sch, keys in ((ls, lkeys), (rs, rkeys)):
                for k in keys:
                    dt = getattr(sch[k], "numpy_dtype", None)
                    if dt is None or dt.kind not in "iu" or dt == np.dtype("uint64"):
                        return False
        except (KeyError, AttributeError, TypeError):
            return False
        return True

    def _fuse_join_aggregates(self, plan: PhysicalPlan) -> PhysicalPlan:
        """Collapse ``HashAggregate(Materialize?(inner HashJoin))`` onto a
        single PhysicalFusedJoinAgg that gathers only the group/agg columns off
        the join indices, skipping the full-join materialization.

        Static gate: inner join with int keys feeding a non-empty group. The
        aggregate may be anything (re-run unchanged over the narrow input);
        runtime ``_build_narrow`` falls back if a referenced column cannot be
        resolved off one side. See PhysicalFusedJoinAgg /
        lazy_dev/docs/BUFFER_JOIN_AGG_PROBE.md.
        """
        plan = with_rewritten_children(plan, self._fuse_join_aggregates)

        if not isinstance(plan, PhysicalHashAggregate) or not plan.group_by:
            return plan
        node = _below_picked_columns(plan.input)
        # a semi/anti join on one int key between the join and the group
        # only drops joined rows: the fused node applies it to the join's
        # row indices (q16: suppliers without complaints)
        reducer = reducer_join = None
        if (
            isinstance(node, PhysicalHashJoin)
            and node.how in ("semi", "anti")
            and self._join_keys_integer(node)
            and len(node.on or node.left_on or ()) == 1
        ):
            inner = node.left
            if isinstance(inner, PhysicalMaterialize):
                inner = inner.input
            reducer, reducer_join, node = node.right, node, inner
        if not isinstance(node, PhysicalHashJoin) or node.how != "inner":
            return plan
        if not self._join_keys_integer(node):
            return plan
        # Fused by default only where the plain plan loses: a semi/anti join
        # in between (it would gather every column twice), or a string
        # group key, which the fused node carries through the join as codes
        if reducer is None and not self._has_string_group_key(plan, node):
            return plan

        return PhysicalFusedJoinAgg(
            left=node.left,
            right=node.right,
            join=node,
            agg=plan,
            fallback=plan,
            schema=plan.output_schema,
            reducer=reducer,
            reducer_join=reducer_join,
        )

    @staticmethod
    def _translate_fused_agg(
        fused: PhysicalFusedPipeline, agg: Any
    ) -> FusedAggSpec | None:

        return translate(fused, agg)

    def _collapse_join_chains(
        self, plan: PhysicalPlan, alone: bool = False
    ) -> PhysicalPlan:
        """Collapse left-deep trees of eligible inner joins into one
        PhysicalJoinChain breaker (late materialization — see that class).
        A join on its own becomes a chain of one step when its larger table
        is a file too big to read whole, which a chain can stream. With
        ``alone`` (after ``_fuse_join_aggregates``, which takes some of them)
        also one that may read its keys in place.

        Statically eligible step: inner, single-key equi. Runtime gates
        (key dtypes, name overlap, spill/index contexts) live in the chain
        node, which degrades per step to the original join semantics.
        """

        def is_step(node: PhysicalPlan) -> TypeGuard[PhysicalHashJoin]:
            if not (isinstance(node, PhysicalHashJoin) and node.how == "inner"):
                return False
            pairs = node.key_pairs()
            if pairs is None:
                return False
            # Steps on several keys collapse only when these are integers or
            # text (one number at run time). Other composite keys keep the
            # nested joins (a chain has no pd.merge inside).
            return len(pairs) == 1 or join_memory.lookup_keys(node)

        def taken_alone(join: PhysicalHashJoin) -> bool:
            if join_memory.fits_whole(join, self.memory_budget):
                return alone and join_memory.reads_keys_in_place(join)
            return join_memory.lookup_keys(join)

        def rewrite(node: PhysicalPlan) -> PhysicalPlan:
            inner = _unwrap_materialize(node)
            if is_step(inner) and (
                is_step(_unwrap_materialize(inner.left)) or taken_alone(inner)
            ):
                # Collect the maximal left-deep chain bottom-up.
                steps: list[PhysicalHashJoin] = []
                cur = inner
                while is_step(cur):
                    steps.append(cur)
                    nxt = _unwrap_materialize(cur.left)
                    if not is_step(nxt):
                        break
                    cur = nxt
                steps.reverse()  # bottom-up
                bases = [rewrite(steps[0].left)] + [rewrite(s.right) for s in steps]
                chain = PhysicalJoinChain(
                    bases=tuple(bases),
                    steps=tuple(steps),
                    schema=inner.output_schema,
                    alone=alone and len(steps) == 1,
                )
                if isinstance(node, PhysicalMaterialize):
                    return dataclasses.replace(node, input=chain)
                return chain
            return with_rewritten_children(node, rewrite)

        return rewrite(plan)

    def _plan_recursive(self, logical_plan: LogicalPlan) -> PhysicalPlan:
        """Recursively convert logical plan to physical plan."""

        nid = id(logical_plan)
        shared = getattr(self, "_shared_ids", None)
        if shared is not None and nid in shared:
            wrapper = self._shared_wrappers.get(nid)
            if wrapper is None:
                shared.discard(nid)  # avoid recursing into this hook
                inner = self._plan_recursive(logical_plan)
                shared.add(nid)
                wrapper = PhysicalCachedSubplan(
                    inner=inner, key=nid, schema=logical_plan.resolve_schema()
                )
                self._shared_wrappers[nid] = wrapper
            return wrapper

        if isinstance(logical_plan, DataFrameSource):
            return self._plan_scan(logical_plan)

        elif isinstance(logical_plan, ParquetSource):
            return self._plan_parquet_scan(logical_plan)

        elif isinstance(logical_plan, CSVSource):
            return self._plan_csv_scan(logical_plan)

        elif isinstance(logical_plan, Project):
            return self._plan_project(logical_plan)

        elif isinstance(logical_plan, Filter):
            return self._plan_filter(logical_plan)

        elif isinstance(logical_plan, Aggregate):
            return self._plan_aggregate(logical_plan)

        elif isinstance(logical_plan, Sort):
            return self._plan_sort(logical_plan)

        elif isinstance(logical_plan, TopK):
            return self._plan_topk(logical_plan)

        elif isinstance(logical_plan, Limit):
            return self._plan_limit(logical_plan)

        elif isinstance(logical_plan, Distinct):
            return self._plan_distinct(logical_plan)

        elif isinstance(logical_plan, GroupByHead):
            return self._plan_group_by_head(logical_plan)

        elif isinstance(logical_plan, TimeRolling):
            return PhysicalTimeRolling(
                input=self._plan_recursive(logical_plan.input),
                spec=logical_plan.spec,
                schema=logical_plan.resolve_schema(),
            )

        elif isinstance(logical_plan, AsofJoin):
            return PhysicalAsofJoin(
                left=self._plan_recursive(logical_plan.left),
                right=self._plan_recursive(logical_plan.right),
                spec=logical_plan.spec,
                schema=logical_plan.resolve_schema(),
            )

        elif isinstance(logical_plan, Join):
            return self._plan_join(logical_plan)

        elif isinstance(logical_plan, SetIndex):
            return self._plan_set_index(logical_plan)

        elif isinstance(logical_plan, ResetIndex):
            return self._plan_reset_index(logical_plan)

        elif isinstance(logical_plan, Concat):
            return self._plan_concat(logical_plan)

        else:
            raise NotImplementedError(
                f"Physical planning not implemented for: {type(logical_plan)}"
            )

    def _plan_scan(self, node: DataFrameSource) -> PhysicalScan:
        """Plan a DataFrameSource."""
        return PhysicalScan(
            df=node.df,
            schema=node.resolve_schema(),
            columns=node.columns,
        )

    def _plan_parquet_scan(self, node: ParquetSource) -> PhysicalParquetScan:
        """Plan a ParquetSource."""
        scan = PhysicalParquetScan(
            path=node.path,
            schema=node.resolve_schema(),
            columns=node.columns,
            predicate=node.predicate,
            limit=node.limit,
            dtype_backend=node.dtype_backend,
            pieces=node.pieces,
        )
        self._parquet_scans.append(scan)
        return scan

    def _plan_csv_scan(self, node: CSVSource) -> PhysicalPlan:
        """Plan a CSVSource.

        Unlike Parquet, CSV doesn't support native predicate pushdown.
        If there's a predicate, we wrap the scan with a PhysicalFilter.
        """
        scan = PhysicalCSVScan(
            path=node.path,
            schema=node.resolve_schema(),
            columns=node.columns,
            predicate=None,  # Predicate applied by filter, not scan
            sep=node.sep,
            header=node.header,
            skip_rows=node.skip_rows,
            n_rows=node.n_rows,
            dtype_backend=node.dtype_backend,
            pieces=node.pieces,
            key=node.key(),
            types=node._types if node.pieces is None else None,
            again=node._again,
        )

        # If there's a predicate, add a filter step after scanning
        if node.predicate is not None:
            return PhysicalFilter(
                input=scan,
                predicate=node.predicate,
                schema=node.resolve_schema(),
            )

        return scan

    def _plan_project(self, node: Project) -> PhysicalProject:
        """Plan a Project."""
        return PhysicalProject(
            input=self._plan_recursive(node.input),
            exprs=node.exprs,
            schema=node.resolve_schema(),
        )

    def _plan_filter(self, node: Filter) -> PhysicalFilter:
        """Plan a Filter."""
        return PhysicalFilter(
            input=self._plan_recursive(node.input),
            predicate=node.predicate,
            schema=node.resolve_schema(),
        )

    def _plan_aggregate(
        self, node: Aggregate
    ) -> PhysicalHashAggregate | PhysicalFooterAggregate:
        """Plan an Aggregate."""
        # Aggregate is a pipeline breaker - needs all rows per group
        # Wrap input in Materialize to make boundary explicit
        dependent: tuple[str, ...] = ()
        guards: tuple[tuple[pd.DataFrame, str], ...] = ()
        names = [g._ir.name for g in node.group_by if isinstance(g._ir, FieldRef)]
        if len(names) == len(node.group_by):
            found = dependent_group_keys(node.input, names)
            if found is not None:
                dependent, guards = found
        aggregate = PhysicalHashAggregate(
            input=self._materialize_for_breaker(node.input, "aggregate"),
            group_by=node.group_by,
            agg_exprs=node.agg_exprs,
            schema=node.resolve_schema(),
            dependent_keys=dependent,
            fd_guards=guards,
            keys_as_columns=id(node) in self.keys_as_columns,
        )
        source = node.input
        if (
            not node.group_by
            and isinstance(source, ParquetSource)
            and source.predicate is None
            and source.limit is None
            and source.dtype_backend is None
        ):
            # a whole-file count / min / max: the footers may answer it
            specs = footer_specs(node.agg_exprs)
            if specs is not None:
                return PhysicalFooterAggregate(
                    scan=self._plan_parquet_scan(source),
                    aggregate=aggregate,
                    specs=specs,
                    schema=aggregate.schema,
                )
        return aggregate

    def _plan_sort(self, node: Sort) -> PhysicalSort:
        """Plan a Sort."""
        # Sort is a pipeline breaker - needs all data for global ordering
        # Wrap input in Materialize to make boundary explicit
        return PhysicalSort(
            input=self._materialize_for_breaker(node.input, "sort"),
            by=node.by,
            descending=node.descending,
            schema=node.resolve_schema(),
            algorithm="quicksort",
        )

    def _plan_topk(self, node: TopK) -> PhysicalTopK:
        """Plan a TopK."""
        planned = self._plan_recursive(node.input)
        _mark_rows_dropped_above(planned)
        by = [e._ir.name for e in node.by if isinstance(e._ir, FieldRef)]
        if len(by) == len(node.by) and not any(node.descending[1:]):
            _hand_top_to_aggregate(planned, by, node.descending[0], node.k)
        return PhysicalTopK(
            input=planned,
            k=node.k,
            by=node.by,
            descending=node.descending,
            schema=node.resolve_schema(),
        )

    def _plan_limit(self, node: Limit) -> PhysicalLimit:
        """Plan a Limit."""
        planned = self._plan_recursive(node.input)
        if node.n is not None and node.n >= 0 and (node.offset or 0) >= 0:
            _hand_top_to_aggregate(planned, [], False, (node.offset or 0) + node.n)
        return PhysicalLimit(
            input=planned,
            n=node.n,
            offset=node.offset,
            schema=node.resolve_schema(),
        )

    def _plan_distinct(self, node: Distinct) -> PhysicalDistinct:
        """Plan a Distinct."""
        # Distinct is a pipeline breaker - needs all values to deduplicate
        # Wrap input in Materialize to make boundary explicit
        return PhysicalDistinct(
            input=self._materialize_for_breaker(node.input, "distinct"),
            subset=node.subset,
            schema=node.resolve_schema(),
        )

    def _plan_group_by_head(self, node: GroupByHead) -> PhysicalGroupByHead:
        """Plan a GroupByHead (group-wise head; a pipeline breaker)."""
        group_keys = tuple(extract_output_name(e) for e in node.group_by)
        return PhysicalGroupByHead(
            input=self._materialize_for_breaker(node.input, "group_by_head"),
            group_keys=group_keys,
            n=node.n,
            schema=node.resolve_schema(),
        )

    def _plan_join(self, node: Join) -> PhysicalHashJoin:
        """Plan a Join."""
        node = _numbers_of_categories(node)
        # Get row count estimates for build/probe optimization
        left_rows = node.left.estimate_row_count()
        right_rows = node.right.estimate_row_count()

        # Hash join: build side must be fully materialized to build hash table
        # Currently we materialize both sides; future optimization could stream
        # the probe side through the join.
        #
        # Note: PhysicalHashJoin internally chooses which side is build vs probe
        # based on row estimates. Both sides need materialization for now.
        join = PhysicalHashJoin(
            left=self._materialize_for_breaker(node.left, "hash_join_build"),
            right=self._materialize_for_breaker(node.right, "hash_join_build"),
            on=node.on,
            left_on=node.left_on,
            right_on=node.right_on,
            how=node.how,
            suffix=node.suffix,
            schema=node.resolve_schema(),
            left_rows_estimate=left_rows,
            right_rows_estimate=right_rows,
        )
        if node.how == "right" and not self._index_seen:
            return join.as_left_join()
        return join

    def _plan_set_index(self, node: SetIndex) -> PhysicalSetIndex:
        """Plan a SetIndex."""
        return PhysicalSetIndex(
            input=self._plan_recursive(node.input),
            keys=node.keys,
            drop=node.drop,
            schema=node.resolve_schema(),
        )

    def _plan_reset_index(self, node: ResetIndex) -> PhysicalResetIndex:
        """Plan a ResetIndex."""
        return PhysicalResetIndex(
            input=self._plan_recursive(node.input),
            drop=node.drop,
            schema=node.resolve_schema(),
        )

    def _plan_concat(self, node: Concat) -> PhysicalConcat:
        """Plan a Concat."""
        return PhysicalConcat(
            inputs=tuple(self._plan_recursive(inp) for inp in node.inputs),
            schema=node.resolve_schema(),
        )

    def _apply_fusion(self, plan: PhysicalPlan) -> PhysicalPlan:
        """
        Apply operator fusion to optimize the physical plan.

        Detects chains of fuseable operators (Filter, Project, Limit) and
        combines them into single PhysicalFusedPipeline operators.

        Fusion Rules
        ------------
        1. Filter → Project: Fuse to evaluate predicate before expressions
        2. Project → Project: Combine into single projection
        3. Filter → Filter: Combine predicates (AND)
        4. Filter → Limit: Short-circuit when limit is reached
        5. Project → Limit: Fuse to stop early
        6. Any combination of above

        Fusion Boundaries
        -----------------
        Fusion stops at:
        - Pipeline breakers (Sort, Aggregate, Join, Distinct)
        - Materialize nodes
        - Scan nodes (fusion starts fresh after)

        Parameters
        ----------
        plan : PhysicalPlan
            The physical plan to optimize.

        Returns
        -------
        PhysicalPlan
            Optimized plan with fused operators.
        """
        # First, recursively apply fusion to children
        plan = self._apply_fusion_to_children(plan)

        # Then check if this node can be fused with its input
        return self._try_fuse(plan)

    def _apply_fusion_to_children(self, plan: PhysicalPlan) -> PhysicalPlan:
        """Recursively apply fusion to all children of a plan node."""
        return with_rewritten_children(plan, self._apply_fusion)

    def _try_fuse(self, plan: PhysicalPlan) -> PhysicalPlan:
        """
        Try to fuse this plan node with its input(s) into a FusedPipeline.

        Only Filter, Project, and Limit can be fused.
        """
        # Check if this is a fuseable operator
        if not isinstance(plan, (PhysicalFilter, PhysicalProject, PhysicalLimit)):
            return plan

        # Don't fuse tail operations (offset=-1) or a skip
        if isinstance(plan, PhysicalLimit) and plan.offset != 0:
            return plan

        # Collect the chain of fuseable operations
        operations: list[FusedOperation] = []
        current: PhysicalPlan = plan
        base_input = None

        while True:
            if _has_limit(current) and not _keep_every_row(operations):
                # the limit counts the rows that reach it, so it has to see
                # all batches itself: a filter above it would hide rows from
                # the count, and a row index needs the limit's whole result
                base_input = current
                break

            if isinstance(current, PhysicalFilter):
                operations.append(
                    FusedOperation(op_type="filter", predicate=current.predicate)
                )
                current = current.input

            elif isinstance(current, PhysicalProject):
                operations.append(
                    FusedOperation(op_type="project", exprs=current.exprs)
                )
                current = current.input

            elif isinstance(current, PhysicalLimit) and current.offset == 0:
                # Only fuse head() operations, not tail() or a skip
                operations.append(FusedOperation(op_type="limit", limit_n=current.n))
                current = current.input

            elif isinstance(current, PhysicalFusedPipeline):
                # Already fused - absorb its operations. They are stored
                # in execution (bottom-up) order, but this collection loop
                # builds a top-down list that is reversed at the end, so
                # they must be added reversed to survive that reversal.
                # (Getting this wrong made later projections drop columns
                # that earlier fused filters still referenced.)
                operations.extend(reversed(current.operations))
                current = current.input

            else:
                # Not fuseable - this is the base input
                base_input = current
                break

        # Reverse to get operations in execution order (bottom-up to top-down)
        operations.reverse()

        # A single FILTER always fuses: PhysicalFusedPipeline is what carries
        # morsel parallelism and prune-before-mask, so a bare PhysicalFilter
        # over a large input is ~15-20x slower than the same filter fused
        # (q15's shared filter: 691 vs 44 ms; q20's filter-on-join-output:
        # 929 ms bare). Single project/limit chains keep the no-benefit
        # exemption — they have no mask/prune work to parallelize.
        if len(operations) == 1 and operations[0].op_type == "filter":
            return PhysicalFusedPipeline(
                input=base_input,
                operations=tuple(operations),
                schema=plan.output_schema,
            )
        # If only one operation and no fusion benefit, return original
        if len(operations) == 1:
            return plan

        # Check if fusion is beneficial
        # At minimum we need: Filter+Project, Filter+Limit, or Project+Limit
        has_filter = any(op.op_type == "filter" for op in operations)
        has_project = any(op.op_type == "project" for op in operations)
        has_limit = any(op.op_type == "limit" for op in operations)

        # Fusion is beneficial if we have at least two different types
        # or multiple of the same type that can be combined
        beneficial = (
            (has_filter and has_project)
            or (has_filter and has_limit)
            or (has_project and has_limit)
            or sum(1 for op in operations if op.op_type == "filter") > 1
            or sum(1 for op in operations if op.op_type == "project") > 1
        )

        if not beneficial:
            return plan

        return PhysicalFusedPipeline(
            input=base_input,
            operations=tuple(operations),
            schema=plan.output_schema,
        )


def _has_limit(plan: PhysicalPlan) -> bool:
    if isinstance(plan, PhysicalFusedPipeline):
        return any(op.op_type == "limit" for op in plan.operations)
    return isinstance(plan, PhysicalLimit)


def _keep_every_row(operations: list[FusedOperation]) -> bool:
    """Whether each operation gives a row for a row, on any batch of them."""
    return all(op.op_type == "project" and op.is_row_wise for op in operations)


# =============================================================================
# Execution Entry Point
# =============================================================================


def execute_physical_plan(
    plan: PhysicalPlan,
    *,
    strict: bool = False,
    preserve_index: bool = False,
    order_relaxed: bool = False,
    spill_config: SpillConfig | None = None,
    memory_budget: int | str | MemoryBudget | None = None,
    types: dict[str, LazyDtype] | None = None,
) -> DataFrame:
    """
    Execute a physical plan and return the result.

    Parameters
    ----------
    plan : PhysicalPlan
        The physical plan to execute.
    strict : bool
        If True, fail on backend fallbacks.
    preserve_index : bool, default False
        If True, preserve the original DataFrame index.
    order_relaxed : bool, default False
        If True, the final output row order is unspecified, so no
        operator has to put its rows back in order.
    spill_config : SpillConfig or None, default None
        Configuration for disk spilling under memory pressure.
        When enabled, intermediate results can be spilled to disk.
    memory_budget : int, str, MemoryBudget or None, default None
        The bytes the query's operators may hold (see ``collect``).
    types : dict of str to LazyDtype or None, default None
        The types that the result has for columns that the plan holds in others
        (``with_arrow_dates``).

    Returns
    -------
    DataFrame
        The execution result.
    """

    budget = MemoryBudget.from_setting(memory_budget)
    if budget is not None and spill_config is not None:
        budget.use_spill_root(spill_config.spill_dir)
    context = ExecutionContext(
        strict=strict,
        preserve_index=preserve_index,
        source_index_read=preserve_index or _resets_index(plan),
        order_relaxed=order_relaxed,
        _spill_config=spill_config,
        memory_budget=budget,
    )
    try:
        return _execute_in(plan, context, preserve_index, types or {})
    finally:
        if budget is not None and budget is not memory_budget:
            budget.close()


def _is_text(schema: Schema, name: str) -> bool:
    """Whether an Arrow dictionary in column ``name`` stands for text, not
    for a categorical."""
    dtype = schema[name].arrow_type if name in schema else None
    return dtype is None or not pa.types.is_dictionary(dtype)


def write_physical_plan(
    plan: PhysicalPlan,
    write: Callable[[DataFrame, ArrayDict, DataFrame | None], None],
    writes_to: str,
    *,
    strict: bool = False,
    memory_budget: int | str | MemoryBudget | None = None,
    types: dict[str, LazyDtype] | None = None,
) -> None:
    """Run a physical plan and hand its result to ``write`` as frames, a
    batch at a time, without the row index (``LazyFrame.sink_parquet``).
    ``writes_to``: see ``ExecutionContext``.

    Text columns that a sort carried as codes (physical/text_codes.py) are
    left out of the frame and handed over beside it, as Arrow dictionaries,
    with a frame of no rows that has all columns in their order and types.
    So are the dates that ``types`` has as objects (see ``execute_physical_plan``)."""
    budget = MemoryBudget.from_setting(memory_budget)
    context = ExecutionContext(
        strict=strict,
        source_index_read=_resets_index(plan),
        memory_budget=budget,
        writes_to=writes_to,
    )
    schema = result_schema(plan, types or {})

    def as_frame(arrays: ArrayDict) -> DataFrame:
        return arrays_to_dataframe(
            arrays,
            index_names=context.index_names,
            index_is_multi=context.index_is_multi,
            schema=schema,
            # (only read, to be written: no copies)
            materialized_output=True,
        )

    def frame(arrays: ArrayDict) -> None:
        coded = {
            name: arr
            for name, arr in arrays.items()
            if (isinstance(arr, pa.DictionaryArray) and _is_text(schema, name))
            or (
                types
                and name in types
                and not isinstance(arr, np.ndarray)
                and pa.types.is_date32(arr.type)
            )
        }
        if not coded:
            write(as_frame(arrays), {}, None)
            return
        none = {
            name: as_text(arr[:0])
            if name in coded and isinstance(arr, pa.DictionaryArray)
            else arr[:0]
            for name, arr in arrays.items()
        }
        rest = {name: arr for name, arr in arrays.items() if name not in coded}
        write(as_frame(rest), coded, as_frame(none))

    written = []

    def counted(arrays: ArrayDict) -> None:
        written.append(True)
        frame(arrays)

    try:
        write_as_pipelines(plan, context, counted)
        if not written:
            # no rows: the columns still have their types
            frame(empty_schema_arrays(plan.output_schema))
    finally:
        if budget is not None and budget is not memory_budget:
            budget.close()


def _execute_in(
    plan: PhysicalPlan,
    context: ExecutionContext,
    preserve_index: bool,
    types: dict[str, LazyDtype],
) -> DataFrame:

    # Execute through the pipeline engine (lazy_dev/docs/ENGINE_DESIGN.md, M1):
    # the plan compiles to an explicit pipeline graph; every node still
    # runs its own execute(), so behavior is identical to the previous
    # direct recursion.

    arrays = execute_as_pipelines(plan, context)

    # Convert ArrayDict back to DataFrame with proper index
    # Reconstruct index if preserve_index=True OR user explicitly called set_index()
    should_reconstruct_index = preserve_index or context.user_set_index
    # Pipeline breakers materialize their output columns with a fresh
    # take/aggregate, so the result can be assembled without the
    # block-consolidation copy. (Rows that all stay in place are handed
    # through; these columns are found by their memory.)
    materialized_output = isinstance(
        plan,
        (
            PhysicalSort,
            PhysicalHashAggregate,
            PhysicalDistinct,
            PhysicalTopK,
            PhysicalHashJoin,
            PhysicalJoinChain,
        ),
    ) or (
        # several inputs: every NumPy column is a fresh np.concatenate
        isinstance(plan, PhysicalConcat) and len(plan.inputs) > 1
    )
    return arrays_to_dataframe(
        arrays,
        index_names=context.index_names,
        index_is_multi=context.index_is_multi,
        preserve_index=should_reconstruct_index,
        schema=result_schema(plan, types),
        materialized_output=materialized_output,
        own_memory=_reads_files_once(plan),
        sources=_source_frames(plan) if materialized_output else (),
    )


def result_schema(plan: PhysicalPlan, types: dict[str, LazyDtype]) -> Schema:
    """The types of the result of ``plan``, some of them given by ``types``."""
    schema = plan.output_schema
    if not types:
        return schema
    return dataclasses.replace(schema, fields={**schema.fields, **types})


def _source_frames(plan: PhysicalPlan) -> Iterator[DataFrame]:
    """The frames in memory that ``plan`` reads."""
    if isinstance(plan, PhysicalScan):
        yield plan.df
    elif isinstance(plan, PhysicalCachedSubplan):
        yield from _source_frames(plan.inner)
    for child in plan.children():
        yield from _source_frames(child)


def _reads_files_once(plan: PhysicalPlan) -> bool:
    """Whether every column under ``plan`` is this query's own: read from a
    file, by one reader."""
    if isinstance(plan, (PhysicalScan, PhysicalCachedSubplan)):
        return False
    if isinstance(plan, PhysicalParquetScan) and plan.shared is not None:
        return False
    return all(_reads_files_once(child) for child in plan.children())


def _sets_index(plan: LogicalPlan) -> bool:
    """Whether ``plan`` has a set_index."""
    seen: set[int] = set()
    stack = [plan]
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, SetIndex):
            return True
        stack.extend(node.children())
    return False


def _resets_index(plan: PhysicalPlan) -> bool:
    """Whether a reset_index in ``plan`` (shared subplans included) turns
    an index into a column."""
    seen: set[int] = set()
    stack = [plan]
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, PhysicalResetIndex):
            return True
        if isinstance(node, PhysicalCachedSubplan):
            stack.append(node.inner)
        stack.extend(node.children())
    return False


def _mark_chain_prefilters(plan: PhysicalPlan) -> None:
    """Hand a fused pipeline's leading row-wise filter to the join chain
    right below it (``PhysicalJoinChain.prefilter``)."""

    seen: set[int] = set()
    stack = [plan]
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        stack.extend(node.children())
        if not isinstance(node, PhysicalFusedPipeline):
            continue
        chain = node.input
        if not isinstance(chain, PhysicalJoinChain) or chain.prefilter is not None:
            continue
        first = node.operations[0] if node.operations else None
        if first is None or first.op_type != "filter" or first.predicate is None:
            continue
        pred = first.predicate
        if not is_row_wise(pred._ir):
            continue
        if not get_referenced_columns(pred) <= set(chain.schema.names):
            continue
        node.input = dataclasses.replace(chain, prefilter=pred)


# An aggregate right above a join chain names the chain's outputs (off: the
# chain gathers every column).
_AGGREGATE_CHAIN_OUTPUTS = True


def _mark_chain_outputs(plan: PhysicalPlan) -> None:
    """Tell a join chain which columns the projection right above it reads
    (``PhysicalJoinChain.outputs``), so its final gather skips the others.
    Applies under a ``PhysicalProject``, or a fused pipeline whose
    operations reach a projection (filters before it add their columns);
    any other consumer keeps every column."""

    seen: set[int] = set()
    stack = [plan]
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        stack.extend(node.children())
        chain = getattr(node, "input", None)
        owner: Any = node  # whichever node reads the chain as its ``input``
        if isinstance(node, PhysicalHashAggregate) and isinstance(
            chain, PhysicalMaterialize
        ):
            # an aggregate right above the chain reads its keys and inputs
            owner, chain = chain, chain.input
        if not isinstance(chain, PhysicalJoinChain) or chain.outputs is not None:
            continue
        needed: set[str] = set()
        if isinstance(node, PhysicalHashAggregate):
            if not _AGGREGATE_CHAIN_OUTPUTS or not node.group_by:
                continue
            for e in (*node.group_by, *node.agg_exprs):
                needed |= get_referenced_columns(e)
            needed |= set(node.dependent_keys or ())
        elif isinstance(node, PhysicalProject):
            for e in node.exprs:
                needed |= get_referenced_columns(e)
        elif isinstance(node, PhysicalFusedPipeline):
            projected = False
            for op in node.operations:
                if op.op_type == "filter" and op.predicate is not None:
                    needed |= get_referenced_columns(op.predicate)
                elif op.op_type == "project" and op.exprs:
                    for e in op.exprs:
                        needed |= get_referenced_columns(e)
                    projected = True
                    break
                else:
                    break
            if not projected:
                continue
        else:
            continue
        if chain.prefilter is not None:
            needed |= get_referenced_columns(chain.prefilter)
        if not needed or not needed <= set(chain.schema.names):
            continue
        owner.input = dataclasses.replace(chain, outputs=frozenset(needed))


# A filter on a distinct count right above its aggregate runs inside the
# aggregate (off: the aggregate emits every group and the filter follows).
_GROUP_FILTERS = True


def _group_filter(node: PhysicalPlan) -> PhysicalPlan:
    """The aggregate with the filter of fused pipeline ``node`` moved into
    it (``PhysicalHashAggregate.having``), under what is left of the
    pipeline; ``node`` itself when the shape does not apply: a pipeline
    right above an aggregate of one key and one ``n_unique``, opening with
    a comparison of that count with an integer, or above one that takes its keys
    from their tables, opening with a condition on the aggregates."""
    if not (
        isinstance(node, PhysicalFusedPipeline)
        and isinstance(node.input, PhysicalHashAggregate)
        and node.operations
        and node.operations[0].op_type == "filter"
        and node.operations[0].predicate is not None
        and not node.defer_selection
        and not (node.shared_selection and len(node.operations) > 1)
    ):
        # (``chain_selection``, a join chain taking the filter's kept rows
        # in place of gathered columns, has nothing left to save: the
        # aggregate writes the kept groups only)
        return node
    agg = node.input
    test = node.operations[0].filter_ir
    if agg.table_keys and agg.having is None:
        outputs = {extract_output_name(e) for e in agg.agg_exprs}
        if not is_row_wise(test) or not get_referenced_columns(Expr(test)) <= outputs:
            return node
        return _with_group_filter(node, agg)
    if (
        node.shared_selection
        or agg.having is not None
        or len(agg.group_by) != 1
        or len(agg.agg_exprs) != 1
        or agg.dependent_keys
        or agg.deferred_keys
        or agg.coded_keys
    ):
        return node

    out_name = extract_output_name(agg.agg_exprs[0])
    agg_ir = agg.agg_exprs[0]._ir
    if isinstance(agg_ir, Alias):
        agg_ir = agg_ir.arg
    if not (
        isinstance(agg_ir, Call)
        and agg_ir.is_aggregate
        and agg_ir.function in _CODED_DISTINCT_AGGS
        and isinstance(test, Call)
        and test.function in _HAVING_OPS
        and not test.kwargs
        and len(test.args) == 2
        and isinstance(test.args[0], FieldRef)
        and test.args[0].name == out_name
        and isinstance(test.args[1], IRLiteral)
        and type(test.args[1].value) is int
    ):
        return node
    return _with_group_filter(node, agg)


def _with_group_filter(
    node: PhysicalFusedPipeline, agg: PhysicalHashAggregate
) -> PhysicalPlan:
    filtered = dataclasses.replace(agg, having=node.operations[0].predicate)
    rest = node.operations[1:]
    if not rest:
        return filtered
    return dataclasses.replace(node, input=filtered, operations=rest)


def _below_selection_of_keys(node: PhysicalPlan) -> PhysicalPlan:
    """The aggregate below a pipeline that only drops the aggregates' outputs, or else
    ``node``."""
    if not (
        isinstance(node, PhysicalFusedPipeline)
        and isinstance(node.input, PhysicalHashAggregate)
        and [op.op_type for op in node.operations] == ["project"]
        and not node.defer_selection
        and not node.shared_selection
    ):
        return node
    keys = [extract_output_name(key) for key in node.input.group_by]
    columns = [renamed_column(e) for e in node.operations[0].projection]
    return node.input if columns == [(key, key) for key in keys] else node


def _push_group_filters(plan: PhysicalPlan) -> PhysicalPlan:
    """Move a filter on a distinct count into the aggregate below it
    (``_group_filter``), and tell such an aggregate that builds a side of a
    join chain when the chain reads only its key
    (``PhysicalHashAggregate.keys_only``): it then writes one key per kept
    group and nothing else (TPC-H q21: two aggregates of one group per
    order that only say which orders stay)."""
    if not _GROUP_FILTERS:
        return plan

    def rewrite(node: PhysicalPlan) -> PhysicalPlan:
        node = _group_filter(with_rewritten_children(node, rewrite))
        if (
            not isinstance(node, PhysicalJoinChain)
            or node.outputs is None
            or node.projection
            or node.partial is not None
        ):
            return node
        read = set(node.outputs) | set(node.deferred) | set(node.coded)
        if node.prefilter is not None:
            read |= get_referenced_columns(node.prefilter)
        for step in node.steps:
            for names in (step.on, step.left_on, step.right_on):
                read |= set(names or ())
        bases = []
        for base in node.bases:
            agg = _below_selection_of_keys(_unwrap_materialize(base))
            if (
                isinstance(agg, PhysicalHashAggregate)
                and agg.having is not None
                and not agg.keys_only
                and not ({extract_output_name(e) for e in agg.agg_exprs} & read)
            ):
                agg = dataclasses.replace(agg, keys_only=True)
                base = (
                    dataclasses.replace(base, input=agg)
                    if isinstance(base, PhysicalMaterialize)
                    else agg
                )
            bases.append(base)
        if all(n is o for n, o in zip(bases, node.bases, strict=True)):
            return node
        return dataclasses.replace(node, bases=tuple(bases))

    return rewrite(plan)


# Numbers of the join chains that hand something to the aggregate above them
_CHAINS = itertools.count(1)


def _mark_deferred_key_gathers(plan: PhysicalPlan) -> None:
    """Gather an aggregate's dependent keys after grouping: for each
    ``HashAggregate(dependent_keys) <- Materialize [<- Project] <- JoinChain``
    whose project (if any) passes those keys through unchanged, the chain leaves
    them ungathered and the aggregate takes them at each group's first row
    (q10: six customer/nation strings for 37k groups, not 115k rows)."""

    seen: set[int] = set()
    stack = [plan]
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        stack.extend(node.children())
        if not (isinstance(node, PhysicalHashAggregate) and node.dependent_keys):
            continue
        mat = node.input
        if not isinstance(mat, PhysicalMaterialize):
            continue
        proj = mat.input
        deps = set(node.dependent_keys)
        if any(get_referenced_columns(e) & deps for e in node.agg_exprs):
            continue
        if isinstance(proj, PhysicalJoinChain):
            # no projection in between
            if not proj.deferred and deps <= set(proj.schema.names):
                node.chain_number = next(_CHAINS)
                mat.input = dataclasses.replace(
                    proj, deferred=tuple(node.dependent_keys), number=node.chain_number
                )
                node.deferred_keys = True
            continue
        if not isinstance(proj, PhysicalProject):
            continue
        chain = proj.input
        if not isinstance(chain, PhysicalJoinChain) or chain.deferred:
            continue
        passthrough = {
            e._ir.name
            for e in proj.exprs
            if isinstance(e._ir, FieldRef) and e._ir.name in deps
        }
        if passthrough != deps or not deps <= set(chain.schema.names):
            continue
        # every other projection must not read the deferred columns
        rest = [
            e
            for e in proj.exprs
            if not (isinstance(e._ir, FieldRef) and e._ir.name in deps)
        ]
        if any(get_referenced_columns(e) & deps for e in rest):
            continue
        node.chain_number = next(_CHAINS)
        mat.input = dataclasses.replace(
            proj,
            input=dataclasses.replace(
                chain, deferred=tuple(node.dependent_keys), number=node.chain_number
            ),
            exprs=tuple(rest),
            schema=Schema(
                {n: t for n, t in proj.schema.fields.items() if n not in deps}
            ),
        )
        node.deferred_keys = True


def _mark_coded_key_gathers(plan: PhysicalPlan) -> None:
    """Let a join chain hand string group keys to the aggregate above as
    int codes: for ``HashAggregate <- Materialize [<- projections] <-
    JoinChain``, a group key that is a chain column passed through the
    projections untouched (plain or renamed), and read by nothing else on
    the way, is listed in ``PhysicalJoinChain.coded`` and
    ``PhysicalHashAggregate.coded_keys``. Whether a column is actually
    coded is decided at run time (a string gathered for many more rows
    than its base has)."""

    def source_of(name: str, exprs: tuple[Expr, ...]) -> str | None:
        """The input column ``name`` passes through from, if no other
        expression of this projection reads that column."""
        src = None
        for e in exprs:
            ir = e._ir
            inner = ir.arg if isinstance(ir, Alias) else ir
            if extract_output_name(e) == name:
                if not isinstance(inner, FieldRef):
                    return None
                src = inner.name
        if src is None:
            return None
        for e in exprs:
            ir = e._ir
            inner = ir.arg if isinstance(ir, Alias) else ir
            passthrough = isinstance(inner, FieldRef) and inner.name == src
            if passthrough and extract_output_name(e) == name:
                continue
            if src in get_referenced_columns(e):
                return None
        return src

    seen: set[int] = set()
    stack = [plan]
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        stack.extend(node.children())
        if not (isinstance(node, PhysicalHashAggregate) and node.group_by):
            continue
        if node.coded_keys or not all(
            isinstance(e._ir, FieldRef) for e in node.group_by
        ):
            continue
        mat = node.input
        below = mat.input if isinstance(mat, PhysicalMaterialize) else None
        projections: list[Any] = []  # top-down
        chain: PhysicalPlan | None
        if isinstance(below, PhysicalProject):
            projections, chain = [below.exprs], below.input
        elif isinstance(below, PhysicalFusedPipeline):
            if not all(op.op_type == "project" for op in below.operations):
                continue
            projections = [op.exprs for op in reversed(below.operations)]
            chain = below.input
        else:
            chain = below
        if not isinstance(chain, PhysicalJoinChain) or chain.coded:
            continue
        chain_names = set(chain.schema.names)
        read_by_aggs: set[str] = set()
        for e in node.agg_exprs:
            read_by_aggs |= get_referenced_columns(e)
        blocked = set(chain.deferred) | set(node.dependent_keys)
        if chain.prefilter is not None:
            blocked |= get_referenced_columns(chain.prefilter)
        pairs = []
        for e in node.group_by:
            assert isinstance(e._ir, FieldRef)
            key = e._ir.name
            if key in read_by_aggs:
                continue
            src: str | None = key
            for exprs in projections:
                if src is None:
                    break
                src = source_of(src, exprs)
            if src is not None and src in chain_names and src not in blocked:
                pairs.append((key, src))
        if len({src for _, src in pairs}) != len(pairs) or not pairs:
            continue
        chain.coded = tuple(src for _, src in pairs)
        node.coded_keys = tuple(pairs)
        if not chain.number:
            chain.number = next(_CHAINS)
        node.chain_number = chain.number


def _mark_chain_projections(plan: PhysicalPlan) -> None:
    """Tell a join chain the projections of the consumer right above it
    (``PhysicalJoinChain.projection``), so a chain run as morsel pipelines
    can compute them inside its morsels. Runs after every other pass that
    rewrites a chain or its consumer."""

    seen: set[int] = set()
    stack = [plan]
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        stack.extend(node.children())
        chain = getattr(node, "input", None)
        if not isinstance(chain, PhysicalJoinChain) or chain.projection:
            continue
        levels = projection_levels(node)
        if levels is not None:
            consumer: Any = node
            consumer.input = dataclasses.replace(chain, projection=levels)


def _mark_table_keys(plan: PhysicalPlan) -> None:
    """Tell a join chain whose projection is read only by a grouped aggregate which
    of the outputs it groups by (``PhysicalJoinChain.group_keys``). Runs after
    ``_mark_chain_partials``."""
    parents = _parent_counts(plan)
    for node, _ in parents.values():
        if not isinstance(node, PhysicalHashAggregate) or not node.group_by:
            continue
        if node.dependent_keys or not all(
            isinstance(e._ir, FieldRef) for e in node.group_by
        ):
            continue
        consumer: Any = node.input
        while isinstance(consumer, PhysicalMaterialize):
            if parents[id(consumer)][1] != 1:
                break
            consumer = consumer.input
        chain = getattr(consumer, "input", None)
        if (
            not isinstance(chain, PhysicalJoinChain)
            or not chain.projection
            or chain.partial is not None
            or chain.deferred
            or parents[id(consumer)][1] != 1
            or parents[id(chain)][1] != 1
        ):
            continue
        names = [extract_output_name(e) for e in node.group_by]
        # (counting a key counts the rows of the group: no group has a missing one)
        read = {
            name
            for e in node.agg_exprs
            if counted_column(e._ir) not in names
            for name in get_referenced_columns(e)
        }
        keys = tuple(name for name in names if name not in read)
        if len(keys) < 2 and not any(_may_be_dates(consumer, k) for k in keys):
            continue
        if not chain.number:
            chain.number = next(_CHAINS)
        chain.group_keys = keys
        node.table_keys = True
        node.chain_number = chain.number


def _may_be_dates(plan: PhysicalPlan, name: str) -> bool:
    """Whether the output ``name`` of ``plan`` may be a column of Python dates."""
    schema = plan.output_schema
    planned = None if schema is None else schema.fields.get(name)
    return planned is not None and planned.numpy_dtype == object


def _parent_counts(plan: PhysicalPlan) -> dict[int, tuple[PhysicalPlan, int]]:
    """The nodes of ``plan`` by id, each with how many others read it."""
    found: dict[int, tuple[PhysicalPlan, int]] = {id(plan): (plan, 0)}
    stack = [plan]
    while stack:
        for child in stack.pop().children():
            _, count = found.get(id(child), (child, 0))
            if not count:
                stack.append(child)
            found[id(child)] = child, count + 1
    return found


def _mark_chain_partials(plan: PhysicalPlan) -> None:
    """Tell a join chain whose projection (``PhysicalJoinChain.projection``)
    is read only by a grouped aggregate made of sums, or by one without keys, to
    reduce its morsels for that aggregate (``PhysicalJoinChain.partial``). Runs after
    ``_mark_chain_projections``."""

    parents = _parent_counts(plan)
    for node, _ in parents.values():
        if not isinstance(node, PhysicalHashAggregate):
            continue
        owner: Any = node
        while isinstance(owner.input, PhysicalMaterialize):
            if parents[id(owner.input)][1] != 1:
                break
            owner = owner.input
        consumer: Any = owner.input
        chain = getattr(consumer, "input", None)
        totals = MorselTotals.of(node)
        if totals is not None and isinstance(consumer, PhysicalJoinChain):
            # an aggregate without keys right above the joins
            if parents[id(consumer)][1] == 1 and not consumer.deferred:
                owner.input = dataclasses.replace(
                    consumer,
                    projection=(tuple(map(col, totals.columns)),),
                    picks=True,
                    partial=totals,
                )
                node.totals = totals
            continue
        if (
            not isinstance(chain, PhysicalJoinChain)
            or not chain.projection
            or chain.partial is not None
            or chain.deferred
            or parents[id(consumer)][1] != 1
            or parents[id(chain)][1] != 1
        ):
            continue
        spec = totals or partial_sums(node)
        if spec is not None:
            consumer.input = dataclasses.replace(chain, partial=spec)
            node.totals = totals


def _can_select_for_chain(fused: PhysicalFusedPipeline) -> bool:
    """Filters, then at most a projection of plain columns under their own
    names: the output is the input's columns at the rows kept. Every filter
    after the first must be row-wise, since it is evaluated on all rows."""

    ops = fused.operations
    if not ops or ops[0].op_type != "filter" or fused.defer_selection:
        return False
    n_filters = 0
    for op in ops:
        if op.op_type != "filter":
            break
        assert op.predicate is not None
        if n_filters and not runs_on_dropped_rows(
            op.predicate._ir, fused.input.output_schema
        ):
            return False
        n_filters += 1
    rest = ops[n_filters:]
    if not rest:
        return True
    if len(rest) > 1 or rest[0].op_type != "project" or not rest[0].exprs:
        return False
    return all(
        isinstance(e._ir, FieldRef) and e._ir.name == extract_output_name(e)
        for e in rest[0].exprs
    )


# Shared filters hand their consumers the kept rows (off: gathered columns).
_SHARED_SELECTION = True


def _mark_shared_selection(inner: PhysicalPlan) -> None:
    """A filter several consumers share hands over its kept rows too
    (``shared_selection``): a join chain or an aggregate over a sorted key
    reads the columns in place, and ``PhysicalCachedSubplan.execute``
    gathers them once for any other consumer."""
    if (
        _SHARED_SELECTION
        and isinstance(inner, PhysicalFusedPipeline)
        and not inner.chain_selection
        and _can_select_for_chain(inner)
    ):
        inner.chain_selection = True
        inner.shared_selection = True


def _mark_chain_selections(plan: PhysicalPlan) -> None:
    """Let a filter that feeds a join chain directly hand over its kept
    rows instead of gathered columns (``chain_selection``): the chain
    gathers the join key only and each payload column once, after the
    joins."""
    seen: set[int] = set()
    stack = [plan]
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        stack.extend(node.children())
        if isinstance(node, PhysicalJoinChain):
            for base in node.bases:
                if isinstance(base, PhysicalMaterialize):
                    # a pass-through over an already materialized input
                    base = base.input
                if isinstance(base, PhysicalFusedPipeline) and (
                    _can_select_for_chain(base)
                ):
                    base.chain_selection = True
        elif isinstance(node, PhysicalFusedJoinAgg):
            # The fused join-aggregate takes selections too. Its fallback
            # plan shares these inputs and cannot, so the node gets copies
            # of its own to mark.
            for side in ("left", "right"):
                base = getattr(node, side)
                wrapper = None
                if isinstance(base, PhysicalMaterialize):
                    wrapper, base = base, base.input
                if isinstance(base, PhysicalFusedPipeline) and (
                    _can_select_for_chain(base)
                ):
                    marked = dataclasses.replace(base)
                    marked.chain_selection = True
                    selecting: PhysicalPlan = marked
                    if wrapper is not None:
                        selecting = dataclasses.replace(wrapper, input=marked)
                    setattr(node, side, selecting)


def _can_defer_selection(fused: Any) -> bool:
    """A filter's mask may travel past the rest of the pipeline only when
    every projection (and later predicate) after the first filter is
    row-wise: a deferred filter evaluates those on the unselected rows
    too, which changes order-, window- or whole-input-dependent results
    (shift, ``x - x.mean()``). Nor may a dropped row make one fail."""

    ops = fused.operations
    if any(op.op_type == "limit" for op in ops):
        return False
    filtered = False
    schema = fused.input.output_schema
    for op in ops:
        if op.op_type == "filter":
            if filtered and not runs_on_dropped_rows(op.predicate._ir, schema):
                return False
            filtered = True
        elif op.op_type == "project":
            if filtered and not all(
                runs_on_dropped_rows(e._ir, schema) for e in op.exprs
            ):
                return False
            schema = projected_schema(op.exprs, schema)
    return filtered


def _mark_deferred_selections(plan: PhysicalPlan) -> None:
    """Let a filter feeding a grouped aggregate pass its row mask through
    instead of gathering the kept rows: set ``defer_selection`` on each
    ``HashAggregate <- Materialize <- FusedPipeline`` whose pipeline filters
    and has no limit. The aggregate's coded group-by drops unselected rows
    itself (and any other path gathers them first)."""
    seen: set[int] = set()
    stack = [plan]
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, PhysicalHashAggregate) and (
            node.group_by or _only_counts(node)
        ):
            mat = node.input
            fused = mat.input if isinstance(mat, PhysicalMaterialize) else None
            if isinstance(fused, PhysicalFusedPipeline):
                if _can_defer_selection(fused):
                    fused.defer_selection = True
                    fused.selection_reads = frozenset(
                        {extract_output_name(k) for k in node.group_by}
                        | {
                            c
                            for e in (*node.group_by, *node.agg_exprs)
                            for c in get_referenced_columns(e)
                        }
                    )
                    # a whole-input count of rows that may not be missing
                    # counts the mask: no gather, no row numbers
                    fused.defer_sparse_selection = not node.group_by or (
                        _groups_text_in_place(fused, node)
                    )
                    if fused.defer_sparse_selection and node.group_by:
                        fused.blanked_text = _blanked_text_keys(fused, node)
        stack.extend(node.children())
        if isinstance(node, PhysicalFusedFilterAgg):
            # the plan it runs when its single pass does not apply
            stack.append(node.fallback)


def _blanked_text_keys(
    fused: PhysicalFusedPipeline, aggregate: PhysicalHashAggregate
) -> frozenset[str]:
    """Group keys made by the pipeline's last operation, a projection, as
    ``when(cond).then(text).otherwise("")`` with ``cond`` row-wise and read
    by nothing else: the pipeline may hand them on unbuilt
    (``PhysicalFusedPipeline.blanked_text``)."""
    if not fused.operations or fused.operations[-1].op_type != "project":
        return frozenset()
    keys = {extract_output_name(k) for k in aggregate.group_by}
    read = {
        name for expr in aggregate.agg_exprs for name in get_referenced_columns(expr)
    }
    found = set()
    for expr in fused.operations[-1].exprs or ():
        name = extract_output_name(expr)
        parts = blanked_text_parts(expr._ir)
        if (
            parts is not None
            and name in keys
            and name not in read
            and is_row_wise(parts[0])
        ):
            found.add(name)
    return frozenset(found)


def _only_counts(aggregate: PhysicalHashAggregate) -> bool:
    """Whether every output of ``aggregate`` is ``count`` of a column."""
    return bool(aggregate.agg_exprs) and all(
        counted_column(expr._ir) is not None for expr in aggregate.agg_exprs
    )


def _groups_text_in_place(
    fused: PhysicalFusedPipeline, aggregate: PhysicalHashAggregate
) -> bool:
    """Whether a deferred filter may hand on a sparse mask too: the
    aggregate groups by a text column and everything after the first filter
    is a filter, plain columns (renamed or not) or a constant (a row count
    of captured code counts one), so the unselected rows cost the pipeline
    nothing (the aggregate hashes the kept strings in place). Group keys of
    the last projection may also be ``when(cond).then(text).otherwise("")``
    (``_blanked_text_keys``)."""
    filtered = False
    blankable = _blanked_text_keys(fused, aggregate)
    last = len(fused.operations) - 1
    for i, op in enumerate(fused.operations):
        if op.op_type == "filter":
            filtered = True
        elif filtered and op.op_type == "project":
            for e in op.exprs or ():
                node = e._ir.arg if isinstance(e._ir, Alias) else e._ir
                if renamed_column(e) is not None or isinstance(node, IRLiteral):
                    continue
                if i == last and extract_output_name(e) in blankable:
                    continue
                return False
    schema = fused.schema
    if schema is None:
        return False
    for key in aggregate.group_by:
        dtype = schema.fields.get(extract_output_name(key))
        if dtype is not None and dtype.is_string():
            return True
    return False


def _below_picked_columns(plan: PhysicalPlan) -> PhysicalPlan:
    """``plan`` without steps on top that only leave out columns."""
    while True:
        if isinstance(plan, PhysicalProject):
            if not all(isinstance(expr._ir, FieldRef) for expr in plan.exprs):
                return plan
        elif not isinstance(plan, PhysicalMaterialize):
            return plan
        plan = plan.input


def _hand_top_to_aggregate(
    plan: PhysicalPlan, by: list[str], descending: bool, k: int
) -> None:
    """Tell a group-by under a top-k which groups survive it
    (``PhysicalHashAggregate.top_groups``): the first of ``by`` is one of its
    aggregates, the others are group keys, in ascending order. Or under a limit
    (nothing in ``by``). Through projections that keep the columns of ``by``
    and read no other rows, and not through a filter of the groups
    (``having``) or onto a group key alone."""
    while by:
        if isinstance(plan, PhysicalProject):
            steps = [plan.exprs]
        elif isinstance(plan, PhysicalFusedPipeline):
            steps = [op.exprs or () for op in reversed(plan.operations)]
        else:
            break
        for exprs in steps:  # (a filter or limit has none)
            read: dict[str, str | None] = {}
            for expr in exprs:
                node = expr._ir.arg if isinstance(expr._ir, Alias) else expr._ir
                if isinstance(node, FieldRef):
                    read[extract_output_name(expr)] = node.name
                elif isinstance(node, IRLiteral):
                    read[extract_output_name(expr)] = None  # settles no tie
                elif not is_row_wise(node):
                    return
            if not read.keys() >= set(by):
                return
            if read[by[0]] is None:
                return
            by = [name for name in map(read.get, by) if name is not None]
        plan = plan.input
    if not isinstance(plan, PhysicalHashAggregate) or plan.having is not None:
        return
    first = by[0] if by else None
    if first is not None and first not in map(extract_output_name, plan.agg_exprs):
        return
    keys = {extract_output_name(e) for e in plan.group_by}
    ties = tuple(itertools.takewhile(keys.__contains__, by[1:]))
    if len(by) > 1 and not ties:
        return
    plan.top_groups = TopGroups(first, descending, k, ties)


def _mark_rows_dropped_above(plan: PhysicalPlan) -> None:
    """Tell a Parquet scan under a top-k (through projections and filters)
    that most of its rows are dropped above it, so its columns the predicate
    does not read may be read late (``PhysicalParquetScan.top_k_above``)."""
    while isinstance(plan, (PhysicalProject, PhysicalFilter)):
        plan = plan.input
    if isinstance(plan, PhysicalParquetScan):
        plan.top_k_above = True
