"""The operators for an optimized logical plan."""

from __future__ import annotations

import dataclasses
from dataclasses import replace
from typing import (
    TYPE_CHECKING,
)

import numpy as np
import pyarrow as pa

from pandas.lazy.expr import (
    Expr,
    col,
    extract_output_name,
)
from pandas.lazy.ir import (
    FieldRef,
)
from pandas.lazy.optimize.fd import dependent_group_keys
from pandas.lazy.optimize.row_order import nodes_in_any_order
from pandas.lazy.optimize.utils import (
    get_referenced_columns,
    reads_no_star,
)
from pandas.lazy.physical.base import (
    PhysicalMaterialize,
    PhysicalPlan,
)
from pandas.lazy.physical.distinct.distinct import PhysicalDistinct
from pandas.lazy.physical.groupby.aggregate import PhysicalHashAggregate
from pandas.lazy.physical.join.hash_join import PhysicalHashJoin
from pandas.lazy.physical.limit import (
    PhysicalGroupByHead,
    PhysicalLimit,
)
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
from pandas.lazy.physical.scan.csv import PhysicalCSVScan
from pandas.lazy.physical.scan.first_rows import (
    MOST_ROWS,
    FirstRows,
)
from pandas.lazy.physical.scan.footer_agg import (
    PhysicalFooterAggregate,
    footer_specs,
)
from pandas.lazy.physical.scan.frame import PhysicalScan
from pandas.lazy.physical.scan.parquet import PhysicalParquetScan
from pandas.lazy.physical.scan.shared_reads import share_reads
from pandas.lazy.physical.sort.sort import PhysicalSort
from pandas.lazy.physical.sort.top_k import PhysicalTopK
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
from pandas.lazy.planning.fusion import (
    collapse_join_chains,
    fuse_filter_aggregates,
    fuse_join_aggregates,
    fuse_operators,
)
from pandas.lazy.planning.group_filters import push_group_filters
from pandas.lazy.planning.join_chains import (
    mark_chain_outputs,
    mark_chain_partials,
    mark_chain_prefilters,
    mark_chain_projections,
    mark_chain_selections,
    mark_coded_key_gathers,
    mark_deferred_key_gathers,
    mark_shared_selection,
    mark_table_keys,
)
from pandas.lazy.planning.kept_rows import (
    hand_top_to_aggregate,
    mark_deferred_selections,
    mark_rows_dropped_above,
)
from pandas.lazy.planning.one_read import filters_after_one_read
from pandas.lazy.planning.repeated_subplans import share_repeats
from pandas.lazy.planning.shared_right_sides import sides_for_rows_left
from pandas.lazy.planning.totals_in_one import totals_in_one
from pandas.lazy.walk import (
    each_node,
    reader_counts,
)

if TYPE_CHECKING:
    import pandas as pd
    from pandas.lazy.backends.budget import MemoryBudget
    from pandas.lazy.types import (
        LazyDtype,
        Schema,
    )


# =============================================================================
# Physical Planner
# =============================================================================


def _first_of_each_key(node: GroupByHead, keys: tuple[str, ...]) -> Distinct | None:
    """``head(1)`` of groups as a distinct by the keys, which need not hold its input
    whole: of the rows whose keys are not missing, the first of each key. None for keys
    that a distinct does not tell apart as a group-by does (floats, categories, Python
    objects)."""
    if node.n != 1:
        return None
    fields = node.input.resolve_schema().fields
    there = None
    for name in keys:
        dtype = fields[name]
        if dtype.categorical is not None or not (
            dtype.is_string()
            or dtype.is_boolean()
            or dtype.is_datetime()
            or _is_whole_number(dtype)
        ):
            return None
        if dtype.nullable or dtype.is_datetime():  # (NaT)
            test = col(name).is_not_null()
            there = test if there is None else there & test
    rows = node.input if there is None else Filter(node.input, there)
    return Distinct(rows, keys)


def _is_whole_number(dtype: LazyDtype) -> bool:
    if dtype.arrow_type is not None:
        return pa.types.is_integer(dtype.arrow_type)
    return dtype.numpy_dtype is not None and np.dtype(dtype.numpy_dtype).kind in "iu"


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
    a backend: the storage of a step's columns (NumPy or Arrow) decides its
    path when it runs, and a column comes out in the storage it has
    (lazy_dev/docs/STORAGE_DECIDES.md lists where a step copies values).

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
        memory_budget: int | str | MemoryBudget | None = None,
        preserve_index: bool = False,
    ) -> None:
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
        if not self.preserve_index:  # (a pass may change what the rows are called)
            logical_plan = totals_in_one(logical_plan)
            logical_plan = share_repeats(
                logical_plan, with_semi_joins=self.memory_budget is None
            )
            if self.memory_budget is None:  # (it holds the rows that are left)
                logical_plan = sides_for_rows_left(logical_plan)
        logical_plan = filters_after_one_read(
            logical_plan, self._parquet_scan, self.memory_budget
        )
        # Common-subplan detection: LazyFrame reuse makes the logical plan a
        # DAG (preserved through optimization by PlanVisitor's visit memo);
        # shared non-source subtrees can be planned once and wrapped in an
        # execute-once PhysicalCachedSubplan.
        self._shared_ids = _shared_subplans(logical_plan)
        self._shared_wrappers: dict[int, PhysicalCachedSubplan] = {}
        # (an index shows the order of the rows that it was made of)
        self._in_any_order = (
            nodes_in_any_order(logical_plan)
            if self._shared_ids and not self.preserve_index
            else set()
        )
        self._parquet_scans = []
        self._index_seen = self.preserve_index or any(
            isinstance(node, SetIndex) for node in each_node(logical_plan)
        )

        physical_plan = self._plan_recursive(logical_plan)
        share_reads(self._parquet_scans)

        physical_plan = self._finished(physical_plan, enable_fusion)
        # (a PhysicalCachedSubplan has no children, being a source for the pipeline
        # compiler, so none of the steps above saw what is in it)
        for wrapper in self._shared_wrappers.values():
            wrapper.inner = self._finished(wrapper.inner, enable_fusion, shared=True)
        return physical_plan

    def _finished(
        self, plan: PhysicalPlan, enable_fusion: bool, shared: bool = False
    ) -> PhysicalPlan:
        """``plan`` with operators put together and told of each other. ``shared``: its
        result has several readers. The order matters: each step looks for what the
        ones before it leave."""
        if enable_fusion:
            plan = fuse_operators(plan)
        plan = collapse_join_chains(plan, self.memory_budget)
        plan = fuse_filter_aggregates(plan)
        plan = fuse_join_aggregates(plan)
        plan = collapse_join_chains(plan, self.memory_budget, alone=True)
        mark_deferred_selections(plan)
        mark_deferred_key_gathers(plan)
        mark_chain_prefilters(plan)
        mark_chain_outputs(plan)
        mark_chain_selections(plan)
        if shared:
            mark_shared_selection(plan)
        mark_coded_key_gathers(plan)
        mark_chain_projections(plan)
        mark_chain_partials(plan)
        mark_table_keys(plan)
        return push_group_filters(plan)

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
                    inner=inner,
                    key=nid,
                    schema=logical_plan.resolve_schema(),
                    any_order=nid in self._in_any_order,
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

    def _plan_parquet_scan(
        self, node: ParquetSource, tested: Schema | None = None
    ) -> PhysicalParquetScan:
        """Plan a ParquetSource. ``tested``: its columns with those that only its
        predicate reads, if ``node`` is without these."""
        scan = replace(self._parquet_scan(node), tested=tested)
        self._parquet_scans.append(scan)
        return scan

    @staticmethod
    def _parquet_scan(node: ParquetSource) -> PhysicalParquetScan:
        return PhysicalParquetScan(
            path=node.path,
            schema=node.resolve_schema(),
            columns=node.columns,
            predicate=node.predicate,
            limit=node.limit,
            dtype_backend=node.dtype_backend,
            pieces=node.pieces,
        )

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
            types=node._types,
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
        source = _without_tested(node)
        return PhysicalProject(
            input=(
                self._plan_recursive(node.input)
                if source is None
                else self._plan_parquet_scan(source, node.input.resolve_schema())
            ),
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
            any_ties=node.any_ties,
        )

    def _plan_topk(self, node: TopK) -> PhysicalTopK:
        """Plan a TopK."""
        planned = self._plan_recursive(node.input)
        mark_rows_dropped_above(planned)
        by = [e._ir.name for e in node.by if isinstance(e._ir, FieldRef)]
        if len(by) == len(node.by) and not any(node.descending[1:]):
            hand_top_to_aggregate(planned, by, node.descending[0], node.k)
        first = node.by[0]._ir
        if (
            isinstance(planned, PhysicalParquetScan)
            and isinstance(first, FieldRef)
            and node.k <= MOST_ROWS
        ):
            planned.first_rows = FirstRows(first.name, node.descending[0], node.k)
        return PhysicalTopK(
            input=planned,
            k=node.k,
            by=node.by,
            descending=node.descending,
            schema=node.resolve_schema(),
            any_ties=node.any_ties,
        )

    def _plan_limit(self, node: Limit) -> PhysicalLimit:
        """Plan a Limit."""
        planned = self._plan_recursive(node.input)
        if node.n is not None and node.n >= 0 and (node.offset or 0) >= 0:
            hand_top_to_aggregate(planned, [], False, (node.offset or 0) + node.n)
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

    def _plan_group_by_head(self, node: GroupByHead) -> PhysicalPlan:
        """Plan a GroupByHead (group-wise head; a pipeline breaker)."""
        group_keys = tuple(extract_output_name(e) for e in node.group_by)
        first = _first_of_each_key(node, group_keys)
        if first is not None:
            return self._plan_recursive(first)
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
            may_keep_more=node.may_keep_more,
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


# =============================================================================
# Execution Entry Point
# =============================================================================


def _shared_subplans(plan: LogicalPlan) -> set[int]:
    """The ids of the nodes, not sources, that several others read."""
    counts = reader_counts(plan)
    sources = (DataFrameSource, ParquetSource, CSVSource)
    # (group-bys too: computed twice, float sums may differ in the last digit, and a
    # comparison of the two finds nothing, as TPC-H q15 did)
    return {
        id(node)
        for node in each_node(plan)
        if counts[id(node)] > 1 and not isinstance(node, sources)
    }


def _without_tested(plan: Project) -> ParquetSource | None:
    """The file that ``plan`` reads, without the columns that only the predicate of
    the scan needs: these are not cut to the rows that it keeps."""
    source = plan.input
    if (
        not isinstance(source, ParquetSource)
        or source.predicate is None
        or not reads_no_star(plan.exprs)
    ):
        return None
    read = {name for expr in plan.exprs for name in get_referenced_columns(expr)}
    names = source.resolve_schema().names
    left = tuple(name for name in names if name in read)
    return replace(source, columns=left) if 0 < len(left) < len(names) else None
