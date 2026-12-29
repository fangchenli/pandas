"""
Tests for the lazy pandas physical planner.

These tests verify that:
1. Physical planner correctly converts logical plans to physical plans
2. Physical plan execution produces correct results
3. Different physical plan nodes execute correctly
"""

import warnings

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    lit,
)
from pandas.lazy.physical import (
    ExecutionContext,
    PhysicalDistinct,
    PhysicalFilter,
    PhysicalFusedPipeline,
    PhysicalHashAggregate,
    PhysicalHashJoin,
    PhysicalLimit,
    PhysicalMaterialize,
    PhysicalProject,
    PhysicalScan,
    PhysicalSort,
)
from pandas.lazy.physical.groupby import aggregate
from pandas.lazy.planning import (
    PhysicalPlanner,
    execute_physical_plan,
)


class TestPhysicalPlanner:
    """Tests for the PhysicalPlanner class."""

    def test_plan_scan(self):
        """Test planning a simple scan (select all columns)."""
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        lf = df.lazy()

        planner = PhysicalPlanner()
        physical = planner.plan(lf._plan)

        # select() creates a Project, so we get PhysicalProject
        assert isinstance(physical, PhysicalProject)

    def test_plan_project(self):
        """Test planning a projection."""
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        lf = df.lazy("a")

        planner = PhysicalPlanner()
        physical = planner.plan(lf._plan)

        assert isinstance(physical, PhysicalProject)
        assert isinstance(physical.input, PhysicalScan)

    def test_plan_filter(self):
        """Test planning a filter."""
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        lf = df.lazy().filter(col("a") > 1)

        planner = PhysicalPlanner()
        # Disable fusion to test individual operator planning
        physical = planner.plan(lf._plan, enable_fusion=False)

        assert isinstance(physical, PhysicalFilter)
        assert isinstance(physical.input, PhysicalProject)

    def test_plan_aggregate(self):
        """Test planning an aggregation."""
        df = pd.DataFrame({"a": [1, 1, 2], "b": [4, 5, 6]})
        lf = df.lazy().group_by("a").agg(col("b").sum().alias("sum_b"))

        planner = PhysicalPlanner()
        physical = planner.plan(lf._plan)

        assert isinstance(physical, PhysicalHashAggregate)

    def test_plan_sort(self):
        """Test planning a sort."""
        df = pd.DataFrame({"a": [3, 1, 2], "b": [4, 5, 6]})
        lf = df.lazy().sort("a")

        planner = PhysicalPlanner()
        physical = planner.plan(lf._plan)

        assert isinstance(physical, PhysicalSort)

    def test_plan_limit(self):
        """Test planning a limit."""
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        lf = df.lazy().head(2)

        planner = PhysicalPlanner()
        # Disable fusion to test individual operator planning
        physical = planner.plan(lf._plan, enable_fusion=False)

        assert isinstance(physical, PhysicalLimit)

    def test_plan_distinct(self):
        """Test planning a distinct."""
        df = pd.DataFrame({"a": [1, 1, 2], "b": [4, 4, 6]})
        lf = df.lazy().distinct()

        planner = PhysicalPlanner()
        physical = planner.plan(lf._plan)

        assert isinstance(physical, PhysicalDistinct)

    def test_plan_join(self):
        """Test planning a join."""
        df1 = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        df2 = pd.DataFrame({"a": [1, 2, 4], "c": [7, 8, 9]})
        lf = df1.lazy().join(df2.lazy(), on="a")

        planner = PhysicalPlanner()
        physical = planner.plan(lf._plan)

        assert isinstance(physical, PhysicalHashJoin)

    def test_plan_complex_query(self):
        """Test planning a complex query with multiple operations."""
        df = pd.DataFrame({"a": [1, 2, 3, 1, 2], "b": [10, 20, 30, 40, 50]})
        lf = (
            df.lazy()
            .filter(col("a") > 0)
            .group_by("a")
            .agg(col("b").sum().alias("sum_b"))
            .sort("sum_b", descending=True)
            .head(2)
        )

        planner = PhysicalPlanner()
        physical = planner.plan(lf._plan)

        # Should be:
        # Limit -> Sort -> Materialize(sort) -> Aggregate -> Materialize(agg) -> ...
        # Each pipeline breaker (Sort, Aggregate) has explicit Materialize input
        assert isinstance(physical, PhysicalLimit)
        assert isinstance(physical.input, PhysicalSort)
        assert physical.input.is_pipeline_breaker  # Sort is a breaker

        # Sort's input should be Materialize (for sort)
        sort_input = physical.input.input
        assert isinstance(sort_input, PhysicalMaterialize)
        assert sort_input.reason == "sort"

        # Materialize's input: the aggregate (or, if grouped fusion is
        # ever re-enabled, the fused kernel node carrying it as fallback).
        from pandas.lazy.physical import PhysicalFusedFilterAgg

        agg_node = sort_input.input
        if isinstance(agg_node, PhysicalFusedFilterAgg):
            agg_node = agg_node.fallback
        assert isinstance(agg_node, PhysicalHashAggregate)


class TestPhysicalPlanExecution:
    """Tests for physical plan execution."""

    def test_execute_scan(self):
        """Test executing a scan (via select)."""
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        lf = df.lazy()

        planner = PhysicalPlanner()
        physical = planner.plan(lf._plan)
        result = execute_physical_plan(physical)

        tm.assert_frame_equal(result, df)

    def test_execute_project(self):
        """Test executing a projection."""
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        lf = df.lazy("a")

        planner = PhysicalPlanner()
        physical = planner.plan(lf._plan)
        result = execute_physical_plan(physical)

        expected = pd.DataFrame({"a": [1, 2, 3]})
        tm.assert_frame_equal(result, expected)

    def test_execute_project_with_expression(self):
        """Test executing a projection with computed columns."""
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        lf = df.lazy((col("a") + col("b")).alias("c"))

        planner = PhysicalPlanner()
        physical = planner.plan(lf._plan)
        result = execute_physical_plan(physical)

        expected = pd.DataFrame({"c": [5, 7, 9]})
        tm.assert_frame_equal(result, expected)

    def test_execute_filter(self):
        """Test executing a filter."""
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        lf = df.lazy().filter(col("a") > 1)

        planner = PhysicalPlanner()
        physical = planner.plan(lf._plan)
        result = execute_physical_plan(physical)

        expected = pd.DataFrame({"a": [2, 3], "b": [5, 6]})
        tm.assert_frame_equal(result, expected)

    def test_execute_aggregate(self):
        """Test executing an aggregation."""
        df = pd.DataFrame({"a": [1, 1, 2], "b": [10, 20, 30]})
        lf = df.lazy().group_by("a").agg(col("b").sum().alias("sum_b"))

        planner = PhysicalPlanner()
        physical = planner.plan(lf._plan)
        result = execute_physical_plan(physical)

        # Sort for comparison
        result = result.sort_values("a").reset_index(drop=True)
        expected = pd.DataFrame({"a": [1, 2], "sum_b": [30, 30]})
        tm.assert_frame_equal(result, expected)

    def test_execute_sort(self):
        """Test executing a sort."""
        df = pd.DataFrame({"a": [3, 1, 2], "b": [4, 5, 6]})
        lf = df.lazy().sort("a")

        planner = PhysicalPlanner()
        physical = planner.plan(lf._plan)
        result = execute_physical_plan(physical)

        expected = pd.DataFrame({"a": [1, 2, 3], "b": [5, 6, 4]})
        tm.assert_frame_equal(result, expected)

    def test_execute_sort_descending(self):
        """Test executing a descending sort."""
        df = pd.DataFrame({"a": [3, 1, 2], "b": [4, 5, 6]})
        lf = df.lazy().sort("a", descending=True)

        planner = PhysicalPlanner()
        physical = planner.plan(lf._plan)
        result = execute_physical_plan(physical)

        expected = pd.DataFrame({"a": [3, 2, 1], "b": [4, 6, 5]})
        tm.assert_frame_equal(result, expected)

    def test_execute_limit(self):
        """Test executing a limit."""
        df = pd.DataFrame({"a": [1, 2, 3, 4, 5], "b": [6, 7, 8, 9, 10]})
        lf = df.lazy().head(3)

        planner = PhysicalPlanner()
        physical = planner.plan(lf._plan)
        result = execute_physical_plan(physical)

        expected = pd.DataFrame({"a": [1, 2, 3], "b": [6, 7, 8]})
        tm.assert_frame_equal(result, expected)

    def test_execute_distinct(self):
        """Test executing a distinct."""
        df = pd.DataFrame({"a": [1, 1, 2], "b": [4, 4, 6]})
        lf = df.lazy().distinct()

        planner = PhysicalPlanner()
        physical = planner.plan(lf._plan)
        result = execute_physical_plan(physical)

        expected = pd.DataFrame({"a": [1, 2], "b": [4, 6]})
        tm.assert_frame_equal(result, expected)

    def test_execute_join(self):
        """Test executing a join."""
        df1 = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        df2 = pd.DataFrame({"a": [1, 2, 4], "c": [7, 8, 9]})
        lf = df1.lazy().join(df2.lazy(), on="a")

        planner = PhysicalPlanner()
        physical = planner.plan(lf._plan)
        result = execute_physical_plan(physical)

        expected = pd.DataFrame({"a": [1, 2], "b": [4, 5], "c": [7, 8]})
        tm.assert_frame_equal(result, expected)

    def test_execute_left_join(self):
        """Test executing a left join."""
        df1 = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        df2 = pd.DataFrame({"a": [1, 2, 4], "c": [7, 8, 9]})
        lf = df1.lazy().join(df2.lazy(), on="a", how="left")

        planner = PhysicalPlanner()
        physical = planner.plan(lf._plan)
        result = execute_physical_plan(physical)

        # Output dtype contract: a NumPy int column that acquires nulls via
        # the left join widens to NumPy float64 (np.nan), matching eager
        # pd.merge - not nullable Float64 (see convert.arrays_to_dataframe).
        expected = pd.DataFrame(
            {
                "a": [1, 2, 3],
                "b": [4, 5, 6],
                "c": np.array([7.0, 8.0, np.nan]),
            }
        )
        tm.assert_frame_equal(result, expected)


class TestPhysicalTopK:
    """Tests for PhysicalTopK execution."""

    def test_topk_ascending(self):
        """Test TopK with ascending order."""
        df = pd.DataFrame({"a": [5, 3, 1, 4, 2], "b": [10, 20, 30, 40, 50]})
        lf = df.lazy().sort("a").head(3)

        planner = PhysicalPlanner()
        physical = planner.plan(lf._plan)
        result = execute_physical_plan(physical)

        # Should get the 3 smallest values of 'a'
        expected = pd.DataFrame({"a": [1, 2, 3], "b": [30, 50, 20]})
        tm.assert_frame_equal(result, expected)

    def test_topk_descending(self):
        """Test TopK with descending order."""
        df = pd.DataFrame({"a": [5, 3, 1, 4, 2], "b": [10, 20, 30, 40, 50]})
        lf = df.lazy().sort("a", descending=True).head(3)

        planner = PhysicalPlanner()
        physical = planner.plan(lf._plan)
        result = execute_physical_plan(physical)

        # Should get the 3 largest values of 'a'
        expected = pd.DataFrame({"a": [5, 4, 3], "b": [10, 40, 20]})
        tm.assert_frame_equal(result, expected)


class TestExecutionContext:
    """Tests for ExecutionContext."""

    def test_default_context(self):
        """Test default execution context."""
        context = ExecutionContext()
        assert context.strict is False
        assert context.subplan_cache == {}

    def test_custom_context(self):
        """Test custom execution context."""
        context = ExecutionContext(
            strict=True,
        )
        assert context.strict is True


class TestPhysicalPlanChildren:
    """Tests for physical plan children() method."""

    def test_project_has_one_child(self):
        """Test that project has one child."""
        df = pd.DataFrame({"a": [1, 2, 3]})
        lf = df.lazy()

        planner = PhysicalPlanner()
        physical = planner.plan(lf._plan)

        children = physical.children()
        assert len(children) == 1
        assert isinstance(children[0], PhysicalScan)

    def test_filter_has_one_child(self):
        """Test that filter has one child."""
        df = pd.DataFrame({"a": [1, 2, 3]})
        lf = df.lazy().filter(col("a") > 1)

        planner = PhysicalPlanner()
        # Disable fusion to test individual operator structure
        physical = planner.plan(lf._plan, enable_fusion=False)

        children = physical.children()
        assert len(children) == 1
        # Filter's child is the project
        assert isinstance(children[0], PhysicalProject)

    def test_join_has_two_children(self):
        """Test that join has two children."""
        df1 = pd.DataFrame({"a": [1, 2, 3]})
        df2 = pd.DataFrame({"a": [1, 2, 4]})
        lf = df1.lazy().join(df2.lazy(), on="a")

        planner = PhysicalPlanner()
        physical = planner.plan(lf._plan)

        children = physical.children()
        assert len(children) == 2


class TestPhysicalPlanOutputSchema:
    """Tests for physical plan output_schema property."""

    def test_project_output_schema(self):
        """Test project output schema."""
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        lf = df.lazy()

        planner = PhysicalPlanner()
        physical = planner.plan(lf._plan)

        schema = physical.output_schema
        assert "a" in schema
        assert "b" in schema

    def test_project_single_column_schema(self):
        """Test project output schema with single column."""
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        lf = df.lazy("a")

        planner = PhysicalPlanner()
        physical = planner.plan(lf._plan)

        schema = physical.output_schema
        assert "a" in schema
        assert "b" not in schema


class TestEndToEndPhysicalExecution:
    """End-to-end tests comparing physical plan execution with collect()."""

    def test_complex_query_matches_collect(self):
        """Test that physical execution matches collect() result."""
        df = pd.DataFrame(
            {
                "category": ["A", "B", "A", "B", "A"],
                "value": [10, 20, 30, 40, 50],
            }
        )
        lf = (
            df.lazy()
            .filter(col("value") > 15)
            .group_by("category")
            .agg(col("value").sum().alias("total"))
            .sort("total", descending=True)
        )

        # Get result via collect()
        expected = lf.collect(use_physical_planner=False)

        # Get result via physical planner
        planner = PhysicalPlanner()
        physical = planner.plan(lf._plan)
        result = execute_physical_plan(physical)

        # check_dtype=False because physical planner returns Arrow-backed dtypes
        # for near-zero-copy conversion, while collect() returns NumPy dtypes
        tm.assert_frame_equal(result, expected, check_dtype=False)

    def test_join_query_matches_collect(self):
        """Test that join execution matches collect() result."""
        df1 = pd.DataFrame({"id": [1, 2, 3], "name": ["a", "b", "c"]})
        df2 = pd.DataFrame({"id": [1, 2, 4], "score": [100, 200, 300]})

        lf = df1.lazy().join(df2.lazy(), on="id").select("name", "score")

        expected = lf.collect(use_physical_planner=False)

        planner = PhysicalPlanner()
        physical = planner.plan(lf._plan)
        result = execute_physical_plan(physical)

        tm.assert_frame_equal(result, expected, check_dtype=False)

    def test_multiple_filters_matches_collect(self):
        """Test that multiple filters execution matches collect() result."""
        df = pd.DataFrame({"a": [1, 2, 3, 4, 5], "b": [10, 20, 30, 40, 50]})
        lf = df.lazy().filter(col("a") > 1).filter(col("b") < 50)

        expected = lf.collect(use_physical_planner=False)

        planner = PhysicalPlanner()
        physical = planner.plan(lf._plan)
        result = execute_physical_plan(physical)

        tm.assert_frame_equal(result, expected, check_dtype=False)


class TestCollectPhysicalPlannerFlag:
    """Tests for the use_physical_planner flag in collect()."""

    def test_eager_and_physical_produce_same_results(self):
        """Both execution modes should produce identical results."""
        df = pd.DataFrame(
            {
                "category": ["A", "B", "A", "B", "A"],
                "value": [10, 20, 30, 40, 50],
            }
        )
        lf = (
            df.lazy()
            .filter(col("value") > 15)
            .group_by("category")
            .agg(col("value").sum().alias("total"))
            .sort("total", descending=True)
        )

        # Default (eager)
        result_eager = lf.collect(use_physical_planner=False)

        # Physical planner
        result_physical = lf.collect(use_physical_planner=True)

        # check_dtype=False because physical planner returns Arrow-backed dtypes
        # for near-zero-copy conversion, while eager returns NumPy dtypes
        tm.assert_frame_equal(result_eager, result_physical, check_dtype=False)

    def test_physical_planner_with_join(self):
        """Physical planner should handle joins correctly."""
        df1 = pd.DataFrame({"id": [1, 2, 3], "name": ["a", "b", "c"]})
        df2 = pd.DataFrame({"id": [1, 2, 4], "score": [100, 200, 300]})

        lf = df1.lazy().join(df2.lazy(), on="id").select("name", "score")

        result_eager = lf.collect(use_physical_planner=False)
        result_physical = lf.collect(use_physical_planner=True)

        tm.assert_frame_equal(result_eager, result_physical, check_dtype=False)

    def test_physical_planner_with_topk(self):
        """Physical planner should handle TopK correctly."""
        df = pd.DataFrame({"a": [5, 3, 1, 4, 2], "b": [10, 20, 30, 40, 50]})
        lf = df.lazy().sort("a").head(3)

        result_eager = lf.collect(use_physical_planner=False)
        result_physical = lf.collect(use_physical_planner=True)

        tm.assert_frame_equal(result_eager, result_physical, check_dtype=False)

    def test_physical_planner_with_tail(self):
        """Physical planner should handle tail correctly."""
        df = pd.DataFrame({"a": range(10)})
        lf = df.lazy().tail(3)

        result_eager = lf.collect(use_physical_planner=False)
        result_physical = lf.collect(use_physical_planner=True)

        tm.assert_frame_equal(result_eager, result_physical, check_dtype=False)

    def test_physical_planner_with_distinct(self):
        """Physical planner should handle distinct correctly."""
        df = pd.DataFrame({"a": [1, 1, 2, 2, 3], "b": [10, 10, 20, 20, 30]})
        lf = df.lazy().distinct()

        result_eager = lf.collect(use_physical_planner=False)
        result_physical = lf.collect(use_physical_planner=True)

        tm.assert_frame_equal(result_eager, result_physical, check_dtype=False)

    def test_physical_planner_respects_optimize_flag(self):
        """Physical planner should respect the optimize flag."""
        df = pd.DataFrame({"a": [1, 2, 3, 4, 5]})
        lf = df.lazy().filter(col("a") > 2).filter(col("a") < 5)

        # With optimization (filters should be fused)
        result_opt = lf.collect(optimize=True, use_physical_planner=True)

        # Without optimization
        result_no_opt = lf.collect(optimize=False, use_physical_planner=True)

        # Results should be the same regardless of optimization
        tm.assert_frame_equal(result_opt, result_no_opt)


class TestOperatorFusion:
    """Tests for operator fusion in physical planning."""

    def test_filter_project_fusion(self):
        """Filter + Project should be fused into FusedPipeline."""
        df = pd.DataFrame({"a": [1, 2, 3, 4, 5], "b": [10, 20, 30, 40, 50]})
        lf = df.lazy().filter(col("a") > 2)

        planner = PhysicalPlanner()
        physical = planner.plan(lf._plan)  # Fusion enabled by default

        # Should be fused: Filter + Project -> FusedPipeline
        assert isinstance(physical, PhysicalFusedPipeline)
        assert len(physical.operations) == 2
        assert physical.operations[0].op_type == "project"
        assert physical.operations[1].op_type == "filter"

    def test_project_limit_fusion(self):
        """Project + Limit should be fused."""
        df = pd.DataFrame({"a": [1, 2, 3, 4, 5]})
        lf = df.lazy().head(3)

        planner = PhysicalPlanner()
        physical = planner.plan(lf._plan)

        # Should be fused: Project + Limit -> FusedPipeline
        assert isinstance(physical, PhysicalFusedPipeline)
        assert len(physical.operations) == 2
        assert physical.operations[0].op_type == "project"
        assert physical.operations[1].op_type == "limit"

    def test_filter_filter_fusion(self):
        """Multiple filters should be fused."""
        df = pd.DataFrame({"a": [1, 2, 3, 4, 5]})
        lf = df.lazy().filter(col("a") > 1).filter(col("a") < 5)

        planner = PhysicalPlanner()
        physical = planner.plan(lf._plan)

        # Should be fused: Project + Filter + Filter
        assert isinstance(physical, PhysicalFusedPipeline)
        filter_ops = [op for op in physical.operations if op.op_type == "filter"]
        assert len(filter_ops) == 2

    def test_fused_execution_correctness(self):
        """Fused execution should produce same results as unfused."""
        df = pd.DataFrame({"a": [1, 2, 3, 4, 5], "b": [10, 20, 30, 40, 50]})
        lf = df.lazy().filter(col("a") > 2).head(2)

        planner = PhysicalPlanner()

        # With fusion
        physical_fused = planner.plan(lf._plan, enable_fusion=True)
        result_fused = execute_physical_plan(physical_fused)

        # Without fusion
        physical_unfused = planner.plan(lf._plan, enable_fusion=False)
        result_unfused = execute_physical_plan(physical_unfused)

        tm.assert_frame_equal(result_fused, result_unfused)

    def test_fusion_stops_at_pipeline_breaker(self):
        """Fusion should stop at pipeline breakers (sort, aggregate, etc)."""
        df = pd.DataFrame({"a": [3, 1, 2], "b": [10, 20, 30]})
        lf = df.lazy().sort("a").head(2)

        planner = PhysicalPlanner()
        physical = planner.plan(lf._plan)

        # Sort is a pipeline breaker, so structure should be:
        # FusedPipeline(limit) -> Sort -> Materialize -> FusedPipeline(project)
        # or just Limit -> Sort depending on fusion logic
        # The key is that sort should NOT be fused
        assert not isinstance(physical, PhysicalSort)  # Limit is on top

    def test_tail_not_fused(self):
        """Tail operations should not be fused (they need all data)."""
        df = pd.DataFrame({"a": [1, 2, 3, 4, 5]})
        lf = df.lazy().tail(2)

        planner = PhysicalPlanner()
        physical = planner.plan(lf._plan, enable_fusion=False)

        # Tail should be PhysicalLimit with offset=-1
        assert isinstance(physical, PhysicalLimit)
        assert physical.offset == -1


class TestParallelExecutionPaths:
    """Regression tests for parallel sort/take/concat execution paths.

    Thresholds are monkeypatched down so the parallel code paths run on
    small test data.
    """

    def test_radix_argsort_matches_numpy_stable_across_dtypes(self):
        # The Cython LSD radix kernel (pandas._libs.lazy_radix) must return
        # the EXACT np.argsort(kind="stable") permutation for every numeric
        # dtype, including the IEEE edge cases (-0.0 == +0.0 ties, +/-inf).
        from pandas.lazy.backends.numpy.sort import _radix_argsort

        rng = np.random.default_rng(7)
        arrays = [
            rng.standard_normal(20_000),
            rng.integers(-(10**9), 10**9, 20_000).astype(np.int64),
            (-rng.integers(0, 10**9, 20_000)).astype(np.int64),
            rng.integers(0, 10**12, 20_000).astype(np.uint64),
            rng.integers(-5, 5, 20_000).astype(np.int32),  # heavy ties
            np.arange(20_000, dtype=np.float64)[::-1].copy(),
            rng.choice([0.0, -0.0, 1.0, -1.0, np.inf, -np.inf], 20_000).astype(
                np.float64
            ),
            np.array([], dtype=np.float64),
            np.array([3.0]),
            # keys of any width, whose rows fit in the same word or not
            *(rng.integers(2**b, 2 ** (b + 1), 5_000) for b in range(1, 62, 6)),
            np.array([0, 2**64 - 1, 1, 2**63], dtype=np.uint64),
            np.array([2**63 - 1, -(2**63), 0, -(2**63)]),
            np.full(5, 2**40),
        ]
        for arr in arrays:
            result = _radix_argsort(arr)
            expected = np.argsort(arr, kind="stable")
            tm.assert_numpy_array_equal(result, expected)

    def test_radix_argsort_returns_none_for_unsupported_dtype(self):
        # Non-numeric kinds fall back to np.argsort.
        from pandas.lazy.backends.numpy.sort import _radix_argsort

        assert _radix_argsort(np.array(["b", "a", "c"], dtype=object)) is None

    def test_parallel_radix_matches_serial_and_numpy(self, monkeypatch):
        # The thread-parallel radix (per-chunk histogram + partitioned
        # scatter) must produce the exact same stable permutation as the
        # serial kernel and np.argsort, across dtypes and IEEE edge cases.
        from pandas.lazy.backends.numpy import sort

        # Force the parallel path on modest sizes.
        monkeypatch.setattr(sort, "RADIX_PARALLEL_MIN_ROWS", 1_000)
        rng = np.random.default_rng(99)
        arrays = [
            rng.standard_normal(50_000),
            rng.integers(-(10**15), 10**15, 50_000).astype(np.int64),
            rng.integers(0, 10**15, 50_000).astype(np.uint64),
            rng.integers(-3, 3, 50_000).astype(np.int64),  # heavy ties
            *(rng.integers(2**b, 2 ** (b + 1), 5_000) for b in range(1, 62, 6)),
            rng.choice([0.0, -0.0, np.inf, -np.inf, 1.0, -1.0], 50_000).astype(
                np.float64
            ),
        ]
        for arr in arrays:
            assert len(arr) >= sort.RADIX_PARALLEL_MIN_ROWS
            tm.assert_numpy_array_equal(
                sort._radix_argsort(arr), np.argsort(arr, kind="stable")
            )

    def test_parallel_radix_does_not_mutate_keys(self):
        # The driver copies the keys before scattering; the order-preserving
        # key array a caller might reuse must be left intact.
        from pandas.lazy.backends.numpy.sort import _radix_sort_parallel

        keys = np.array([5, 1, 9, 1, 7, 3, 3, 8], dtype=np.uint64)
        snapshot = keys.copy()
        out = _radix_sort_parallel(keys, n_threads=4, bits=4)
        tm.assert_numpy_array_equal(keys, snapshot)
        # stable sort of the keys themselves
        tm.assert_numpy_array_equal(out, np.argsort(keys, kind="stable"))

    @pytest.mark.parametrize(
        "descending",
        [(False, False), (True, False), (False, True), (True, True)],
    )
    def test_radix_lexsort_matches_numpy_lexsort(self, descending):
        # The radix lexsort must equal the eager lexicographic order. NumPy's
        # lexsort is all-ascending, so build the reference with negated keys
        # for descending columns (heavy ties exercise the stable composition).
        from pandas.lazy.backends.numpy.sort import radix_lexsort

        rng = np.random.default_rng(5)
        g = rng.integers(0, 20, 40_000).astype(np.int64)  # primary, many ties
        v = rng.integers(0, 100, 40_000).astype(np.int64)  # secondary
        keys = [g, v]
        got = radix_lexsort(keys, descending)
        ref_g = -g if descending[0] else g
        ref_v = -v if descending[1] else v
        expected = np.lexsort((ref_v, ref_g))  # primary last in np.lexsort
        # Compare the realized key order (permutations can differ only where
        # both keys tie, and there the rows are identical).
        tm.assert_numpy_array_equal(g[got], g[expected])
        tm.assert_numpy_array_equal(v[got], v[expected])

    def test_multikey_sort_uses_radix_lexsort_path(self, monkeypatch):
        # At/above the multikey threshold with all-numeric keys, the physical
        # sort must match eager exactly (ascending + descending + a float key
        # with NaN, which the per-key NaN handling places last).
        from pandas.lazy.backends.numpy import sort as nsort

        monkeypatch.setattr(nsort, "RADIX_MIN_ROWS", 1_000)
        rng = np.random.default_rng(6)
        n = 5_000
        df = pd.DataFrame(
            {
                "g": rng.integers(0, 30, n).astype("int64"),
                "f": np.where(rng.random(n) < 0.1, np.nan, rng.standard_normal(n)),
                "u": rng.integers(0, 5, n).astype("uint32"),
            }
        )
        for keys, desc in [
            (["g", "f"], [False, False]),
            (["g", "f"], [True, False]),
            (["u", "g", "f"], [False, True, False]),
        ]:
            eager = (
                df.lazy()
                .sort(*keys, descending=desc)
                .collect(use_physical_planner=False)
            )
            physical_res = (
                df.lazy()
                .sort(*keys, descending=desc)
                .collect(use_physical_planner=True)
            )
            tm.assert_frame_equal(
                eager.reset_index(drop=True),
                physical_res.reset_index(drop=True),
                check_dtype=False,
            )

    def test_multikey_sort_with_string_key_matches_eager(self, monkeypatch):
        # A multi-key sort that includes a string key factorizes it into
        # order-preserving codes and rides the radix lexsort; the result must
        # match eager exactly, including null-bearing string keys (nulls last)
        # and per-key descending.
        from pandas.lazy.backends.numpy import sort as nsort

        monkeypatch.setattr(nsort, "RADIX_MIN_ROWS", 1_000)
        rng = np.random.default_rng(11)
        n = 6_000
        df = pd.DataFrame(
            {
                "s": rng.choice(["alpha", "beta", "gamma", "delta"], n),
                "snull": np.where(
                    rng.random(n) < 0.1, None, rng.choice(["x", "y", "z"], n)
                ),
                "v": rng.standard_normal(n),
                "i": rng.integers(0, 50, n).astype("int64"),
            }
        )
        for keys, desc in [
            (["s", "v"], [False, False]),
            (["s", "v"], [True, False]),
            (["snull", "v"], [False, False]),
            (["snull", "v"], [True, False]),
            (["i", "s", "v"], [False, True, False]),
        ]:
            eager = (
                df.lazy()
                .sort(*keys, descending=desc)
                .collect(use_physical_planner=False)
            )
            physical_res = (
                df.lazy()
                .sort(*keys, descending=desc)
                .collect(use_physical_planner=True)
            )
            tm.assert_frame_equal(
                eager.reset_index(drop=True),
                physical_res.reset_index(drop=True),
                check_dtype=False,
            )

    @pytest.mark.parametrize("descending", [False, True])
    @pytest.mark.parametrize(
        "key",
        [
            np.array(["b", None, "a", "c", "a"], dtype=object),
            np.array([3.0, np.nan, -0.0, np.inf, 0.0]),
            np.array([2**63, 1, 0, 2**64 - 1, 1], dtype=np.uint64),
            np.array([-(2**63), 1, 0, 2**63 - 1, 1]),
            np.array(["2020", "NaT", "2019", "2021", "2019"], dtype="M8[ns]"),
            np.array([True, False, True, True, False]),
        ],
        ids=["text", "float", "uint64", "int64", "datetime", "bool"],
    )
    def test_key_as_numbers_sorts_alike(self, key, descending):
        # numbers that sort upwards in the wanted direction, missing ones last
        from pandas.lazy.physical.sort.order import _number_key

        got = np.argsort(_number_key(key, descending), kind="stable")
        expected = (
            pd.Series(key)
            .sort_values(ascending=not descending, kind="stable")
            .index.to_numpy()
        )
        tm.assert_numpy_array_equal(got, expected)

    def test_sort_kernel_uses_parallel_path(self, monkeypatch):
        import pandas.lazy.backends.numpy.sort as np_sort

        monkeypatch.setattr(np_sort, "RADIX_MIN_ROWS", 10)
        rng = np.random.default_rng(0)
        df = pd.DataFrame({"k": rng.standard_normal(5_000), "v": np.arange(5_000)})

        result = df.lazy().sort("k").collect(use_physical_planner=True)
        expected = df.sort_values("k").reset_index(drop=True)
        tm.assert_frame_equal(result, expected, check_dtype=False)

    @pytest.mark.parametrize("descending", [False, True])
    def test_sort_ties_match_across_engines(self, monkeypatch, descending):
        # Duplicate keys: payload order for tied rows must be identical
        # between the eager evaluator and the physical engine (stable sort
        # contract), including through the parallel argsort path.
        import pandas.lazy.backends.numpy.sort as np_sort
        from pandas.lazy.physical import gather

        monkeypatch.setattr(np_sort, "RADIX_MIN_ROWS", 10)
        monkeypatch.setattr(gather, "PARALLEL_TAKE_MIN_ROWS", 10)
        rng = np.random.default_rng(3)
        df = pd.DataFrame(
            {
                "k": rng.integers(0, 5, 4_000).astype("float64"),
                "payload": np.arange(4_000),
            }
        )

        ldf = df.lazy().sort("k", descending=descending)
        eager = ldf.collect(use_physical_planner=False)
        physical = ldf.collect(use_physical_planner=True)
        tm.assert_frame_equal(eager, physical, check_dtype=False)
        # Stability: tied rows keep original (ascending payload) order
        for value in np.unique(df["k"]):
            payloads = physical.loc[physical["k"] == value, "payload"].to_numpy()
            assert (np.diff(payloads) > 0).all()

    def test_multikey_sort_ties_match_across_engines(self, monkeypatch):
        from pandas.lazy.backends.numpy import sort as nsort
        from pandas.lazy.physical import gather

        monkeypatch.setattr(nsort, "RADIX_MIN_ROWS", 10)
        monkeypatch.setattr(gather, "PARALLEL_TAKE_MIN_ROWS", 10)
        rng = np.random.default_rng(4)
        df = pd.DataFrame(
            {
                "k1": rng.integers(0, 3, 2_000),
                "k2": rng.integers(0, 3, 2_000),
                "payload": np.arange(2_000),
            }
        )

        ldf = df.lazy().sort("k1", "k2")
        eager = ldf.collect(use_physical_planner=False)
        physical = ldf.collect(use_physical_planner=True)
        tm.assert_frame_equal(eager, physical, check_dtype=False)

    def test_arrow_multikey_sort_path(self, monkeypatch):
        from pandas.lazy.backends.numpy import sort as nsort
        from pandas.lazy.physical import gather

        monkeypatch.setattr(nsort, "RADIX_MIN_ROWS", 10)
        monkeypatch.setattr(gather, "PARALLEL_TAKE_MIN_ROWS", 10)
        rng = np.random.default_rng(0)
        df = pd.DataFrame(
            {
                "k1": rng.integers(0, 5, 1_000),
                "k2": rng.standard_normal(1_000),
                "v": np.arange(1_000),
            }
        )

        result = df.lazy().sort("k1", "k2").collect(use_physical_planner=True)
        expected = df.sort_values(["k1", "k2"]).reset_index(drop=True)
        tm.assert_frame_equal(result, expected, check_dtype=False)

    def test_arrow_multikey_sort_mixed_directions(self, monkeypatch):
        from pandas.lazy.backends.numpy import sort as nsort

        monkeypatch.setattr(nsort, "RADIX_MIN_ROWS", 10)
        rng = np.random.default_rng(1)
        df = pd.DataFrame(
            {
                "k1": rng.integers(0, 5, 500),
                "k2": rng.standard_normal(500),
            }
        )

        result = (
            df.lazy()
            .sort("k1", "k2", descending=[True, False])
            .collect(use_physical_planner=True)
        )
        expected = df.sort_values(["k1", "k2"], ascending=[False, True]).reset_index(
            drop=True
        )
        tm.assert_frame_equal(result, expected, check_dtype=False)

    def test_parallel_take_after_single_key_sort(self, monkeypatch):
        from pandas.lazy.physical import gather

        monkeypatch.setattr(gather, "PARALLEL_TAKE_MIN_ROWS", 10)
        rng = np.random.default_rng(2)
        df = pd.DataFrame(
            {
                "k": rng.standard_normal(1_000),
                "a": np.arange(1_000),
                "b": rng.standard_normal(1_000),
                "s": pd.array(
                    rng.choice(["x", "y", "z"], 1_000), dtype="string[pyarrow]"
                ),
            }
        )

        result = df.lazy().sort("k").collect(use_physical_planner=True)
        expected = df.sort_values("k").reset_index(drop=True)
        tm.assert_frame_equal(result, expected, check_dtype=False)

    def test_parallel_concat_execute(self):
        from pandas.lazy import concat as lazy_concat

        dfs = [pd.DataFrame({"a": np.arange(i * 100, (i + 1) * 100)}) for i in range(4)]
        result = lazy_concat([d.lazy() for d in dfs]).collect(use_physical_planner=True)
        expected = pd.DataFrame({"a": np.arange(400)})
        # Input order must be preserved despite parallel execution
        tm.assert_frame_equal(result, expected, check_dtype=False)

    def test_parallel_concat_index_metadata_deterministic(self):
        # Concurrent concat inputs must not race on context index
        # metadata: the first input's metadata wins, deterministically
        # (matches Concat.resolve_schema using the first input's schema).
        from pandas.lazy import concat as lazy_concat

        df1 = pd.DataFrame({"a": [1, 2]}, index=pd.Index([10, 20], name="first_idx"))
        df2 = pd.DataFrame({"a": [3, 4]}, index=pd.Index([30, 40], name="second_idx"))

        ldf = lazy_concat([df1.lazy(), df2.lazy()])
        for _ in range(5):  # repeated runs: no completion-order dependence
            result = ldf.collect(use_physical_planner=True, preserve_index=True)
            assert result.index.name == "first_idx"

    def test_fused_pipeline_absorption_preserves_order(self):
        # Regression: when _try_fuse absorbed an already-fused inner
        # pipeline, its operations (stored in execution order) were
        # appended to the top-down collection list and wrongly flipped
        # by the final reverse, making later projections drop computed
        # columns that subsequent filters referenced (KeyError) or
        # silently reorder operations.
        rng = np.random.default_rng(0)
        df = pd.DataFrame(
            {
                "g": rng.choice(["X", "Y", "Z"], 2_000),
                "v1": rng.uniform(0, 100, 2_000),
                "v2": rng.uniform(0, 1_000, 2_000),
            }
        )

        ldf = (
            df.lazy()
            .filter((col("g") == "X") | (col("g") == "Y"))
            .with_columns((col("v1") + col("v2")).alias("total"))
            .filter(col("total") > 500)
            .with_columns((col("v1") / col("total")).alias("score"))
        )

        eager = ldf.collect(use_physical_planner=False)
        physical = ldf.collect(use_physical_planner=True)
        assert len(eager) > 0  # non-trivial result
        tm.assert_frame_equal(eager, physical, check_dtype=False)

    def test_passthrough_arrow_column_not_copied(self):
        # Regression: arrays_to_dataframe round-tripped pass-through
        # Arrow columns through object arrays (to_pandas + re-inference),
        # copying data twice for columns no operation touched. The output
        # must wrap the same Arrow buffers zero-copy.
        df = pd.DataFrame(
            {
                "v1": np.arange(1_000, dtype="float64"),
                "v2": np.arange(1_000, dtype="float64"),
                "text": pd.array([f"item_{i}" for i in range(1_000)]),
            }
        )
        in_addr = df["text"].array._pa_array.chunk(0).buffers()[2].address

        result = (
            df.lazy()
            .with_columns((col("v1") + col("v2")).alias("s"))
            .collect(use_physical_planner=True)
        )

        # Untouched numpy columns stay numpy-backed
        assert result["v1"].dtype == "float64"
        # Untouched Arrow-backed string column shares the input buffers
        out_arr = result["text"].array
        out_addr = out_arr._pa_array.chunk(0).buffers()[2].address
        assert out_addr == in_addr, "pass-through column was copied"

    @pytest.mark.parametrize(
        "values",
        [
            np.array([1.0, 2.0, 3.0]),
            pd.array([1, 2, None], dtype="Int64"),
            pd.array(["a", "b", None], dtype="string[pyarrow]"),
            pd.array(["a", "b", "c"], dtype="str"),
            pd.array([1, 2, 3], dtype="int64[pyarrow]"),
            pd.Categorical(["a", "b", "a"]),
            np.array(["a", 1, None], dtype=object),
        ],
    )
    def test_passthrough_column_does_not_alias_input(self, values):
        # Sharing pass-through Arrow buffers must not let a write to the
        # result reach the input frame, or the other way round.
        df = pd.DataFrame({"v": values, "n": [1.0, 2.0, 3.0]})
        expected_input = df.copy()
        result = (
            df.lazy()
            .with_columns((col("n") + 1).alias("s"))
            .collect(use_physical_planner=True)
        )
        result.iloc[0, 0] = df["v"].iloc[1]
        tm.assert_frame_equal(df, expected_input)

        result = (
            df.lazy()
            .with_columns((col("n") + 1).alias("s"))
            .collect(use_physical_planner=True)
        )
        expected_result = result.copy()
        df.iloc[0, 0] = df["v"].iloc[1]
        tm.assert_frame_equal(result, expected_result)

    @pytest.mark.parametrize("how", ["inner", "left", "right", "outer"])
    def test_join_values_match_eager_all_types(self, how):
        # Regression for the indexer-based join rewrite: values must match
        # eager pd.merge for every join type (NA representation may differ:
        # physical uses nullable dtypes, eager uses NaN upcast).
        lt = pd.DataFrame(
            {
                "id": [1, 2, 3, 5],
                "v": [10.0, 20.0, 30.0, 50.0],
                "s": pd.array(["a", "b", "c", "e"]),
            }
        )
        rt = pd.DataFrame({"id": [2, 3, 4], "w": [200, 300, 400]})

        phys = (
            lt.lazy()
            .join(rt.lazy(), on="id", how=how)
            .collect(use_physical_planner=True)
        )
        eager = lt.merge(rt, on="id", how=how)

        assert len(phys) == len(eager)
        pk = phys.sort_values("id", na_position="last").reset_index(drop=True)
        ek = eager.sort_values("id", na_position="last").reset_index(drop=True)
        for c in ["id", "v", "w"]:
            pv = pk[c].to_numpy(dtype="float64", na_value=np.nan)
            ev = ek[c].to_numpy(dtype="float64", na_value=np.nan)
            tm.assert_numpy_array_equal(pv, ev)
        # string column: compare with nulls normalized
        assert list(pk["s"].fillna("<NA>")) == list(ek["s"].fillna("<NA>"))

    def test_join_passthrough_arrow_column_stays_arrow(self):
        # Payload columns must be gathered in their native backend: the
        # join previously np.asarray'd every column, converting Arrow
        # string payloads to object arrays on input.
        lt = pd.DataFrame(
            {
                "id": np.arange(1_000),
                "text": pd.array([f"item_{i}" for i in range(1_000)]),
            }
        )
        rt = pd.DataFrame({"id": np.arange(0, 1_000, 2), "w": np.arange(500)})

        result = lt.lazy().join(rt.lazy(), on="id").collect(use_physical_planner=True)
        # the payload stays an Arrow-backed string column (``string``, as it
        # went in), never round-tripped through an object array
        assert result["text"].dtype == lt["text"].dtype
        assert result["text"].dtype.storage == "pyarrow"
        assert result["id"].dtype.kind in ("i", "u")

    @pytest.mark.parametrize(
        "value_dtype, arrow_path", [("float64[pyarrow]", True), ("float64", False)]
    )
    def test_groupby_backend_chosen_from_relevant_columns(
        self, monkeypatch, value_dtype, arrow_path
    ):
        # Regression: the groupby backend was chosen from the *first* input
        # column. Storage decides over the group keys and aggregated values
        # only: a leading NumPy column never matters; an Arrow key with an
        # Arrow value takes the Arrow path if a value is missing (others are
        # read in place), with a NumPy value it is mixed.
        from pandas.lazy.physical.groupby import acero

        calls = []
        original = acero.group_table

        def spy(*args):
            calls.append(True)
            return original(*args)

        monkeypatch.setattr(acero, "group_table", spy)

        rng = np.random.default_rng(0)
        n = 2_000
        df = pd.DataFrame(
            {
                "id": np.arange(n),  # leading NumPy column
                "value1": pd.array(rng.standard_normal(n), dtype=value_dtype),
                "group": pd.array(rng.choice(["A", "B", "C"], n)),  # Arrow key
            }
        )
        df.loc[7, "value1"] = None
        result = (
            df.lazy()
            .group_by("group")
            .agg(col("value1").max().alias("total"))
            .collect(use_physical_planner=True)
        )

        assert bool(calls) is arrow_path
        expected = df.groupby("group")["value1"].max().sort_index()
        got = result.sort_values("group")["total"].to_numpy(dtype="float64")
        tm.assert_numpy_array_equal(got, expected.to_numpy(dtype="float64"))

    def test_fused_filter_select_prunes_before_masking(self):
        # Regression: the fused pipeline applied the deferred filter mask
        # to ALL scan columns (including string payloads) before the
        # projection dropped them. Correctness check over a wide
        # mixed-dtype frame against the eager path.
        rng = np.random.default_rng(7)
        n = 5_000
        df = pd.DataFrame(
            {
                "id": np.arange(n),
                "group": pd.array(rng.choice(["A", "B", "C"], n)),
                "value1": rng.standard_normal(n),
                "value2": rng.standard_normal(n),
                "text": pd.array([f"t{i % 50}" for i in range(n)]),
            }
        )
        ldf = df.lazy().filter(col("value1") > 0).select("id", "group", "value1")
        eager = ldf.collect(use_physical_planner=False)
        physical = ldf.collect(use_physical_planner=True)
        tm.assert_frame_equal(eager, physical, check_dtype=False)

    def test_fused_project_computed_expr_keeps_referenced_inputs(self):
        # The pre-mask pruning must keep columns referenced INSIDE computed
        # expressions, not just projection output names: here 'value2' is
        # consumed by the expression but absent from the output.
        rng = np.random.default_rng(8)
        n = 3_000
        df = pd.DataFrame(
            {
                "a": rng.standard_normal(n),
                "value2": rng.standard_normal(n),
                "junk": pd.array([f"j{i % 10}" for i in range(n)]),
            }
        )
        ldf = df.lazy().filter(col("a") > 0).select((col("value2") * 2).alias("d"))
        eager = ldf.collect(use_physical_planner=False)
        physical = ldf.collect(use_physical_planner=True)
        tm.assert_frame_equal(eager, physical, check_dtype=False)


class TestOutputDtypeContract:
    """The physical engine returns the same dtypes the eager path would.

    NumPy-backed numeric/bool, default ``str`` for strings, and genuine
    ``pd.ArrowDtype`` columns preserved. Internal Arrow kernels (acero
    groupby/join) must not leak Arrow dtypes onto NumPy-sourced columns.
    See convert.arrays_to_dataframe.
    """

    def _frame(self):
        # NumPy numerics + plain-string columns: the common case where the
        # physical output dtype must match eager exactly.
        return pd.DataFrame(
            {
                "i": np.arange(6, dtype="int64"),
                "f": np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
                "g": ["x", "y", "x", "y", "x", "y"],
                "v": np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0]),
            }
        )

    @pytest.mark.parametrize(
        "build",
        [
            lambda d: d.lazy(),
            lambda d: d.lazy().filter(col("i") > 1),
            lambda d: d.lazy().sort("f", descending=True),
            lambda d: d.lazy().with_columns((col("i") * 2).alias("i2")),
            lambda d: d.lazy().group_by("g").agg(col("v").sum().alias("s")),
            lambda d: d.lazy().filter(col("i") >= 0).head(3),
        ],
    )
    def test_physical_dtypes_match_eager(self, build):
        ldf = build(self._frame())
        eager = ldf.collect(use_physical_planner=False)
        physical = ldf.collect(use_physical_planner=True)
        assert {c: str(physical[c].dtype) for c in physical.columns} == {
            c: str(eager[c].dtype) for c in eager.columns
        }

    def test_groupby_numeric_is_numpy_not_arrow(self):
        # Regression: acero groupby returned double[pyarrow] for a NumPy
        # float source column.
        df = pd.DataFrame({"g": ["a", "b", "a", "b"], "v": [1.0, 2.0, 3.0, 4.0]})
        out = df.lazy().group_by("g").agg(col("v").sum().alias("s"))
        res = out.collect(use_physical_planner=True)
        assert str(res["s"].dtype) == "float64"

    def test_float_nulls_stay_numpy_nan(self):
        # NumPy float with NaN must not be promoted to nullable Float64.
        df = pd.DataFrame({"f": np.array([1.0, np.nan, 3.0])})
        res = df.lazy().filter(col("f") >= 0).collect(use_physical_planner=True)
        assert str(res["f"].dtype) == "float64"

    def test_strings_keep_their_dtype(self):
        # ``str`` and ``string`` both store large_string; each comes out as
        # it went in, as in eager.
        df = pd.DataFrame({"p": ["a", "b", "c"], "s": pd.array(["d", "e", "f"])})
        res = df.lazy().collect(use_physical_planner=True)
        assert res["p"].dtype == df["p"].dtype == "str"
        assert res["s"].dtype == df["s"].dtype == pd.StringDtype("pyarrow")

    def test_left_join_widened_int_is_numpy_float(self):
        # A NumPy int column gaining nulls via left join widens to NumPy
        # float64 (np.nan), matching eager pd.merge.
        left = pd.DataFrame({"k": [1, 2, 3], "lv": [1, 2, 3]})
        right = pd.DataFrame({"k": [1, 2], "rv": [10, 20]})
        res = (
            left.lazy()
            .join(right.lazy(), on="k", how="left")
            .collect(use_physical_planner=True)
        )
        assert str(res["rv"].dtype) == "float64"
        eager = left.merge(right, on="k", how="left")
        assert str(eager["rv"].dtype) == "float64"

    def test_genuine_arrow_dtype_preserved(self):
        # pd.ArrowDtype inputs are detectable (schema arrow_type set) and
        # preserved through the engine, matching eager passthrough.
        import pyarrow as pa

        df = pd.DataFrame({"x": pd.array([1, 2, 3], dtype=pd.ArrowDtype(pa.int64()))})
        res = df.lazy().filter(col("x") > 0).collect(use_physical_planner=True)
        assert isinstance(res["x"].dtype, pd.ArrowDtype)


class TestCollectDoesNotAliasSource:
    """A collected result must never share buffers with the source frame.

    Pipeline breakers assemble output with copy=False (every column is a
    fresh take/aggregate); projections keep the consolidating copy because
    a passthrough column is a view of source data. Both must be isolated.
    """

    def _src(self):
        return pd.DataFrame(
            {
                "a": np.arange(10, dtype="float64"),
                "b": np.arange(10, 20, dtype="float64"),
                "g": np.array([0, 1] * 5),
            }
        )

    @pytest.mark.parametrize(
        "build",
        [
            lambda d: d.lazy().sort("a", descending=True),
            lambda d: d.lazy().distinct(),
            lambda d: d.lazy().sort("a").head(3),
            lambda d: d.lazy().filter(col("a") >= 0),
            # passthrough projection: 'a' would be a view of the source -
            # the consolidating copy must isolate it.
            lambda d: d.lazy().with_columns((col("a") + col("b")).alias("s")),
            lambda d: d.lazy("a", "b"),
        ],
    )
    def test_mutating_result_leaves_source_unchanged(self, build):
        src = self._src()
        res = build(src).collect(use_physical_planner=True)
        before = src["a"].to_numpy().copy()
        if "a" in res.columns:
            res.iloc[:, res.columns.get_loc("a")] = -999.0
        tm.assert_numpy_array_equal(src["a"].to_numpy(), before)

    @pytest.mark.parametrize(
        "build",
        [
            lambda d: d.lazy().sort("a", descending=True),
            lambda d: d.lazy().group_by("g").agg(col("a").sum().alias("a")),
            lambda d: d.lazy().with_columns((col("a") * 2).alias("a2")),
        ],
    )
    def test_mutating_source_leaves_result_unchanged(self, build):
        src = self._src()
        res = build(src).collect(use_physical_planner=True)
        snapshot = res.copy(deep=True)
        src.iloc[:, src.columns.get_loc("a")] = 123.0
        tm.assert_frame_equal(res, snapshot)


class TestParallelPartitionedGroupBy:
    """Regression tests for the parallel partitioned hash-aggregate path
    (pandas._libs.lazy_groupby + physical/groupby/acero.py).

    The parallel path hash-partitions rows by group key so each group lands
    wholly in one bucket, runs Arrow's group_by per bucket on a thread pool,
    and concatenates. It must be bit-exact vs the single Arrow group_by.
    """

    def test_partition_by_key_is_valid_partition(self):
        # Permutation must be a bijection and every key value must land in a
        # single bucket (else groups split and the concat is wrong).
        from pandas._libs.lazy_groupby import partition_by_key

        rng = np.random.default_rng(0)
        keys = rng.integers(0, 5000, size=50_000).astype(np.uint64)
        for n_buckets in (1, 2, 8, 16, 64):
            perm, off = partition_by_key(keys, n_buckets)
            assert off[0] == 0 and off[-1] == len(keys)
            tm.assert_numpy_array_equal(
                np.sort(perm), np.arange(len(keys), dtype=np.int64)
            )
            bucket_of: dict[int, int] = {}
            for b in range(n_buckets):
                for k in np.unique(keys[perm[off[b] : off[b + 1]]]):
                    assert bucket_of.setdefault(int(k), b) == b

    def test_partition_by_key_rejects_non_power_of_two(self):
        from pandas._libs.lazy_groupby import partition_by_key

        keys = np.arange(10, dtype=np.uint64)
        for bad in (0, 3, 7, 100):
            with pytest.raises(ValueError, match="power of two"):
                partition_by_key(keys, bad)

    @pytest.mark.parametrize(
        "agg",
        [
            lambda c: c.sum(),
            lambda c: c.mean(),
            lambda c: c.min(),
            lambda c: c.max(),
            lambda c: c.count(),
        ],
    )
    def test_parallel_matches_single_multikey(self, monkeypatch, agg):
        # Force the parallel path on small data and assert bit-exact vs single.
        from pandas.lazy.physical.groupby import (
            acero as P,
            gates as P_gates,
        )

        monkeypatch.setattr(P_gates, "PARALLEL_GROUPBY_MIN_ROWS", 0)
        monkeypatch.setattr(P_gates, "PARALLEL_GROUPBY_MIN_RATIO", 0.0)
        monkeypatch.setattr(P_gates, "PARALLEL_GROUPBY_BUCKETS", 8)

        rng = np.random.default_rng(1)
        n = 20_000
        df = pd.DataFrame(
            {
                "k0": rng.integers(0, 4000, n),
                "k1": rng.integers(0, 50, n),
                "v": rng.standard_normal(n),
            }
        )

        def run():
            return (
                df.lazy()
                .group_by("k0", "k1")
                .agg(agg(col("v")).alias("r"))
                .collect(use_physical_planner=True)
                .sort_values(["k0", "k1"])
                .reset_index(drop=True)
            )

        on = run()
        monkeypatch.setattr(P, "_PARALLEL_GROUPBY", False)
        off = run()
        tm.assert_frame_equal(on, off)

    def test_parallel_matches_single_datetime_key(self, monkeypatch):
        # Temporal keys are packed via their int64 view; must stay bit-exact.
        from pandas.lazy.physical.groupby import (
            acero as P,
            gates as P_gates,
        )

        monkeypatch.setattr(P_gates, "PARALLEL_GROUPBY_MIN_ROWS", 0)
        monkeypatch.setattr(P_gates, "PARALLEL_GROUPBY_MIN_RATIO", 0.0)
        rng = np.random.default_rng(2)
        n = 15_000
        df = pd.DataFrame(
            {
                "d": pd.to_datetime("2024-01-01")
                + pd.to_timedelta(rng.integers(0, 900, n), unit="D"),
                "v": rng.integers(0, 100, n),
            }
        )

        def run():
            return (
                df.lazy()
                .group_by("d")
                .agg(col("v").sum().alias("r"))
                .collect(use_physical_planner=True)
                .sort_values("d")
                .reset_index(drop=True)
            )

        on = run()
        monkeypatch.setattr(P, "_PARALLEL_GROUPBY", False)
        tm.assert_frame_equal(on, run())

    def test_string_keys_still_correct(self, monkeypatch):
        # String keys now route to the parallel factorize path (not single);
        # the result must still match pandas.
        from pandas.lazy.physical.groupby import gates as P_gates

        monkeypatch.setattr(P_gates, "PARALLEL_GROUPBY_MIN_ROWS", 0)
        monkeypatch.setattr(P_gates, "PARALLEL_GROUPBY_MIN_RATIO", 0.0)
        rng = np.random.default_rng(3)
        n = 12_000
        df = pd.DataFrame(
            {
                "g": rng.choice(["a", "b", "c", "d"], n),
                "v": rng.standard_normal(n),
            }
        )
        res = (
            df.lazy()
            .group_by("g")
            .agg(col("v").sum().alias("r"))
            .collect(use_physical_planner=True)
            .sort_values("g")
            .reset_index(drop=True)
        )
        ref = (
            df.groupby("g", sort=True)["v"]
            .sum()
            .reset_index()
            .rename(columns={"v": "r"})
        )
        tm.assert_frame_equal(res, ref, check_dtype=False)


class TestStringHashGroupBy:
    """Regression tests for the parallel string-key factorize group-by
    (pandas._libs.lazy_groupby.hash_*/bucket_factorize +
    groupby.keys._string_hash_grouped_table). Routes high-cardinality string-keyed
    groups off the single-threaded Arrow kernel; must be exact vs it.
    """

    def _force(self, monkeypatch):
        from pandas.lazy.physical.groupby import (
            acero as P,
            gates as P_gates,
        )

        monkeypatch.setattr(P_gates, "PARALLEL_GROUPBY_MIN_ROWS", 0)
        monkeypatch.setattr(P_gates, "PARALLEL_GROUPBY_MIN_RATIO", 0.0)
        monkeypatch.setattr(P_gates, "PARALLEL_GROUPBY_BUCKETS", 8)
        return P

    @pytest.mark.parametrize(
        "agg",
        [
            lambda c: c.sum(),
            lambda c: c.mean(),
            lambda c: c.min(),
            lambda c: c.max(),
            lambda c: c.count(),
        ],
    )
    def test_matches_single_string_plus_int(self, monkeypatch, agg):
        # Mixed (string + int) key, several aggs: factorize path == single path.
        P = self._force(monkeypatch)
        rng = np.random.default_rng(10)
        n = 20_000
        df = pd.DataFrame(
            {
                "s": rng.choice([f"name_{i}" for i in range(900)], n),
                "k": rng.integers(0, 60, n),
                "v": rng.standard_normal(n),
            }
        )

        def run():
            return (
                df.lazy()
                .group_by("s", "k")
                .agg(agg(col("v")).alias("r"))
                .collect(use_physical_planner=True)
                .sort_values(["s", "k"])
                .reset_index(drop=True)
            )

        on = run()
        monkeypatch.setattr(P, "_STRING_HASH_GROUPBY", False)
        off = run()
        tm.assert_frame_equal(on, off)

    def test_multiple_string_keys_high_card(self, monkeypatch):
        # Several string keys, near-unique combined key (exercises 128-bit
        # compare + per-bucket factorize), compared to pandas.
        self._force(monkeypatch)
        rng = np.random.default_rng(11)
        n = 25_000
        df = pd.DataFrame(
            {
                "a": rng.choice([f"a{i}" for i in range(3000)], n),
                "b": rng.choice([f"longer_value_{i}" for i in range(3000)], n),
                "v": rng.integers(0, 1000, n).astype("float64"),
            }
        )
        res = (
            df.lazy()
            .group_by("a", "b")
            .agg(col("v").sum().alias("r"))
            .collect(use_physical_planner=True)
            .sort_values(["a", "b"])
            .reset_index(drop=True)
        )
        ref = (
            df.groupby(["a", "b"], sort=True)["v"]
            .sum()
            .reset_index()
            .rename(columns={"v": "r"})
        )
        tm.assert_frame_equal(res, ref, check_dtype=False)

    def test_float_key_with_string(self, monkeypatch):
        # Float key (bit-viewed, -0.0 normalised) alongside a string key.
        P = self._force(monkeypatch)
        rng = np.random.default_rng(12)
        n = 20_000
        f = rng.integers(0, 200, n).astype("float64") / 4.0
        df = pd.DataFrame(
            {
                "s": rng.choice([f"g{i}" for i in range(400)], n),
                "f": f,
                "v": rng.standard_normal(n),
            }
        )

        def run():
            return (
                df.lazy()
                .group_by("s", "f")
                .agg(col("v").sum().alias("r"))
                .collect(use_physical_planner=True)
                .sort_values(["s", "f"])
                .reset_index(drop=True)
            )

        on = run()
        monkeypatch.setattr(P, "_STRING_HASH_GROUPBY", False)
        tm.assert_frame_equal(on, run())

    def test_decimal_key_with_string(self, monkeypatch):
        # Decimal128 key (hashed as int64 byte-halves) alongside a string key:
        # factorize path must match the single Arrow path exactly.
        import decimal

        P = self._force(monkeypatch)
        rng = np.random.default_rng(14)
        n = 20_000
        prices = [
            decimal.Decimal(f"{v}.{c:02d}")
            for v, c in zip(
                rng.integers(0, 400, n), rng.integers(0, 100, n), strict=True
            )
        ]
        df = pd.DataFrame(
            {
                "s": rng.choice([f"g{i}" for i in range(300)], n),
                "p": pd.array(prices, dtype="object"),
                "v": rng.standard_normal(n),
            }
        )

        def run():
            return (
                df.lazy()
                .group_by("s", "p")
                .agg(col("v").sum().alias("r"))
                .collect(use_physical_planner=True)
                .sort_values(["s", "p"])
                .reset_index(drop=True)
            )

        on = run()
        monkeypatch.setattr(P, "_STRING_HASH_GROUPBY", False)
        tm.assert_frame_equal(on, run())

    def test_bucket_factorize_induces_correct_partition(self):
        # The kernel codes must induce exactly the same grouping as a reference
        # factorization of the full key tuple.
        import pyarrow as pa

        from pandas._libs.lazy_groupby import (
            bucket_factorize,
            hash_int_col,
            hash_string_col,
        )

        from pandas.lazy.physical.groupby.keys import _hashes_by_bucket

        rng = np.random.default_rng(13)
        n = 40_000
        s = rng.choice([f"k{i}" for i in range(2000)], n)
        k = rng.integers(0, 30, n).astype(np.int64)
        arr = pa.array(s)
        offs = np.frombuffer(arr.buffers()[1], dtype=np.int32, count=n + 1)
        offs = np.ascontiguousarray(offs.astype(np.int64))
        data = np.ascontiguousarray(np.frombuffer(arr.buffers()[2], dtype=np.uint8))

        acc = np.empty(n, np.uint64)
        acc2 = np.empty(n, np.uint64)
        hash_int_col(np.ascontiguousarray(k), acc, acc2, True, 0, n)
        hash_string_col(offs, data, acc, acc2, False, 0, n)
        records, off = _hashes_by_bucket(acc, acc2, 8)
        perm = records[:, 2].astype(np.int64)
        codes = np.empty(n, np.int64)
        in_buckets = np.empty(n, np.int64)
        base = 0
        for b in range(8):
            ng, _, sizes = bucket_factorize(
                records, int(off[b]), int(off[b + 1]), in_buckets
            )
            local = in_buckets[off[b] : off[b + 1]]
            tm.assert_numpy_array_equal(sizes, np.bincount(local, minlength=ng))
            codes[perm[off[b] : off[b + 1]]] = local + base
            base += ng

        ref = pd.DataFrame({"s": s, "k": k}).groupby(["s", "k"], sort=False).ngroup()
        # same partition: within each kernel-code group, ref code is constant
        order = np.argsort(codes, kind="stable")
        cuts = np.flatnonzero(np.diff(codes[order])) + 1
        for grp in np.split(ref.to_numpy()[order], cuts):
            assert len(np.unique(grp)) == 1
        assert codes.max() + 1 == ref.max() + 1


class TestDescendingStringSort:
    """Regression: descending order must apply to string/non-numeric keys in
    the multi-key lexsort fallback and in TopK (previously only numeric keys
    were reversed)."""

    def test_multikey_descending_string(self):
        df = pd.DataFrame({"s": ["b", "a", "c", "a", "b"], "n": [1, 2, 3, 4, 5]})
        got = (
            df.lazy().sort("s", "n", descending=True).collect(use_physical_planner=True)
        )
        exp = df.sort_values(["s", "n"], ascending=False).reset_index(drop=True)
        assert got["s"].tolist() == exp["s"].tolist()
        assert got["n"].tolist() == exp["n"].tolist()

    def test_multikey_mixed_directions_string(self):
        df = pd.DataFrame({"s": ["b", "a", "c", "a", "b"], "n": [1, 2, 3, 4, 5]})
        got = (
            df.lazy()
            .sort("s", "n", descending=[True, False])
            .collect(use_physical_planner=True)
        )
        exp = df.sort_values(["s", "n"], ascending=[False, True]).reset_index(drop=True)
        assert got["s"].tolist() == exp["s"].tolist()
        assert got["n"].tolist() == exp["n"].tolist()

    def test_topk_descending_string(self):
        df = pd.DataFrame({"s": ["b", "a", "c", "a", "b"], "n": [1, 2, 3, 4, 5]})
        got = (
            df.lazy()
            .sort("s", "n", descending=True)
            .head(3)
            .collect(use_physical_planner=True)
        )
        exp = df.sort_values(["s", "n"], ascending=False).reset_index(drop=True).head(3)
        assert got["s"].tolist() == exp["s"].tolist()
        assert got["n"].tolist() == exp["n"].tolist()

    def test_multikey_nullable_string_does_not_crash(self):
        df = pd.DataFrame({"s": ["b", None, "a", "c", None], "n": [1, 2, 3, 4, 5]})
        got = df.lazy().sort("s", "n").collect(use_physical_planner=True)
        exp = df.sort_values(["s", "n"]).reset_index(drop=True)
        assert got["n"].tolist() == exp["n"].tolist()


class TestDuplicateOutputNames:
    """Regression: duplicate output column names must raise, not silently drop
    a column (the schema is dict-backed)."""

    def test_duplicate_alias_raises(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": [10, 20, 30]})
        with pytest.raises(ValueError, match="[Dd]uplicate output column"):
            df.lazy(col("a").alias("x"), col("b").alias("x")).collect(
                use_physical_planner=False
            )

    def test_rename_collision_raises(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": [10, 20, 30]})
        with pytest.raises(ValueError, match="[Dd]uplicate output column"):
            df.lazy().rename({"a": "x", "b": "x"}).collect(use_physical_planner=False)


class TestCodedGroupByMinMax:
    # min/max on NumPy value columns run on the coded group-by (pandas'
    # libgroupby kernel) instead of falling back to eager pandas.
    @pytest.mark.parametrize("keys", [["k"], ["s"], ["k", "s"]])
    def test_matches_eager_without_fallback(self, keys):
        rng = np.random.default_rng(0)
        df = pd.DataFrame(
            {
                "k": rng.integers(0, 5, 1000).astype(float),
                "s": rng.choice(["a", "b", None], 1000),
                "f": rng.normal(size=1000),
                "i": rng.integers(-50, 50, 1000),
                "u": rng.integers(0, 9, 1000).astype("uint8"),
                "f32": rng.normal(size=1000).astype("float32"),
            }
        )
        df.loc[df["k"] == 3, "f"] = np.nan  # an all-NaN group
        df.loc[::7, "k"] = np.nan  # dropped null keys
        df.loc[::5, "f"] = np.nan
        values = ["f", "i", "u", "f32"]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = (
                df.lazy()
                .group_by(*keys)
                .agg(
                    *[col(c).min().alias(f"{c}_min") for c in values],
                    *[col(c).max().alias(f"{c}_max") for c in values],
                )
                .collect(use_physical_planner=True)
            )
        gb = df.groupby(keys, sort=False)
        expected = pd.concat(
            {
                **{f"{c}_min": gb[c].min() for c in values},
                **{f"{c}_max": gb[c].max() for c in values},
            },
            axis=1,
        ).reset_index()
        tm.assert_frame_equal(
            result.sort_values(keys).reset_index(drop=True),
            expected.sort_values(keys).reset_index(drop=True),
        )


class TestFrameStatsCache:
    def test_stats_reused_across_lazy_queries(self, monkeypatch):
        from pandas.lazy.optimize import cardinality

        calls = []
        real = cardinality.compute_column_stats

        def counting(series, *args, **kwargs):
            calls.append(series.name)
            return real(series, *args, **kwargs)

        monkeypatch.setattr(cardinality, "compute_column_stats", counting)
        df = pd.DataFrame({"a": np.arange(100) % 7, "b": np.arange(100.0)})
        for _ in range(3):
            df.lazy()._get_optimized_plan().column_statistics("a")
        assert calls == ["a"]

        # a changed dtype recomputes
        df["a"] = df["a"].astype("float64")
        df.lazy()._get_optimized_plan().column_statistics("a")
        assert calls == ["a", "a"]


class TestDeferredSelectionGroupBy:
    # A dense filter feeding a grouped aggregate hands its row mask to the
    # coded group-by instead of gathering the kept rows.
    @pytest.mark.parametrize("threshold", [-1.0, 0.0, 1.5])  # ~100%, ~50%, ~7%
    @pytest.mark.parametrize("n_keys", [3, 5000])
    def test_matches_eager(self, threshold, n_keys):
        rng = np.random.default_rng(1)
        n = 200_000
        df = pd.DataFrame(
            {
                "k": rng.integers(0, n_keys, n).astype(float),
                "s": rng.choice(["x", "y", "z"], n),
                "x": rng.normal(size=n),
                "v": rng.normal(size=n),
                "i": rng.integers(0, 100, n),
            }
        )
        df.loc[::11, "k"] = np.nan  # null keys dropped
        df.loc[::13, "v"] = np.nan  # NaN values skipped
        # key 0 only appears in rows the filter drops: it must not be a group,
        # and the others must be numbered by first appearance after the filter
        df.loc[df["k"] == 0, "x"] = -10.0
        result = (
            df.lazy()
            .filter(col("x") > threshold)
            .with_columns((col("v") * 2).alias("v2"))
            .group_by("k", "s")
            .agg(
                col("v2").sum().alias("sum"),
                col("v").mean().alias("mean"),
                col("i").count().alias("count"),
                col("i").min().alias("min"),
                col("v").max().alias("max"),
            )
            .collect(use_physical_planner=True)
        )
        kept = df[df["x"] > threshold].assign(v2=lambda d: d["v"] * 2)
        gb = kept.groupby(["k", "s"], sort=False)
        expected = pd.DataFrame(
            {
                "sum": gb["v2"].sum(),
                "mean": gb["v"].mean(),
                "count": gb["i"].count(),
                "min": gb["i"].min(),
                "max": gb["v"].max(),
            }
        ).reset_index()
        tm.assert_frame_equal(result, expected)


class TestParallelKernels:
    def test_parallel_arrow_string_predicates_match_eager(self, monkeypatch):
        from pandas.lazy.backends.arrow import core as arrow_core

        monkeypatch.setattr(arrow_core, "_PARALLEL_ELEMENTWISE_MIN_ROWS", 10)
        rng = np.random.default_rng(2)
        df = pd.DataFrame(
            {
                "s": pd.array(rng.choice(["MAIL", "SHIP", "AIR", None], 1001)),
                "v": np.arange(1001.0),
            }
        )
        result = (
            df.lazy()
            .filter(col("s").isin(["MAIL", "SHIP"]) | (col("s") == "AIR"))
            .collect(use_physical_planner=True)
        )
        kept = df[df["s"].isin(["MAIL", "SHIP"]) | (df["s"] == "AIR")]
        tm.assert_frame_equal(result, kept.reset_index(drop=True))

    @pytest.mark.parametrize("clustered", [True, False])
    def test_grouped_nunique_parallel_matches_eager(self, monkeypatch, clustered):
        from pandas.lazy.physical.groupby import gates as gb_mod_gates

        monkeypatch.setattr(gb_mod_gates, "PARALLEL_GROUPBY_MIN_ROWS", 10)
        rng = np.random.default_rng(3)
        n = 5000
        keys = (
            np.sort(rng.integers(0, 400, n)) if clustered else rng.integers(0, 400, n)
        )
        df = pd.DataFrame({"k": keys, "v": rng.integers(0, 30, n).astype(float)})
        df.loc[::9, "v"] = np.nan
        result = (
            df.lazy()
            .group_by("k")
            .agg(col("v").n_unique().alias("nu"))
            .collect(use_physical_planner=True)
        )
        expected = df.groupby("k", sort=False)["v"].nunique().rename("nu").reset_index()
        tm.assert_frame_equal(result, expected)

    @pytest.mark.parametrize("sorted_keys", [True, False])
    @pytest.mark.parametrize("key_hi", [700, 20])  # short runs; runs > 32 rows
    def test_sorted_key_int_nunique_matches_eager(
        self, monkeypatch, sorted_keys, key_hi
    ):
        from pandas.lazy.physical.groupby import (
            aggregate as gb_mod,
            gates as gb_mod_gates,
        )

        monkeypatch.setattr(gb_mod_gates, "PARALLEL_GROUPBY_MIN_ROWS", 10)
        calls = []
        orig = gb_mod._sorted_key_aggs

        def spy(*args):
            res = orig(*args)
            calls.append(res is not None)
            return res

        monkeypatch.setattr(gb_mod, "_sorted_key_aggs", spy)
        rng = np.random.default_rng(4)
        n = 6000
        keys = rng.integers(-50, key_hi, n)
        if sorted_keys:
            keys = np.sort(keys)
        df = pd.DataFrame(
            {"k": keys, "a": rng.integers(-5, 9, n), "b": rng.integers(0, 3, n)}
        )
        result = (
            df.lazy()
            .group_by("k")
            .agg(
                col("a").n_unique().alias("na"),
                col("b").n_unique().alias("nb"),
                col("a").n_unique().alias("na2"),
            )
            .collect(use_physical_planner=True)
        )
        g = df.groupby("k", sort=False)
        expected = pd.DataFrame(
            {
                "k": g["a"].nunique().index.to_numpy(),
                "na": g["a"].nunique().to_numpy(),
                "nb": g["b"].nunique().to_numpy(),
                "na2": g["a"].nunique().to_numpy(),
            }
        )
        tm.assert_frame_equal(result, expected)
        assert any(calls) == sorted_keys

    @pytest.mark.parametrize("with_nan", [False, True])
    def test_sorted_key_float_sum_mean_matches_eager(self, monkeypatch, with_nan):
        # the fused run-sum kernel; a NaN anywhere sends the whole aggregate
        # to the skip-NaN general path
        from pandas.lazy.physical.groupby import (
            aggregate as gb_mod,
            gates as gb_mod_gates,
        )

        monkeypatch.setattr(gb_mod_gates, "PARALLEL_GROUPBY_MIN_ROWS", 10)
        calls = []
        orig = gb_mod._sorted_key_aggs

        def spy(*args):
            res = orig(*args)
            calls.append(res is not None)
            return res

        monkeypatch.setattr(gb_mod, "_sorted_key_aggs", spy)
        rng = np.random.default_rng(8)
        n = 6000
        df = pd.DataFrame(
            {"k": np.sort(rng.integers(0, 900, n)), "v": rng.uniform(0, 50, n)}
        )
        if with_nan:
            df.loc[4321, "v"] = np.nan
        result = (
            df.lazy()
            .group_by("k")
            .agg(col("v").sum().alias("s"), col("v").mean().alias("m"))
            .collect(use_physical_planner=True)
        )
        g = df.groupby("k", sort=False)["v"]
        expected = pd.DataFrame(
            {"k": g.sum().index.to_numpy(), "s": g.sum().values, "m": g.mean().values}
        )
        tm.assert_frame_equal(result, expected, check_exact=False)
        assert any(calls) == (not with_nan)


class TestSharedSubplanPruning:
    def test_shared_filter_keeps_only_needed_columns(self):
        from pandas.lazy.plan import Project

        rng = np.random.default_rng(5)
        n = 2000
        df = pd.DataFrame(
            {
                "k": rng.integers(0, 50, n),
                "v": rng.integers(0, 10, n),
                "a": rng.random(n),
                "b": rng.random(n),
                "s": pd.array(rng.choice(["x", "y"], n)),
            }
        )
        late = df.lazy().filter(col("a") > col("b"))
        per_key = late.group_by("k").agg(col("v").n_unique().alias("nv"))
        q = late.select("k", "v").join(per_key, on="k")
        plan = q._get_optimized_plan()

        shared = []

        def walk(node, seen):
            if id(node) in seen:
                shared.append(node)
                return
            seen.add(id(node))
            for c in node.children():
                walk(c, seen)

        walk(plan, set())
        assert shared
        assert isinstance(shared[0], Project)
        assert set(shared[0].resolve_schema().names) == {"k", "v"}

        result = q.collect(use_physical_planner=True)
        lf = df[df["a"] > df["b"]]
        nv = lf.groupby("k", sort=False)["v"].nunique().rename("nv").reset_index()
        expected = lf[["k", "v"]].merge(nv, on="k")
        tm.assert_frame_equal(result, expected.reset_index(drop=True))


class TestSortedKeyAggs:
    @pytest.mark.parametrize("sorted_keys", [True, False])
    def test_moments_and_extremes_match_eager(self, monkeypatch, sorted_keys):
        from pandas.lazy.physical.groupby import (
            aggregate as gb_mod,
            gates as gb_mod_gates,
        )

        monkeypatch.setattr(gb_mod_gates, "PARALLEL_GROUPBY_MIN_ROWS", 10)
        calls = []
        orig = gb_mod._sorted_key_aggs

        def spy(*args):
            res = orig(*args)
            calls.append(res is not None)
            return res

        monkeypatch.setattr(gb_mod, "_sorted_key_aggs", spy)
        rng = np.random.default_rng(6)
        n = 7000
        keys = rng.integers(0, 900, n)
        if sorted_keys:
            keys = np.sort(keys)
        df = pd.DataFrame(
            {
                "k": keys,
                "q": rng.integers(1, 50, n),
                "x": rng.random(n) * 100,
            }
        )
        result = (
            df.lazy()
            .group_by("k")
            .agg(
                col("q").sum().alias("sq"),
                col("x").sum().alias("sx"),
                col("x").mean().alias("mx"),
                col("q").count().alias("cq"),
                col("x").min().alias("lo"),
                col("q").max().alias("hi"),
            )
            .collect(use_physical_planner=True)
        )
        g = df.groupby("k", sort=False)
        expected = pd.DataFrame(
            {
                "k": g.size().index.to_numpy(),
                "sq": g["q"].sum().to_numpy(),
                "sx": g["x"].sum().to_numpy(),
                "mx": g["x"].mean().to_numpy(),
                "cq": g["q"].count().to_numpy(),
                "lo": g["x"].min().to_numpy(),
                "hi": g["q"].max().to_numpy(),
            }
        )
        tm.assert_frame_equal(result, expected, check_exact=False)
        assert any(calls) == sorted_keys

    def test_nan_values_fall_back(self, monkeypatch):
        from pandas.lazy.physical.groupby import gates as gb_mod_gates

        monkeypatch.setattr(gb_mod_gates, "PARALLEL_GROUPBY_MIN_ROWS", 10)
        df = pd.DataFrame({"k": np.repeat(np.arange(100), 3), "x": np.arange(300.0)})
        df.loc[::7, "x"] = np.nan
        result = (
            df.lazy()
            .group_by("k")
            .agg(col("x").sum().alias("s"), col("x").count().alias("c"))
            .collect(use_physical_planner=True)
        )
        g = df.groupby("k", sort=False)["x"]
        expected = pd.DataFrame(
            {"k": np.arange(100), "s": g.sum().to_numpy(), "c": g.count().to_numpy()}
        )
        tm.assert_frame_equal(result, expected)


class TestDatetimeLiteralCompare:
    @pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
    def test_range_filter_matches_eager(self, monkeypatch, unit):
        from pandas.lazy.backends import array_eval

        monkeypatch.setattr(array_eval, "_PARALLEL_UFUNC_MIN_ROWS", 10)
        rng = np.random.default_rng(7)
        dt = (
            pd.to_datetime("2020-01-01")
            + pd.to_timedelta(rng.integers(0, 10**9, 5000), unit="ms")
        ).astype(f"M8[{unit}]")
        df = pd.DataFrame({"dt": dt, "v": np.arange(5000)})
        # an exact literal, and one finer than the column unit
        for lo in (
            pd.Timestamp("2020-03-01"),
            pd.Timestamp("2020-03-01 00:00:00.0005"),
        ):
            hi = pd.Timestamp("2020-06-01")
            result = (
                df.lazy()
                .filter((col("dt") >= lo) & (col("dt") < hi))
                .collect(use_physical_planner=True)
            )
            expected = df[(df["dt"] >= lo) & (df["dt"] < hi)].reset_index(drop=True)
            tm.assert_frame_equal(result, expected)


class TestIntDistinct:
    @pytest.mark.parametrize("layout", ["sorted", "dense", "sparse"])
    def test_first_occurrence_matches_eager(self, layout):
        rng = np.random.default_rng(8)
        k = rng.integers(0, 300, 4000)
        if layout == "sorted":
            k = np.sort(k)
        elif layout == "sparse":
            k = k * 10**12
        df = pd.DataFrame({"k": k, "v": np.arange(4000)})
        result = df.lazy().select("k").distinct().collect(use_physical_planner=True)
        expected = df[["k"]].drop_duplicates().reset_index(drop=True)
        tm.assert_frame_equal(result, expected)

    def test_helper(self):
        from pandas.lazy.physical.distinct.equality import first_rows_of_numbers

        a = np.array([5, 3, 5, 1, 3, 9])
        assert first_rows_of_numbers(a).tolist() == [0, 1, 3, 5]
        assert first_rows_of_numbers(np.array([1, 1, 2, 2, 2, 7])).tolist() == [0, 2, 5]
        assert first_rows_of_numbers(np.array([2**60, 0, 5])) is None

    def test_count_skips_nan_on_fast_path(self, monkeypatch):
        from pandas.lazy.physical.groupby import (
            aggregate as gb_mod,
            gates as gb_mod_gates,
        )

        monkeypatch.setattr(gb_mod_gates, "PARALLEL_GROUPBY_MIN_ROWS", 10)
        calls = []
        orig = gb_mod._sorted_key_aggs

        def spy(*args):
            res = orig(*args)
            calls.append(res is not None)
            return res

        monkeypatch.setattr(gb_mod, "_sorted_key_aggs", spy)
        df = pd.DataFrame({"k": np.repeat(np.arange(100), 3), "x": np.arange(300.0)})
        df.loc[::7, "x"] = np.nan
        df.loc[df["k"] == 5, "x"] = np.nan
        result = (
            df.lazy()
            .group_by("k")
            .agg(col("x").count().alias("c"))
            .collect(use_physical_planner=True)
        )
        expected = pd.DataFrame(
            {"k": np.arange(100), "c": df.groupby("k")["x"].count().to_numpy()}
        )
        tm.assert_frame_equal(result, expected)
        assert any(calls)


class TestDependentGroupKeys:
    def _frames(self, rng, dup_key=False):
        nc = 300
        cust = pd.DataFrame(
            {
                "c_key": np.arange(nc),
                "c_name": pd.array([f"c{i}" for i in range(nc)], dtype="string"),
                "c_nat": rng.integers(0, 5, nc),
                "c_bal": rng.random(nc),
            }
        )
        cust.loc[7, "c_name"] = None  # eager drops this group
        if dup_key:
            cust.loc[3, "c_key"] = 4
        nat = pd.DataFrame({"n_key": np.arange(5), "n_name": ["A", "B", "C", "D", "E"]})
        orders = pd.DataFrame(
            {"o_cust": rng.integers(0, nc, 4000), "amt": rng.random(4000)}
        )
        return cust, nat, orders

    def _query(self, cust, nat, orders):
        return (
            cust.lazy()
            .join(orders.lazy(), left_on="c_key", right_on="o_cust")
            .join(nat.lazy(), left_on="c_nat", right_on="n_key")
            .group_by("c_key", "c_name", "n_name", "c_bal")
            .agg(col("amt").sum().alias("rev"))
        )

    def _eager(self, cust, nat, orders):
        m = cust.merge(orders, left_on="c_key", right_on="o_cust").merge(
            nat, left_on="c_nat", right_on="n_key"
        )
        return (
            m.groupby(["c_key", "c_name", "n_name", "c_bal"], sort=False)["amt"]
            .sum()
            .rename("rev")
            .reset_index()
        )

    @pytest.mark.parametrize("dup_key", [False, True])
    def test_arrow_columns(self, monkeypatch, dup_key):
        pa = pytest.importorskip("pyarrow")
        # (TPC-H q10) the same for Arrow columns, where NaN is a missing key too
        cust, nat, orders = self._frames(np.random.default_rng(9), dup_key)
        cust["c_bal"] = cust["c_bal"].mask(cust["c_bal"] < 0.1)
        cust, nat, orders = (
            pa.Table.from_pandas(df).to_pandas(types_mapper=pd.ArrowDtype)
            for df in (cust, nat, orders)
        )
        balances = pa.array(cust["c_bal"].to_numpy(dtype="float64", na_value=np.nan))
        cust["c_bal"] = pd.array(balances, dtype="double[pyarrow]")
        done = []
        whole = aggregate.PhysicalHashAggregate._execute_dependent_keys

        def noted(self, *args):
            done.append(whole(self, *args))
            return done[-1]

        monkeypatch.setattr(
            aggregate.PhysicalHashAggregate, "_execute_dependent_keys", noted
        )
        query = self._query(cust, nat, orders)
        result = query.collect()
        assert [found is None for found in done] == [dup_key]
        expected = query.collect(optimize=False, use_physical_planner=False)
        keys = ["c_key", "c_name", "n_name", "c_bal"]
        tm.assert_frame_equal(
            result.sort_values(keys).reset_index(drop=True),
            expected.sort_values(keys).reset_index(drop=True),
        )
        assert result["c_bal"].notna().all()

    @pytest.mark.parametrize("dup_key", [False, True])
    def test_matches_eager(self, dup_key):
        from pandas.lazy.physical.groupby import aggregate as gb_mod
        from pandas.lazy.planning.planner import PhysicalPlanner

        cust, nat, orders = self._frames(np.random.default_rng(9), dup_key)
        q = self._query(cust, nat, orders)
        plan = PhysicalPlanner().plan(q._get_optimized_plan())

        def find(n):
            if isinstance(n, gb_mod.PhysicalHashAggregate):
                return n
            for c in n.children():
                r = find(c)
                if r is not None:
                    return r

        agg = find(plan)
        assert set(agg.dependent_keys) == {"c_name", "n_name", "c_bal"}
        # the join chain leaves those keys for the aggregate to gather
        assert agg.deferred_keys
        result = q.collect(use_physical_planner=True)
        # same rows as eager; same order as the full-key lazy group-by
        expected = self._eager(cust, nat, orders)
        keys = ["c_key", "c_name", "n_name", "c_bal"]
        tm.assert_frame_equal(
            result.sort_values(keys).reset_index(drop=True),
            expected.sort_values(keys).reset_index(drop=True),
        )
        from pandas.lazy.optimize import fd as fd_mod

        orig = fd_mod.dependent_group_keys
        fd_mod.dependent_group_keys = lambda *a: None
        try:
            full = self._query(cust, nat, orders).collect(use_physical_planner=True)
        finally:
            fd_mod.dependent_group_keys = orig
        tm.assert_frame_equal(result, full)

    def test_non_key_determinant_not_used(self):
        df = pd.DataFrame({"a": [1, 1, 2], "b": ["x", "y", "z"], "v": [1.0, 2, 3]})
        from pandas.lazy.optimize.fd import dependent_group_keys

        plan = df.lazy().group_by("a", "b").agg(col("v").sum().alias("s"))
        logical = plan._get_optimized_plan()
        assert dependent_group_keys(logical.children()[0], ["a", "b"]) is None


class TestSourceIndexRead:
    """A frame scan builds the frame's index only when something reads it:
    the result keeps it, or a reset_index makes it a column."""

    def test_scan_leaves_unread_index_out(self):
        from pandas.lazy.backends.types import INDEX_COL_NAME
        from pandas.lazy.physical.base import ExecutionContext
        from pandas.lazy.physical.scan.frame import PhysicalScan
        from pandas.lazy.types import Schema

        df = pd.DataFrame({"a": [1, 2, 3]}, index=[10, 20, 30])
        scan = PhysicalScan(df=df, schema=Schema.from_dataframe(df))
        assert INDEX_COL_NAME in scan.execute(ExecutionContext())
        unread = scan.execute(ExecutionContext(source_index_read=False))
        assert set(unread) == {"a"}
        # with no data column the index carries the row count
        empty = PhysicalScan(df=df, schema=Schema.from_dataframe(df), columns=())
        assert INDEX_COL_NAME in empty.execute(
            ExecutionContext(source_index_read=False)
        )

    @pytest.mark.parametrize(
        "index",
        [
            pd.Index([10, 20, 30, 40]),
            pd.MultiIndex.from_arrays([[1, 1, 2, 2], list("abab")], names=["x", "y"]),
        ],
    )
    def test_results_keep_reading_the_index(self, index):
        df = pd.DataFrame({"a": [1, 2, 3, 4], "b": [4.0, 3.0, 2.0, 1.0]}, index=index)
        lf = df.lazy().filter(col("a") > 1)
        kept = lf.collect(preserve_index=True)
        tm.assert_frame_equal(kept, df[df["a"] > 1])
        plain = lf.collect()
        tm.assert_frame_equal(plain, df[df["a"] > 1].reset_index(drop=True))
        reset = lf.reset_index().collect()
        tm.assert_frame_equal(reset, df[df["a"] > 1].reset_index(), check_dtype=False)
        # a count of no column still counts the rows
        assert lf.select(col("a").count().alias("n")).collect().iloc[0, 0] == 3
        assert df.lazy().select(lit(1).alias("one")).collect().shape == (4, 1)
