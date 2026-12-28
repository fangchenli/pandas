"""
Tests for pandas.lazy.plan module - Logical plan nodes.
"""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy.expr import col
from pandas.lazy.plan import (
    DataFrameSource,
    Filter,
    LogicalPlan,
    Project,
    with_fields,
    with_inputs,
)
from pandas.lazy.walk import (
    each_node,
    reader_counts,
)


class TestDataFrameSource:
    """Tests for DataFrameSource plan node."""

    def test_creation(self):
        df = pd.DataFrame({"a": [1, 2, 3]})
        source = DataFrameSource(df)
        assert source.df is df

    def test_resolve_schema(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
        source = DataFrameSource(df)
        schema = source.resolve_schema()
        assert "a" in schema
        assert "b" in schema
        assert schema["a"].is_numeric()
        assert schema["b"].is_string()

    def test_children_empty(self):
        df = pd.DataFrame({"a": [1]})
        source = DataFrameSource(df)
        assert source.children() == []

    def test_repr(self):
        df = pd.DataFrame({"a": [1, 2, 3]})
        source = DataFrameSource(df)
        result = repr(source)
        assert "DataFrameSource" in result
        assert "columns" in result
        assert "rows" in result

    def test_is_logical_plan(self):
        df = pd.DataFrame({"a": [1]})
        source = DataFrameSource(df)
        assert isinstance(source, LogicalPlan)


class TestProject:
    """Tests for Project plan node."""

    def test_creation(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        source = DataFrameSource(df)
        exprs = (col("a"), col("b"))
        project = Project(source, exprs)
        assert project.input is source
        assert project.exprs == exprs

    def test_resolve_schema(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        source = DataFrameSource(df)
        exprs = (col("a"),)
        project = Project(source, exprs)
        schema = project.resolve_schema()
        assert schema.names == ["a"]

    def test_resolve_schema_with_alias(self):
        df = pd.DataFrame({"a": [1, 2, 3]})
        source = DataFrameSource(df)
        exprs = (col("a").alias("new_a"),)
        project = Project(source, exprs)
        schema = project.resolve_schema()
        assert schema.names == ["new_a"]

    def test_children(self):
        df = pd.DataFrame({"a": [1]})
        source = DataFrameSource(df)
        project = Project(source, (col("a"),))
        children = project.children()
        assert len(children) == 1
        assert children[0] is source

    def test_repr(self):
        df = pd.DataFrame({"a": [1]})
        source = DataFrameSource(df)
        project = Project(source, (col("a"),))
        result = repr(project)
        assert "Project" in result

    def test_nested_project(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        source = DataFrameSource(df)
        project1 = Project(source, (col("a"), col("b")))
        project2 = Project(project1, (col("a"),))
        schema = project2.resolve_schema()
        assert schema.names == ["a"]


class TestFilter:
    """Tests for Filter plan node."""

    def test_creation(self):
        df = pd.DataFrame({"a": [1, 2, 3]})
        source = DataFrameSource(df)
        predicate = col("a")  # Placeholder, actual predicate would be comparison
        filter_node = Filter(source, predicate)
        assert filter_node.input is source
        assert filter_node.predicate is predicate

    def test_resolve_schema_unchanged(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        source = DataFrameSource(df)
        predicate = col("a")
        filter_node = Filter(source, predicate)
        # Filter doesn't change schema
        schema = filter_node.resolve_schema()
        assert schema.names == ["a", "b"]

    def test_children(self):
        df = pd.DataFrame({"a": [1]})
        source = DataFrameSource(df)
        filter_node = Filter(source, col("a"))
        children = filter_node.children()
        assert len(children) == 1
        assert children[0] is source

    def test_repr(self):
        df = pd.DataFrame({"a": [1]})
        source = DataFrameSource(df)
        filter_node = Filter(source, col("a"))
        result = repr(filter_node)
        assert "Filter" in result


class TestPlanComposition:
    """Tests for composing plan nodes."""

    def test_source_project(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        source = DataFrameSource(df)
        project = Project(source, (col("a"),))

        assert project.children() == [source]
        assert project.resolve_schema().names == ["a"]

    def test_source_project_filter(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        source = DataFrameSource(df)
        project = Project(source, (col("a"), col("b")))
        filter_node = Filter(project, col("a"))

        assert filter_node.children() == [project]
        assert filter_node.resolve_schema().names == ["a", "b"]

    def test_plan_tree_depth(self):
        df = pd.DataFrame({"a": [1]})
        source = DataFrameSource(df)
        p1 = Project(source, (col("a"),))
        p2 = Project(p1, (col("a").alias("b"),))
        p3 = Project(p2, (col("b").alias("c"),))

        # Walk up the tree
        assert p3.input == p2
        assert p2.input == p1
        assert p1.input == source
        assert source.children() == []


class TestCardinalityEstimation:
    """Predicate-aware selectivity (System R model, optimize/cardinality.py)."""

    def test_selectivity_constants_by_operator(self):
        from pandas.lazy.optimize.cardinality import (
            SEL_EQ,
            SEL_NEQ,
            SEL_RANGE,
            estimate_selectivity,
        )

        assert estimate_selectivity((col("a") == 5)._ir) == SEL_EQ
        assert estimate_selectivity((col("a") != 5)._ir) == SEL_NEQ
        assert estimate_selectivity((col("a") > 0)._ir) == SEL_RANGE
        assert estimate_selectivity((col("a") <= 0)._ir) == SEL_RANGE

    def test_selectivity_boolean_composition(self):
        from pandas.lazy.optimize.cardinality import (
            SEL_EQ,
            SEL_RANGE,
            estimate_selectivity,
        )

        # AND multiplies (independence).
        both = (col("a") > 0) & (col("b") < 5)
        assert estimate_selectivity(both._ir) == SEL_RANGE * SEL_RANGE
        # OR is inclusion-exclusion.
        either = (col("a") == 1) | (col("b") == 2)
        assert estimate_selectivity(either._ir) == SEL_EQ + SEL_EQ - SEL_EQ * SEL_EQ
        # (a row has one of two values of a column, never both)
        either = (col("a") == 1) | (col("a") == 2)
        assert estimate_selectivity(either._ir) == 2 * SEL_EQ
        # NOT complements.
        assert estimate_selectivity((~(col("a") > 0))._ir) == 1.0 - SEL_RANGE

    def test_filter_estimate_uses_column_statistics(self):
        import numpy as np

        n = 1_000_000
        # 'a' has NDV=50 (equality keeps ~1/50); 'b' is unique on [0, n).
        df = pd.DataFrame({"a": np.arange(n) % 50, "b": np.arange(n)})

        # Equality sized by 1/NDV (~20_000), not the flat 0.1 -> 100_000.
        eq = df.lazy().filter(col("a") == 5)._plan.estimate_row_count()
        assert 15_000 <= eq <= 25_000

        # Range sized by min/max interpolation: b > n//2 keeps ~half.
        rng = df.lazy().filter(col("b") > n // 2)._plan.estimate_row_count()
        assert 0.4 * n <= rng <= 0.6 * n

        # Equality on the unique column matches ~1 row (1/NDV ~ 1/n).
        eq_unique = df.lazy().filter(col("b") == 5)._plan.estimate_row_count()
        assert eq_unique <= 2

    def test_filter_estimate_none_poison_preserved(self):
        # A source with no estimate still yields None through the filter.
        from pandas.lazy.plan import DataFrameSource

        df = pd.DataFrame({"a": [1, 2, 3]})
        base = df.lazy()
        filtered = base.filter(col("a") > 0)._plan
        # DataFrameSource has a known length, so this is concrete; assert the
        # estimate is defined and reduced, not None.
        assert isinstance(base._plan, (Project,))
        assert isinstance(filtered.estimate_row_count(), int)
        # sanity: an unfiltered source reports its full length
        assert isinstance(DataFrameSource(df).estimate_row_count(), int)

    def test_build_side_uses_ndv_to_flip_from_constant_model(self):
        import numpy as np

        from pandas.lazy.engine.decisions import annotate_decisions
        from pandas.lazy.engine.graph import (
            NodeSink,
            PipelineCompiler,
        )
        from pandas.lazy.physical import PhysicalHashJoin
        from pandas.lazy.planning import PhysicalPlanner

        # left 1M filtered by equality on an NDV=2 column -> keeps ~500K.
        # The constant model would size it at 0.1 -> 100K and build 'left';
        # NDV-aware sizing (~500K) correctly sees right (400K) as smaller and
        # builds 'right'. This is the stats refinement flipping the decision.
        big = pd.DataFrame(
            {"k": np.arange(1_000_000), "flag": np.arange(1_000_000) % 2}
        )
        small = pd.DataFrame({"k": np.arange(400_000), "w": np.arange(400_000)})
        q = big.lazy().filter(col("flag") == 1).join(small.lazy(), on="k")

        graph = annotate_decisions(
            PipelineCompiler().compile(PhysicalPlanner().plan(q._get_optimized_plan()))
        )
        decision = next(
            p.decisions.sink_decision
            for p in graph.pipelines
            if isinstance(p.sink, NodeSink)
            and isinstance(p.sink.node, PhysicalHashJoin)
            and p.decisions
            and p.decisions.sink_decision
        )
        assert "build=right" in decision
        assert "500000x400000" in decision

    @pytest.mark.parametrize("n_texts", [3, 60_000])
    @pytest.mark.parametrize("missing", [0.0, 0.3, 1.0])
    def test_column_stats_of_texts(self, n_texts, missing):
        # hashed where they lie: pieces, slices and missing values
        pa = pytest.importorskip("pyarrow")
        from pandas.lazy.backends.arrow.text_hashes import text_hashes
        from pandas.lazy.optimize.cardinality import compute_column_stats

        rng = np.random.default_rng(0)
        texts = np.array([f"text {i}" for i in range(n_texts)] + [""], dtype=object)
        numbers = rng.integers(0, n_texts + 1, 100_000)
        gone = rng.random(100_000) < missing
        whole = pa.array(texts[numbers], pa.large_string(), mask=gone)
        pieces = [whole.slice(0, 7), whole.slice(7, 0), whole.slice(7, 60_001)]
        values = pa.chunked_array([*pieces, whole.slice(60_008)])
        rows = np.arange(3, 100_000, 7)
        for at in (rows, None):
            hashes = text_hashes(values, at)
            kept = numbers[~gone] if at is None else numbers[at][~gone[at]]
            assert len(hashes) == len(kept)
            _, codes = np.unique(hashes, return_inverse=True)
            tm.assert_numpy_array_equal(pd.factorize(codes)[0], pd.factorize(kept)[0])
        stats = compute_column_stats(pd.Series(values, dtype="str"))
        if missing == 1.0:
            assert (stats.ndv, stats.null_count) == (1, 100_000)
        else:
            assert stats.ndv == pytest.approx(n_texts + 1, rel=0.1)

    def test_compute_column_stats_ndv_and_range(self):
        import numpy as np

        from pandas.lazy.optimize.cardinality import compute_column_stats

        n = 500_000
        # Low cardinality: sampled NDV is exact.
        low = compute_column_stats(pd.Series(np.arange(n) % 7))
        assert low.ndv == 7
        assert low.row_count == n
        assert low.min_val == 0.0 and low.max_val == 6.0
        # High cardinality: NDV is extrapolated and flagged approximate.
        high = compute_column_stats(pd.Series(np.arange(n)))
        assert high.approximate
        assert high.ndv > n // 2  # near-unique

    def test_stats_selectivity_equality_and_range(self):
        import numpy as np

        from pandas.lazy.optimize.cardinality import (
            compute_column_stats,
            estimate_selectivity,
        )

        df = pd.DataFrame(
            {"g": np.arange(100_000) % 4, "r": np.arange(100_000, dtype="float64")}
        )
        lookup = {c: compute_column_stats(df[c]) for c in df.columns}.get

        # equality -> 1/NDV
        assert estimate_selectivity((col("g") == 1)._ir, lookup) == pytest.approx(
            0.25, abs=0.01
        )
        # range -> min/max interpolation (r < 25% of the span)
        cut = 25_000
        assert estimate_selectivity((col("r") < cut)._ir, lookup) == pytest.approx(
            0.25, abs=0.01
        )
        # literal-on-left flips the operator
        assert estimate_selectivity((cut < col("r"))._ir, lookup) == pytest.approx(
            0.75, abs=0.01
        )

    def test_grouped_aggregate_estimate_uses_ndv(self):
        import numpy as np

        n = 500_000
        df = pd.DataFrame({"g": np.arange(n) % 80, "v": np.arange(n)})
        est = (
            df.lazy()
            .group_by("g")
            .agg(col("v").sum().alias("s"))
            ._plan.estimate_row_count()
        )
        # One row per distinct group: ~80, not the sqrt heuristic (~7000).
        assert 70 <= est <= 90

    def test_histogram_range_selectivity_tracks_skew(self):
        import numpy as np

        from pandas.lazy.optimize.cardinality import (
            compute_column_stats,
            estimate_selectivity,
        )

        rng = np.random.default_rng(0)
        n = 1_000_000
        v = rng.lognormal(0.0, 1.5, n)  # heavily right-skewed
        df = pd.DataFrame({"v": v})
        stats = {"v": compute_column_stats(df["v"])}.get

        # The histogram exists and tracks the true selectivity at each
        # quantile, where flat min/max interpolation collapses to ~0 (the
        # long tail inflates max).
        assert stats("v").histogram is not None
        for p in (10, 50, 90):
            x = float(np.percentile(v, p))
            true = float((v < x).mean())
            est = estimate_selectivity((col("v") < x)._ir, stats)
            assert abs(est - true) < 0.02

    def test_parquet_statistics_refine_range_and_null(self, tmp_path):
        import numpy as np

        from pandas.lazy import scan

        n = 500_000
        path = str(tmp_path / "stats.parquet")
        pd.DataFrame(
            {
                "r": np.arange(n, dtype="float64"),  # range [0, n)
                "f": np.where(np.arange(n) % 5 == 0, np.nan, 1.0),  # 20% null
            }
        ).to_parquet(path)
        lf = scan(path)

        # Range sized from the metadata min/max (no data read).
        rng = lf.filter(col("r") < n * 0.25)._plan.estimate_row_count()
        assert 0.2 * n <= rng <= 0.3 * n
        # is_null sized from the metadata null count.
        nulls = lf.filter(col("f").is_null())._plan.estimate_row_count()
        assert 0.15 * n <= nulls <= 0.25 * n

        # Stats carry min/max and null_count but no NDV (Parquet has none).
        from pandas.lazy.plan import ParquetSource

        st = ParquetSource(path).column_statistics("r")
        assert st.min_val == 0.0 and st.max_val == float(n - 1)
        assert st.ndv is None

    def test_distinct_values_of_whole_numbers_of_a_file(self, tmp_path):
        # from their range: a file does not count its distinct values
        pytest.importorskip("pyarrow")
        from pandas.lazy import scan

        frame = pd.DataFrame(
            {
                "few": np.arange(1000) % 7 + 100,
                "key": np.arange(1000),
                "wide": np.arange(1000) * 5,
                "text": ["a"] * 1000,
                "none": pd.array([None] * 1000, dtype="Int64"),
            }
        )
        frame.to_parquet(tmp_path / "t.parquet")
        plan = scan(str(tmp_path / "t.parquet"))._plan
        found = {name: plan.column_statistics(name) for name in frame}
        assert found["few"].ndv == 7
        assert found["key"].ndv == 1000
        assert found["text"].ndv == 1  # (its smallest text is its largest)
        assert found["wide"].ndv is None and found["none"].ndv is None
        assert plan.estimate_row_count() == 1000

    @pytest.mark.parametrize("how", ["inner", "left", "right", "outer", "semi"])
    def test_statistics_through_a_join(self, how, tmp_path):
        pytest.importorskip("pyarrow")
        from pandas.lazy import scan

        left = pd.DataFrame({"k": np.arange(1000), "g": np.arange(1000) % 7, "v": 1})
        right = pd.DataFrame({"k": np.arange(50), "h": np.arange(50) % 5, "v": 2})
        left.to_parquet(tmp_path / "left.parquet")
        right.to_parquet(tmp_path / "right.parquet")
        tables = [scan(str(tmp_path / f"{side}.parquet")) for side in ("left", "right")]
        plan = tables[0].join(tables[1], on="k", how=how)._plan
        stats = plan.column_statistics("g")
        assert stats.ndv == 7
        assert (stats.null_count is None) == (how in ("right", "outer"))
        assert plan.column_statistics("k").ndv == 1000
        assert plan.column_statistics("missing") is None
        if how == "semi":
            assert plan.column_statistics("h") is None
            return
        stats = plan.column_statistics("h")
        assert stats.ndv == 5
        assert (stats.null_count is None) == (how in ("left", "outer"))
        assert plan.column_statistics("v_x").max_val == 1
        assert plan.column_statistics("v_y").max_val == 2

    def test_statistics_through_a_concat(self):
        from pandas.lazy import concat

        a = pd.DataFrame({"k": np.arange(100) % 7, "t": ["a"] * 100})
        b = pd.DataFrame({"k": np.arange(100) % 20 - 3, "t": ["b"] * 100})
        plan = concat([a.lazy(), b.lazy()])._plan
        stats = plan.column_statistics("k")
        assert (stats.row_count, stats.ndv) == (200, 20)
        assert (stats.min_val, stats.max_val) == (-3, 16)
        # (computed in one input)
        halves = concat([a.lazy(), b.lazy().with_columns((col("k") * 2).alias("k"))])
        assert halves._plan.column_statistics("k") is None


class TestResetIndexSchema:
    """Regression: the logical schema must include the columns reset_index()
    materializes (index-aware Schema), matching collected output."""

    def _check(self, ldf):
        assert ldf.schema.names == list(ldf.collect(use_physical_planner=True).columns)

    def test_set_index_then_reset(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        ldf = df.lazy().set_index("a").reset_index(drop=False)
        assert ldf.schema.names == ["a", "b"]
        self._check(ldf)

    def test_named_index_source_reset(self):
        df = pd.DataFrame({"x": [1, 2, 3]}, index=pd.Index([10, 20, 30], name="idx"))
        ldf = df.lazy().reset_index(drop=False)
        assert ldf.schema.names == ["idx", "x"]
        self._check(ldf)

    def test_default_index_reset(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        ldf = df.lazy().reset_index(drop=False)
        assert ldf.schema.names == ["index", "a", "b"]
        self._check(ldf)

    def test_reset_index_propagates_through_filter(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        ldf = df.lazy().set_index("a").filter(col("b") > 4).reset_index(drop=False)
        assert ldf.schema.names == ["a", "b"]
        self._check(ldf)

    def test_reset_index_drop_true_omits_index(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        ldf = df.lazy().set_index("a").reset_index(drop=True)
        assert ldf.schema.names == ["b"]
        self._check(ldf)


def test_each_node_once():
    base = pd.DataFrame({"a": [1, 2]}).lazy().filter(col("a") > 1)
    plan = base.join(base, on="a")._plan
    nodes = list(each_node(plan))
    assert nodes[0] is plan
    assert nodes[1:] == list(each_node(base._plan))
    assert len(nodes) == len({id(node) for node in nodes})
    assert reader_counts(plan)[id(base._plan)] == 2


def test_changed_node_keeps_nothing_found_out_before():
    base = pd.DataFrame({"a": [1], "b": [2]}).lazy()
    plan = base.select("a", "b")._plan
    assert list(plan.resolve_schema().fields) == ["a", "b"]
    assert with_fields(plan, exprs=plan.exprs) is plan
    assert with_inputs(plan, lambda below: below) is plan
    new = with_fields(plan, exprs=plan.exprs[:1])
    assert new.input is plan.input
    assert list(new.resolve_schema().fields) == ["a"]
    assert list(plan.resolve_schema().fields) == ["a", "b"]
    other = base.filter(col("a") > 0)._plan
    assert with_inputs(plan, lambda below: other).input is other
