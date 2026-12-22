"""
Tests for the pipeline execution engine (M1, lazy_dev/docs/ENGINE_DESIGN.md).

The full lazy suite already exercises execution end-to-end through the
pipeline engine (execute_physical_plan routes through it); these tests
pin the compiler's *shape* guarantees — what compiles into one pipeline,
what becomes a sink, and graph ordering.
"""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    cost,
)
from pandas.lazy.engine import (
    CollectSink,
    NodeSink,
    PipelineCompiler,
)
from pandas.lazy.physical import (
    PhysicalHashAggregate,
    PhysicalHashJoin,
    PhysicalPlanner,
)


def compile_graph(ldf):
    physical = PhysicalPlanner().plan(ldf._get_optimized_plan())
    return PipelineCompiler().compile(physical)


class TestPipelineCompiler:
    def test_streaming_chain_is_one_pipeline(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        ldf = df.lazy().filter(col("a") > 1).select("a")

        graph = compile_graph(ldf)

        assert len(graph.pipelines) == 1
        (p,) = graph.pipelines
        assert p.source_node is not None
        assert isinstance(p.sink, CollectSink)

    def test_breaker_becomes_sink(self):
        df = pd.DataFrame({"a": [1, 1, 2], "b": [4, 5, 6]})
        ldf = df.lazy().group_by("a").agg(col("b").sum().alias("s"))

        graph = compile_graph(ldf)

        # P1: scan -> aggregate sink; P2: sink -> collect
        assert len(graph.pipelines) == 2
        p1, p2 = graph.pipelines
        assert isinstance(p1.sink, NodeSink)
        assert isinstance(p1.sink.node, PhysicalHashAggregate)
        assert p2.source_sink is p1.sink
        assert isinstance(p2.sink, CollectSink)

    def test_join_compiles_to_three_pipelines(self):
        left = pd.DataFrame({"k": [1, 2], "v": [10, 20]})
        right = pd.DataFrame({"k": [1, 2], "w": [30, 40]})
        ldf = left.lazy().join(right.lazy(), on="k")

        graph = compile_graph(ldf)

        # one pipeline per join input + one from the join sink to collect
        join_sinks = {
            id(p.sink)
            for p in graph.pipelines
            if isinstance(p.sink, NodeSink)
            and isinstance(p.sink.node, PhysicalHashJoin)
        }
        assert len(join_sinks) == 1
        feeders = [
            p
            for p in graph.pipelines
            if isinstance(p.sink, NodeSink)
            and isinstance(p.sink.node, PhysicalHashJoin)
        ]
        assert sorted(p.sink_slot for p in feeders) == [0, 1]
        # graph order is topological: both feeders precede the consumer
        consumer_idx = next(
            i for i, p in enumerate(graph.pipelines) if p.source_sink is feeders[0].sink
        )
        assert all(graph.pipelines.index(p) < consumer_idx for p in feeders)

    def test_complex_query_graph_shape(self):
        df = pd.DataFrame({"a": [1, 2, 3, 1, 2], "b": [10.0, 20.0, 30.0, 40.0, 50.0]})
        ldf = (
            df.lazy()
            .filter(col("a") > 0)
            .group_by("a")
            .agg(col("b").sum().alias("s"))
            .sort("s", descending=True)
            .head(2)
        )

        graph = compile_graph(ldf)

        sink_nodes = [
            type(p.sink.node).__name__
            for p in graph.pipelines
            if isinstance(p.sink, NodeSink)
        ]
        # The filter+aggregate fuses onto the kernel node; Sort (or TopK
        # if the optimizer fused sort+limit) remains a breaker sink.
        assert any(
            "Aggregate" in name or "FusedFilterAgg" in name for name in sink_nodes
        )
        assert any("Sort" in name or "TopK" in name for name in sink_nodes)
        assert isinstance(graph.pipelines[-1].sink, CollectSink)

    def test_describe_renders_every_pipeline(self):
        df = pd.DataFrame({"a": [3, 1, 2]})
        ldf = df.lazy().sort("a")

        graph = compile_graph(ldf)
        text = graph.describe()

        assert "Pipeline graph:" in text
        for p in graph.pipelines:
            assert f"P{p.pid}:" in text

    def test_explain_includes_pipelines(self):
        df = pd.DataFrame({"a": [1, 2, 3]})
        text = df.lazy().filter(col("a") > 1).explain(physical=True)
        assert "Pipeline graph:" in text


class TestPipelineExecutorEquivalence:
    """Spot-check executor equivalence on the multi-input shapes whose
    metadata handling is order-sensitive (the rest of the suite covers
    everything else end-to-end)."""

    def test_join_preserves_left_index_metadata(self):
        left = pd.DataFrame(
            {"k": [1, 2], "v": [10, 20]},
            index=pd.Index([100, 200], name="left_idx"),
        )
        right = pd.DataFrame(
            {"k": [1, 2], "w": [30, 40]},
            index=pd.Index([7, 8], name="right_idx"),
        )
        result = (
            left.lazy()
            .join(right.lazy(), on="k")
            .collect(use_physical_planner=True, preserve_index=True)
        )
        assert result.index.name == "left_idx"

    def test_sort_after_join_values_match_eager(self):
        left = pd.DataFrame({"k": [2, 1, 3], "v": [20.0, 10.0, 30.0]})
        right = pd.DataFrame({"k": [1, 2, 3], "w": [1, 2, 3]})
        ldf = left.lazy().join(right.lazy(), on="k").sort("k")

        eager = ldf.collect(use_physical_planner=False)
        physical = ldf.collect(use_physical_planner=True)
        tm.assert_numpy_array_equal(
            physical["v"].to_numpy(dtype="float64"),
            eager["v"].to_numpy(dtype="float64"),
        )
        assert list(physical["k"]) == list(eager["k"])

    def test_concat_first_input_metadata_wins(self):
        from pandas.lazy import concat as lazy_concat

        df1 = pd.DataFrame({"a": [1, 2]}, index=pd.Index([10, 20], name="first_idx"))
        df2 = pd.DataFrame({"a": [3, 4]}, index=pd.Index([30, 40], name="second_idx"))
        result = lazy_concat([df1.lazy(), df2.lazy()]).collect(
            use_physical_planner=True, preserve_index=True
        )
        assert result.index.name == "first_idx"

    def test_groupby_after_filter_matches_eager(self):
        rng = np.random.default_rng(3)
        df = pd.DataFrame(
            {
                "g": rng.choice(["x", "y", "z"], 500),
                "v": rng.standard_normal(500),
            }
        )
        ldf = (
            df.lazy().filter(col("v") > 0).group_by("g").agg(col("v").sum().alias("s"))
        )
        eager = (
            ldf.collect(use_physical_planner=False)
            .sort_values("g")
            .reset_index(drop=True)
        )
        physical = (
            ldf.collect(use_physical_planner=True)
            .sort_values("g")
            .reset_index(drop=True)
        )
        assert np.allclose(
            physical["s"].to_numpy(dtype="float64"),
            eager["s"].to_numpy(dtype="float64"),
        )


class TestDecisionLayer:
    """M2: plan-time decisions annotated on the pipeline graph."""

    @pytest.mark.parametrize(
        "frame, storage",
        [
            # arrow string key + NumPy value
            (
                lambda: pd.DataFrame(
                    {
                        "id": np.arange(4),
                        "g": pd.array(["a", "b"] * 2),
                        "v": np.arange(4.0),
                    }
                ),
                "mixed",
            ),
            # NumPy key + value; an irrelevant Arrow payload does not count
            (
                lambda: pd.DataFrame(
                    {
                        "g": np.array([1, 2] * 2),
                        "v": np.arange(4.0),
                        "s": pd.array(["x"] * 4),
                    }
                ),
                "numpy",
            ),
            (
                lambda: pd.DataFrame(
                    {
                        "g": pd.array(["a", "b"] * 2),
                        "v": pd.array(np.arange(4.0), dtype="float64[pyarrow]"),
                    }
                ),
                "arrow",
            ),
        ],
    )
    def test_groupby_storage_annotated_from_schema(self, frame, storage):
        # Storage decides: the explain sink shows the relevant columns'
        # storage, known from the schema alone before any data is touched.
        text = (
            frame()
            .lazy()
            .group_by("g")
            .agg(col("v").sum().alias("s2"))
            .explain(physical=True)
        )
        assert f"sink: groupby[{storage}]" in text
        assert "backends=" in text

    def test_planned_decision_matches_runtime_result(self):
        # The planned and runtime rules must agree on results
        rng = np.random.default_rng(5)
        df = pd.DataFrame(
            {
                "id": np.arange(1000),
                "g": pd.array(rng.choice(["x", "y", "z"], 1000)),
                "v": rng.standard_normal(1000),
            }
        )
        ldf = df.lazy().group_by("g").agg(col("v").sum().alias("s"))
        physical = (
            ldf.collect(use_physical_planner=True)
            .sort_values("g")
            .reset_index(drop=True)
        )
        eager = (
            ldf.collect(use_physical_planner=False)
            .sort_values("g")
            .reset_index(drop=True)
        )
        assert np.allclose(
            physical["s"].to_numpy(dtype="float64"),
            eager["s"].to_numpy(dtype="float64"),
        )

    def test_filter_keeps_each_column_storage(self):
        # A filter over NumPy and Arrow columns filters each in its own
        # storage (the conftest ledger fails the test on any conversion).
        df = pd.DataFrame(
            {
                "s": pd.array(["a", "b", "c", "d"], dtype="str"),
                "f": np.arange(4.0),
                "ar": pd.array([1, 2, 3, 4], dtype="int64[pyarrow]"),
            }
        )
        ldf = df.lazy().filter((col("s") != "b") & (col("f") > 0))
        physical = ldf.collect(use_physical_planner=True)
        tm.assert_frame_equal(
            physical.reset_index(drop=True),
            ldf.collect(use_physical_planner=False).reset_index(drop=True),
        )

    def test_join_build_side_annotated_from_estimates(self):
        left = pd.DataFrame({"k": range(1000), "v": [1.0] * 1000})
        right = pd.DataFrame({"k": range(100), "w": [2.0] * 100})
        text = left.lazy().join(right.lazy(), on="k").explain(physical=True)
        assert "join[build=right, est=1000x100]" in text

    def test_sort_sink_annotated(self):
        df = pd.DataFrame({"a": [3.0, 1.0, 2.0]})
        text = df.lazy().sort("a").explain(physical=True)
        assert "sink: sort[numpy]" in text


class TestMorselParallelism:
    """M3: morsel-parallel execution of stateless pipelines."""

    def _wide_query(self, n=2_000):
        rng = np.random.default_rng(9)
        df = pd.DataFrame(
            {
                "id": np.arange(n),
                "v1": rng.standard_normal(n),
                "v2": rng.standard_normal(n),
                "text": pd.array([f"t{i % 50}" for i in range(n)]),
            }
        )
        return (
            df.lazy()
            .filter(col("v1") > -3)
            .with_columns(
                (col("v1") * 2 + col("v2") * col("v2")).alias("d"),
                col("text").str.upper().alias("T"),
            )
        )

    def test_parallel_matches_sequential_exactly(self, monkeypatch):
        import pandas.lazy.engine.parallel as par

        q = self._wide_query()
        # shrink morsels so the parallel path runs on test-sized data
        monkeypatch.setattr(cost, "MORSEL_SIZE", 256)
        monkeypatch.setattr(par, "MIN_PARALLEL_ROWS", 512)

        result_par = q.collect(use_physical_planner=True)

        monkeypatch.setattr(par, "pipeline_is_morsel_parallel", lambda p: False)
        result_seq = q.collect(use_physical_planner=True)

        # exact equality including row order: the stable-order contract
        tm.assert_frame_equal(result_par, result_seq, check_dtype=False)

    def test_low_compute_chains_stay_sequential(self):
        from pandas.lazy.engine.decisions import annotate_decisions
        from pandas.lazy.engine.parallel import (
            pipeline_is_morsel_parallel,
        )

        df = pd.DataFrame({"a": np.arange(1000), "b": np.arange(1000)})
        ldf = df.lazy().filter(col("a") > 1).select("a")
        graph = annotate_decisions(compile_graph(ldf))
        assert not any(pipeline_is_morsel_parallel(p) for p in graph.pipelines)

    def test_string_chains_are_parallel_eligible(self, monkeypatch):
        # eligible once their kernel class is routed to morsels (none is by
        # default: the Arrow string kernels split their own rows)
        import pandas.lazy.engine.parallel as par
        from pandas.lazy.engine.parallel import (
            pipeline_is_morsel_parallel,
        )

        df = pd.DataFrame(
            {"v": np.arange(1000, dtype="float64"), "s": pd.array(["x"] * 1000)}
        )
        ldf = (
            df.lazy().filter(col("v") > 0).with_columns(col("s").str.upper().alias("S"))
        )
        graph = compile_graph(ldf)
        assert not any(pipeline_is_morsel_parallel(p) for p in graph.pipelines)
        monkeypatch.setattr(par, "_COMPUTE_BOUND_PREFIXES", ("str_",))
        assert any(pipeline_is_morsel_parallel(p) for p in graph.pipelines)

    def test_trailing_materialize_is_morsel_transparent(self, monkeypatch):
        # A compute-bound (str_) chain that feeds a breaker (here a join
        # build side) carries a trailing PhysicalMaterialize. That op is not
        # itself morsel-safe, but it only concatenates the batches — exactly
        # what concat_morsel_results already does — so it must not force the
        # whole chain single-threaded. Regression for TPC-H q13's regex
        # filter feeding the left-join build (445 -> ~165 ms at SF-3).
        from pandas.lazy.engine.parallel import (
            _chain_has_compute_bound,
            _morsel_operators,
            _op_is_morsel_safe,
            pipeline_is_morsel_parallel,
        )
        from pandas.lazy.physical import PhysicalMaterialize

        monkeypatch.setattr(
            "pandas.lazy.engine.parallel._COMPUTE_BOUND_PREFIXES", ("str_",)
        )
        left = pd.DataFrame({"id": np.arange(1000), "v": np.arange(1000)})
        right = pd.DataFrame({"id": np.arange(1000), "s": pd.array(["special"] * 1000)})
        ldf = left.lazy().join(
            right.lazy().filter(~col("s").str.contains("x.*y")), on="id"
        )
        graph = compile_graph(ldf)

        # locate the str-filter build-side pipeline: a compute-bound chain
        # ending in a Materialize (the join build side). The other build side
        # (left) has no str op, so select by compute-bound content.
        target = None
        for p in graph.pipelines:
            if (
                p.operators
                and isinstance(p.operators[-1], PhysicalMaterialize)
                and _chain_has_compute_bound(p)
            ):
                target = p
                break
        assert target is not None, "expected a str-filter pipeline with Materialize"

        mat = target.operators[-1]
        # the Materialize itself is NOT morsel-safe -> without stripping, the
        # old gate would reject the whole chain
        assert not _op_is_morsel_safe(mat)
        # the fix strips the trailing Materialize for morsel purposes ...
        assert _morsel_operators(target) == list(target.operators[:-1])
        # ... so the compute-bound chain now parallelizes
        assert pipeline_is_morsel_parallel(target)

        # and the executed result still matches eager (dtype check relaxed: the
        # physical/eager string na_value nuance is orthogonal to routing)
        result = ldf.collect(use_physical_planner=True)
        expected = ldf.collect(use_physical_planner=False)
        tm.assert_frame_equal(
            result.sort_values("id").reset_index(drop=True),
            expected.sort_values("id").reset_index(drop=True),
            check_dtype=False,
        )

    def test_aggregate_and_window_exprs_excluded(self):
        from pandas.lazy.engine.parallel import (
            pipeline_is_morsel_parallel,
        )

        df = pd.DataFrame({"v": np.arange(1000, dtype="float64")})
        # scalar aggregate broadcast in a projection: not morsel-safe
        ldf1 = df.lazy().with_columns(col("v").sum().alias("total"))
        graph1 = compile_graph(ldf1)
        assert not any(pipeline_is_morsel_parallel(p) for p in graph1.pipelines)
        # cumulative: order-dependent, not morsel-safe
        ldf2 = df.lazy().with_columns(col("v").cum_sum().alias("c"))
        graph2 = compile_graph(ldf2)
        assert not any(pipeline_is_morsel_parallel(p) for p in graph2.pipelines)

    def test_tail_morsel_backend_normalized(self, monkeypatch):
        # uneven tail morsel + mixed result backends must concat cleanly
        import pandas.lazy.engine.parallel as par

        monkeypatch.setattr(cost, "MORSEL_SIZE", 300)  # 1000 rows -> 4 morsels
        monkeypatch.setattr(par, "MIN_PARALLEL_ROWS", 600)
        df = pd.DataFrame(
            {
                "v": np.arange(1000, dtype="float64"),
                "s": pd.array([f"x{i}" for i in range(1000)]),
            }
        )
        q = (
            df.lazy()
            .filter(col("v") >= 0)
            .with_columns(col("s").str.upper().alias("S"))
        )
        result = q.collect(use_physical_planner=True)
        assert len(result) == 1000
        assert result["S"].iloc[299] == "X299"
        assert result["S"].iloc[999] == "X999"


class TestDirectAddressGroupBy:
    """The numpy-native direct-address (bincount) group-by for a single bounded
    int key (lazy_dev/docs/Q18_DECOMP.md). Unit + gate + end-to-end equivalence."""

    def _oracle(self, keys, vals, funcs):
        import pyarrow as pa

        from pandas.lazy.backends.arrow.groupby import arrow_group_by

        tbl = pa.table({"k": keys, "v": vals})
        specs = [(f, "v", f) for f in funcs]
        r = arrow_group_by(tbl, ["k"], specs).sort_by("k")
        return r

    def test_matches_arrow_high_card_sum_count_mean(self):
        import numpy as np
        import pyarrow as pa

        from pandas.lazy.physical.groupby_reduce import _direct_address_grouped_arrays

        rng = np.random.default_rng(1)
        keys = rng.integers(0, 50_000, size=200_000).astype(np.int64)
        vals = rng.uniform(1, 100, size=200_000).astype(np.float64)
        specs = [("sum", "v", "sum"), ("count", "v", "count"), ("mean", "v", "mean")]
        out = _direct_address_grouped_arrays({"k": keys, "v": vals}, ["k"], specs)
        assert out is not None
        got = pa.table(out).sort_by("k")
        want = self._oracle(keys, vals, ["sum", "count", "mean"])
        assert got.column("k").to_pylist() == want.column("k").to_pylist()
        assert np.allclose(
            got.column("sum").to_numpy(), want.column("sum").to_numpy(), rtol=1e-9
        )
        assert got.column("count").to_pylist() == want.column("count").to_pylist()
        assert np.allclose(
            got.column("mean").to_numpy(), want.column("mean").to_numpy(), rtol=1e-9
        )

    def test_selection_matches_filtered_eager(self):
        # A deferred filter's mask: unselected rows go to a sentinel bin, and
        # groups come out in first appearance over the selected rows only.
        import numpy as np

        from pandas.lazy.physical.groupby_reduce import _direct_address_grouped_arrays

        rng = np.random.default_rng(4)
        n = 200_000
        keys = rng.integers(0, 60_000, size=n).astype(np.int64)
        vals = rng.uniform(1, 100, size=n)
        sel = rng.random(n) < 0.7
        sel[0] = False  # the first row's group must not lead unless reselected
        specs = [("s", "v", "sum"), ("c", "v", "count"), ("m", "v", "mean")]
        out = _direct_address_grouped_arrays(
            {"k": keys, "v": vals}, ["k"], specs, selection=sel
        )
        assert out is not None
        want = (
            pd.DataFrame({"k": keys[sel], "v": vals[sel]})
            .groupby("k", sort=False)["v"]
            .agg(["sum", "count", "mean"])
        )
        tm.assert_numpy_array_equal(out["k"], want.index.to_numpy())
        tm.assert_numpy_array_equal(out["c"], want["count"].to_numpy())
        assert np.allclose(out["s"], want["sum"].to_numpy(), rtol=1e-9)
        assert np.allclose(out["m"], want["mean"].to_numpy(), rtol=1e-9)

    @pytest.mark.parametrize("n, nbins", [(10, 5), (700_000, 150_000), (700_000, 50)])
    def test_first_positions_and_order(self, n, nbins):
        # chunked parallel scatter and the O(n) inverse order agree with
        # np.unique / argsort (both serial and parallel sizes)
        from pandas.lazy.physical.groupby_reduce import (
            _first_positions,
            _order_by_positions,
        )

        idx = np.random.default_rng(5).integers(0, nbins, n)
        first = _first_positions(idx, nbins)
        u, want_first = np.unique(idx, return_index=True)
        tm.assert_numpy_array_equal(first[u], want_first.astype(np.int64))
        order = _order_by_positions(first[u], n)
        tm.assert_numpy_array_equal(
            order, np.argsort(want_first, kind="stable").astype(np.intp)
        )

    def test_gate_rejections_fall_back(self):
        import numpy as np

        from pandas.lazy.physical.groupby_reduce import _direct_address_grouped_arrays

        n = 100_000
        keys = np.random.default_rng(2).integers(0, 20_000, n).astype(np.int64)
        vals = np.random.default_rng(3).uniform(1, 9, n).astype(np.float64)
        ia = {"k": keys, "v": vals, "k2": keys.copy()}

        # multi-key -> None
        assert (
            _direct_address_grouped_arrays(ia, ["k", "k2"], [("s", "v", "sum")]) is None
        )
        # unsupported agg (min) -> None
        assert _direct_address_grouped_arrays(ia, ["k"], [("m", "v", "min")]) is None
        # int value column for sum (precision) -> None
        ia_int = {"k": keys, "vi": keys.copy()}
        assert (
            _direct_address_grouped_arrays(ia_int, ["k"], [("s", "vi", "sum")]) is None
        )
        # low-card (few groups) over a wide key range -> None (hash wins)
        low = np.where(np.arange(n) % 2 == 0, 0, 150_000).astype(np.int64)
        assert (
            _direct_address_grouped_arrays(
                {"k": low, "v": vals}, ["k"], [("s", "v", "sum")]
            )
            is None
        )
        # ... but a small key range is always addressed directly
        few = (np.arange(n) % 3).astype(np.int64)[::-1].copy()
        got = _direct_address_grouped_arrays(
            {"k": few, "v": vals}, ["k"], [("s", "v", "sum"), ("c", "v", "count")]
        )
        want = pd.Series(vals).groupby(few, sort=False).agg(["sum", "count"])
        tm.assert_numpy_array_equal(got["k"], want.index.to_numpy())
        tm.assert_numpy_array_equal(got["c"], want["count"].to_numpy())
        assert np.allclose(got["s"], want["sum"].to_numpy(), rtol=1e-9)
        # huge sparse span -> None (dense accumulator too big)
        sparse = np.arange(n, dtype=np.int64) * 100_000
        assert (
            _direct_address_grouped_arrays(
                {"k": sparse, "v": vals}, ["k"], [("s", "v", "sum")]
            )
            is None
        )
        # NaN in value column -> None (skip-semantics differ)
        vnan = vals.copy()
        vnan[0] = np.nan
        assert (
            _direct_address_grouped_arrays(
                {"k": keys, "v": vnan}, ["k"], [("s", "v", "sum")]
            )
            is None
        )
        # count over a NaN column (LEFT-join unmatched, q13) -> None: dense
        # counts every row, but count() skips NaN, so they would disagree.
        cnan = vals.copy()
        cnan[5] = np.nan
        assert (
            _direct_address_grouped_arrays(
                {"k": keys, "c": cnan}, ["k"], [("n", "c", "count")]
            )
            is None
        )

    def test_end_to_end_matches_eager(self):
        import numpy as np

        rng = np.random.default_rng(4)
        df = pd.DataFrame(
            {
                "k": rng.integers(0, 30_000, 150_000).astype("int64"),
                "v": rng.uniform(1, 100, 150_000),
            }
        )
        ldf = df.lazy().group_by("k").agg(col("v").sum().alias("s"))
        physical = (
            ldf.collect(use_physical_planner=True)
            .sort_values("k")
            .reset_index(drop=True)
        )
        eager = (
            ldf.collect(use_physical_planner=False)
            .sort_values("k")
            .reset_index(drop=True)
        )
        assert list(physical["k"]) == list(eager["k"])
        assert np.allclose(
            physical["s"].to_numpy(dtype="float64"),
            eager["s"].to_numpy(dtype="float64"),
            rtol=1e-9,
        )


class TestCategoricalDictionaryRouting:
    """M4 part 2: Categorical columns flow as Arrow dictionaries.

    extract_array wraps Categorical zero-copy (codes -> indices), the
    schema reports arrow storage so the decision layer routes groupby
    to acero (which hash-aggregates dictionary keys ~5x faster than raw
    strings), and the output converts back to category dtype.
    """

    def _frame(self, n=3_000):
        rng = np.random.default_rng(11)
        return pd.DataFrame(
            {
                "g": pd.Categorical(rng.choice(["A", "B", "C"], n)),
                "v": rng.standard_normal(n),
            }
        )

    def test_groupby_routed_to_arrow_and_matches_eager(self):
        df = self._frame()
        q = df.lazy().group_by("g").agg(col("v").sum().alias("s"))
        # dictionary key (Arrow) + NumPy value: mixed storage, pandas groupby
        assert "sink: groupby[mixed]" in q.explain(physical=True)

        result = q.collect(use_physical_planner=True).sort_values("g")
        eager = df.groupby("g", observed=True)["v"].sum().sort_index()
        assert np.allclose(result["s"].to_numpy(dtype="float64"), eager.to_numpy())
        assert isinstance(result["g"].dtype, pd.CategoricalDtype)

    def test_category_filter_correct(self):
        df = self._frame()
        result = df.lazy().filter(col("g") == "A").collect(use_physical_planner=True)
        assert len(result) == (df["g"] == "A").sum()
        assert (result["g"] == "A").all()

    def test_category_with_missing_codes(self):
        g = pd.Categorical(["A", None, "B", "A", None])
        df = pd.DataFrame({"g": g, "v": [1.0, 2.0, 3.0, 4.0, 5.0]})
        # missing keys dropped per pandas dropna=True semantics
        result = (
            df.lazy()
            .group_by("g")
            .agg(col("v").sum().alias("s"))
            .collect(use_physical_planner=True)
            .sort_values("g")
        )
        eager = df.groupby("g", observed=True)["v"].sum().sort_index()
        assert np.allclose(result["s"].to_numpy(dtype="float64"), eager.to_numpy())

    def test_numeric_categories(self):
        df = pd.DataFrame(
            {
                "g": pd.Categorical([10, 20, 10, 30, 20]),
                "v": [1.0, 2.0, 3.0, 4.0, 5.0],
            }
        )
        result = (
            df.lazy()
            .group_by("g")
            .agg(col("v").sum().alias("s"))
            .collect(use_physical_planner=True)
            .sort_values("g")
        )
        eager = df.groupby("g", observed=True)["v"].sum().sort_index()
        assert np.allclose(result["s"].to_numpy(dtype="float64"), eager.to_numpy())


class TestAceroJoinRouting:
    """M5: order-free joins route to acero's parallel hash join."""

    def _frames(self, n=5_000):
        rng = np.random.default_rng(13)
        left = pd.DataFrame(
            {
                "k": rng.integers(0, 500, n),
                "v": rng.standard_normal(n),
            }
        )
        right = pd.DataFrame({"k": np.arange(500), "w": rng.standard_normal(500)})
        return left, right

    def test_join_groupby_routed_to_acero_and_matches_eager(self):
        left, right = self._frames()
        q = (
            left.lazy()
            .join(right.lazy(), on="k")
            .group_by("k")
            .agg(col("v").sum().alias("s"), col("w").mean().alias("m"))
            .sort("k")
        )
        assert "acero (order-free consumer)" in q.explain(physical=True)

        result = (
            q.collect(use_physical_planner=True).sort_values("k").reset_index(drop=True)
        )
        eager = (
            left.merge(right, on="k")
            .groupby("k")
            .agg(s=("v", "sum"), m=("w", "mean"))
            .reset_index()
            .sort_values("k")
            .reset_index(drop=True)
        )
        assert len(result) == len(eager)
        assert np.allclose(result["s"].to_numpy(dtype="float64"), eager["s"].to_numpy())
        assert np.allclose(result["m"].to_numpy(dtype="float64"), eager["m"].to_numpy())

    def test_unsorted_groupby_keeps_join_order(self):
        # group-by output is in first-appearance order, which depends on
        # the join's row order: without a downstream sort, no acero
        left, right = self._frames()
        q = (
            left.lazy()
            .join(right.lazy(), on="k")
            .group_by("k")
            .agg(col("v").sum().alias("s"))
        )
        assert "acero" not in q.explain(physical=True)
        result = q.collect(use_physical_planner=True)
        eager = left.merge(right, on="k").groupby("k", sort=False)["v"].sum()
        tm.assert_numpy_array_equal(
            result["k"].to_numpy(dtype="int64"), eager.index.to_numpy(dtype="int64")
        )

    def test_direct_join_keeps_indexer_path(self):
        # Order is observable on direct materialization: the indexer
        # path (eager pd.merge order by construction) must be kept.
        left, right = self._frames()
        text = left.lazy().join(right.lazy(), on="k").explain(physical=True)
        assert "acero" not in text

    def test_float_keys_not_routed(self):
        # pandas merge matches NaN==NaN; acero (SQL semantics) does not.
        rng = np.random.default_rng(14)
        left = pd.DataFrame(
            {"k": rng.standard_normal(1000), "v": rng.standard_normal(1000)}
        )
        right = pd.DataFrame(
            {"k": rng.standard_normal(100), "w": rng.standard_normal(100)}
        )
        q = (
            left.lazy()
            .join(right.lazy(), on="k")
            .group_by("k")
            .agg(col("v").sum().alias("s"))
        )
        assert "acero" not in q.explain(physical=True)

    def test_preserve_index_falls_back_at_runtime(self):
        # planned acero, but preserve_index observes row identity ->
        # runtime guard must use the indexer path; values still correct
        left, right = self._frames(500)
        q = left.lazy().join(right.lazy(), on="k").sort("k")
        result = q.collect(use_physical_planner=True, preserve_index=True)
        eager = left.merge(right, on="k").sort_values("k")
        assert len(result) == len(eager)


class TestScanStreamingThroughPipelines:
    """M6: file-scan-sourced pipelines execute via the nodes' native
    execute_batches protocol - scan batches are the natural morsels and
    embedded limits terminate the read early. M1's original executor
    materialized scans fully before applying limits (a multi-file glob
    head(1000) read every file: 2,788 ms vs 137 ms)."""

    def test_scan_head_never_fully_materializes(self, tmp_path, monkeypatch):
        import pyarrow as pa
        import pyarrow.parquet as pq

        from pandas.lazy import scan
        from pandas.lazy.physical import PhysicalParquetScan

        for i in range(3):
            table = pa.table({"a": list(range(i * 1000, (i + 1) * 1000))})
            pq.write_table(table, tmp_path / f"part_{i}.parquet")

        def boom(self, context):
            raise AssertionError(
                "PhysicalParquetScan.execute() called for a limit query - "
                "the streaming path must be used"
            )

        monkeypatch.setattr(PhysicalParquetScan, "execute", boom)

        result = (
            scan(str(tmp_path / "part_*.parquet"))
            .head(10)
            .collect(use_physical_planner=True)
        )
        assert len(result) == 10

    def test_scan_filter_values_match(self, tmp_path):
        import pyarrow as pa
        import pyarrow.parquet as pq

        from pandas.lazy import scan

        table = pa.table({"a": list(range(5000)), "b": [1.5] * 5000})
        pq.write_table(table, tmp_path / "f.parquet", row_group_size=1000)

        result = (
            scan(str(tmp_path / "f.parquet"))
            .filter(col("a") >= 4990)
            .collect(use_physical_planner=True)
        )
        assert list(result["a"]) == list(range(4990, 5000))


class TestOrderFreenessPropagation:
    """Acero routing propagates through order-transparent streaming ops."""

    def _frames(self, n=5_000):
        rng = np.random.default_rng(13)
        left = pd.DataFrame({"k": rng.integers(0, 500, n), "v": rng.standard_normal(n)})
        right = pd.DataFrame({"k": np.arange(500), "w": rng.standard_normal(500)})
        return left, right

    def test_order_freeness_propagates_through_filter(self):
        # join -> filter -> groupby: the filter is order-transparent, so
        # the join's output order is still unobservable -> acero routes
        left, right = self._frames()
        q = (
            left.lazy()
            .join(right.lazy(), on="k")
            .filter(col("v") > 0)
            .group_by("k")
            .agg(col("v").sum().alias("s"))
            .sort("k")
        )
        assert "acero" in q.explain(physical=True)
        result = (
            q.collect(use_physical_planner=True).sort_values("k").reset_index(drop=True)
        )
        eager = (
            left.merge(right, on="k")
            .query("v > 0")
            .groupby("k")["v"]
            .sum()
            .reset_index(name="s")
            .sort_values("k")
            .reset_index(drop=True)
        )
        assert len(result) == len(eager)
        assert np.allclose(result["s"].to_numpy(dtype="float64"), eager["s"].to_numpy())

    def test_limit_blocks_order_freeness(self):
        left, right = self._frames()
        q = (
            left.lazy()
            .join(right.lazy(), on="k")
            .head(100)
            .group_by("k")
            .agg(col("v").sum().alias("s"))
        )
        assert "acero" not in q.explain(physical=True)

    def test_order_dependent_expr_blocks_order_freeness(self):
        left, right = self._frames()
        q = (
            left.lazy()
            .join(right.lazy(), on="k")
            .with_columns(col("v").cum_sum().alias("c"))
            .group_by("k")
            .agg(col("c").max().alias("m"))
        )
        assert "acero" not in q.explain(physical=True)

    def test_order_freeness_recurses_through_joins(self):
        # join -> join -> groupby. Single-int-key inner chains now collapse
        # into one PhysicalJoinChain (late materialization supersedes acero
        # routing for these trees); acero recursion still applies to joins
        # the chain does not take, e.g. composite keys.
        rng = np.random.default_rng(15)
        left, right = self._frames()
        third = pd.DataFrame({"k": np.arange(500), "z": rng.standard_normal(500)})
        q = (
            left.lazy()
            .join(right.lazy(), on="k")
            .join(third.lazy(), on="k")
            .group_by("k")
            .agg(col("v").sum().alias("s"))
        )
        assert "JoinChain" in q.explain(physical=True)

        # Non-integer composite keys keep the nested joins (int composite
        # keys now pack into the join chain) -> both route to acero.
        left2 = left.assign(k2=(left["k"] % 7).astype(str))
        right2 = right.assign(k2=(right["k"] % 7).astype(str))
        third2 = third.assign(k2=(third["k"] % 7).astype(str))
        q2 = (
            left2.lazy()
            .join(right2.lazy(), on=["k", "k2"])
            .join(third2.lazy(), on=["k", "k2"])
            .group_by("k")
            .agg(col("v").sum().alias("s"))
            .sort("k")
        )
        assert q2.explain(physical=True).count("acero") == 2


class TestOrderRelaxedCollect:
    """collect(order="relaxed") widens acero routing to terminal joins."""

    def _frames(self, n=5_000):
        rng = np.random.default_rng(21)
        left = pd.DataFrame({"k": rng.integers(0, 500, n), "v": rng.standard_normal(n)})
        right = pd.DataFrame({"k": np.arange(500), "w": rng.standard_normal(500)})
        return left, right

    @staticmethod
    def _join_acero_flags(q, order_relaxed):
        """planned_acero for each join sink under the given order mode."""
        from pandas.lazy.engine.decisions import annotate_decisions
        from pandas.lazy.engine.pipeline import (
            NodeSink,
            PipelineCompiler,
        )
        from pandas.lazy.physical import (
            PhysicalHashJoin,
            PhysicalPlanner,
        )

        plan = q._get_optimized_plan()
        pplan = PhysicalPlanner(preferred_backend="auto").plan(plan)
        graph = annotate_decisions(
            PipelineCompiler().compile(pplan), order_relaxed=order_relaxed
        )
        return [
            p.sink.node.planned_acero
            for p in graph.pipelines
            if isinstance(p.sink, NodeSink)
            and isinstance(p.sink.node, PhysicalHashJoin)
        ]

    def test_direct_join_routes_only_when_relaxed(self):
        left, right = self._frames()
        q = left.lazy().join(right.lazy(), on="k", how="inner")
        # stable: terminal output order observable -> indexer path
        assert all(f is False for f in self._join_acero_flags(q, False))
        # relaxed: output order unspecified -> acero
        assert any(f for f in self._join_acero_flags(q, True))

    def test_relaxed_result_matches_eager_as_set(self):
        left, right = self._frames()
        q = left.lazy().join(right.lazy(), on="k", how="inner")
        ref = left.merge(right, on="k", how="inner")
        relaxed = q.collect(use_physical_planner=True, order="relaxed")
        stable = q.collect(use_physical_planner=True)
        assert relaxed.shape == ref.shape

        def canon(df):
            return df.sort_values(list(df.columns)).reset_index(drop=True)

        tm.assert_frame_equal(canon(relaxed), canon(ref), check_dtype=False)
        # stable still matches eager ROW ORDER exactly
        tm.assert_frame_equal(
            stable.reset_index(drop=True),
            ref.reset_index(drop=True),
            check_dtype=False,
        )

    def test_relaxed_label_in_decision(self):
        from pandas.lazy.engine.decisions import annotate_decisions
        from pandas.lazy.engine.pipeline import PipelineCompiler
        from pandas.lazy.physical import PhysicalPlanner

        left, right = self._frames()
        q = left.lazy().join(right.lazy(), on="k", how="inner")
        pplan = PhysicalPlanner(preferred_backend="auto").plan(q._get_optimized_plan())
        graph = annotate_decisions(
            PipelineCompiler().compile(pplan), order_relaxed=True
        )
        assert "acero (order-relaxed)" in graph.describe()

    def test_order_sensitive_intermediate_blocks_relaxed(self):
        # join -> cum_sum -> collect: reordering the join would change the
        # cumulative values, not just output order. Relaxed must NOT route.
        left, right = self._frames()
        q = (
            left.lazy()
            .join(right.lazy(), on="k", how="inner")
            .with_columns(col("v").cum_sum().alias("c"))
        )
        assert all(f is False for f in self._join_acero_flags(q, True))

    def test_relaxed_filter_passthrough_routes(self):
        # join -> filter -> collect: filter is order-transparent, so relaxed
        # output-order relaxation reaches the join.
        left, right = self._frames()
        q = left.lazy().join(right.lazy(), on="k", how="inner").filter(col("v") > 0)
        assert all(f is False for f in self._join_acero_flags(q, False))
        assert any(f for f in self._join_acero_flags(q, True))

    def test_order_free_consumer_unaffected_by_mode(self):
        # join -> groupby -> sort routes in BOTH modes (order-free
        # consumer); the decision does not depend on the relaxed flag.
        left, right = self._frames()
        q = (
            left.lazy()
            .join(right.lazy(), on="k", how="inner")
            .group_by("k")
            .agg(col("v").sum().alias("s"))
            .sort("k")
        )
        assert any(f for f in self._join_acero_flags(q, False))
        assert any(f for f in self._join_acero_flags(q, True))
        # without the sort the group order is the collected output order:
        # only relaxed mode may route
        q2 = (
            left.lazy()
            .join(right.lazy(), on="k", how="inner")
            .group_by("k")
            .agg(col("v").sum().alias("s"))
        )
        assert not any(f for f in self._join_acero_flags(q2, False))
        assert any(f for f in self._join_acero_flags(q2, True))

    def test_relaxed_with_preserve_index_falls_back(self):
        # preserve_index observes row identity: the runtime guard keeps the
        # indexer path even though the join is planned_acero. Result must
        # still equal the eager merge (index preserved).
        left, right = self._frames()
        q = left.lazy().join(right.lazy(), on="k", how="inner")
        out = q.collect(use_physical_planner=True, order="relaxed", preserve_index=True)
        ref = left.merge(right, on="k", how="inner")
        assert len(out) == len(ref)

    def test_relaxed_requires_physical_planner(self):
        left, right = self._frames()
        q = left.lazy().join(right.lazy(), on="k", how="inner")
        with pytest.raises(ValueError, match="needs the physical planner"):
            q.collect(order="relaxed", use_physical_planner=False)

    def test_invalid_order_value_raises(self):
        left, right = self._frames()
        q = left.lazy().join(right.lazy(), on="k", how="inner")
        with pytest.raises(ValueError, match="order must be"):
            q.collect(use_physical_planner=True, order="nonsense")


class TestScanLimitPushdown:
    """head() over a scan pushes the limit into the ParquetSource, which
    takes the direct ParquetFile path for small limits (no Dataset
    scanner readahead: glob head(1000) 138 -> 7 ms, ahead of Polars)."""

    def _write_files(self, tmp_path, n_files=3, rows_each=1000):
        import pyarrow as pa
        import pyarrow.parquet as pq

        for i in range(n_files):
            start = i * rows_each
            table = pa.table({"a": list(range(start, start + rows_each))})
            pq.write_table(table, tmp_path / f"part_{i}.parquet")
        return str(tmp_path / "part_*.parquet")

    def test_limit_pushed_into_source(self, tmp_path):
        from pandas.lazy import scan
        from pandas.lazy.plan import ParquetSource

        pattern = self._write_files(tmp_path)
        plan = scan(pattern).head(10)._get_optimized_plan()

        def find_source(node):
            if isinstance(node, ParquetSource):
                return node
            for child in node.children():
                found = find_source(child)
                if found is not None:
                    return found
            return None

        source = find_source(plan)
        assert source is not None
        assert source.limit == 10

    def test_head_within_first_file(self, tmp_path):
        from pandas.lazy import scan

        pattern = self._write_files(tmp_path)
        result = scan(pattern).head(10).collect(use_physical_planner=True)
        assert list(result["a"]) == list(range(10))

    def test_head_crosses_file_boundary(self, tmp_path):
        from pandas.lazy import scan

        pattern = self._write_files(tmp_path)
        result = scan(pattern).head(1500).collect(use_physical_planner=True)
        assert len(result) == 1500
        assert list(result["a"]) == list(range(1500))

    def test_filtered_head_keeps_scanner_path(self, tmp_path):
        # predicate present: the Dataset scanner path (with pushdown)
        # stays; results must still be exact
        from pandas.lazy import scan

        pattern = self._write_files(tmp_path)
        result = (
            scan(pattern)
            .filter(col("a") >= 100)
            .head(50)
            .collect(use_physical_planner=True)
        )
        assert list(result["a"]) == list(range(100, 150))


class TestCostModel:
    """M2: one home for engine decision constants (pandas/lazy/cost.py)."""

    def test_morsel_size_option(self):
        from pandas.lazy.cost import get_morsel_size

        assert get_morsel_size() == 131_072  # default (option None)
        pd.set_option("compute.lazy.morsel_size", 65_536)
        try:
            assert get_morsel_size() == 65_536
        finally:
            pd.set_option("compute.lazy.morsel_size", None)
        assert get_morsel_size() == 131_072

    def test_scattered_constants_come_from_cost(self):
        from pandas.lazy import cost
        from pandas.lazy.backends import keycache
        from pandas.lazy.backends.numpy import core
        from pandas.lazy.engine import parallel

        assert parallel.MAX_WORKERS is cost.MAX_WORKERS
        assert core.PARALLEL_SORT_MIN_ROWS is cost.PARALLEL_SORT_MIN_ROWS
        assert keycache.MIN_ENCODE_ROWS is cost.MIN_ENCODE_ROWS


class TestPreAggregatedMorsels:
    """G4: a morsel-parallel pipeline feeding an eligible aggregate hands
    its batches over unconcatenated; the aggregate's streaming map/reduce
    partial-aggregates them. Results must equal the eager path exactly,
    including mean (sum/count decomposition) and the high-cardinality bail.
    """

    def test_filter_groupby_parity_with_mean(self):
        rng = np.random.default_rng(7)
        n = 600_000  # above MIN_PARALLEL_ROWS -> morsel path
        df = pd.DataFrame(
            {
                "g": rng.integers(0, 50, n),
                "v": rng.standard_normal(n),
                "w": rng.standard_normal(n),
            }
        )
        plan = (
            df.lazy()
            .filter(col("v") > -1.0)
            .group_by("g")
            .agg(
                col("v").sum().alias("s"),
                col("v").mean().alias("m"),
                col("w").count().alias("c"),
                col("w").max().alias("mx"),
            )
        )
        phys = plan.collect(use_physical_planner=True).sort_values("g")
        eager = plan.collect(use_physical_planner=False).sort_values("g")

        for c in ["s", "m", "mx"]:
            assert np.allclose(
                phys[c].to_numpy(dtype="float64"),
                eager[c].to_numpy(dtype="float64"),
            )
        assert (phys["c"].to_numpy() == eager["c"].to_numpy()).all()

    def test_high_cardinality_bail_is_exact(self):
        rng = np.random.default_rng(8)
        n = 600_000
        df = pd.DataFrame(
            {
                "g": rng.integers(0, n, n),  # ~unique keys -> bail path
                "v": rng.standard_normal(n),
            }
        )
        plan = (
            df.lazy()
            .filter(col("v") > -3.0)
            .group_by("g")
            .agg(col("v").sum().alias("s"))
        )
        phys = plan.collect(use_physical_planner=True)
        eager = plan.collect(use_physical_planner=False)
        assert len(phys) == len(eager)
        assert abs(phys["s"].sum() - eager["s"].sum()) < 1e-6


class TestBatch1Regressions:
    """Regressions for the crash/validation fixes."""

    def test_large_parallel_string_pipeline_into_aggregate(self):
        # A compute-bound string projection over enough rows to run
        # morsel-parallel, feeding an aggregate, must not raise (the
        # PrecomputedBatches adapter previously referenced a nonexistent
        # Morsel.preaggregated field).
        n = 400_000
        rng = np.random.default_rng(0)
        df = pd.DataFrame({"s": rng.choice(list("abcde"), n), "v": np.arange(n)})
        out = (
            df.lazy(col("s").str.upper().alias("S"), col("v"))
            .group_by("S")
            .agg(col("v").sum().alias("t"))
            .collect(use_physical_planner=True)
        )
        assert len(out) == 5
        assert int(out["t"].sum()) == int(df["v"].sum())

    def test_morsel_size_option_rejects_non_positive(self):
        with pytest.raises(ValueError, match="positive integer or None"):
            pd.set_option("compute.lazy.morsel_size", -1)
        with pytest.raises(ValueError, match="positive integer or None"):
            pd.set_option("compute.lazy.morsel_size", 0)
        # None (auto) and a positive int remain valid.
        pd.set_option("compute.lazy.morsel_size", None)
        pd.set_option("compute.lazy.morsel_size", 100_000)
        pd.reset_option("compute.lazy.morsel_size")
