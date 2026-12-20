"""Fused filter+aggregate kernel path (PhysicalFusedFilterAgg)."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col


class TestFusedFilterAgg:
    def _frame(self, n=600_000):
        rng = np.random.default_rng(11)
        return pd.DataFrame(
            {
                "dt": pd.to_datetime("2020-01-01")
                + pd.to_timedelta(rng.integers(0, 720, n), unit="D"),
                "disc": rng.uniform(0, 0.1, n),
                "qty": rng.uniform(0, 50, n),
                "px": rng.uniform(900, 10_000, n),
            }
        )

    def _plan(self, df):
        # The q6 shape: filter -> project(product) -> frame-level sum.
        return (
            df.lazy()
            .filter(
                (col("dt") >= pd.Timestamp("2020-06-01"))
                & (col("dt") < pd.Timestamp("2021-01-01"))
                & (col("disc") >= 0.05)
                & (col("disc") <= 0.07)
                & (col("qty") < 24)
            )
            .select((col("px") * col("disc")).alias("rev"))
            .sum()
        )

    def test_takes_fused_path_and_matches_eager(self):
        df = self._frame()
        plan = self._plan(df)
        assert "FusedFilterAgg" in plan.explain(physical=True)
        phys = float(plan.collect(use_physical_planner=True)["rev"].iloc[0])
        eager = float(plan.collect(use_physical_planner=False)["rev"].iloc[0])
        assert np.isclose(phys, eager, rtol=1e-12)

    def test_int_literal_on_float_column_is_exact(self):
        # `qty < 24` with an int literal over a float64 column must use
        # float range semantics (hi = nextafter(24)), not hi = 23.
        df = self._frame(100_000)
        df.loc[:999, "qty"] = 23.5  # rows that int semantics would drop
        plan = df.lazy().filter(col("qty") < 24).select(col("px").alias("s")).sum()
        assert "FusedFilterAgg" in plan.explain(physical=True)
        phys = float(plan.collect(use_physical_planner=True)["s"].iloc[0])
        expected = float(df.loc[df["qty"] < 24, "px"].sum())
        assert np.isclose(phys, expected, rtol=1e-12)

    def test_nan_in_agg_column_falls_back(self):
        df = self._frame(50_000)
        df.loc[100, "px"] = np.nan
        plan = df.lazy().filter(col("qty") < 24).select(col("px").alias("s")).sum()
        phys = float(plan.collect(use_physical_planner=True)["s"].iloc[0])
        eager = float(plan.collect(use_physical_planner=False)["s"].iloc[0])
        assert np.isclose(phys, eager, rtol=1e-12)

    @pytest.mark.parametrize("kept_row", [True, False])
    def test_nan_among_summed_rows_only_matters_when_kept(self, kept_row):
        # no NaN pre-pass for an ungrouped sum: a NaN the filter drops
        # leaves the kernel's sum exact, a NaN it keeps sends the query to
        # the exact path (which skips it)
        df = self._frame(60_000)
        df["qty"] = np.where(np.arange(len(df)) % 2 == 0, 10.0, 40.0)
        df.loc[100 if kept_row else 101, "px"] = np.nan
        plan = (
            df.lazy()
            .filter(col("qty") < 24)
            .select(col("px").alias("s"), (col("px") * col("disc")).alias("p"))
            .sum()
        )
        got = plan.collect(use_physical_planner=True)
        sel = df[df["qty"] < 24]
        assert np.isclose(got["s"].iloc[0], sel["px"].sum(), rtol=1e-12)
        assert np.isclose(got["p"].iloc[0], (sel["px"] * sel["disc"]).sum(), rtol=1e-12)

    def test_kernel_matches_numpy_for_every_aggregate(self):
        from pandas._libs.lazy_fused_agg import fused_filter_aggs

        rng = np.random.default_rng(4)
        n = 20_000  # several 4096-row chunks and a partial one
        i1 = rng.integers(0, 100, n)
        i2 = rng.integers(0, 10, n)
        f1 = rng.uniform(0, 1, n)
        a = rng.standard_normal(n)
        b = rng.standard_normal(n)
        keep = (i1 >= 10) & (i1 <= 60) & (i2 >= 2) & (i2 <= 7) & (f1 >= 0.2)
        keep &= f1 <= 0.9
        kinds = np.array([0, 1, 2, 3, 4], dtype=np.int64)
        for start, end in [(0, n), (5_000, 13_000), (4_096, 4_096)]:
            out, kept = fused_filter_aggs(
                [i1, i2],
                np.array([10, 2], dtype=np.int64),
                np.array([60, 7], dtype=np.int64),
                [f1],
                np.array([0.2]),
                np.array([0.9]),
                kinds,
                [a, a, None, a, b],
                [None, b, None, None, None],
                start,
                end,
            )
            k = keep[start:end]
            assert kept == k.sum()
            if not kept:
                continue
            ak, bk = a[start:end][k], b[start:end][k]
            want = [ak.sum(), (ak * bk).sum(), kept, ak.min(), bk.max()]
            tm.assert_almost_equal(list(out), [float(w) for w in want])

    def test_kernel_with_float_predicates_only(self):
        from pandas._libs.lazy_fused_agg import fused_filter_aggs

        rng = np.random.default_rng(6)
        n = 9_000
        f1 = rng.uniform(0, 1, n)
        f2 = rng.uniform(0, 1, n)
        f2[::7] = np.nan  # a NaN fails a range test
        a = rng.standard_normal(n)
        out, kept = fused_filter_aggs(
            [],
            np.array([], dtype=np.int64),
            np.array([], dtype=np.int64),
            [f1, f2],
            np.array([0.1, 0.3]),
            np.array([0.8, 0.6]),
            np.array([0], dtype=np.int64),
            [a],
            [None],
            0,
            n,
        )
        keep = (f1 >= 0.1) & (f1 <= 0.8) & (f2 >= 0.3) & (f2 <= 0.6)
        assert kept == keep.sum()
        tm.assert_almost_equal(out[0], a[keep].sum())


class TestScalarAggSelectFusion:
    """Shape B: ungrouped `filter().select(col.agg())` (a reducing project at
    the tail of the fused pipeline, not a HashAggregate) must reach the fused
    kernel rather than the row-compacting generic pipeline.
    See lazy_dev/docs/MATERIALIZATION_EXPERIMENT.md.
    """

    def _frame(self, n=300_000):
        rng = np.random.default_rng(7)
        return pd.DataFrame(
            {
                "a": rng.standard_normal(n),
                "b": rng.standard_normal(n),
                "i": rng.integers(0, 1000, n).astype(np.int64),
            }
        )

    def test_select_sum_routes_to_kernel_and_matches(self):
        df = self._frame()
        a = df["a"].to_numpy()
        plan = df.lazy().filter(col("a") > 0).select(col("a").sum().alias("s"))
        assert "FusedFilterAgg" in plan.explain(physical=True)
        got = float(plan.collect(use_physical_planner=True)["s"].iloc[0])
        assert np.isclose(got, float(a[a > 0].sum()), rtol=1e-12)

    def test_select_count_multi_predicate(self):
        df = self._frame()
        a, b, i = (df[c].to_numpy() for c in ("a", "b", "i"))
        plan = (
            df.lazy()
            .filter((col("a") > 0) & (col("i") < 500) & (col("b") < 0.5))
            .select(col("a").count().alias("n"))
        )
        assert "FusedFilterAgg" in plan.explain(physical=True)
        got = int(plan.collect(use_physical_planner=True)["n"].iloc[0])
        assert got == int(((a > 0) & (i < 500) & (b < 0.5)).sum())

    def test_select_mean_and_product_sum(self):
        df = self._frame()
        a, b = df["a"].to_numpy(), df["b"].to_numpy()
        mean_plan = df.lazy().filter(col("a") > 0).select(col("a").mean().alias("m"))
        prod_plan = (
            df.lazy()
            .filter(col("a") > 0)
            .select((col("a") * col("b")).sum().alias("p"))
        )
        assert "FusedFilterAgg" in mean_plan.explain(physical=True)
        assert "FusedFilterAgg" in prod_plan.explain(physical=True)
        m = float(mean_plan.collect(use_physical_planner=True)["m"].iloc[0])
        p = float(prod_plan.collect(use_physical_planner=True)["p"].iloc[0])
        assert np.isclose(m, float(a[a > 0].mean()), rtol=1e-12)
        assert np.isclose(p, float((a * b)[a > 0].sum()), rtol=1e-9)

    def test_select_agg_no_filter_stays_correct(self):
        # No filter -> no compaction to eliminate, so this is intentionally
        # left on the reducing-project path (not rerouted); still correct.
        df = self._frame()
        a = df["a"].to_numpy()
        plan = df.lazy(col("a").sum().alias("s"))
        got = float(plan.collect(use_physical_planner=True)["s"].iloc[0])
        assert np.isclose(got, float(a.sum()), rtol=1e-12)

    def test_mixed_agg_and_passthrough_not_fused(self):
        # A select mixing an aggregate with a bare column is not an ungrouped
        # reduction; it must not be rerouted to the scalar-agg kernel.
        df = self._frame(1000)
        plan = (
            df.lazy().filter(col("a") > 0).select(col("a").sum().alias("s"), col("b"))
        )
        assert "FusedFilterAgg" not in plan.explain(physical=True)


class TestFusedCountNulls:
    """Regression: the fused count() path must exclude nulls (GH lazy)."""

    def test_ungrouped_count_excludes_nan(self):
        # count(col) over a float column with a NaN must return the non-null
        # count, not the row count. The fused kernel counts filter-passing
        # rows, so it falls back to the exact aggregate when the counted
        # column has NaNs.
        df = pd.DataFrame({"x": [1.0, np.nan, 3.0, 5.0], "f": [10, 20, 30, 40]})
        got = df.lazy().filter(col("f") > 0).count()
        phys = got.collect(use_physical_planner=True)
        eager = got.collect()
        assert int(phys["x"].iloc[0]) == 3
        assert int(eager["x"].iloc[0]) == 3

    def test_ungrouped_count_no_nulls_still_fused_and_correct(self):
        # A null-free column keeps the fast fused count-rows path and is exact.
        df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 5.0], "f": [10, 20, 30, 40]})
        got = df.lazy().filter(col("f") > 25).count()
        assert int(got.collect(use_physical_planner=True)["x"].iloc[0]) == 2


class TestGroupedStringKeyFusion:
    """q1 shape: one-byte string keys group a filtered set of sums/means."""

    def _frame(self, n=200_000, string_type="large_string"):
        import pyarrow as pa

        rng = np.random.default_rng(12)

        def flags(choices):
            return pd.Series(
                pd.arrays.ArrowExtensionArray(
                    pa.array(rng.choice(choices, n), type=getattr(pa, string_type)())
                )
            )

        return pd.DataFrame(
            {
                "rf": flags(["A", "N", "R"]),
                "ls": flags(["F", "O"]),
                "dt": pd.to_datetime("2020-01-01")
                + pd.to_timedelta(rng.integers(0, 720, n), unit="D"),
                "qty": rng.uniform(0, 50, n),
                "px": rng.uniform(900, 10_000, n),
                "disc": rng.uniform(0, 0.1, n),
            }
        )

    def _plan(self, df):
        return (
            df.lazy()
            .filter(col("dt") <= pd.Timestamp("2021-06-01"))
            .group_by("rf", "ls")
            .agg(
                col("qty").sum().alias("sq"),
                (col("px") * (1 - col("disc"))).sum().alias("rev"),
                col("px").mean().alias("mp"),
                col("qty").count().alias("n"),
            )
            .sort("rf", "ls")
        )

    @pytest.mark.parametrize("string_type", ["string", "large_string"])
    def test_fused_and_matches_eager(self, string_type):
        df = self._frame(string_type=string_type)
        plan = self._plan(df)
        assert "FusedFilterAgg" in plan.explain(physical=True)
        phys = plan.collect(use_physical_planner=True)
        eager = plan.collect(use_physical_planner=False)
        tm.assert_frame_equal(phys, eager, check_exact=False, rtol=1e-9)

    def test_multibyte_key_falls_back(self):
        df = self._frame()
        df.loc[::5, "rf"] = "AB"
        plan = self._plan(df)
        phys = plan.collect(use_physical_planner=True)
        eager = plan.collect(use_physical_planner=False)
        tm.assert_frame_equal(phys, eager, check_exact=False, rtol=1e-9)

    def test_numeric_keys_not_fused(self):
        df = pd.DataFrame({"k": np.arange(1000) % 7, "v": np.arange(1000.0)})
        plan = (
            df.lazy().filter(col("v") > 10).group_by("k").agg(col("v").sum().alias("s"))
        )
        assert "FusedFilterAgg" not in plan.explain(physical=True)


@pytest.mark.parametrize("selected", [False, True])
def test_dense_count_order_sizes_and_first_appearance(selected):
    from pandas._libs.lazy_groupby import dense_count_order

    rng = np.random.default_rng(13)
    keys = rng.integers(100, 160, 5_000).astype(np.int64)
    keep = rng.random(len(keys)) < 0.4 if selected else np.ones(len(keys), dtype=bool)
    counts = np.zeros(60, dtype=np.int64)
    order = np.empty(60, dtype=np.int64)
    n = dense_count_order(
        keys, 100, keep.view(np.uint8) if selected else None, counts, order
    )
    kept = pd.Series(keys[keep])
    expected = kept.groupby(kept, sort=False).size()
    tm.assert_numpy_array_equal(order[:n] + 100, expected.index.to_numpy())
    tm.assert_numpy_array_equal(counts[order[:n]], expected.to_numpy())
    assert counts.sum() == keep.sum()
