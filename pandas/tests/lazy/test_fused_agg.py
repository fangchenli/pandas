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
        eager = got.collect(use_physical_planner=False)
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
                    pa.array(
                        rng.choice(choices, n).tolist(), type=getattr(pa, string_type)()
                    )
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


class TestGroupedStringKeyNaN:
    """Grouped sums are checked for NaN after the kernel, per group."""

    _frame = TestGroupedStringKeyFusion._frame
    _plan = TestGroupedStringKeyFusion._plan

    def _both(self, df):
        plan = self._plan(df)
        phys = plan.collect(use_physical_planner=True)
        eager = plan.collect(use_physical_planner=False)
        tm.assert_frame_equal(phys, eager, check_exact=False, rtol=1e-9)
        return phys

    @pytest.mark.parametrize("column", ["qty", "px", "disc"])
    @pytest.mark.parametrize("kept", [True, False])
    def test_nan_in_a_summed_column(self, column, kept):
        # among the kept rows the sums skip it (the exact path); among
        # the dropped rows it changes nothing
        df = self._frame(20_000)
        rows = df.index[(df["dt"] <= pd.Timestamp("2021-06-01")) == kept][:3]
        df.loc[rows, column] = np.nan
        phys = self._both(df)
        assert not phys.isna().any().any()

    def test_count_of_a_summed_column_with_nan(self):
        df = self._frame(20_000)
        df.loc[df.index[::7], "qty"] = np.nan
        phys = self._both(df)
        kept = df[df["dt"] <= pd.Timestamp("2021-06-01")]
        assert int(phys["n"].sum()) == int(kept["qty"].notna().sum())

    def test_count_of_an_unsummed_column_with_nan(self):
        df = self._frame(20_000)
        df["other"] = df["qty"].where(df.index % 5 != 0)
        plan = (
            df.lazy()
            .filter(col("dt") <= pd.Timestamp("2021-06-01"))
            .group_by("rf", "ls")
            .agg(col("px").sum().alias("s"), col("other").count().alias("n"))
            .sort("rf", "ls")
        )
        phys = plan.collect(use_physical_planner=True)
        eager = plan.collect(use_physical_planner=False)
        tm.assert_frame_equal(phys, eager, check_exact=False, rtol=1e-9)
        kept = df[df["dt"] <= pd.Timestamp("2021-06-01")]
        assert int(phys["n"].sum()) == int(kept["other"].notna().sum())

    def test_infinite_values_agree(self):
        df = self._frame(20_000)
        df.loc[df.index[:2], "px"] = [np.inf, -np.inf]
        df.loc[df.index[:2], ["rf", "ls"]] = ["A", "F"]
        self._both(df)

    def test_parallel_kernel_and_missing_groups(self):
        # over a million rows the kernel runs per row range; a flag pair
        # that never occurs gives no group
        df = self._frame(1_100_000)
        df.loc[(df["rf"] == "R") & (df["ls"] == "O"), "ls"] = "F"
        phys = self._both(df)
        assert len(phys) == 5

    def test_filter_keeps_nothing(self):
        df = self._frame(5_000)
        df["dt"] = pd.Timestamp("2030-01-01")
        assert len(self._both(df)) == 0


class TestGroupedKernel:
    def _run(self, rng, n, n_groups, by, kinds, lo=0, hi=None, nan_at=None):
        from pandas._libs.lazy_fused_agg import fused_filter_group_aggs

        hi = n if hi is None else hi
        a, b, c = (rng.uniform(0.5, 2, n) for _ in range(3))
        if nan_at is not None:
            a[nan_at] = np.nan
        date = rng.integers(0, 100, n)
        keep = (date >= 10) & (date <= 80)
        if by == "bytes":
            present = [np.array([65, 78, 82], np.uint8), np.array([70, 79], np.uint8)]
            keys = [p[rng.integers(0, len(p), n)] for p in present]
            luts = []
            for p in present:
                lut = np.full(256, 255, dtype=np.uint8)
                lut[p] = np.arange(len(p), dtype=np.uint8)
                luts.append(lut)
            gid = luts[0][keys[0]].astype(np.int64) * 2 + luts[1][keys[1]]
            n_groups = 6
            extra = (None, n_groups, lo, hi, keys, np.array([3, 2]), luts)
        else:
            gid = rng.integers(0, n_groups, n)
            extra = (gid, n_groups, lo, hi)
        cols = {0: (a,), 1: (a, b), 2: (), 3: (a,), 4: (a,), 5: (a, b), 6: (a, b, c)}
        args = [cols[k] + (None,) * (3 - len(cols[k])) for k in kinds]
        out, counts, first = fused_filter_group_aggs(
            [np.ascontiguousarray(date, dtype=np.int64)],
            np.array([10], dtype=np.int64),
            np.array([80], dtype=np.int64),
            [],
            np.empty(0),
            np.empty(0),
            np.array(kinds, dtype=np.int64),
            [x[0] for x in args],
            [x[1] for x in args],
            [x[2] for x in args],
            *extra,
        )
        live = np.zeros(n, dtype=bool)
        live[lo:hi] = keep[lo:hi]
        tm.assert_numpy_array_equal(
            counts, np.bincount(gid[live], minlength=n_groups).astype(np.int64)
        )
        # each group's first kept row, -1 for a group with none
        want_first = np.full(n_groups, -1, dtype=np.int64)
        rows = np.flatnonzero(live)
        ids, at = np.unique(gid[rows], return_index=True)
        want_first[ids] = rows[at]
        tm.assert_numpy_array_equal(first, want_first)
        addend = {0: a, 1: a * b, 5: a * (1 - b), 6: a * (1 - b) * (1 + c)}
        for k, kind in enumerate(kinds):
            if kind == 2:
                want = counts.astype(np.float64)
            elif kind in (3, 4):
                want = np.full(n_groups, np.nan)
                fn = np.minimum if kind == 3 else np.maximum
                init = np.inf if kind == 3 else -np.inf
                seen = np.full(n_groups, init)
                fn.at(seen, gid[live], a[live])
                want[counts > 0] = seen[counts > 0]
            else:
                want = np.bincount(
                    gid[live], weights=addend[kind][live], minlength=n_groups
                )
            tm.assert_almost_equal(out[k], want.astype(np.float64), rtol=1e-11)
        return out, counts, gid, live

    @pytest.mark.parametrize("by", ["bytes", "codes"])
    @pytest.mark.parametrize("n_groups", [5, 4096, 4097, 20_000])
    def test_matches_numpy(self, by, n_groups):
        # 4096 groups and fewer keep several copies of the tables
        rng = np.random.default_rng(3)
        self._run(rng, 30_011, n_groups, by, [0, 1, 2, 3, 4, 5, 6, 0])

    @pytest.mark.parametrize("by", ["bytes", "codes"])
    @pytest.mark.parametrize("bounds", [(0, 0), (5, 6), (4095, 8200), (100, 30_011)])
    def test_row_ranges(self, by, bounds):
        rng = np.random.default_rng(4)
        self._run(rng, 30_011, 7, by, [0, 2, 4], *bounds)

    def test_counts_only(self):
        rng = np.random.default_rng(5)
        self._run(rng, 9_000, 3, "codes", [2])

    def test_nan_addend_makes_the_sum_nan(self):
        from pandas._libs.lazy_fused_agg import fused_filter_group_aggs

        a = np.array([1.0, np.nan, 2.0, 4.0])
        gid = np.array([0, 1, 0, 2], dtype=np.int64)
        out, counts, first = fused_filter_group_aggs(
            [],
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            [],
            np.empty(0),
            np.empty(0),
            np.array([0], dtype=np.int64),
            [a],
            [None],
            [None],
            gid,
            3,
            0,
            4,
        )
        assert out[0][0] == 3.0 and np.isnan(out[0][1]) and out[0][2] == 4.0
        assert counts.tolist() == [2, 1, 1]

    def test_bad_inputs_raise(self):
        from pandas._libs.lazy_fused_agg import fused_filter_group_aggs

        e_i, e_f = np.empty(0, dtype=np.int64), np.empty(0)
        kinds = np.array([2], dtype=np.int64)
        keys = [np.array([65, 66, 67], dtype=np.uint8)]
        lut = np.full(256, 255, dtype=np.uint8)
        lut[[65, 66]] = [0, 1]

        def run(codes, n_groups, end, *more):
            return fused_filter_group_aggs(
                [], e_i, e_i, [], e_f, e_f, kinds, [None], [None], [None],
                codes, n_groups, 0, end, *more,
            )  # fmt: skip

        with pytest.raises(ValueError, match="not below"):
            run(None, 2, 3, keys, np.array([2]), [lut])  # byte 67 has no code
        assert run(None, 2, 2, keys, np.array([2]), [lut])[1].tolist() == [1, 1]
        with pytest.raises(ValueError, match="too small"):
            run(None, 1, 2, keys, np.array([2]), [lut])
        with pytest.raises(ValueError, match="reach end"):
            run(None, 2, 4, keys, np.array([2]), [lut])
        with pytest.raises(ValueError, match="256"):
            run(None, 2, 2, keys, np.array([2]), [lut[:100]])
        with pytest.raises(ValueError, match="codes or key bytes"):
            run(None, 2, 2)
        with pytest.raises(ValueError, match="past the codes"):
            run(np.zeros(2, dtype=np.int64), 2, 3)


def test_byte_histogram_and_present_bytes():
    from pandas._libs.lazy_fused_agg import byte_histogram

    from pandas.lazy.physical.groupby.keys import present_bytes

    rng = np.random.default_rng(8)
    for n in (0, 1, 3, 4, 5, 10_007):
        values = rng.integers(0, 256, n).astype(np.uint8)
        tm.assert_numpy_array_equal(
            byte_histogram(values), np.bincount(values, minlength=256).astype(np.int64)
        )
    values = np.array([82, 65, 65, 78], dtype=np.uint8)
    first = present_bytes(values)
    assert first.tolist() == [65, 78, 82] and first.dtype == np.uint8
    assert present_bytes(values) is first  # remembered for this array
    assert present_bytes(values.copy()) is not first


@pytest.mark.parametrize("n,span", [(1, 1), (10, 50), (5000, 300), (5000, 5000)])
@pytest.mark.parametrize("selected", [False, True])
@pytest.mark.parametrize("threads", [2, 4])
def test_dense_count_order_chunks_is_the_single_pass(n, span, selected, threads):
    from pandas._libs.lazy_groupby import dense_count_order

    import pandas as pd
    from pandas.lazy.physical.groupby import reduce as gb_reduce

    rng = np.random.default_rng(n + span)
    keys = rng.integers(7, 7 + span, n)
    sel8 = (rng.random(n) < 0.4).view(np.uint8) if selected else None
    counts = np.zeros(span, dtype=np.int64)
    slots = np.empty(span, dtype=np.int64)
    m = dense_count_order(keys, 7, sel8, counts, slots)
    with pd.option_context("compute.lazy.threads", threads):
        got_counts, got_slots = gb_reduce._dense_count_order_chunks(keys, 7, span, sel8)
    tm.assert_numpy_array_equal(got_counts, counts)
    tm.assert_numpy_array_equal(got_slots, slots[:m])


@pytest.mark.parametrize("seed", range(12))
def test_run_kernels_through_rows_match_the_gathered_ones(seed):
    from pandas._libs import lazy_groupby as lg

    rng = np.random.default_rng(seed)
    n = int(rng.choice([1, 9, 400, 20_000]))
    longest = int(rng.choice([1, 3, 8, 40, 200]))
    keys = np.repeat(np.arange(n), rng.integers(1, longest + 1, n)).astype(np.int64)
    if seed == 5:
        keys[len(keys) // 2 :] -= 3  # not sorted
    vals = rng.integers(0, int(rng.choice([2, 7, 10**6])), len(keys))
    rows = np.flatnonzero(rng.random(len(keys)) < rng.choice([0.2, 0.9, 1.0]))
    for lo, hi in ((0, len(rows)), (len(rows) // 3, len(rows) - len(rows) // 4)):
        want_starts = np.empty(max(hi - lo, 1), dtype=np.int64)
        want = lg.sorted_run_starts_i8(keys[rows[lo:hi]], want_starts)
        got_starts = np.empty(max(hi - lo, 1), dtype=np.int64)
        got = lg.sorted_run_starts_rows_i8(keys, rows, lo, hi, got_starts)
        assert got == want
        if want <= 0:
            continue
        tm.assert_numpy_array_equal(got_starts[:got], want_starts[:want])
        starts = want_starts[:want]
        want_counts = np.empty(want, dtype=np.int64)
        lg.runs_nunique_i8(np.ascontiguousarray(vals[rows[lo:hi]]), starts, want_counts)
        got_counts = np.empty(want, dtype=np.int64)
        lg.runs_nunique_rows_i8(vals, rows, lo, hi, starts, got_counts)
        tm.assert_numpy_array_equal(got_counts, want_counts)


def test_string_hash_groupby_declines_an_empty_table():
    # the sampled cardinality gate divided by the sample's length
    import pyarrow as pa

    from pandas.lazy.physical.groupby import keys as gb_keys

    table = pa.table(
        {"k": pa.array([], type=pa.string()), "v": pa.array([], pa.int64())}
    )
    assert (
        gb_keys._string_hash_grouped_table(table, ["k"], [("v_sum", "v", "sum")])
        is None
    )


@pytest.mark.parametrize("keys", [[], ["k"]])
def test_columns_in_the_order_of_the_query(keys):
    # a mean came after the other aggregates
    df = pd.DataFrame({"k": [1, 1, 2, 2], "x": [1.0, 2.0, 3.0, 4.0]})
    x = col("x")
    aggs = [x.mean().alias("a"), x.count().alias("b"), x.sum().alias("c")]
    query = df.lazy().filter(x > 1.5)
    query = query.group_by(*keys).agg(*aggs) if keys else query.agg(*aggs)
    result = query.collect()
    assert list(result.columns) == [*keys, "a", "b", "c"]
    tm.assert_frame_equal(
        result, query.collect(optimize=False, use_physical_planner=False)
    )
