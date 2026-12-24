"""
Tests for the Cython single-pass hash join (pandas._libs.lazy_join) and its
engine integration (PhysicalHashJoin._try_cython_join).

The contract under test: for eligible joins (inner, single int key) the
physical engine's output is EXACTLY pd.merge's, row order included — whether
the kernel runs in its natural direction (build right, probe left) or swapped
(build on a much smaller left, with the stable regroup restoring pd.merge's
left-row-major order).
"""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col
from pandas.tests.lazy.test_evaluators_agree import room_for_missing


@pytest.fixture
def rng():
    return np.random.default_rng(0)


class TestKernelIndexers:
    """Kernel-level: indexers match pd.merge's join result exactly."""

    @pytest.mark.parametrize(
        "n_left,n_right,key_range",
        [
            (1000, 800, 50),  # dup x dup
            (5000, 1000, 1000),  # right unique-ish
            (500, 20000, 800),  # left small
            (3000, 3000, 1000),  # negatives mixed in below
        ],
    )
    def test_indexers_match_pd_merge(self, rng, n_left, n_right, key_range):
        from pandas.lazy.backends.numpy.join import inner_join_indexers_i8

        lk = rng.integers(-key_range // 2, key_range, n_left).astype(np.int64)
        rk = rng.integers(-key_range // 2, key_range, n_right).astype(np.int64)
        li, ri = inner_join_indexers_i8(lk, rk)
        left = pd.DataFrame({"k": lk, "li": np.arange(n_left)})
        right = pd.DataFrame({"k": rk, "ri": np.arange(n_right)})
        ref = left.merge(right, on="k", how="inner")
        assert len(ref) == len(li)
        assert (ref["li"].to_numpy() == li).all()
        assert (ref["ri"].to_numpy() == ri).all()

    def test_empty_sides(self):
        from pandas.lazy.backends.numpy.join import inner_join_indexers_i8

        a = np.arange(10, dtype=np.int64)
        e = np.empty(0, dtype=np.int64)
        for lk, rk in [(a, e), (e, a), (e, e)]:
            li, ri = inner_join_indexers_i8(lk, rk)
            assert len(li) == 0 and len(ri) == 0

    def test_parallel_path_matches_serial(self, rng):
        from pandas.lazy.backends.numpy.join import inner_join_indexers_i8

        lk = rng.integers(0, 100_000, 1_200_000).astype(np.int64)
        rk = np.arange(100_000, dtype=np.int64)
        li, ri = inner_join_indexers_i8(lk, rk)
        assert len(li) == len(lk)  # every probe hits
        assert (lk == rk[ri]).all()
        assert (li == np.arange(len(lk))).all()  # left order preserved

    def test_selectivity_bail(self, rng):
        from pandas.lazy.backends.numpy.join import inner_join_indexers_i8

        lk = rng.integers(0, 1000, 300_000).astype(np.int64)
        rk = np.arange(1000, dtype=np.int64)  # 100% hit rate
        assert inner_join_indexers_i8(lk, rk, max_hit_fraction=0.5) is None


class TestDenseUniqueJoin:
    """Direct-address path: unique, dense build keys."""

    @pytest.mark.parametrize("parallel", [False, True])
    def test_matches_pd_merge(self, rng, monkeypatch, parallel):
        from pandas.lazy.backends.numpy import join as join_mod

        if parallel:
            monkeypatch.setattr(join_mod, "PARALLEL_JOIN_MIN_ROWS", 10)
        rk = rng.permutation(np.arange(-500, 1500, dtype=np.int64))[:1500]
        # probe keys below, inside and above the build range, plus extremes
        lk = rng.integers(-2000, 3000, 4000).astype(np.int64)
        lk[:2] = [np.iinfo(np.int64).min, np.iinfo(np.int64).max]
        assert join_mod.dense_unique_join(lk, rk, None) is not None
        li, ri = join_mod.inner_join_indexers_i8(lk, rk)
        left = pd.DataFrame({"k": lk, "li": np.arange(len(lk))})
        right = pd.DataFrame({"k": rk, "ri": np.arange(len(rk))})
        ref = left.merge(right, on="k", how="inner")
        assert (ref["li"].to_numpy() == li).all()
        assert (ref["ri"].to_numpy() == ri).all()

    def test_duplicate_or_sparse_build_keys_fall_back(self):
        from pandas.lazy.backends.numpy.join import dense_unique_join

        lk = np.arange(10, dtype=np.int64)
        dup = np.array([1, 2, 2, 3], dtype=np.int64)
        sparse = np.array([0, 2**40], dtype=np.int64)
        assert dense_unique_join(lk, dup, None) is None
        assert dense_unique_join(lk, sparse, None) is None

    def test_selectivity_bail(self, rng):
        from pandas.lazy.backends.numpy.join import inner_join_indexers_i8

        lk = rng.integers(0, 1000, 300_000).astype(np.int64)
        rk = np.arange(1000, dtype=np.int64)
        assert inner_join_indexers_i8(lk, rk, max_hit_fraction=0.5) is None
        lk[::4] += 5000  # 25% misses: under the cap, so the join runs
        li, ri = inner_join_indexers_i8(lk, rk, max_hit_fraction=0.9)
        assert (lk[li] == rk[ri]).all()
        assert len(li) == int((lk < 1000).sum())


class TestEngineParity:
    """Engine-level: physical output equals eager (pd.merge) exactly."""

    def _check(self, left, right, **jkw):
        plan_l = left.lazy().join(right.lazy(), **jkw)
        phys = plan_l.collect(use_physical_planner=True)
        eager = plan_l.collect(use_physical_planner=False)
        tm.assert_frame_equal(phys, eager)

    def test_right_unique(self, rng):
        left = pd.DataFrame(
            {"k": rng.integers(0, 1000, 5000), "v": rng.standard_normal(5000)}
        )
        right = pd.DataFrame({"rk": np.arange(1000), "w": rng.standard_normal(1000)})
        self._check(left, right, left_on="k", right_on="rk")

    def test_swap_path_left_small(self, rng):
        left = pd.DataFrame({"lk": np.arange(500) + 100, "v": rng.standard_normal(500)})
        right = pd.DataFrame(
            {"k2": rng.integers(0, 800, 20000), "w": rng.standard_normal(20000)}
        )
        self._check(left, right, left_on="lk", right_on="k2")

    def test_dup_dup_shared_key(self, rng):
        a = pd.DataFrame(
            {"k": rng.integers(0, 50, 3000), "v": rng.standard_normal(3000)}
        )
        b = pd.DataFrame(
            {"k": rng.integers(0, 50, 2500), "w": rng.standard_normal(2500)}
        )
        self._check(a, b, on="k")

    def test_misses_and_negative_keys(self, rng):
        left = pd.DataFrame(
            {"k": rng.integers(-50, 2000, 3000), "v": rng.standard_normal(3000)}
        )
        right = pd.DataFrame({"rk": np.arange(1000), "w": rng.standard_normal(1000)})
        self._check(left, right, left_on="k", right_on="rk")

    def test_string_payload_rides_through(self, rng):
        left = pd.DataFrame(
            {
                "k": rng.integers(0, 1000, 5000),
                "s": rng.choice(["aa", "bb", "cc"], 5000),
            }
        )
        right = pd.DataFrame({"rk": np.arange(1000), "w": rng.standard_normal(1000)})
        self._check(left, right, left_on="k", right_on="rk")

    def test_int32_keys(self, rng):
        left = pd.DataFrame(
            {
                "k": rng.integers(0, 100, 4000).astype("int32"),
                "v": np.ones(4000),
            }
        )
        right = pd.DataFrame({"rk": np.arange(100, dtype="int32"), "w": np.ones(100)})
        self._check(left, right, left_on="k", right_on="rk")

    def test_empty_result(self):
        left = pd.DataFrame({"k": np.arange(10) + 5000, "v": np.ones(10)})
        right = pd.DataFrame({"rk": np.arange(1000), "w": np.ones(1000)})
        self._check(left, right, left_on="k", right_on="rk")


class TestJoinChainComposition:
    """Late-materialization join chains (PhysicalHashJoin._execute_composite).

    Chains of inner int-key joins compose kernel indexers instead of
    gathering intermediate payloads; output must equal the eager cascade
    exactly (order included), and ineligible steps must degrade gracefully.
    """

    def _check(self, plan):
        phys = plan.collect(use_physical_planner=True)
        eager = plan.collect(use_physical_planner=False)
        tm.assert_frame_equal(phys, eager)

    def test_three_table_chain(self, rng):
        a = pd.DataFrame(
            {"k1": rng.integers(0, 300, 4000), "v": rng.standard_normal(4000)}
        )
        b = pd.DataFrame(
            {
                "k1": np.arange(300),
                "k2": rng.integers(0, 100, 300),
                "w": rng.standard_normal(300),
            }
        )
        c = pd.DataFrame({"k2": np.arange(100), "x": rng.standard_normal(100)})
        self._check(a.lazy().join(b.lazy(), on="k1").join(c.lazy(), on="k2"))

    def test_full_match_steps_then_selective_reusing_a_key(self, rng):
        # steps where every row matches a unique key keep the chain's rows
        # in place (no remap); a later selective step and a key column read
        # by two steps (gathered once, then re-used) must still line up
        n = 6000
        a = pd.DataFrame(
            {
                "k1": rng.integers(0, 300, n),
                "k2": rng.integers(0, 80, n),
                "v": rng.standard_normal(n),
            }
        )
        a = a[a["v"] > -1.0]  # the chain's base keeps a row index
        b = pd.DataFrame({"k1": np.arange(300), "w": rng.standard_normal(300)})
        c = pd.DataFrame({"k2": np.arange(80), "x": rng.standard_normal(80)})
        d = pd.DataFrame(
            {"j": rng.permutation(300)[:120], "y": rng.standard_normal(120)}
        )
        e = pd.DataFrame({"m": np.arange(300), "z": rng.standard_normal(300)})
        self._check(
            a.lazy()
            .join(b.lazy(), on="k1")
            .join(c.lazy(), on="k2")
            .join(d.lazy(), left_on="k1", right_on="j")
            .join(e.lazy(), left_on="k1", right_on="m")
        )

    @pytest.fixture
    def selections(self, monkeypatch):
        """Hand filters under a chain over as kept rows at any size, and
        record what each one returned."""
        from pandas.lazy.physical import fused

        monkeypatch.setattr(fused, "_CHAIN_SELECTION_MIN_ROWS", 0)
        seen = []
        orig = fused.PhysicalFusedPipeline._execute_selected

        def spy(self, arrays):
            out = orig(self, arrays)
            seen.append(out)
            return out

        monkeypatch.setattr(fused.PhysicalFusedPipeline, "_execute_selected", spy)
        return seen

    def _chain_tables(self, rng):
        n = 6000
        a = pd.DataFrame(
            {
                "k1": rng.integers(0, 300, n),
                "k2": rng.integers(0, 80, n),
                "v": rng.standard_normal(n),
            }
        )
        b = pd.DataFrame(
            {
                "k1": np.arange(300),
                "w": rng.standard_normal(300),
                "g": rng.integers(0, 5, 300),
            }
        )
        c = pd.DataFrame({"k2": np.arange(80), "x": rng.standard_normal(80)})
        return a, b, c

    @pytest.mark.parametrize("project", [False, True])
    def test_filtered_bases_hand_over_kept_rows(self, rng, selections, project):
        # a filter feeding the chain leaves its columns in place and passes
        # the kept rows; the chain gathers the key there and the payloads
        # once at the end. Left-most, middle and last base alike.
        from pandas.lazy.physical.join.composite import SelectedArrays

        a, b, c = self._chain_tables(rng)
        la = a.lazy().filter((col("v") > -0.3) & (col("k2") < 70))
        lb = b.lazy().filter(col("g") != 2)
        lc = c.lazy().filter(col("x") < 0.8)
        if project:
            la = la.select(col("v"), col("k1"), col("k2"))
            lb = lb.select(col("k1"), col("w"))
        self._check(la.join(lb, on="k1").join(lc, on="k2"))
        assert sum(isinstance(s, SelectedArrays) for s in selections) == 3

    def test_filtered_bases_edge_selections(self, rng, selections):
        # a filter keeping every row hands over plain columns; one keeping
        # none an empty selection; a string payload is gathered by the
        # chain like any other
        from pandas.lazy.physical.join.composite import SelectedArrays

        a, b, c = self._chain_tables(rng)
        b["s"] = pd.array([f"s{i % 7}" for i in range(300)], dtype="string[pyarrow]")
        la = a.lazy().filter(col("v") > -100.0)
        lb = b.lazy().filter(col("g") != 2)
        self._check(la.join(lb, on="k1").join(c.lazy(), on="k2"))
        assert sum(isinstance(s, SelectedArrays) for s in selections) == 1
        selections.clear()
        lc = c.lazy().filter(col("x") > 100.0)
        self._check(
            a.lazy().filter(col("v") > 0).join(b.lazy(), on="k1").join(lc, on="k2")
        )
        assert sum(isinstance(s, SelectedArrays) for s in selections) == 2

    def test_filtered_base_selection_is_materialized_off_the_chain_path(
        self, rng, selections
    ):
        # a step the chain cannot compose (float key) joins the gathered
        # rows instead, and so does a context that keeps the row index
        a, b, c = self._chain_tables(rng)
        c["k2"] = c["k2"].astype("float64")
        a2 = a.assign(k2=a["k2"].astype("float64"))
        self._check(
            a2.lazy()
            .filter(col("v") > 0)
            .join(b.lazy().filter(col("g") != 2), on="k1")
            .join(c.lazy().filter(col("x") < 0.8), on="k2")
        )
        a3 = a.set_index(pd.Index(np.arange(len(a))[::-1], name="idx"))
        self._check(
            a3.lazy()
            .filter(col("v") > 0)
            .join(b.lazy().filter(col("g") != 2), on="k1")
            .join(self._chain_tables(rng)[2].lazy(), on="k2")
        )

    @pytest.fixture
    def pending(self, monkeypatch, selections):
        """Leave filters under a chain pending at any size, and record the
        membership masks the chain narrows them with."""
        from pandas.lazy.physical import (
            fused,
        )
        from pandas.lazy.physical.join import (
            composite as join_composite,
        )

        monkeypatch.setattr(fused, "_CHAIN_PENDING_MIN_ROWS", 0)
        monkeypatch.setattr(fused, "_CONJUNCT_MIN_ROWS", 0)
        reduced = []
        orig = join_composite.SelectedArrays.reduce

        def spy(self, member):
            reduced.append((len(member), int(member.sum())))
            return orig(self, member)

        monkeypatch.setattr(join_composite.SelectedArrays, "reduce", spy)
        return reduced

    def _fact_and_dims(self, rng, n=8000):
        fact = pd.DataFrame(
            {
                "k": rng.integers(-50, 900, n),
                "d": rng.integers(0, 40, n),
                "v": rng.standard_normal(n),
                "s": pd.array(
                    rng.choice(["R", "A", "N", None], n), dtype="string[pyarrow]"
                ),
            }
        )
        small = pd.DataFrame(
            {
                "k": rng.permutation(np.arange(-100, 1000))[:300],
                "w": rng.standard_normal(300),
            }
        )
        dim = pd.DataFrame({"d": np.arange(40), "x": rng.standard_normal(40)})
        return fact, small, dim

    @pytest.mark.parametrize(
        "predicate",
        [
            col("v") > -0.2,
            (col("v") > -0.2) & (col("v") < 1.5),
            col("s") == "R",
            (col("s").isin(["R", "A"])) & (col("v") > -0.5),
            (col("s").str.contains("R|N")) & (col("d") < 30),
            col("v") > col("v").mean(),
        ],
        ids=["num", "range", "str_eq", "str_isin_num", "regex_num", "not_row_wise"],
    )
    def test_pending_filter_narrowed_to_the_other_sides_keys(
        self, rng, pending, predicate
    ):
        # the filter of a large base waits for the chain, which first drops
        # the rows whose key the small side lacks (keys outside its range
        # and negative keys included); the result is the plain join's
        fact, small, dim = self._fact_and_dims(rng)
        # the big base on the right of the step ...
        self._check(
            small.lazy()
            .join(fact.lazy().filter(predicate), on="k")
            .join(dim.lazy(), on="d")
        )
        assert pending and pending[0][0] == len(fact), pending
        assert 0 < pending[0][1] < len(fact)
        # ... and as the chain's left-most base
        pending.clear()
        self._check(
            fact.lazy()
            .filter(predicate)
            .join(small.lazy().filter(col("w") > -1.0), on="k")
            .join(dim.lazy(), on="d")
        )
        assert pending and pending[0][0] == len(fact), pending

    def test_pending_filter_edge_cases(self, rng, pending):
        fact, small, dim = self._fact_and_dims(rng)
        # no key in common: every row is dropped before the filter runs
        far = small.assign(k=small["k"] + 5000)
        tail = dim.lazy()
        self._check(
            far.lazy().join(fact.lazy().filter(col("v") > 0), on="k").join(tail, on="d")
        )
        assert pending == [(len(fact), 0)]
        # the other side is not small: the filter runs on every row
        pending.clear()
        big = pd.DataFrame({"k": np.arange(-50, 900), "w": 1.0})
        big = pd.concat([big] * 3, ignore_index=True)
        self._check(
            big.lazy().join(fact.lazy().filter(col("v") > 0), on="k").join(tail, on="d")
        )
        assert pending == []
        # a key range too wide for a table: likewise
        wide = small.copy()
        wide.loc[0, "k"] = 10**12
        self._check(
            wide.lazy()
            .join(fact.lazy().filter(col("v") > 0), on="k")
            .join(tail, on="d")
        )
        assert pending == []
        # a filter keeping every row, and two filters in a row
        self._check(
            small.lazy()
            .join(fact.lazy().filter(col("v") > -100.0), on="k")
            .join(dim.lazy().filter(col("x") > -100.0), on="d")
        )
        pending.clear()
        self._check(
            small.lazy()
            .join(fact.lazy().filter(col("v") > -0.5).filter(col("d") != 3), on="k")
            .join(tail, on="d")
        )
        assert len(pending) == 1

    def test_key_member_mask(self, rng):
        from pandas.lazy.backends.numpy.join import key_member_mask

        keys = rng.integers(-500, 5000, 80_011)
        present = rng.integers(-300, 3000, 700)
        expected = np.isin(keys, present)
        tm.assert_numpy_array_equal(key_member_mask(keys, present, 1 << 20), expected)
        tm.assert_numpy_array_equal(
            key_member_mask(keys.astype(np.int32), present.astype(np.int16), 1 << 20),
            expected,
        )
        assert not key_member_mask(keys, present[:0], 1 << 20).any()
        # a range wider than allowed, or a sample that mostly hits: no mask
        assert key_member_mask(keys, np.array([0, 10**11]), 1 << 20) is None
        many = rng.integers(-500, 5000, 20_000)
        assert key_member_mask(keys, many, 1 << 20, max_hit=0.25) is None
        few = present[:20]
        tm.assert_numpy_array_equal(
            key_member_mask(keys, few, 1 << 20, max_hit=0.25), np.isin(keys, few)
        )

    @pytest.mark.parametrize("unique_right", [True, False])
    def test_large_probe_is_screened_before_hashing(
        self, rng, monkeypatch, unique_right
    ):
        # a probe side much larger than the build side is tested against a
        # key table first and only the hits are hashed: same pairs, same
        # (left-major) order as the unscreened kernel
        from pandas.lazy.backends.numpy import join as J

        left = rng.integers(-1000, 2_000_000, 300_000)
        right = rng.integers(0, 1_500_000, 3000)
        if unique_right:
            right = np.unique(right)
            rng.shuffle(right)
        screened = J.inner_join_indexers_i8(left, right)
        monkeypatch.setattr(J, "_PRESCREEN_MIN_ROWS", 1 << 60)
        plain = J.inner_join_indexers_i8(left, right)
        tm.assert_numpy_array_equal(screened[0], plain[0])
        tm.assert_numpy_array_equal(screened[1], plain[1])
        assert len(plain[0]) > 0
        # no key in common
        monkeypatch.setattr(J, "_PRESCREEN_MIN_ROWS", 200_000)
        none = J.inner_join_indexers_i8(left, right + 5_000_000)
        assert len(none[0]) == 0 and len(none[1]) == 0

    def test_chain_under_projection_gathers_only_read_columns(self, rng):
        from pandas.lazy.physical.join.chain import PhysicalJoinChain
        from pandas.lazy.physical.planner import PhysicalPlanner

        a = pd.DataFrame(
            {"k1": rng.integers(0, 300, 4000), "v": rng.standard_normal(4000)}
        )
        b = pd.DataFrame(
            {
                "k1": np.arange(300),
                "k2": rng.integers(0, 100, 300),
                "w": rng.standard_normal(300),
            }
        )
        c = pd.DataFrame({"k2": np.arange(100), "x": rng.standard_normal(100)})
        plan = (
            a.lazy()
            .join(b.lazy(), on="k1")
            .join(c.lazy(), on="k2")
            .filter(col("w") > -0.5)
            .select((col("v") * col("x")).alias("vx"), col("w"))
        )
        self._check(plan)

        chains = []

        def walk(node):
            if isinstance(node, PhysicalJoinChain):
                chains.append(node)
            for child in node.children():
                walk(child)

        walk(PhysicalPlanner().plan(plan._get_optimized_plan()))
        assert [c.outputs for c in chains] == [frozenset({"v", "x", "w"})]

    def test_dense_join_scratch_reuse(self, rng):
        # the position array is a re-used scratch buffer: a join after one
        # with a wider (or narrower) key range must not see its entries
        import pandas.lazy.backends.numpy.join as nj

        for hi in (50_000, 500, 20_000, 60_000):
            right = rng.permutation(np.arange(hi, dtype=np.int64))[: hi // 2]
            left = rng.integers(0, hi + 50, 3_000).astype(np.int64)
            got = nj.dense_unique_join(left, right, None)
            lookup = pd.Series(np.arange(len(right)), index=right)
            hit = np.flatnonzero(np.isin(left, right))
            tm.assert_numpy_array_equal(got[0], hit.astype(np.int64))
            tm.assert_numpy_array_equal(
                got[1], lookup.loc[left[hit]].to_numpy().astype(np.int64)
            )

    def test_chain_with_duplicate_keys(self, rng):
        a = pd.DataFrame(
            {"k1": rng.integers(0, 300, 4000), "v": rng.standard_normal(4000)}
        )
        b = pd.DataFrame(
            {
                "k1": np.arange(300),
                "k2": rng.integers(0, 50, 300),
                "w": rng.standard_normal(300),
            }
        )
        d = pd.DataFrame(
            {"k3": rng.integers(0, 50, 5000), "y": rng.standard_normal(5000)}
        )
        self._check(
            a.lazy().join(b.lazy(), on="k1").join(d.lazy(), left_on="k2", right_on="k3")
        )

    def test_ineligible_step_degrades_gracefully(self, rng):
        a = pd.DataFrame(
            {"k1": rng.integers(0, 300, 4000), "v": rng.standard_normal(4000)}
        )
        e = pd.DataFrame(
            {
                "s": rng.choice(["p", "q", "r"], 300),
                "k1": np.arange(300),
                "z": np.ones(300),
            }
        )
        f = pd.DataFrame({"s": ["p", "q"], "t": [1.0, 2.0]})
        self._check(a.lazy().join(e.lazy(), on="k1").join(f.lazy(), on="s"))

    def test_chain_into_groupby(self, rng):
        a = pd.DataFrame(
            {"k1": rng.integers(0, 300, 4000), "v": rng.standard_normal(4000)}
        )
        b = pd.DataFrame(
            {
                "k1": np.arange(300),
                "k2": rng.integers(0, 100, 300),
                "w": rng.standard_normal(300),
            }
        )
        c = pd.DataFrame({"k2": np.arange(100), "x": rng.standard_normal(100)})
        plan = (
            a.lazy()
            .join(b.lazy(), on="k1")
            .join(c.lazy(), on="k2")
            .group_by("k2")
            .agg(col("v").sum().alias("sv"), col("x").mean().alias("mx"))
        )
        phys = plan.collect(use_physical_planner=True).sort_values("k2")
        eager = plan.collect(use_physical_planner=False).sort_values("k2")
        tm.assert_frame_equal(phys.reset_index(drop=True), eager.reset_index(drop=True))


class TestTwoKeyPackedJoin:
    """Composite (two-int-key) joins pack into one int64 key and use the
    Cython kernel + chains (G2). Output must equal pd.merge exactly."""

    def _check(self, left, right, **kw):
        plan = left.lazy().join(right.lazy(), **kw)
        tm.assert_frame_equal(
            plan.collect(use_physical_planner=True),
            plan.collect(use_physical_planner=False),
        )

    def test_two_key_on_dup_dup(self, rng):
        left = pd.DataFrame(
            {
                "a": rng.integers(0, 50, 4000),
                "b": rng.integers(0, 30, 4000),
                "v": rng.standard_normal(4000),
            }
        )
        right = pd.DataFrame(
            {
                "a": rng.integers(0, 50, 3000),
                "b": rng.integers(0, 30, 3000),
                "w": rng.standard_normal(3000),
            }
        )
        self._check(left, right, on=["a", "b"])

    def test_two_key_left_right_names_and_negatives(self, rng):
        left = pd.DataFrame(
            {
                "a": rng.integers(-25, 25, 4000),
                "b": rng.integers(0, 30, 4000),
                "v": rng.standard_normal(4000),
            }
        )
        right = pd.DataFrame(
            {
                "x": rng.integers(-25, 25, 3000),
                "y": rng.integers(0, 30, 3000),
                "w": rng.standard_normal(3000),
            }
        )
        self._check(left, right, left_on=["a", "b"], right_on=["x", "y"])

    def test_two_key_chain_middle_step(self, rng):
        left = pd.DataFrame(
            {
                "a": rng.integers(0, 50, 4000),
                "b": rng.integers(0, 30, 4000),
                "v": rng.standard_normal(4000),
            }
        )
        mid = pd.DataFrame(
            {
                "x": rng.integers(0, 50, 3000),
                "y": rng.integers(0, 30, 3000),
                "w": rng.standard_normal(3000),
            }
        )
        last = pd.DataFrame(
            {
                "a": rng.integers(0, 50, 2000),
                "b": rng.integers(0, 30, 2000),
                "z": np.ones(2000),
            }
        )
        plan = (
            left.lazy()
            .join(mid.lazy(), left_on=["a", "b"], right_on=["x", "y"])
            .join(last.lazy(), on=["a", "b"])
        )
        tm.assert_frame_equal(
            plan.collect(use_physical_planner=True),
            plan.collect(use_physical_planner=False),
        )

    def test_huge_range_falls_back(self, rng):
        # Packed span would exceed int63 -> falls back to pd.merge, still exact.
        left = pd.DataFrame(
            {
                "a": rng.integers(0, 2**40, 1000),
                "b": rng.integers(0, 2**40, 1000),
                "v": np.ones(1000),
            }
        )
        right = pd.DataFrame(
            {
                "a": rng.integers(0, 2**40, 1000),
                "b": rng.integers(0, 2**40, 1000),
                "w": np.ones(1000),
            }
        )
        self._check(left, right, on=["a", "b"])


class TestPayloadAwareGate:
    """Inner joins on one integer key take the kernel whatever their size
    and payload width (an earlier gate sent wide large joins to pd.merge).
    """

    def _run(self, left, right, **jkw):
        """Return (fast_path_used, phys, eager): whether the Cython indexer
        ran (it avoids pd.merge), seen by spying on the name the join
        operator calls."""
        from pandas.lazy.physical.join import hash_join as J

        calls = []
        orig = J.inner_join_indexers_i8

        def spy(*a, **k):
            calls.append(1)
            return orig(*a, **k)

        J.inner_join_indexers_i8 = spy
        try:
            phys = (left.lazy().join(right.lazy(), **jkw)).collect(
                use_physical_planner=True
            )
            eager = (left.lazy().join(right.lazy(), **jkw)).collect(
                use_physical_planner=False
            )
        finally:
            J.inner_join_indexers_i8 = orig
        return bool(calls), phys, eager

    def test_narrow_large_join_uses_kernel_and_matches(self, rng):
        # Both sides > 500k, only 3 gathered columns -> kernel now engaged
        # (the old min>500k bail would have sent this to pd.merge).
        n = 600_000
        left = pd.DataFrame({"k": np.arange(n), "v": rng.standard_normal(n)})
        right = pd.DataFrame({"k": np.arange(n), "w": rng.standard_normal(n)})
        used, phys, eager = self._run(left, right, on="k")
        assert used  # narrow + large -> kernel
        tm.assert_frame_equal(phys, eager)

    def test_wide_large_join_uses_kernel_and_matches(self, rng):
        # Both sides > 500k with wide (10) gathered columns, every probe a
        # hit: once sent to pd.merge, whose key factorization dominated
        # TPC-H q14 at SF-10; the kernel with parallel gathers is 2-3x
        # faster at every shape measured.
        n = 600_000
        left = pd.DataFrame(
            {"k": np.arange(n), **{f"v{i}": rng.standard_normal(n) for i in range(5)}}
        )
        right = pd.DataFrame(
            {"k": np.arange(n), **{f"w{i}": rng.standard_normal(n) for i in range(5)}}
        )
        used, phys, eager = self._run(left, right, on="k")
        tm.assert_frame_equal(phys, eager)
        assert used

    def test_wide_fan_out_join_matches(self, rng):
        n = 20_000
        left = pd.DataFrame(
            {
                "k": rng.integers(0, 500, n),
                **{f"v{i}": rng.standard_normal(n) for i in range(5)},
            }
        )
        right = pd.DataFrame(
            {
                "k": rng.integers(0, 500, n // 4),
                **{f"w{i}": rng.standard_normal(n // 4) for i in range(5)},
            }
        )
        used, phys, eager = self._run(left, right, on="k")
        tm.assert_frame_equal(phys, eager)
        assert used


class TestPartitionByBucket:
    """The radix-partition foundation for the partitioned parallel hash join
    (``lazy_dev/docs/JOIN_KERNEL_REBUILD_PROBE.md``)."""

    def test_partition_preserves_keys_and_groups(self):
        from pandas._libs.lazy_join import partition_by_bucket

        rng = np.random.default_rng(0)
        keys = rng.integers(0, 1000, 50_000).astype(np.int64)
        for n_buckets in (1, 2, 8, 64):
            sk, sr, bounds = partition_by_bucket(keys, n_buckets)
            # row mapping reconstructs the sorted keys exactly
            tm.assert_numpy_array_equal(keys[sr], sk)
            # it is a permutation of the input rows
            tm.assert_numpy_array_equal(
                np.sort(sr), np.arange(len(keys), dtype=np.int64)
            )
            # bounds delimit n_buckets contiguous groups covering all rows
            assert len(bounds) == n_buckets + 1
            assert bounds[0] == 0 and bounds[-1] == len(keys)
            assert np.all(np.diff(bounds) >= 0)
            # within each bucket, all keys hash to the same bucket id
            h = (sk.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(40)
            bid = (h & np.uint64(n_buckets - 1)).astype(np.int64)
            for b in range(n_buckets):
                seg = bid[bounds[b] : bounds[b + 1]]
                assert np.all(seg == b)

    def test_partition_empty(self):
        from pandas._libs.lazy_join import partition_by_bucket

        sk, sr, bounds = partition_by_bucket(np.empty(0, dtype=np.int64), 8)
        assert len(sk) == 0 and len(sr) == 0
        tm.assert_numpy_array_equal(bounds, np.zeros(9, dtype=np.int64))


class TestPartitionedJoinGather:
    """Fused partitioned parallel join + row-major gather
    (``partitioned_join_gather``; ``JOIN_KERNEL_REBUILD_PROBE.md``)."""

    def _oracle(self, lk, rk, rpay_cols):
        # pd.merge inner order with payload columns from the (unique) right side
        P = rpay_cols.shape[0]
        ldf = pd.DataFrame({"key": lk, "_lrow": np.arange(len(lk))})
        rdf = pd.DataFrame({"key": rk, **{f"p{j}": rpay_cols[j] for j in range(P)}})
        m = pd.merge(ldf, rdf, on="key", how="inner")
        return m

    @pytest.mark.parametrize("P", [0, 1, 3, 9])
    def test_ordered_matches_pd_merge(self, P):
        from pandas.lazy.backends.numpy.join import partitioned_join_gather

        rng = np.random.default_rng(P + 1)
        nL, nR = 4000, 900
        lk = rng.integers(0, nR, nL).astype(np.int64)
        rk = np.arange(nR, dtype=np.int64)  # unique build
        rpay_cols = rng.standard_normal((P, nR))
        rpay_rm = np.ascontiguousarray(rpay_cols.T) if P else np.empty((nR, 0))
        out, lrow = partitioned_join_gather(lk, rk, rpay_rm, preserve_order=True)
        m = self._oracle(lk, rk, rpay_cols)
        tm.assert_numpy_array_equal(lrow, m["_lrow"].to_numpy())
        for j in range(P):
            tm.assert_numpy_array_equal(out[:, j], m[f"p{j}"].to_numpy())

    def test_unordered_is_pd_merge_multiset(self):
        from pandas.lazy.backends.numpy.join import partitioned_join_gather

        rng = np.random.default_rng(0)
        nL, nR, P = 4000, 900, 3
        lk = rng.integers(0, nR, nL).astype(np.int64)
        rk = np.arange(nR, dtype=np.int64)
        rpay_cols = rng.standard_normal((P, nR))
        rpay_rm = np.ascontiguousarray(rpay_cols.T)
        out, lrow = partitioned_join_gather(lk, rk, rpay_rm, preserve_order=False)
        m = self._oracle(lk, rk, rpay_cols)
        assert sorted(lrow.tolist()) == sorted(m["_lrow"].to_numpy().tolist())
        # payload still tracks its left row (sort both by left row, compare)
        order = np.argsort(lrow, kind="stable")
        tm.assert_numpy_array_equal(lrow[order], np.sort(m["_lrow"].to_numpy()))

    def test_no_match_and_empty(self):
        from pandas.lazy.backends.numpy.join import partitioned_join_gather

        rk = np.arange(50, dtype=np.int64)
        payload = np.random.default_rng(0).standard_normal((2, 50))
        rpay_rm = np.ascontiguousarray(payload.T)
        # no overlap
        lk = np.arange(100, 200, dtype=np.int64)
        out, lrow = partitioned_join_gather(lk, rk, rpay_rm, preserve_order=True)
        assert len(lrow) == 0 and out.shape == (0, 2)
        # empty left
        out, lrow = partitioned_join_gather(
            np.empty(0, np.int64), rk, rpay_rm, preserve_order=True
        )
        assert len(lrow) == 0


class TestLeftJoinKernel:
    """Left join through the CSR / direct-address kernels matches pd.merge."""

    def _check(self, left, right, **kw):
        from pandas.lazy.physical.join import hash_join as join_mod

        calls = []
        orig = join_mod.PhysicalHashJoin._try_cython_left_join

        def spy(self, a, b):
            res = orig(self, a, b)
            calls.append(res is not None)
            return res

        join_mod.PhysicalHashJoin._try_cython_left_join = spy
        try:
            result = (
                left.lazy()
                .join(right.lazy(), how="left", **kw)
                .collect(use_physical_planner=True)
            )
        finally:
            join_mod.PhysicalHashJoin._try_cython_left_join = orig
        expected = left.merge(right, how="left", **kw)
        expected = room_for_missing(expected, expected.columns[len(left.columns) :])
        tm.assert_frame_equal(result, expected)
        return calls

    @pytest.mark.parametrize("dense_left", [True, False])
    def test_unmatched_rows_get_missing(self, rng, dense_left):
        n = 3000
        lk = np.arange(n) if dense_left else rng.permutation(n * 50)[:n]
        left = pd.DataFrame({"k": lk, "a": rng.random(n)})
        rk = rng.choice(lk, 8000)
        right = pd.DataFrame(
            {
                "rk": rk,
                "i": rng.integers(0, 100, 8000),
                "f": rng.random(8000),
                "t": pd.to_datetime("2020-01-01")
                + pd.to_timedelta(rng.integers(0, 99, 8000), unit="D"),
                "s": pd.array(rng.choice(["x", "y"], 8000), dtype="string[pyarrow]"),
            }
        )
        calls = self._check(left, right, left_on="k", right_on="rk")
        assert calls == [True]

    def test_every_row_matched(self, rng):
        left = pd.DataFrame({"k": np.arange(100)})
        right = pd.DataFrame({"k": np.repeat(np.arange(100), 3), "v": np.arange(300)})
        calls = self._check(left, right, on="k")
        assert calls == [True]

    def test_bool_payload_falls_back(self, rng):
        left = pd.DataFrame({"k": np.arange(50)})
        right = pd.DataFrame({"k": np.arange(0, 100, 3), "b": np.ones(34, dtype=bool)})
        calls = self._check(left, right, on="k")
        assert True not in calls


class TestSharedPayloadNames:
    """A payload name both sides have gets ``pd.merge``'s suffixes on the
    kernel path too (TPC-H q2 joins ``p_partkey`` to ``ps_partkey`` with a
    ``ps_partkey`` already on the left)."""

    @pytest.fixture
    def frames(self, rng):
        left = pd.DataFrame(
            {
                "a": rng.integers(0, 40, 300),
                "b": rng.integers(0, 40, 300),
                "v": rng.random(300),
            }
        )
        right = pd.DataFrame(
            {
                "b": rng.integers(0, 40, 200),
                "v": rng.random(200),
                "z": rng.integers(0, 5, 200),
            }
        )
        return left, right

    @pytest.mark.parametrize("how", ["inner", "left"])
    @pytest.mark.parametrize(
        "keys",
        [
            {"left_on": "a", "right_on": "b"},  # the right key's name is on the left
            {"on": "b"},
        ],
    )
    @pytest.mark.parametrize("suffix", [("_x", "_y"), ("_l", "_r")])
    def test_matches_merge_on_the_kernel(self, frames, how, keys, suffix, monkeypatch):
        left, right = frames
        expected = left.merge(right, how=how, suffixes=suffix, **keys)
        if how == "left":
            expected = room_for_missing(expected, expected.columns[len(left.columns) :])

        def no_merge(*args, **kwargs):
            raise AssertionError("pd.merge was called")

        query = left.lazy().join(right.lazy(), how=how, suffix=suffix, **keys)
        with monkeypatch.context() as m:
            m.setattr(pd, "merge", no_merge)
            result = query.collect(use_physical_planner=True)
            unoptimized = query.collect(use_physical_planner=True, optimize=False)
        tm.assert_frame_equal(result, expected)
        tm.assert_frame_equal(unoptimized, expected)
        tm.assert_frame_equal(query.collect(use_physical_planner=False), expected)

    @staticmethod
    def _as_merge(left, right, **kw):
        """The lazy join does what ``merge`` does, an error included (the
        lazy one may raise when the join is built)."""

        def lazy():
            suffix = kw.get("suffixes", ("_x", "_y"))
            rest = {k: v for k, v in kw.items() if k != "suffixes"}
            query = left.lazy().join(right.lazy(), suffix=suffix, **rest)
            return query.collect(use_physical_planner=True)

        try:
            expected = left.merge(right, **kw)
        except Exception as err:
            with pytest.raises(type(err)):
                lazy()
        else:
            tm.assert_frame_equal(lazy(), expected)

    @pytest.mark.parametrize("suffix", [("", "_y"), ("_x", "")])
    def test_other_suffixes_are_left_to_merge(self, frames, suffix):
        left, right = frames
        self._as_merge(left, right, left_on="a", right_on="z", suffixes=suffix)

    def test_suffixed_name_that_meets_a_column_is_left_to_merge(self, frames):
        left, right = frames
        self._as_merge(left.assign(v_y=1.0), right, left_on="a", right_on="z")


class TestDenseAndUniqueProbeKernels:
    """Fused direct-address build/probe and the single-pass unique probe
    must give exactly the general kernel's (left-row-major) output."""

    @staticmethod
    def _reference(left, right):
        import pandas as pd

        lp, rp = pd.core.reshape.merge.get_join_indexers(
            [left], [right], how="inner", sort=False
        )
        lp = np.arange(len(left)) if lp is None else lp
        rp = np.arange(len(right)) if rp is None else rp
        order = np.lexsort((rp, lp))
        return lp[order].astype(np.int64), rp[order].astype(np.int64)

    @pytest.mark.parametrize("n_left", [0, 1, 1_000, 700_000])
    def test_dense_join_matches_reference(self, n_left, monkeypatch):
        import pandas.lazy.backends.numpy.join as nj

        monkeypatch.setattr(nj, "PARALLEL_JOIN_MIN_ROWS", 1_000)
        rng = np.random.default_rng(5)
        right = rng.permutation(np.arange(100, 5_100, dtype=np.int64))[:3_000]
        left = rng.integers(0, 5_300, n_left).astype(np.int64)
        got = nj.dense_unique_join(left, right, None)
        exp = self._reference(left, right)
        tm.assert_numpy_array_equal(got[0], exp[0])
        tm.assert_numpy_array_equal(got[1], exp[1])

    def test_dense_build_rejects_duplicates(self):
        from pandas._libs.lazy_join import dense_build_i8

        assert dense_build_i8(np.array([3, 5, 3], dtype=np.int64), 3, 3) is None
        pos = dense_build_i8(np.array([5, 3], dtype=np.int64), 3, 3)
        tm.assert_numpy_array_equal(pos, np.array([1, -1, 0], dtype=np.int32))

    @pytest.mark.parametrize("dup", [False, True])
    def test_parallel_dense_build_matches_serial(self, dup, monkeypatch):
        # slot-range split: same array as the serial build, and a repeated
        # key is caught whichever thread's range it falls in
        from pandas._libs.lazy_join import dense_build_i8

        import pandas.lazy.backends.numpy.join as nj

        monkeypatch.setattr(nj, "PARALLEL_JOIN_MIN_ROWS", 100)
        keys = np.random.default_rng(7).permutation(np.arange(50, 20_050))[:9_000]
        keys = keys.astype(np.int64)
        if dup:
            keys[-1] = keys[4_000]
        got = np.empty(20_000, dtype=np.int32)
        ok = nj._dense_build(keys, 50, got)
        assert ok == (not dup)
        if not dup:
            tm.assert_numpy_array_equal(got, dense_build_i8(keys, 50, 20_000))

    @pytest.mark.parametrize("n_left", [1, 10_000, 700_000])
    def test_unique_probe_matches_reference(self, n_left, monkeypatch):
        import pandas.lazy.backends.numpy.join as nj

        monkeypatch.setattr(nj, "PARALLEL_JOIN_MIN_ROWS", 1_000)
        rng = np.random.default_rng(6)
        # sparse unique keys: too wide for the dense path, so the hash
        # table is built and the unique single-pass probe runs
        right = rng.choice(10**12, 5_000, replace=False).astype(np.int64)
        left = np.where(
            rng.random(n_left) < 0.5,
            right[rng.integers(0, len(right), n_left)],
            rng.integers(0, 10**12, n_left),
        ).astype(np.int64)
        got = nj.inner_join_indexers_i8(left, right)
        exp = self._reference(left, right)
        tm.assert_numpy_array_equal(got[0], exp[0])
        tm.assert_numpy_array_equal(got[1], exp[1])


class TestStringGroupKeysAsCodes:
    """A string group key that a join gathers for many rows travels as int
    codes (the base coded once) and is decoded in the aggregate's result."""

    @pytest.fixture
    def coded(self, monkeypatch):
        """Code at any size; records the arrays that were coded."""
        from pandas.lazy.physical import (
            fused,
            string_keys,
        )
        from pandas.lazy.physical.join import chain as join_chain

        monkeypatch.setattr(string_keys, "CODE_KEYS_MIN_ROWS", 0)
        seen = []
        orig = string_keys.string_codes

        def spy(arr):
            out = orig(arr)
            if out is not None:
                seen.append(len(arr))
            return out

        gathered = string_keys.gathered_string_codes

        def gather_spy(arr, idx):
            # (a column with kept one-byte codes is not coded again)
            before = len(seen)
            out = gathered(arr, idx)
            if out is not None and len(seen) == before:
                seen.append(len(arr))
            return out

        monkeypatch.setattr(string_keys, "string_codes", spy)
        monkeypatch.setattr(join_chain, "string_codes", spy)
        monkeypatch.setattr(fused, "gathered_string_codes", gather_spy)
        return seen

    @staticmethod
    def _frames(rng, dtype):
        n = 4000
        fact = pd.DataFrame(
            {
                "k": rng.integers(0, 60, n),
                "d": rng.integers(0, 12, n),
                "s": rng.integers(0, 50, n),
                "v": rng.standard_normal(n),
            }
        )
        names = np.array(["red", "green", None, "blue", "ünï", ""], dtype=object)
        dim = pd.DataFrame(
            {
                "k": np.arange(60),
                "name": pd.array(names[rng.integers(0, 6, 60)], dtype=dtype),
                "kind": pd.array(
                    np.array(["a", "b", "c"], dtype=object)[rng.integers(0, 3, 60)],
                    dtype=dtype,
                ),
                "size": rng.integers(0, 3, 60),
            }
        )
        other = pd.DataFrame({"d": np.arange(12), "w": rng.standard_normal(12)})
        bad = pd.DataFrame({"bad": rng.permutation(50)[:9]})
        return fact, dim, other, bad

    @staticmethod
    def _check(plan, keys):
        phys = plan.collect(use_physical_planner=True)
        eager = plan.collect(use_physical_planner=False)
        phys = phys.sort_values(keys).reset_index(drop=True)
        eager = eager.sort_values(keys).reset_index(drop=True)
        tm.assert_frame_equal(phys, eager)
        return phys

    @pytest.mark.parametrize("dtype", ["string[pyarrow]", "large_string[pyarrow]"])
    @pytest.mark.parametrize("reduce", [None, "anti", "left_null"])
    def test_join_feeding_group_by(self, rng, coded, dtype, reduce):
        fact, dim, _, bad = self._frames(rng, dtype)
        joined = fact.lazy().join(dim.lazy(), on="k")
        if reduce == "anti":
            joined = joined.join(bad.lazy(), left_on="s", right_on="bad", how="anti")
        elif reduce == "left_null":
            joined = joined.join(
                bad.lazy(), left_on="s", right_on="bad", how="left"
            ).filter(col("bad").is_null())
        plan = joined.group_by("name", "kind", "size").agg(
            col("s").n_unique().alias("n"), col("v").sum().alias("t")
        )
        out = self._check(plan, ["name", "kind", "size"])
        assert len(coded) == 2  # name and kind, coded on the 60-row side
        assert out["name"].notna().all()  # null keys are dropped
        assert str(out["name"].dtype) == str(dim["name"].dtype)

    @pytest.mark.parametrize("filtered", ["left", "right", "both"])
    @pytest.mark.parametrize("reduce", [None, "anti"])
    @pytest.mark.parametrize("pending", [False, True])
    def test_filtered_inputs_arrive_as_selections(
        self, rng, coded, monkeypatch, filtered, reduce, pending
    ):
        # a filter under the fused join-aggregate hands over its kept rows;
        # keys are joined at those rows and columns read from the base
        from pandas.lazy.physical import (
            fused,
        )
        from pandas.lazy.physical.join import (
            chain as join_chain,
            composite as join_composite,
        )

        monkeypatch.setattr(fused, "_CHAIN_SELECTION_MIN_ROWS", 0)
        monkeypatch.setattr(fused, "_CHAIN_PENDING_MIN_ROWS", 0 if pending else 10**9)
        selections = []
        orig = join_composite.selected_rows

        def spy(arrays):
            rows = orig(arrays)
            selections.append(rows is not None)
            return rows

        # the join operator and the fused join-aggregate each call it
        monkeypatch.setattr(join_chain, "selected_rows", spy)
        monkeypatch.setattr(join_composite, "selected_rows", spy)
        monkeypatch.setattr(fused, "selected_rows", spy)
        fact, dim, _, bad = self._frames(rng, "large_string[pyarrow]")
        left, right = fact.lazy(), dim.lazy()
        if filtered in ("left", "both"):
            left = left.filter((col("d") >= 2) & (col("d") < 9) & (col("v") > -1))
        if filtered in ("right", "both"):
            right = right.filter(col("size") != 1).select(
                col("k"), col("name"), col("kind"), col("size")
            )
        joined = left.join(right, on="k")
        if reduce == "anti":
            joined = joined.join(bad.lazy(), left_on="s", right_on="bad", how="anti")
        plan = joined.group_by("name", "kind", "size").agg(
            col("s").n_unique().alias("n"), col("v").sum().alias("t")
        )
        out = self._check(plan, ["name", "kind", "size"])
        assert len(out)
        assert any(selections)
        assert len(coded) == 2
        if filtered != "left":
            assert coded == [60, 60]  # coded on the unfiltered base

    def test_join_feeding_group_by_keeps_strings_an_aggregate_reads(self, rng, coded):
        fact, dim, _, _ = self._frames(rng, "string[pyarrow]")
        plan = (
            fact.lazy()
            .join(dim.lazy(), on="k")
            .group_by("name")
            .agg(col("name").count().alias("n"), col("v").sum().alias("t"))
        )
        self._check(plan, ["name"])
        assert coded == []

    @pytest.mark.parametrize("renamed", [False, True])
    def test_join_chain_feeding_group_by(self, rng, coded, renamed):
        fact, dim, other, _ = self._frames(rng, "large_string[pyarrow]")
        joined = fact.lazy().join(dim.lazy(), on="k").join(other.lazy(), on="d")
        key = "name"
        if renamed:
            joined = joined.with_columns(
                col("name").alias("label"), (col("v") * col("w")).alias("vw")
            )
            key = "label"
        plan = joined.group_by(key, "size").agg(col("v").sum().alias("t"))
        out = self._check(plan, [key, "size"])
        assert coded == [60]
        assert out[key].notna().all()

    def test_join_chain_keeps_strings_read_on_the_way(self, rng, coded):
        fact, dim, other, _ = self._frames(rng, "large_string[pyarrow]")
        joined = fact.lazy().join(dim.lazy(), on="k").join(other.lazy(), on="d")
        # the key also feeds a computed column
        plan = (
            joined.with_columns(col("name").str.upper().alias("upper"))
            .group_by("name", "upper")
            .agg(col("v").sum().alias("t"))
        )
        self._check(plan, ["name", "upper"])
        assert coded == []
        # ... or is read by a filter above a join (the planner may still
        # code it where the filter has already run: only the result counts)
        plan = (
            joined.filter(col("name").str.len() > col("d") - 8)
            .group_by("name")
            .agg(col("v").sum().alias("t"))
        )
        self._check(plan, ["name"])


@pytest.mark.parametrize("seed", range(24))
def test_shared_build_join_is_the_serial_build_join(seed, monkeypatch):
    """The join on the hash table built across threads returns the pairs of
    the join on the one-thread table, in the same order."""
    from pandas.lazy.backends.numpy import join as nj
    from pandas.lazy.engine.morsel import jointree as jt

    rng = np.random.default_rng(seed)
    monkeypatch.setattr(jt, "_PARALLEL_HASH_BUILD_MIN_KEYS", 0)
    if seed % 2:
        monkeypatch.setattr(jt, "_HASH_REGION_SLOTS", 16)
    n_left = int(rng.choice([1, 50, 5_000, 250_000]))
    n_right = int(rng.choice([1, 40, 3_000]))
    span = int(rng.choice([10**4, 10**9, 10**15]))
    if seed % 3:
        right = rng.integers(-span, span, n_right)
    else:
        right = rng.permutation(np.arange(n_right) * 10**7)
    left = rng.choice(right, n_left) if seed % 5 else rng.integers(-span, span, n_left)
    hit = None if seed % 4 else 0.5
    got = []
    for gate in (10**12, 0):
        monkeypatch.setattr(nj, "_SHARED_BUILD_MIN_KEYS", gate)
        info: dict = {}
        with pd.option_context("compute.lazy.threads", 4):
            got.append((nj.inner_join_indexers_i8(left, right, hit, info=info), info))
    (old, old_info), (new, new_info) = got
    assert old_info == new_info
    assert (old is None) == (new is None)
    if old is not None:
        tm.assert_numpy_array_equal(new[0], old[0])
        tm.assert_numpy_array_equal(new[1], old[1])
