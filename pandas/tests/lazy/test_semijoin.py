"""Semi-join reduction, count-before-join, and the kernels behind them."""

import threading

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    concat,
    scan,
)
from pandas.lazy.optimize import semijoin
from pandas.lazy.optimize.base import Optimizer
from pandas.lazy.optimize.eager_agg import EagerCountAggregation
from pandas.lazy.optimize.semijoin import (
    SemiJoinReduction,
    SemiJoinSides,
)
from pandas.lazy.plan import Join


def _nodes(plan):
    out, stack, seen = [], [plan], set()
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        out.append(node)
        stack.extend(node.children())
    return out


def _without(monkeypatch, cls, query):
    """``query`` collected with the optimizer pass ``cls`` turned off."""
    # (a frame keeps its optimized plan)
    query = type(query)(query._plan, query._schema)
    with monkeypatch.context() as m:
        m.setattr(cls, "optimize", lambda self, plan: plan)
        return query.collect(use_physical_planner=True)


def _check(monkeypatch, cls, query, expected, by):
    """Exactly the result without the pass, and eager's rows."""
    result = query.collect(use_physical_planner=True)
    tm.assert_frame_equal(result, _without(monkeypatch, cls, query))
    tm.assert_frame_equal(
        result.sort_values(by).reset_index(drop=True),
        expected.sort_values(by).reset_index(drop=True),
    )


def _semi_joins(lazy):
    plan = Optimizer().optimize(lazy._plan)
    return [n for n in _nodes(plan) if isinstance(n, Join) and n.how == "semi"]


@pytest.fixture
def tables():
    rng = np.random.default_rng(2)
    n_dim, n_fact = 20_000, 400_000
    dim = pd.DataFrame(
        {
            "d_key": np.arange(n_dim),
            "d_sel": rng.integers(0, 100, n_dim),
        }
    )
    fact = pd.DataFrame(
        {
            "f_key": rng.integers(0, n_dim, n_fact),
            "f_other": rng.integers(0, 50, n_fact),
            "f_val": rng.standard_normal(n_fact),
            "f_flag": rng.integers(0, 2, n_fact),
        }
    )
    return dim, fact


class TestSemiJoinReduction:
    def test_grouped_side_reduced_and_matches_eager(self, tables, monkeypatch):
        dim, fact = tables
        small = dim.lazy().filter(col("d_sel") < 3)
        sums = (
            fact.lazy()
            .filter(col("f_flag") == 1)
            .group_by("f_key", "f_other")
            .agg(col("f_val").sum().alias("s"))
        )
        query = small.join(sums, left_on="d_key", right_on="f_key")
        assert len(_semi_joins(query)) == 1

        d = dim[dim["d_sel"] < 3]
        f = fact[fact["f_flag"] == 1]
        g = f.groupby(["f_key", "f_other"], as_index=False).agg(s=("f_val", "sum"))
        expected = d.merge(g, left_on="d_key", right_on="f_key")
        _check(monkeypatch, SemiJoinReduction, query, expected, ["d_key", "f_other"])

    def test_distinct_side_reduced_and_matches_eager(self, tables, monkeypatch):
        dim, fact = tables
        small = dim.lazy().filter(col("d_sel") < 3)
        keys = fact.lazy().filter(col("f_flag") == 1).select(col("f_key")).distinct()
        query = small.join(keys, left_on="d_key", right_on="f_key")
        assert len(_semi_joins(query)) == 1

        d = dim[dim["d_sel"] < 3]
        k = fact.loc[fact["f_flag"] == 1, ["f_key"]].drop_duplicates()
        expected = d.merge(k, left_on="d_key", right_on="f_key")
        _check(monkeypatch, SemiJoinReduction, query, expected, ["d_key"])

    def test_build_table_reduced_through_join(self, tables, monkeypatch):
        # fact -> small dim on f_key, then a big table on (f_key, f_other):
        # the big table only needs the small dim's keys (TPC-H q9's partsupp)
        dim, fact = tables
        rng = np.random.default_rng(3)
        big = pd.DataFrame(
            {
                "b_key": np.repeat(np.arange(len(dim)), 50),
                "b_other": np.tile(np.arange(50), len(dim)),
                "b_val": rng.standard_normal(50 * len(dim)),
            }
        )
        small = dim.lazy().filter(col("d_sel") < 3)
        query = (
            fact.lazy()
            .join(small, left_on="f_key", right_on="d_key")
            .join(
                big.lazy(),
                left_on=["f_key", "f_other"],
                right_on=["b_key", "b_other"],
            )
        )
        semis = _semi_joins(query)
        assert len(semis) == 1
        assert "b_key" in semis[0].left.resolve_schema().names

        expected = fact.merge(dim[dim["d_sel"] < 3], left_on="f_key", right_on="d_key")
        expected = expected.merge(
            big, left_on=["f_key", "f_other"], right_on=["b_key", "b_other"]
        )
        _check(
            monkeypatch,
            SemiJoinReduction,
            query,
            expected,
            ["f_key", "f_other", "f_val", "b_val"],
        )

    def test_single_key_build_table_not_reduced(self, tables):
        dim, fact = tables
        big = pd.DataFrame({"b_key": np.repeat(np.arange(len(dim)), 8)})
        query = (
            fact.lazy()
            .join(
                dim.lazy().filter(col("d_sel") < 3), left_on="f_key", right_on="d_key"
            )
            .join(big.lazy(), left_on="f_key", right_on="b_key")
        )
        assert _semi_joins(query) == []

    def test_unselective_side_not_used(self, tables):
        dim, fact = tables
        most = dim.lazy().filter(col("d_sel") < 90)
        sums = fact.lazy().group_by("f_key").agg(col("f_val").sum().alias("s"))
        query = most.join(sums, left_on="d_key", right_on="f_key")
        assert _semi_joins(query) == []

    def test_unfiltered_side_not_used(self, tables):
        dim, fact = tables
        sums = fact.lazy().group_by("f_key").agg(col("f_val").sum().alias("s"))
        query = dim.lazy().join(sums, left_on="d_key", right_on="f_key")
        assert _semi_joins(query) == []

    def test_float_keys_not_reduced(self, tables):
        dim, fact = tables
        dim = dim.assign(d_key=dim["d_key"].astype(float))
        fact = fact.assign(f_key=fact["f_key"].astype(float))
        small = dim.lazy().filter(col("d_sel") < 3)
        sums = fact.lazy().group_by("f_key").agg(col("f_val").sum().alias("s"))
        query = small.join(sums, left_on="d_key", right_on="f_key")
        assert _semi_joins(query) == []


class TestReductionThroughJoinChain:
    """A grouped chain of inner joins is filtered at the table its key
    comes from (TPC-H q2: the cheapest supplier per part, for a few parts)."""

    @pytest.fixture
    def frames(self, tables):
        dim, fact = tables
        rng = np.random.default_rng(5)
        other = pd.DataFrame(
            {"o_key": np.arange(50), "o_region": rng.integers(0, 4, 50)}
        )
        region = pd.DataFrame({"r_key": np.arange(4), "r_name": list("abcd")})
        return dim, fact, other, region

    @staticmethod
    def _query(frames, shared=True):
        dim, fact, other, region = frames
        small = dim.lazy().filter(col("d_sel") < 3)
        chain = (
            fact.lazy()
            .join(other.lazy(), left_on="f_other", right_on="o_key")
            .join(
                region.lazy().filter(col("r_name") == "b"),
                left_on="o_region",
                right_on="r_key",
            )
        )
        lowest = chain.group_by("f_key").agg(col("f_val").min().alias("low"))
        left = small.join(chain, left_on="d_key", right_on="f_key") if shared else small
        return left.join(lowest, left_on="d_key", right_on="f_key")

    @staticmethod
    def _expected(frames, shared=True):
        dim, fact, other, region = frames
        chain = fact.merge(other, left_on="f_other", right_on="o_key").merge(
            region[region["r_name"] == "b"], left_on="o_region", right_on="r_key"
        )
        lowest = chain.groupby("f_key", as_index=False).agg(low=("f_val", "min"))
        left = dim[dim["d_sel"] < 3]
        if shared:
            left = left.merge(chain, left_on="d_key", right_on="f_key")
        return left.merge(lowest, left_on="d_key", right_on="f_key")

    @pytest.mark.parametrize("shared", [True, False])
    def test_table_under_the_chain_is_filtered(self, frames, shared, monkeypatch):
        query = self._query(frames, shared)
        semis = _semi_joins(query)
        assert len(semis) == 1
        # on the fact table itself, under both of the chain's joins
        assert set(semis[0].left.resolve_schema().names) <= set(frames[1].columns)
        by = ["d_key", "f_val"] if shared else ["d_key"]
        _check(
            monkeypatch, SemiJoinReduction, query, self._expected(frames, shared), by
        )

    def test_chain_joined_to_the_same_keys_still_runs_once(self, frames):
        # the join of the small side with the chain reads the filtered chain
        # too: one chain, two parents
        plan = Optimizer().optimize(self._query(frames)._plan)
        chains = [
            n
            for n in _nodes(plan)
            if isinstance(n, Join)
            and n.how == "inner"
            and "o_region" in (n.left_on or ())
        ]
        assert len(chains) == 1

    def test_off_switch_filters_above_the_chain_or_not_at_all(
        self, frames, monkeypatch
    ):
        from pandas.lazy.optimize import semijoin

        monkeypatch.setattr(semijoin, "_THROUGH_JOINS", False)
        monkeypatch.setattr(semijoin, "_is_grouped", lambda plan: False)
        query = self._query(frames)
        for semi in _semi_joins(query):
            assert "o_region" in semi.left.resolve_schema().names
        result = query.collect(use_physical_planner=True)
        by = ["d_key", "f_val"]
        tm.assert_frame_equal(
            result.sort_values(by).reset_index(drop=True),
            self._expected(frames).sort_values(by).reset_index(drop=True),
        )

    def test_key_from_a_small_table_is_left_alone(self, frames):
        # grouped by the small side of the chain: nothing large to filter
        dim, fact, other, _ = frames
        small = dim.lazy().filter(col("d_sel") < 3)
        chain = other.lazy().join(
            fact.lazy().select("f_other", "f_val"), left_on="o_key", right_on="f_other"
        )
        counts = chain.group_by("o_key").agg(col("f_val").count().alias("n"))
        query = small.join(counts, left_on="d_key", right_on="o_key")
        assert _semi_joins(query) == []
        expected = dim[dim["d_sel"] < 3].merge(
            other.merge(fact[["f_other", "f_val"]], left_on="o_key", right_on="f_other")
            .groupby("o_key", as_index=False)
            .agg(n=("f_val", "count")),
            left_on="d_key",
            right_on="o_key",
        )
        result = query.collect(use_physical_planner=True)
        tm.assert_frame_equal(
            result.sort_values("d_key").reset_index(drop=True),
            expected.sort_values("d_key").reset_index(drop=True),
        )


class TestDenseMembership:
    @pytest.mark.parametrize("semi", [True, False])
    def test_matches_isin(self, semi):
        from pandas.lazy.physical.join.pairs import _dense_membership_keep

        rng = np.random.default_rng(0)
        left = rng.integers(0, 5_000, 50_000)
        right = np.concatenate([rng.integers(-50, 6_000, 700), [10**9]])
        keep = _dense_membership_keep(left, right, semi)
        member = np.isin(left, right)
        tm.assert_numpy_array_equal(
            keep, np.flatnonzero(member if semi else ~member).astype(keep.dtype)
        )

    def test_negative_and_wide_probe(self):
        from pandas.lazy.physical.join.pairs import _dense_membership_keep

        right = np.arange(10)
        tm.assert_numpy_array_equal(
            _dense_membership_keep(np.array([-1, 2]), right, True),
            np.array([1], dtype=np.intp),
        )
        tm.assert_numpy_array_equal(
            _dense_membership_keep(np.array([1, 10**12]), right, False),
            np.array([1], dtype=np.intp),
        )

    def test_declines_wide_ranges_and_floats(self):
        from pandas.lazy.physical.join.pairs import _dense_membership_keep

        right = np.array([0, 5, 10**12])
        assert _dense_membership_keep(np.array([1, 10**12]), right, True) is None
        assert _dense_membership_keep(np.array([1.0, 2.0]), np.arange(10), True) is None

    def test_large_probe_runs_by_row_slices(self):
        from pandas.lazy.physical.join.pairs import _dense_membership_keep

        rng = np.random.default_rng(3)
        left = rng.integers(-1_000, 3_000_000, 2_500_000)
        right = rng.integers(0, 3_000_000, 40_000)
        for semi in (True, False):
            member = np.isin(left, right)
            tm.assert_numpy_array_equal(
                _dense_membership_keep(left, right, semi),
                np.flatnonzero(member if semi else ~member),
            )

    def test_empty_sides(self):
        from pandas.lazy.physical.join.pairs import _dense_membership_keep

        left = np.array([1, 2, 3])
        empty = np.array([], dtype=np.int64)
        assert len(_dense_membership_keep(left, empty, True)) == 0
        tm.assert_numpy_array_equal(
            _dense_membership_keep(left, empty, False), np.arange(3, dtype=np.intp)
        )
        assert len(_dense_membership_keep(empty, left, True)) == 0

    @pytest.mark.parametrize("semi", [True, False])
    @pytest.mark.parametrize("bits", [True, False])
    @pytest.mark.parametrize(
        "n_left, n_right",
        [
            *[(0, 0), (0, 5), (5, 0), (3, 1), (2, 900), (20_000, 300)],
            *[(300, 20_000), (300_000, 50_000), (120_000, 110_000)],
        ],
    )
    def test_wide_ranges_by_a_hash_table(
        self, semi, n_left, n_right, bits, monkeypatch
    ):
        from pandas.lazy.physical.join import members

        monkeypatch.setattr(members, "_BITS_MIN_ROWS", 0 if bits else 10**9)
        rng = np.random.default_rng(0)
        info = np.iinfo(np.int64)
        for n_other in (0, 20 * n_right):
            keys = rng.integers(info.min, info.max, 2 * n_right + 1)
            keys = np.concatenate([[info.min, -1, 0, info.max], keys])
            right = rng.choice(keys, n_right)
            others = rng.integers(info.min, info.max, n_other)
            left = rng.choice(np.concatenate([keys, others]), n_left)
            keep = members.rows_among(left, right, semi)
            expected = np.flatnonzero(np.isin(left, right) == semi)
            tm.assert_numpy_array_equal(keep, expected, check_dtype=False)

    @pytest.mark.parametrize("matched, n", [(0.9, 5000), (0.1, 500)])
    def test_rows_without_a_match_may_stay(self, matched, n, monkeypatch):
        from pandas.lazy.physical.join import members

        monkeypatch.setattr(members, "_BITS_MIN_ROWS", 1)
        rng = np.random.default_rng(0)
        left = np.where(rng.random(5000) < matched, 7, rng.integers(9, 10**9, 5000))
        right = np.arange(8)
        kept = members.rows_among(left, right, True, may_keep_more=True)
        assert len(kept) == (5000 if n == 5000 else (left == 7).sum())
        others = [left, left % 3]
        kept = members.rows_among_several(others, [right, right % 3], True, True)
        assert len(kept) == (5000 if n == 5000 else (left == 7).sum())


class TestEagerCount:
    def _frames(self, dup_left):
        rng = np.random.default_rng(4)
        n_left, n_right = 3_000, 150_000
        keys = np.arange(n_left)
        if dup_left:
            keys = np.concatenate([keys, keys[:500]])
            rng.shuffle(keys)
        left = pd.DataFrame({"k": keys, "lv": rng.standard_normal(len(keys))})
        val = rng.standard_normal(n_right)
        val[rng.random(n_right) < 0.1] = np.nan
        right = pd.DataFrame(
            {
                "rk": rng.integers(0, int(n_left * 1.2), n_right),
                "rv": val,
                "rw": rng.integers(0, 9, n_right),
            }
        )
        return left, right

    @pytest.mark.parametrize("dup_left", [False, True])
    @pytest.mark.parametrize("how", ["left", "inner"])
    def test_matches_eager(self, how, dup_left, monkeypatch):
        left, right = self._frames(dup_left)
        query = (
            left.lazy()
            .join(right.lazy(), left_on="k", right_on="rk", how=how)
            .group_by("k")
            .agg(col("rv").count().alias("n"), col("rw").count().alias("m"))
        )
        plan = Optimizer().optimize(query._plan)
        # the count happens before the join: no aggregate reads a join
        from pandas.lazy.plan import Aggregate

        aggs = [n for n in _nodes(plan) if isinstance(n, Aggregate)]
        assert aggs and not any(isinstance(a.input, Join) for a in aggs)

        merged = left.merge(right, left_on="k", right_on="rk", how=how)
        expected = merged.groupby("k", as_index=False).agg(
            n=("rv", "count"), m=("rw", "count")
        )
        _check(monkeypatch, EagerCountAggregation, query, expected, ["k"])

    def test_other_aggregates_not_rewritten(self):
        left, right = self._frames(False)
        query = (
            left.lazy()
            .join(right.lazy(), left_on="k", right_on="rk", how="left")
            .group_by("k")
            .agg(col("rv").sum().alias("s"))
        )
        plan = Optimizer().optimize(query._plan)
        from pandas.lazy.plan import Aggregate

        aggs = [n for n in _nodes(plan) if isinstance(n, Aggregate)]
        assert any(isinstance(a.input, Join) for a in aggs)


class TestLiteralChainContains:
    @pytest.mark.parametrize("large", [True, False])
    @pytest.mark.parametrize(
        "pattern",
        ["special.*requests", "fox", "a.*b.*c", "ü.*ß", "x.*x"],
    )
    def test_matches_regex(self, pattern, large):
        from pandas.lazy.backends.arrow.string import arrow_str_contains

        values = [
            "special requests",
            "requests special",
            "x\nspecial a\nrequests",
            "special\nrequests then special requests",
            None,
            "",
            "the quick brown fox",
            "abc",
            "cab",
            "aXbYc",
            "grüße ß",
            "über ß",
            "xx",
            "x",
        ] * 30_000
        arr = pa.array(values, type=pa.large_string() if large else pa.string())
        for data in (arr, pa.chunked_array([arr.slice(0, 7), arr.slice(7)])):
            result = arrow_str_contains(data, pattern, two_valued=False)
            expected = pc.match_substring_regex(data, pattern)
            assert (
                pa.chunked_array([result])
                .combine_chunks()
                .equals(pa.chunked_array([expected]).combine_chunks())
            )

    def test_metacharacters_use_regex(self):
        from pandas.lazy.backends.arrow.string import _literal_chain

        assert _literal_chain("special.*requests") == [b"special", b"requests"]
        assert _literal_chain("fox") == [b"fox"]
        assert _literal_chain("(?s)a.*b") == [b"a", b"b"]
        for pattern in ["a.b", "a+", "^a", "a|b", "(a)", "a.*", ".*a", "a\\d"]:
            assert _literal_chain(pattern) is None


def test_first_appearance_codes_match_factorize():
    from pandas._libs.lazy_groupby import first_appearance_codes

    rng = np.random.default_rng(5)
    raw = rng.integers(-1, 1_000, 20_000)
    codes, n = first_appearance_codes(raw, 1_000)
    expected, uniques = pd.factorize(np.where(raw < 0, np.nan, raw))
    tm.assert_numpy_array_equal(codes, expected.astype(np.int64))
    assert n == len(uniques)
    small = rng.integers(0, 7, 1_000).astype(np.uint8)
    codes, n = first_appearance_codes(small, 7)
    expected, uniques = pd.factorize(small)
    tm.assert_numpy_array_equal(codes, expected.astype(np.int64))


def test_nested_shared_subplans_do_not_deadlock():
    from pandas.lazy.physical.base import ExecutionContext
    from pandas.lazy.physical.reshape import PhysicalCachedSubplan

    df = pd.DataFrame({"a": np.arange(10)})
    inner_plan = Optimizer().optimize(df.lazy()._plan)
    from pandas.lazy.planning.planner import PhysicalPlanner

    inner = PhysicalPlanner().plan(inner_plan)
    schema = inner.output_schema
    nested = PhysicalCachedSubplan(inner=inner, key=1, schema=schema)
    outer = PhysicalCachedSubplan(inner=nested, key=2, schema=schema)
    out = {}
    worker = threading.Thread(
        target=lambda: out.setdefault("r", outer.execute(ExecutionContext()))
    )
    worker.start()
    worker.join(timeout=30)
    assert not worker.is_alive()
    tm.assert_numpy_array_equal(np.asarray(out["r"]["a"]), np.arange(10))


class TestConjunctiveFilter:
    def _frame(self):
        rng = np.random.default_rng(6)
        n = 300_000
        return pd.DataFrame(
            {
                "a": rng.integers(0, 1_000, n),
                "b": rng.integers(0, 1_000, n),
                "s": pd.array(
                    rng.choice(["MAIL", "SHIP", "AIR", None], n), dtype="str"
                ),
                "t": pd.array(rng.choice(["x", "y"], n), dtype="str"),
            }
        )

    @pytest.mark.parametrize("cut", [5, 500])
    def test_matches_eager(self, cut):
        from pandas.lazy.physical import fused

        df = self._frame()
        pred = (
            col("s").isin(["MAIL", "SHIP"])
            & (col("a") < cut)
            & (col("a") < col("b"))
            & (col("t") == "x")
        )
        calls = []
        orig = fused._conjunctive_mask

        def spy(*args, **kwargs):
            out = orig(*args, **kwargs)
            calls.append(out is not None)
            return out

        with pytest.MonkeyPatch.context() as m:
            m.setattr(fused, "_conjunctive_mask", spy)
            result = df.lazy().filter(pred).collect(use_physical_planner=True)
        assert any(calls)
        expected = df[
            df["s"].isin(["MAIL", "SHIP"])
            & (df["a"] < cut)
            & (df["a"] < df["b"])
            & (df["t"] == "x")
        ]
        tm.assert_frame_equal(result, expected.reset_index(drop=True))


class TestChainPrefilter:
    def test_filter_over_chain_matches_eager(self):
        rng = np.random.default_rng(7)
        n = 200_000
        fact = pd.DataFrame(
            {
                "k1": rng.integers(0, 5_000, n),
                "k2": rng.integers(0, 2_000, n),
                "v": rng.standard_normal(n),
            }
        )
        d1 = pd.DataFrame({"d1": np.arange(5_000), "g1": rng.integers(0, 25, 5_000)})
        d2 = pd.DataFrame({"d2": np.arange(2_000), "g2": rng.integers(0, 25, 2_000)})
        query = (
            fact.lazy()
            .join(d1.lazy(), left_on="k1", right_on="d1")
            .join(d2.lazy(), left_on="k2", right_on="d2")
            .filter(col("g1") == col("g2"))
        )
        from pandas.lazy.physical.join.chain import PhysicalJoinChain
        from pandas.lazy.planning.planner import PhysicalPlanner

        physical = PhysicalPlanner().plan(query._get_optimized_plan())
        chains = [
            node for node in _nodes(physical) if isinstance(node, PhysicalJoinChain)
        ]
        assert any(c.prefilter is not None for c in chains)

        result = query.collect(use_physical_planner=True)
        expected = fact.merge(d1, left_on="k1", right_on="d1").merge(
            d2, left_on="k2", right_on="d2"
        )
        expected = expected[expected["g1"] == expected["g2"]].reset_index(drop=True)
        tm.assert_frame_equal(result, expected)


def test_order_free_chain_builds_on_unique_left_keys():
    # customer -> orders shape: unique dense left keys, duplicated right keys,
    # feeding a group-by (order-free chain)
    rng = np.random.default_rng(8)
    cust = pd.DataFrame({"c": np.arange(20_000), "seg": rng.integers(0, 5, 20_000)})
    orders = pd.DataFrame(
        {
            "o": np.arange(200_000),
            "oc": rng.integers(0, 20_000, 200_000),
            "v": rng.standard_normal(200_000),
        }
    )
    items = pd.DataFrame(
        {"io": rng.integers(0, 200_000, 400_000), "w": rng.standard_normal(400_000)}
    )
    query = (
        cust.lazy()
        .join(orders.lazy(), left_on="c", right_on="oc")
        .join(items.lazy(), left_on="o", right_on="io")
        .group_by("seg")
        .agg(col("w").sum().alias("w"), col("v").count().alias("n"))
        .sort("seg")
    )
    result = query.collect(use_physical_planner=True)
    m = cust.merge(orders, left_on="c", right_on="oc").merge(
        items, left_on="o", right_on="io"
    )
    expected = (
        m.groupby("seg", as_index=False)
        .agg(w=("w", "sum"), n=("v", "count"))
        .sort_values("seg")
        .reset_index(drop=True)
    )
    tm.assert_frame_equal(result.reset_index(drop=True), expected, check_exact=False)


class TestAntiJoinRewrite:
    """left join + "right key is null" under a consumer of left columns."""

    @pytest.fixture
    def frames(self):
        rng = np.random.default_rng(21)
        left = pd.DataFrame(
            {
                "k": rng.integers(0, 60, 500),
                "g": rng.integers(0, 4, 500),
                "v": rng.standard_normal(500),
            }
        )
        right = pd.DataFrame({"rk": rng.integers(0, 60, 45), "w": 1.0})
        return left, right

    @staticmethod
    def _join_hows(plan):
        from pandas.lazy.plan import Join

        out = []

        def walk(node):
            if isinstance(node, Join):
                out.append(node.how)
            for name in ("input", "left", "right"):
                child = getattr(node, name, None)
                if child is not None:
                    walk(child)

        walk(plan._get_optimized_plan())
        return out

    def _check(self, plan, hows):
        assert self._join_hows(plan) == hows
        phys = plan.collect(use_physical_planner=True)
        eager = plan.collect(use_physical_planner=False)
        tm.assert_frame_equal(phys, eager)
        return phys

    def test_under_group_by_and_projection(self, frames):
        left, right = frames
        base = (
            left.lazy()
            .join(right.lazy(), left_on="k", right_on="rk", how="left")
            .filter(col("rk").is_null())
        )
        out = self._check(
            base.group_by("g").agg(
                col("v").sum().alias("s"), col("k").count().alias("n")
            ),
            ["anti"],
        )
        kept = left[~left["k"].isin(right["rk"])]
        expected = kept.groupby("g", sort=False)["v"].sum()
        tm.assert_almost_equal(
            np.sort(out["s"].to_numpy()), np.sort(expected.to_numpy())
        )
        out = self._check(base.select(col("k"), (col("v") * 2).alias("v2")), ["anti"])
        tm.assert_numpy_array_equal(out["k"].to_numpy(), kept["k"].to_numpy())

    def test_kept_as_written_when_not_exact(self, frames):
        left, right = frames
        joined = left.lazy().join(right.lazy(), left_on="k", right_on="rk", how="left")
        # the consumer reads a right-side column
        self._check(
            joined.filter(col("rk").is_null()).select(col("k"), col("w")), ["left"]
        )
        # the null test is on a right payload column, not the key
        self._check(joined.filter(col("w").is_null()).select(col("k")), ["left"])
        # an inner join's key is never null
        inner = left.lazy().join(right.lazy(), left_on="k", right_on="rk")
        self._check(inner.filter(col("rk").is_null()).select(col("k")), ["inner"])
        # a float right key can itself be missing
        fright = right.assign(rk=right["rk"].astype("float64"))
        fright.loc[3, "rk"] = np.nan
        fleft = left.assign(k=left["k"].astype("float64"))
        plan = (
            fleft.lazy()
            .join(fright.lazy(), left_on="k", right_on="rk", how="left")
            .filter(col("rk").is_null())
            .select(col("k"))
        )
        self._check(plan, ["left"])
        # a right column sharing a left name is pruned before the rewrite
        # when nothing reads it, so there is no suffix to get wrong
        shared = right.rename(columns={"w": "v"})
        plan = (
            left.lazy()
            .join(shared.lazy(), left_on="k", right_on="rk", how="left")
            .filter(col("rk").is_null())
            .select(col("k"))
        )
        self._check(plan, ["anti"])


@pytest.mark.parametrize("distinct", [False, True])
@pytest.mark.parametrize("how", ["inner", "semi"])
def test_reduced_by_the_right_table_of_a_semi_join(monkeypatch, how, distinct):
    # TPC-H q20 as SQL has it: the parts are the right table of a semi join
    rng = np.random.default_rng(0)
    parts = pd.DataFrame({"p": np.arange(20_000), "size": np.arange(20_000) % 100})
    stock = pd.DataFrame({"sp": np.repeat(np.arange(20_000), 2)})
    sales = pd.DataFrame({"lp": rng.integers(0, 20_000, 400_000)})
    sales["q"] = rng.integers(0, 50, len(sales))
    chosen = parts[parts["size"] == 3]
    keys = parts.lazy().filter(col("size") == 3).select("p")
    query = (
        stock.lazy()
        .join(
            keys.distinct() if distinct else keys,
            left_on="sp",
            right_on="p",
            how=how,
        )
        .join(
            sales.lazy().group_by("lp").agg(col("q").sum().alias("sold")),
            left_on="sp",
            right_on="lp",
        )
        .select("sp", "sold")
    )
    assert len(_semi_joins(query)) == (2 if how == "semi" else 1)
    expected = stock[stock["sp"].isin(chosen["p"])].merge(
        sales.groupby("lp", as_index=False)["q"].sum(), left_on="sp", right_on="lp"
    )
    expected = expected[["sp", "q"]].rename(columns={"q": "sold"})
    _check(monkeypatch, SemiJoinReduction, query, expected, ["sp"])


@pytest.mark.parametrize("how", ["left", "semi", "anti"])
def test_reduced_below_other_joins(monkeypatch, how):
    # the grouped rows come from a join that keeps every left row or fewer
    rng = np.random.default_rng(1)
    parts = pd.DataFrame({"p": np.arange(20_000), "size": np.arange(20_000) % 100})
    sales = pd.DataFrame({"lp": rng.integers(0, 20_000, 400_000)})
    sales["shop"] = rng.integers(0, 40, len(sales))
    shops = pd.DataFrame({"s": np.arange(0, 40, 2)})
    query = (
        parts.lazy()
        .filter(col("size") == 3)
        .join(
            sales.lazy()
            .join(shops.lazy(), left_on="shop", right_on="s", how=how)
            .group_by("lp")
            .agg(col("shop").sum().alias("n")),
            left_on="p",
            right_on="lp",
        )
        .select("p", "n")
    )
    assert _semi_joins(query)
    if how == "semi":
        sales = sales[sales["shop"] % 2 == 0]
    elif how == "anti":
        sales = sales[sales["shop"] % 2 == 1]
    expected = parts[parts["size"] == 3].merge(
        sales.groupby("lp", as_index=False)["shop"].sum(), left_on="p", right_on="lp"
    )
    expected = expected[["p", "shop"]].rename(columns={"shop": "n"})
    _check(monkeypatch, SemiJoinReduction, query, expected, ["p"])


@pytest.mark.parametrize("how", ["inner", "semi"])
@pytest.mark.parametrize("sorted_file, sizes", [(False, 14), (True, 14), (True, 2)])
def test_reduced_scan_of_a_parquet_file(tmp_path, monkeypatch, how, sorted_file, sizes):
    # where the row groups hold ranges of the key grouping is cheap: only for few keys
    rng = np.random.default_rng(0)
    parts = pd.DataFrame({"p": np.arange(20_000), "size": np.arange(20_000) % 100})
    sales = pd.DataFrame(
        {"lp": rng.integers(0, 20_000, 200_000), "day": rng.integers(0, 9, 200_000)}
    )
    if sorted_file:
        sales = sales.sort_values("lp", ignore_index=True)
    stock = pd.DataFrame({"sp": np.repeat(np.arange(20_000), 2)})
    scans = []
    for name, frame in (("parts", parts), ("sales", sales), ("stock", stock)):
        path = str(tmp_path / f"{name}.parquet")
        frame.to_parquet(path, row_group_size=50_000)
        scans.append(scan(path))
    keys = scans[0].filter(col("size") < sizes).select("p")
    sold = (
        scans[1]
        .filter(col("day") > 3)
        .group_by("lp")
        .agg(col("day").sum().alias("day"))
    )
    query = (
        scans[2]
        .join(keys, left_on="sp", right_on="p", how=how)
        .join(sold, left_on="sp", right_on="lp")
        .select("sp", "day")
    )
    assert len(_semi_joins(query)) == (how == "semi") + (sizes == 2 or not sorted_file)
    expected = stock[stock["sp"] % 100 < sizes].merge(
        sales[sales["day"] > 3].groupby("lp", as_index=False)["day"].sum(),
        left_on="sp",
        right_on="lp",
    )[["sp", "day"]]
    _check(monkeypatch, SemiJoinReduction, query, expected, ["sp"])


def test_row_groups_in_ranges(tmp_path):
    values = np.random.default_rng(0).permutation(1000)
    frame = pd.DataFrame(
        {
            "sorted": np.arange(1000),
            "pieces": np.concatenate(
                [values[values // 250 == i] for i in (2, 0, 3, 1)]
            ),
            "mixed": values,
            "text": "a",
        }
    )
    path = str(tmp_path / "a.parquet")
    for size, expected in ((250, ["sorted", "pieces"]), (1000, [])):
        frame.to_parquet(path, row_group_size=size)
        source = scan(path)._plan
        found = [n for n in frame if source.column_statistics(n).in_ranges]
        assert found == expected


@pytest.mark.parametrize("how", ["inner", "semi"])
@pytest.mark.parametrize(
    "seen",
    [
        lambda sums: sums.filter(col("s") > col("s").mean()),
        lambda sums: sums.with_columns((col("s") / col("s").sum()).alias("p")),
        lambda sums: sums.with_columns(col("s").rank().alias("p")),
        lambda sums: sums.with_columns(col("s").cum_sum().alias("p")),
        lambda sums: sums.filter(col("s").rank() < 100),
        lambda sums: sums.limit(100),
    ],
    ids=["filter", "share", "rank", "running", "filter by rank", "limit"],
)
def test_functions_of_all_groups_see_all_groups(monkeypatch, how, seen):
    # joined with few keys, but the total is that of every group
    monkeypatch.setattr(semijoin, "_MIN_ROWS", 100)
    rng = np.random.default_rng(0)
    rows = pd.DataFrame(
        {"k": rng.integers(0, 500, 5000), "v": rng.integers(0, 9, 5000)}
    )
    keys = pd.DataFrame({"k": np.arange(500), "c": np.arange(500) % 50})
    sums = rows.lazy().group_by("k").agg(col("v").sum().alias("s"))
    query = keys.lazy().filter(col("c") == 3).join(seen(sums), on="k", how=how)
    expected = query.collect(optimize=False, use_physical_planner=False)
    tm.assert_frame_equal(query.collect(), expected)


def _chain_and_large_table():
    rng = np.random.default_rng(0)
    n = 300_000
    sales = pd.DataFrame(
        {
            "order": rng.integers(0, 60_000, n),
            "shop": rng.integers(0, 1000, n),
            "day": rng.integers(0, 1000, n),
        }
    )
    shops = pd.DataFrame({"s": np.arange(1000), "town": np.arange(1000) % 50})
    days = pd.DataFrame({"d": np.arange(1000), "month": np.arange(1000) // 30})
    sent = pd.DataFrame(
        {"o": rng.integers(0, 60_000, n), "w": rng.integers(0, 5, n), "c": 1}
    )
    chain = (
        sales.lazy()
        .join(shops.lazy().filter(col("town") == 3), left_on="shop", right_on="s")
        .join(days.lazy().filter(col("month") == 5), left_on="day", right_on="d")
    )
    return chain, sent.lazy()


@pytest.mark.parametrize("how", ["semi", "anti"])
@pytest.mark.parametrize(
    "right",
    [
        lambda t: t.group_by("o").agg(col("w").n_unique().alias("n")),
        lambda t: t.select("o", "w").distinct().rename({"w": "n"}),
        lambda t: t.join(
            t.group_by("o").agg(col("w").max().alias("n")), on="o", how="left"
        ),
        lambda t: (
            t.group_by("o")
            .agg(col("w").n_unique().alias("n"))
            .with_columns((col("n") - col("n").mean()).alias("n"))
        ),
    ],
    ids=["group by", "distinct", "join", "all groups"],
)
def test_right_side_of_the_keys_of_a_chain(request, how, right):
    # TPC-DS q95
    chain, sent = _chain_and_large_table()
    all_groups = "all groups" in request.node.name
    few = right(sent).filter(col("n") > (0.1 if all_groups else 3))
    query = chain.join(few, left_on="order", right_on="o", how=how)
    applied = [
        join
        for join in _nodes(SemiJoinSides().optimize(query._plan))
        if isinstance(join, Join) and join.how == "semi" and join.right_on == ("order",)
    ]
    # (the mean is that of every order)
    assert bool(applied) != all_groups
    expected = query.collect(optimize=False, use_physical_planner=False)
    assert len(expected)
    tm.assert_frame_equal(query.collect(), expected)


@pytest.mark.parametrize("n_kept, reduced", [(20, 2), (4_000, 0)])
def test_groups_read_by_two_chains(monkeypatch, n_kept, reduced):
    # (TPC-DS q23) computed once for both, unless very few of its keys are asked for
    chain, sent = _chain_and_large_table()
    groups = sent.group_by("o").agg(col("w").n_unique().alias("n")).filter(col("n") > 3)
    monkeypatch.setattr(semijoin, "rows_of_joins", lambda plan: n_kept)
    query = concat(
        [
            chain.join(groups, left_on="order", right_on="o", how="semi"),
            chain.filter(col("order") > 9).join(
                groups, left_on="order", right_on="o", how="semi"
            ),
        ]
    )
    applied = [
        join
        for join in _nodes(SemiJoinSides().optimize(query._plan))
        if isinstance(join, Join) and join.right_on == ("order",)
    ]
    assert len(applied) == reduced
    expected = query.collect(optimize=False, use_physical_planner=False)
    assert len(expected)
    tm.assert_frame_equal(query.collect(), expected)


@pytest.mark.parametrize("days_kept, towns, reduced", [(9, [3], 1), (400, [3, 4], 0)])
def test_group_by_joined_to_a_chain_that_keeps_few_rows(
    monkeypatch, days_kept, towns, reduced
):
    # (TPC-DS q16) only the groups of the few orders are computed, but not if they
    # are some percent of all (TPC-H q21)
    rng = np.random.default_rng(1)
    n = 200_000
    sales = pd.DataFrame(
        {
            "order": rng.integers(0, 40_000, n),
            "day": rng.integers(0, 2_000, n),
            "shop": rng.integers(0, 50, n),
            "place": rng.integers(0, 9, n),
        }
    )
    days = pd.DataFrame({"d": range(2_000), "year": np.arange(2_000) // 365})
    shops = pd.DataFrame({"s": range(50), "town": np.arange(50) % 25})
    few = (
        sales.lazy()
        .join(days.lazy().filter(col("d") < days_kept), left_on="day", right_on="d")
        .join(
            shops.lazy().filter(col("town").isin(towns)), left_on="shop", right_on="s"
        )
    )
    places = (
        sales.lazy()
        .select(col("order").alias("o"), col("place").alias("p"))
        .group_by("o")
        .agg(col("p").min().alias("low"), col("p").max().alias("high"))
    )
    query = few.join(places, left_on="order", right_on="o").filter(
        col("low") != col("place")
    )
    kept = [
        join
        for join in _nodes(query._get_optimized_plan())
        if isinstance(join, Join) and join.how == "semi"
    ]
    assert len(kept) == reduced
    result = query.collect()
    assert len(result)
    tm.assert_frame_equal(result, _without(monkeypatch, SemiJoinSides, query))


@pytest.mark.parametrize("days_kept, reduced", [(2, 1), (60, 0)])
def test_groups_of_few_keys_of_a_sorted_file(tmp_path, monkeypatch, days_kept, reduced):
    # (TPC-DS q16) the rows of a chain are a guess, so they must be fewer still where
    # the row groups hold ranges of the key (TPC-H q21)
    rng = np.random.default_rng(1)
    n = 200_000
    sales = pd.DataFrame(
        {
            "order": np.arange(n) // 4,
            "day": rng.integers(0, 4_000, n),
            "place": rng.integers(0, 9, n),
        }
    )
    path = str(tmp_path / "sales.parquet")
    sales.to_parquet(path, row_group_size=20_000)
    days = pd.DataFrame({"d": range(4_000), "part": rng.permutation(4_000)})
    few = scan(path).join(
        days.lazy().filter(col("part") < days_kept), left_on="day", right_on="d"
    )
    places = scan(path).group_by("order").agg(col("place").max().alias("high"))
    query = few.join(places, on="order").filter(col("high") != col("place"))
    kept = [
        join
        for join in _nodes(query._get_optimized_plan())
        if isinstance(join, Join) and join.how == "semi"
    ]
    assert len(kept) == reduced
    result = query.collect()
    assert len(result)
    tm.assert_frame_equal(result, _without(monkeypatch, SemiJoinSides, query))
