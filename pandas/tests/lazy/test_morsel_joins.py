"""
Tests for the morsel engine: the scheduler (``engine/morsel/scheduler``),
the selection-vector kernels (``pandas._libs.lazy_morsel``) and join chains
run as morsel pipelines (``engine/morsel/jointree``).

The contract of the join pipelines: the same rows as the whole-column chain
(and as eager ``merge``), in an unspecified order. They run only where the
order cannot be observed, so every comparison here sorts first.
"""

import copy
import itertools
import os

import numpy as np
import pytest

from pandas._libs import lazy_morsel as lm

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    cost,
)
from pandas.lazy.engine.morsel import (
    jointree,
    key_lookup,
    row_order,
    row_tests,
    scheduler,
    table_pipeline,
)
from pandas.lazy.threads import pool_name


@pytest.fixture
def rng():
    return np.random.default_rng(7)


# ---------------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------------


class _Sum(scheduler.MorselPipeline):
    """Sums ``values`` (plus every dependency's total) morsel by morsel."""

    def __init__(self, values, deps=(), size=5, fail_at=None):
        self.values = values
        self.deps = tuple(deps)
        self.size = size
        self.fail_at = fail_at
        self.total = None
        self.prepared = 0
        self.seqs = []
        self.threads = set()

    def prepare(self):
        assert all(d.total is not None for d in self.deps)
        self.prepared += 1
        self.n_rows = len(self.values)
        self.morsel_size = self.size

    def new_state(self):
        return [0]

    def run_morsel(self, state, lo, hi):
        if lo == self.fail_at:
            raise ValueError("boom")
        self.threads.add(pool_name())
        self.seqs.append((lo, hi))
        state[0] += int(self.values[lo:hi].sum())
        return hi - lo

    def finalize(self, states):
        assert self.total is None
        self.total = sum(s[0] for s in states) + sum(d.total for d in self.deps)


class TestScheduler:
    @pytest.mark.parametrize("n_threads", [None, 1, 3])
    def test_runs_every_morsel_once(self, n_threads):
        values = np.arange(1003)
        p = _Sum(values, size=10)
        scheduler.run_pipelines(p, n_threads)
        assert p.total == values.sum()
        assert p.prepared == 1
        assert sorted(p.seqs) == [(lo, min(lo + 10, 1003)) for lo in range(0, 1003, 10)]

    def test_long_morsels_in_parts(self, monkeypatch):
        monkeypatch.setattr(cost, "MORSEL_SIZE", 10)
        values = np.arange(1003)
        p = _Sum(values, size=100)
        scheduler.run_pipelines(p, 3)
        assert p.total == values.sum()
        assert {hi - lo for lo, hi in p.seqs} <= {3, 10, 22, 23}
        ends = [0] + [hi for _, hi in sorted(p.seqs)]
        assert [lo for lo, _ in sorted(p.seqs)] == ends[:-1]
        # one thread has nobody to give them to
        p = _Sum(values, size=100)
        scheduler.run_pipelines(p, 1)
        assert len(p.seqs) == 11

    def test_dependencies_finish_first(self):
        leaves = [_Sum(np.arange(50 + i)) for i in range(4)]
        mid = [_Sum(np.arange(7), deps=leaves[:2]), _Sum(np.arange(0), deps=leaves[2:])]
        root = _Sum(np.arange(31), deps=mid)
        scheduler.run_pipelines(root)
        expected = sum(np.arange(50 + i).sum() for i in range(4))
        expected += np.arange(7).sum() + np.arange(31).sum()
        assert root.total == expected

    def test_empty_pipelines(self):
        root = _Sum(np.arange(0), deps=[_Sum(np.arange(0))])
        scheduler.run_pipelines(root)
        assert root.total == 0

    @pytest.mark.parametrize("n_threads", [1, 4])
    def test_error_propagates(self, n_threads):
        root = _Sum(np.arange(10), deps=[_Sum(np.arange(100), fail_at=15)])
        with pytest.raises(ValueError, match="boom"):
            scheduler.run_pipelines(root, n_threads)
        assert root.total is None
        # the pool is still usable
        again = _Sum(np.arange(100))
        scheduler.run_pipelines(again, n_threads)
        assert again.total == 4950

    @pytest.mark.parametrize("n_threads", [1, 4])
    def test_fork_in_finalize(self, n_threads):
        threads = set()

        class Forking(_Sum):
            def finalize(self, states):
                super().finalize(states)

                def task(i):
                    threads.add(pool_name())
                    return i * i

                self.squares = scheduler.fork([lambda i=i: task(i) for i in range(40)])

        p = Forking(np.arange(500), size=7)
        scheduler.run_pipelines(p, n_threads)
        assert p.total == np.arange(500).sum()
        assert p.squares == [i * i for i in range(40)]
        assert all(name.startswith(scheduler.WORKER_PREFIX) for name in threads) or (
            n_threads == 1
        )

    def test_fork_outside_a_run_is_inline(self):
        assert scheduler.fork([lambda: 1, lambda: 2]) == [1, 2]

    @pytest.mark.parametrize("n_threads", [1, 4])
    def test_fork_error_propagates(self, n_threads):
        class Forking(_Sum):
            def finalize(self, states):
                def bad():
                    raise ValueError("boom in task")

                scheduler.fork([lambda: 1, bad, lambda: 3])

        with pytest.raises(ValueError, match="boom in task"):
            scheduler.run_pipelines(Forking(np.arange(50), size=5), n_threads)
        again = _Sum(np.arange(100))
        scheduler.run_pipelines(again, n_threads)
        assert again.total == 4950

    @pytest.mark.parametrize("n_threads", [1, 4])
    def test_flush_runs_before_finalize(self, n_threads):
        class Flushing(_Sum):
            flushed = 0
            flushed_at_finalize = None

            def flush(self, state):
                Flushing.flushed += 1

            def finalize(self, states):
                Flushing.flushed_at_finalize = Flushing.flushed
                super().finalize(states)

        p = Flushing(np.arange(300), size=7)
        scheduler.run_pipelines(p, n_threads)
        assert p.total == np.arange(300).sum()
        # at least the worker that ran the last morsel flushed its state
        assert Flushing.flushed_at_finalize >= 1
        assert Flushing.flushed_at_finalize == Flushing.flushed

    def test_workers_join_as_there_is_work(self):
        one = _Sum(np.arange(5), size=10)
        with pd.option_context("compute.lazy.threads", 4):
            run = scheduler._Run(4)
            run.activate(scheduler._Node(one, None))
            assert (run.idle, run.spare, run.workers) == (0, 3, [])
            many = scheduler._Run(4)
            node = scheduler._Node(_Sum(np.arange(30), size=10), None)
            many.work = lambda: None  # (the workers find nothing to do)
            many.activate(node)
            assert (many.idle, many.spare, len(many.workers)) == (0, 1, 2)

    def test_workers_are_named_and_nested_runs_stay_inline(self):
        inner_threads = []

        class Outer(_Sum):
            def run_morsel(self, state, lo, hi):
                assert scheduler.on_worker()
                inner = _Sum(np.arange(20), size=3)
                scheduler.run_pipelines(inner)
                inner_threads.append(inner.threads)
                state[0] += inner.total

        outer = Outer(np.arange(40), size=4)
        scheduler.run_pipelines(outer, 4)
        assert outer.total == 10 * 190
        me = {t for names in inner_threads for t in names}
        assert all(t.startswith(scheduler.WORKER_PREFIX) for t in me)
        assert all(len(names) == 1 for names in inner_threads)


# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------


def _sels(rng, n):
    """(sel, lo, count) cases over a column of ``n`` rows."""
    some = np.sort(rng.choice(n, n // 3, replace=False)).astype(np.intp)
    return [
        (None, 0, n),
        (None, 5, n - 9),
        (some, 0, len(some)),
        (some, 0, 0),
        (np.empty(0, dtype=np.intp), 0, 0),
    ]


def _live(sel, lo, count):
    return np.arange(lo, lo + count) if sel is None else sel[:count]


class TestKernels:
    def test_range_i8(self, rng):
        vals = rng.integers(-50, 50, 400)
        for sel, lo, count in _sels(rng, 400):
            out = np.empty(400, dtype=np.intp)
            k = lm.range_sel_i8(vals, sel, lo, count, -10, 20, out)
            live = _live(sel, lo, count)
            want = live[(vals[live] >= -10) & (vals[live] <= 20)]
            tm.assert_numpy_array_equal(out[:k], want.astype(np.intp))

    @pytest.mark.parametrize("a_strict", [True, False])
    @pytest.mark.parametrize("b_strict", [True, False])
    def test_range_f8(self, rng, a_strict, b_strict):
        vals = rng.integers(-5, 6, 400).astype(np.float64)
        vals[::17] = np.nan
        for sel, lo, count in _sels(rng, 400):
            out = np.empty(400, dtype=np.intp)
            k = lm.range_sel_f8(
                vals, sel, lo, count, -2.0, 3.0, a_strict, b_strict, out
            )
            live = _live(sel, lo, count)
            v = vals[live]
            with np.errstate(invalid="ignore"):
                keep = (v > -2.0 if a_strict else v >= -2.0) & (
                    v < 3.0 if b_strict else v <= 3.0
                )
            tm.assert_numpy_array_equal(out[:k], live[keep].astype(np.intp))

    def test_range_f8_infinite_bounds(self):
        vals = np.array([-np.inf, -1.0, np.nan, 2.0, np.inf])
        out = np.empty(5, dtype=np.intp)
        k = lm.range_sel_f8(vals, None, 0, 5, -np.inf, 2.0, False, True, out)
        assert out[:k].tolist() == [0, 1]
        k = lm.range_sel_f8(vals, None, 0, 5, -1.0, np.inf, True, False, out)
        assert out[:k].tolist() == [3, 4]

    def test_code_and_mask(self, rng):
        codes = rng.integers(0, 256, 300).astype(np.uint8)
        table = (rng.random(256) < 0.4).astype(np.uint8)
        for sel, lo, count in _sels(rng, 300):
            out = np.empty(300, dtype=np.intp)
            live = _live(sel, lo, count)
            k = lm.code_sel(codes, table, sel, lo, count, out)
            tm.assert_numpy_array_equal(
                out[:k], live[table[codes[live]] != 0].astype(np.intp)
            )
            mask = (rng.random(count) < 0.5).astype(np.uint8)
            k = lm.mask_sel(mask, sel, lo, count, out)
            tm.assert_numpy_array_equal(out[:k], live[mask != 0].astype(np.intp))

    def test_pack2(self, rng):
        k1 = rng.integers(0, 12, 300)
        k2 = rng.integers(-3, 9, 300)
        for sel, lo, count in _sels(rng, 300):
            out = np.empty(300, dtype=np.int64)
            lm.pack2(k1, k2, sel, lo, count, 2, 8, -1, 7, out)
            live = _live(sel, lo, count)
            a, b = k1[live] - 2, k2[live] + 1
            ok = (a >= 0) & (a < 8) & (b >= 0) & (b < 7)
            tm.assert_numpy_array_equal(out[:count], np.where(ok, a * 7 + b, -1))

    def test_dense_while_smaller_than_hash(self):
        # 75M keys (TPC-H orders at SF-50) over a 300M span: the int32
        # positions (1.2 GB) beat the hash table's 2^27 slots (2.1 GB)
        assert key_lookup._hash_regions(75_000_000, 1)[0] == 2**27
        assert key_lookup._dense_limit(75_000_000) == 2**29

    @pytest.mark.parametrize("kind", ["dense", "unique", "multi", "empty"])
    @pytest.mark.parametrize("wide", [False, True])
    def test_lookup_probe(self, rng, kind, wide, monkeypatch):
        span = 3_000_000 if wide else 500
        if kind == "empty":
            build = np.empty(0, dtype=np.int64)
        elif kind == "multi":
            build = rng.integers(0, span, 300) - 40
            build[:50] = build[50:100]
        else:
            build = rng.choice(span, 300, replace=False) - 40
        if kind == "unique":
            monkeypatch.setattr(key_lookup, "_DENSE_MIN_SLOTS", 0)
            from pandas.lazy.backends.numpy import join as nj

            monkeypatch.setattr(nj, "_DENSE_JOIN_SLOTS_PER_ROW", 0)
            monkeypatch.setattr(key_lookup, "_dense_limit", lambda n: 0)
        lookup = key_lookup.Lookup(np.ascontiguousarray(build, dtype=np.int64))
        try:
            # few keys in a wide span: the position array is not cleared
            assert lookup.kind == ("sparse" if kind == "dense" and wide else kind)
            keys = rng.integers(-60, span + 20, 2000)
            keys[::3] = rng.choice(build, len(keys[::3])) if len(build) else 0
            rows_of: dict = {}
            for row, key in enumerate(build.tolist()):
                rows_of.setdefault(key, []).append(row)
            for sel, lo, count in _sels(rng, 2000):
                cap = 4 * 2000
                out_sel = np.empty(cap, dtype=np.intp)
                out_pos = np.empty(cap, dtype=np.intp)
                out_right = np.empty(cap, dtype=np.intp)
                m = lookup.probe(keys, sel, lo, count, out_sel, out_pos, out_right)
                live = _live(sel, lo, count)
                want = [
                    (row, i, r)
                    for i, row in enumerate(live.tolist())
                    for r in rows_of.get(int(keys[row]), ())
                ]
                got = list(
                    zip(
                        out_sel[:m].tolist(),
                        out_pos[:m].tolist(),
                        out_right[:m].tolist(),
                        strict=True,
                    )
                )
                assert got == want
        finally:
            lookup.release()

    def test_probe_multi_reports_short_buffers(self):
        build = np.repeat(np.arange(5, dtype=np.int64), 4)
        lookup = key_lookup.Lookup(build)
        assert lookup.kind == "multi"
        keys = np.arange(5, dtype=np.int64)
        short = np.full(10, -7, dtype=np.intp)
        m = lookup.probe(keys, None, 0, 5, short, short.copy(), short.copy())
        assert m == -20
        assert (short == -7).all()


# ---------------------------------------------------------------------------
# Filters as morsel tests
# ---------------------------------------------------------------------------


def packed_pairs(first, second, pack):
    out = np.empty(len(first), dtype=np.int64)
    lm.pack2(first, second, None, 0, len(first), *pack, out)
    return out


class TestMorselProgram:
    """``lm.MorselProgram`` itself (the join-chain tests compare each of
    its morsels with the step-by-step run)."""

    @pytest.mark.parametrize("rows", [1, 7, 199, 200, 8192])
    def test_tests_only(self, rng, rows):
        vals = rng.integers(0, 100, 500)
        other = rng.standard_normal(500)
        prog = lm.MorselProgram()
        prog.add_range_i8(vals, 20, 60)
        prog.add_range_f8(other, 0.0, np.inf, True, False)
        want = np.flatnonzero((vals >= 20) & (vals <= 60) & (other > 0))
        want = want[(want >= 100) & (want < 300)]
        first = [
            np.count_nonzero((vals[100:300] >= 20) & (vals[100:300] <= 60)),
            np.count_nonzero(other[100:300] > 0),
        ]
        for a, b in ((0, 1), (1, 0)):
            order = np.array([a, b], dtype=np.int32)
            n, kept, built, seen = prog.run(
                None, 100, 300, order, lm.MorselScratch(0, rows)
            )
            assert (n, built) == (len(want), [])
            assert seen[2 * a : 2 * a + 2] == [200, first[a]]
            assert seen[2 * b : 2 * b + 2] == [first[a], len(want)]
            tm.assert_numpy_array_equal(kept, want)

    @pytest.mark.parametrize("rows", [1, 7, 64, 8192])
    @pytest.mark.parametrize("given", [False, True])
    def test_a_test_after_probes_that_carry_rows(self, rng, rows, given):
        n_rows = 1000
        vals = rng.integers(0, 100, n_rows)
        keys = rng.integers(0, 60, n_rows)
        others = rng.integers(0, 60, n_rows)
        build = rng.permutation(np.arange(10, 40))
        lookup = key_lookup.Lookup(build)
        assert lookup.kind == "dense"
        chosen = np.flatnonzero(rng.random(n_rows) < 0.7) if given else None
        live = np.arange(n_rows) if chosen is None else chosen
        prog = lm.MorselProgram()
        prog.add_range_i8(vals, 20, 60)
        prog.add_probe_dense(keys, None, None, True, lookup.pos, lookup.kmin)
        prog.add_probe_dense(others, None, None, True, lookup.pos, lookup.kmin)
        keep = (vals >= 20) & (vals <= 60) & np.isin(keys, build)
        keep &= np.isin(others, build)
        want = live[keep[live]]
        for order in itertools.permutations(range(3)):
            n, kept, built, _ = prog.run(
                chosen,
                0,
                len(live),
                np.array(order, dtype=np.int32),
                lm.MorselScratch(2, rows),
            )
            assert n == len(want)
            tm.assert_numpy_array_equal(kept, want)
            tm.assert_numpy_array_equal(build[built[0]], keys[want])
            tm.assert_numpy_array_equal(build[built[1]], others[want])

    @pytest.mark.parametrize("rows", [1, 7, 64, 8192])
    @pytest.mark.parametrize("packed", [False, True])
    @pytest.mark.parametrize("stored", [False, True])
    def test_runs_of_rows_with_keys_outside_the_build_side(
        self, rng, rows, packed, stored
    ):
        # (keys in order but for a few: a run's first, middle and last rows can be
        # outside while others are not)
        n_rows = 1000
        keys = np.sort(rng.integers(0, 100, n_rows))
        keys[rng.integers(0, n_rows, 30)] = 50
        others = rng.integers(0, 4, n_rows)
        build = np.array([45, 50, 52, 55], dtype=np.int64)
        pack = None
        if packed:
            pack = (45, 11, 1, 2)
            build = packed_pairs(build, np.array([1, 2, 1, 2]), pack)
        lookup = key_lookup.Lookup(build)
        assert lookup.kind == "dense"

        def column(values):
            if not stored:
                return values
            return lm.StoredKeys([(values.astype("f8"), None, 0)], -7, -8)

        prog = lm.MorselProgram()
        prog.add_probe_dense(
            column(keys),
            column(others) if packed else None,
            pack,
            True,
            lookup.pos,
            lookup.kmin,
        )
        live = packed_pairs(keys, others, pack) if packed else keys
        want = np.flatnonzero(np.isin(live, build))
        n, kept, built, seen = prog.run(
            None, 0, n_rows, np.zeros(1, dtype=np.int32), lm.MorselScratch(1, rows)
        )
        assert (n, seen) == (len(want), [n_rows, len(want)])
        tm.assert_numpy_array_equal(kept, want)
        tm.assert_numpy_array_equal(build[built[0]], live[want])

    @pytest.mark.parametrize("rows", [2, 64])
    def test_nothing_to_do_reports_the_whole_range(self, rows):
        prog = lm.MorselProgram()
        scratch = lm.MorselScratch(0, rows)
        order = np.empty(0, dtype=np.int32)
        assert prog.run(None, 3, 10, order, scratch) == (7, None, [], [])
        rows = np.array([1, 4, 9], dtype=np.intp)
        assert prog.run(rows, 0, 3, order, scratch) == (3, None, [], [])

    @pytest.mark.parametrize("rows", [1, 2, 3, 64])
    @pytest.mark.parametrize("given", [False, True])
    def test_rows_are_listed_from_the_first_step_that_drops_one(self, rows, given):
        vals = np.array([1, 1, 1, 1, 0, 1, 1, 0], dtype=np.int64)
        prog = lm.MorselProgram()
        prog.add_range_i8(vals, 1, 1)
        order = np.zeros(1, dtype=np.int32)
        chosen = np.array([0, 2, 3, 4, 5, 7], dtype=np.intp) if given else None
        n, kept, _, _ = prog.run(
            chosen, 0, 6 if given else 8, order, lm.MorselScratch(0, rows)
        )
        want = [0, 2, 3, 5] if given else [0, 1, 2, 3, 5, 6]
        assert (n, kept.tolist()) == (len(want), want)

    @pytest.mark.parametrize("rows", [1, 3, 4, 64])
    def test_fan_out_lengthens_the_buffers(self, rows):
        build = np.array([5, 5, 5, 7], dtype=np.int64)
        lookup = key_lookup.Lookup(build)
        assert lookup.kind == "multi"
        keys = np.array([5, 7, 5, 1], dtype=np.int64)
        prog = lm.MorselProgram()
        prog.add_probe_multi(
            keys,
            None,
            None,
            True,
            lookup.slots,
            lookup.counts,
            lookup.offsets,
            lookup.group_rows,
        )
        order = np.zeros(1, dtype=np.int32)
        scratch = lm.MorselScratch(1, rows)
        for _ in range(2):  # (the buffers serve the next morsel too)
            n, kept, built, seen = prog.run(None, 0, 4, order, scratch)
            assert (n, seen) == (7, [4, 7])
            assert kept.tolist() == [0, 0, 0, 1, 2, 2, 2]
            assert [rows.tolist() for rows in built] == [[0, 1, 2, 3, 0, 1, 2]]

    def test_refuses_buffers_for_fewer_probes_and_bad_orders(self):
        keys = np.arange(8, dtype=np.int64)
        prog = lm.MorselProgram()
        prog.add_probe_empty(keys, None, None, False)
        one = np.zeros(1, dtype=np.int32)
        scratch = lm.MorselScratch(1)
        with pytest.raises(ValueError, match="fewer probes"):
            prog.run(None, 0, 8, one, lm.MorselScratch(0))
        with pytest.raises(ValueError, match="every test and probe once"):
            prog.run(None, 0, 8, np.empty(0, dtype=np.int32), scratch)
        with pytest.raises(ValueError, match="every test and probe once"):
            prog.run(None, 0, 8, np.ones(1, dtype=np.int32), scratch)
        with pytest.raises(ValueError, match="morsel's rows"):
            prog.run(np.arange(3, dtype=np.intp), 0, 8, one, scratch)
        with pytest.raises(ValueError, match="no such buffers"):
            lm.MorselScratch(-1)
        n, kept, built, seen = prog.run(None, 0, 8, one, scratch)
        assert (n, kept.tolist(), built, seen) == (0, [], [], [8, 0])

    def test_refuses_a_test_after_a_fan_out_probe(self):
        keys = np.zeros(4, dtype=np.int64)
        lookup = key_lookup.Lookup(keys)
        prog = lm.MorselProgram()
        prog.add_range_i8(keys, 0, 1)
        prog.add_probe_multi(
            keys,
            None,
            None,
            False,
            lookup.slots,
            lookup.counts,
            lookup.offsets,
            lookup.group_rows,
        )
        with pytest.raises(ValueError, match="after a fan-out probe"):
            prog.run(None, 0, 4, np.array([1, 0], dtype=np.int32), lm.MorselScratch(1))

    def test_post_needs_a_probe_that_keeps_its_build_rows(self):
        keys = np.arange(8, dtype=np.int64)
        prog = lm.MorselProgram()
        prog.add_probe_empty(keys, None, None, False)
        with pytest.raises(ValueError, match="keeps no build rows"):
            prog.set_post(0, keys, -1, None, keys, 0, None)
        with pytest.raises(ValueError, match="no such probe"):
            prog.set_post(0, keys, -1, None, keys, 3, None)
        with pytest.raises(ValueError, match="unknown comparison"):
            prog.set_post(9, keys, -1, None, keys, -1, None)


class TestCollectKernels:
    def test_fill_parts(self):
        out = np.full(12, -1, dtype=np.int64)
        lm.fill_parts(
            [np.array([7, 8], dtype=np.int64), (3, 6), np.empty(0, dtype=np.int64)],
            out,
            2,
        )
        assert out.tolist() == [-1, -1, 7, 8, 3, 4, 5, -1, -1, -1, -1, -1]

    def test_fill_parts_long(self, rng):
        parts = [rng.integers(0, 100, 9000), (10, 9000), rng.integers(0, 100, 5)]
        out = np.empty(sum(9000 if i != 2 else 5 for i in range(3)) - 10, np.int64)
        lm.fill_parts(parts, out, 0)
        want = np.concatenate([parts[0], np.arange(10, 9000), parts[2]])
        assert (out == want).all()

    def test_minmax(self, rng):
        a = rng.integers(-(2**40), 2**40, 10_000)
        assert lm.minmax_i8(a) == (a.min(), a.max())
        assert lm.minmax_i8(a[:1].copy()) == (a[0], a[0])

    @pytest.mark.parametrize("floor", [0, 10**9])
    def test_collect(self, rng, monkeypatch, floor):
        monkeypatch.setattr(table_pipeline, "_PARALLEL_COLLECT_MIN_ROWS", floor)
        parts = [rng.integers(0, 50, 30), (5, 25), rng.integers(0, 50, 7)]
        flat = np.concatenate([parts[0], np.arange(5, 25), parts[2]])
        through = rng.integers(0, 1000, 50)
        source = rng.integers(0, 1000, 50)
        for kwargs, want in [
            ({}, flat),
            ({"through": through}, through[flat]),
            (
                {"source": source},
                np.concatenate([parts[0], source[5:25], parts[2]]),
            ),
        ]:
            tasks: list = []
            out = table_pipeline._collect(parts, tasks, **kwargs)
            for task in tasks:
                task()
            assert (out == want).all()


class TestCompiledTests:
    def _frame(self, rng, n=500):
        return pd.DataFrame(
            {
                "i": rng.integers(-20, 20, n),
                "f": np.where(rng.random(n) < 0.1, np.nan, rng.standard_normal(n)),
                "d": pd.Timestamp("2020-01-01")
                + pd.to_timedelta(rng.integers(0, 400, n), unit="D"),
                "j": rng.integers(-20, 20, n),
            }
        )

    @pytest.mark.parametrize(
        "pred",
        [
            lambda: col("i") > 3,
            lambda: col("i") <= -2,
            lambda: (col("i") >= -5) & (col("i") < 7),
            lambda: col("f") < 0.25,
            lambda: (col("f") > -1.0) & (col("f") <= 1.0),
            lambda: col("d") >= pd.Timestamp("2020-06-01"),
            lambda: (
                (col("d") > pd.Timestamp("2020-03-01"))
                & (col("d") < pd.Timestamp("2020-09-01"))
            ),
            lambda: col("i") < col("j"),
            lambda: (col("i") + col("j") > 0) & (col("f") < 0.5) & (col("i") != 4),
            lambda: (col("i") > 5) & (col("i") < 2),
        ],
    )
    def test_matches_whole_column_filter(self, rng, pred):
        df = self._frame(rng)
        df.loc[::23, "d"] = pd.NaT
        arrays = {c: df[c].to_numpy() for c in df.columns}
        tests = row_tests.compile_tests(arrays, [pred()._ir], None)
        assert tests is not None
        want = np.flatnonzero(
            df.lazy()
            .with_columns(pred().alias("keep"))
            .collect(use_physical_planner=False)["keep"]
            .to_numpy()
        )
        for sel, lo, count in _sels(rng, len(df)):
            live = _live(sel, lo, count)
            cur, n = sel, count
            for t in tests:
                out = np.empty(len(df), dtype=np.intp)
                n = row_tests.run_test(t, cur, lo, n, out)
                cur = out
            got = cur[:n] if tests else live
            tm.assert_numpy_array_equal(
                np.asarray(got), np.intersect1d(live, want).astype(np.intp)
            )

    def test_string_column_without_codes_is_not_compiled(self):
        s = pd.array(["a", "b", "c"] * 10, dtype="string[pyarrow]")
        arrays = {"s": s._pa_array, "i": np.arange(30)}
        assert row_tests.compile_tests(arrays, [(col("s") == "a")._ir], None) is None

    def test_non_row_wise_is_not_compiled(self):
        arrays = {"i": np.arange(30)}
        pred = col("i").cum_sum() > 10
        assert row_tests.compile_tests(arrays, [pred._ir], None) is None


# ---------------------------------------------------------------------------
# Join chains
# ---------------------------------------------------------------------------


@pytest.fixture
def forced(monkeypatch):
    """Send every order-free chain through tiny morsels and count runs."""
    from pandas.lazy.physical import fused

    monkeypatch.setattr(jointree, "_MIN_ROWS", 0)
    monkeypatch.setattr(table_pipeline, "get_morsel_size", lambda: 37)
    monkeypatch.setattr(table_pipeline, "_PARALLEL_COLLECT_MIN_ROWS", 0)
    monkeypatch.setattr(key_lookup, "_PARALLEL_SPARSE_MIN_KEYS", 0)
    monkeypatch.setattr(key_lookup, "_PARALLEL_HASH_BUILD_MIN_KEYS", 0)
    monkeypatch.setattr(key_lookup, "_HASH_REGION_SLOTS", 16)
    monkeypatch.setattr(row_order, "_RANK_SORT_PARALLEL_MIN_ROWS", 0)
    monkeypatch.setattr(row_order, "_RANK_BUCKET_ROWS", 64)
    monkeypatch.setattr(fused, "_CHAIN_SELECTION_MIN_ROWS", 0)
    monkeypatch.setattr(fused, "_CHAIN_PENDING_MIN_ROWS", 0)
    runs = []
    orig = jointree.run_pipelines

    def spy(root, *args):
        runs.append(root)
        return orig(root, *args)

    monkeypatch.setattr(jointree, "run_pipelines", spy)
    _check_one_call_against_steps(monkeypatch)
    return runs


def _live_rows(n, sel, lo):
    return np.arange(lo, lo + n) if sel is None else np.asarray(sel[:n])


def _check_one_call_against_steps(monkeypatch):
    """Every morsel that runs as one kernel call (``lm.MorselProgram``) is
    run again a kernel call per step: same rows, same build rows."""
    compiled = table_pipeline.TablePipeline._run_compiled

    def both(self, prog, st, lo, hi):
        n, sel, buf, refs = compiled(self, prog, st, lo, hi)
        other = table_pipeline._State(max(st.cap, hi - lo), len(self.edges))
        # (the tests that no kernel runs come later)
        steps = copy.copy(self)
        steps.tests = [test for test in self.tests if test[0] != "expr"]
        steps._python_tests = []
        m, sel2, _, refs2 = steps._run_steps(other, lo, hi)
        if m and self._program[1]:
            # the program applied the filter over the joined columns
            keep = self._post_rows(sel2, lo, m, refs2)
            sel2 = _live_rows(m, sel2, lo)[keep]
            refs2 = [(e, r[keep]) for e, r in refs2]
            m = len(keep)
        assert n == m
        if n:
            tm.assert_numpy_array_equal(
                _live_rows(n, sel, lo), _live_rows(m, sel2, lo), check_dtype=False
            )
            assert [id(e) for e, _ in refs] == [id(e) for e in self.edges if e.carry]
            want = {id(e): r for e, r in refs2}
            for edge, rows in refs:
                tm.assert_numpy_array_equal(rows, want[id(edge)][:n])
        return n, sel, buf, refs

    monkeypatch.setattr(table_pipeline.TablePipeline, "_run_compiled", both)


def _sorted(df):
    cols = sorted(df.columns)
    return df[cols].sort_values(cols).reset_index(drop=True)


def _same_rows(lazy, eager):
    got = lazy.collect(order="relaxed", use_physical_planner=True)
    tm.assert_frame_equal(_sorted(got), _sorted(eager), check_dtype=False)


class TestJoinChains:
    def _star(self, rng, n=4000):
        fact = pd.DataFrame(
            {
                "a": rng.integers(0, 200, n),
                "b": rng.integers(0, 60, n),
                "c": rng.integers(0, 30, n),
                "v": rng.standard_normal(n),
                "d": pd.Timestamp("2021-01-01")
                + pd.to_timedelta(rng.integers(0, 300, n), unit="D"),
            }
        )
        da = pd.DataFrame(
            {"a": rng.permutation(260)[:180], "x": rng.standard_normal(180)}
        )
        da["g"] = da["a"] % 9
        db = pd.DataFrame({"b": np.arange(60), "y": rng.integers(0, 5, 60)})
        dc = pd.DataFrame({"c": np.arange(30), "z": rng.standard_normal(30)})
        dg = pd.DataFrame({"g": np.arange(9), "w": rng.standard_normal(9)})
        return fact, da, db, dc, dg

    def test_star_with_filters(self, rng, forced):
        fact, da, db, dc, dg = self._star(rng)
        lazy = (
            fact.lazy()
            .filter(col("d") >= pd.Timestamp("2021-03-01"))
            .join(da.lazy().filter(col("x") > -0.5), on="a")
            .join(db.lazy(), on="b")
            .join(dc.lazy().filter(col("z") < 1.0), on="c")
            .join(dg.lazy(), on="g")
        )
        eager = (
            fact[fact["d"] >= pd.Timestamp("2021-03-01")]
            .merge(da[da["x"] > -0.5], on="a")
            .merge(db, on="b")
            .merge(dc[dc["z"] < 1.0], on="c")
            .merge(dg, on="g")
        )
        _same_rows(lazy, eager)
        assert forced

    def test_root_is_not_the_first_table(self, rng, forced):
        fact, da, db, dc, _ = self._star(rng)
        lazy = (
            dc.lazy()
            .join(fact.lazy().filter(col("v") > 0), on="c")
            .join(da.lazy(), on="a")
            .join(db.lazy().filter(col("y") != 2), on="b")
        )
        eager = (
            dc.merge(fact[fact["v"] > 0], on="c")
            .merge(da, on="a")
            .merge(db[db["y"] != 2], on="b")
        )
        _same_rows(lazy, eager)
        assert forced

    def test_repeated_build_keys_fan_out(self, rng, forced):
        fact, da, _, _, _ = self._star(rng, n=1500)
        dup = pd.DataFrame(
            {"a": rng.integers(0, 200, 700), "u": rng.standard_normal(700)}
        )
        lazy = fact.lazy().join(dup.lazy(), on="a").join(da.lazy(), on="a")
        eager = fact.merge(dup, on="a").merge(da, on="a")
        _same_rows(lazy, eager)
        assert forced
        kinds = {
            e.child.lookup.kind for root in forced for e in root.edges if e.child.lookup
        }
        assert "multi" in kinds

    def test_two_key_step(self, rng, forced):
        n = 3000
        fact = pd.DataFrame(
            {
                "p": rng.integers(0, 40, n),
                "s": rng.integers(0, 25, n),
                "v": rng.standard_normal(n),
            }
        )
        pairs = pd.DataFrame(
            {"p": np.repeat(np.arange(40), 10), "s": np.tile(np.arange(10), 40)}
        )
        pairs["cost"] = rng.standard_normal(len(pairs))
        dim = pd.DataFrame({"p": np.arange(40), "name": rng.integers(0, 4, 40)})
        lazy = (
            fact.lazy()
            .join(pairs.lazy().filter(col("cost") > -1.0), on=["p", "s"])
            .join(dim.lazy(), on="p")
        )
        eager = fact.merge(pairs[pairs["cost"] > -1.0], on=["p", "s"]).merge(
            dim, on="p"
        )
        _same_rows(lazy, eager)
        assert forced

    def test_no_match_and_empty_filter(self, rng, forced):
        fact, da, db, _, _ = self._star(rng, n=500)
        lazy = (
            fact.lazy()
            .join(da.lazy().filter(col("x") > 1e9), on="a")
            .join(db.lazy(), on="b")
        )
        eager = fact.merge(da[da["x"] > 1e9], on="a").merge(db, on="b")
        _same_rows(lazy, eager)
        far = db.assign(b=db["b"] + 1000)
        lazy = fact.lazy().join(da.lazy(), on="a").join(far.lazy(), on="b")
        _same_rows(lazy, fact.merge(da, on="a").merge(far, on="b"))

    def test_string_payload_and_grouped_consumer(self, rng, forced):
        fact, da, db, _, _ = self._star(rng)
        da["name"] = pd.array(
            [f"n{i % 11}" for i in range(len(da))], dtype="string[pyarrow]"
        )
        lazy = (
            fact.lazy()
            .filter(col("v") < 1.0)
            .join(da.lazy(), on="a")
            .join(db.lazy(), on="b")
            .group_by("name", "y")
            .agg(col("v").sum().alias("total"), col("v").count().alias("n"))
            .sort("name", "y")
        )
        joined = fact[fact["v"] < 1.0].merge(da, on="a").merge(db, on="b")
        eager = (
            joined.groupby(["name", "y"], as_index=False)
            .agg(total=("v", "sum"), n=("v", "count"))
            .sort_values(["name", "y"])
            .reset_index(drop=True)
        )
        got = lazy.collect(use_physical_planner=True)
        tm.assert_frame_equal(got.reset_index(drop=True), eager, check_dtype=False)
        assert forced

    def test_filter_over_the_joined_columns(self, rng, forced):
        fact, da, db, _, _ = self._star(rng)
        lazy = (
            fact.lazy()
            .join(da.lazy(), on="a")
            .join(db.lazy(), on="b")
            .filter(col("g") % 5 == col("y"))
            .group_by("g")
            .agg(col("v").sum().alias("total"))
            .sort("g")
        )
        joined = fact.merge(da, on="a").merge(db, on="b")
        joined = joined[joined["g"] % 5 == joined["y"]]
        eager = joined.groupby("g", as_index=False).agg(total=("v", "sum"))
        tm.assert_frame_equal(
            lazy.collect(use_physical_planner=True).reset_index(drop=True),
            eager,
            check_dtype=False,
        )
        assert any(root.post is not None for root in forced)

    @pytest.mark.parametrize("op", ["==", "!=", "<", "<=", ">", ">="])
    def test_comparison_of_joined_columns_runs_in_the_kernel(self, rng, forced, op):
        # TPC-H q5: customer and supplier of the same nation
        import operator

        fn = {
            "==": operator.eq,
            "!=": operator.ne,
            "<": operator.lt,
            "<=": operator.le,
            ">": operator.gt,
            ">=": operator.ge,
        }[op]
        fact, da, db, _, _ = self._star(rng)
        lazy = (
            fact.lazy()
            .join(da.lazy(), on="a")
            .join(db.lazy(), on="b")
            .filter(fn(col("g"), col("y")))
            .group_by("g")
            .agg(col("v").sum().alias("total"))
            .sort("g")
        )
        joined = fact.merge(da, on="a").merge(db, on="b")
        joined = joined[fn(joined["g"], joined["y"])]
        eager = joined.groupby("g", as_index=False).agg(total=("v", "sum"))
        tm.assert_frame_equal(
            lazy.collect(use_physical_planner=True).reset_index(drop=True),
            eager,
            check_dtype=False,
        )
        roots = [root for root in forced if root.post is not None]
        assert roots
        assert all(root._program is not None and root._program[1] for root in roots)

    def test_steps_that_need_python_keep_their_calls(self, rng, forced):
        # a filter that evaluates an expression has no kernel: the morsels
        # of that table run a call per step
        fact, da, db, _, _ = self._star(rng)
        lazy = (
            fact.lazy()
            .filter(col("a") * 2 + col("b") > 100)
            .join(da.lazy(), on="a")
            .join(db.lazy(), on="b")
        )
        frame = fact[fact["a"] * 2 + fact["b"] > 100]
        _same_rows(lazy, frame.merge(da, on="a").merge(db, on="b"))
        programs = [root._program for root in forced if root._program is not None]
        assert programs

    @pytest.mark.parametrize("one_call", [True, False])
    def test_probes_before_and_after_a_test_in_python(self, one_call, forced):
        # (TPC-DS q76: only rows that the test keeps have keys without a match, so
        # it is no use to probe before it)
        n = 60_000
        rare = np.arange(n) % 50 == 0
        keys = np.arange(n) % 40
        fact = pd.DataFrame({"a": keys, "b": rare * 7, "v": np.arange(n)})
        small = 4 if one_call else 40
        dim = pd.DataFrame({"a": np.arange(small), "x": np.arange(small)})
        fact.loc[rare & (fact["v"] % 3 > 0), "a"] = 99
        other = pd.DataFrame({"b": np.arange(9), "y": np.arange(9)})
        lazy = (
            fact.lazy()
            .filter(col("b") * 2 + col("b") > 3)
            .join(dim.lazy(), on="a")
            .join(other.lazy(), on="b")
        )
        eager = fact[fact["b"] > 1].merge(dim, on="a").merge(other, on="b")
        _same_rows(lazy, eager)
        (edge,) = (e for e in forced[0].edges if "x" in e.child.data)
        if one_call:
            # (``forced`` counts them again)
            assert edge.seen >= n
            assert edge.rate() < 0.2
        else:
            # some rows of all, of which nearly all match
            assert 0 < edge.seen < n
            assert edge.rate() > 0.9

    @pytest.mark.parametrize("one_call", [True, False])
    def test_switch(self, rng, forced, one_call, monkeypatch):
        monkeypatch.setattr(table_pipeline, "_COMPILED_MORSELS", one_call)
        fact, da, db, _, _ = self._star(rng, n=600)
        lazy = fact.lazy().join(da.lazy(), on="a").join(db.lazy(), on="b")
        _same_rows(lazy, fact.merge(da, on="a").merge(db, on="b"))
        assert forced
        for root in forced:
            assert (root._program[0] is not None) == one_call

    def test_option_turns_the_pipelines_off(self, rng, forced):
        fact, da, db, _, _ = self._star(rng, n=300)
        lazy = fact.lazy().join(da.lazy(), on="a").join(db.lazy(), on="b")
        with pd.option_context("compute.lazy.morsel_pipelines", False):
            _same_rows(lazy, fact.merge(da, on="a").merge(db, on="b"))
        assert not forced

    def test_ordered_output_is_put_back_in_written_order(self, rng, forced):
        fact, da, db, _, _ = self._star(rng, n=300)
        lazy = fact.lazy().join(da.lazy(), on="a").join(db.lazy(), on="b")
        got = lazy.collect(use_physical_planner=True)
        eager = fact.merge(da, on="a").merge(db, on="b")
        tm.assert_frame_equal(got.reset_index(drop=True), eager, check_dtype=False)
        assert forced

    def _random_tree(self, seed):
        rng = np.random.default_rng(1000 + seed)
        n_tables = int(rng.integers(2, 6))
        sizes = [int(rng.choice([0, 3, 40, 300, 1500])) for _ in range(n_tables)]
        sizes[int(rng.integers(n_tables))] = 2500
        frames = [
            pd.DataFrame({f"v{t}": rng.integers(0, 100, n)})
            for t, n in enumerate(sizes)
        ]
        key_id = 0
        for t in range(1, n_tables):
            # attach to an earlier table through fresh key column(s)
            other = int(rng.integers(t))
            for _ in range(2 if rng.random() < 0.2 else 1):
                name = f"k{key_id}"
                key_id += 1
                domain = int(rng.choice([5, 60, 5000]))
                for f in (frames[other], frames[t]):
                    if rng.random() < 0.4 and len(f) <= domain:
                        f[name] = rng.permutation(domain)[: len(f)]
                    else:
                        f[name] = rng.integers(0, domain, len(f))
        lazy = eager = None
        joined: set[str] = set()
        for t, frame in enumerate(frames):
            lz, eg = frame.lazy(), frame
            if rng.random() < 0.6:
                cut = int(rng.integers(0, 100))
                lz = lz.filter(col(f"v{t}") >= cut)
                eg = frame[frame[f"v{t}"] >= cut]
            if t == 0:
                lazy, eager = lz, eg
            else:
                on = sorted(set(frame.columns) & joined)
                counts = eager.groupby(on).size().rename("l").to_frame()
                counts = counts.join(eg.groupby(on).size().rename("r"), how="inner")
                if (counts["l"] * counts["r"]).sum() > 200_000:
                    pytest.skip("fan-out too large")
                lazy = lazy.join(lz, on=on)
                eager = eager.merge(eg, on=on)
            joined |= set(frame.columns)
        return lazy, eager

    @pytest.mark.parametrize(
        "seed", range(int(os.environ.get("LAZY_MORSEL_SEEDS", "40")))
    )
    def test_random_trees(self, seed, forced):
        lazy, eager = self._random_tree(seed)
        _same_rows(lazy, eager)

    def test_long_result_keeps_the_order_keeping_joins(self, rng, forced, monkeypatch):
        # putting rows back pays only for a result much shorter than the
        # table scanned: a few sampled runs of rows estimate its length
        monkeypatch.setattr(table_pipeline, "_PILOT_RUNS", 4)
        monkeypatch.setattr(table_pipeline, "_PILOT_RUN_ROWS", 16)
        monkeypatch.setattr(jointree, "_RESTORE_MAX_ROWS", 0)
        fact, da, db, _, _ = self._star(rng, n=3000)
        lazy = da.lazy().join(fact.lazy(), on="a").join(db.lazy(), on="b")
        eager = da.merge(fact, on="a").merge(db, on="b")
        estimates = []
        orig = table_pipeline.TablePipeline.estimate_rows

        def spy(self):
            estimates.append((orig(self), self.n_rows))
            return estimates[-1][0]

        monkeypatch.setattr(table_pipeline.TablePipeline, "estimate_rows", spy)
        got = lazy.collect(use_physical_planner=True)
        tm.assert_frame_equal(got, eager, check_dtype=False)
        ((estimate, scanned),) = estimates
        assert scanned == 3000
        assert 0.5 * len(eager) < estimate < 1.5 * len(eager)
        # only the children ran before the chain went back to its own joins
        assert all(root.build_keys is not None for root in forced)

        # a selective filter makes the result short: the join engine runs
        short = (
            da.lazy()
            .join(fact.lazy().filter(col("c") == 3), on="a")
            .join(db.lazy(), on="b")
        )
        monkeypatch.setattr(jointree, "_RESTORE_MAX_FRACTION", 0.2)
        forced.clear()
        got = short.collect(use_physical_planner=True)
        want = da.merge(fact[fact["c"] == 3], on="a").merge(db, on="b")
        tm.assert_frame_equal(got, want.reset_index(drop=True), check_dtype=False)
        assert any(root.build_keys is None for root in forced)

    @pytest.mark.parametrize("how", ["rank", "compare", "no_unique_check"])
    @pytest.mark.parametrize(
        "seed", range(int(os.environ.get("LAZY_MORSEL_SEEDS", "40")))
    )
    def test_random_trees_in_written_order(self, seed, how, forced, monkeypatch):
        # nothing above the joins hides their order: the join engine runs
        # them in its own and puts the rows back where eager has them
        if how == "compare":
            # as if the rank did not fit a number
            monkeypatch.setattr(row_order, "_RANK_LIMIT", 1)
        elif how == "no_unique_check":
            monkeypatch.setattr(row_order, "UNIQUE_CHECK_ROWS", 0)
            monkeypatch.setattr(jointree, "UNIQUE_CHECK_ROWS", 0)
            monkeypatch.setattr(row_order, "_UNIQUE_CHECK_MAX_ROWS", 0)
        lazy, eager = self._random_tree(seed)
        got = lazy.collect(use_physical_planner=True)
        tm.assert_frame_equal(got, eager.reset_index(drop=True), check_dtype=False)


# ---------------------------------------------------------------------------
# Projections inside the pipeline
# ---------------------------------------------------------------------------


class TestProjectionPlan:
    def _levels(self, *projections):
        return tuple(tuple(exprs) for exprs in projections)

    def test_splits_passed_through_and_computed(self):
        from pandas.lazy.engine.morsel.project import plan_projection

        levels = self._levels(
            [col("a"), col("b").alias("b2"), (col("x") * col("y")).alias("xy")],
            [col("b2").alias("b3"), (col("xy") + col("a")).alias("z"), col("a")],
        )
        plan = plan_projection(levels, None, {"a", "b", "x", "y", "unused"})
        assert plan.final_names == ["b3", "z", "a"]
        assert plan.passthrough == {"b3": "b", "a": "a"}
        assert plan.computed == ["z"]
        assert plan.inputs == ["a", "x", "y"]
        local = {
            "a": np.array([1.0, 2.0]),
            "x": np.array([3.0, 4.0]),
            "y": np.array([5.0, 6.0]),
        }
        out = plan.evaluate(local, 2)
        assert list(out) == ["z"]
        tm.assert_numpy_array_equal(out["z"], np.array([16.0, 26.0]))

    def test_nothing_computed_or_not_row_wise(self):
        from pandas.lazy.engine.morsel.project import plan_projection

        only_columns = self._levels([col("a"), col("b").alias("c")])
        assert plan_projection(only_columns, None, {"a", "b"}) is None
        running = self._levels([col("a").cum_sum().alias("s")])
        assert plan_projection(running, None, {"a"}) is None
        missing = self._levels([(col("nope") + 1).alias("s")])
        assert plan_projection(missing, None, {"a"}) is None


class TestProjectedChains:
    def _tables(self, rng, n=3000):
        fact = pd.DataFrame(
            {
                "a": rng.integers(0, 150, n),
                "b": rng.integers(0, 40, n),
                "price": rng.random(n) * 100,
                "disc": rng.random(n) / 10,
                "day": pd.Timestamp("2020-01-01")
                + pd.to_timedelta(rng.integers(0, 1500, n), unit="D"),
            }
        )
        da = pd.DataFrame({"a": rng.permutation(200)[:130], "w": rng.random(130)})
        da["name"] = pd.array(
            [f"n{i % 7}" for i in range(len(da))], dtype="string[pyarrow]"
        )
        db = pd.DataFrame({"b": np.arange(40), "cost": rng.random(40)})
        return fact, da, db

    @pytest.fixture
    def projected(self, monkeypatch):
        """Count the chains that returned a finished projection."""
        from pandas.lazy.physical.join import chain as join_chain

        seen = []
        orig = join_chain.PhysicalJoinChain._finish_projected

        def spy(self, *args):
            out = orig(self, *args)
            seen.append(out)
            return out

        monkeypatch.setattr(join_chain.PhysicalJoinChain, "_finish_projected", spy)
        return seen

    def _eager(self, fact, da, db):
        j = fact.merge(da, on="a").merge(db, on="b")
        return pd.DataFrame(
            {
                "name": j["name"],
                "year": j["day"].dt.year,
                "amount": j["price"] * (1 - j["disc"]) - j["cost"] * j["w"],
                "b": j["b"],
            }
        )

    def _lazy(self, fact, da, db):
        return (
            fact.lazy()
            .join(da if not isinstance(da, pd.DataFrame) else da.lazy(), on="a")
            .join(db.lazy(), on="b")
            .select(
                col("name"),
                col("day").dt.year.alias("year"),
                (col("price") * (1 - col("disc")) - col("cost") * col("w")).alias(
                    "amount"
                ),
                col("b"),
            )
        )

    @pytest.mark.parametrize("morsel", [1, 37, 100_000])
    @pytest.mark.parametrize("batch", [1, 500, 32_768])
    def test_computed_and_passed_through(
        self, rng, forced, projected, monkeypatch, morsel, batch
    ):
        monkeypatch.setattr(table_pipeline, "get_morsel_size", lambda: morsel)
        monkeypatch.setattr(table_pipeline, "_EVAL_MIN_ROWS", batch)
        fact, da, db = self._tables(rng)
        got = self._lazy(fact, da, db).collect(
            order="relaxed", use_physical_planner=True
        )
        assert list(got.columns) == ["name", "year", "amount", "b"]
        tm.assert_frame_equal(
            _sorted(got), _sorted(self._eager(fact, da, db)), check_dtype=False
        )
        assert len(projected) == 1

    def test_under_an_aggregate(self, rng, forced, projected):
        fact, da, db = self._tables(rng)
        lazy = (
            self._lazy(fact, da, db)
            .group_by("name", "year")
            .agg(col("amount").sum().alias("total"), col("b").count().alias("n"))
            .sort("name", "year")
        )
        eager = (
            self._eager(fact, da, db)
            .groupby(["name", "year"], as_index=False)
            .agg(total=("amount", "sum"), n=("b", "count"))
            .sort_values(["name", "year"])
            .reset_index(drop=True)
        )
        got = lazy.collect(use_physical_planner=True).reset_index(drop=True)
        tm.assert_frame_equal(got, eager, check_dtype=False)
        assert len(projected) == 1

    def test_no_surviving_rows_keeps_dtypes(self, rng, forced, projected):
        fact, da, db = self._tables(rng, n=400)
        # the filter empties the table only when it runs
        got = self._lazy(fact, da.lazy().filter(col("w") > 5.0), db).collect(
            order="relaxed", use_physical_planner=True
        )
        want = self._eager(fact, da[da["w"] > 5.0], db)
        assert len(got) == 0
        tm.assert_frame_equal(
            got.reset_index(drop=True), want.reset_index(drop=True), check_dtype=False
        )
        assert got["amount"].dtype == want["amount"].dtype
        assert len(projected) == 1

    def test_string_expression_and_literal(self, rng, forced, projected):
        fact, da, db = self._tables(rng, n=800)
        lazy = (
            fact.lazy()
            .join(da.lazy(), on="a")
            .join(db.lazy(), on="b")
            .select(
                col("name").str.upper().alias("big"),
                (col("price") > 50).alias("dear"),
                col("a"),
            )
        )
        j = fact.merge(da, on="a").merge(db, on="b")
        eager = pd.DataFrame(
            {"big": j["name"].str.upper(), "dear": j["price"] > 50, "a": j["a"]}
        )
        got = lazy.collect(order="relaxed", use_physical_planner=True)
        tm.assert_frame_equal(_sorted(got), _sorted(eager), check_dtype=False)
        assert len(projected) == 1

    def test_ordered_output_is_projected_and_put_back(self, rng, forced, projected):
        fact, da, db = self._tables(rng, n=300)
        got = self._lazy(fact, da, db).collect(use_physical_planner=True)
        tm.assert_frame_equal(
            got.reset_index(drop=True), self._eager(fact, da, db), check_dtype=False
        )
        assert projected


class TestReduceSums:
    def test_first_rank_per_group(self, rng):
        from pandas.lazy.engine.morsel.project import reduce_sums

        n = 1000
        k = rng.integers(0, 9, n)
        order = rng.permutation(n).astype(np.int64) * 3 + 5
        keys, _, first = reduce_sums([k], [rng.random(n)], n, order=order)
        expected = pd.Series(order).groupby(k).min()
        assert keys[0].tolist() == expected.index.tolist()
        assert first.dtype == np.int64
        assert first.tolist() == expected.tolist()

    @pytest.mark.parametrize(
        "dtype", ["i8", "i4", "i2", "i1", "u4", "u1", "M8[ns]", "m8[s]", "bool"]
    )
    def test_matches_groupby(self, rng, dtype):
        from pandas.lazy.engine.morsel.project import reduce_sums

        n = 1000
        k1 = rng.integers(0, 2 if dtype == "bool" else 7, n).astype(dtype)
        k2 = rng.integers(-3, 4, n)
        v1, v2 = rng.random(n), rng.random(n) - 0.5
        keys, sums, first = reduce_sums([k1, k2], [v1, v2], n)
        assert first is None
        assert keys[0].dtype == k1.dtype and keys[1].dtype == k2.dtype
        got = pd.DataFrame({"a": keys[0], "b": keys[1], "s": sums[0], "t": sums[1]})
        want = (
            pd.DataFrame({"a": k1, "b": k2, "s": v1, "t": v2})
            .groupby(["a", "b"], as_index=False)
            .sum()
        )
        tm.assert_frame_equal(got, want)

    def test_rows_added_in_row_order(self, rng):
        from pandas.lazy.engine.morsel.project import reduce_sums

        k = rng.integers(0, 3, 500)
        v = rng.random(500) * 10.0 ** rng.integers(-8, 8, 500)
        _, sums, _ = reduce_sums([k], [v], 500)
        want = [0.0, 0.0, 0.0]
        for key, value in zip(k.tolist(), v.tolist(), strict=True):
            want[key] += value  # plain left-to-right addition
        assert sums[0].tolist() == want

    def test_hands_rows_on_unreduced(self, rng):
        from pandas.lazy.engine.morsel.project import reduce_sums

        n = 1000
        k = rng.integers(0, 3, n)
        v = rng.random(n)
        nan = v.copy()
        nan[5] = np.nan
        assert reduce_sums([k], [nan], n) is None  # a sum that is NaN
        both = v.copy()
        both[:2] = [np.inf, -np.inf]
        assert reduce_sums([np.zeros(n, dtype="i8")], [both], n) is None
        assert reduce_sums([np.arange(n)], [v], n) is None  # no reduction
        assert reduce_sums([k * 1_000_000], [v], n) is None  # keys spread out
        assert reduce_sums([k.astype("u8")], [v], n) is None
        assert reduce_sums([k.astype("f8")], [v], n) is None
        assert reduce_sums([k], [np.arange(n)], n) is None  # exact ints stay
        assert reduce_sums([k[:1]], [v[:1]], 1) is None
        nat = np.full(n, np.datetime64("2020-01-01", "ns"))
        nat[3] = np.datetime64("NaT", "ns")
        assert reduce_sums([nat], [v], n) is None
        inf_only = v.copy()
        inf_only[0] = np.inf
        keys, sums, _ = reduce_sums([k], [inf_only], n)
        assert np.isinf(sums[0][k[0]])


class TestPartialAggregates:
    """A sums-only aggregate over a projected chain gets each morsel's rows
    reduced to one per group."""

    @pytest.fixture
    def reduced(self, monkeypatch):
        from pandas.lazy.engine.morsel import project

        calls = []
        orig = project.reduce_sums

        def spy(keys, values, n, *args, **kwargs):
            out = orig(keys, values, n, *args, **kwargs)
            calls.append((n, None if out is None else len(out[0][0])))
            return out

        monkeypatch.setattr(project, "reduce_sums", spy)
        return calls

    def _tables(self, rng, n=4000):
        fact = pd.DataFrame(
            {
                "a": rng.integers(0, 150, n),
                "b": rng.integers(0, 40, n),
                "price": rng.random(n) * 100,
                "disc": rng.random(n) / 10,
                "qty": rng.integers(1, 50, n),
                "day": pd.Timestamp("2020-01-01")
                + pd.to_timedelta(rng.integers(0, 1500, n), unit="D"),
            }
        )
        da = pd.DataFrame({"a": rng.permutation(200)[:130], "w": rng.random(130)})
        da["name"] = pd.array(
            [f"n{i % 7}" for i in range(len(da))], dtype="string[pyarrow]"
        )
        da["grp"] = np.arange(len(da)) % 5
        db = pd.DataFrame({"b": np.arange(40), "cost": rng.random(40)})
        return fact, da, db

    def _joined(self, fact, da, db):
        j = fact.merge(da, on="a").merge(db, on="b")
        j["year"] = j["day"].dt.year
        j["amount"] = j["price"] * (1 - j["disc"])
        j["net"] = j["amount"] - j["cost"] * j["w"]
        return j

    def _lazy(self, fact, da, db, *extra):
        return (
            fact.lazy()
            .join(da.lazy(), on="a")
            .join(db.lazy(), on="b")
            .select(
                col("name"),
                col("grp"),
                col("day").dt.year.alias("year"),
                (col("price") * (1 - col("disc"))).alias("amount"),
                (col("price") * (1 - col("disc")) - col("cost") * col("w")).alias(
                    "net"
                ),
                *extra,
            )
        )

    def _check(self, lazy, eager, keys):
        got = lazy.sort(*keys).collect(use_physical_planner=True)
        want = eager.sort_values(keys).reset_index(drop=True)
        tm.assert_frame_equal(got.reset_index(drop=True), want, check_dtype=False)

    @pytest.mark.parametrize("morsel", [2, 37, 1000, 100_000])
    @pytest.mark.parametrize("batch", [1, 500, 32_768])
    def test_int_keys_two_sums(self, rng, forced, reduced, monkeypatch, morsel, batch):
        monkeypatch.setattr(table_pipeline, "get_morsel_size", lambda: morsel)
        monkeypatch.setattr(table_pipeline, "_EVAL_MIN_ROWS", batch)
        monkeypatch.setattr(table_pipeline, "_FLUSH_MIN_ROWS", batch // 4)
        fact, da, db = self._tables(rng)
        lazy = (
            self._lazy(fact, da, db)
            .group_by("grp", "year")
            .agg(col("amount").sum().alias("total"), col("net").sum().alias("net"))
        )
        eager = (
            self._joined(fact, da, db)
            .groupby(["grp", "year"], as_index=False)
            .agg(total=("amount", "sum"), net=("net", "sum"))
        )
        self._check(lazy, eager, ["grp", "year"])
        assert reduced
        if morsel >= 1000:
            assert all(out is not None and out < n for n, out in reduced)

    @pytest.mark.parametrize("morsel", [2, 37, 1000, 100_000])
    @pytest.mark.parametrize("how", ["rank", "compare"])
    def test_group_order_is_eagers(
        self, rng, forced, reduced, monkeypatch, morsel, how
    ):
        # the small table first: the join engine starts from the large one,
        # and the aggregate above must still meet its groups in eager's
        # order (each reduced row carries its group's first rank)
        monkeypatch.setattr(table_pipeline, "get_morsel_size", lambda: morsel)
        if how == "compare":
            monkeypatch.setattr(row_order, "_RANK_LIMIT", 1)
        fact, da, db = self._tables(rng)
        da = pd.concat([da, da.iloc[:20]], ignore_index=True)  # fan-out
        select = [
            col("grp"),
            col("day").dt.year.alias("year"),
            (col("price") * (1 - col("disc"))).alias("amount"),
        ]
        lazy = (
            da.lazy()
            .join(fact.lazy(), on="a")
            .join(db.lazy(), on="b")
            .select(*select)
            .group_by("grp", "year")
            .agg(col("amount").sum().alias("total"))
        )
        joined = da.merge(fact, on="a").merge(db, on="b")
        joined["year"] = joined["day"].dt.year
        joined["amount"] = joined["price"] * (1 - joined["disc"])
        eager = joined.groupby(["grp", "year"], sort=False, as_index=False).agg(
            total=("amount", "sum")
        )
        got = lazy.collect(use_physical_planner=True)
        tm.assert_frame_equal(got, eager, check_dtype=False)
        tm.assert_frame_equal(
            lazy.head(3).collect(use_physical_planner=True),
            eager.head(3),
            check_dtype=False,
        )
        assert forced
        if how == "rank":
            assert reduced
        else:
            assert not reduced  # no single number for a reduced row to carry

    def test_string_key(self, rng, forced, reduced, monkeypatch):
        from pandas.lazy.physical import (
            string_keys,
        )

        monkeypatch.setattr(string_keys, "CODE_KEYS_MIN_ROWS", 0)
        monkeypatch.setattr(table_pipeline, "get_morsel_size", lambda: 500)
        fact, da, db = self._tables(rng)
        da.loc[3, "name"] = pd.NA
        lazy = (
            self._lazy(fact, da, db)
            .group_by("name", "year")
            .agg(col("net").sum().alias("net"))
        )
        eager = (
            self._joined(fact, da, db)
            .groupby(["name", "year"], as_index=False)
            .agg(net=("net", "sum"))
        )
        self._check(lazy, eager, ["name", "year"])
        assert reduced

    def test_missing_values_are_skipped_as_before(self, rng, forced, reduced):
        fact, da, db = self._tables(rng)
        fact.loc[rng.random(len(fact)) < 0.05, "price"] = np.nan
        # a group whose every value is missing
        fact.loc[fact["a"].isin(da.loc[da["grp"] == 2, "a"]), "price"] = np.nan
        lazy = (
            self._lazy(fact, da, db)
            .group_by("grp")
            .agg(col("amount").sum().alias("total"))
        )
        with pd.option_context("compute.lazy.morsel_pipelines", False):
            plain = lazy.sort("grp").collect(use_physical_planner=True)
        got = lazy.sort("grp").collect(use_physical_planner=True)
        tm.assert_frame_equal(got, plain)
        assert reduced and any(out is None for _, out in reduced)

    def test_integer_sum_stays_exact(self, rng, forced, reduced):
        fact, da, db = self._tables(rng)
        fact["qty"] = fact["qty"].astype("int64") + 2**53
        lazy = (
            self._lazy(fact, da, db, col("qty"))
            .group_by("grp")
            .agg(col("qty").sum().alias("qty"))
        )
        eager = (
            self._joined(fact, da, db)
            .groupby("grp", as_index=False)
            .agg(qty=("qty", "sum"))
        )
        self._check(lazy, eager, ["grp"])

    def test_other_aggregates_are_not_reduced(self, rng, forced, reduced):
        fact, da, db = self._tables(rng)
        lazy = (
            self._lazy(fact, da, db)
            .group_by("grp")
            .agg(col("amount").sum().alias("total"), col("net").mean().alias("avg"))
        )
        eager = (
            self._joined(fact, da, db)
            .groupby("grp", as_index=False)
            .agg(total=("amount", "sum"), avg=("net", "mean"))
        )
        self._check(lazy, eager, ["grp"])
        assert not reduced

    def test_projection_with_a_second_reader_is_not_reduced(self, rng, forced, reduced):
        fact, da, db = self._tables(rng, n=600)
        base = self._lazy(fact, da, db)
        sums = base.group_by("grp").agg(col("amount").sum().alias("total"))
        lazy = base.join(sums, on="grp").select(col("grp"), col("amount"), col("total"))
        j = self._joined(fact, da, db)
        eager = j[["grp", "amount"]].merge(
            j.groupby("grp", as_index=False).agg(total=("amount", "sum")), on="grp"
        )
        got = lazy.collect(order="relaxed", use_physical_planner=True)
        tm.assert_frame_equal(_sorted(got), _sorted(eager), check_dtype=False)

    def test_no_surviving_rows(self, rng, forced, reduced):
        fact, da, db = self._tables(rng, n=300)
        lazy = (
            fact.lazy()
            .join(da.lazy().filter(col("w") > 5.0), on="a")
            .join(db.lazy(), on="b")
            .select(col("grp"), (col("price") * col("cost")).alias("amount"))
            .group_by("grp")
            .agg(col("amount").sum().alias("total"))
            .sort("grp")
        )
        got = lazy.collect(use_physical_planner=True)
        assert len(got) == 0
        assert list(got.columns) == ["grp", "total"]

    def test_same_result_on_every_run(self, rng, forced, reduced, monkeypatch):
        monkeypatch.setattr(table_pipeline, "get_morsel_size", lambda: 64)
        fact, da, db = self._tables(rng, n=20_000)
        lazy = (
            self._lazy(fact, da, db)
            .group_by("grp", "year")
            .agg(col("net").sum().alias("net"))
            .sort("grp", "year")
        )
        first = lazy.collect(use_physical_planner=True)
        for _ in range(8):
            again = lazy.collect(use_physical_planner=True)
            assert again["net"].tolist() == first["net"].tolist()


class TestInputThreads:
    """Inputs of a multi-input sink get threads only when they do real work
    over many rows."""

    def _run(self, monkeypatch, floor):
        from pandas.lazy.engine import pipeline

        monkeypatch.setattr(pipeline, "_CONCURRENT_INPUT_MIN_ROWS", floor)
        submitted = []
        pool = pipeline._inputs_pool()
        orig = pool.submit

        def spy(fn, *args):
            submitted.append(args)
            return orig(fn, *args)

        monkeypatch.setattr(pool, "submit", spy)
        left = pd.DataFrame({"k": np.arange(400) % 50, "v": np.arange(400.0)})
        right = pd.DataFrame({"k": np.arange(50), "w": np.arange(50.0)})
        lazy = (
            left.lazy()
            .filter(col("v") > 10)
            .group_by("k")
            .agg(col("v").sum().alias("v"))
            .join(
                right.lazy()
                .filter(col("w") < 45)
                .group_by("k")
                .agg(col("w").sum().alias("w")),
                on="k",
            )
            .sort("k")
        )
        got = lazy.collect(use_physical_planner=True)
        want = (
            left[left["v"] > 10]
            .groupby("k", as_index=False)["v"]
            .sum()
            .merge(right[right["w"] < 45].groupby("k", as_index=False)["w"].sum())
            .sort_values("k")
            .reset_index(drop=True)
        )
        tm.assert_frame_equal(got.reset_index(drop=True), want, check_dtype=False)
        return submitted

    def test_small_inputs_run_on_the_caller(self, monkeypatch):
        assert not self._run(monkeypatch, 100_000)

    def test_inputs_with_work_get_threads(self, monkeypatch):
        assert self._run(monkeypatch, 0)


# ---------------------------------------------------------------------------
# Membership lookups (a build side nothing reads a column of)
# ---------------------------------------------------------------------------


class TestMemberLookups:
    def _probe(self, lookup, keys, sel, lo, count):
        out_sel = np.empty(len(keys), dtype=np.intp)
        out_pos = np.empty(len(keys), dtype=np.intp)
        out_right = np.empty(len(keys), dtype=np.intp)
        m = lookup.probe(keys, sel, lo, count, out_sel, out_pos, out_right)
        return out_sel[:m].tolist(), out_pos[:m].tolist()

    @pytest.mark.parametrize("pieces", [False, True])
    @pytest.mark.parametrize("span", [500, 3_000_000])
    def test_probe_matches_dense(self, rng, pieces, span):
        build = np.ascontiguousarray(
            rng.choice(span, 300, replace=False) - 40, dtype=np.int64
        )
        if pieces:
            cuts = [0, 0, 7, 150, 150, 300]
            parts = [build[a:b] for a, b in itertools.pairwise(cuts)]
            lookup = key_lookup.Lookup.member_of(parts)
        else:
            lookup = key_lookup.Lookup(build, member=True)
        assert lookup.kind == "member" and lookup.unique and lookup.n == 300
        present = set(build.tolist())
        keys = rng.integers(-60, span + 20, 2000)
        keys[::3] = rng.choice(build, len(keys[::3]))
        for sel, lo, count in _sels(rng, 2000):
            live = _live(sel, lo, count)
            want = [
                (row, i) for i, row in enumerate(live.tolist()) if keys[row] in present
            ]
            got_sel, got_pos = self._probe(lookup, keys, sel, lo, count)
            assert list(zip(got_sel, got_pos, strict=True)) == want
        lookup.release()

    def test_repeated_key_is_not_a_member_lookup(self):
        build = np.array([5, 9, 5, 2], dtype=np.int64)
        lookup = key_lookup.Lookup(build, member=True)
        assert lookup.kind == "multi" and not lookup.unique
        assert key_lookup.Lookup.member_of([build[:2], build[2:]]) is None

    def test_wide_span_and_empty_decline(self, monkeypatch):
        from pandas.lazy.backends.numpy import join as nj

        monkeypatch.setattr(key_lookup, "_DENSE_MIN_SLOTS", 0)
        monkeypatch.setattr(nj, "_DENSE_JOIN_SLOTS_PER_ROW", 0)
        build = np.array([1, 10**12], dtype=np.int64)
        assert key_lookup.Lookup.member_of([build]) is None
        assert key_lookup.Lookup(build, member=True).kind == "unique"
        assert key_lookup.Lookup.member_of([build[:0]]) is None
        assert key_lookup.Lookup(build[:0], member=True).kind == "empty"

    def test_extreme_keys(self):
        lo, hi = np.iinfo(np.int64).min, np.iinfo(np.int64).max
        assert lm.member_table([np.array([lo, hi], dtype=np.int64)], 1 << 20) is None
        table, kmin = lm.member_table([np.array([hi - 2, hi], dtype=np.int64)], 8)
        assert kmin == hi - 2 and table.tolist() == [1, 0, 1]
        with pytest.raises(ValueError, match="no keys"):
            lm.member_table([], 8)

    def test_build_range_kernel(self, rng):
        keys = np.ascontiguousarray(rng.choice(1000, 400, replace=False)) + 7
        table = np.full(1000, 9, dtype=np.uint8)
        assert not lm.member_build_range(keys[:200], 7, 0, 600, table)
        assert not lm.member_build_range(keys[:200], 7, 600, 1000, table)
        assert not lm.member_build_range(keys[200:], 7, 0, 1000, table, False)
        want = np.zeros(1000, dtype=np.uint8)
        want[keys - 7] = 1
        tm.assert_numpy_array_equal(table, want)
        assert lm.member_build_range(keys[:1], 7, 0, 1000, table, False)
        with pytest.raises(ValueError, match="outside"):
            lm.member_build_range(keys, 7, 0, 1001, table)

    @pytest.mark.parametrize("member", [True, False])
    def test_chain_under_an_aggregate(self, rng, forced, monkeypatch, member):
        # the aggregate reads the fact's columns only: both dimensions
        # just filter, the one with repeated keys still fans out
        monkeypatch.setattr(key_lookup, "_MEMBER_LOOKUPS", member)
        n = 3000
        fact = pd.DataFrame(
            {
                "a": rng.integers(0, 200, n),
                "b": rng.integers(0, 60, n),
                "g": rng.integers(0, 7, n),
                "v": rng.integers(0, 100, n),
            }
        )
        da = pd.DataFrame({"a": rng.permutation(260)[:150], "x": rng.random(150)})
        db = pd.DataFrame({"b": rng.integers(0, 80, 90), "y": rng.integers(0, 5, 90)})
        lazy = (
            fact.lazy()
            .join(da.lazy().filter(col("x") > 0.2), on="a")
            .join(db.lazy().filter(col("y") != 2), on="b")
            .group_by("g")
            .agg(col("v").sum().alias("s"), col("v").count().alias("n"))
        )
        joined = fact.merge(da[da["x"] > 0.2], on="a").merge(db[db["y"] != 2], on="b")
        eager = joined.groupby("g", sort=False).agg(s=("v", "sum"), n=("v", "count"))
        _same_rows(lazy, eager.reset_index())
        assert forced
        kinds = sorted(
            e.child.lookup.kind for root in forced for e in root.edges if e.child.lookup
        )
        assert kinds == (["member", "multi"] if member else ["dense", "multi"])

    def test_aggregate_names_the_chain_outputs(self, rng, monkeypatch):
        from pandas.lazy.physical.join.chain import PhysicalJoinChain
        from pandas.lazy.planning import (
            join_chains,
            planner,
        )

        fact = pd.DataFrame({"a": rng.integers(0, 9, 50), "v": rng.random(50)})
        da = pd.DataFrame({"a": np.arange(9), "x": rng.random(9)})
        db = pd.DataFrame({"a": np.arange(9), "y": rng.random(9)})
        query = (
            fact.lazy()
            .join(da.lazy(), on="a")
            .join(db.lazy(), on="a")
            .group_by("a")
            .agg(col("x").sum().alias("s"))
        )

        def outputs():
            plan = planner.PhysicalPlanner().plan(query._get_optimized_plan())
            found, stack = [], [plan]
            while stack:
                node = stack.pop()
                stack.extend(node.children())
                if isinstance(node, PhysicalJoinChain):
                    found.append(node.outputs)
            return found

        assert outputs() == [frozenset({"a", "x"})]
        monkeypatch.setattr(join_chains, "_AGGREGATE_CHAIN_OUTPUTS", False)
        assert outputs() == [None]


class TestRankOrder:
    """The sort that puts a join result back in the written order."""

    @pytest.mark.parametrize("n", [0, 1, 2, 1000, 5000])
    @pytest.mark.parametrize("high", [1, 3, 1000, 2**40, 2**61])
    @pytest.mark.parametrize("threads", [1, 4])
    def test_is_the_stable_argsort(self, n, high, threads, monkeypatch):
        monkeypatch.setattr(row_order, "_RANK_SORT_PARALLEL_MIN_ROWS", 0)
        monkeypatch.setattr(row_order, "_RANK_BUCKET_ROWS", 64)
        rng = np.random.default_rng(n + high % 97)
        rank = rng.integers(0, high, n)
        if n > 10:
            # most ranks in a narrow band, a few far away
            rank[: n // 10] += high
        with pd.option_context("compute.lazy.threads", threads):
            order = row_order._rank_order(rank)
        tm.assert_numpy_array_equal(
            np.asarray(order, dtype=np.int64),
            np.argsort(rank, kind="stable").astype(np.int64),
        )

    def test_equal_ranks_everywhere(self, monkeypatch):
        monkeypatch.setattr(row_order, "_RANK_SORT_PARALLEL_MIN_ROWS", 0)
        rank = np.full(3000, 7, dtype=np.int64)
        with pd.option_context("compute.lazy.threads", 4):
            order = row_order._rank_order(rank)
        tm.assert_numpy_array_equal(
            np.asarray(order, dtype=np.int64), np.arange(3000, dtype=np.int64)
        )

    @pytest.mark.parametrize("n", [2, 7, 1000, 6000])
    @pytest.mark.parametrize(
        "highs",
        [
            (2**21, 2**24, 2**26),  # one number per narrow band of ranks
            (2**40, 2**41, 50),  # the first column alone leads
            (2**61, 2**61, 2**61),  # nothing fits together
            (3, 2**61, 2**61, 4),
            (1, 2**45, 2**45),
        ],
    )
    @pytest.mark.parametrize("threads", [1, 4])
    @pytest.mark.parametrize("ties", [False, True])
    def test_columns_order_is_lexsort(self, n, highs, threads, ties, monkeypatch):
        monkeypatch.setattr(row_order, "_RANK_SORT_PARALLEL_MIN_ROWS", 0)
        monkeypatch.setattr(row_order, "_RANK_BUCKET_ROWS", 64)
        rng = np.random.default_rng(n + len(highs))
        columns = [rng.integers(0, high, n) for high in highs]
        if ties:
            # few distinct values per column, far apart
            columns = [
                (rng.integers(0, 3, n) * (high // 3)).astype(np.int64) for high in highs
            ]
        with pd.option_context("compute.lazy.threads", threads):
            order = row_order._columns_order(columns)
        tm.assert_numpy_array_equal(
            np.asarray(order, dtype=np.int64),
            np.lexsort(columns[::-1]).astype(np.int64),
        )


class TestParallelHashBuild:
    """The hash table built region by region is the serial build's."""

    @staticmethod
    def _matches(table, key):
        slots, counts, offsets, group_rows = table
        mask = len(slots) // 2 - 1
        h = (int(key) & (2**64 - 1)) * 0x9E3779B97F4A7C15 & (2**64 - 1)
        h ^= h >> 32
        j = h & mask
        while True:
            g = slots[2 * j + 1]
            if g == -1:
                return ()
            if slots[2 * j] == key:
                if counts is None:
                    return (int(g),)
                return tuple(group_rows[offsets[g] : offsets[g] + counts[g]].tolist())
            j = (j + 1) & mask

    @pytest.mark.parametrize("n", [1, 2, 10, 1000, 20_000])
    @pytest.mark.parametrize(
        "kind", ["unique", "repeats", "few_keys", "one_key", "around_minus_one"]
    )
    @pytest.mark.parametrize("region_slots", [8, 64, 1 << 15])
    @pytest.mark.parametrize("threads", [2, 4])
    def test_same_lookups_as_serial(self, n, kind, region_slots, threads, monkeypatch):
        from pandas._libs import lazy_join

        monkeypatch.setattr(key_lookup, "_PARALLEL_HASH_BUILD_MIN_KEYS", 0)
        monkeypatch.setattr(key_lookup, "_HASH_REGION_SLOTS", region_slots)
        rng = np.random.default_rng(n + region_slots)
        if kind == "unique":
            keys = rng.permutation(n * 7)[:n].astype(np.int64) * 3 - n
        elif kind == "repeats":
            keys = rng.integers(0, max(1, n // 3), n)
        elif kind == "few_keys":
            keys = rng.integers(0, 5, n) * 10**12
        elif kind == "one_key":
            keys = np.full(n, -1, dtype=np.int64)
        else:
            keys = rng.integers(-3, 3, n)
        keys = np.ascontiguousarray(keys, dtype=np.int64)
        with pd.option_context("compute.lazy.threads", threads):
            built = key_lookup.hash_build(keys)
        slots, _, counts, offsets, group_rows = lazy_join.build_join_table_i8(keys)
        serial = (slots, counts, offsets, group_rows)
        assert (built[1] is None) == (len(counts) == n)
        if built[1] is not None:
            assert len(built[1]) == len(counts)
            assert int(built[1].sum()) == n
        probes = np.concatenate([keys[:500], keys[-500:], np.arange(-4, 5)])
        for key in np.unique(probes).tolist():
            assert self._matches(built, key) == self._matches(serial, key)


class TestMorselRows:
    def test_default_grows_with_threads(self):
        from pandas.lazy import cost
        from pandas.lazy.engine.morsel import table_pipeline

        with pd.option_context("compute.lazy.threads", 4):
            assert table_pipeline._morsel_rows(10**9) == cost.MORSEL_SIZE
        with pd.option_context("compute.lazy.threads", 8):
            assert table_pipeline._morsel_rows(10**9) == 4 * cost.MORSEL_SIZE
        with pd.option_context("compute.lazy.threads", 16):
            assert table_pipeline._morsel_rows(10**9) == 8 * cost.MORSEL_SIZE
            # a table that has fewer gets one for each thread
            assert table_pipeline._morsel_rows(3_200_000) == 200_000
            assert table_pipeline._morsel_rows(1000) == cost.MORSEL_SIZE

    def test_a_set_size_is_kept(self):
        from pandas.lazy.engine.morsel import table_pipeline

        with pd.option_context(
            "compute.lazy.threads", 16, "compute.lazy.morsel_size", 50_000
        ):
            assert table_pipeline._morsel_rows(10**6) == 50_000
