"""A filter several consumers share hands over its kept rows
(``PhysicalFusedPipeline.shared_selection``), and the kernels behind it."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col
from pandas.lazy.ir import (
    Call,
    FieldRef,
)
from pandas.lazy.physical import (
    fused,
    range_mask,
)
from pandas.lazy.physical.groupby import (
    aggregate as gb,
    gates as gb_gates,
)
from pandas.lazy.physical.join.composite import SelectedArrays
from pandas.lazy.planning import (
    group_filters,
    join_chains,
)

OPS = {
    "less": np.less,
    "less_equal": np.less_equal,
    "greater": np.greater,
    "greater_equal": np.greater_equal,
    "equal": np.equal,
    "not_equal": np.not_equal,
}


@pytest.fixture
def rng():
    return np.random.default_rng(21)


@pytest.fixture
def small(monkeypatch):
    """The large-input paths on test-sized data."""
    monkeypatch.setattr(fused, "_CHAIN_SELECTION_MIN_ROWS", 0)
    monkeypatch.setattr(range_mask, "_COMPARE_ROWS_MIN_ROWS", 0)
    monkeypatch.setattr(gb_gates, "PARALLEL_GROUPBY_MIN_ROWS", 0)
    monkeypatch.setattr(gb_gates, "PARALLEL_GROUPBY_MIN_RATIO", 0.0)


def _compare(a, b, op):
    node = Call(op, (FieldRef("a"), FieldRef("b")))
    return range_mask.compare_rows({"a": a, "b": b}, node)


class TestCompareRows:
    @pytest.mark.parametrize("op", list(OPS))
    @pytest.mark.parametrize("parallel", [False, True])
    def test_int64(self, op, parallel, rng, monkeypatch):
        monkeypatch.setattr(range_mask, "_COMPARE_ROWS_MIN_ROWS", 0)
        if parallel:
            monkeypatch.setattr(range_mask, "_PARALLEL_RANGE_MIN_ROWS", 0)
        a = rng.integers(-5, 5, 20_011)
        b = rng.integers(-5, 5, 20_011)
        got = _compare(a, b, op)
        tm.assert_numpy_array_equal(got, np.flatnonzero(OPS[op](a, b)))
        assert got.dtype == np.intp

    @pytest.mark.parametrize("op", list(OPS))
    @pytest.mark.parametrize("unit", ["M8[us]", "M8[D]", "m8[ns]"])
    def test_nat_compares_as_numpy(self, op, unit, rng, monkeypatch):
        monkeypatch.setattr(range_mask, "_COMPARE_ROWS_MIN_ROWS", 0)
        monkeypatch.setattr(range_mask, "_PARALLEL_RANGE_MIN_ROWS", 0)
        a = rng.integers(0, 6, 9_001).astype(unit)
        b = rng.integers(0, 6, 9_001).astype(unit)
        a[rng.random(9_001) < 0.2] = np.array("NaT", dtype=unit)
        b[rng.random(9_001) < 0.2] = np.array("NaT", dtype=unit)
        got = _compare(a, b, op)
        tm.assert_numpy_array_equal(got, np.flatnonzero(OPS[op](a, b)))

    @pytest.mark.parametrize("n", [0, 1, 4095, 4096, 4097, 8193])
    def test_chunk_edges(self, n, monkeypatch):
        monkeypatch.setattr(range_mask, "_COMPARE_ROWS_MIN_ROWS", 0)
        a = np.arange(n, dtype=np.int64)
        b = np.full(n, n // 2, dtype=np.int64)
        tm.assert_numpy_array_equal(_compare(a, b, "greater"), np.flatnonzero(a > b))
        tm.assert_numpy_array_equal(
            _compare(a, a, "equal"), np.arange(n, dtype=np.intp)
        )
        assert len(_compare(a, a, "less")) == 0

    def test_other_shapes_decline(self, monkeypatch):
        monkeypatch.setattr(range_mask, "_COMPARE_ROWS_MIN_ROWS", 0)
        a = np.arange(10, dtype=np.int64)
        assert _compare(a, a.astype(np.float64), "less") is None
        assert _compare(a, a.astype(np.int32), "less") is None
        assert _compare(a.astype("M8[s]"), a.astype("M8[ms]"), "less") is None
        assert _compare(a[::2], a[::2], "less") is None  # not contiguous
        node = Call("add", (FieldRef("a"), FieldRef("b")))
        assert range_mask.compare_rows({"a": a, "b": a}, node) is None
        monkeypatch.setattr(range_mask, "_COMPARE_ROWS_MIN_ROWS", 100)
        assert _compare(a, a, "less") is None  # small input

    def test_kernel_checks_bounds(self):
        from pandas._libs.lazy_fused_agg import (
            compare_count_i8,
            compare_rows_i8,
        )

        a = np.arange(10, dtype=np.int64)
        with pytest.raises(ValueError, match="agree"):
            compare_count_i8(a, a[:5], 0, 10, 0, False)
        with pytest.raises(ValueError, match="agree"):
            compare_count_i8(a, a, 0, 11, 0, False)
        out = np.empty(3, dtype=np.intp)
        with pytest.raises(ValueError, match="too short"):
            compare_rows_i8(a, a, 0, 10, 4, False, out, 0)


class TestRunKernels:
    def test_run_starts(self, rng):
        from pandas._libs.lazy_groupby import sorted_run_starts_i8

        keys = np.sort(rng.integers(0, 300, 2_000))
        out = np.empty(len(keys), dtype=np.int64)
        m = sorted_run_starts_i8(keys, out)
        expected = np.flatnonzero(np.concatenate(([True], keys[1:] != keys[:-1])))
        tm.assert_numpy_array_equal(out[:m], expected)
        keys[1_500] = -1
        assert sorted_run_starts_i8(keys, out) == -1
        assert sorted_run_starts_i8(keys[:0], out) == 0
        assert sorted_run_starts_i8(keys[:1], out) == 1

    @pytest.mark.parametrize("longest", [1, 3, 4, 5, 8, 9, 40])
    @pytest.mark.parametrize("distinct", [1, 2, 3, 50])
    def test_runs_nunique(self, longest, distinct, rng):
        from pandas._libs.lazy_groupby import runs_nunique_i8

        lengths = rng.integers(1, longest + 1, 500)
        starts = np.concatenate(([0], np.cumsum(lengths)[:-1])).astype(np.int64)
        vals = rng.integers(0, distinct, int(lengths.sum()))
        out = np.empty(len(starts), dtype=np.int64)
        runs_nunique_i8(vals, starts, out)
        ends = np.append(starts[1:], len(vals))
        expected = [
            len(set(vals[lo:hi].tolist())) for lo, hi in zip(starts, ends, strict=True)
        ]
        assert out.tolist() == expected

    def test_runs_nunique_short_input(self):
        # runs within 8 values of the end take the general path
        from pandas._libs.lazy_groupby import runs_nunique_i8

        vals = np.array([3, 3, 4, 3, 5, 5], dtype=np.int64)
        out = np.empty(3, dtype=np.int64)
        runs_nunique_i8(vals, np.array([0, 2, 4], dtype=np.int64), out)
        assert out.tolist() == [1, 2, 1]


class TestSortedKeyRows:
    @pytest.mark.parametrize("func", ["nunique", "sum", "count", "mean", "min", "max"])
    @pytest.mark.parametrize("kept", [0.05, 0.6, 1.0])
    def test_matches_gathered_columns(self, func, kept, rng, small):
        n = 6_000
        key = np.sort(rng.integers(0, 900, n))
        arrays = {"k": key, "v": rng.integers(0, 4, n)}
        rows = np.flatnonzero(rng.random(n) < kept)
        spec = [("out", "v", func)]
        got = gb._sorted_key_aggs(arrays, ["k"], spec, rows=rows)
        gathered = {name: arr[rows] for name, arr in arrays.items()}
        expected = gb._sorted_key_aggs(gathered, ["k"], spec)
        assert got is not None and expected is not None
        tm.assert_numpy_array_equal(got[0]["out"], expected[0]["out"])
        # representatives are rows of the unfiltered columns
        tm.assert_numpy_array_equal(got[1], rows[expected[1]])

    def test_unsorted_key_declines_or_agrees(self, rng, small):
        n = 4_000
        key = rng.integers(0, 50, n)
        arrays = {"k": key, "v": rng.integers(0, 4, n)}
        rows = np.flatnonzero(rng.random(n) < 0.5)
        assert (
            gb._sorted_key_aggs(arrays, ["k"], [("o", "v", "sum")], rows=rows) is None
        )
        # sorted at the kept rows only: still one run per key
        rows = np.flatnonzero(key == 7)
        got = gb._sorted_key_aggs(arrays, ["k"], [("o", "v", "sum")], rows=rows)
        if got is not None:
            assert got[0]["o"].tolist() == [int(arrays["v"][rows].sum())]

    def test_no_rows(self, small):
        arrays = {"k": np.arange(10), "v": np.arange(10)}
        rows = np.empty(0, dtype=np.intp)
        assert (
            gb._sorted_key_aggs(arrays, ["k"], [("o", "v", "sum")], rows=rows) is None
        )


class TestMaskedRunSums:
    """Counts and int sums / means by a sorted key under a filter's mask,
    read in place (``_masked_run_sums``), equal the gathered rows' path."""

    @pytest.mark.parametrize(
        "spec",
        [
            [("c", "v", "count")],
            [("c", "v", "count"), ("m", "v", "mean")],
            [("s", "v", "sum"), ("c", "k", "count")],
        ],
    )
    @pytest.mark.parametrize("kept", [0.02, 0.6, 1.0])
    @pytest.mark.parametrize("key_dtype", ["int64", "int32", "uint8"])
    def test_matches_gathered_rows(self, spec, kept, key_dtype, rng, small):
        from pandas.lazy.physical.groupby import sorted_keys as gs

        n = 6_000
        key = np.sort(rng.integers(0, 200, n)).astype(key_dtype)
        arrays = {"k": key, "v": rng.integers(-5, 40, n).astype(np.int64)}
        mask = rng.random(n) < kept
        got = gs._masked_run_sums(arrays, "k", spec, mask)
        rows = np.flatnonzero(mask)
        expected = gb._sorted_key_aggs(arrays, ["k"], spec, rows=rows)
        assert got is not None and expected is not None
        for name in got[0]:
            tm.assert_numpy_array_equal(got[0][name], expected[0][name])
        tm.assert_numpy_array_equal(got[1], expected[1].astype(np.int64))

    def test_declines(self, rng, small):
        from pandas.lazy.physical.groupby import sorted_keys as gs

        n = 2_000
        key = np.sort(rng.integers(0, 50, n))
        mask = rng.random(n) < 0.5
        floats = {"k": key, "v": rng.random(n)}
        # a float column: its NaN would not be counted
        assert gs._masked_run_sums(floats, "k", [("c", "v", "count")], mask) is None
        ints = {"k": key, "v": np.arange(n), "w": np.arange(n)}
        two_sums = [("a", "v", "sum"), ("b", "w", "sum")]
        assert gs._masked_run_sums(ints, "k", two_sums, mask) is None
        # the key steps down at a kept row
        unsorted = {"k": key[::-1].copy(), "v": np.arange(n)}
        assert gs._masked_run_sums(unsorted, "k", [("s", "v", "sum")], mask) is None
        # nothing kept
        none = np.zeros(n, dtype=bool)
        assert gs._masked_run_sums(ints, "k", [("s", "v", "sum")], none) is None

    def test_kernel_bounds(self):
        from pandas._libs.lazy_groupby import masked_run_sums

        key = np.array([1, 1, 2, 3], dtype=np.int64)
        mask = np.array([1, 0, 1, 1], dtype=np.uint8)
        values = np.array([5, 6, 7, 8], dtype=np.int64)
        out = [np.empty(3, dtype=np.int64) for _ in range(3)]
        assert masked_run_sums(key, mask, values, 0, 4, *out) == 3
        assert [o.tolist() for o in out] == [[0, 2, 3], [1, 1, 1], [5, 7, 8]]
        # more runs than room
        small_out = [np.empty(2, dtype=np.int64) for _ in range(3)]
        assert masked_run_sums(key, mask, values, 0, 4, *small_out) == -1
        with pytest.raises(ValueError, match="outside"):
            masked_run_sums(key, mask[:2], values, 0, 4, *out)


def _frames(rng, n=5_000):
    line = pd.DataFrame(
        {
            "order": np.sort(rng.integers(0, 1_200, n)),
            "supp": rng.integers(0, 6, n),
            "commit": rng.integers(0, 30, n).astype("M8[D]").astype("M8[us]"),
            "receipt": rng.integers(0, 30, n).astype("M8[D]").astype("M8[us]"),
            "qty": rng.integers(1, 50, n),
        }
    )
    supplier = pd.DataFrame({"supp": np.arange(6), "name": list("abcdef")})
    return line, supplier


def _collect(query):
    return query.collect(use_physical_planner=True)


def _shared_pipelines(query):
    from pandas.lazy.planning.planner import PhysicalPlanner

    p = PhysicalPlanner()
    p.plan(query._get_optimized_plan())
    return [
        w.inner
        for w in getattr(p, "_shared_wrappers", {}).values()
        if isinstance(w.inner, fused.PhysicalFusedPipeline)
    ]


class TestSharedFilter:
    def _late(self, line, *names):
        late = line.lazy().filter(col("receipt") > col("commit"))
        return late.select(*names)

    def _query(self, line, supplier):
        late = self._late(line, "order", "supp")
        counts = late.group_by("order").agg(col("supp").n_unique().alias("n"))
        return (
            late.join(counts.filter(col("n") == 1), on="order")
            .join(supplier.lazy(), on="supp")
            .group_by("name")
            .agg(col("order").count().alias("waits"))
        )

    def _expected(self, line, supplier):
        late = line[line["receipt"] > line["commit"]][["order", "supp"]]
        counts = late.groupby("order", sort=False).agg(n=("supp", "nunique"))
        counts = counts.reset_index()
        out = late.merge(counts[counts["n"] == 1], on="order").merge(
            supplier, on="supp"
        )
        out = out.groupby("name", sort=False).agg(waits=("order", "count"))
        return out.reset_index()

    @staticmethod
    def _same(got, expected, by):
        tm.assert_frame_equal(
            got[list(expected.columns)].sort_values(by).reset_index(drop=True),
            expected.sort_values(by).reset_index(drop=True),
            check_dtype=False,
        )

    def test_plan_marks_the_shared_filter(self, rng):
        line, supplier = _frames(rng)
        shared = _shared_pipelines(self._query(line, supplier))
        assert shared and all(p.chain_selection and p.shared_selection for p in shared)

    @pytest.mark.parametrize("enabled", [True, False])
    def test_join_and_aggregate_consumers(self, enabled, rng, small, monkeypatch):
        monkeypatch.setattr(join_chains, "_SHARED_SELECTION", enabled)
        line, supplier = _frames(rng)
        got = _collect(self._query(line, supplier))
        assert len(got)
        self._same(got, self._expected(line, supplier), ["name"])

    def test_aggregate_reads_rows_in_place(self, rng, small, monkeypatch):
        line, supplier = _frames(rng)
        seen = []
        original = gb._sorted_key_aggs

        def spy(arrays, group_cols, agg_specs, rows=None):
            seen.append((type(arrays), rows is not None))
            return original(arrays, group_cols, agg_specs, rows=rows)

        monkeypatch.setattr(gb, "_sorted_key_aggs", spy)
        # (the filter on the count stays above the aggregate)
        monkeypatch.setattr(group_filters, "_GROUP_FILTERS", False)
        _collect(self._query(line, supplier))
        assert (SelectedArrays, True) in seen

    def test_filtered_aggregate_reads_rows_in_place(self, rng, small, monkeypatch):
        # the filter on the count runs inside the aggregate, which reads
        # the shared filter's rows in place and writes the kept keys only
        line, supplier = _frames(rng)
        seen = []
        original = gb._sorted_key_having

        def spy(key, vals, rows, op, bound, with_counts):
            got = original(key, vals, rows, op, bound, with_counts)
            seen.append((rows is not None, with_counts, got is not None))
            return got

        monkeypatch.setattr(gb, "_sorted_key_having", spy)
        got = _collect(self._query(line, supplier))
        assert seen == [(True, False, True)]
        self._same(got, self._expected(line, supplier), ["name"])

    @pytest.mark.parametrize("func", ["sum", "n_unique", "max", "median"])
    @pytest.mark.parametrize("key", ["order", "supp"])
    def test_aggregate_shapes(self, func, key, rng, small):
        # sorted and unsorted keys, kernels with and without a rows path
        line, _ = _frames(rng)
        late = self._late(line, "order", "supp", "qty")
        agg = late.group_by(key).agg(getattr(col("qty"), func)().alias("v"))
        got = _collect(late.join(agg, on=key))
        kept = line[line["receipt"] > line["commit"]][["order", "supp", "qty"]]
        how = "nunique" if func == "n_unique" else func
        ref = kept.groupby(key, sort=False).agg(v=("qty", how)).reset_index()
        self._same(got, kept.merge(ref, on=key), ["order", "supp", "qty", "v"])

    def test_consumers_without_selections_get_columns(self, rng, small, monkeypatch):
        # a sort and a concat read the shared filter as columns, gathered
        # once for both
        line, _ = _frames(rng)
        gathers = []
        original = SelectedArrays.materialize

        def spy(self):
            gathers.append(1)
            return original(self)

        monkeypatch.setattr(SelectedArrays, "materialize", spy)
        late = self._late(line, "order", "supp")
        top = late.sort("supp", "order").head(7)
        got = _collect(pd.lazy.concat([top, late]))
        kept = line[line["receipt"] > line["commit"]][["order", "supp"]]
        expected = pd.concat([kept.sort_values(["supp", "order"]).head(7), kept])
        tm.assert_frame_equal(
            got.reset_index(drop=True), expected.reset_index(drop=True)
        )
        assert len(gathers) == 1

    @pytest.mark.parametrize("shift", [-100, 100])
    def test_filter_keeps_nothing_or_everything(self, shift, rng, small):
        line, supplier = _frames(rng)
        moved = line.assign(receipt=line["commit"] + pd.Timedelta(days=shift))
        got = _collect(self._query(moved, supplier))
        self._same(got, self._expected(moved, supplier), ["name"])
