"""Larger-than-memory joins and group-bys: a join chain whose largest table
streams through it batch by batch (pandas/lazy/physical/join_stream.py), the
sorts that check for ties in place of a kept row order, and the group-by
that makes its held rows into partial tables part by part
(pandas/lazy/physical/groupby_stream.py)."""

import warnings

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    lit,
    scan,
)
from pandas.lazy.backends.budget import (
    MemoryBudget,
    MemoryBudgetWarning,
    parse_size,
)
from pandas.lazy.engine import pipeline
from pandas.lazy.engine.morsel import jointree
from pandas.lazy.physical import (
    groupby_stream,
    join_stream,
)

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")


@pytest.fixture(scope="module")
def star(tmp_path_factory):
    rng = np.random.default_rng(3)
    n = 300_000
    fact = pd.DataFrame(
        {
            "a": rng.integers(0, 2_000, n),
            "b": rng.integers(0, 60, n),
            "c": rng.integers(0, 30, n),
            "v": rng.standard_normal(n),
            "q": rng.integers(0, 50, n),
            "one": np.ones(n, dtype=np.int64),
            "note": pd.array(rng.choice(["x", "yy", "zzz"], n), dtype="str"),
        }
    )
    da = pd.DataFrame(
        {"a": rng.permutation(2_400)[:1_800], "x": rng.standard_normal(1_800)}
    )
    db = pd.DataFrame(
        {
            "b": np.arange(60),
            "name": pd.array([f"name {i % 25}" for i in range(60)], dtype="str"),
            "y": rng.integers(0, 5, 60),
        }
    )
    dc = pd.DataFrame({"c": np.arange(30), "z": rng.standard_normal(30)})
    folder = tmp_path_factory.mktemp("star")
    frames = {"fact": fact, "da": da, "db": db, "dc": dc}
    paths = {}
    for name, frame in frames.items():
        out = folder / f"{name}.parquet"
        pq.write_table(
            pa.Table.from_pandas(frame, preserve_index=False),
            out,
            row_group_size=20_000,
        )
        paths[name] = str(out)
    return frames, paths


@pytest.fixture
def streamed(monkeypatch):
    """The number of batches each streamed chain ran."""
    counts = []
    chain_batches = join_stream.chain_batches

    def counted(*args, **kwargs):
        counts.append(0)
        for part in chain_batches(*args, **kwargs):
            counts[-1] += 1
            yield part

    monkeypatch.setattr(join_stream, "chain_batches", counted)
    return counts


@pytest.fixture
def reruns(monkeypatch):
    """How often a sort found ties and the query ran again."""
    calls = []
    keep = pipeline._keep_orders

    def counted(plan):
        calls.append(plan)
        keep(plan)

    monkeypatch.setattr(pipeline, "_keep_orders", counted)
    return calls


def _check(query, star, budget="4MB", **kwargs):
    """``query`` over the files under ``budget`` equals it over the frames
    in memory; the budget, for its counters."""
    frames, paths = star
    expected = query(**{k: f.lazy() for k, f in frames.items()}).collect(**kwargs)
    memory = MemoryBudget(parse_size(budget))
    got = query(**{k: scan(p) for k, p in paths.items()}).collect(
        memory_budget=memory, **kwargs
    )
    tm.assert_frame_equal(got, expected, check_exact=False, rtol=1e-9)
    return memory


def _chain(fact, da, db, dc):
    return (
        fact.filter(col("q") < 40)
        .join(da, on="a")
        .join(db, on="b")
        .join(dc.filter(col("z") < 1.0), on="c")
    )


class TestStreamedChain:
    def test_group_by_over_the_chain(self, star, streamed):
        def query(fact, da, db, dc):
            return (
                _chain(fact, da, db, dc)
                .group_by("name", "y")
                .agg(col("v").sum().alias("vs"), col("x").count().alias("n"))
                .sort("name", "y")
            )

        _check(query, star)
        assert streamed and streamed[0] > 1

    def test_computed_columns(self, star, streamed):
        def query(fact, da, db, dc):
            return (
                _chain(fact, da, db, dc)
                .with_columns((col("v") * col("x") + col("z")).alias("w"))
                .group_by("y")
                .agg(col("w").sum().alias("ws"), col("w").count().alias("n"))
                .sort("y")
            )

        _check(query, star)
        assert streamed and streamed[0] > 1

    def test_text_of_the_streamed_table(self, star, streamed):
        def query(fact, da, db, dc):
            return (
                _chain(fact, da, db, dc)
                .group_by("note", "name")
                .agg(col("q").sum().alias("qs"))
                .sort("note", "name")
            )

        _check(query, star)
        assert streamed and streamed[0] > 1

    def test_whole_budget_reads_whole(self, star, streamed):
        def query(fact, da, db, dc):
            return (
                _chain(fact, da, db, dc)
                .group_by("name")
                .agg(col("v").sum().alias("vs"))
                .sort("name")
            )

        _check(query, star, budget="4GB")
        assert not streamed

    def test_nothing_passes(self, star, streamed):
        def query(fact, da, db, dc):
            return (
                _chain(fact.filter(col("q") > 100), da, db, dc)
                .group_by("name")
                .agg(col("v").sum().alias("vs"))
                .sort("name")
            )

        _check(query, star)

    def test_order_seen_runs_whole(self, star, streamed):
        # the joined rows themselves are the result: their order is seen
        def query(fact, da, db, dc):
            return _chain(fact, da, db, dc).select("a", "b", "v", "name")

        _check(query, star)
        assert not streamed


class TestTies:
    def test_sort_without_ties_keeps_the_streamed_order(self, star, reruns):
        def query(fact, da, db, dc):
            return (
                _chain(fact, da, db, dc)
                .group_by("a")
                .agg(col("v").sum().alias("vs"))
                .sort("vs", descending=True)
            )

        _check(query, star)
        assert not reruns

    def test_sort_with_ties_runs_again(self, star, reruns):
        # every row counts one: many groups have the same total, and those
        # come in first-appearance order
        def query(fact, da, db, dc):
            return (
                _chain(fact, da, db, dc)
                .group_by("b")
                .agg(col("one").sum().alias("rows"))
                .sort("rows")
            )

        _check(query, star)
        assert reruns

    def test_top_k_with_a_tie_at_the_cut(self, star, reruns):
        def query(fact, da, db, dc):
            return (
                _chain(fact, da, db, dc)
                .group_by("y")
                .agg((col("one").sum() * 0 + 7).alias("seven"))
                .sort("seven")
                .head(2)
            )

        _check(query, star)
        assert reruns

    def test_constant_group_key_is_one_group(self, star, streamed):
        def query(fact, da, db, dc):
            return (
                _chain(fact, da, db, dc)
                .with_columns(lit(1).alias("g"))
                .group_by("g")
                .agg(col("v").sum().alias("vs"))
            )

        _check(query, star)
        assert streamed and streamed[0] > 1

    @pytest.mark.parametrize(
        "keys, tie",
        [
            ([np.array([1.0, 2.0, 3.0])], False),
            ([np.array([1.0, np.nan, np.nan])], True),
            ([np.array([1, 1, 2]), np.array([1, 2, 2])], False),
            ([np.array([1, 1, 2]), np.array([3, 3, 2])], True),
            ([pa.array(["a", None, None])], True),
            ([pa.array(["a", None, "b"])], False),
            ([np.array(["a", None, "b"], dtype=object)], False),
            ([np.array([None, None, "b"], dtype=object)], True),
        ],
    )
    def test_keys_tie(self, keys, tie):
        from pandas.lazy.physical.sort_limit import _keys_tie

        arrays = {f"k{i}": k for i, k in enumerate(keys)}
        by = tuple(col(name) for name in arrays)
        assert _keys_tie(arrays, by, None) is tie


class TestGroupBy:
    def test_groups_that_repeat_across_batches_only(self, tmp_path, monkeypatch):
        # each batch holds most keys once, the file each key many times:
        # the held rows become partial tables part by part, without disk
        n = 600_000
        rng = np.random.default_rng(5)
        frame = pd.DataFrame(
            {"k": rng.permutation(n) % 100_000, "v": rng.standard_normal(n)}
        )
        out = tmp_path / "k.parquet"
        pq.write_table(
            pa.Table.from_pandas(frame, preserve_index=False),
            out,
            row_group_size=20_000,
        )
        compacted = []
        compact = groupby_stream._Streamed._compact

        def counted(self):
            done = compact(self)
            compacted.append(done)
            return done

        monkeypatch.setattr(groupby_stream._Streamed, "_compact", counted)

        def query(lf):
            return lf.group_by("k").agg(
                col("v").sum().alias("vs"), col("v").mean().alias("vm")
            )

        expected = query(frame.lazy()).collect()
        memory = MemoryBudget(parse_size("24MB"))
        got = query(scan(str(out))).collect(memory_budget=memory)
        tm.assert_frame_equal(got, expected, check_exact=False, rtol=1e-9)
        assert True in compacted
        assert memory.spilled_bytes == 0

    @pytest.mark.parametrize("budget", ["1GB", "1MB"])
    def test_order_not_seen(self, star, budget):
        # the group-by feeds a join, whose rows are then sorted by a key of
        # each: its own group order is not seen
        def query(fact, da, db, dc):
            return (
                fact.group_by("a")
                .agg(col("v").sum().alias("vs"), col("q").max().alias("qm"))
                .join(da, on="a")
                .sort("a")
            )

        _check(query, star, budget=budget)

    def test_group_order_checked_by_ties(self, star, reruns, monkeypatch):
        # a group-by straight from the file whose groups are sorted by a
        # count: the sort checks for ties, the group-by drops its order
        free = []
        streamed = groupby_stream._Streamed.__init__

        def spy(self, node, plan, context):
            free.append(node.order_free)
            streamed(self, node, plan, context)

        monkeypatch.setattr(groupby_stream._Streamed, "__init__", spy)

        def query(fact, da, db, dc):
            return fact.group_by("a").agg(col("v").sum().alias("vs")).sort("vs")

        _check(query, star, budget="1MB")
        assert free == [True]
        assert not reruns

        def tied(fact, da, db, dc):
            return fact.group_by("a").agg(col("one").sum().alias("n")).sort("n")

        free.clear()
        _check(tied, star, budget="1MB")
        assert free == [True, False]
        assert reruns

    def test_ties_not_checked_when_read_whole(self, star, reruns):
        # under a large budget the file is read whole and the group-by
        # keeps its group order: ties in the sort cost no second run
        def tied(fact, da, db, dc):
            return fact.group_by("a").agg(col("one").sum().alias("n")).sort("n")

        _check(tied, star, budget="1GB")
        assert not reruns


class TestDistinct:
    @pytest.mark.parametrize("budget", ["64KB", "1MB", "1GB"])
    def test_distinct_of_a_large_scan(self, star, budget, monkeypatch):
        held = []
        distinct = pipeline.PhysicalDistinct._execute_streamed

        def spy(self, context, streamed):
            held.append(True)
            return distinct(self, context, streamed)

        monkeypatch.setattr(pipeline.PhysicalDistinct, "_execute_streamed", spy)

        def query(fact, da, db, dc):
            return fact.filter(col("q") < 25).select("a", "b").distinct()

        _check(query, star, budget=budget)
        # the file decodes to ~19 MB: it streams under the small budgets
        assert held == ([] if budget == "1GB" else [True])

    def test_distinct_feeding_a_semi_join(self, star):
        def query(fact, da, db, dc):
            keys = fact.filter(col("q") < 3).select("a").distinct()
            return da.join(keys, on="a", how="semi").sort("a")

        _check(query, star, budget="64KB")


class TestScanIndex:
    def test_row_numbers_not_built_when_not_read(self, star, monkeypatch):
        from pandas.lazy.engine.pipeline import NodeSink

        seen = []
        consume = NodeSink.consume

        def spy(self, morsel, slot, context):
            if morsel.arrays is not None:
                seen.append(sorted(dict.keys(morsel.arrays)))
            consume(self, morsel, slot, context)

        monkeypatch.setattr(NodeSink, "consume", spy)
        frames, paths = star
        got = scan(paths["da"]).join(scan(paths["db"]), how="cross").collect()
        assert len(got) == len(frames["da"]) * len(frames["db"])
        assert not any("__index__" in names for names in seen)


class TestLargeJoinWarning:
    """A join that will hold more than the budget says so before it reads."""

    @staticmethod
    def _tables(folder, n=4_000, step=1, **write):
        """A fact table, and two tables of ``n`` keys ``step`` apart."""
        rng = np.random.default_rng(8)
        a = rng.permutation(n) * step
        fact = pd.DataFrame({"a": rng.choice(a, 60_000), "v": rng.random(60_000)})
        frames = {
            "fact": fact,
            "da": pd.DataFrame({"a": a, "b": rng.integers(0, 50, n), "x": 1.5}),
            "db": pd.DataFrame({"b": np.arange(50), "y": np.arange(50) % 3}),
        }
        scans = {}
        for name, frame in frames.items():
            path = folder / f"{name}.parquet"
            table = pa.Table.from_pandas(frame, preserve_index=False)
            pq.write_table(table, path, row_group_size=1_000, **write)
            scans[name] = scan(str(path))
        return scans

    @staticmethod
    def _query(fact, da, db):
        joined = fact.join(da, on="a").join(db, on="b")
        return (
            joined.group_by("y")
            .agg((col("v") * col("x")).sum().alias("s"), col("v").count().alias("n"))
            .sort("y")
        )

    @pytest.mark.parametrize("step", [1, 5, 10**12])
    def test_size_is_what_the_join_keeps(self, tmp_path, monkeypatch, step):
        estimates, kept = [], []
        held_tables = join_stream.held_tables
        release = jointree.KeptTables.release

        def held(join, slot):
            estimates.append((slot, *held_tables(join, slot)))
            return estimates[-1][1:]

        def measured(self):
            total = 0
            for table in self.pipelines or ():
                if table.lookup is not None:
                    total += sum(c.nbytes for c in dict.values(table.data))
                    for name in ("table", "pos", "slots"):
                        total += getattr(table.lookup, name, np.empty(0)).nbytes
            kept.append(total)
            release(self)

        monkeypatch.setattr(join_stream, "held_tables", held)
        monkeypatch.setattr(jointree.KeptTables, "release", measured)
        self._query(**self._tables(tmp_path, step=step)).collect(memory_budget="1MB")
        [(slot, sizes, known)] = estimates
        assert slot is not None and known
        assert kept == [sum(sizes.values())]

    def test_warns_past_the_budget_only(self, tmp_path):
        query = self._query(**self._tables(tmp_path))
        # da: 4,000 rows of 24 bytes and a lookup of 16 KB
        with tm.assert_produces_warning(
            MemoryBudgetWarning,
            match=r"about 0.113 MB in memory \(\S*da.parquet: 0.112 MB\).*0.1 MB",
        ):
            small = query.collect(memory_budget="100KB")
        with warnings.catch_warnings():
            warnings.simplefilter("error", MemoryBudgetWarning)
            large = query.collect(memory_budget="200KB")
        tm.assert_frame_equal(small, large)

    def test_filtered_table_not_counted(self, tmp_path):
        tables = self._tables(tmp_path)
        tables["da"] = tables["da"].filter(col("x") > 1)
        with warnings.catch_warnings():
            warnings.simplefilter("error", MemoryBudgetWarning)
            self._query(**tables).collect(memory_budget="100KB")

    def test_filter_below_leaves_the_lookup_out(self, tmp_path):
        # the rows of da that reach its lookup depend on the filter of db
        tables = self._tables(tmp_path)
        tables["db"] = tables["db"].filter(col("y") < 2)
        with tm.assert_produces_warning(
            MemoryBudgetWarning, match="at least 0.096 MB in memory"
        ):
            self._query(**tables).collect(memory_budget="90KB")

    def test_without_statistics(self, tmp_path):
        tables = self._tables(tmp_path, write_statistics=False)
        with tm.assert_produces_warning(MemoryBudgetWarning, match="about 0.113 MB"):
            self._query(**tables).collect(memory_budget="100KB")

    def test_join_that_reads_both_sides_whole(self, tmp_path):
        tables = self._tables(tmp_path)
        with tm.assert_produces_warning(
            MemoryBudgetWarning, match=r"at least 1.06 MB in memory \(\S*fact.parquet"
        ):
            tables["fact"].join(tables["da"], on="a").collect(memory_budget="1MB")

    def test_once_when_ties_run_the_query_again(self, tmp_path, reruns):
        tables = self._tables(tmp_path)
        joined = tables["fact"].join(tables["da"], on="a").join(tables["db"], on="b")
        query = joined.group_by("y").agg(col("x").max().alias("m")).sort("m")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            query.collect(memory_budget="100KB")
        assert len(reruns) == 1
        assert [w.category for w in caught] == [MemoryBudgetWarning]
