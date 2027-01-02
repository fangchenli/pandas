"""Larger-than-memory joins and group-bys: a join chain whose largest table
streams through it batch by batch (pandas/lazy/physical/join/stream.py), the
sorts that check for ties in place of a kept row order, and the group-by
that makes its held rows into partial tables part by part
(pandas/lazy/physical/groupby/stream.py)."""

import warnings

import numpy as np
import pytest

from pandas.compat import is_platform_windows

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
from pandas.lazy.physical.distinct import stream as distinct_stream
from pandas.lazy.physical.groupby import stream as groupby_stream
from pandas.lazy.physical.join import (
    memory as join_memory,
    stream as join_stream,
)
from pandas.lazy.physical.join.chain import PhysicalJoinChain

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

    def test_order_seen_streams_the_first_table(self, star, streamed):
        # the joined rows themselves are the result: their order is seen
        def query(fact, da, db, dc):
            return _chain(fact, da, db, dc).select("a", "b", "v", "name")

        _check(query, star)
        assert streamed[0] > 1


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

    @pytest.mark.parametrize("k", [2, None])
    def test_tied_rows_that_are_the_same(self, star, reruns, k):
        # no one sees which of them comes first
        def query(fact, da, db, dc):
            joined = _chain(fact, da, db, dc)
            joined = joined.select(
                (col("one") * 0 + 7).alias("seven"), lit(1.5).alias("x")
            )
            joined = joined.sort("seven")
            return joined if k is None else joined.head(k)

        frames, _ = star
        frames = {name: frame.head(3_000) for name, frame in frames.items()}
        got = query(**{name: frame.lazy() for name, frame in frames.items()}).collect()
        assert (got["seven"] == 7).all()
        assert not reruns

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
        from pandas.lazy.physical.sort.ties import tied_rows

        arrays = {f"k{i}": k for i, k in enumerate(keys)}
        by = tuple(col(name) for name in arrays)
        assert tied_rows(arrays, by, None).any() == tie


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
        # (a table of all groups would do: test_groupby_table.py)
        monkeypatch.setattr(groupby_stream, "estimated_groups", lambda *a: np.inf)

        def query(lf):
            return lf.group_by("k").agg(
                col("v").sum().alias("vs"), col("v").mean().alias("vm")
            )

        expected = query(frame.lazy()).collect()
        memory = MemoryBudget(parse_size("17MB"))
        # (the rows that are held depend on how many threads read)
        with pd.option_context("compute.lazy.threads", 4):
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
        distinct = distinct_stream.distinct_batches

        def spy(*args):
            held.append(True)
            return distinct(*args)

        monkeypatch.setattr(
            "pandas.lazy.physical.distinct.distinct.distinct_batches", spy
        )

        def query(fact, da, db, dc):
            return fact.filter(col("q") < 25).select("a", "b").distinct()

        _check(query, star, budget=budget)
        # the file decodes to ~19 MB: it streams under the small budgets
        assert held == ([] if budget == "1GB" else [True])

    @pytest.mark.parametrize("keys", [("a", "b"), ("a", "b", "c", "q")])
    @pytest.mark.parametrize("order_seen", [True, False])
    @pytest.mark.parametrize("budget", ["64KB", "1MB"])
    def test_distinct_streams_through_a_chain(
        self, star, streamed, keys, order_seen, budget
    ):
        # the distinct rows of a file too big to read whole come to the chain in
        # batches, as the file's would
        def query(fact, da, db, dc):
            rows = (
                fact.with_columns((col("v") * 2).alias("w"))
                .filter(col("q") < 40)
                .distinct(*keys)
            )
            joined = rows.join(da, on="a").join(db, on="b").join(dc, on="c")
            if order_seen:
                return joined.select("a", "b", "w", "name", "z")
            totals = joined.group_by("name").agg(
                col("w").sum().alias("ws"), col("a").count().alias("n")
            )
            return totals.sort("name")

        _check(query, star, budget=budget)
        assert streamed

    def test_distinct_that_fits_is_joined_whole(self, star, streamed):
        def query(fact, da, db, dc):
            return fact.distinct("a", "b").join(db, on="b").join(dc, on="c")

        _check(query, star, budget="1GB")
        assert not streamed

    def test_distinct_feeding_a_semi_join(self, star):
        def query(fact, da, db, dc):
            keys = fact.filter(col("q") < 3).select("a").distinct()
            return da.join(keys, on="a", how="semi").sort("a")

        _check(query, star, budget="64KB")


class TestScanIndex:
    def test_row_numbers_not_built_when_not_read(self, star, monkeypatch):
        from pandas.lazy.engine.graph import NodeSink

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
    """A join that will hold more than the budget says so before it reads
    (one that is not split by key: ``TestSplitChain``)."""

    @pytest.fixture(autouse=True)
    def _not_split(self, monkeypatch):
        monkeypatch.setattr(join_memory, "_SPLIT_JOINS", False)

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
        held_tables = join_memory.held_tables
        release = jointree.KeptTables.release

        def held(join, slot, split):
            estimates.append((slot, *held_tables(join, slot, split)))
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

        monkeypatch.setattr(join_memory, "held_tables", held)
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
            tables["fact"].join(tables["da"], on="a", how="outer").collect(
                memory_budget="1MB"
            )

    def test_once_when_ties_run_the_query_again(self, tmp_path, reruns):
        tables = self._tables(tmp_path)
        joined = tables["fact"].join(tables["da"], on="a").join(tables["db"], on="b")
        query = joined.group_by("y").agg(col("x").max().alias("m")).sort("m")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            query.collect(memory_budget="100KB")
        assert len(reruns) == 1
        assert [w.category for w in caught] == [MemoryBudgetWarning]


class TestSplitChain:
    """The tables of a streamed chain that would not fit, joined part by
    part (pandas/lazy/physical/join/split.py)."""

    @pytest.fixture
    def runs(self, monkeypatch):
        """How many times each split chain ran."""
        counts = []
        split_runs = join_stream.split_runs

        def counted(*args):
            counts.append(0)
            for run in split_runs(*args):
                counts[-1] += 1
                yield run

        monkeypatch.setattr(join_stream, "split_runs", counted)
        return counts

    @staticmethod
    def _star(folder, step=1, repeats=1, n=6_000, rows=150_000):
        """fact -> orders (key o) -> customer (key c), fact -> parts (keys
        p and s), fact -> kind (key k); ``step`` apart, the orders'
        ``repeats`` times each."""
        rng = np.random.default_rng(11)
        o = np.repeat(rng.permutation(n) * step - 7 * step, repeats)
        p = np.arange(n)
        frames = {
            "fact": pd.DataFrame(
                {
                    # (some rows match nothing)
                    "o": rng.choice(np.append(o, [-(10**14), 10**14, 3]), rows),
                    "p": rng.integers(0, n // 4 + 9, rows).astype("int32"),
                    "s": rng.integers(0, 4, rows),
                    "k": rng.integers(0, 40, rows),
                    "v": rng.integers(0, 1000, rows) / 8,
                    "t": pd.array(rng.choice(["x", "yy", None], rows), dtype="str"),
                }
            ),
            "orders": pd.DataFrame(
                {
                    "o2": o,
                    "c": rng.integers(0, 300, len(o)),
                    "day": rng.integers(0, 100, len(o)),
                    "note": pd.array(
                        [None if i % 9 == 0 else f"n{i % 90}" for i in range(len(o))],
                        dtype="str",
                    ),
                }
            ),
            "customer": pd.DataFrame({"c2": np.arange(300), "seg": np.arange(300) % 7}),
            "parts": pd.DataFrame(
                {"p2": p // 4, "s2": p % 4, "cost": rng.integers(0, 90, n) / 4}
            ),
            "kind": pd.DataFrame({"k2": np.arange(35), "g": np.arange(35) % 4}),
        }
        paths = {}
        for name, frame in frames.items():
            paths[name] = str(folder / f"{name}.parquet")
            table = pa.Table.from_pandas(frame, preserve_index=False)
            pq.write_table(table, paths[name], row_group_size=20_000)
        return frames, paths

    @staticmethod
    def _joined(fact, orders, customer, parts, kind):
        return (
            fact.join(orders, left_on="o", right_on="o2")
            .join(customer, left_on="c", right_on="c2")
            .join(parts, left_on=["p", "s"], right_on=["p2", "s2"])
            .join(kind, left_on="k", right_on="k2")
        )

    @staticmethod
    def _totals(joined, *keys):
        return (
            joined.group_by(*keys)
            .agg(
                (col("v") * col("cost")).sum().alias("total"),
                col("day").max().alias("last"),
                col("v").count().alias("n"),
            )
            .sort(*keys)
        )

    def _check(self, query, star, budget, on_disk=True):
        frames, paths = star
        expected = query(**{k: f.lazy() for k, f in frames.items()}).collect()
        memory = MemoryBudget(parse_size(budget))
        got = query(**{k: scan(p) for k, p in paths.items()}).collect(
            memory_budget=memory
        )
        tm.assert_frame_equal(got, expected, check_exact=False, rtol=1e-9)
        assert len(got)
        assert (memory.spilled_bytes > 0) == on_disk
        assert list(memory.spill_dir().iterdir()) == []
        memory.close()
        return got

    @pytest.mark.parametrize("budget", ["150KB", "400KB"])
    @pytest.mark.parametrize("step, repeats", [(1, 1), (3, 1), (10**11, 1), (1, 3)])
    def test_same_as_in_memory(self, tmp_path, runs, budget, step, repeats):
        def query(**tables):
            return self._totals(self._joined(**tables), "g", "seg")

        self._check(query, self._star(tmp_path, step, repeats), budget)
        assert runs and runs[0] > 2

    def test_text_of_a_split_table(self, tmp_path, runs):
        # its codes would differ from group to group
        def query(**tables):
            return self._totals(self._joined(**tables), "note", "g")

        self._check(query, self._star(tmp_path), "300KB")
        assert runs and runs[0] > 2

    def test_rows_of_the_join(self, tmp_path, runs):
        def query(**tables):
            joined = self._joined(**tables).filter(col("v") < 1)
            names = ["o", "p", "s", "k", "v", "t", "day", "note", "seg", "cost", "g"]
            return joined.select(*names).sort(*names)

        self._check(query, self._star(tmp_path), "300KB")
        assert runs and runs[0] > 2

    @pytest.mark.parametrize("last", [2, 50])
    def test_filtered_tables(self, tmp_path, runs, last):
        def query(orders, customer, kind, **tables):
            joined = self._joined(
                orders=orders.filter(col("day") < last),
                customer=customer.filter(col("seg") != 3),
                kind=kind.filter(col("g") > 0),
                **tables,
            )
            return self._totals(joined, "g", "seg")

        self._check(query, self._star(tmp_path), "300KB")
        assert runs and runs[0] > 1

    def test_filters_leave_tables_that_fit(self, tmp_path, runs):
        def query(orders, parts, **tables):
            joined = self._joined(
                orders=orders.filter(col("day") < 1),
                parts=parts.filter(col("cost") < 1),
                **tables,
            )
            return self._totals(joined, "g")

        self._check(query, self._star(tmp_path), "400KB", on_disk=False)
        assert runs == [1]

    @pytest.mark.parametrize("table", ["orders", "fact", "kind"])
    def test_nothing_passes(self, tmp_path, runs, table):
        frames, paths = self._star(tmp_path)
        tables = {name: scan(path) for name, path in paths.items()}
        first = frames[table].columns[0]
        tables[table] = tables[table].filter(col(first) == -5_000)
        got = self._totals(self._joined(**tables), "g").collect(memory_budget="300KB")
        assert len(got) == 0
        assert list(got.columns) == ["g", "total", "last", "n"]
        assert len(runs) == 1

    def test_fits_the_budget(self, tmp_path, runs):
        frames, paths = self._star(tmp_path)
        tables = {name: scan(path) for name, path in paths.items()}
        with warnings.catch_warnings():
            warnings.simplefilter("error", MemoryBudgetWarning)
            self._totals(self._joined(**tables), "g").collect(memory_budget="2MB")
            assert not runs
            self._totals(self._joined(**tables), "g").collect(memory_budget="200KB")
        assert len(runs) == 1

    def test_files_removed_after_an_error(self, tmp_path, monkeypatch):
        _, paths = self._star(tmp_path)
        tables = {name: scan(path) for name, path in paths.items()}
        folders = []

        def fails(chain, context, *args):
            folder = context.memory_budget.spill_dir()
            folders.append((folder, len(list(folder.iterdir()))))
            raise ValueError("stop")

        monkeypatch.setattr(PhysicalJoinChain, "execute_arrays", fails)
        with pytest.raises(ValueError, match="stop"):
            self._totals(self._joined(**tables), "g").collect(memory_budget="200KB")
        [(folder, n_files)] = folders
        assert n_files > 0
        if (
            not is_platform_windows()
        ):  # (there it goes with the last file that the error holds open)
            assert not folder.exists()

    @pytest.mark.parametrize("last", [100, 60])
    @pytest.mark.parametrize("swapped", [False, True])
    def test_two_tables(self, tmp_path, runs, streamed, last, swapped):
        def query(fact, orders, **tables):
            orders = orders.filter(col("day") < last)
            if swapped:
                joined = orders.join(fact, left_on="o2", right_on="o")
            else:
                joined = fact.join(orders, left_on="o", right_on="o2")
            return (
                joined.group_by("note", "k")
                .agg(col("v").sum().alias("total"), col("day").max().alias("last"))
                .sort("note", "k")
            )

        self._check(query, self._star(tmp_path), "150KB")
        assert runs and runs[0] > 1
        assert streamed and streamed[0] > 1

    def test_two_tables_that_fit(self, tmp_path, runs, streamed):
        def query(fact, kind, **tables):
            joined = fact.join(kind, left_on="k", right_on="k2")
            return joined.group_by("g").agg(col("v").sum().alias("total")).sort("g")

        self._check(query, self._star(tmp_path), "2MB", on_disk=False)
        assert streamed and streamed[0] > 1
        assert not runs

    @pytest.mark.parametrize("preserve_index", [False, True])
    def test_two_tables_order_seen(self, tmp_path, streamed, preserve_index):
        # the joined rows are the result, in the order of a merge: the first
        # table streams, but not with the index kept
        frames, paths = self._star(tmp_path)
        expected = frames["fact"].merge(frames["orders"], left_on="o", right_on="o2")
        warning = MemoryBudgetWarning if preserve_index else None
        with tm.assert_produces_warning(warning, match="at least"):
            result = (
                scan(paths["fact"])
                .join(scan(paths["orders"]), left_on="o", right_on="o2")
                .collect(memory_budget="300KB", preserve_index=preserve_index)
            )
        tm.assert_frame_equal(result.reset_index(drop=True), expected)
        assert (len(streamed) == 0) == preserve_index


def test_joined_frames_not_shared_with_the_result():
    # every row of the first table matches once: its columns come out of a
    # chain as they are, and must not be the caller's own
    fact = pd.DataFrame({"a": np.arange(3000), "b": np.arange(3000) % 7})
    left = pd.DataFrame({"a": np.arange(3000), "x": np.arange(3000.0)})
    right = pd.DataFrame({"b": np.arange(7), "y": np.arange(7.0)})
    joined = fact.lazy().join(left.lazy(), on="a").join(right.lazy(), on="b")
    result = joined.collect()
    before = fact.copy(), left.copy()
    result.iloc[:, :] = -1
    tm.assert_frame_equal(fact, before[0])
    tm.assert_frame_equal(left, before[1])


def test_joins_before_the_streamed_table_run_once(star, streamed, monkeypatch):
    composed = []
    compose = PhysicalJoinChain._compose_step

    def noted(self, step, comp, right):
        composed.append(step)
        return compose(self, step, comp, right)

    monkeypatch.setattr(PhysicalJoinChain, "_compose_step", noted)

    # the keys of the fact table are columns of two others
    def query(fact, da, db, dc):
        small = da.filter(col("x") > 0.0).with_columns((col("a") % 60).alias("k"))
        both = small.join(db, left_on="k", right_on="b")
        joined = both.join(fact, left_on=["a", "y"], right_on=["a", "c"])
        return (
            joined.group_by("name")
            .agg(col("v").sum().alias("vs"), col("x").count().alias("n"))
            .sort("name")
        )

    _check(query, star, budget="1MB")
    assert len(streamed) == 1
    assert not composed
