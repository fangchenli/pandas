"""
Queries over a sort of a file too large to hold: a group-by or distinct
right above it without the sort (pandas/lazy/physical/groupby/over_sort.py),
and any other consumer that takes the sort's result in batches.
"""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    concat,
    scan,
)
from pandas.lazy.backends.budget import (
    MemoryBudget,
    parse_size,
)
from pandas.lazy.engine import pipeline
from pandas.lazy.physical import batching
from pandas.lazy.physical.by_parts import KeyParts
from pandas.lazy.physical.distinct import stream as distinct_stream
from pandas.lazy.physical.groupby import over_sort as groupby_over_sort
from pandas.lazy.physical.partitions import key_hashes

BUDGET = 100_000


def make_frame(n=20_000):
    rng = np.random.default_rng(5)
    frame = pd.DataFrame(
        {
            "k": rng.integers(0, n // 4, n),
            "few": rng.integers(0, 6, n),
            "s": rng.integers(0, 40, n),
            "f": np.where(rng.random(n) < 0.05, np.nan, rng.integers(0, 90, n) / 4),
            "v": np.where(rng.random(n) < 0.3, np.nan, rng.integers(0, 99, n) / 4),
            "i": rng.integers(-(2**40), 2**40, n),
            "b": rng.random(n) < 0.5,
        }
    )
    frame["t"] = pd.Series([f"t{x}" for x in frame["k"] % 700], dtype="str")
    frame.loc[rng.random(n) < 0.05, "t"] = None
    ticks = pd.to_timedelta(rng.integers(0, 500, n), unit="h")
    frame["d"] = pd.Timestamp("2024-01-01") + ticks
    frame.loc[rng.random(n) < 0.05, "d"] = pd.NaT
    frame["n"] = pd.array(frame["i"] % 9, dtype="int64[pyarrow]")
    frame.loc[rng.random(n) < 0.3, "n"] = pd.NA
    return frame


@pytest.fixture(scope="module")
def frame():
    return make_frame()


@pytest.fixture(scope="module")
def path(frame, tmp_path_factory):
    path = tmp_path_factory.mktemp("over_sort") / "f.parquet"
    frame.to_parquet(path, index=False, row_group_size=2_000)
    return path


@pytest.fixture(autouse=True)
def small_batches(monkeypatch):
    monkeypatch.setattr(batching, "MIN_STREAM_ROWS", 1_000)


def count_calls(monkeypatch, owner, name):
    calls = []
    original = getattr(owner, name)

    def noted(*args, **kwargs):
        calls.append(name)
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, name, noted)
    return calls


@pytest.fixture
def grouped(monkeypatch):
    """The group-bys done without the sort below them."""
    return count_calls(monkeypatch, groupby_over_sort._SortedGroups, "run")


@pytest.fixture
def cut(monkeypatch):
    return count_calls(monkeypatch, groupby_over_sort._SortedGroups, "_cut")


@pytest.fixture
def distinct(monkeypatch):
    """The steps of distincts done without the sort below them."""
    return count_calls(monkeypatch, distinct_stream, "_first_sorted")


@pytest.fixture
def streamed(monkeypatch):
    """How many sorts gave their result in batches."""
    sorts = []
    original = pipeline.note_batches

    def noted(graph, ctx):
        original(graph, ctx)
        sinks = [p.sink for p in graph.pipelines]
        sorts.extend(s.node for s in sinks if getattr(s, "stream_out", False))

    monkeypatch.setattr(pipeline, "note_batches", noted)
    return sorts


def check(query, frame, path, tmp_path=None):
    """The query over the file within the budget as over the frame."""
    expected = query(frame.lazy()).collect()
    if tmp_path is None:
        result = query(scan(path)).collect(memory_budget=BUDGET)
    else:
        query(scan(path)).sink_parquet(tmp_path / "out", memory_budget=BUDGET)
        result = pd.read_parquet(tmp_path / "out")
        expected.to_parquet(tmp_path / "expected", index=False)
        expected = pd.read_parquet(tmp_path / "expected")
    tm.assert_frame_equal(result, expected)
    return result


FIRST_LAST = [col("v").first().alias("a"), col("v").last().alias("z")]


class TestGroupBy:
    @pytest.mark.parametrize("keys", [["k"], ["t"], ["d"], ["few", "t"], ["n"], ["b"]])
    @pytest.mark.parametrize(
        "by, descending",
        [
            (["s"], [False]),
            (["f", "k"], [True, False]),
            (["d", "t", "n"], [False, True, True]),
        ],
    )
    @pytest.mark.parametrize("to_file", [False, True])
    def test_first_and_last(
        self, frame, path, tmp_path, grouped, keys, by, descending, to_file
    ):
        def query(rows):
            rows = rows.sort(*by, descending=descending)
            aggs = [
                getattr(col(c), f)().alias(f"{c}_{f}")
                for c in ("v", "i", "n", "b", "d")
                for f in ("first", "last")
                if c not in keys
            ]
            return rows.group_by(*keys).agg(*aggs, col("i").sum().alias("total"))

        check(query, frame, path, tmp_path if to_file else None)
        assert len(grouped) == 1

    @pytest.mark.parametrize("keys", [["k"], ["few"]])
    @pytest.mark.parametrize(
        "func", ["sum", "mean", "min", "max", "count", "median", "std", "n_unique"]
    )
    def test_other_aggregates(self, frame, path, grouped, keys, func):
        aggs = [getattr(col(c), func)().alias(c) for c in ("v", "i")]

        def query(rows):
            return rows.sort("f").group_by(*keys).agg(*aggs, *FIRST_LAST)

        check(query, frame, path)
        assert grouped

    def test_few_groups_are_cut_down(self, frame, path, cut, grouped):
        def query(rows):
            rows = rows.sort("s", descending=True).group_by("few")
            return rows.agg(*FIRST_LAST, col("n").sum().alias("n"))

        check(query, frame, path)
        assert len(cut) >= 5
        assert grouped

    def test_rows_are_kept_where_partial_results_do_not_merge(
        self, frame, path, cut, grouped
    ):
        def query(rows):
            rows = rows.sort("s").group_by("few")
            return rows.agg(*FIRST_LAST, col("v").median().alias("m"))

        check(query, frame, path)
        assert not cut
        assert grouped

    @pytest.mark.parametrize("func", ["first", "last"])
    def test_group_of_missing_values(self, tmp_path, grouped, func):
        frame = make_frame(8_000)
        frame["p"] = frame["d"] - pd.Timestamp("2024-01-01")
        frame.loc[frame["k"] % 3 == 0, "v"] = np.nan
        frame.loc[frame["k"] % 3 == 0, "n"] = pd.NA
        frame.loc[frame["k"] % 3 == 0, ["d", "p"]] = pd.NaT
        path = tmp_path / "f.parquet"
        frame.to_parquet(path, index=False, row_group_size=500)
        aggs = [getattr(col(c), func)().alias(c) for c in ("v", "n", "d", "p")]
        check(lambda rows: rows.sort("s").group_by("k").agg(*aggs), frame, path)
        assert grouped

    @pytest.mark.parametrize(
        "query",
        [
            # a key computed for the sort, and one computed for the groups
            lambda q: q.sort(col("i") % 7).group_by("k").agg(*FIRST_LAST),
            lambda q: (
                q.sort("s")
                .with_columns((col("k") % 50).alias("g"))
                .group_by("g")
                .agg(*FIRST_LAST)
            ),
            # another column takes the name of the sort's key
            lambda q: (
                q.sort("s")
                .select("k", "v", col("f").alias("s"))
                .group_by("k")
                .agg(*FIRST_LAST, col("s").sum().alias("s"))
            ),
            # the sort's keys are the groups' keys
            lambda q: q.sort("k").group_by("k").agg(*FIRST_LAST),
            lambda q: q.filter(col("s") < 9).sort("f").group_by("k").agg(*FIRST_LAST),
            lambda q: (
                q.sort("s")
                .group_by("k")
                .agg(*FIRST_LAST)
                .filter(col("a") > 3)
                .sort("z")
            ),
            # nothing sees the order of the groups
            lambda q: (
                q.sort("s")
                .group_by("k")
                .agg(*FIRST_LAST)
                .agg(col("a").sum().alias("a"))
            ),
        ],
    )
    def test_shapes(self, frame, path, grouped, query):
        check(query, frame, path)
        assert grouped

    @pytest.mark.parametrize("by", ["s", "t"])
    def test_no_rows(self, frame, path, by):
        def query(rows):
            rows = rows.filter(col("s") > 99).sort(by)
            return rows.group_by("k", "t").agg(*FIRST_LAST, col("n").sum().alias("n"))

        assert len(check(query, frame, path)) == 0

    @pytest.mark.parametrize(
        "query",
        [
            # the sort is read twice
            lambda q: concat(
                [
                    q.group_by("k").agg(col("v").first().alias("v")),
                    q.group_by("v").agg(col("k").last().alias("k")).select("k", "v"),
                ]
            ),
            # rows are dropped by their place in the order
            lambda q: q.limit(5_000).group_by("k").agg(col("v").first().alias("v")),
            lambda q: (
                q.with_columns(col("v").cum_sum().alias("v"))
                .group_by("k")
                .agg(col("v").first().alias("v"))
            ),
            # one group
            lambda q: q.agg(col("v").first().alias("v")),
        ],
    )
    def test_the_sort_stays(self, frame, path, grouped, query):
        check(lambda rows: query(rows.sort("s")), frame, path)
        assert not grouped

    def test_not_within_a_large_budget(self, frame, path, grouped):
        def query(rows):
            return rows.sort("s").group_by("k").agg(*FIRST_LAST)

        result = query(scan(path)).collect(memory_budget="1GB")
        tm.assert_frame_equal(result, query(frame.lazy()).collect())
        assert not grouped

    def test_columns_that_cannot_be_held(self, tmp_path, grouped):
        frame = make_frame(8_000)
        frame["v"] = pd.Categorical(frame["t"])
        path = tmp_path / "f.parquet"
        frame.to_parquet(path, index=False, row_group_size=500)

        def query(rows):
            return rows.sort("s").group_by("k").agg(col("v").first().alias("v"))

        expected = query(frame.lazy()).collect()
        result = query(scan(path)).collect(memory_budget=BUDGET)
        tm.assert_frame_equal(result.astype(str), expected.astype(str))


class TestDistinct:
    @pytest.mark.parametrize("subset", [["k"], ["t", "few"], ["few"], ["d"], []])
    @pytest.mark.parametrize("by", [["s"], ["f", "t"], ["k"]])
    @pytest.mark.parametrize("columns", [None, ["k", "few", "t", "d", "v"]])
    @pytest.mark.parametrize("sample", [1_000, 1 << 21])
    def test_values(
        self, frame, path, distinct, monkeypatch, subset, by, columns, sample
    ):
        monkeypatch.setattr(distinct_stream, "_SAMPLE_ROWS", sample)

        def query(rows):
            rows = rows.sort(*by, descending=True)
            rows = rows.select(*columns) if columns else rows
            return rows.distinct(*subset)

        check(query, frame, path)
        assert distinct

    def test_order_not_seen(self, frame, path, distinct):
        def query(rows):
            return (
                rows.sort("s")
                .distinct("k")
                .agg(col("v").sum().alias("v"), col("i").sum().alias("i"))
            )

        check(query, frame, path)
        assert distinct

    def test_no_rows(self, frame, path):
        def query(rows):
            return rows.filter(col("s") > 99).sort("s").select("k", "t").distinct("k")

        result = check(query, frame, path)
        assert list(result) == ["k", "t"]


class TestSortsInBatches:
    @pytest.mark.parametrize(
        "query",
        [
            lambda q: q.with_columns(col("i").sum().over("k").alias("w")),
            lambda q: q.with_columns(col("s").cum_sum().over("few").alias("w")),
            lambda q: q.join(
                scan_of(q).select("k", "i").distinct("k"), on="k", how="left"
            ),
            lambda q: q.agg(col("i").sum().alias("i"), col("v").last().alias("v")),
        ],
    )
    def test_consumers(self, frame, path, streamed, query):
        by = ("f", "s")

        def sorted_first(rows):
            result = rows.sort(*by)
            sources[id(result)] = rows
            return query(result)

        check(sorted_first, frame, path)
        assert len(streamed) == 1


sources = {}


def scan_of(query):
    return sources[id(query)]


@pytest.mark.parametrize("budget", ["20KB", "1MB"])
def test_rows_of_and_reduce_to_another_size(budget):
    # rows made when the batch is placed, and parts whose reduced rows are
    # not a selection of the rows held
    def total(rows):
        frame = pd.DataFrame({name: np.asarray(arr) for name, arr in rows.items()})
        frame = frame.groupby("k", as_index=False)["v"].sum()
        return {name: frame[name].to_numpy() for name in ("k", "v")}

    rng = np.random.default_rng(0)
    batches = [{"k": rng.integers(0, 900, 2_000)} for _ in range(12)]
    memory = MemoryBudget(parse_size(budget))
    parts = KeyParts(
        lambda arrays: key_hashes(arrays, ["k"]), memory, reduce=total, in_place=False
    )
    for batch in batches:
        parts.add(batch, lambda rows: {**rows, "v": np.ones(2_000, np.int64)})
    pieces = [pd.DataFrame(piece) for piece in parts.results(total, 2)]
    assert memory.used == 0
    result = pd.concat(pieces).sort_values("k", ignore_index=True)
    expected = pd.Series(np.concatenate([b["k"] for b in batches])).value_counts()
    tm.assert_numpy_array_equal(result["k"].to_numpy(), np.sort(expected.index))
    tm.assert_numpy_array_equal(
        result["v"].to_numpy(), expected.sort_index().to_numpy()
    )
