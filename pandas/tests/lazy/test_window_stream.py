"""Windows, rankings, running statistics and distincts of Parquet files too
big to read whole: part by part of their keys, or batch by batch
(pandas/lazy/physical/window_stream.py, running_stream.py,
distinct/stream.py, by_parts.py)."""

import warnings

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    scan,
)
from pandas.lazy.backends.budget import (
    MemoryBudget,
    parse_size,
)
from pandas.lazy.backends.numpy.distinct import (
    equality_values,
    first_rows,
)
from pandas.lazy.backends.numpy.grouped_rank import grouped_rank
from pandas.lazy.physical import (
    batching,
    by_parts,
)
from pandas.lazy.physical.by_parts import (
    INPUT_ROW,
    InputOrder,
    KeyParts,
    bounded_map,
)
from pandas.lazy.physical.distinct import stream as distinct_stream

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

N = 30_000


@pytest.fixture(autouse=True)
def small_steps(monkeypatch):
    """Batches, samples and parts as small as the test's file."""
    monkeypatch.setattr(batching, "MIN_STREAM_ROWS", 2_000)
    monkeypatch.setattr(distinct_stream, "_SAMPLE_ROWS", 4_000)
    monkeypatch.setattr(by_parts, "_SMALL_PART", 1 << 16)


@pytest.fixture(scope="module")
def frame():
    rng = np.random.default_rng(5)
    k = rng.integers(0, 700, N)
    return pd.DataFrame(
        {
            "k": k,
            "f": np.where(k % 50 == 1, np.nan, k / 4),
            "s": pd.array([None if x % 60 == 2 else f"s{x}" for x in k], dtype="str"),
            "few": rng.integers(0, 3, N).astype("int32"),
            "t": pd.Timestamp("2024-01-01") + pd.to_timedelta(k % 400, "h"),
            "v": rng.integers(-50, 50, N),
            "x": np.where(rng.random(N) < 0.1, np.nan, rng.normal(size=N).round(2)),
            "n": pd.array(np.where(k % 7 == 1, None, k), dtype="Int64"),
            "row": np.arange(N),
        }
    )


@pytest.fixture(scope="module")
def path(frame, tmp_path_factory):
    out = tmp_path_factory.mktemp("window") / "rows.parquet"
    table = pa.Table.from_pandas(frame, preserve_index=False)
    pq.write_table(table, out, row_group_size=4_000)
    return str(out)


@pytest.fixture
def split(monkeypatch):
    """Where the parts of each split were when they were worked on."""
    seen = []
    results = KeyParts.results

    def spy(self, *args):
        seen.append("memory" if self.parts.in_memory else "disk")
        return results(self, *args)

    monkeypatch.setattr(KeyParts, "results", spy)
    return seen


def _check(query, frame, path, budget="500KB", **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = query(frame.lazy()).collect(**kwargs)
        memory = MemoryBudget(parse_size(budget))
        got = query(scan(path)).collect(memory_budget=memory, **kwargs)
    tm.assert_frame_equal(got, expected, rtol=1e-9)
    assert memory.used == 0
    return memory


WINDOWS = {
    "sum": lambda v: v.sum(),
    "mean": lambda v: v.mean(),
    "max": lambda v: v.max(),
    "count": lambda v: v.count(),
    "std": lambda v: v.std(),
    "median": lambda v: v.median(),
    "n_unique": lambda v: v.n_unique(),
    "first": lambda v: v.first(),
    "rank": lambda v: v.rank(),
    "rank_average": lambda v: v.rank("average", descending=True),
    "dense_rank": lambda v: v.dense_rank(),
    "row_number": lambda v: v.row_number(),
    "lag": lambda v: v.lag(1),
    "lead": lambda v: v.lead(2),
    "cum_sum": lambda v: v.cum_sum(),
    "rolling_mean": lambda v: v.rolling_mean(3),
    "ffill": lambda v: v.ffill(),
}


class TestWindows:
    @pytest.mark.parametrize("key", ["k", "f", "s", "t", "n", ["few", "f"]])
    @pytest.mark.parametrize("column", ["v", "x"])
    def test_over_partitions(self, frame, path, split, column, key):
        def query(df):
            return df.select(
                "row",
                *(f(col(column)).over(key).alias(n) for n, f in WINDOWS.items()),
            )

        _check(query, frame, path)
        assert split == ["disk"]

    @pytest.mark.parametrize("budget", ["300KB", "1MB", "3MB"])
    def test_budgets(self, frame, path, split, budget):
        def query(df):
            return df.with_columns(col("x").rank().over("k").alias("r"))

        memory = _check(query, frame, path, budget)
        assert split == ["disk"]
        assert memory.spilled_bytes

    def test_parts_that_fit(self, frame, path, split):
        def query(df):
            return df.filter(col("few") == 1).with_columns(
                col("x").rank().over("k").alias("r")
            )

        _check(query, frame, path, "3MB")
        assert split == ["memory"]

    def test_in_an_expression_after_a_filter(self, frame, path, split):
        def query(df):
            mean = col("x").mean().over("k")
            return (
                df.filter(col("v") > -20)
                .with_columns((col("x") - mean).alias("d"))
                .filter(col("d") > 0)
                .select("row", "d")
            )

        _check(query, frame, path)
        assert split == ["disk"]

    def test_filter_by_a_window(self, frame, path, split):
        def query(df):
            return df.filter(col("x") > col("x").mean().over("s"))

        _check(query, frame, path)
        assert split == ["disk"]

    def test_partitions_that_share_a_column(self, frame, path, split):
        def query(df):
            return df.with_columns(
                col("v").sum().over(["few", "k"]).alias("a"),
                col("v").sum().over(["k", "s"]).alias("b"),
                col("v").sum().over("k").alias("c"),
            )

        _check(query, frame, path)
        assert split == ["disk"]

    def test_partitions_that_share_none(self, frame, path, split):
        def query(df):
            share = col("v").sum().over("k") - col("v").min().over("few")
            return df.with_columns(
                share.alias("a"),
                col("v").rank().over(["s", "few"]).alias("b"),
                col("v").max().over("t").alias("c"),
            )

        _check(query, frame, path)
        assert len(split) == 3

    def test_window_over_a_window(self, frame, path, split):
        def query(df):
            ranked = df.with_columns(col("x").rank().over("k").alias("r"))
            return ranked.with_columns(col("r").cum_max().over("few").alias("m"))

        _check(query, frame, path)
        assert len(split) == 2

    def test_one_partition(self, frame, path, split):
        def query(df):
            return df.with_columns((col("k") * 0).alias("one")).with_columns(
                col("x").rank().over("one").alias("r")
            )

        _check(query, frame, path)
        assert split == ["disk"]

    @pytest.mark.parametrize("limit", [0, -1000])
    def test_few_rows_left(self, frame, path, limit):
        def query(df):
            return df.filter(col("row") < limit + 1).with_columns(
                col("v").sum().over("k").alias("a")
            )

        _check(query, frame, path)

    def test_group_by_above(self, frame, path, split, monkeypatch):
        ordered = []
        monkeypatch.setattr(InputOrder, "__init__", lambda *a: ordered.append(True))

        def query(df):
            return (
                df.with_columns(col("x").rank("dense").over("k").alias("r"))
                .filter(col("r") <= 3)
                .group_by("few")
                .agg(col("row").sum().alias("rows"), col("r").count().alias("n"))
                .sort("few")
            )

        _check(query, frame, path)
        assert split[0] == "disk"
        # nothing sees the order of the rows
        assert not ordered

    def test_first_of_a_group_sees_the_order(self, frame, path):
        def query(df):
            return (
                df.with_columns(col("v").sum().over("k").alias("w"))
                .group_by("few")
                .agg(col("row").first().alias("a"), col("w").last().alias("b"))
            )

        _check(query, frame, path)

    def test_after_a_join(self, frame, path, split, tmp_path):
        other = pd.DataFrame({"k": np.arange(0, 700, 2), "y": np.arange(350) % 9})
        to = tmp_path / "other.parquet"
        other.to_parquet(to)

        def query(df):
            right = scan(str(to))
            joined = df.join(right, on="k").with_columns(
                col("v").sum().over("y").alias("w")
            )
            return joined.select("row", "w")

        _check(query, frame, path)
        assert split

    def test_order_relaxed(self, frame, path):
        def query(df):
            return df.with_columns(col("v").rank().over("k").alias("w"))

        got = query(scan(path)).collect(memory_budget="1MB", order="relaxed")
        expected = query(frame.lazy()).collect()
        got = got.sort_values("row", ignore_index=True)
        tm.assert_frame_equal(got, expected)

    def test_sink_parquet(self, frame, path, split, tmp_path):
        def query(df):
            return df.with_columns(col("x").rank().over("k").alias("r"))

        out = tmp_path / "out.parquet"
        query(scan(path)).sink_parquet(out, memory_budget="1MB")
        tm.assert_frame_equal(pd.read_parquet(out), query(frame.lazy()).collect())
        assert split == ["disk"]

    def test_categorical_columns_are_read_whole(self, frame, split, tmp_path):
        frame = frame[["k", "v"]].assign(c=frame["s"].astype("category"))
        path = tmp_path / "categories.parquet"
        frame.to_parquet(path)

        def query(df):
            return df.with_columns(col("v").sum().over("k").alias("w"))

        _check(query, frame, str(path), "100KB")
        assert not split

    def test_spill_files_are_removed(self, frame, path, tmp_path):
        memory = MemoryBudget(parse_size("100KB"))
        memory.use_spill_root(tmp_path)
        query = scan(path).with_columns(col("v").rank().over("k").alias("w"))
        query.collect(memory_budget=memory)
        assert memory.spilled_bytes
        assert not list(tmp_path.rglob("*.arrow"))

    def test_error_in_a_part(self, frame, path, monkeypatch, tmp_path):
        from pandas.lazy.physical import window_stream

        def fail(*args):
            raise RuntimeError("in a part")

        monkeypatch.setattr(window_stream, "apply", fail)
        query = scan(path).with_columns(col("v").rank().over("k").alias("w"))
        memory = MemoryBudget(parse_size("100KB"))
        with pytest.raises(RuntimeError, match="in a part"):
            query.collect(memory_budget=memory)
        assert memory.used == 0


RUNNING = {
    "cum_sum": lambda v: v.cum_sum(),
    "cum_min": lambda v: v.cum_min(),
    "cum_max": lambda v: v.cum_max(),
    "shift": lambda v: v.shift(3),
    "shift_filled": lambda v: v.shift(1, fill_value=0),
    "diff": lambda v: v.diff(2),
    "pct_change": lambda v: v.pct_change(),
    "ffill": lambda v: v.ffill(),
    "ffill_limit": lambda v: v.ffill(limit=2),
    "rolling_sum": lambda v: v.rolling_sum(4),
    "rolling_max": lambda v: v.rolling_max(4, min_periods=1),
    "rolling_median": lambda v: v.rolling_median(3),
    "in_an_expression": lambda v: (v * 2).cum_sum() - v.shift(1),
}


class TestRunning:
    @pytest.mark.parametrize("column", ["v", "x", "n"])
    def test_same_as_in_memory(self, frame, path, monkeypatch, column):
        batches = []
        from pandas.lazy.physical import running_stream

        apply = running_stream.apply
        monkeypatch.setattr(
            running_stream, "apply", lambda *a: (batches.append(1), apply(*a))[1]
        )

        def query(df):
            return df.filter(col("few") > 0).select(
                *(f(col(column)).alias(n) for n, f in RUNNING.items())
            )

        _check(query, frame, path, "150KB")
        assert len(batches) > 3

    def test_filter_and_row_numbers(self, frame, path):
        def query(df):
            return (
                df.filter(col("v") > 0)
                .with_row_index("i", offset=3)
                .filter(col("v").cum_sum() < 200_000)
            )

        _check(query, frame, path)

    def test_with_a_window(self, frame, path, split):
        def query(df):
            return df.with_columns(
                (col("v").cum_sum() - col("v").sum().over("k")).alias("a"),
                col("v").cum_sum().over("k").alias("b"),
            )

        _check(query, frame, path)
        assert split == ["disk"]

    @pytest.mark.parametrize("function", ["cum_sum", "cum_prod"])
    def test_not_a_number_stays(self, function, tmp_path, frame):
        x = np.ones(N)
        x[9_000], x[9_001] = np.inf, -np.inf if function == "cum_sum" else 0.0
        frame = frame[["k", "v", "row"]].assign(x=x)
        path = tmp_path / "inf.parquet"
        frame.to_parquet(path, row_group_size=4_000)

        def query(df):
            return df.with_columns(getattr(col("x"), function)().alias("r"))

        _check(query, frame, str(path), "100KB")

    @pytest.mark.parametrize(
        "expr", [col("v").shift(-1), col("v") - col("v").mean(), col("v").bfill()]
    )
    def test_reads_rows_after_it(self, frame, path, expr):
        # (not batch by batch: the file is read whole)
        _check(lambda df: df.with_columns(expr.alias("r")), frame, path)


class TestDistinct:
    @pytest.fixture(autouse=True)
    def one_pass(self, monkeypatch):
        # reading the file twice is tested in test_distinct_two_passes.py
        monkeypatch.setattr(distinct_stream, "distinct_in_two_passes", lambda *a: None)

    @pytest.mark.parametrize("budget", ["200KB", "600KB", "1MB"])
    @pytest.mark.parametrize(
        "columns", [["row"], ["k", "v"], ["x", "s", "few"], ["n", "t", "x", "v"]]
    )
    def test_many_rows(self, frame, path, split, budget, columns):
        _check(lambda df: df.select(*columns).distinct(), frame, path, budget)
        assert split or budget != "200KB"

    @pytest.mark.parametrize("subset", [["row"], ["v", "x"], ["s", "x"]])
    def test_first_row_of_a_subset(self, frame, path, split, subset):
        _check(lambda df: df.distinct(*subset), frame, path)
        assert split == ["disk"]

    def test_few_rows(self, frame, path, split):
        _check(lambda df: df.select("few", "s").distinct(), frame, path)
        assert not split

    def test_order_not_seen(self, frame, path, split, monkeypatch):
        ordered = []
        monkeypatch.setattr(InputOrder, "__init__", lambda *a: ordered.append(True))

        def query(df):
            return df.select("k", "x").distinct().sort("k", "x")

        _check(query, frame, path, "200KB")
        assert split and not ordered

    def test_sort_with_ties_above(self, frame, path, split):
        def query(df):
            return df.select("few", "row").distinct().sort("few")

        # in the order it was left in first, then again in its own
        _check(query, frame, path, "200KB")
        assert split == ["disk", "disk"]

    def test_window_above(self, frame, path, split):
        def query(df):
            rows = df.select("k", "v").distinct()
            return rows.with_columns(col("v").rank().over("k").alias("r"))

        _check(query, frame, path, "200KB")
        assert split == ["disk", "disk"]


class TestParts:
    def test_input_order_in_ranges(self):
        rng = np.random.default_rng(0)
        rows = np.sort(rng.choice(5_000, 3_000, replace=False))
        part = rng.integers(0, 9, len(rows))
        budget = MemoryBudget(20_000)
        order = InputOrder(budget, 5_000, lambda: 1)
        for i in rng.permutation(9):
            mine = rows[part == i]
            order.add({"a": mine * 2, INPUT_ROW: mine})
        batches = list(order.batches())
        assert len(batches) > 1
        got = np.concatenate([b["a"] for b in batches])
        tm.assert_numpy_array_equal(got, rows * 2)
        order.close()
        assert budget.used == 0

    def test_bounded_map_order_and_errors(self):
        assert list(bounded_map(((1, lambda i=i: i) for i in range(50)), 3)) == list(
            range(50)
        )

        def fail():
            raise ValueError("task")

        with pytest.raises(ValueError, match="task"):
            list(bounded_map([(1, lambda: 0), (1, fail), (1, lambda: 0)], None))


class TestKernels:
    @pytest.mark.parametrize("n", [0, 1, 500, 300_000])
    @pytest.mark.parametrize("distinct", [1, 40, 10**9])
    def test_first_rows(self, n, distinct):
        rng = np.random.default_rng(n)
        a = rng.integers(0, distinct, n) * 2**31
        b = np.where(rng.random(n) < 0.2, np.nan, rng.integers(0, 2, n) * -0.0)
        got = first_rows([equality_values(a), equality_values(b)])
        frame = pd.DataFrame({"a": a, "b": np.where(np.isnan(b), 1.0, 0.0)})
        expected = np.flatnonzero(~frame.duplicated())
        tm.assert_numpy_array_equal(got, expected)

    @pytest.mark.parametrize("sizes", [(1, 3), (20, 30), (300, 900), (9_000, 9_500)])
    @pytest.mark.parametrize("method", ["min", "max", "average", "dense"])
    def test_rank_in_groups_of_any_size(self, sizes, method):
        # insertion, merge and radix sort
        rng = np.random.default_rng(1)
        counts = rng.integers(*sizes, 20)
        keys = rng.permutation(np.repeat(np.arange(20), counts))
        for values in (
            rng.normal(size=len(keys)).round(2) * 1e300,
            rng.integers(-(2**63), 2**63 - 1, len(keys)),
            rng.integers(-9, 9, len(keys)).astype("int8"),
            rng.integers(0, 2**64 - 1, len(keys), dtype=np.uint64),
        ):
            for ascending in (True, False):
                got = grouped_rank(values, [keys], method, ascending)
                grouped = pd.Series(values).groupby(keys)
                expected = grouped.rank(method=method, ascending=ascending)
                tm.assert_numpy_array_equal(got, expected.to_numpy())
