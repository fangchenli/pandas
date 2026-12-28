"""Columns gathered late (pandas/lazy/physical/late.py)."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    lit,
    when,
)
from pandas.lazy.backends.array_eval import ArrayEvaluator
from pandas.lazy.backends.types import n_rows
from pandas.lazy.physical import late
from pandas.lazy.physical.gather import take_all_columns
from pandas.lazy.physical.late import (
    ComputedColumn,
    LateColumn,
    LateColumns,
)

pa = pytest.importorskip("pyarrow")


@pytest.fixture
def rng():
    return np.random.default_rng(11)


@pytest.fixture
def counted(monkeypatch):
    """Late columns from any row count on; fresh statistics."""
    monkeypatch.setattr(late, "_LATE_MIN_ROWS", 0)
    monkeypatch.setitem(late.stats, "made", 0)
    monkeypatch.setitem(late.stats, "gathered", 0)
    monkeypatch.setitem(late.stats, "rows", 0)
    return late.stats


def _columns():
    source = pa.array(["a", "b", "c"], type=pa.large_string())
    out = LateColumns(x=np.arange(4))
    dict.__setitem__(out, "s", LateColumn(source, np.array([2, 0, 0, 1])))
    return out


def test_missing_rows_of_a_source_with_a_missing_text(counted):
    source = pa.array([f"t{i}" for i in range(9)] + [None], type=pa.large_string())
    rows = np.array([3, 9, 0, 1, 1, 2])
    missing = np.array([False, False, True, False, True, False])
    found = LateColumn(source, rows).take_or_missing(np.arange(6), missing)
    assert found.source is source
    assert found.gather().to_pylist() == ["t3", None, None, "t1", None, "t2"]
    # (a copy of the texts, for so few rows)
    whole = LateColumn(source.slice(0, 9), rows % 9)
    assert whole.take_or_missing(np.arange(6), missing) is None


class TestLateColumns:
    @pytest.mark.parametrize(
        "read",
        [
            lambda d: d["s"],
            lambda d: d.get("s"),
            lambda d: dict(d)["s"],
            lambda d: {**d}["s"],
            lambda d: dict(d.items())["s"],
            lambda d: list(d.values())[1],
            lambda d: d.copy()["s"],
            lambda d: ({} | d)["s"],
            lambda d: d.pop("s"),
            lambda d: d.setdefault("s", None),
            lambda d: {k: d[k] for k in d}["s"],
            lambda d: d.popitem()[1],
        ],
    )
    def test_ordinary_reads_give_values(self, read):
        got = read(_columns())
        assert isinstance(got, pa.Array)
        assert got.to_pylist() == ["c", "a", "a", "b"]

    def test_first_read_replaces_the_late_column(self, counted):
        d = _columns()
        assert d.late_names() == ["s"]
        first = d["s"]
        assert d.late_names() == []
        assert d["s"] is first
        assert counted["gathered"] == 1 and counted["rows"] == 4

    def test_raw_reads_do_not_gather(self, counted):
        d = _columns()
        assert isinstance(d.raw_get("s"), LateColumn)
        assert isinstance(dict(d.raw_items())["s"], LateColumn)
        assert n_rows(d) == 4 and "s" in d and list(d) == ["x", "s"]
        assert counted["gathered"] == 0

    @pytest.mark.parametrize(
        "expr, texts",
        [
            (when(col("x") > 1).then(col("x")).otherwise(lit(0)), 0),
            (when(col("x") > 1).then(col("s")).otherwise(lit(None)), 1),
            (lit(1).cast("int64"), 0),
            (col("x").cast("float64") * 2, 0),
            (col("x").rolling_mean(2), 0),
            (col("s").str.upper(), 1),
        ],
        ids=str,
    )
    def test_expression_gathers_what_it_reads(self, counted, expr, texts):
        columns = _columns()
        source, rows = pa.array(["u", "v", "w"]), np.array([0, 1, 2, 2])
        dict.__setitem__(columns, "unread", LateColumn(source, rows))
        ArrayEvaluator(columns).evaluate(expr._ir)
        assert counted["gathered"] == texts
        assert "unread" in columns.late_names()

    def test_computed_column(self, counted):
        source, seen = np.array([5, 6, 7]), []
        column = ComputedColumn(
            lambda rows: seen.append(len(rows)) or source[rows] * 2,
            np.array([2, 0, 0, 1]),
        )
        out = take_all_columns(LateColumns(a=np.arange(4), c=column), np.array([0, 3]))
        assert len(column) == 4 and out.late_names() == ["c"]
        assert column.take(pa.array([1])).gather().tolist() == [10]
        assert out["c"].tolist() == [14, 12]
        assert seen == [1, 2]

    def test_missing_names(self):
        d = _columns()
        assert d.get("nope", 7) == 7 and d.pop("nope", 8) == 8
        with pytest.raises(KeyError):
            d["nope"]
        with pytest.raises(KeyError):
            d.pop("nope")

    def test_take_composes(self, counted):
        d = _columns()
        out = take_all_columns(d, np.array([3, 0]))
        assert isinstance(out, LateColumns) and out.late_names() == ["s"]
        assert counted["gathered"] == 0
        again = take_all_columns(out, pa.array([1, 1, 0]))
        assert again["x"].tolist() == [0, 0, 3]
        assert again["s"].to_pylist() == ["c", "c", "b"]
        assert counted["gathered"] == 1 and counted["rows"] == 3

    def test_with_late(self):
        plain = {"x": np.arange(2)}
        assert late.with_late(plain) is plain
        wrapped = late.with_late({"s": dict.__getitem__(_columns(), "s")})
        assert isinstance(wrapped, LateColumns)


def _tables(rng, n=3000, missing=False):
    fact = pd.DataFrame(
        {
            "k": rng.integers(0, 200, n),
            "v": rng.random(n),
            "w": rng.integers(0, 1000, n),
        }
    )
    names = [f"name-{i:04d}" for i in range(200)]
    if missing:
        names[7] = None
    dim = pd.DataFrame(
        {
            "k": np.arange(200),
            "name": pd.array(names, dtype="string[pyarrow]"),
            "city": pd.array(
                [f"city{i % 13}" for i in range(200)], dtype="string[pyarrow]"
            ),
            "x": rng.random(200),
        }
    )
    return fact, dim


class TestQueries:
    def test_join_then_top_k_gathers_kept_rows_only(self, rng, counted):
        fact, dim = _tables(rng)
        got = (
            fact.lazy()
            .join(dim.lazy(), on="k")
            .select(col("name"), col("city"), col("v"), col("w"))
            .sort("v", "w", descending=True)
            .head(10)
            .collect(use_physical_planner=True)
        )
        want = (
            fact.merge(dim, on="k")[["name", "city", "v", "w"]]
            .sort_values(["v", "w"], ascending=False)
            .head(10)
        )
        tm.assert_frame_equal(
            got.reset_index(drop=True), want.reset_index(drop=True), check_dtype=False
        )
        assert counted["made"] > 0
        assert counted["rows"] == 20  # two string columns, ten rows

    def test_sort_key_is_a_late_column(self, rng, counted):
        fact, dim = _tables(rng)
        got = (
            fact.lazy()
            .join(dim.lazy(), on="k")
            .select(col("name"), col("city"), col("w"))
            .sort("name", "w")
            .head(7)
            .collect(use_physical_planner=True)
        )
        want = (
            fact.merge(dim, on="k")[["name", "city", "w"]]
            .sort_values(["name", "w"], kind="stable")
            .head(7)
        )
        tm.assert_frame_equal(
            got.reset_index(drop=True)[["name", "w"]],
            want.reset_index(drop=True)[["name", "w"]],
            check_dtype=False,
        )

    def test_expression_reads_a_late_column(self, rng, counted):
        fact, dim = _tables(rng, n=500)
        got = (
            fact.lazy()
            .join(dim.lazy(), on="k")
            .select(col("name").str.upper().alias("big"), col("city"), col("w"))
            .collect(use_physical_planner=True)
        )
        j = fact.merge(dim, on="k")
        want = pd.DataFrame({"big": j["name"].str.upper(), "city": j["city"]})
        tm.assert_frame_equal(got[["big", "city"]], want, check_dtype=False)

    def test_filter_after_join_keeps_late_columns_correct(self, rng, counted):
        fact, dim = _tables(rng)
        got = (
            fact.lazy()
            .join(dim.lazy(), on="k")
            .filter(col("v") > 0.97)
            .select(col("name"), col("city"), col("v"))
            .collect(use_physical_planner=True)
        )
        j = fact.merge(dim, on="k")
        want = j[j["v"] > 0.97][["name", "city", "v"]].reset_index(drop=True)
        tm.assert_frame_equal(got.reset_index(drop=True), want, check_dtype=False)

    def test_projection_passes_late_columns_on(self, rng, counted):
        # filter, projection and top rows above a join, run as one pipeline
        left = pd.DataFrame({"k": rng.integers(0, 50, 5_000), "v": rng.random(5_000)})
        names = pd.Series([f"name {i}" for i in range(50)], dtype="str")
        right = pd.DataFrame({"k": np.arange(50), "name": names, "other": names})
        query = (
            left.lazy()
            .join(right.lazy(), on="k")
            .filter(col("v") > 0.5)
            .select((col("v") * 2).alias("double"), col("name").alias("n"), "other")
            .filter(col("double") < 1.01)
            .select("double", "n")
        )
        result = query.collect()
        expected = query.collect(optimize=False, use_physical_planner=False)
        tm.assert_frame_equal(result, expected)
        assert counted["rows"] <= len(result)

    @pytest.mark.parametrize("missing", [False, True])
    def test_dependent_group_keys_under_top_k(self, rng, counted, missing):
        fact, dim = _tables(rng, missing=missing)
        got = (
            fact.lazy()
            .join(dim.lazy(), on="k")
            .group_by("k", "name", "city")
            .agg(col("v").sum().alias("total"))
            .sort("total", descending=True)
            .head(5)
            .collect(use_physical_planner=True)
        )
        want = (
            fact.merge(dim, on="k")
            .groupby(["k", "name", "city"], as_index=False)
            .agg(total=("v", "sum"))
            .sort_values("total", ascending=False)
            .head(5)
        )
        tm.assert_frame_equal(
            got.reset_index(drop=True), want.reset_index(drop=True), check_dtype=False
        )

    def test_option_off(self, rng, counted):
        fact, dim = _tables(rng)
        lazy = (
            fact.lazy()
            .join(dim.lazy(), on="k")
            .select(col("name"), col("v"))
            .sort("v")
            .head(3)
        )
        on = lazy.collect(use_physical_planner=True)
        made = counted["made"]
        assert made > 0
        with pd.option_context("compute.lazy.late_gather", False):
            off = lazy.collect(use_physical_planner=True)
        assert counted["made"] == made
        tm.assert_frame_equal(on, off)

    def test_shared_subplan_read_twice(self, rng, counted):
        fact, dim = _tables(rng, n=1500)
        joined = fact.lazy().join(dim.lazy(), on="k")
        best = joined.group_by("k").agg(col("v").max().alias("v"))
        got = (
            joined.join(best, on=["k", "v"])
            .select(col("name"), col("city"), col("k"), col("v"))
            .sort("k")
            .collect(use_physical_planner=True)
        )
        j = fact.merge(dim, on="k")
        want = (
            j.merge(j.groupby("k", as_index=False).agg(v=("v", "max")), on=["k", "v"])[
                ["name", "city", "k", "v"]
            ]
            .sort_values("k")
            .reset_index(drop=True)
        )
        tm.assert_frame_equal(got.reset_index(drop=True), want, check_dtype=False)


def _pages(rng, n=4000, storage="str"):
    urls = np.array([f"https://example.org/section/{i:05d}/page" for i in range(900)])
    weights = np.arange(1, 901, dtype=np.float64)
    picked = rng.choice(900, size=n, p=weights / weights.sum())
    return pd.DataFrame(
        {
            "url": pd.array(urls[picked], dtype=storage),
            "one": np.ones(n, dtype=np.int64),
            "x": rng.integers(0, 50, n),
        }
    )


class TestGroupKeysUnderTopK:
    """A text group key is gathered for the groups a top-k keeps, not for
    every group (ClickBench q34: 693K URLs grouped, ten returned)."""

    @pytest.mark.parametrize("storage", ["str", "string[pyarrow]"])
    @pytest.mark.parametrize("keys", [["url"], ["one", "url"]])
    @pytest.mark.parametrize("selective", [False, True])
    def test_kept_groups_only(self, rng, counted, storage, keys, selective):
        frame = _pages(rng, storage=storage)
        lazy = frame.lazy()
        eager = frame
        if selective:
            lazy = lazy.filter(col("x") < 40)
            eager = frame[frame["x"] < 40]
        query = (
            lazy.group_by(*keys)
            .agg(col("x").count().alias("c"), col("x").sum().alias("s"))
            .sort("c", "s", *keys, descending=[True, True] + [False] * len(keys))
            .head(7)
        )
        expected = (
            eager.groupby(keys, sort=False)
            .agg(c=("x", "count"), s=("x", "sum"))
            .reset_index()
            .sort_values(
                ["c", "s", *keys], ascending=[False, False] + [True] * len(keys)
            )
            .head(7)
            .reset_index(drop=True)
        )
        tm.assert_frame_equal(query.collect(use_physical_planner=False), expected)
        counted["gathered"] = counted["rows"] = 0
        result = query.collect(use_physical_planner=True)
        tm.assert_frame_equal(result, expected)
        groups = eager.groupby(keys).ngroups
        assert groups > 500
        # the key is read once in full to order ties, or not at all; it is
        # never gathered for every group AND again for the kept ones (the
        # filter's own late column is read once more, to be grouped)
        assert counted["rows"] <= groups + 7 + (len(eager) if selective else 0)

    def test_top_k_on_the_count_alone_gathers_k_keys(self, rng, counted):
        frame = _pages(rng)
        query = (
            frame.lazy()
            .group_by("url")
            .agg(col("x").count().alias("c"))
            .top_k(5, by="c")
        )
        result = query.collect(use_physical_planner=True)
        assert counted["rows"] == 5
        counts = frame.groupby("url")["x"].count()
        assert sorted(result["c"], reverse=True) == sorted(counts, reverse=True)[:5]
        assert all(
            counts[u] == c for u, c in zip(result["url"], result["c"], strict=True)
        )

    def test_every_group_returned(self, rng, counted):
        frame = _pages(rng)
        result = (
            frame.lazy()
            .group_by("url")
            .agg(col("x").count().alias("c"))
            .collect(use_physical_planner=True)
        )
        expected = frame.groupby("url", sort=False).agg(c=("x", "count")).reset_index()
        tm.assert_frame_equal(result, expected)


class TestFilteredTextKeyHashedInPlace:
    """A long text group key over the few rows a filter kept is hashed where
    its strings lie, not copied first (ClickBench q14: 200K of 2M search
    phrases)."""

    @pytest.fixture
    def parallel(self, monkeypatch):
        from pandas.lazy.physical.groupby import gates as groupby_gates

        monkeypatch.setattr(groupby_gates, "PARALLEL_FACTORIZE_MIN_ROWS", 16)
        monkeypatch.setattr(groupby_gates, "PARALLEL_GROUPBY_MIN_ROWS", 16)
        with pd.option_context("compute.lazy.threads", 4):
            yield

    @pytest.mark.parametrize("storage", ["str", "string[pyarrow]"])
    def test_grouped_without_gathering_the_key(
        self, rng, counted, parallel, monkeypatch, storage
    ):
        from pandas.lazy.physical.groupby import coded as groupby_coded

        hashed = []
        real = groupby_coded.late_text_key_codes

        def spy(column, *args):
            found = real(column, *args)
            hashed.append(found is not None)
            return found

        monkeypatch.setattr(groupby_coded, "late_text_key_codes", spy)
        frame = _pages(rng, n=20_000, storage=storage)
        frame["user"] = rng.integers(0, 10**12, len(frame)) % 300 * 10**9
        kept = frame[frame["x"] < 5]
        query = (
            frame.lazy()
            .filter(col("x") < 5)
            .group_by("url")
            .agg(
                col("user").n_unique().alias("u"),
                col("x").count().alias("c"),
            )
            .sort("u", "c", "url", descending=[True, True, False])
            .head(10)
        )
        expected = (
            kept.groupby("url", sort=False)
            .agg(u=("user", "nunique"), c=("x", "count"))
            .reset_index()
            .sort_values(["u", "c", "url"], ascending=[False, False, True])
            .head(10)
            .reset_index(drop=True)
        )
        result = query.collect(use_physical_planner=True)
        tm.assert_frame_equal(result, expected, check_dtype=False)
        assert hashed == [True]
        # the kept rows' keys are never copied out: only the groups' keys and
        # those of the result
        assert counted["rows"] <= kept["url"].nunique() + 10

    def test_short_keys_are_gathered(self, rng, counted, parallel):
        frame = pd.DataFrame(
            {
                "k": pd.array(rng.choice(["a", "b", "c"], 20_000), dtype="str"),
                "x": rng.integers(0, 50, 20_000),
            }
        )
        result = (
            frame.lazy()
            .filter(col("x") < 5)
            .group_by("k")
            .agg(col("x").sum().alias("s"))
            .collect(use_physical_planner=True)
        )
        kept = frame[frame["x"] < 5]
        expected = kept.groupby("k", sort=False).agg(s=("x", "sum")).reset_index()
        tm.assert_frame_equal(result, expected, check_dtype=False)
