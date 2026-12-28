"""
Tests for pandas.lazy sort and limit operations.
"""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col


class TestSortPlanNode:
    """Tests for the Sort plan node."""

    def test_sort_repr(self):
        from pandas.lazy.plan import (
            DataFrameSource,
            Sort,
        )

        df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        source = DataFrameSource(df)
        sort = Sort(source, (col("a"),), (False,))
        result = repr(sort)
        assert "Sort" in result
        assert "a:asc" in result

    def test_sort_repr_descending(self):
        from pandas.lazy.plan import (
            DataFrameSource,
            Sort,
        )

        df = pd.DataFrame({"a": [1, 2]})
        source = DataFrameSource(df)
        sort = Sort(source, (col("a"),), (True,))
        result = repr(sort)
        assert "a:desc" in result

    def test_sort_schema_unchanged(self):
        from pandas.lazy.plan import (
            DataFrameSource,
            Sort,
        )

        df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
        source = DataFrameSource(df)
        sort = Sort(source, (col("a"),), (False,))
        schema = sort.resolve_schema()
        assert "a" in schema
        assert "b" in schema

    def test_sort_children(self):
        from pandas.lazy.plan import (
            DataFrameSource,
            Sort,
        )

        df = pd.DataFrame({"a": [1]})
        source = DataFrameSource(df)
        sort = Sort(source, (col("a"),), (False,))
        assert sort.children() == [source]


class TestLimitPlanNode:
    """Tests for the Limit plan node."""

    def test_limit_repr(self):
        from pandas.lazy.plan import (
            DataFrameSource,
            Limit,
        )

        df = pd.DataFrame({"a": [1, 2, 3]})
        source = DataFrameSource(df)
        limit = Limit(source, 5)
        assert repr(limit) == "Limit(n=5)"

    def test_limit_repr_with_offset(self):
        from pandas.lazy.plan import (
            DataFrameSource,
            Limit,
        )

        df = pd.DataFrame({"a": [1, 2, 3]})
        source = DataFrameSource(df)
        limit = Limit(source, 5, offset=10)
        assert repr(limit) == "Limit(n=5, offset=10)"

    def test_limit_schema_unchanged(self):
        from pandas.lazy.plan import (
            DataFrameSource,
            Limit,
        )

        df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
        source = DataFrameSource(df)
        limit = Limit(source, 1)
        schema = limit.resolve_schema()
        assert "a" in schema
        assert "b" in schema


class TestLazyDataFrameSort:
    """Tests for LazyDataFrame.sort()."""

    @pytest.fixture
    def sample_df(self):
        return pd.DataFrame(
            {
                "a": [3, 1, 4, 1, 5],
                "b": ["c", "a", "d", "b", "e"],
                "c": [10.0, 20.0, 30.0, 40.0, 50.0],
            }
        )

    def test_sort_single_column_asc(self, sample_df):
        result = sample_df.lazy().sort("a").collect()
        expected = sample_df.sort_values("a").reset_index(drop=True)
        tm.assert_frame_equal(result, expected)

    def test_sort_single_column_desc(self, sample_df):
        result = sample_df.lazy().sort("a", descending=True).collect()
        expected = sample_df.sort_values("a", ascending=False).reset_index(drop=True)
        tm.assert_frame_equal(result, expected)

    def test_sort_multiple_columns(self, sample_df):
        result = sample_df.lazy().sort("a", "b").collect()
        expected = sample_df.sort_values(["a", "b"]).reset_index(drop=True)
        tm.assert_frame_equal(result, expected)

    def test_sort_multiple_columns_mixed_order(self, sample_df):
        result = sample_df.lazy().sort("a", "b", descending=[True, False]).collect()
        expected = sample_df.sort_values(
            ["a", "b"], ascending=[False, True]
        ).reset_index(drop=True)
        tm.assert_frame_equal(result, expected)

    def test_sort_with_expr(self, sample_df):
        result = sample_df.lazy().sort(col("a")).collect()
        expected = sample_df.sort_values("a").reset_index(drop=True)
        tm.assert_frame_equal(result, expected)

    def test_sort_empty_raises(self, sample_df):
        with pytest.raises(ValueError, match="requires at least one column"):
            sample_df.lazy().sort()

    def test_sort_descending_length_mismatch_raises(self, sample_df):
        with pytest.raises(ValueError, match="Length of descending"):
            sample_df.lazy().sort("a", "b", descending=[True])


class TestLazyDataFrameHead:
    """Tests for LazyDataFrame.head()."""

    @pytest.fixture
    def sample_df(self):
        return pd.DataFrame(
            {
                "a": list(range(10)),
                "b": list("abcdefghij"),
            }
        )

    def test_head_default(self, sample_df):
        result = sample_df.lazy().head().collect()
        expected = sample_df.head(5).reset_index(drop=True)
        tm.assert_frame_equal(result, expected)

    def test_head_n(self, sample_df):
        result = sample_df.lazy().head(3).collect()
        expected = sample_df.head(3).reset_index(drop=True)
        tm.assert_frame_equal(result, expected)

    def test_head_zero(self, sample_df):
        result = sample_df.lazy().head(0).collect()
        expected = sample_df.head(0).reset_index(drop=True)
        tm.assert_frame_equal(result, expected)

    def test_head_larger_than_df(self, sample_df):
        result = sample_df.lazy().head(100).collect()
        expected = sample_df.head(100).reset_index(drop=True)
        tm.assert_frame_equal(result, expected)

    def test_head_negative_raises(self, sample_df):
        with pytest.raises(ValueError, match="must be non-negative"):
            sample_df.lazy().head(-1)


class TestLazyDataFrameTail:
    """Tests for LazyDataFrame.tail()."""

    @pytest.fixture
    def sample_df(self):
        return pd.DataFrame(
            {
                "a": list(range(10)),
                "b": list("abcdefghij"),
            }
        )

    def test_tail_default(self, sample_df):
        result = sample_df.lazy().tail().collect()
        expected = sample_df.tail(5).reset_index(drop=True)
        tm.assert_frame_equal(result, expected)

    def test_tail_n(self, sample_df):
        result = sample_df.lazy().tail(3).collect()
        expected = sample_df.tail(3).reset_index(drop=True)
        tm.assert_frame_equal(result, expected)

    def test_tail_zero(self, sample_df):
        result = sample_df.lazy().tail(0).collect()
        expected = sample_df.tail(0).reset_index(drop=True)
        tm.assert_frame_equal(result, expected)

    def test_tail_larger_than_df(self, sample_df):
        result = sample_df.lazy().tail(100).collect()
        expected = sample_df.tail(100).reset_index(drop=True)
        tm.assert_frame_equal(result, expected)

    def test_tail_negative_raises(self, sample_df):
        with pytest.raises(ValueError, match="must be non-negative"):
            sample_df.lazy().tail(-1)


class TestLazyDataFrameLimit:
    """Tests for LazyDataFrame.limit()."""

    @pytest.fixture
    def sample_df(self):
        return pd.DataFrame(
            {
                "a": list(range(10)),
            }
        )

    def test_limit_is_alias_for_head(self, sample_df):
        result1 = sample_df.lazy().limit(3).collect()
        result2 = sample_df.lazy().head(3).collect()
        tm.assert_frame_equal(result1, result2)


class TestSortWithOtherOperations:
    """Tests for combining sort with filter, select, etc."""

    @pytest.fixture
    def sample_df(self):
        return pd.DataFrame(
            {
                "category": ["A", "B", "A", "B", "A"],
                "value": [30, 10, 20, 40, 50],
            }
        )

    def test_filter_then_sort(self, sample_df):
        result = sample_df.lazy().filter(col("category") == "A").sort("value").collect()
        filtered = sample_df[sample_df["category"] == "A"]
        expected = filtered.sort_values("value").reset_index(drop=True)
        tm.assert_frame_equal(result, expected)

    def test_sort_then_head(self, sample_df):
        result = sample_df.lazy().sort("value").head(3).collect()
        expected = sample_df.sort_values("value").head(3).reset_index(drop=True)
        tm.assert_frame_equal(result, expected)

    def test_sort_descending_then_head(self, sample_df):
        result = sample_df.lazy().sort("value", descending=True).head(2).collect()
        expected = (
            sample_df.sort_values("value", ascending=False)
            .head(2)
            .reset_index(drop=True)
        )
        tm.assert_frame_equal(result, expected)

    def test_filter_sort_head(self, sample_df):
        result = (
            sample_df.lazy()
            .filter(col("value") > 15)
            .sort("value", descending=True)
            .head(2)
            .collect()
        )
        filtered = sample_df[sample_df["value"] > 15]
        expected = (
            filtered.sort_values("value", ascending=False)
            .head(2)
            .reset_index(drop=True)
        )
        tm.assert_frame_equal(result, expected)

    def test_with_columns_then_sort(self, sample_df):
        result = (
            sample_df.lazy()
            .with_columns((col("value") * 2).alias("double_value"))
            .sort("double_value")
            .collect()
        )
        expected = sample_df.copy()
        expected["double_value"] = expected["value"] * 2
        expected = expected.sort_values("double_value").reset_index(drop=True)
        tm.assert_frame_equal(result, expected)

    def test_group_by_then_sort(self, sample_df):
        result = (
            sample_df.lazy()
            .group_by("category")
            .agg(col("value").sum().alias("total"))
            .sort("total", descending=True)
            .collect()
        )
        grouped = sample_df.groupby("category")["value"].sum().reset_index()
        grouped.columns = ["category", "total"]
        expected = grouped.sort_values("total", ascending=False).reset_index(drop=True)
        tm.assert_frame_equal(result, expected)


class TestSortByExpression:
    """Tests for sorting by computed expressions."""

    def test_sort_by_arithmetic(self):
        df = pd.DataFrame(
            {
                "a": [1, 2, 3],
                "b": [3, 1, 2],
            }
        )
        result = df.lazy().sort(col("a") + col("b")).collect()
        # a+b = [4, 3, 5], sorted order: row1, row0, row2
        expected = df.iloc[[1, 0, 2]].reset_index(drop=True)
        tm.assert_frame_equal(result, expected)

    def test_sort_by_negated_column(self):
        df = pd.DataFrame({"a": [1, 3, 2]})
        result = df.lazy().sort(-col("a")).collect()
        # -a = [-1, -3, -2], sorted: row1, row2, row0
        expected = df.iloc[[1, 2, 0]].reset_index(drop=True)
        tm.assert_frame_equal(result, expected)


class TestTopKCandidates:
    """``first_in_order`` is the head of ``row_order``."""

    @pytest.mark.parametrize("seed", range(40))
    def test_is_the_head_of_the_full_sort(self, seed, monkeypatch):
        import pyarrow as pa

        from pandas.lazy.physical.sort import order

        rng = np.random.default_rng(seed)
        if seed % 2:
            monkeypatch.setattr(order, "_TOPK_PREFILTER_MIN_ROWS", 0)
            monkeypatch.setattr(order, "_TOPK_PREFILTER_CHUNK_ROWS", 64)
        n = int(rng.choice([40, 3_000, 70_000]))
        k = int(rng.choice([1, 3, 10, 100]))
        kind = seed % 4
        if kind == 0:
            first = rng.integers(0, int(rng.choice([3, 50, 10**6])), n)
        elif kind == 1:
            first = rng.random(n).round(int(rng.choice([1, 3, 9])))
        elif kind == 2:
            first = rng.random(n)
            first[rng.random(n) < rng.choice([0.01, 0.999])] = np.nan
        else:
            first = rng.integers(-5, 5, n).astype(float)
        second = rng.integers(0, 5, n)
        third = pa.array(rng.integers(0, 3, n)) if seed % 3 else rng.random(n)
        descending = tuple(bool(x) for x in rng.integers(0, 2, 3))
        keys = [first, second, third]
        got = np.asarray(order.first_in_order(keys, descending, k))
        want = np.asarray(order.row_order(keys, descending)[:k])
        tm.assert_numpy_array_equal(got, want)

    @pytest.mark.parametrize("seed", range(20))
    def test_after_a_key_that_is_mostly_one_value(self, seed, monkeypatch):
        import pyarrow as pa

        from pandas.lazy.physical.sort import order

        rng = np.random.default_rng(seed)
        n, k = 5_000, int(rng.choice([1, 10, 100]))
        missing = rng.random(n) < (0 if seed % 2 else 0.2)
        flags = rng.random(n) < 0.05
        amounts = np.where(missing, np.nan, rng.integers(0, 2_000, n) / 4)
        names = np.array(["same name, " * 2 + str(i) for i in rng.integers(0, 60, n)])
        keys = [missing, flags, pa.array(names), amounts, rng.integers(0, 4, n)]
        if seed % 4 > 1:
            keys[2:4] = amounts, pa.array(names)
        descending = (False, bool(seed % 3), *(rng.random(3) < 0.5).tolist())
        found = []
        whole = order._candidates

        def candidates(*args):
            found.append(whole(*args))
            return found[-1]

        monkeypatch.setattr(order, "_candidates", candidates)
        got = np.asarray(order.first_in_order(keys, descending, k))
        want = np.asarray(order.row_order(keys, descending)[:k])
        tm.assert_numpy_array_equal(got, want)
        assert len(found) == 1
        if descending[1] and k < 100:
            assert len(found[0]) < n // 10

    @pytest.mark.parametrize("threads", [1, 4])
    def test_strictly_increasing_chunks(self, threads, monkeypatch):
        import pandas as pd
        from pandas.lazy.backends.numpy import join as njoin

        monkeypatch.setattr(njoin, "_INCREASING_MIN_ROWS", 7)
        with pd.option_context("compute.lazy.threads", threads):
            for n in (2, 3, 29, 64, 1001):
                arr = np.arange(n, dtype=np.int64) * 3
                assert njoin.strictly_increasing(arr)
                assert njoin.strictly_increasing(arr.astype(np.int32))
                assert njoin.strictly_increasing(arr[::-1][::-1][: n // 2 + 1])
                for at in range(1, n, max(1, n // 13)):
                    bad = arr.copy()
                    bad[at] = bad[at - 1]
                    assert not njoin.strictly_increasing(bad)


class TestTiedRows:
    @pytest.mark.parametrize(
        "values, same",
        [
            (np.array([1.0, np.nan, np.nan, 2.0]), True),
            (np.array([1.0, 0.0, -0.0, 2.0]), False),
            (np.array([1, 5, 5, 2]), True),
            (np.array([1, 5, 6, 2]), False),
            (np.array(["2020", "NaT", "NaT", "2021"], dtype="M8[us]"), True),
            # (objects are not compared)
            (np.array(["a", "b", "b", "c"], dtype=object), False),
            (["a", None, None, "c"], True),
            (["a", "b", "c", "c"], False),
            ([1.0, float("nan"), float("nan"), 2.0], True),
            ([1.0, float("nan"), None, 2.0], False),
        ],
    )
    def test_tied_rows_that_differ(self, values, same):
        pa = pytest.importorskip("pyarrow")
        from pandas.lazy.physical.base import TiesSeen
        from pandas.lazy.physical.sort.ties import check_tied

        if isinstance(values, list):
            values = pa.array(values)
        columns = {"k": np.array([1, 2, 2, 3]), "v": values}
        tied = np.array([False, True, False])
        if same:
            check_tied(columns, tied)
        else:
            with pytest.raises(TiesSeen):
                check_tied(columns, tied)

    @pytest.mark.parametrize("ties", [3, 40, 5_000])
    def test_top_k_looks_at_all_rows_that_tie(self, ties):
        # the rows that tie at the cut are the same but for the last one
        n = 20_000
        frame = pd.DataFrame({"k": np.arange(n) % 50, "v": np.arange(n)})
        frame.loc[frame["v"] < ties, ["k", "v"]] = -1
        frame.loc[ties, ["k", "v"]] = [-1, 7]
        other = pd.DataFrame({"k": np.arange(-1, 50), "w": 1.0})
        got = frame.lazy().join(other.lazy(), on="k").sort("k").head(2).collect()
        expected = frame.merge(other, on="k").sort_values("k", kind="stable").head(2)
        tm.assert_frame_equal(got, expected.reset_index(drop=True))
