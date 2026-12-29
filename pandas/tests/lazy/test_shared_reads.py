"""Parquet scans of one query that read the same rows are read once."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    scan,
)
from pandas.lazy.physical.scan.parquet import PhysicalParquetScan
from pandas.lazy.physical.scan.shared_reads import _same

pytest.importorskip("pyarrow")


@pytest.fixture
def path(tmp_path):
    n = 5000
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {
            "k": rng.integers(0, 500, n),
            "x": rng.integers(0, 100, n),
            "y": rng.random(n),
            "t": rng.choice(["one", "two", "three"], n),
        }
    )
    path = tmp_path / "data.parquet"
    frame.to_parquet(path, row_group_size=1000)
    return str(path)


@pytest.fixture
def reads(monkeypatch):
    """The columns of each read of a file in one piece."""
    found = []
    read = PhysicalParquetScan._read_whole

    def counted(self, context):
        # (not the plan of the reference, which has no columns pruned)
        if self.columns is not None:
            found.append(self.columns)
        return read(self, context)

    monkeypatch.setattr(PhysicalParquetScan, "_read_whole", counted)
    return found


def _check(query, **kwargs):
    fresh = type(query)(query._plan, query._schema)
    expected = fresh.collect(optimize=False, use_physical_planner=False)
    result = query.collect(**kwargs)
    order = list(result.columns)
    tm.assert_frame_equal(
        result.sort_values(order, ignore_index=True),
        expected.sort_values(order, ignore_index=True),
        check_dtype=False,
    )


def _counted_and_joined(path, count_filter, join_filter):
    counts = (
        scan(path).filter(count_filter).group_by("k").agg(col("x").sum().alias("total"))
    )
    rows = scan(path).filter(join_filter).select("k", "x", "y")
    return rows.join(counts, on="k")


def test_same_filter_is_read_once(path, reads):
    query = _counted_and_joined(path, col("x") > 90, col("x") > 90)
    _check(query)
    # the group-by has a subset of the columns of the join
    assert reads == [("k", "x", "y")]


def test_columns_that_only_the_filter_reads_count(path, reads):
    rows = scan(path).filter((col("x") > 90) & (col("y") > 0.5))
    # (gives k only, a third of the other's columns, but reads as much)
    counts = rows.group_by("k").agg(col("k").count().alias("n"))
    _check(rows.select("k", "x", "y").join(counts, on="k"))
    assert reads == [("k", "x", "y")]


@pytest.mark.parametrize("other", [col("x") > 91, col("x") >= 90, col("x") > 90.0])
def test_other_filters_are_read_apart(path, reads, other):
    _check(_counted_and_joined(path, col("x") > 90, other))
    assert len(reads) == 2


def test_under_a_small_budget(path, reads):
    query = _counted_and_joined(path, col("x") > 90, col("x") > 90)
    _check(query, memory_budget="100KB")


def test_three_users_and_a_computed_column(path):
    rows = scan(path).filter(col("t") == "two")
    query = (
        rows.with_columns(col("y").fill_null(0).alias("z"))
        .join(rows.group_by("k").agg(col("y").max().alias("most")), on="k")
        .join(rows.group_by("k").agg(col("x").min().alias("least")), on="k")
    )
    _check(query)


@pytest.mark.parametrize(
    "left, right, same",
    [
        (col("x") == 1, col("x") == 1, True),
        (col("x") == 1, col("x") == 1.0, False),
        (col("x") == 1, col("x") == True, False),  # noqa: E712
        (col("x") == 1, col("y") == 1, False),
        (col("x").isin([1, 2]), col("x").isin([1, 2]), True),
        (col("x").isin([1, 2]), col("x").isin([1, 3]), False),
    ],
)
def test_same_expression(left, right, same):
    assert _same(left._ir, right._ir) is same
