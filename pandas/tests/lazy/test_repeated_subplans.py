"""Group-bys, distincts and semi joins that a query has several times run once
(planning/repeated_subplans.py)."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    concat,
    lit,
    scan,
    sql,
)
from pandas.lazy.plan import (
    Aggregate,
    Distinct,
    Join,
)
from pandas.lazy.planning import planner
from pandas.lazy.planning.repeated_subplans import share_repeats
from pandas.lazy.walk import each_node


@pytest.fixture(scope="module")
def frame():
    rng = np.random.default_rng(0)
    n = 5_000
    return pd.DataFrame(
        {
            "k": rng.integers(0, 40, n),
            "g": rng.integers(0, 7, n),
            "v": rng.normal(size=n),
            "w": np.where(rng.random(n) < 0.1, np.nan, rng.random(n)),
            "t": rng.choice(["a", "b", "c"], n),
        }
    )


@pytest.fixture(params=["memory", "file"])
def table(request, frame, tmp_path_factory):
    if request.param == "memory":
        return frame.lazy
    path = tmp_path_factory.mktemp("repeats") / "f.parquet"
    frame.to_parquet(path, index=False, row_group_size=1_000)
    return lambda: scan(path)


def renamed(query, end="2"):
    """``query`` with other names for its columns."""
    return query.select(*(col(name).alias(name + end) for name in query.columns))


def nodes(query, kind):
    """The nodes of ``kind`` that run."""
    plan = share_repeats(query._get_optimized_plan())
    return [node for node in each_node(plan) if isinstance(node, kind)]


def check(query, monkeypatch, **options):
    """The result is that of the plan with each copy on its own."""
    found = query.collect(**options)
    with monkeypatch.context() as m:
        m.setattr(planner, "share_repeats", lambda plan, **kwargs: plan)
        expected = query.collect(**options)
    assert len(expected)
    tm.assert_frame_equal(found, expected, rtol=1e-12)


def test_group_by_with_other_names(table, monkeypatch):
    def sums(k, total):
        rows = table().filter(col("g") > 2).select(col("k").alias(k), col("v"))
        return rows.group_by(k).agg(col("v").sum().alias(total))

    query = sums("a", "x").join(
        sums("b", "y").filter(col("y") > 0), left_on="a", right_on="b"
    )
    query = query.filter(col("x") > lit(-1.0)).sort("a")
    assert len(nodes(query, Aggregate)) == 1
    check(query, monkeypatch)


def test_other_aggregates_of_the_same_groups(table, monkeypatch):
    rows = table().filter((col("g") > 2) & (col("k") < 30))
    other = table().filter(col("k") < 30).filter(col("g") > 2)  # (the same rows)
    query = (
        rows.group_by("k")
        .agg(col("v").sum().alias("v"))
        .join(
            other.group_by("k").agg((col("w") * 2).max().alias("w")),
            on="k",
        )
        .join(
            rows.select(col("k").alias("key"), lit(1).alias("one"))
            .group_by("key")
            .agg(col("one").count().alias("n")),
            left_on="k",
            right_on="key",
        )
        .sort("k")
    )
    assert len(nodes(query, Aggregate)) == 1
    check(query, monkeypatch)


def test_totals_of_one_filter(table, monkeypatch):
    parts = [
        table().filter(col("k").between(low, low + 9)).agg(total.alias(name))
        for low in (0, 10)
        for name, total in {
            f"n{low}": col("k").count(),
            f"v{low}": col("v").mean(),
            f"w{low}": col("w").mean(),
        }.items()
    ]
    query = parts[0]
    for part in parts[1:]:
        query = query.join(part, how="cross")
    assert len(nodes(query, Aggregate)) == 2
    check(query, monkeypatch)


def test_distinct_and_semi_join(table, frame, monkeypatch):
    few = pd.DataFrame({"id": [1, 5, 9, 12], "g": [1, 2, 3, 4]})

    def kept(name):
        keys = few.lazy().filter(col("g") < 4).select(col("id").alias(name))
        return table().join(keys, left_on="k", right_on=name, how="semi")

    query = concat([kept("a").select("k", "v"), kept("b").select("k", "v")])
    assert len(nodes(query, Join)) == 1
    check(query, monkeypatch)

    query = (
        renamed(table().select("k", "t").distinct())
        .join(table().select("k", "t").distinct(), left_on="k2", right_on="k")
        .sort("k2", "t2", "t")
    )
    assert len(nodes(query, Distinct)) == 1
    check(query, monkeypatch)


@pytest.mark.parametrize(
    "other",
    [
        lambda q: q.filter(col("g") > 3).group_by("k").agg(col("v").sum().alias("v")),
        lambda q: q.filter(col("g") > 2.0).group_by("k").agg(col("v").sum().alias("v")),
        lambda q: q.filter(col("g") > 2).group_by("g").agg(col("v").sum().alias("v")),
        lambda q: (
            q.limit(4_000)
            .filter(col("g") > 2)
            .group_by("k")
            .agg(col("v").sum().alias("v"))
        ),
        lambda q: (
            q.with_columns(col("v").cum_sum().alias("c"))
            .filter(col("c") > 2)
            .group_by("k")
            .agg(col("v").sum().alias("v"))
        ),
    ],
)
def test_rows_that_differ_are_not_shared(table, monkeypatch, other):
    one = table().filter(col("g") > 2).group_by("k").agg(col("v").sum().alias("v"))
    two = other(table())
    query = concat([one.select("v"), two.select("v")])
    assert len(nodes(query, Aggregate)) == 2
    check(query, monkeypatch)


def test_two_tables_alike_are_two(frame):
    one, two = frame.lazy(), frame.copy().lazy()
    query = concat([q.group_by("k").agg(col("v").sum().alias("v")) for q in (one, two)])
    assert len(nodes(query, Aggregate)) == 2


def test_columns_of_both_sides_of_a_join(frame, monkeypatch):
    # the same column of the same table, on two sides, holds other values
    def both(which):
        joined = frame.lazy().join(frame.lazy(), left_on="k", right_on="g")
        return joined.group_by("t_x").agg(col(which).sum().alias("v"))

    query = concat([both("v_x"), both("v_y")]).select("v")
    assert query.collect()["v"].nunique() == 6
    check(query, monkeypatch)


def test_not_plain_joins(frame):
    few = pd.DataFrame({"id": [1, 5, 9, 12], "x": [1, 2, 3, 4]})
    joined = [
        frame.lazy().join(few.lazy(), left_on="k", right_on="id").select("v", "x")
        for _ in range(2)
    ]
    assert len(nodes(concat(joined), Join)) == 2


def test_copies_keep_their_index(frame, monkeypatch):
    def sums(k):
        rows = frame.lazy().select(col(k), col("v")).filter(col("v") > 0)
        return rows.group_by(k).agg(col("v").sum().alias("v"))

    query = sums("k").join(sums("k").select(col("v").alias("w")), how="cross")
    check(query.select("v", "w"), monkeypatch, preserve_index=True)


def test_sql_subquery_twice(frame, monkeypatch):
    pytest.importorskip("sqlglot")
    query = sql(
        """
        SELECT a.k, total, mean
        FROM (SELECT k, t, sum(v) total FROM f WHERE g < 5 GROUP BY k, t) a,
             (SELECT k, avg(s) mean
              FROM (SELECT k, t, sum(v) s FROM f WHERE g < 5 GROUP BY k, t) x
              GROUP BY k) b
        WHERE a.k = b.k AND total > mean
        ORDER BY a.k, total
        """,
        {"f": frame},
    )
    assert len(nodes(query, Aggregate)) == 2
    check(query, monkeypatch)
