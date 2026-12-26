"""A table of one row is joined to the groups, not to the rows (``OneRowJoinsLater``),
and the query gives what the plain plan gives."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col

pa = pytest.importorskip("pyarrow")


@pytest.fixture(params=[None, "pyarrow", "numpy_nullable"])
def frame(request):
    rng = np.random.default_rng(0)
    out = pd.DataFrame(
        {
            "g": rng.integers(0, 50, 5_000),
            "t": pd.Series(rng.choice(["a", "b", None], 5_000), dtype="str"),
            "v": rng.integers(0, 99, 5_000),
            "f": np.where(rng.random(5_000) < 0.1, np.nan, rng.random(5_000)),
            "d": pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 9), "D"),
        }
    )
    if request.param is not None:
        out = out.convert_dtypes(dtype_backend=request.param)
    return out


def _check(query, moved=True):
    plan = query.explain()
    (groups,) = (line for line in plan.splitlines() if "group_by=['g'" in line)
    crosses = [line for line in plan.splitlines() if "how='cross'" in line]
    above = [line.index("Join") <= groups.index("Aggregate") for line in crosses]
    assert crosses and all(above) == moved
    for physical in (True, False):
        got = query.collect(use_physical_planner=physical)
        want = query.collect(optimize=False, use_physical_planner=False)
        tm.assert_frame_equal(got, want)
    return got


def _aggregated(frame):
    return frame.lazy().agg(
        *(col(c).max().alias(f"max_{c}") for c in ("t", "v", "f", "d")),
        col("v").sum().alias("total"),
    )


@pytest.mark.parametrize("left", [True, False])
@pytest.mark.parametrize("func", ["min", "max"])
@pytest.mark.parametrize("name", ["max_t", "max_v", "max_f", "max_d", "total"])
def test_value_beside_the_groups(frame, name, func, left):
    rows, row = frame.lazy(), _aggregated(frame)
    joined = rows.join(row, how="cross") if left else row.join(rows, how="cross")
    query = joined.group_by("g", "t").agg(
        col("v").sum().alias("s"),
        getattr(col(name), func)().alias("one"),
        col("f").max().alias("most"),
    )
    got = _check(query)
    assert list(got.columns) == ["g", "t", "s", "one", "most"]
    assert got["one"].nunique() == 1


def test_filter_on_the_value(frame):
    query = (
        frame.lazy()
        .join(_aggregated(frame), how="cross")
        .select("g", (col("v") * 2).alias("w"), (col("total") * 0.04).alias("part"))
        .group_by("g")
        .agg(col("w").sum().alias("s"), col("part").max().alias("part"))
        .filter(col("s") > col("part"))
    )
    got = _check(query)
    assert 0 < len(got) < 50


def test_two_tables_of_one_row(frame):
    first = _aggregated(frame).select(col("total").alias("a"))
    second = _aggregated(frame).select(col("max_v").alias("b"))
    query = (
        frame.lazy()
        .join(first, how="cross")
        .join(second, how="cross")
        .group_by("g")
        .agg(
            col("a").min().alias("a"),
            col("b").max().alias("b"),
            col("v").sum().alias("s"),
        )
    )
    _check(query)
    both = frame.lazy().join(first.join(second, how="cross"), how="cross")
    _check(
        both.group_by("g").agg(
            col("a").min().alias("a"),
            col("b").max().alias("b"),
            col("v").sum().alias("s"),
        )
    )


def test_names_on_both_sides(frame):
    row = frame.lazy().agg(col("v").max().alias("v"), col("f").min().alias("g"))
    query = (
        frame.lazy()
        .join(row, how="cross", suffix=("", "_one"))
        .group_by("g")
        .agg(col("v").sum().alias("v_one"), col("v_one").max().alias("v"))
    )
    _check(query)


def test_no_rows_and_a_missing_value(frame):
    row = _aggregated(frame)
    empty = _aggregated(frame.iloc[:0])
    aggs = [col("v").sum().alias("s"), col("max_v").max().alias("one")]
    none = frame.iloc[:0].lazy().join(row, how="cross").group_by("g").agg(*aggs)
    assert len(_check(none)) == 0
    missing = frame.lazy().join(empty, how="cross").group_by("g").agg(*aggs)
    assert _check(missing)["one"].isna().all()


def test_left_as_it_is(frame):
    rows = frame.lazy().join(_aggregated(frame), how="cross")
    _check(rows.group_by("g").agg(col("total").sum().alias("s")), moved=False)
    _check(rows.group_by("g").agg(col("total").max().alias("s")), moved=False)
    _check(
        rows.group_by("g", "total").agg(
            col("v").sum().alias("s"), col("max_v").max().alias("one")
        ),
        moved=False,
    )
    mixed = rows.select("g", "v", (col("v") + col("total")).alias("both"))
    _check(
        mixed.group_by("g").agg(
            col("v").sum().alias("s"), col("both").max().alias("one")
        ),
        moved=False,
    )
    several = frame.iloc[:3][["v"]].rename(columns={"v": "w"}).lazy()
    _check(
        frame.lazy()
        .join(several, how="cross")
        .group_by("g")
        .agg(col("v").sum().alias("s"), col("w").max().alias("one")),
        moved=False,
    )
