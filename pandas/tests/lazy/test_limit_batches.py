"""A limit over a file that is read in batches, with steps above and below it.

A scan with a limit above hands on a batch per row group. What works on one
batch at a time must neither count nor number the rows of a batch only.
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

pytest.importorskip("pyarrow")

COLLECT = {
    "default": {"use_physical_planner": False},
    "physical": {"use_physical_planner": True},
    "unoptimized": {"use_physical_planner": True, "optimize": False},
}


@pytest.fixture(scope="module")
def table(tmp_path_factory):
    rng = np.random.default_rng(2)
    df = pd.DataFrame({"a": rng.integers(0, 9, 200), "b": rng.normal(size=200)})
    path = tmp_path_factory.mktemp("batches") / "t.parquet"
    df.to_parquet(path, row_group_size=7)
    return df, str(path)


def _centered(column):
    return column - column.mean()


CASES = {
    "head_filter": (
        lambda f: f.head(60).filter(col("a") > 4),
        lambda d: d.head(60).query("a > 4"),
    ),
    "head_filter_select": (
        lambda f: f.head(60).filter(col("a") > 4).select((col("b") * 2).alias("c")),
        lambda d: (d.head(60).query("a > 4")[["b"]] * 2).set_axis(["c"], axis=1),
    ),
    "head_filter_head": (
        lambda f: f.head(60).filter(col("a") > 4).head(20),
        lambda d: d.head(60).query("a > 4").head(20),
    ),
    "head_head": (lambda f: f.head(30).head(50), lambda d: d.head(30)),
    "filter_head": (
        lambda f: f.filter(col("a") > 4).head(40),
        lambda d: d.query("a > 4").head(40),
    ),
    "slice": (lambda f: f.slice(20, 40), lambda d: d.iloc[20:60]),
    "filter_slice": (
        lambda f: f.filter(col("a") > 4).slice(20, 40),
        lambda d: d.query("a > 4").iloc[20:60],
    ),
    "filter_every": (
        lambda f: f.filter(col("a") > 1).head(90).gather_every(4, 1),
        lambda d: d.query("a > 1").head(90).iloc[1::4],
    ),
    "filter_head_row_index": (
        lambda f: f.filter(col("a") > 4).head(40).with_row_index("i").select("i", "b"),
        lambda d: (
            d.query("a > 4").head(40)[["b"]].reset_index(drop=True).rename_axis("i")
        ).reset_index(),
    ),
    "running_total_head": (
        lambda f: f.filter(col("a") > 4).select(col("a").cum_sum().alias("c")).head(50),
        lambda d: d.query("a > 4")[["a"]].cumsum().head(50).set_axis(["c"], axis=1),
    ),
    "head_centered": (
        lambda f: (
            f.filter(col("a") > 1).head(50).select(_centered(col("b")).alias("c"))
        ),
        lambda d: _centered(d.query("a > 1").head(50)[["b"]]).set_axis(["c"], axis=1),
    ),
    "above_mean_head": (
        lambda f: f.filter(col("a") > 1).filter(col("b") > col("b").mean()).head(50),
        lambda d: d.query("a > 1").query("b > b.mean()").head(50),
    ),
    "head_above_mean": (
        lambda f: f.filter(col("a") > 1).head(50).filter(col("b") > col("b").mean()),
        lambda d: d.query("a > 1").head(50).query("b > b.mean()"),
    ),
}


@pytest.mark.parametrize("how", list(COLLECT))
@pytest.mark.parametrize("name", list(CASES))
def test_limit_over_row_groups(table, name, how):
    df, path = table
    lazy, eager = CASES[name]
    result = lazy(scan(path)).collect(**COLLECT[how])
    tm.assert_frame_equal(result, eager(df).reset_index(drop=True))


@pytest.mark.parametrize("how", list(COLLECT))
@pytest.mark.parametrize("join", ["semi", "anti"])
def test_semi_join_of_int_and_float_keys(join, how):
    left = pd.DataFrame({"k": [1.0, np.nan, 3.0, 2.5]})
    right = pd.DataFrame({"k": [3, 1, 7]})
    for a, b in ((left, right), (right, left)):
        result = a.lazy().join(b.lazy(), on="k", how=join).collect(**COLLECT[how])
        kept = a["k"].isin(b["k"].dropna())
        expected = a[kept if join == "semi" else ~kept].reset_index(drop=True)
        tm.assert_frame_equal(result, expected)


@pytest.mark.parametrize("how", list(COLLECT))
def test_concat_inputs_keep_the_same_columns(table, how):
    # the sort of one input keeps its key, which nothing above reads
    df, path = table
    query = concat([scan(path), scan(path).sort("a")]).select("b")
    expected = pd.concat([df, df.sort_values("a", kind="stable")])[["b"]]
    result = query.collect(**COLLECT[how])
    tm.assert_frame_equal(result, expected.reset_index(drop=True))
