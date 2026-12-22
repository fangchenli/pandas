"""
Semantic matrix: every execution mode against plain eager pandas.

Each case is written twice: once against the lazy API and once as ordinary
eager pandas code (the reference; it does not go through pandas.lazy at
all). Every case runs

- in two storages (NumPy-backed and Arrow-backed columns), and
- in every execution mode: the eager collect, the physical engine with and
  without the optimizer, sequential, morsel-parallel on tiny morsels, with
  every size gate lowered, without operator fusion, without the morsel join
  engine, without the vector kernels, and on one thread.

The result must equal the reference in values, row order, column order,
dtype and missing values. Nothing is sorted before the comparison, and the
cases lean on operations that expose row order (``head``, subset
``distinct``, ``first``, sorts with ties).

``test_differential.py`` complements this: it compares configurations with
each other over a larger corpus and seeded random pipelines.
"""

from __future__ import annotations

import contextlib
import functools
import warnings

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col
from pandas.lazy.backends.grouped import ints_as_64_bits
from pandas.tests.lazy.test_differential import CONFIGS as _DIFF_CONFIGS
from pandas.tests.lazy.test_evaluators_agree import room_for_missing

pa = pytest.importorskip("pyarrow")

N = 3001  # odd: every morsel size leaves a ragged tail


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------


@functools.cache
def _tables(storage: str) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(7)
    f = rng.normal(size=N).round(3)
    f[rng.random(N) < 0.1] = np.nan
    fact = pd.DataFrame(
        {
            "rid": np.arange(N, dtype=np.int64),
            # join key; 40 and 41 have no match in dim
            "k": rng.integers(0, 42, N),
            # group keys whose first appearance is not their sorted order
            "gi": (rng.integers(0, 9, N) * 37 + 5) % 11,
            "gs": rng.choice(["pear", "fig", "apple", "kiwi", "date"], N),
            "x": rng.integers(-50, 50, N),
            "f": f,
            "d": pd.Timestamp("2020-01-01")
            + pd.to_timedelta(rng.integers(0, 2000, N), unit="h"),
        }
    )
    # a group whose values are all missing
    fact.loc[fact["gs"] == "date", "f"] = np.nan
    dim = pd.DataFrame(
        {
            "k": np.arange(40, dtype=np.int64)[::-1].copy(),
            "w": rng.integers(0, 4, 40),
            "name": [f"n{i % 7}" for i in range(40)],
        }
    )
    dim2 = pd.DataFrame(
        {
            "w": np.array([3, 1, 0, 2, 1], dtype=np.int64),  # 1 appears twice
            "tag": ["t3", "t1a", "t0", "t2", "t1b"],
        }
    )
    tables = {"fact": fact, "dim": dim, "dim2": dim2}
    if storage == "arrow":
        tables = {
            name: df.convert_dtypes(dtype_backend="pyarrow")
            for name, df in tables.items()
        }
    return tables


# ---------------------------------------------------------------------------
# execution modes
# ---------------------------------------------------------------------------


def _unfused(mp, stack):
    from pandas.lazy.physical.planner import PhysicalPlanner

    mp.setattr(
        PhysicalPlanner, "_translate_fused_agg", staticmethod(lambda fused, agg: None)
    )
    mp.setattr(PhysicalPlanner, "_try_fuse", lambda self, plan: plan)


def _no_morsel_joins(mp, stack):
    stack.enter_context(pd.option_context("compute.lazy.morsel_pipelines", False))


def _no_vector_kernels(mp, stack):
    from pandas._libs import (
        lazy_fused_agg,
        lazy_string,
    )

    for mod in (lazy_fused_agg, lazy_string):
        if mod.simd_available():
            mod.use_simd(False)
            stack.callback(mod.use_simd, True)


def _one_thread(mp, stack):
    stack.enter_context(pd.option_context("compute.lazy.threads", 1))


MODES = {
    "eager_collect": None,
    "physical": lambda mp, stack: None,
    **{name: setup for name, setup in _DIFF_CONFIGS.items() if setup is not None},
    "unoptimized": None,
    "unfused": _unfused,
    "no_morsel_joins": _no_morsel_joins,
    "no_vector_kernels": _no_vector_kernels,
    "one_thread": _one_thread,
}


def _run(lazy_query, storage: str, mode: str) -> pd.DataFrame:
    t = _tables(storage)
    q = lazy_query(t["fact"].lazy(), t["dim"].lazy(), t["dim2"].lazy())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if mode == "eager_collect":
            return q.collect(use_physical_planner=False)
        if mode == "unoptimized":
            return q.collect(use_physical_planner=True, optimize=False)
        with pytest.MonkeyPatch.context() as mp, contextlib.ExitStack() as stack:
            MODES[mode](mp, stack)
            return q.collect(use_physical_planner=True)


def _reference(eager_query, storage: str) -> pd.DataFrame:
    t = _tables(storage)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return eager_query(t["fact"], t["dim"], t["dim2"]).reset_index(drop=True)


def _agg(df: pd.DataFrame, keys, **aggs) -> pd.DataFrame:
    """Eager group-by in the engine's contract: groups in first-appearance
    order, missing keys dropped, keys as columns."""
    return df.groupby(keys, sort=False).agg(**aggs).reset_index()


# ---------------------------------------------------------------------------
# cases: name -> (lazy query, eager reference)
# ---------------------------------------------------------------------------

CASES = {}


def case(name):
    def register(pair):
        CASES[name] = pair()
        return pair

    return register


@case("filter_head")
def _():
    return (
        lambda f, d, d2: f.filter(col("x") > 10).select("rid", "gs", "f").head(7),
        lambda f, d, d2: f[f["x"] > 10][["rid", "gs", "f"]].head(7),
    )


@case("group_string_key_after_filter")
def _():
    return (
        lambda f, d, d2: (
            f.filter(col("x") > -20)
            .group_by("gs")
            .agg(
                col("x").sum().alias("sx"),
                col("f").mean().alias("mf"),
                col("f").count().alias("nf"),
            )
        ),
        lambda f, d, d2: _agg(
            f[f["x"] > -20], "gs", sx=("x", "sum"), mf=("f", "mean"), nf=("f", "count")
        ),
    )


@case("group_string_key_after_filter_head")
def _():
    return (
        lambda f, d, d2: (
            f.filter(col("x") > 30)
            .group_by("gs")
            .agg(col("x").sum().alias("sx"))
            .head(2)
        ),
        lambda f, d, d2: _agg(f[f["x"] > 30], "gs", sx=("x", "sum")).head(2),
    )


@case("group_int_key_after_range_filter")
def _():
    return (
        lambda f, d, d2: (
            f.filter((col("x") >= -5) & (col("x") < 25))
            .group_by("gi")
            .agg(
                col("f").sum().alias("sf"),
                col("x").min().alias("lo"),
                col("x").max().alias("hi"),
                col("rid").count().alias("n"),
            )
            .head(4)
        ),
        lambda f, d, d2: _agg(
            f[(f["x"] >= -5) & (f["x"] < 25)],
            "gi",
            sf=("f", "sum"),
            lo=("x", "min"),
            hi=("x", "max"),
            n=("rid", "count"),
        ).head(4),
    )


@case("group_two_keys")
def _():
    return (
        lambda f, d, d2: (
            f.filter(col("f") > -0.5)
            .group_by("gs", "gi")
            .agg(col("x").sum().alias("sx"), col("f").max().alias("hf"))
            .head(9)
        ),
        lambda f, d, d2: _agg(
            f[f["f"] > -0.5], ["gs", "gi"], sx=("x", "sum"), hf=("f", "max")
        ).head(9),
    )


@case("group_all_missing_values")
def _():
    return (
        lambda f, d, d2: f.group_by("gs").agg(
            col("f").sum().alias("sf"),
            col("f").mean().alias("mf"),
            col("f").min().alias("lo"),
            col("f").count().alias("nf"),
        ),
        lambda f, d, d2: _agg(
            f,
            "gs",
            sf=("f", "sum"),
            mf=("f", "mean"),
            lo=("f", "min"),
            nf=("f", "count"),
        ),
    )


@case("count_of_expression")
def _():
    return (
        lambda f, d, d2: f.filter(col("x") >= 0).select(
            (col("f") * col("f")).count().alias("n")
        ),
        lambda f, d, d2: pd.DataFrame(
            {
                "n": _stored_like(
                    f["f"], [(f["f"] * f["f"])[f["x"] >= 0].count()], "int64"
                )
            }
        ).loc[np.zeros(int((f["x"] >= 0).sum()), dtype=np.intp)],
    )


@case("count_of_expression_grouped")
def _():
    return (
        lambda f, d, d2: (
            f.filter(col("x") >= 0)
            .with_columns((col("f") * col("x")).alias("fx"))
            .group_by("gi")
            .agg(col("fx").count().alias("n"), col("rid").count().alias("rows"))
        ),
        lambda f, d, d2: _agg(
            f[f["x"] >= 0].assign(fx=lambda t: t["f"] * t["x"]),
            "gi",
            n=("fx", "count"),
            rows=("rid", "count"),
        ),
    )


@case("join_head")
def _():
    return (
        lambda f, d, d2: (
            f.select("rid", "k", "gs").join(d, on="k").join(d2, on="w").head(13)
        ),
        lambda f, d, d2: (
            f[["rid", "k", "gs"]].merge(d, on="k").merge(d2, on="w").head(13)
        ),
    )


@case("groups_kept_by_distinct_count")
def _():
    return (
        lambda f, d, d2: (
            f.group_by("gi").agg(col("x").n_unique().alias("nx")).filter(col("nx") > 2)
        ),
        lambda f, d, d2: _agg(f, "gi", nx=("x", "nunique")).loc[lambda t: t["nx"] > 2],
    )


@case("join_to_groups_kept_by_distinct_count")
def _():
    def counts(f):
        return f.group_by("gi").agg(col("x").n_unique().alias("nx"))

    def eager(f, d, d2):
        nx = _agg(f, "gi", nx=("x", "nunique"))
        joined = f[["rid", "k", "gi"]].merge(nx[nx["nx"] <= 3], on="gi")
        return _agg(joined.merge(d, on="k"), "w", n=("rid", "count"))

    return (
        lambda f, d, d2: (
            f.select("rid", "k", "gi")
            .join(counts(f).filter(col("nx") <= 3), on="gi")
            .join(d, on="k")
            .group_by("w")
            .agg(col("rid").count().alias("n"))
        ),
        eager,
    )


@case("join_subset_distinct")
def _():
    return (
        lambda f, d, d2: (
            f.select("rid", "k", "gi")
            .join(d, on="k")
            .join(d2, on="w")
            .distinct("gi")
            .sort("gi")
        ),
        lambda f, d, d2: (
            f[["rid", "k", "gi"]]
            .merge(d, on="k")
            .merge(d2, on="w")
            .drop_duplicates("gi")
            .sort_values("gi", kind="stable")
        ),
    )


@case("join_subset_distinct_head")
def _():
    return (
        lambda f, d, d2: (
            f.select("rid", "k", "gs").join(d, on="k").distinct("gs", "w").head(6)
        ),
        lambda f, d, d2: (
            f[["rid", "k", "gs"]].merge(d, on="k").drop_duplicates(["gs", "w"]).head(6)
        ),
    )


@case("whole_row_distinct")
def _():
    return (
        lambda f, d, d2: f.select("gs", "gi").distinct().head(12),
        lambda f, d, d2: f[["gs", "gi"]].drop_duplicates().head(12),
    )


@case("join_sort_with_ties_head")
def _():
    return (
        lambda f, d, d2: (
            f.select("rid", "k", "gi")
            .join(d, on="k")
            .join(d2, on="w")
            .sort("gi")
            .head(9)
        ),
        lambda f, d, d2: (
            f[["rid", "k", "gi"]]
            .merge(d, on="k")
            .merge(d2, on="w")
            .sort_values("gi", kind="stable")
            .head(9)
        ),
    )


@case("join_group_sort_on_tied_values")
def _():
    return (
        lambda f, d, d2: (
            f.join(d, on="k")
            .join(d2, on="w")
            .group_by("name", "tag")
            .agg(col("gi").max().alias("top"))
            .sort("top")
        ),
        lambda f, d, d2: _agg(
            f.merge(d, on="k").merge(d2, on="w"), ["name", "tag"], top=("gi", "max")
        ).sort_values("top", kind="stable"),
    )


@case("join_group_sort_on_keys")
def _():
    return (
        lambda f, d, d2: (
            f.join(d, on="k")
            .join(d2, on="w")
            .group_by("name", "tag")
            .agg(col("x").sum().alias("sx"), col("rid").count().alias("n"))
            .sort("tag", "name")
        ),
        lambda f, d, d2: _agg(
            f.merge(d, on="k").merge(d2, on="w"),
            ["name", "tag"],
            sx=("x", "sum"),
            n=("rid", "count"),
        ).sort_values(["tag", "name"], kind="stable"),
    )


@case("join_group_first")
def _():
    return (
        lambda f, d, d2: (
            f.join(d, on="k")
            .join(d2, on="w")
            .group_by("gi")
            .agg(col("rid").first().alias("first_rid"), col("tag").first().alias("t"))
        ),
        lambda f, d, d2: _agg(
            f.merge(d, on="k").merge(d2, on="w"),
            "gi",
            first_rid=("rid", "first"),
            t=("tag", "first"),
        ),
    )


# The next four start from the small table: the join engine may then drive
# the join from the large one, and must still return eager's row order where
# it can be seen.


@case("small_table_first_join_head")
def _():
    return (
        lambda f, d, d2: (
            d2.join(d, on="w").join(f.select("rid", "k", "gi"), on="k").head(13)
        ),
        lambda f, d, d2: (
            d2.merge(d, on="w").merge(f[["rid", "k", "gi"]], on="k").head(13)
        ),
    )


@case("small_table_first_subset_distinct")
def _():
    return (
        lambda f, d, d2: (
            d2.join(d, on="w")
            .join(f.select("rid", "k", "gi"), on="k")
            .distinct("gi")
            .sort("gi")
        ),
        lambda f, d, d2: (
            d2.merge(d, on="w")
            .merge(f[["rid", "k", "gi"]], on="k")
            .drop_duplicates("gi")
            .sort_values("gi", kind="stable")
        ),
    )


@case("small_table_first_sort_with_ties")
def _():
    return (
        lambda f, d, d2: (
            d2.join(d, on="w")
            .join(f.select("rid", "k", "gi"), on="k")
            .sort("gi")
            .head(9)
        ),
        lambda f, d, d2: (
            d2.merge(d, on="w")
            .merge(f[["rid", "k", "gi"]], on="k")
            .sort_values("gi", kind="stable")
            .head(9)
        ),
    )


@case("small_table_first_group_sort_on_tied_values")
def _():
    return (
        lambda f, d, d2: (
            d2.join(d, on="w")
            .join(f.select("rid", "k", "gi", "gs"), on="k")
            .group_by("gs", "tag")
            .agg(col("gi").max().alias("top"))
            .sort("top")
        ),
        lambda f, d, d2: _agg(
            d2.merge(d, on="w").merge(f[["rid", "k", "gi", "gs"]], on="k"),
            ["gs", "tag"],
            top=("gi", "max"),
        ).sort_values("top", kind="stable"),
    )


@case("left_join_group_counts")
def _():
    return (
        lambda f, d, d2: (
            f.select("rid", "k", "gs")
            .join(d, on="k", how="left")
            .group_by("gs")
            .agg(col("w").count().alias("matched"), col("rid").count().alias("rows"))
        ),
        lambda f, d, d2: _agg(
            f[["rid", "k", "gs"]].merge(d, on="k", how="left"),
            "gs",
            matched=("w", "count"),
            rows=("rid", "count"),
        ),
    )


@case("sort_two_keys_head")
def _():
    return (
        lambda f, d, d2: (
            f.select("rid", "gs", "x")
            .sort("gs", "x", descending=[False, True])
            .head(15)
        ),
        lambda f, d, d2: (
            f[["rid", "gs", "x"]]
            .sort_values(["gs", "x"], ascending=[True, False], kind="stable")
            .head(15)
        ),
    )


@case("datetime_filter_group")
def _():
    cut = pd.Timestamp("2020-02-15 06:00")
    return (
        lambda f, d, d2: (
            f.filter(col("d") < cut)
            .group_by("gi")
            .agg(col("x").sum().alias("sx"), col("d").max().alias("last"))
        ),
        lambda f, d, d2: _agg(
            f[f["d"] < cut], "gi", sx=("x", "sum"), last=("d", "max")
        ),
    )


@case("filter_keeps_nothing_group")
def _():
    return (
        lambda f, d, d2: (
            f.filter(col("x") > 1000).group_by("gi").agg(col("x").sum().alias("sx"))
        ),
        lambda f, d, d2: _agg(f[f["x"] > 1000], "gi", sx=("x", "sum")),
    )


# ---------------------------------------------------------------------------
# the matrix
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# windows, outer joins, more dtypes (added 2026-12-20)
# ---------------------------------------------------------------------------


@case("cum_sum_after_filter")
def _():
    return (
        lambda f, d, d2: (
            f.filter(col("x") > 0)
            .with_columns(col("x").cum_sum().alias("c"))
            .select("rid", "c")
            .head(11)
        ),
        lambda f, d, d2: (
            f[f["x"] > 0].assign(c=lambda t: t["x"].cumsum())[["rid", "c"]].head(11)
        ),
    )


@case("shift_diff_after_filter")
def _():
    return (
        lambda f, d, d2: (
            f.filter(col("gs") != "fig")
            .with_columns(col("x").shift(1).alias("p"), col("x").diff().alias("dx"))
            .select("rid", "p", "dx")
            .head(9)
        ),
        lambda f, d, d2: (
            f[f["gs"] != "fig"]
            .assign(p=lambda t: t["x"].shift(1), dx=lambda t: t["x"].diff())[
                ["rid", "p", "dx"]
            ]
            .head(9)
        ),
    )


@case("window_sum_over_partition")
def _():
    return (
        lambda f, d, d2: (
            f.filter(col("x") > -10)
            .with_columns(
                col("x").sum().over("gs").alias("s"),
                col("f").mean().over("gi").alias("m"),
            )
            .select("rid", "s", "m")
            .tail(8)
        ),
        lambda f, d, d2: (
            f[f["x"] > -10]
            .assign(
                s=lambda t: t.groupby("gs")["x"].transform("sum"),
                m=lambda t: t.groupby("gi")["f"].transform("mean"),
            )[["rid", "s", "m"]]
            .tail(8)
        ),
    )


@case("row_number_over_partition")
def _():
    return (
        lambda f, d, d2: (
            f.with_columns(col("rid").row_number().over("gi").alias("rn"))
            .filter(col("rn") <= 2)
            .select("rid", "gi", "rn")
        ),
        lambda f, d, d2: f.assign(rn=lambda t: t.groupby("gi").cumcount() + 1).loc[
            lambda t: t["rn"] <= 2, ["rid", "gi", "rn"]
        ],
    )


@case("rank_over_partition")
def _():
    return (
        lambda f, d, d2: (
            f.with_columns(
                col("x").rank().over("gs").alias("r"),
                col("x").dense_rank().over("gs").alias("dr"),
            )
            .select("rid", "r", "dr")
            .head(15)
        ),
        lambda f, d, d2: f.assign(
            r=lambda t: t.groupby("gs")["x"].rank(method="min"),
            dr=lambda t: t.groupby("gs")["x"].rank(method="dense"),
        )[["rid", "r", "dr"]].head(15),
    )


@case("lag_lead_over_partition")
def _():
    return (
        lambda f, d, d2: (
            f.with_columns(
                col("x").lag(1).over("gs").alias("lg"),
                col("x").lead(2).over("gs").alias("ld"),
            )
            .select("rid", "lg", "ld")
            .head(20)
        ),
        lambda f, d, d2: f.assign(
            lg=lambda t: t.groupby("gs")["x"].shift(1).astype("Int64"),
            ld=lambda t: t.groupby("gs")["x"].shift(-2).astype("Int64"),
        )[["rid", "lg", "ld"]].head(20),
    )


@case("cum_sum_over_partition")
def _():
    return (
        lambda f, d, d2: (
            f.with_columns(col("x").cum_sum().over("gi").alias("c"))
            .select("rid", "gi", "c")
            .tail(12)
        ),
        lambda f, d, d2: f.assign(c=lambda t: t.groupby("gi")["x"].cumsum())[
            ["rid", "gi", "c"]
        ].tail(12),
    )


@case("rolling_mean_after_filter")
def _():
    return (
        lambda f, d, d2: (
            f.filter(col("x") > -30)
            .with_columns(
                col("f").rolling_mean(window=4, min_periods=2).alias("rm"),
                col("x").rolling_sum(window=3).alias("rs"),
            )
            .select("rid", "rm", "rs")
            .head(25)
        ),
        lambda f, d, d2: (
            f[f["x"] > -30]
            .assign(
                rm=lambda t: _stored_like(
                    t["f"], t["f"].rolling(4, min_periods=2).mean(), "double"
                ),
                rs=lambda t: _stored_like(t["x"], t["x"].rolling(3).sum(), "double"),
            )[["rid", "rm", "rs"]]
            .head(25)
        ),
    )


@case("left_join_keeps_unmatched")
def _():
    return (
        lambda f, d, d2: (
            f.select("rid", "k", "x")
            .join(d, on="k", how="left")
            .filter(col("k") >= 38)
            .head(30)
        ),
        lambda f, d, d2: (
            f[["rid", "k", "x"]]
            .merge(d, on="k", how="left")
            .loc[lambda t: t["k"] >= 38]
            .head(30)
        ),
    )


@case("left_join_null_filter")
def _():
    return (
        lambda f, d, d2: (
            f.select("rid", "k")
            .join(d, on="k", how="left")
            .filter(col("name").is_null())
            .head(10)
        ),
        lambda f, d, d2: (
            f[["rid", "k"]]
            .merge(d, on="k", how="left")
            .loc[lambda t: t["name"].isna()]
            .head(10)
        ),
    )


@case("right_join_small_table_rows")
def _():
    return (
        lambda f, d, d2: d2.join(d.select("k", "w"), on="w", how="right").head(25),
        lambda f, d, d2: d2.merge(d[["k", "w"]], on="w", how="right").head(25),
    )


@case("outer_join_both_unmatched")
def _():
    return (
        lambda f, d, d2: (
            f.filter(col("k") >= 30)
            .select("rid", "k")
            .join(d.filter(col("k") < 35), on="k", how="outer")
            .tail(40)
        ),
        lambda f, d, d2: (
            f.loc[f["k"] >= 30, ["rid", "k"]]
            .merge(d[d["k"] < 35], on="k", how="outer", sort=False)
            .tail(40)
        ),
    )


@case("outer_join_group_counts")
def _():
    return (
        lambda f, d, d2: (
            f.filter(col("k") >= 30)
            .select("rid", "k")
            .join(d.filter(col("k") < 35), on="k", how="outer")
            .group_by("k")
            .agg(col("rid").count().alias("n"), col("w").max().alias("w"))
        ),
        lambda f, d, d2: _agg(
            f.loc[f["k"] >= 30, ["rid", "k"]].merge(
                d[d["k"] < 35], on="k", how="outer", sort=False
            ),
            "k",
            n=("rid", "count"),
            w=("w", "max"),
        ),
    )


@case("left_join_duplicate_right_keys")
def _():
    return (
        lambda f, d, d2: d.join(d2, on="w", how="left").head(30),
        lambda f, d, d2: d.merge(d2, on="w", how="left").head(30),
    )


@case("join_different_key_names")
def _():
    return (
        lambda f, d, d2: (
            f.select("rid", "gi")
            .join(d.select("k", "name"), left_on="gi", right_on="k", how="left")
            .head(17)
        ),
        lambda f, d, d2: (
            f[["rid", "gi"]]
            .merge(d[["k", "name"]], left_on="gi", right_on="k", how="left")
            .pipe(room_for_missing, ["k"])
            .head(17)
        ),
    )


@case("join_overlapping_columns_suffix")
def _():
    return (
        lambda f, d, d2: (
            f.select("rid", "k", "x").join(d.rename({"w": "x"}), on="k").head(6)
        ),
        lambda f, d, d2: (
            f[["rid", "k", "x"]].merge(d.rename(columns={"w": "x"}), on="k").head(6)
        ),
    )


@case("cross_join_head")
def _():
    return (
        lambda f, d, d2: d2.join(d.select("name").head(3), how="cross"),
        lambda f, d, d2: d2.merge(d[["name"]].head(3), how="cross"),
    )


@case("datetime_min_max_per_group")
def _():
    return (
        lambda f, d, d2: (
            f.filter(col("x") > 0)
            .group_by("gs")
            .agg(
                col("d").min().alias("lo"),
                col("d").max().alias("hi"),
                col("d").first().alias("fst"),
            )
        ),
        lambda f, d, d2: _agg(
            f[f["x"] > 0], "gs", lo=("d", "min"), hi=("d", "max"), fst=("d", "first")
        ),
    )


@case("datetime_parts")
def _():
    return (
        lambda f, d, d2: (
            f.with_columns(
                col("d").dt.year.alias("y"),
                col("d").dt.month.alias("m"),
                col("d").dt.hour.alias("h"),
            )
            .filter(col("m") == 2)
            .select("rid", "y", "m", "h")
            .head(12)
        ),
        lambda f, d, d2: (
            f.assign(y=f["d"].dt.year, m=f["d"].dt.month, h=f["d"].dt.hour)
            .loc[lambda t: t["m"] == 2, ["rid", "y", "m", "h"]]
            .head(12)
        ),
    )


@case("string_min_max_nunique_per_group")
def _():
    return (
        lambda f, d, d2: f.group_by("gi").agg(
            col("gs").min().alias("lo"),
            col("gs").max().alias("hi"),
            col("gs").n_unique().alias("nu"),
            col("x").n_unique().alias("nx"),
        ),
        lambda f, d, d2: _agg(
            f,
            "gi",
            lo=("gs", "min"),
            hi=("gs", "max"),
            nu=("gs", "nunique"),
            nx=("x", "nunique"),
        ),
    )


@case("bool_column_filter_and_sum")
def _():
    return (
        lambda f, d, d2: (
            f.with_columns((col("x") > 0).alias("b"))
            .filter(col("b") | (col("gi") == 3))
            .group_by("gs")
            .agg(
                col("b").sum().alias("nb"),
                col("b").mean().alias("mb"),
                col("b").any().alias("ab"),
                col("b").all().alias("lb"),
            )
        ),
        lambda f, d, d2: _agg(
            f.assign(b=f["x"] > 0).loc[lambda t: t["b"] | (t["gi"] == 3)],
            "gs",
            nb=("b", "sum"),
            mb=("b", "mean"),
            ab=("b", "any"),
            lb=("b", "all"),
        ),
    )


@case("small_int_sums_outgrow_their_width")
def _():
    return (
        lambda f, d, d2: (
            f.with_columns(
                col("x").cast("int8").alias("i8"), col("gi").cast("uint16").alias("u2")
            )
            .group_by("gs")
            .agg(
                col("i8").sum().alias("s8"),
                col("u2").sum().alias("su"),
                col("u2").max().alias("mu"),
                col("i8").min().alias("lo"),
            )
        ),
        lambda f, d, d2: _small_int_sums(
            f.assign(
                i8=f["x"].astype(
                    "int8" if f["x"].dtype.kind in "iu" else "int8[pyarrow]"
                ),
                u2=f["gi"].astype(
                    "uint16" if f["gi"].dtype.kind in "iu" else "uint16[pyarrow]"
                ),
            )
        ),
    )


def _small_int_sums(f: pd.DataFrame) -> pd.DataFrame:
    # a grouped sum of integers is 64 bits wide (eager's is the column's
    # width while every total fits; lazy_dev/docs/EAGER_DIFFERENCES.md)
    result = _agg(
        f,
        "gs",
        s8=("i8", "sum"),
        su=("u2", "sum"),
        mu=("u2", "max"),
        lo=("i8", "min"),
    )
    return result.astype(
        {
            "s8": ints_as_64_bits(f["i8"]).dtype,
            "su": ints_as_64_bits(f["u2"]).dtype,
        }
    )


@case("median_std_var_per_group")
def _():
    return (
        lambda f, d, d2: (
            f.filter(col("x") < 40)
            .group_by("gi")
            .agg(
                col("f").median().alias("med"),
                col("f").std().alias("sd"),
                col("x").var().alias("vr"),
            )
        ),
        lambda f, d, d2: _agg(
            f[f["x"] < 40], "gi", med=("f", "median"), sd=("f", "std"), vr=("x", "var")
        ),
    )


@case("isin_between_clip_fill_null")
def _():
    return (
        lambda f, d, d2: (
            f.filter(col("gs").isin(["fig", "kiwi"]) & col("x").between(-20, 20))
            .with_columns(
                col("f").fill_null(0.5).alias("ff"), col("x").clip(-5, 5).alias("cx")
            )
            .select("rid", "ff", "cx")
            .head(14)
        ),
        lambda f, d, d2: (
            f[f["gs"].isin(["fig", "kiwi"]) & f["x"].between(-20, 20)]
            .assign(ff=lambda t: t["f"].fillna(0.5), cx=lambda t: t["x"].clip(-5, 5))[
                ["rid", "ff", "cx"]
            ]
            .head(14)
        ),
    )


@case("sort_descending_with_missing_head")
def _():
    return (
        lambda f, d, d2: (
            f.select("rid", "f", "gs")
            .sort("f", "gs", descending=[True, False])
            .head(12)
        ),
        lambda f, d, d2: (
            f[["rid", "f", "gs"]]
            .sort_values(["f", "gs"], ascending=[False, True], kind="stable")
            .head(12)
        ),
    )


@case("sort_missing_last_tail")
def _():
    return (
        lambda f, d, d2: f.select("rid", "f").sort("f").tail(6),
        lambda f, d, d2: f[["rid", "f"]].sort_values("f", kind="stable").tail(6),
    )


@case("drop_nulls_distinct_tail")
def _():
    return (
        lambda f, d, d2: (
            f.select("gs", "gi", "f").drop_nulls("f").distinct("gs", "gi").tail(7)
        ),
        lambda f, d, d2: (
            f[["gs", "gi", "f"]]
            .dropna(subset=["f"])
            .drop_duplicates(["gs", "gi"])
            .tail(7)
        ),
    )


def _stored_like(column: pd.Series, values, kind: str | None = None) -> pd.Series:
    """A whole-column aggregate's values in the column's storage: eager
    reduces to a scalar and makes a NumPy column of it, lazy keeps an Arrow
    or masked column (lazy_dev/docs/EAGER_DIFFERENCES.md)."""
    result = pd.Series(values)
    dtype = column.dtype
    if isinstance(dtype, pd.ArrowDtype):
        if kind is None:
            return result.astype(dtype)
        return result.astype(f"{kind}[pyarrow]")
    if isinstance(dtype, pd.StringDtype) or not isinstance(
        dtype, pd.api.extensions.ExtensionDtype
    ):
        return result
    if kind is None:
        return result.astype(dtype)
    masked = {"int64": "Int64", "uint64": "UInt64", "double": "Float64"}
    return result.astype(masked.get(kind, kind))


def _global_aggregates(t: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sx": _stored_like(t["x"], [t["x"].sum()], "int64"),
            "mf": _stored_like(t["f"], [t["f"].mean()]),
            "lo": _stored_like(t["f"], [t["f"].min()]),
            "nu": [t["gs"].nunique()],
            "dm": _stored_like(t["d"], [t["d"].max()]),
        }
    )


@case("global_aggregates")
def _():
    return (
        lambda f, d, d2: (
            f.filter(col("x") != 0)
            .select(
                col("x").sum().alias("sx"),
                col("f").mean().alias("mf"),
                col("f").min().alias("lo"),
                col("gs").n_unique().alias("nu"),
                col("d").max().alias("dm"),
            )
            .head(1)
        ),
        lambda f, d, d2: _global_aggregates(f[f["x"] != 0]),
    )


@case("group_then_filter_on_aggregate")
def _():
    return (
        lambda f, d, d2: (
            f.group_by("gs", "gi")
            .agg(col("x").sum().alias("sx"), col("rid").count().alias("n"))
            .filter(col("n") > 55)
            .sort("sx", descending=True)
            .head(5)
        ),
        lambda f, d, d2: (
            _agg(f, ["gs", "gi"], sx=("x", "sum"), n=("rid", "count"))
            .loc[lambda t: t["n"] > 55]
            .sort_values("sx", ascending=False, kind="stable")
            .head(5)
        ),
    )


@case("unpivot_head")
def _():
    return (
        lambda f, d, d2: (
            f.select("rid", "x", "gi").head(4).unpivot(on=["x", "gi"], index=["rid"])
        ),
        lambda f, d, d2: (
            f[["rid", "x", "gi"]].head(4).melt(id_vars=["rid"], value_vars=["x", "gi"])
        ),
    )


@case("with_row_index_after_filter")
def _():
    return (
        lambda f, d, d2: (
            f.filter(col("x") > 20).with_row_index("i").select("i", "rid").tail(5)
        ),
        lambda f, d, d2: (
            f.loc[f["x"] > 20, ["rid"]]
            .reset_index(drop=True)
            .reset_index(names="i")
            .tail(5)
        ),
    )


@pytest.mark.parametrize("mode", list(MODES))
@pytest.mark.parametrize("storage", ["numpy", "arrow"])
@pytest.mark.parametrize("name", list(CASES))
def test_matches_eager_pandas(name, storage, mode):
    lazy_query, eager_query = CASES[name]
    expected = _reference(eager_query, storage)
    result = _run(lazy_query, storage, mode)
    assert isinstance(result.index, pd.RangeIndex), result.index
    try:
        tm.assert_frame_equal(
            result,
            expected,
            check_dtype=True,
            check_index_type=False,
            check_exact=False,
            rtol=1e-9,
            atol=1e-12,
        )
    except AssertionError as err:
        raise AssertionError(f"{name} [{storage}] under {mode}\n{err}") from None


# ---------------------------------------------------------------------------
# errors: a query eager refuses is refused in every mode, with an exception
# of eager's class (or a subclass of it)
# ---------------------------------------------------------------------------

ERROR_CASES = {
    "missing_filter_column": (
        lambda f, d, d2: f.filter(col("nope") > 1),
        lambda f, d, d2: f[f["nope"] > 1],
    ),
    "missing_select_column": (
        lambda f, d, d2: f.select("rid", "nope"),
        lambda f, d, d2: f[["rid", "nope"]],
    ),
    "missing_group_key": (
        lambda f, d, d2: f.group_by("nope").agg(col("x").sum().alias("s")),
        lambda f, d, d2: f.groupby("nope").agg(s=("x", "sum")),
    ),
    "missing_aggregated_column": (
        lambda f, d, d2: f.group_by("gs").agg(col("nope").sum().alias("s")),
        lambda f, d, d2: f.groupby("gs").agg(s=("nope", "sum")),
    ),
    "missing_join_key": (
        lambda f, d, d2: f.join(d, on="nope"),
        lambda f, d, d2: f.merge(d, on="nope"),
    ),
    "missing_sort_key": (
        lambda f, d, d2: f.sort("nope"),
        lambda f, d, d2: f.sort_values("nope"),
    ),
    "string_minus_number": (
        lambda f, d, d2: f.select((col("gs") - 1).alias("r")),
        lambda f, d, d2: (f["gs"] - 1).to_frame("r"),
    ),
    "cast_words_to_int": (
        lambda f, d, d2: f.select(col("gs").cast("int64").alias("r")),
        lambda f, d, d2: f["gs"].astype("int64").to_frame("r"),
    ),
    "join_string_key_to_int_key": (
        lambda f, d, d2: f.select("rid", "gs").join(d, left_on="gs", right_on="k"),
        lambda f, d, d2: f[["rid", "gs"]].merge(d, left_on="gs", right_on="k"),
    ),
    "datetime_plus_number": (
        lambda f, d, d2: f.select((col("d") + 1).alias("r")),
        lambda f, d, d2: (f["d"] + 1).to_frame("r"),
    ),
    "datetime_minus_number": (
        lambda f, d, d2: f.filter(col("x") > 0).select((col("d") - 1).alias("r")),
        lambda f, d, d2: (f.loc[f["x"] > 0, "d"] - 1).to_frame("r"),
    ),
}


@pytest.mark.parametrize("mode", list(MODES))
@pytest.mark.parametrize("storage", ["numpy", "arrow"])
@pytest.mark.parametrize("name", list(ERROR_CASES))
def test_refuses_what_eager_pandas_refuses(name, storage, mode):
    lazy_query, eager_query = ERROR_CASES[name]
    with pytest.raises(Exception) as eager_error:  # noqa: PT011
        _reference(eager_query, storage)
    with pytest.raises(eager_error.type):
        _run(lazy_query, storage, mode)


# ---------------------------------------------------------------------------
# integer sums: eager adds in 64 bits and gives a grouped sum the column's
# width back only when every sum fits it; a whole-column sum is 64 bits
# ---------------------------------------------------------------------------


def _sum_frame(dtype: str, flavor: str, n: int, large: bool) -> pd.DataFrame:
    rng = np.random.default_rng(11)
    values = rng.integers(0, 2 if dtype == "bool" else (100 if large else 3), n)
    if large and dtype in ("int32", "uint32"):
        values = values * 2**24
    if flavor == "masked":
        storage = "boolean" if dtype == "bool" else dtype.replace("u", "U").capitalize()
        storage = storage.replace("Uint", "UInt")
    elif flavor == "arrow":
        storage = f"{dtype}[pyarrow]"
    else:
        storage = dtype
    return pd.DataFrame(
        {
            "g": rng.integers(0, 5, n),
            "s": rng.choice(list("abc"), n),
            "v": pd.array(values.astype(dtype), dtype=storage),
        }
    )


@pytest.mark.parametrize("physical", [False, True])
@pytest.mark.parametrize("large", [False, True])
@pytest.mark.parametrize("n", [40, 3000])
@pytest.mark.parametrize("flavor", ["numpy", "masked", "arrow"])
@pytest.mark.parametrize(
    "dtype", ["int8", "int16", "int32", "uint8", "uint16", "uint32", "bool"]
)
def test_integer_sums_have_eager_values_and_64_bits(dtype, flavor, n, large, physical):
    # eager's grouped sum keeps the column's width while every total fits;
    # lazy's is 64 bits wide as a whole-column sum (EAGER_DIFFERENCES.md)
    df = _sum_frame(dtype, flavor, n, large)
    for keys in (["g"], ["s"], ["g", "s"]):
        expected = df.groupby(keys, sort=False).agg(t=("v", "sum")).reset_index()
        if dtype != "bool":
            expected["t"] = expected["t"].astype(ints_as_64_bits(df["v"]).dtype)
        result = (
            df.lazy()
            .group_by(*keys)
            .agg(col("v").sum().alias("t"))
            .collect(use_physical_planner=physical)
        )
        tm.assert_frame_equal(result, expected)
    # a whole-column sum is 64 bits wide in the column's storage
    wide = "uint64" if dtype.startswith("uint") else "int64"
    expected = _stored_like(df["v"], [df["v"].sum()], wide).rename("t").to_frame()
    result = (
        df.lazy()
        .select(col("v").sum().alias("t"))
        .head(1)
        .collect(use_physical_planner=physical)
    )
    tm.assert_frame_equal(result, expected)
