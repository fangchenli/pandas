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
from pandas.tests.lazy.test_differential import CONFIGS as _DIFF_CONFIGS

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
            return q.collect()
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
            {"n": [(f["f"] * f["f"])[f["x"] >= 0].count()]}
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
