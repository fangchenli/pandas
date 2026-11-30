"""
Differential tests: lazy (physical planner) vs eager pandas over a matrix of
column dtypes and storages.

Storage decides: each column runs on the kernels of the format it is stored
in, so every operator has a NumPy path, an Arrow path and a mixed path. The
rest of the lazy suite mostly uses int64/float64/bool columns, which left the
paths for other dtypes, missing values and mixed storage untested. Each case
here builds a frame with a key column of one dtype next to NumPy and Arrow
value columns, runs one operation lazily and eagerly, and compares.
"""

import numpy as np
import pyarrow as pa
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col

N = 40


def _key(kind):
    """A key column with repeats and missing values (where it can hold them)."""
    rng = np.random.default_rng(7)
    base = rng.integers(0, 5, N)
    miss = rng.random(N) < 0.15
    if kind == "int8":
        return base.astype("int8")
    if kind == "int32_neg":
        return (base - 2).astype("int32")
    if kind == "uint64_big":
        return base.astype("uint64") + np.uint64(2**63)
    if kind == "float32_nan":
        return np.where(miss, np.nan, base).astype("float32")
    if kind == "float64_nan":
        return np.where(miss, np.nan, base - 2.0)
    if kind == "bool":
        return base > 2
    if kind == "dt_ns_nat":
        vals = (base * 86_400 * 10**9).astype("M8[ns]")
        vals[miss] = np.datetime64("NaT")
        return vals
    if kind == "dt_us":
        return (base * 86_400 * 10**6).astype("M8[us]")
    if kind == "timedelta":
        return pd.to_timedelta(base, unit="h").to_numpy()
    if kind == "object_str_none":
        return np.array(
            [None if m else f"k{b}" for b, m in zip(base, miss, strict=True)], object
        )
    if kind == "str_null":
        return pd.array(
            [None if m else f"k{b}" for b, m in zip(base, miss, strict=True)], "str"
        )
    if kind == "str_1byte":
        return pd.array(np.array(["", "a", "b", "ab", "c"])[base], dtype="str")
    if kind == "category":
        return pd.Categorical(np.array(["z", "y", "x", "w", "v"])[base])
    if kind == "category_null":
        vals = np.array(["z", "y", "x", "w", "v"], dtype=object)[base]
        vals[miss] = None
        return pd.Categorical(vals, categories=["z", "y", "x", "w", "v"])
    if kind == "int64_pa_null":
        return pd.array(
            [None if m else int(b) for b, m in zip(base, miss, strict=True)],
            "int64[pyarrow]",
        )
    if kind == "float64_pa":
        return pd.array(base.astype(float), dtype="float64[pyarrow]")
    if kind == "bool_pa":
        return pd.array(base > 2, dtype="bool[pyarrow]")
    if kind == "ts_pa":
        return pd.array(
            (base * 86_400 * 10**9).astype("M8[ns]"),
            dtype=pd.ArrowDtype(pa.timestamp("ns")),
        )
    if kind == "large_string_pa":
        return pd.array([f"k{b}" for b in base], dtype=pd.ArrowDtype(pa.large_string()))
    raise ValueError(kind)


KEY_KINDS = [
    "int8",
    "int32_neg",
    "uint64_big",
    "float32_nan",
    "float64_nan",
    "bool",
    "dt_ns_nat",
    "dt_us",
    "timedelta",
    "object_str_none",
    "str_null",
    "str_1byte",
    "category",
    "category_null",
    "int64_pa_null",
    "float64_pa",
    "bool_pa",
    "ts_pa",
    "large_string_pa",
]


def _frame(kind):
    rng = np.random.default_rng(11)
    f = rng.standard_normal(N)
    f[rng.random(N) < 0.1] = np.nan
    return pd.DataFrame(
        {
            "k": _key(kind),
            "i": rng.integers(-50, 50, N).astype("int32"),
            "f": f.astype("float32"),
            "ai": pd.array(rng.integers(0, 9, N), dtype="int64[pyarrow]"),
            "row": np.arange(N),
        }
    )


def _as_engine_strings(frame):
    # Known type-model gap: an ArrowDtype(large_string) column comes back as
    # ``str`` (same Arrow storage; the schema cannot tell them apart).
    out = frame.copy()
    for name in out.columns:
        if out[name].dtype == pd.ArrowDtype(pa.large_string()):
            out[name] = out[name].astype("str")
    return out


def _check(lazy, eager):
    got = lazy.collect(use_physical_planner=True).reset_index(drop=True)
    tm.assert_frame_equal(got, _as_engine_strings(eager.reset_index(drop=True)))


@pytest.mark.parametrize("kind", KEY_KINDS)
class TestStorageMatrix:
    def test_filter_not_null(self, kind):
        df = _frame(kind)
        _check(df.select().filter(col("k").is_not_null()), df[df["k"].notna()])

    @pytest.mark.parametrize("descending", [False, True])
    def test_sort_single(self, kind, descending):
        df = _frame(kind)
        eager = df.sort_values("k", ascending=not descending, kind="stable")
        _check(df.select().sort("k", descending=[descending]), eager)

    @pytest.mark.parametrize("descending", [[False, False], [True, False]])
    def test_sort_multi(self, kind, descending):
        df = _frame(kind)
        eager = df.sort_values(
            ["k", "row"], ascending=[not d for d in descending], kind="stable"
        )
        _check(df.select().sort("k", "row", descending=descending), eager)

    def test_top_k(self, kind):
        df = _frame(kind)
        eager = df.sort_values(["k", "row"], kind="stable").head(5)
        _check(df.select().sort("k", "row").head(5), eager)

    def test_distinct(self, kind):
        df = _frame(kind)
        _check(df.select().distinct("k"), df.drop_duplicates("k"))

    def test_distinct_multi(self, kind):
        df = _frame(kind)
        df["b"] = df["row"] % 2
        _check(df.select().distinct("k", "b"), df.drop_duplicates(["k", "b"]))

    def test_groupby_moments(self, kind):
        df = _frame(kind)
        q = (
            df.select()
            .group_by("k")
            .agg(
                col("i").sum().alias("is_"),
                col("f").sum().alias("fs"),
                col("f").mean().alias("fm"),
                col("f").count().alias("fc"),
                col("ai").sum().alias("as_"),
            )
        )
        eager = (
            df.groupby("k", sort=False, observed=True)
            .agg(
                is_=("i", "sum"),
                fs=("f", "sum"),
                fm=("f", "mean"),
                fc=("f", "count"),
                as_=("ai", "sum"),
            )
            .reset_index()
        )
        _check(q, eager)

    def test_groupby_nunique_minmax(self, kind):
        df = _frame(kind)
        q = (
            df.select()
            .group_by("k")
            .agg(
                col("i").n_unique().alias("iu"),
                col("ai").n_unique().alias("au"),
                col("f").min().alias("fmin"),
                col("i").max().alias("imax"),
            )
        )
        eager = (
            df.groupby("k", sort=False, observed=True)
            .agg(
                iu=("i", "nunique"),
                au=("ai", "nunique"),
                fmin=("f", "min"),
                imax=("i", "max"),
            )
            .reset_index()
        )
        _check(q, eager)

    def test_groupby_value_column(self, kind):
        # the dtype as an aggregated value, under a NumPy key
        df = _frame(kind)
        q = (
            df.select()
            .group_by("ai")
            .agg(col("k").count().alias("c"), col("k").n_unique().alias("u"))
        )
        eager = (
            df.groupby("ai", sort=False)
            .agg(c=("k", "count"), u=("k", "nunique"))
            .reset_index()
        )
        if kind == "large_string_pa":
            # known gap: the column is seen as ``str``, whose count is int64
            eager["c"] = eager["c"].astype("int64")
        _check(q, eager)

    @pytest.mark.parametrize("how", ["inner", "left"])
    def test_join(self, kind, how):
        df = _frame(kind)
        right = df[["k", "i"]].drop_duplicates("k").rename(columns={"i": "ri"})
        eager = df.merge(right, on="k", how=how)
        q = df.select().join(right.select(), on="k", how=how)
        got = q.collect(use_physical_planner=True)
        # join output order is not part of the contract: compare as sets
        tm.assert_frame_equal(
            got.sort_values("row").reset_index(drop=True),
            _as_engine_strings(eager.sort_values("row").reset_index(drop=True)),
        )
