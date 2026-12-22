"""Code written for eager pandas gives eager's answer when it is captured.

Every program runs twice, on DataFrames and on captured frames. ``PLANNED``
programs must also run without a single eager fallback, so a change that
quietly stops planning a call fails here.
"""

import collections
import copy
import functools
import operator
import os
import warnings

import numpy as np
import pyarrow as pa
import pytest

from pandas.errors import Pandas4Warning

import pandas as pd
import pandas._testing as tm
from pandas.lazy.capture import (
    Capture,
    capture,
)
from pandas.lazy.capture.base import unwrap
from pandas.lazy.capture.rows import _slot
from pandas.lazy.frame import LazyDataFrame
from pandas.lazy.plan import Join


def _frame(kind):
    n = 0 if kind == "empty" else 60
    rng = np.random.default_rng(3)
    df = pd.DataFrame(
        {
            "k": rng.integers(0, 6, n),
            "g": rng.choice(["x", "y", "z"], n).astype(object),
            "v": rng.normal(size=n).round(3),
            "w": rng.integers(-50, 50, n),
            "t": pd.Timestamp("2024-01-01") + pd.to_timedelta(np.arange(n), unit="D"),
        }
    ).astype({"g": "str"})
    if kind == "missing":
        df.loc[::7, "v"] = np.nan
        df.loc[::9, "g"] = np.nan
        df.loc[::11, "t"] = pd.NaT
    if kind in ("masked", "arrow"):
        df.loc[::7, "v"] = np.nan
        backend = "numpy_nullable" if kind == "masked" else "pyarrow"
        df = df.convert_dtypes(dtype_backend=backend)
    if kind == "labels":
        df.index = pd.Index(rng.permutation(n) + 100, name="id")
    if kind == "duplicate labels":
        df.index = np.arange(n) % 7
    return df


# eager's query says that numexpr, where it is installed, cannot read a type
pytestmark = pytest.mark.filterwarnings("ignore:Engine has switched:RuntimeWarning")

KINDS = [
    "plain",
    "missing",
    "masked",
    "arrow",
    "labels",
    "duplicate labels",
    "empty",
]


@pytest.fixture(params=KINDS)
def frames(request):
    other = pd.DataFrame({"k": [0, 1, 2, 3, 3], "name": list("abcde")})
    df = _frame(request.param)
    if request.param in ("masked", "arrow"):
        backend = "numpy_nullable" if request.param == "masked" else "pyarrow"
        other = other.convert_dtypes(dtype_backend=backend)
    return df, other


def capture_concat(objs, **kwargs):
    """``pd.concat``, or the captured one if the frames are captured."""
    items = list(objs.values()) if isinstance(objs, dict) else objs
    session = getattr(items[0], "_session", None)
    return (pd if session is None else session.pandas).concat(objs, **kwargs)


def _frame_totals(df):
    numbers = df[["k", "w"]]
    parts = {name: getattr(numbers, name)() for name in ("sum", "min", "max", "count")}
    parts["mean"] = df[["k", "v"]].mean()
    parts["std"] = df.std(numeric_only=True)
    parts["filled"] = df.count()
    return {name: part.sort_index() for name, part in parts.items()}


def _queries(df):
    low = -10  # noqa: F841
    names = ["x", "y"]  # noqa: F841
    return [
        df.query("w > @low and g in @names"),
        df.query("(k == [1, 2, 3]) | v < 0 & w > 0"),
        df.query("not (w + 1) * 2 <= k and 'x' != g"),
        df[df["w"] > 0].query("-5 < v <= 1"),
    ]


def _replaced(df):
    return [
        df[["g", "w", "k"]].replace({"x": "new", 3: 4}),
        df["g"].replace(["x", "y"], ["y", "x"]),
        df["v"].replace(np.nan, 0.0),
        df[["v", "k"]].replace({"k": {0: 9}}),
        df["g"].replace("z", np.nan) if df["g"].dtype == "str" else None,
    ]


def _picked(df):
    totals = df[df["w"] != 0].groupby("k")["w"].agg(["sum", "count"])
    if len(totals) == 0:
        return totals
    again = df.groupby("g")["w"].sum()
    return [
        *(totals.loc[2], totals.loc[3, "sum"], totals.iloc[0], totals.iloc[-2, 1]),
        *(totals["sum"].loc[[4, 1]], again["x"], again["y"], again.iloc[-1]),
        df[df["w"] > 0]["w"].iloc[3],
    ]


def _reindexed(df):
    sums = df.groupby("k")["w"].sum()
    return [
        sums.reindex(pd.Index(range(3, 9), dtype=sums.index.dtype)),
        sums.reindex(pd.Index([7, 1], dtype=sums.index.dtype), fill_value=0),
        df.groupby("g")[["w", "k"]].max().reindex(["z", "q", "x"]),
    ]


def _overwritten(df, other):
    v = df["v"]
    df["v"] = df["w"] * 2
    df["old"] = v
    df["v"] = df["v"] + df["old"]
    return df


def _mask_made_before_a_column(df, other):
    mask = df["w"] > 0
    df["w"] = df["w"] * 10
    df["new"] = 1
    return df[mask]


def _caller_keeps_its_frame(df, other):
    part = df[df["w"] > 0]
    part["w"] = 0
    part["w2"] = part["w"] + 1
    return df[["k", "w"]]


def _group_then_change(df, other):
    grouped = df.groupby("k")
    df["w"] = 0
    return grouped["w"].sum()


def _labels_after_merge(df, other):
    out = df.merge(other, on="k")
    out = out[out["w"] > 0]
    return out.sort_values(["w", "t"])


def _numbered_after_merge(df, other):
    out = df.merge(other, on="k")
    return out[out["w"] > 0].reset_index()


def _column_labels(df, other):
    df = df[["k", "w"]]
    df.columns = ["a", "b"]
    return df[df["b"] > 0]


def _branch(df, other):
    df = df[df["w"] > df["w"].sum() / 1000]
    if len(df) > 10:
        df = df[df["k"] < 3]
    total = df["w"].sum()
    return df.assign(share=lambda d: d["w"] / (total + 0.5))


def _filter_indexed(df, other):
    df = df.set_index("t")
    return df[df["w"] > 0]


def _having(df, other):
    out = df.groupby("k", as_index=False).agg({"w": "sum"})
    return out[out["w"] > 0]


# name -> program; each must run on plans alone
def _membership_columns(df, other):
    known = df["k"].isin(other["k"])
    df["known"] = known
    df["twice"] = known & (df["w"] > 0)
    kept = df[~known]
    return kept.assign(n=kept["k"].isin(kept["k"].head(3)))


def _integer_labels(df):
    df.columns = [0, 1, 2, 3, 4]
    return df[df[0] > 1].groupby(0)[3].max().reset_index()


PLANNED = {
    "pivot": lambda df, other: df[df["w"] > 0].pivot_table(
        index="k", columns="g", values="w", aggfunc="sum"
    ),
    "pivot means": lambda df, other: df.pivot_table(
        index=["k"], columns="g", values=["w", "v"], fill_value=0
    ),
    "pivot rows": lambda df, other: df.pivot_table(
        index=["g", "k"], values="w", aggfunc="count"
    ),
    "group head": lambda df, other: (
        df.sort_values(["w", "k"], kind="stable").groupby("g").head(2)
    ),
    "group head of a column": lambda df, other: df.groupby(["g", "k"])["w"].head(1),
    "numeric_only": lambda df, other: (
        df[["g", "k", "w"]].groupby("k").sum(numeric_only=True)
    ),
    "standardized": lambda df, other: (
        (df[["w", "k"]] - df[["w", "k"]].mean()) / df[["w", "k"]].std()
    ),
    "several quantiles": lambda df, other: (
        df["w"].astype("float64").quantile([0.1, 0.5, 1])
    ),
    "map a series": lambda df, other: df["k"].map(
        pd.Series([1.5, 2.5], index=pd.Index([1, 3], dtype=df["k"].dtype))
    ),
    "title": lambda df, other: df["g"].str.title().str.lstrip(),
    "filter": lambda df, other: df[df["w"] > 3],
    "filter twice": lambda df, other: df[df["w"] > 3][["k", "v"]].head(4),
    "filter and": lambda df, other: df[(df["w"] > 3) & ~(df["k"] == 2)],
    "filter or": lambda df, other: df[(df["v"] > 1) | df["v"].isna()],
    "filter window": lambda df, other: df[df["w"] > df["w"].shift(1)],
    "loc mask": lambda df, other: df.loc[df["w"] > 3, ["w", "g"]],
    "loc mask column": lambda df, other: df.loc[df["w"] > 3, "w"],
    "column": lambda df, other: df["v"],
    "attribute": lambda df, other: df.v * df.w,
    "arithmetic": lambda df, other: (1 - df["v"]) * df["w"] / 4 - df["k"] ** 2,
    "integer division": lambda df, other: df["w"] // 7 + df["w"] % 7,
    "same name": lambda df, other: df["w"] + df["w"],
    "isin": lambda df, other: df[df["g"].isin(["x", "z"])],
    "between": lambda df, other: df[df["w"].between(-10, 10)],
    "fillna": lambda df, other: df.assign(v=df["v"].fillna(0.5)),
    "clip": lambda df, other: df["w"].clip(-5, 5),
    "cumsum": lambda df, other: df["w"].cumsum(),
    "diff": lambda df, other: df["w"].diff(),
    "text": lambda df, other: df.assign(n=df["g"].str.len(), u=df["g"].str.upper()),
    "text filter": lambda df, other: df[df["g"].str.contains("x|y").fillna(False)],
    "date parts": lambda df, other: df.assign(m=df["t"].dt.month, y=df["t"].dt.year),
    "date filter": lambda df, other: df[df["t"] >= pd.Timestamp("2024-02-01")],
    "assign": lambda df, other: df.assign(a=1, b=lambda d: d["a"] + d["w"]),
    "drop": lambda df, other: df.drop(columns=["v", "g"]),
    "rename": lambda df, other: df.rename(columns={"w": "v", "v": "w"}),
    "sort": lambda df, other: df.sort_values(["w", "t"], ascending=[False, True]),
    "sort missing": lambda df, other: df.sort_values(["v", "t"]),
    "sort down": lambda df, other: df.sort_values(["v", "t"], ascending=False),
    "sort new labels": lambda df, other: df.sort_values(["w", "t"], ignore_index=True),
    "head": lambda df, other: df.head(7),
    "head none": lambda df, other: df.head(0),
    "tail": lambda df, other: df[df["w"] > 0].tail(7),
    "nlargest": lambda df, other: df.nlargest(5, "v"),
    "nsmallest": lambda df, other: df["v"].nsmallest(5),
    "distinct": lambda df, other: df.drop_duplicates(subset=["k", "g"]),
    "distinct column": lambda df, other: df[["k"]].drop_duplicates(),
    "dropna": lambda df, other: df.dropna(subset=["v"]),
    "dropna all": lambda df, other: df.dropna(),
    "reset index": lambda df, other: df[df["w"] > 0].reset_index(drop=True),
    "set index": lambda df, other: df.set_index("k")["w"],
    "set index filter": _filter_indexed,
    "group sum": lambda df, other: df.groupby("g")["w"].sum(),
    "group mean": lambda df, other: df.groupby("k")["v"].mean(),
    "group frame": lambda df, other: df.groupby("k")[["v", "w"]].max(),
    "group two": lambda df, other: df.groupby(["g", "k"]).agg({"v": "min", "w": "sum"}),
    "group named": lambda df, other: df.groupby("k").agg(
        total=("w", "sum"), n=("v", "count"), kinds=("g", "nunique")
    ),
    "group columns": lambda df, other: df.groupby(["k", "g"], as_index=False)[
        ["w"]
    ].sum(),
    "group reset": lambda df, other: df.groupby(["k", "g"])["w"].sum().reset_index(),
    "group unsorted": lambda df, other: df.groupby("g", sort=False)["w"].sum(),
    "group size": lambda df, other: df.groupby("g").size(),
    "group computed key": lambda df, other: df.groupby(df["t"].dt.month)["w"].sum(),
    "group series": lambda df, other: df["w"].groupby(df["k"]).std(),
    "group then filter": _having,
    "group transform": lambda df, other: (
        df["w"] - df.groupby("k")["w"].transform("sum")
    ),
    "value counts": lambda df, other: df["k"].value_counts(),
    "merge": lambda df, other: df.merge(other, on="k"),
    "merge left": lambda df, other: df.merge(other, on="k", how="left"),
    "merge names": lambda df, other: df.merge(
        other.rename(columns={"k": "key"}), left_on="k", right_on="key"
    ),
    "merge suffixes": lambda df, other: df.merge(
        other.assign(w=1), on="k", suffixes=("", "_right")
    ),
    "merge then group": lambda df, other: (
        df.merge(other, on="k").groupby("name")["w"].sum()
    ),
    "group rank average up": lambda df, other: df.groupby("k")["v"].rank(
        "average", ascending=True
    ),
    "group rank average down": lambda df, other: df.groupby("k")["v"].rank(
        "average", ascending=False
    ),
    "group rank min up": lambda df, other: df.groupby("k")["v"].rank(
        "min", ascending=True
    ),
    "group rank min down": lambda df, other: df.groupby("k")["v"].rank(
        "min", ascending=False
    ),
    "group rank max up": lambda df, other: df.groupby("k")["v"].rank(
        "max", ascending=True
    ),
    "group rank max down": lambda df, other: df.groupby("k")["v"].rank(
        "max", ascending=False
    ),
    "group rank dense up": lambda df, other: df.groupby("k")["v"].rank(
        "dense", ascending=True
    ),
    "group rank dense down": lambda df, other: df.groupby("k")["v"].rank(
        "dense", ascending=False
    ),
    "group rank of ties": lambda df, other: (
        df.assign(r=df["w"] // 25).groupby(["k", "g"])["r"].rank(pct=True)
    ),
    "group rank dense part": lambda df, other: (
        df.assign(r=df["w"] // 25).groupby("k")["r"].rank("dense", pct=True)
    ),
    "group rank of times": lambda df, other: df.groupby("k")["t"].rank(ascending=False),
    "rank": lambda df, other: df["v"].rank(),
    "rank of ties": lambda df, other: df["k"].rank(ascending=False, pct=True),
    "rank dense": lambda df, other: df["k"].rank(method="dense", ascending=False),
    "filter by rank": lambda df, other: df[
        df.groupby("k")["v"].rank("dense", ascending=False) <= 2
    ],
    "running totals": lambda df, other: df.assign(
        a=df.groupby("k")["w"].cumsum(),
        b=df.groupby("k")["v"].cummin(),
        c=df.groupby("g")["v"].cummax(),
        d=df.groupby("k")["v"].cumprod(),
        e=df.groupby("g")["w"].transform("cumsum"),
    ),
    "group shift": lambda df, other: df.groupby("k")["w"].shift(),
    "group shift back": lambda df, other: df.groupby("g")["v"].shift(-2),
    "group shift frame": lambda df, other: df.groupby("k")[["g", "t"]].shift(1),
    "group diff": lambda df, other: df.groupby("g")["w"].diff(2),
    "group cumcount": lambda df, other: df.groupby("g").cumcount(),
    "group windows": lambda df, other: df.groupby(["k", "g"])[["v", "w"]].cumsum(),
    "group transform frame": lambda df, other: df.groupby("k")[["v", "w"]].transform(
        "mean"
    ),
    "group quantile": lambda df, other: df.groupby("k")["v"].quantile(0.3),
    "group quantile frame": lambda df, other: df.groupby("g")[["v", "w"]].quantile(),
    # eager's order of equal counts is that of an unstable sort
    "group value counts": lambda df, other: (
        df.groupby("k")["g"]
        .value_counts()
        .reset_index(name="n")
        .sort_values(["k", "n", "g"], ignore_index=True)
    ),
    "group value counts frame": lambda df, other: df.groupby("g")[
        ["k", "w"]
    ].value_counts(),
    "join on a column": lambda df, other: df.join(
        other.drop_duplicates("k").set_index("k"), on="k"
    ),
    "join repeats": lambda df, other: df.join(other.set_index("k")["name"], on="k"),
    "join inner": lambda df, other: df.join(other.set_index("k"), on="k", how="inner"),
    "join filtered": lambda df, other: df[df["w"] > 0].join(
        other[other["k"] < 3].set_index("k"), on="k"
    )["name"],
    "join by labels": lambda df, other: df.set_index("k").join(other.set_index("k"))[
        ["w", "name"]
    ],
    "join default labels": lambda df, other: df.reset_index(drop=True).join(
        other[["name"]]
    ),
    "agg function": lambda df, other: df.groupby("k")["w"].agg(lambda s: s.max()),
    "agg range": lambda df, other: df.groupby("k")["v"].agg(
        lambda s: s.max() - s.min()
    ),
    "agg functions": lambda df, other: df.groupby("k").agg(
        total=("w", "sum"),
        spread=("v", lambda s: (s.max() - s.min()) / 2),
        above=("w", lambda s: (s > 0).sum()),
    ),
    "agg function of a frame": lambda df, other: df.groupby("g")[["v", "w"]].agg(
        lambda s: 1 - s.mean()
    ),
    "agg NumPy function": lambda df, other: df.groupby("k")["w"].agg(np.sum),
    "agg around the mean": lambda df, other: df.groupby("k")["v"].agg(
        lambda s: ((s - s.mean()) ** 2).sum()
    ),
    "agg root": lambda df, other: df.groupby("k")["v"].agg(
        lambda s: np.sqrt((s**2).mean())
    ),
    "apply weighted mean": lambda df, other: df.groupby("k").apply(
        lambda g: (g["v"] * g.w).sum() / g["w"].abs().sum()
    ),
    "apply a row": lambda df, other: df.groupby(["k", "g"]).apply(
        lambda g: pd.Series({"a": g["v"].sum(), "b": g["w"].max() * 2.0})
    ),
    "apply a name": lambda df, other: df.groupby("k")["w"].apply("sum"),
    "transform function": lambda df, other: df.groupby("k")["v"].transform(
        lambda s: (s - s.mean()) / s.std()
    ),
    "transform fill": lambda df, other: df.groupby("g")["v"].transform(
        lambda s: s.fillna(s.mean())
    ),
    "transform to one value": lambda df, other: df.groupby("g")["v"].transform(
        lambda s: s.max() - s.min()
    ),
    "transform running": lambda df, other: df.groupby("k")[["v", "w"]].transform(
        lambda s: s.cumsum() - s
    ),
    "group by array": lambda df, other: df.groupby(np.arange(len(df)) % 3)["w"].sum(),
    "group by array and column": lambda df, other: df[df["w"] > 0].pipe(
        lambda d: d.groupby(["k", np.arange(len(d)) % 2]).w.max()
    ),
    "group by function": lambda df, other: df.groupby(lambda i: i % 4)["v"].mean(),
    "group by dict": lambda df, other: df.groupby({0: "a", 1: "b", 2: "a"}).w.sum(),
    "group by list": lambda df, other: (
        df.groupby([i % 2 for i in range(len(df))]).w.max() if len(df) else df["w"]
    ),
    "group by array, windows": lambda df, other: df.groupby(np.arange(len(df)) // 9)[
        "w"
    ].cumsum(),
    "group by computed column": lambda df, other: (
        df[["k", "w"]].groupby(df["k"] % 2).sum()
    ),
    "group series by array": lambda df, other: (
        df["w"].groupby(np.arange(len(df)) % 5).max()
    ),
    "pipe": lambda df, other: df.pipe(lambda d: d[d["w"] > 0])["v"],
    "fill from a column": lambda df, other: df["v"].fillna(df["v"].shift(1)),
    "overwritten column": _overwritten,
    "mask made before a column": _mask_made_before_a_column,
    "caller keeps its frame": _caller_keeps_its_frame,
    "group then change": _group_then_change,
    "isin column": lambda df, other: df[df["k"].isin(other["k"])],
    "not in column": lambda df, other: df[~df["k"].isin(other["k"])],
    "isin and more": lambda df, other: (
        df[(df["v"] > 0) & ~df["k"].isin(other["k"]) & (df["w"] > -30)]
        .sort_values(["w", "t"])
        .reset_index(drop=True)
    ),
    "isin or more": lambda df, other: df[(df["w"] > 20) | df["k"].isin(other["k"])],
    "isin filtered values": lambda df, other: df.loc[
        df["k"].isin(df.loc[df["w"] > 30, "k"]), ["w", "k"]
    ],
    "isin twice": lambda df, other: df[
        df["k"].isin(other["k"]) & df["k"].isin(df["k"].head(9))
    ]["v"],
    "isin computed": lambda df, other: df[(df["k"] + 1).isin(other["k"])],
    "isin as a column": lambda df, other: _membership_columns(df, other),
    "isin as a key": lambda df, other: (
        df.assign(m=df["k"].isin(other["k"])).groupby("m")["w"].sum()
    ),
    "group of filtered isin": lambda df, other: (
        df[df["k"].isin(other["k"])].groupby("k")["v"].mean()
    ),
    "row slice": lambda df, other: df[df["w"] > 0].iloc[2:5],
    "first rows": lambda df, other: df.iloc[:4]["w"],
    "rows from": lambda df, other: df["w"].iloc[3:],
    "empty slice": lambda df, other: df.iloc[5:2],
    "slice of top": lambda df, other: df.sort_values(["w", "t"], ascending=False).iloc[
        2:6
    ],
    "floor": lambda df, other: df["t"].dt.floor("2D"),
    "group by floor": lambda df, other: (
        df.groupby(df["t"].dt.floor("7D").rename("week")).size().reset_index(name="n")
    ),
    "text slice": lambda df, other: df["g"].str[:1],
    "count table": lambda df, other: (
        df["k"]
        .value_counts()
        .rename_axis("key")
        .reset_index(name="n")
        .sort_values(["n", "key"])
    ),
    # lazy's types: a column that could get missing values is float
    "merge outer": lambda df, other: df[["k", "v"]].merge(other, how="outer"),
    "merge right": lambda df, other: df[["k", "v"]].merge(other, on="k", how="right"),
    "group list": lambda df, other: df.groupby("k")["w"].agg(["min", "max"]),
    "group first and last": lambda df, other: df.groupby("k").agg(
        a=("v", "first"), b=("g", "last")
    ),
    "group any": lambda df, other: df.assign(a=df["k"] > 2).groupby("k")["a"].any(),
    "group by level": lambda df, other: (
        df.set_index("k").groupby(level="k", observed=False)["v"].mean()
    ),
    "group by level name": lambda df, other: df.set_index("k").groupby("k").size(),
    "group present keys": lambda df, other: (
        df[["k", "v"]].groupby("k", dropna=False)["v"].sum()
    ),
    "group missing keys": lambda df, other: df.groupby("g", dropna=False)["w"].sum(),
    "group two missing keys": lambda df, other: df.groupby(
        ["t", "g"], dropna=False, as_index=False
    ).agg(a=("w", "sum"), b=("v", "max")),
    "group missing keys, unsorted": lambda df, other: df.groupby(
        "g", dropna=False, sort=False
    )[["v", "w"]].max(),
    "group missing keys, size": lambda df, other: df.groupby(
        ["g", "k"], dropna=False
    ).size(),
    "windows with missing keys": lambda df, other: df.assign(
        a=df.groupby("g", dropna=False)["w"].cumsum(),
        b=df.groupby("g", dropna=False)["v"].transform("max"),
        c=df.groupby(["t", "g"], dropna=False).cumcount(),
        d=df.groupby("g", dropna=False)["w"].transform(lambda s: s - s.mean()),
        e=df.groupby("g", dropna=False)["w"].rank(pct=True),
    ),
    "group_keys": lambda df, other: df.groupby("k", group_keys=False)["v"].max(),
    "group value counts up": lambda df, other: (
        df.groupby("k")["g"]
        .value_counts(ascending=True)
        .reset_index(name="n")
        .sort_values(["k", "n", "g"], ignore_index=True)
    ),
    "group value counts, missing too": lambda df, other: (
        df.groupby("k", as_index=False)["g"]
        .value_counts(dropna=False)
        .sort_values(["k", "count", "g"], ignore_index=True)
    ),
    "group value shares": lambda df, other: (
        df.groupby("k")["g"].value_counts(normalize=True).sort_index()
    ),
    "group value shares, missing too": lambda df, other: (
        df.groupby("g", dropna=False)["k"]
        .value_counts(normalize=True, dropna=False)
        .sort_index()
    ),
    "value counts up": lambda df, other: (
        df["g"].value_counts(ascending=True).sort_index()
    ),
    "value shares, missing too": lambda df, other: (
        df["g"].value_counts(normalize=True, dropna=False).sort_index()
    ),
    "value counts, unsorted": lambda df, other: df["g"].value_counts(
        sort=False, dropna=False
    ),
    "distinct, last": lambda df, other: df.drop_duplicates(["k", "g"], keep="last"),
    "distinct, none": lambda df, other: df.drop_duplicates(["g", "k"], keep=False),
    "distinct values, last": lambda df, other: df["g"].drop_duplicates(keep="last"),
    "duplicated": lambda df, other: df.assign(
        a=df.duplicated(["k", "g"]),
        b=df["g"].duplicated(keep="last"),
        c=df["t"].duplicated(keep=False),
    ),
    "set index, keep the column": lambda df, other: df.set_index("k", drop=False),
    "set index, append": lambda df, other: df.set_index("k", append=True),
    "size of a column": lambda df, other: df.groupby("k")["w"].size(),
    "sort by index": lambda df, other: df[df["w"] > 0].sort_index(kind="stable"),
    "sort by index down": lambda df, other: df.set_index("k").sort_index(
        ascending=False, kind="stable"
    ),
    "sort column by index": lambda df, other: df["w"].sort_index(kind="stable"),
    "loc assignment": lambda df, other: _loc_assignment(df),
    "describe": lambda df, other: df.loc[df["k"] > 0, ["w", "g", "v"]].describe(),
    "describe a column": lambda df, other: df["v"].describe(),
    "frame totals": lambda df, other: _frame_totals(df),
    "frame agg": lambda df, other: df[["k", "w"]].agg(["min", "max", "sum"]),
    "query": lambda df, other: _queries(df),
    "eval": lambda df, other: df.eval("x = w * 2 + k").eval("x > 3 and not k == 2"),
    "replace": lambda df, other: _replaced(df),
    "frame where": lambda df, other: df[["v"]].where(df[["v"]] > 0),
    "frame mask": lambda df, other: df[["k", "w"]].mask(df[["k", "w"]] < 2, 0),
    "where other column": lambda df, other: df["k"].where(df["k"] > 2, df["w"]),
    "frame running": lambda df, other: df[["k", "w"]].cumsum().shift(1).diff(),
    "fill down": lambda df, other: df[["v", "g"]].ffill().bfill(),
    "columns by loc": lambda df, other: df[df["w"] > 0].loc[:, ["g", "v"]],
    "mask and columns by loc": lambda df, other: df.loc[df["w"] > 0, "k":"v"],
    "columns by iloc": lambda df, other: df[df["w"] > 0].iloc[2:9, [0, 3]],
    "last rows by iloc": lambda df, other: df[df["w"] > 0].iloc[-4:],
    "one group": lambda df, other: _picked(df),
    "callable loc": lambda df, other: df.loc[lambda d: d["w"] > 3, "w"],
    "array mask": lambda df, other: df[np.arange(len(df)) % 3 == 0]["w"] + 1,
    "mask of other rows": lambda df, other: df[df[df["w"] > -99]["w"] > 0],
    "concat": lambda df, other: capture_concat([df, df[df["w"] > 0]]),
    "concat columns that differ": lambda df, other: capture_concat(
        [df[["w", "v"]], df[["g", "w"]].head(5)]
    ),
    "concat keys": lambda df, other: capture_concat(
        {"a": df[["w"]], "b": df[["w"]].tail(3)}, names=["part"]
    ),
    "concat columns": lambda df, other: capture_concat(
        [df["w"], df[["k", "g"]]], axis=1
    ),
    "concat series": lambda df, other: capture_concat([df["k"], df["w"]]),
    "reindex columns": lambda df, other: df.reindex(columns=["w", "new", "g"]),
    "unique": lambda df, other: pd.Series(df["g"].unique()),
    "frame arithmetic": lambda df, other: df[["k", "v"]] * 2 - 1,
    "frame comparison": lambda df, other: df[["k", "v"]] > df[["k", "v"]] / 2,
    "frame maps": lambda df, other: df[["k", "v"]].abs().fillna(1).isna(),
    "frame astype": lambda df, other: df.astype({"v": "float32"}),
    "where": lambda df, other: df["k"].where(df["k"] > 2, 0),
    "mask": lambda df, other: df["k"].mask(df["k"] > 2, -1),
    "distinct values": lambda df, other: df["k"].drop_duplicates(),
    "integer labels": lambda df, other: _integer_labels(df),
    "labels to columns": lambda df, other: df.reset_index(),
    "labels after merge": _labels_after_merge,
    "numbered after merge": _numbered_after_merge,
    "column labels": _column_labels,
    "branch": _branch,
}

# programs with a step that has no plan
MIXED = {
    "reindex": lambda df, other: _reindexed(df),
    "apply": lambda df, other: df.assign(a=df["w"].apply(lambda x: f"{x}")),
    "other rows": lambda df, other: df.assign(z=other["k"]),
    "array column": lambda df, other: df.assign(z=np.arange(len(df)))[["z", "k"]],
    "iloc": lambda df, other: df.iloc[[2, 1]] if len(df) else df.iloc[-1:],
    "ufunc": lambda df, other: np.sqrt(df["w"].abs()),
    "inplace": lambda df, other: _inplace(df),
    "group lambda": lambda df, other: df.groupby("k")["w"].agg(lambda s: s.iloc[-1]),
    "apply rows": lambda df, other: df.groupby("k").apply(lambda g: g.head(2)),
    "transpose": lambda df, other: df[["k", "w"]].T,
}


def _loc_assignment(df):
    df.loc[df["w"] > 0, "w"] = 0
    return df[df["w"] == 0]


def _inplace(df):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", Pandas4Warning)
        df.sort_values(["w", "t"], inplace=True)
        df.reset_index(drop=True, inplace=True)
    return df[df["w"] > 0]


def _assert_same(got, expected):
    if isinstance(expected, (list, dict)):
        assert len(got) == len(expected)
        for key in expected if isinstance(expected, dict) else range(len(expected)):
            _assert_same(got[key], expected[key])
        return
    if expected is None:
        assert got is None
        return
    if not isinstance(expected, (pd.DataFrame, pd.Series)):
        tm.assert_almost_equal(got, expected)
        return
    assert type(got) is type(expected)
    if isinstance(expected, pd.DataFrame):
        tm.assert_frame_equal(got, expected)
    else:
        tm.assert_series_equal(got, expected)


# need eager where a condition or a key may be missing
ONLY_NUMPY = {
    "map a series",
    "several quantiles",
    "standardized",
    *("where", "mask", "loc assignment", "frame astype"),
    *("describe", "describe a column", "frame where", "frame mask"),
    "where other column",
}


# eager makes a NumPy column of the values that functions return
STORED_AS_THE_COLUMN = {"apply a row", "apply weighted mean", "transform to one value"}
# eager has no group to call the function with
NEED_A_GROUP = {
    *("agg function of a frame", "apply a row", "apply weighted mean"),
    "transform running",
}


def _as_lazy(expected, name, kind):
    """What eager answers, where its type or name depends on the values."""
    if kind == "empty" and name in ("group shift", "group diff"):
        return expected.astype("float64")
    if kind == "empty" and name == "join inner":
        return expected.rename_axis(None)
    if kind == "arrow" and name == "group rank of times":
        return expected.astype("double[pyarrow]")
    if kind == "masked" and name.startswith("value "):
        # eager counts text in Arrow's integers here, and masked ones per group
        return expected.astype("Float64" if "shares" in name else "Int64")
    if kind in ("masked", "arrow") and name in STORED_AS_THE_COLUMN:
        return expected.astype("Float64" if kind == "masked" else "double[pyarrow]")
    return expected


def _left_the_plan(session):
    return not {"fallback", "direct"}.isdisjoint(kind for kind, *_ in session.events)


def _run(program, df, other):
    captured = capture(program)
    got = captured(df, other)
    return got, captured.last_capture


@pytest.mark.parametrize("name", PLANNED)
def test_planned(request, frames, name):
    df, other = frames
    if df.empty and name in NEED_A_GROUP:
        pytest.skip("eager answers without calling the function")
    may_fall_back = name in ONLY_NUMPY and not isinstance(df["k"].dtype, np.dtype)
    if df.empty and name in ("frame agg", "frame totals"):
        may_fall_back = True  # eager's types of totals depend on it
    try:
        expected = PLANNED[name](df.copy(), other.copy())
    except NotImplementedError:
        pytest.skip("eager has no answer")
    got, session = _run(PLANNED[name], df, other)
    _assert_same(got, _as_lazy(expected, name, request.node.callspec.params["frames"]))
    assert _left_the_plan(session) == may_fall_back, session.report()


@pytest.mark.parametrize("name", MIXED)
def test_mixed(frames, name):
    df, other = frames
    try:
        expected = MIXED[name](df.copy(), other.copy())
    except Exception as err:
        with pytest.raises(type(err)):
            _run(MIXED[name], df, other)
        return
    got, session = _run(MIXED[name], df, other)
    _assert_same(got, expected)
    assert _left_the_plan(session) or df.empty


@pytest.mark.parametrize("name", [*PLANNED, *MIXED])
def test_inputs_are_not_changed(name):
    df, other = _frame("missing"), pd.DataFrame({"k": [0, 1], "name": ["a", "b"]})
    before = df.copy(), other.copy()
    _run({**PLANNED, **MIXED}[name], df, other)
    tm.assert_frame_equal(df, before[0])
    tm.assert_frame_equal(other, before[1])


# --- results, errors and reuse ---


def _captured(df):
    session = Capture()
    return session, session.frame(df)


@pytest.mark.parametrize(
    "func", ["sum", "mean", "min", "max", "count", "std", "var", "median", "nunique"]
)
def test_reductions(frames, func):
    df, _ = frames
    session, cap = _captured(df)
    expected = getattr(df["v"] * 2, func)()
    got = getattr(cap["v"] * 2, func)()
    if pd.isna(expected):
        assert pd.isna(got)
    else:
        tm.assert_almost_equal(got, expected)
    assert session.fallbacks == []


@pytest.mark.parametrize("dtype", ["float64", "Float64", "double[pyarrow]", "str"])
@pytest.mark.parametrize("values", [[1.0, 3.0, 3.0], [None, 1.0], [None], []])
def test_isin_with_missing_values(dtype, values):
    a = pd.Series([1.0, None, 2.0, 1.0, 3.0]).astype(dtype)
    df = pd.DataFrame({"a": a, "b": range(5)})
    other = pd.DataFrame({"a": pd.Series(values, dtype="float64").astype(dtype)})

    def program(df, other):
        known = df["a"].isin(other["a"])
        return df[known], df[~known], df[known | (df["b"] == 0)], known, known.sum()

    got, session = _run(program, df, other)
    *expected, count = program(df, other)
    for x, y in zip(got[:-1], expected, strict=True):
        _assert_same(x, y)
    assert got[-1] == count
    # missing values match each other in eager, except in masked columns
    assert bool(session.fallbacks) == (None in values and dtype != "Float64")


def test_isin_with_an_array():
    df = _frame("plain")

    def program(df, _):
        return df[df["k"].isin(df.loc[df["w"] > 40, "k"].unique())]

    got, session = _run(program, df, None)
    tm.assert_frame_equal(got, program(df, None))
    assert session.fallbacks == []


def test_a_membership_test_leaves_the_plan_of_its_frame_alone():
    session, cap = _captured(_frame("plain"))
    cap["k"].isin(cap["k"].head(3))
    assert "Join" not in cap._rows.plain.explain()


def test_tables_in_a_dict_are_captured():
    tables = {"a": _frame("plain"), "b": [_frame("missing")]}

    def program(t):
        return t["a"].merge(t["b"][0], on="k")["w_x"].sum()

    captured = capture(program)
    assert captured(tables) == program(tables)
    assert captured.last_capture.fallbacks == []


@pytest.mark.parametrize("sort", [True, False])
@pytest.mark.parametrize("observed", [True, False])
def test_group_by_category(sort, observed):
    df = _frame("missing")
    df["g"] = df["g"].astype(pd.CategoricalDtype(["z", "unused", "x", "y"]))

    def program(df, _):
        return df.groupby(["g"], sort=sort, observed=observed)["w"].max()

    got, session = _run(program, df, None)
    tm.assert_series_equal(got, program(df, None))
    # unsorted, eager puts the categories without a row last
    assert bool(session.fallbacks) == (not observed and not sort)


_OF_CATEGORIES = {
    "one": lambda df: df.groupby("g", observed=False).agg(
        **{f: ("w", f) for f in ["sum", "count", "min", "mean", "nunique", "prod"]},
        first=("t", "first"),
        text=("s", "max"),
        total=("v", "sum"),
        large=("w", "median"),
    ),
    "whole numbers past a float": lambda df: (
        df.assign(w=df["w"] + 2**60).groupby("g", observed=False)["w"].sum()
    ),
    "truth": lambda df: (
        df.assign(b=df["w"] > 0)
        .groupby("g", observed=False)
        .agg(any=("b", "any"), all=("b", "all"), n=("b", "sum"))
    ),
    "two": lambda df: df.groupby(["h", "g"], observed=False)["w"].agg(["sum", "min"]),
    "with values": lambda df: df.groupby(["k", "g"], observed=False)["v"].sum(),
    "with text that may be missing": lambda df: df.groupby(
        ["g", "s"], observed=False, as_index=False
    )["w"].max(),
    "size": lambda df: df.groupby(["g", "k"], observed=False).size(),
    "infinite": lambda df: (
        df.assign(v=np.inf * df["w"]).groupby("g", observed=False)["v"].sum()
    ),
    "function": lambda df: df.groupby("g", observed=False)["w"].agg(
        lambda s: s.max() - s.min()
    ),
    "windows": lambda df: df.groupby("g", observed=False)["w"].transform("sum"),
    # not every pair of k and s occurs
    "pairs that occur": lambda df: (
        df.head(9).groupby(["k", "s", "g"], observed=False)["w"].sum()
    ),
    "in between": lambda df: (
        df.head(9).groupby(["k", "g", "h"], observed=False)["w"].sum()
    ),
    "top": lambda df: (
        df.groupby("g", observed=False, as_index=False)["w"]
        .count()
        .sort_values("w", ascending=False, kind="stable")
        .head(2)
    ),
}


@pytest.mark.parametrize("name", _OF_CATEGORIES)
@pytest.mark.parametrize("kind", ["missing", "masked", "arrow"])
@pytest.mark.parametrize("ordered", [True, False])
def test_a_group_for_every_category(name, kind, ordered):
    df = _frame(kind)
    df["s"] = df["g"]
    df["g"] = (
        df["g"]
        .astype("str")
        .astype(pd.CategoricalDtype(["z", "unused", "x", "y"], ordered=ordered))
    )
    df["h"] = pd.Categorical(np.arange(len(df)) % 2, categories=[1, 7, 0])
    program = _OF_CATEGORIES[name]
    got, session = _run(lambda df, _: program(df), df, None)
    expected = program(df)
    check = tm.assert_series_equal
    if isinstance(expected, pd.DataFrame):
        check = tm.assert_frame_equal
    if name == "infinite":  # eager makes the NaN of inf - inf a missing value
        got, expected = got.astype("float64"), expected.astype("float64")
    # lazy's types: the nullable ones of masked and Arrow columns
    check(got, expected, check_dtype=kind == "missing")
    assert session.fallbacks == []


@pytest.mark.parametrize(
    "dtype",
    [
        *("str", "string", "string[pyarrow]", "float64", "float32", "Float64"),
        *("Int64", "UInt8", "int8[pyarrow]", "boolean", "bool[pyarrow]"),
        *("datetime64[us]", "datetime64[ns, UTC]", "timestamp[us][pyarrow]"),
        *("timedelta64[s]", "duration[ms][pyarrow]"),
    ],
)
@pytest.mark.parametrize("sort", [True, False])
def test_missing_keys_of_every_type(dtype, sort):
    values = [1, 0, None, 1, None, 0, 1]
    if "str" in dtype:
        keys = pd.Series(["b", "", None, "b", None, "", "b"], dtype=dtype)
    elif "time" in dtype and "delta" not in dtype:
        zone = "UTC" if "UTC" in dtype else None
        keys = pd.Series(pd.to_datetime(values, unit="D")).dt.tz_localize(zone)
    elif "delta" in dtype or "duration" in dtype:
        keys = pd.Series(pd.to_timedelta(values, unit="s"))
    else:
        keys = pd.Series(values, dtype="Float64")
    df = pd.DataFrame({"k": keys.astype(dtype), "v": range(7)})

    def program(df, _):
        grouped = df.groupby("k", dropna=False, sort=sort)
        return [
            grouped["v"].sum(),
            df["k"].drop_duplicates(),
            grouped["v"].agg(["min", "count"]).reset_index(),
        ]

    got, session = _run(program, df, None)
    for a, b in zip(got, program(df, None), strict=True):
        _assert_same(a, b)
    assert session.fallbacks == []


@pytest.mark.parametrize("kind", ["plain", "missing"])
def test_map_with_a_dict(kind):
    df = _frame(kind)

    def program(df, _):
        return df.assign(
            a=df["g"].map({"x": 1, "y": 2}),
            b=df["g"].map({"x": "one", "z": "two"}),
            c=df["k"].map({1: 0.5, 2.0: 1.5, 9: 7.0}),
            d=df["w"].map({7: "seven"}),
        )

    got, session = _run(program, df, None)
    tm.assert_frame_equal(got, program(df, None))
    assert session.fallbacks == []


@pytest.mark.parametrize(
    "table",
    [
        *({"x": 1, "y": None}, {"x": True}, {1: 2}, {"x": 2**60 + 1, "y": 1}, {}),
        *(str.swapcase, collections.defaultdict(int, x=3)),
        pd.Series({"x": True}),
    ],
)
def test_map_by_eager(table):
    df = _frame("plain")
    got, session = _run(lambda df, _: df["g"].map(table), df, None)
    tm.assert_series_equal(got, df["g"].map(table))
    assert session.fallbacks != []


def test_group_value_counts_in_order_of_appearance():
    # as eager documents; its sort by group is not stable
    df = pd.DataFrame({"k": [1, 0, 1, 0, 0, 1, 0], "g": list("bzayzbx")})
    got, session = _run(lambda d, _: d.groupby("k").g.value_counts(sort=False), df, 0)
    assert got.to_dict() == {
        (0, "z"): 2,
        (0, "y"): 1,
        (0, "x"): 1,
        (1, "b"): 2,
        (1, "a"): 1,
    }
    assert list(got.index) == [(0, "z"), (0, "y"), (0, "x"), (1, "b"), (1, "a")]
    assert session.fallbacks == []


@pytest.mark.parametrize("part", [(None, 3), (2, 9), (50, None), (7, 3), (-3, None)])
def test_rows_by_a_slice(part):
    def program(df, _):
        rows = slice(*part)
        return [df[rows], df["w"][rows], df[df["w"] > 0].iloc[rows]]

    df = _frame("plain")
    got, session = _run(program, df, None)
    for a, b in zip(got, program(df, None), strict=True):
        _assert_same(a, b)
    assert session.fallbacks == []

    # labels that a slice may or may not read: eager decides
    df.index = np.arange(len(df)) / 2
    got, session = _run(lambda df, _: df[1:4], df, None)
    tm.assert_frame_equal(got, df[1:4])


def test_results_of_an_eager_group_by_combine_with_captured_frames(frames):
    df, _ = frames

    def program(df, other):
        first = df.groupby("k", group_keys=False)["v"].max().reset_index()
        out = first.merge(df[["k", "w"]], on="k")
        rolled = df["k"].rolling(2).sum()
        parts = [part[part["w"] > 0] for _, part in df.groupby("k")]
        return [out, df.assign(r=rolled), *parts]

    got, session = _run(program, df, None)
    for a, b in zip(got, program(df, None), strict=True):
        tm.assert_frame_equal(a, b)
    assert session.fallbacks != []


def test_shifted_names_and_periods_of_other_kinds():
    df = _frame("plain")
    session, cap = _captured(df)
    tm.assert_frame_equal(
        cap["v"].to_frame(name=None).to_pandas(), df["v"].to_frame(name=None)
    )
    tm.assert_frame_equal(cap["v"].shift([1, 2]).to_pandas(), df["v"].shift([1, 2]))
    assert len(session.fallbacks) == 2


def test_a_missing_column_raises_where_it_is_named():
    session, cap = _captured(_frame("plain"))
    out = cap[cap["w"] > 0]
    with pytest.raises(KeyError, match="nope"):
        out["nope"]
    with pytest.raises(KeyError, match="nope"):
        out[["w", "nope"]]
    with pytest.raises(AttributeError, match="nope"):
        out.nope
    assert not session.events


def test_shape_columns_and_dtypes(frames):
    df, _ = frames
    session, cap = _captured(df)
    out = cap[cap["w"] > 0].assign(z=lambda d: d["w"] + 1)
    expected = df[df["w"] > 0].assign(z=lambda d: d["w"] + 1)
    tm.assert_index_equal(out.columns, expected.columns)
    tm.assert_series_equal(out.dtypes, expected.dtypes)
    assert not session.events
    assert out.shape == expected.shape
    assert len(out["z"]) == len(expected)
    assert out.empty == expected.empty


@pytest.mark.parametrize("op", ["merge", "distinct", "tail"])
def test_len_after_other_steps(frames, op):
    def program(df, other):
        if op == "merge":
            return len(df.merge(other, on="k"))
        if op == "distinct":
            return len(df.drop_duplicates(subset=["g"]))
        return len(df[df["w"] > 0].tail(3))

    assert capture(program)(*frames) == program(*frames)


def test_repr(frames):
    df, _ = frames
    _, cap = _captured(df)
    assert repr(cap[cap["w"] > 0]) == repr(df[df["w"] > 0])


def _joins(plan):
    return isinstance(plan, Join) + sum(_joins(child) for child in plan.children())


def test_rows_are_computed_once_for_later_results(monkeypatch):
    from pandas.lazy.frame import LazyDataFrame

    ran = []
    collect = LazyDataFrame.collect

    def spy(self, **kwargs):
        ran.append(_joins(self._plan))
        return collect(self, **kwargs)

    monkeypatch.setattr(LazyDataFrame, "collect", spy)
    other = pd.DataFrame({"k": [0, 1, 2], "name": list("abc")})
    df = _frame("missing")
    _, cap = _captured(df)
    joined = cap.merge(other, on="k")
    expected = df.merge(other, on="k")

    assert joined["w"].sum() == expected["w"].sum()
    assert ran == [1]
    # the second result keeps the joined column it reads
    assert joined["w"].max() == expected["w"].max()
    assert joined["w"].min() == expected["w"].min()
    assert sum(ran) == 2
    # a column not kept so far is added
    assert joined["name"].max() == expected["name"].max()
    tm.assert_frame_equal(joined[["name", "w"]].to_pandas(), expected[["name", "w"]])
    assert sum(ran) == 3


def test_kept_rows_have_their_labels():
    # first two results without the index, then one with it
    df = _frame("labels")
    _, cap = _captured(df)
    part, expected = cap[cap["w"] > 0], df[df["w"] > 0]
    assert part["w"].sum() == part["w"].sum()
    tm.assert_frame_equal(part.to_pandas(), expected)

    df = _frame("plain")
    other = pd.DataFrame({"k": [0, 1, 2], "name": list("abc")})
    _, cap = _captured(df)
    part, expected = cap.merge(other, on="k"), df.merge(other, on="k")
    part, expected = part[part["w"] > 0], expected[expected["w"] > 0]
    assert part["w"].sum() == part["w"].sum()
    tm.assert_frame_equal(part.to_pandas(), expected)
    by = ["w", "t"]
    tm.assert_frame_equal(part.sort_values(by).to_pandas(), expected.sort_values(by))


def test_the_source_may_change_after_capture():
    df = _frame("plain")
    expected = df[df["w"] > 0]
    _, cap = _captured(df)
    out = cap[cap["w"] > 0]
    df["w"] = 0
    df.loc[0, "k"] = 99
    tm.assert_frame_equal(out.to_pandas(), expected)


def test_a_returned_result_is_the_callers():
    df = _frame("plain")
    _, cap = _captured(df)
    out = cap[cap["w"] > 0]
    result = out.to_pandas()
    result["w"] = 0
    result.loc[result.index[0], "k"] = 99
    tm.assert_frame_equal(out.to_pandas(), df[df["w"] > 0])
    assert out["w"].sum() == df.loc[df["w"] > 0, "w"].sum()


def test_group_keys_and_row_labels_do_not_share_a_name():
    df = pd.DataFrame({"k": [30, 10, 20, 10], "w": [1, 2, -9, 4]})

    def program(df):
        out = df.groupby("k", as_index=False)["w"].sum()
        return out[out["w"] > 0]

    tm.assert_frame_equal(capture(program)(df), program(df))


def test_pandas_namespace(tmp_path):
    left = pd.DataFrame({"k": [1, 2, 3], "v": [1.0, 2.0, 3.0]})
    path = tmp_path / "left.csv"
    left.to_csv(path, index=False)

    def program(pd):
        df = pd.read_csv(path)
        both = pd.concat([df, df], ignore_index=True)
        right = pd.DataFrame({"k": [1, 3], "name": ["a", "b"]})
        return pd.merge(both, right, on="k").groupby("name")["v"].sum()

    session = Capture()
    tm.assert_series_equal(program(session.pandas).to_pandas(), program(pd))
    assert session.fallbacks == []


def test_tied_rows_keep_their_order():
    # eager's default sort is not stable; captured code sorts stably
    df = pd.DataFrame({"a": np.arange(5000) % 3, "b": np.arange(5000)})
    got = capture(lambda df: df.sort_values("a"))(df)
    tm.assert_frame_equal(got, df.sort_values("a", kind="stable"))


def test_types_of_a_left_join_do_not_depend_on_the_rows():
    left = pd.DataFrame({"k": [1, 2]})
    right = pd.DataFrame({"k": [1, 2], "n": [5, 6]})
    got = capture(lambda a, b: a.merge(b, on="k", how="left"))(left, right)
    assert got["n"].dtype == "float64"
    tm.assert_frame_equal(got, left.merge(right, on="k", how="left"), check_dtype=False)


def test_filter_on_a_constant_column():
    df = pd.DataFrame({"k": [1, 2]})

    def program(df):
        df["one"] = 1
        return df[df["one"] > 5]

    tm.assert_frame_equal(capture(program)(df), program(df.copy()))


# --- going on after a step in eager pandas ---


def test_plan_goes_on_after_a_fallback(monkeypatch):
    df = _frame("plain")

    def program(df):
        df = df.sort_values(["w", "t"]).drop_duplicates(subset=["k", "w"])
        df["root"] = np.sqrt(df["w"].abs())
        df["place"] = np.arange(len(df))
        df["late"] = df["t"].dt.strftime("%Y") + df["g"]
        return df[df["root"] > 2].groupby("k")["place"].sum()

    session = Capture()
    frame = session.frame(df)
    computed = []
    collect = LazyDataFrame.collect

    def count(self, *args, **kwargs):
        computed.append("Distinct" in self.explain())
        return collect(self, *args, **kwargs)

    monkeypatch.setattr(LazyDataFrame, "collect", count)
    got = program(frame).to_pandas()
    tm.assert_series_equal(got, program(df.copy()))
    assert sum(computed) == 1  # the rows are computed once, whatever eager adds


def test_column_from_eager_leaves_older_objects_alone():
    df = _frame("plain")

    def program(df):
        part = df[df["w"] > 0]
        other = part[["k"]]
        twice = part["w"] * 2
        values = np.arange(len(part))
        part["n"] = values
        values[:] = 0
        part["n"] = part["n"] + twice
        part["k"] = part["k"].map(lambda value: -value)
        return [part, other, twice]

    for got, expected in zip(capture(program)(df), program(df.copy()), strict=True):
        tm.assert_equal(got, expected)


@pytest.mark.parametrize("value", [[1, 2], np.zeros((20, 2)), {"a": 1}])
def test_column_that_eager_refuses(value):
    def program(df):
        df = df[df["w"] > 0]
        df["n"] = value
        return df

    df = _frame("plain")
    try:
        expected = program(df.copy())
    except Exception as err:
        with pytest.raises(type(err)):
            capture(program)(df)
    else:
        tm.assert_frame_equal(capture(program)(df), expected)


@pytest.mark.parametrize("func", ["count", "nunique", "any", "all"])
def test_numeric_only_where_eager_has_none(func):
    df = _frame("plain")
    try:
        getattr(df.groupby("k"), func)(numeric_only=True)
    except TypeError:
        with pytest.raises(TypeError, match="numeric_only"):
            capture(lambda df: getattr(df.groupby("k"), func)(numeric_only=True))(df)


# --- bins of time ---


def _timed(kind):
    n = 200
    rng = np.random.default_rng(1)
    seconds = rng.integers(0, 6 * 86400, n) * (rng.random(n) < 0.5)
    df = pd.DataFrame(
        {
            "t": pd.Timestamp("2024-01-01 03:17") + pd.to_timedelta(seconds, unit="s"),
            "k": rng.integers(0, 4, n),
            "g": rng.choice(list("abc"), n),
            "v": rng.normal(size=n),
            "n": rng.integers(0, 99, n),
        }
    )
    if kind == "missing":
        df.loc[::9, "t"] = pd.NaT
        df.loc[rng.random(n) < 0.6, "v"] = np.nan
        df.loc[::7, "g"] = np.nan
    return df.convert_dtypes() if kind == "masked" else df


BINNED = {
    "grouper": lambda df, f: df.groupby(pd.Grouper(key="t", freq=f))["v"].mean(),
    "grouper size": lambda df, f: df.groupby(pd.Grouper(key="t", freq=f)).size(),
    "grouper and key": lambda df, f: df.groupby(["g", pd.Grouper(key="t", freq=f)])[
        ["n", "v"]
    ].agg({"n": "first", "v": "max"}),
    "grouper window": lambda df, f: df.groupby([pd.Grouper(key="t", freq=f), "k"])[
        "n"
    ].cumsum(),
    "resample": lambda df, f: df.set_index("t").resample(f)["n"].max(),
    "resample on": lambda df, f: df.resample(f, on="t").sum(numeric_only=True),
    "resample size": lambda df, f: df.set_index("t").resample(f)["v"].size(),
    "resample a series": lambda df, f: (
        df.set_index("t")["n"].resample(f).agg(["min", "std", "nunique", "sum"])
    ),
    "resample by column": lambda df, f: (
        df.set_index("t").resample(f).agg({"n": "sum", "v": "median", "g": "max"})
    ),
    "resample named": lambda df, f: df.resample(f, on="t").agg(
        a=("n", "sum"), b=("v", "var")
    ),
    "resample groups": lambda df, f: (
        df.set_index("t").groupby("k").resample(f)["v"].mean()
    ),
    "resample groups of two keys": lambda df, f: (
        df.groupby(["g", "k"]).resample(f, on="t")["n"].count()
    ),
}


@pytest.mark.parametrize("kind", ["plain", "missing", "masked"])
@pytest.mark.parametrize("name", BINNED)
@pytest.mark.parametrize("freq", ["h", "D", "6h", "7D", "7h", "W"])
def test_bins_of_time(kind, name, freq):
    df = _timed(kind)
    session = Capture()
    got = unwrap(BINNED[name](session.frame(df), freq))
    # eager's index has no freq where some times are missing
    tm.assert_equal(got, BINNED[name](df, freq), check_freq=False)
    # the others do not divide a day, or end on a certain one
    assert _left_the_plan(session) == (freq not in ("h", "D", "6h"))


@pytest.mark.parametrize(
    "program",
    [
        lambda df: df.resample("D", on="t")["v"].first(),  # by time, not by row
        lambda df: df.resample("D", on="t", closed="right")["n"].sum(),
        lambda df: df.groupby(pd.Grouper(key="t", freq="D"))["n"].cumsum(),
        lambda df: df.groupby(pd.Grouper(key="t", freq="D"), sort=False)["n"].sum(),
        lambda df: df.groupby(pd.Grouper(key="t", freq="D", origin="epoch")).size(),
        lambda df: df[:0].resample("D", on="t")["n"].sum(),
        lambda df: len(df.resample("D", on="t")),
    ],
)
def test_bins_by_eager(program):
    df = _timed("plain")
    session = Capture()
    tm.assert_equal(unwrap(program(session.frame(df))), program(df))
    assert _left_the_plan(session)


def test_bins_with_a_sum_that_is_missing():
    df = _timed("plain")
    df.loc[[0, 1], "v"] = [np.inf, -np.inf]
    df["t"] = df["t"].dt.normalize()

    def program(df):
        return df.resample("D", on="t")["v"].sum()

    tm.assert_series_equal(capture(program)(df), program(df))


def test_key_changed_after_grouping_by_time():
    df = _timed("plain")

    def program(df):
        grouped = df.groupby(["k", pd.Grouper(key="t", freq="D")])
        df["k"] = 0
        return grouped["n"].agg(lambda s: s.iloc[0])

    tm.assert_series_equal(capture(program)(df), program(df.copy()))


# --- windows of a number of rows ---


def _back_beside(df):
    df["r"] = df.groupby("g")["v"].rolling(3).mean().reset_index(level=0, drop=True)
    df["n"] += 1
    return df


ROLLED = {
    "a series": lambda df: df["v"].rolling(3).mean(),
    "a frame": lambda df: df[["n", "v"]].rolling(3, min_periods=1).std(ddof=0),
    "several functions": lambda df: df["n"].rolling(4).agg(["sum", "median"]),
    "groups": lambda df: df.groupby("g")["v"].rolling(3).mean(),
    "groups by two keys": lambda df: (
        df.groupby(["g", "k"])[["n", "v"]].rolling(3, min_periods=1).max()
    ),
    "groups, missing keys too": lambda df: (
        df.groupby("g", dropna=False)["v"].rolling(2, min_periods=1).count()
    ),
    "groups by column": lambda df: (
        df.groupby("k").rolling(3).agg({"n": "min", "v": "var"})
    ),
    "filtered groups": lambda df: df[df["n"] > 20].groupby("k")["n"].rolling(2).sum(),
    "a function": lambda df: df.groupby("g")["v"].transform(
        lambda s: s - s.rolling(5, min_periods=1).mean()
    ),
    "beside the rows": _back_beside,
    "beside sorted rows": lambda df: _back_beside(
        df.sort_values(["g", "n"], kind="stable")
    ),
    "one level": lambda df: (
        df.groupby("k")["v"].rolling(2).sum().reset_index(level="k")
    ),
    "forward": lambda df: df.groupby("g")["v"].ffill(),
    "backward": lambda df: df.groupby("k")[["v", "n"]].bfill(limit=1),
    "forward by name": lambda df: df.groupby("g")["v"].transform("ffill"),
}


@pytest.mark.parametrize("kind", ["plain", "missing", "masked"])
@pytest.mark.parametrize("name", ROLLED)
def test_rolling(kind, name):
    df = _timed(kind).drop(columns="t")
    session = Capture()
    got = unwrap(ROLLED[name](session.frame(df)))
    tm.assert_equal(got, ROLLED[name](df.copy()))
    assert not session.fallbacks


@pytest.mark.parametrize(
    "program",
    [
        lambda df: df.groupby("k", sort=False)["v"].rolling(2).sum(),
        lambda df: df.groupby("k", as_index=False)["v"].rolling(2).sum(),
        lambda df: df.groupby("k")["v"].rolling(3, center=True).sum(),
        lambda df: df.set_index("t").sort_index(kind="stable")["v"].rolling("2D").sum(),
        lambda df: df["v"].rolling(3).apply(np.max, raw=True),
        lambda df: df.astype({"g": "category"}).groupby("g")["v"].rolling(2).sum(),
        lambda df: df.set_index("k").groupby("k")["v"].rolling(2).sum(),
        lambda df: pd.Series([len(part) for part in df["v"].rolling(3)]),
    ],
)
def test_rolling_by_eager(program):
    df = _timed("plain")
    session = Capture()
    tm.assert_equal(unwrap(program(session.frame(df))), program(df))
    assert _left_the_plan(session)


def test_windows_beside_rows_with_repeated_labels():
    df = _timed("plain").set_index("k", drop=False).rename_axis(None)
    with pytest.raises(ValueError, match="duplicate labels"):
        unwrap(_back_beside(Capture().frame(df)))


# --- rows computed once ---


def test_text_in_use_is_computed_once(monkeypatch):
    df = _frame("plain")
    queries = _count_queries(monkeypatch)
    session, cap = _captured(df)
    text = cap["g"].str.upper()
    counts = text.value_counts()
    counts.to_pandas()
    text.isna().sum()

    def makes_text(plan):
        return "str_upper" in str(getattr(plan, "exprs", "")) or any(
            makes_text(child) for child in plan.children()
        )

    assert sum(makes_text(query._plan) for query in queries) == 1
    tm.assert_series_equal(text.to_pandas(), df["g"].str.upper())
    assert not session.fallbacks


def test_groups_in_use_are_computed_once(monkeypatch):
    df = _frame("plain")
    queries = _count_queries(monkeypatch)
    _, cap = _captured(df)
    sums = cap.groupby("k", as_index=False)["w"].sum()
    top = sums.sort_values("w", kind="stable").head(2)
    assert len(top.to_pandas()) == 2
    n = len(queries)
    sums.to_pandas()
    assert all(not hasattr(q._plan.input, "group_by") for q in queries[n:])
    tm.assert_frame_equal(sums.to_pandas(), df.groupby("k", as_index=False)["w"].sum())


@pytest.mark.parametrize(
    "change", ["none", "missing", "infinite", "tiny", "close", "one value"]
)
def test_corr(change):
    df = _frame("plain")[["v", "w", "k"]].fillna(1.0)
    left = change in ("missing", "infinite", "tiny", "close")
    if change == "missing":
        df.loc[3, "v"] = np.nan
    elif change == "infinite":
        df.loc[3, "v"] = np.inf
    elif change == "tiny":
        df["v"] *= 1e-170
    elif change == "close":
        df["v"] = 1.35951 + (df["k"] > 1) * 7e-16
    elif change == "one value":
        df["v"] = 0.1
    session = Capture()
    got = session.frame(df).corr().to_pandas()
    tm.assert_frame_equal(got, df.corr())
    assert _left_the_plan(session) == left


# --- text that is read, and times as text ---

READ = {
    "date": (["0001-01-01", "2024-02-29"], True),
    "date and time": (["2024-02-29 10:11:12", "2024-01-01 00:00:00"], True),
    "date T time": (["2024-02-29T10:11:12.25", "2024-01-01T00:00:00.00"], True),
    "dates of two lengths": (["2024-02-29", "2024-02-29 10:11:12"], False),
    "two marks": (["2024-02-29 10:11:12", "2024-02-29T10:11:12"], False),
    "no such day": (["2024-02-29", "2023-02-29"], False),
    "year zero": (["2024-02-29", "0000-01-01"], False),
    "other dates": (["29/02/2024", "01/01/2024"], False),
    "a zone": (["2024-02-29T10:11:12Z"], False),
}


@pytest.mark.filterwarnings("ignore:Could not infer format")
@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("name", READ)
def test_dates_of_text(name, missing):
    text, is_read = READ[name]
    text = pd.Series([*text, None] if missing else text, name="t", dtype="str")
    df = pd.DataFrame({"t": text, "n": 1})[::-1]
    session = Capture()

    def program(pd, df):
        return df.assign(d=pd.to_datetime(df["t"].str.strip()))

    try:
        expected = program(pd, df)
    except ValueError as err:
        with pytest.raises(type(err)):
            program(session.pandas, session.frame(df)).to_pandas()
    else:
        got = program(session.pandas, session.frame(df)).to_pandas()
        tm.assert_frame_equal(got, expected)
    assert (session.fallbacks == []) == is_read


@pytest.mark.parametrize(
    "text",
    [
        *(["1", "-20"], ["1.5", ".5", "1e300"], ["1", None], ["1", "2.0"]),
        *(["0x1f"], ["+1"], ["nan", "1"], ["inf"], [""], [" 1"], ["1_000"], ["x"]),
        *(["9223372036854775808"], ["1", "99999999999999999999"], [None]),
    ],
)
@pytest.mark.parametrize("func", ["to_numeric", "float", "int"])
def test_numbers_of_text(text, func):
    text = pd.Series(text, dtype="str", index=range(5, 5 + len(text)))

    def program(pd, text):
        if func == "to_numeric":
            return pd.to_numeric(text)
        return text.astype(func)

    session = Capture()
    captured = session.frame(text.to_frame("t"))["t"].rename(None)
    try:
        expected = program(pd, text)
    except (ValueError, TypeError, OverflowError) as err:
        with pytest.raises(type(err)):
            unwrap(program(session.pandas, captured))
    else:
        tm.assert_series_equal(unwrap(program(session.pandas, captured)), expected)


@pytest.mark.parametrize("n", [3, 20_000])
def test_times_as_text(n):
    times = pd.Series(pd.date_range("2024-01-31", periods=n, freq="7h"), name="t")
    times[1] = pd.NaT
    session = Capture()
    captured = session.frame(times.to_frame())["t"]
    for func in (
        lambda t: t.dt.strftime("%Y-%m"),
        lambda t: t.dt.day_name(),
        lambda t: t.dt.to_period("M").astype(str),
        lambda t: t.dt.to_period("D").astype("str"),
        lambda t: t.dt.to_period("D").astype(object),
        lambda t: t.dt.to_period("D").dt.month,
    ):
        tm.assert_series_equal(func(captured).to_pandas(), func(times))


def test_a_column_that_eager_makes_stays_beside_its_rows():
    df = _frame("duplicate labels")
    session, cap = _captured(df)

    def program(df):
        near = np.sqrt(df["w"].abs())
        return df.assign(x=near.round(1))[near > 1]["x"].sum()

    assert program(cap) == program(df)
    # labels are never looked at, which here would be an error
    assert not any("other rows" in why for _, _, why in session.events)


# --- columns that have a name ---


def _wide(pd):
    """What ``unstack`` gives, with columns named ``m``."""
    return pd.DataFrame(
        {"a": [1.0, 2.0, None, 2.0], "b": [3.0, 1.0, 2.0, 0.0]},
        index=pd.Index([5, 6, 7, 8], name="k"),
    ).rename_axis(columns="m")


def _set_name(name):
    def change(df, _):
        df.columns.name = name
        return df[df["a"] > 1]

    return change


NAMED = {
    "columns": lambda df, _: df[["b"]],
    "mask": lambda df, _: df[df["b"] > 1],
    "loc": lambda df, _: df.loc[df["b"] > 1, ["a"]],
    "assign": lambda df, _: df.assign(c=df["a"] * 2, d=1),
    "rename": lambda df, _: df.rename(columns={"a": "c"}),
    "fillna": lambda df, _: df.fillna(0) + 1,
    "sort": lambda df, _: df.sort_values("a", kind="stable").head(2),
    "reindex": lambda df, _: df.reindex(columns=["b", "a"]),
    "reset_index": lambda df, _: df.reset_index(),
    "share": lambda df, _: df / df.sum(),
    "sum": lambda df, _: df.sum(),
    "missing": lambda df, _: df.isna().sum(),
    "summary": lambda df, _: df.agg(["sum", "max"]),
    "describe": lambda df, _: df.describe(),
    "corr": lambda df, _: df[["b"]].assign(c=df["b"] % 2).corr(),
    "query": lambda df, _: df.query("a > 1"),
    "dtypes": lambda df, _: df.dtypes,
    "other name": lambda df, _: df.rename_axis(columns="z").dropna(),
    "no name": lambda df, _: df.rename_axis(columns=None).dropna(),
    "name set": _set_name("z"),
    "name taken away": _set_name(None),
    "merge": lambda df, other: df.reset_index().merge(other, on="k"),
    "merge, right": lambda df, other: other.merge(df.reset_index(), on="k"),
    "join": lambda df, other: other.join(df, on="k"),
    "name of the left": lambda df, _: df + df.rename_axis(columns=None),
    "no name on the left": lambda df, _: df.rename_axis(columns=None) + df,
}


@pytest.mark.parametrize("is_ready", [True, False])
@pytest.mark.parametrize("name", NAMED)
def test_columns_with_a_name(name, is_ready):
    other = pd.DataFrame({"k": [5, 6, 6], "z": [1, 2, 3]})
    session = Capture()

    def program(pd, other):
        df = _wide(pd)
        if not is_ready:
            df = df[df["b"] >= 0]
        return NAMED[name](df, other)

    expected = program(pd, other)
    got = program(session.pandas, session.frame(other))
    assert session.fallbacks == [] or is_ready
    if expected.ndim == 1:
        tm.assert_series_equal(unwrap(got), expected)
        assert unwrap(got).index.name == expected.index.name
    else:
        tm.assert_frame_equal(got.to_pandas(), expected)
        assert got.columns.name == expected.columns.name


def test_concat_of_columns_with_a_name():
    session = Capture()
    for axis in (0, 1):
        for name in ("m", "z", None):

            def program(pd, axis=axis, name=name):
                df = _wide(pd)
                other = df.rename(columns=lambda c: c + "2" * axis)
                return pd.concat([df, other.rename_axis(columns=name)], axis=axis)

            got, expected = program(session.pandas), program(pd)
            tm.assert_frame_equal(got.to_pandas(), expected)
            assert got.columns.name == expected.columns.name
    assert "concat" not in session.fallbacks


# --- times between times ---


@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_lengths_of_time(unit, missing):
    rng = np.random.default_rng(3)
    limit = {"s": 10**11, "ms": 10**14, "us": 10**17, "ns": 9 * 10**18}[unit]
    times = pd.Series(rng.integers(-limit, limit, 500)).astype(f"m8[{unit}]")
    if missing:
        times[7] = pd.NaT
    df = pd.DataFrame({"d": times, "k": np.arange(500) % 3})
    session, cap = _captured(df)

    def program(df):
        return df.assign(days=df["d"].dt.days, s=df["d"].dt.total_seconds() / 60)

    tm.assert_frame_equal(program(cap).to_pandas(), program(df), check_exact=True)
    # in eager a remainder of long times in ns is rounded if one is missing
    assert session.fallbacks == ["Series.dt.total_seconds"] * (unit == "ns")


def test_windows_are_computed_once_for_a_total_and_the_rows():
    df = _frame("duplicate labels")
    session, cap = _captured(df)

    def program(df):
        df = df.assign(x=df.groupby("k")["w"].cumsum(), y=df.groupby("k")["w"].shift())
        middle = df["x"].mean()
        node = getattr(getattr(df, "_rows", None), "plain", None)
        return df[df["x"] > middle]["y"].sum(), node

    got, plan = program(cap)
    assert got == program(df)[0]
    slot = _slot(plan._plan)
    assert slot is not None and {"x", "y"} <= slot.columns


# --- what takes no query, or a smaller one ---


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("empty", [False, True])
def test_shares_of_missing_values(kind, empty):
    df = _frame(kind)
    df = df[:0] if empty else df
    session, cap = _captured(df)

    def program(df):
        part = df[df["k"] > 1]
        return [
            *(df.isna().sum(), df.isna().mean(), df.notna().sum(), df.notna().mean()),
            *(part["w"].isna().mean(), part["w"].isna().sum(), part.notna().sum()),
        ]

    for got, expected in zip(program(cap), program(df), strict=True):
        if isinstance(expected, pd.Series):
            tm.assert_series_equal(got.to_pandas(), expected)
        else:
            assert isinstance(got, float) == isinstance(expected, float)
            assert got == expected or (np.isnan(got) and np.isnan(expected))
    assert session.fallbacks == []


@pytest.mark.parametrize("kind", ["plain", "missing", "labels", "masked", "arrow"])
def test_columns_that_are_there_take_no_query(monkeypatch, kind):
    df = _frame(kind)
    _, cap = _captured(df)
    planned = cap[cap["k"] > 0].assign(x=cap["w"] * 2)
    first = planned.to_pandas()

    def refuse(*args, **kwargs):
        raise AssertionError("a query")

    monkeypatch.setattr("pandas.lazy.capture.rows._collect", refuse)
    expected = df[df["k"] > 0].assign(x=df["w"] * 2)
    got = planned[["x", "k"]].rename(columns={"x": "y"}).to_pandas()
    tm.assert_frame_equal(got, expected[["x", "k"]].rename(columns={"x": "y"}))
    # writing to one result changes neither the other nor what is kept
    got.iloc[0, 0] = 77
    first.iloc[1, 0] = first.iloc[0, 0]
    tm.assert_series_equal(planned["x"].to_pandas(), expected["x"])
    tm.assert_frame_equal(planned[["x", "k"]].to_pandas(), expected[["x", "k"]])


# --- the report ---


def test_report_names_the_lines():
    def program(df):
        df = df.sort_values("w", kind="stable")
        df["root"] = np.sqrt(df["w"].abs())  # leaves the plan
        df["w"] = df["w"] + 1  # stays in it
        return df["w"].map(lambda value: inner(df, value)).sum()

    def inner(df, value):
        return value + df["w"].max()  # part of the line that calls it

    capture_program = capture(program)
    capture_program(_frame("plain"))
    report = capture_program.last_capture.report().splitlines()
    assert "in all: fallback 2, run " in report[0]
    *timed, rest = [line for line in report[1:] if " ms " in line]
    assert any("leaves the plan" in line for line in timed)
    assert not any("stays in it" in line for line in timed)
    assert all("test_capture.py:" in line for line in timed)
    times = [float(line.split()[0]) for line in timed]
    assert times == sorted(times, reverse=True)
    assert times[-1] == 0  # the inner line
    times.append(float(rest.split()[0]))
    assert float(report[0].split()[0]) == pytest.approx(sum(times), abs=0.3)


def test_report_of_functions_of_pandas():
    session = Capture()
    pd_ = session.pandas
    df = session.frame(pd.DataFrame({"t": ["01/01/2024", "01/02/2024"]}))
    pd_.to_datetime("2024-01-01")
    assert session.report() == "nothing was run"
    pd_.to_datetime(df["t"].str.strip())
    assert session.fallbacks == ["pandas.to_datetime"]


# --- random programs ---


def _as_float(text):
    return text.astype(float)


def _random_program(seed):
    """A program of random steps with results taken along the way."""

    def program(df, other):
        # the functions of pandas for these frames
        captured = hasattr(df, "_session")
        pd_ = df._session.pandas if captured else pd
        rng = np.random.default_rng(seed)
        results = []
        frames = [df]
        for _ in range(rng.integers(3, 9)):
            df = frames[rng.integers(len(frames))]
            numbers = [c for c in ("w", "v", "x", "w_x", "k") if c in df.columns]
            c = numbers[rng.integers(len(numbers))]
            bound = int(rng.integers(-30, 30))
            step = rng.integers(64)
            if step <= 2:
                df = df[df[c] > bound]
            elif step == 3:
                mask = df[c] <= bound
                df = df.assign(x=df[c] * 2 + bound)
                df = df[mask]
            elif step == 4:
                df = df.copy()
                df[c] = df[c] - df["k"]
            elif step == 5:
                by = [c, *(name for name in ("k", "t", "n") if name in df.columns)]
                by = list(dict.fromkeys(by))
                # one key alone may have ties, which only this keeps in order
                df = df.sort_values(by, ascending=bound > 0, kind="stable")
            elif step == 6:
                df = df.head(abs(bound))
            elif step == 7:
                df = df.drop_duplicates(subset=["k", c][: 1 + (c != "k")])
            elif step == 8 and "name" not in df.columns:
                df = df.merge(other, on="k", how=["inner", "left"][bound % 2])
            elif step == 9:
                df = df.groupby("k", as_index=False).agg({c: "max", "k": "first"})
                df = df if c == "w" else df.assign(w=df["k"] * 5)
            elif step == 10:
                df = df.reset_index(drop=True)
            elif step == 11:
                results.append(df[c].sum())
                results.append(len(df))
            elif step == 12:
                method = ["average", "min", "max", "dense"][bound % 4]
                by = df[c].groupby(df["k"].rename("by"))
                df = df.assign(x=by.rank(method, ascending=bound > 0))
            elif step == 13:
                df = df.assign(x=df.groupby("k")["w"].shift(bound % 3 - 1))
            elif step == 14:
                df = df.assign(x=df.groupby("k")["w"].cumsum())
            elif step == 16:
                spread = df.groupby("k")[c].agg(lambda s: (s.max() - s.min()) * 2)
                results.append(spread)
            elif step == 17:
                x = df.groupby("k")[c].transform(lambda s: s - s.mean())
                df = df.assign(x=x)
            elif step == 18:
                results.append(df.groupby(np.arange(len(df)) % 3)[c].max())
            elif step == 20:
                grouped = df.groupby([c, "k"][: 1 + bound % 2], dropna=False)
                results.append(grouped["w"].count())
                df = df.assign(x=grouped["w"].cumsum())
            elif step == 21:
                last = df.duplicated(["k", c], keep=["last", False][bound % 2])
                df = df[~last] if bound > 0 else df.assign(m=last)
            elif step == 22:
                known = df["k"].astype(pd.CategoricalDtype([5, 1, 0, 9, 2, 4, 3]))
                keys = ["q", "k"][: 1 + bound % 2]
                grouped = df.assign(q=known).groupby(keys, observed=False)["w"]
                results.append(grouped.agg(["sum", "count"]))
                results.append(grouped.max())
            elif step == 23:
                counts = df.groupby("k")[c if c != "k" else "w"].value_counts(
                    normalize=bound > 0, dropna=bound % 2 == 0
                )
                results.append(counts.sort_index())
            elif step == 24:
                df = df[abs(bound) // 4 :].reset_index(drop=True)
                df = df[: 40 + bound]
            elif step == 25:
                df = capture_concat([df, df[df[c] > bound].head(20)])
                df = df.reset_index(drop=True) if bound > 0 else df
            elif step == 26:
                part = df.drop(columns=[n for n in ("g", "name") if n in df.columns])
                df = capture_concat([part.tail(7), df], ignore_index=True)
            elif step == 27:
                results.append(df[["k", "w"]].sum())
                results.append(df[["k", "w"]].agg(["count", "max"]))
            elif step == 28:
                df = df.query(f"{c} > {bound} or not k == [1, 3]")
            elif step == 29:
                df = df.assign(x=df["w"].replace({1: 2, bound: 0, 2: 1}))
            elif step == 30:
                sums = df.groupby("k")["w"].sum()
                labels = pd.Index([4, 9, 0], dtype=sums.index.dtype)
                results.append(sums.reindex(labels, fill_value=-1))
                if len(sums):
                    results.append(sums.iloc[-1])
                    results.append(sums.loc[sums.index[0]])
            elif step == 31:
                df = df.iloc[:-3] if bound > 0 else df.iloc[-abs(bound) - 1 :]
            elif step == 32:
                df = df[["k", "w"]].mask(df[["k", "w"]] > bound, 5)
            elif step == 33:
                columns = [name for name in ("k", "w", c) if name in df.columns]
                df = df.loc[df[c] > bound, list(dict.fromkeys(columns))]
            elif step == 34:
                df = df.copy()
                taken = df.pop("w")
                df.insert(0, "w", taken + 1)
            elif step == 35:
                # the same labels, but rows of another plan
                results.append(df["k"] + df[df["k"] > -1]["w"])
            elif step == 36:
                df = df.assign(x=np.log1p(df[c].abs()))
            elif step == 37:
                df = df.groupby([c, "k"][: 1 + bound % 2]).head(abs(bound) % 4)
            elif step == 38 and "g" in df.columns and c != "k":
                func = ["sum", "mean", "count", "max"][bound % 4]
                results.append(df.pivot_table(c, "k", "g", func))
            elif step == 39:
                results.append(df.groupby("k").mean(numeric_only=True))
            elif step == 40 and "t" in df.columns:
                df = df.assign(gap=df.groupby("k")["t"].diff())
            elif step == 41:
                numbers = df[["k", "w"]]
                results.append((numbers - numbers.mean()) / numbers.std())
            elif step == 42:
                df = df.assign(x=df["w"].map(lambda value: value * 2))
            elif step == 43:
                df = df.copy()
                df["x"] = np.arange(len(df))
            elif step == 44 and df.index.is_unique:
                # takes its places by label
                df = df.assign(x=df["w"].tail(50))
            elif step in (45, 46, 47) and df.get("t", df["k"]).notna().any():
                if "t" not in df.columns or df["t"].dtype.kind != "M":
                    continue
                freq = ["D", "12h"][bound % 2]
                func = ["sum", "mean", "count", "max"][abs(bound) % 4]
                times = pd.Grouper(key="t", freq=freq)
                if step == 45:
                    results.append(df.groupby(["k", times])["w"].agg(func))
                    df = df.assign(x=df.groupby([times, "k"])["w"].transform("sum"))
                elif step == 46:
                    results.append(df.groupby(times)[["w"]].agg(func))
                    results.append(df[["t", "w"]].resample(freq, on="t").agg(func))
                elif isinstance(df["t"].dtype, np.dtype):  # eager raises for Arrow's
                    binned = df.set_index("t")[["k", "w"]].groupby("k").resample(freq)
                    results.append(binned["w"].agg(func))
            elif step in (48, 49, 50):
                window, least = 1 + abs(bound) % 5, [None, 1][bound % 2]
                func = ["sum", "mean", "min", "max", "std", "median"][abs(bound) % 6]
                grouped = df.groupby("k")["w"]
                if step == 48:
                    results.append(grouped.rolling(window, least).agg(func))
                    results.append(df["w"].rolling(window, least).agg(func))
                elif step == 49 and df.index.is_unique:
                    rolled = grouped.rolling(window, least).agg(func)
                    df = df.assign(x=rolled.droplevel(0))
                elif step == 50:
                    df = df.assign(
                        x=grouped.transform(
                            lambda s: s - getattr(s.rolling(window, least), func)()
                        )
                    )
            elif step == 52 and "g" in df.columns:
                label = df["g"].str.upper().str.strip()
                counts = label.value_counts()
                common = counts[counts > 3].index
                results.append(label.where(label.isin(common), "other").value_counts())
                df = df[label != "A"]
            elif step == 53 and len(df) > 1:
                results.append(df.corr(numeric_only=True))
            elif step == 54:
                text = df["k"].astype(str)
                text = text if bound % 2 else text + ".5"
                df = df.assign(x=[pd_.to_numeric, _as_float][bound % 3 > 0](text))
            elif step == 55 and "t" in df.columns:
                text = df["t"].dt.strftime(["%Y-%m-%d", "%d/%m/%Y"][bound % 2])
                form = [None, "%d/%m/%Y"][bound % 2]
                if text.dtype == "str" and text.notna().any():
                    df = df.assign(t2=pd_.to_datetime(text, format=form))
            elif step == 56 and "t" in df.columns:
                if isinstance(df["t"].dtype, np.dtype):
                    df = df.assign(month=df["t"].dt.to_period("M").astype(str))
                    df = df[df["month"] != "2024-02"]
            elif step == 57:
                # made by eager, but still beside the rows
                near = np.sqrt(df["w"].abs())
                df = df.assign(x=near.round(1))[near > 2]
            elif step == 58 and "g" in df.columns:
                sums = df.groupby(["k", "g"])["w"].sum()
                wide = sums.unstack() if bound % 2 else sums.unstack(fill_value=0)
                results.append(wide - wide.mean())
                wide = wide.rename(columns=lambda name: f"of {name}")
                results.append(wide[wide.isna().sum(axis=0).index].fillna(1))
                results.append(wide.reset_index().merge(df[["k", "w"]], on="k"))
            elif step == 59 and "t" in df.columns:
                since = df["t"] - pd.Timestamp("2024-01-15")
                if isinstance(since.dtype, np.dtype):
                    df = df.assign(x=since.dt.total_seconds() / 60)
                    df = df[since.dt.days != bound]
            elif step == 60:
                df = df.assign(x=df.groupby("k")["w"].cumsum())
                middle = [df["x"].mean(), df["x"].quantile(0.4)][bound % 2]
                results.append(df[df["x"] > middle]["w"].sum())
                df = df[df["x"] <= middle]
            elif step == 61 and isinstance(df[c].dtype, np.dtype):
                funcs = [
                    lambda x: x * 2 if x > bound else -x,
                    lambda x: 0 if pd.isna(x) else x / 4,
                    lambda x: "low" if x < bound else "high" if x > 0 else None,
                    lambda x: max(x, bound, 1) % 7,
                    lambda x: round(x / 3, 2) if x != bound else x,
                    lambda x: bound < x <= bound + 9,
                    lambda x: 10 // x if x else bound,
                ]
                made = df[c].map(funcs[abs(bound) % len(funcs)])
                if len(df):  # of no value it has the type of the column
                    results.append(made)
                    if made.dtype.kind in "if" and isinstance(made.dtype, np.dtype):
                        df = df.assign(x=made)
            elif step == 62 and len(df) and isinstance(df["w"].dtype, np.dtype):
                rows = df[numbers]
                funcs = [
                    lambda row: row[c] * 2 if row["k"] > 2 else row["w"],
                    lambda row: row["w"] - row["k"] / 2,
                    lambda row: min(row["w"], row["k"]) > bound,
                ]
                results.append(rows.apply(funcs[bound % len(funcs)], axis=1))
                results.append(rows.apply(lambda column: column.max() - column.min()))
            elif step == 63 and "g" in df.columns and df["g"].notna().any():
                text = df["g"].str.cat(df["g"], sep="-", na_rep="?")
                results.append(text.str.split("-", expand=True))
                results.append(text.str.extract(r"(\w)-(?P<last>\w)$"))
                results.append(df["g"].map(lambda x: x.upper() + "!", "ignore"))
                df = df.assign(g=text.str.split("-", expand=True)[bound % 2])
            elif step == 51:
                name = ["ffill", "bfill"][bound % 2]
                limit = [None, 1, 2][abs(bound) % 3]
                gaps = df.assign(x=df["w"].where(df["w"] > 0))
                df = df.assign(x=getattr(gaps.groupby("k")["x"], name)(limit=limit))
            elif step == 15 and "label" not in df.columns:
                table = other.rename(columns={"name": "label"}).set_index("k")
                # eager names the labels "k" where an inner join has no rows
                df = df.join(table, on="k", how="inner" if len(df) else "left")
            else:
                results.append(df.groupby("k")[c].agg("sum" if c != "k" else "count"))
            frames.append(df)
        return [*results, *frames[1:]]

    return program


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("seed", range(int(os.environ.get("CAPTURE_SEEDS", "25"))))
def test_random_programs(monkeypatch, kind, seed):
    if seed % 2:  # small frames too find the labels of top rows by counting
        monkeypatch.setattr("pandas.lazy.capture.rows._MIN_GROUPS_TO_RANK", 0)
    # results are compared after the whole program, so later steps may not
    # change what an earlier one gives
    df = _frame(kind)
    other = pd.DataFrame({"k": [0, 1, 2, 3, 3], "name": list("abcde")})
    if kind in ("masked", "arrow"):
        backend = "numpy_nullable" if kind == "masked" else "pyarrow"
        other = other.convert_dtypes(dtype_backend=backend)
    program = _random_program(seed)
    expected = program(df, other)
    got = capture(program)(df, other)
    loose = {"check_dtype": False, "check_freq": False}
    for a, b in zip(got, expected, strict=True):
        if isinstance(b, (pd.DataFrame, pd.Series)):
            # a type may depend on the values in eager: here, on having none
            labels = "equiv" if len(b) else False
            tm.assert_equal(a, b, **loose, check_index_type=labels)
        else:
            tm.assert_almost_equal(a, b)


# --- the top rows of a group-by, labelled without sorting the groups ---


def _groups_frame(rng, storage):
    n = 400
    df = pd.DataFrame(
        {
            "i": rng.integers(-9, 9, n) * 10**17,
            "s": rng.choice(["", "a", "B", "ab", "é", "z\x00", "日本", "~"], n),
            "t": pd.Timestamp("2020-01-01")
            + pd.to_timedelta(rng.integers(0, 9, n), "h"),
            "f": rng.integers(-3, 3, n) / 2,
            "v": rng.integers(0, 3, n),
            "w": np.where(rng.random(n) < 0.8, np.nan, rng.integers(0, 3, n)),
        }
    )
    df["z"] = df["t"].dt.tz_localize("Asia/Tokyo")
    df["c"] = df["s"].astype(pd.CategoricalDtype(sorted(set(df["s"]))[::-1]))
    if storage == "numpy":
        return df
    return df.convert_dtypes(dtype_backend=storage)


_TOPS = {
    "head": lambda g: g.sort_values("n", ascending=False, kind="stable").head(7),
    "ascending": lambda g: g.sort_values("n", kind="stable").head(12),
    "offset": lambda g: g.sort_values("n", kind="stable").iloc[5:9],
    "past the end": lambda g: g.sort_values("n", kind="stable").iloc[100000:100009],
    "none": lambda g: g.sort_values("n", kind="stable").head(0),
    "two columns": lambda g: g.sort_values(
        ["n", "m"], ascending=[False, True], kind="stable"
    ).head(9),
    "missing values": lambda g: g.sort_values("d", kind="stable").head(60),
    "nlargest": lambda g: g.nlargest(6, "n"),
    "columns after": lambda g: (
        g.sort_values("n", kind="stable").head(9).assign(x=lambda d: d["n"] * 2)
    ),
    "columns before": lambda g: (
        g.assign(x=g["n"] > 4).sort_values(["x", "m"], kind="stable").head(9)[["x"]]
    ),
    "running total before": lambda g: (
        g.assign(x=g["n"].cumsum()).sort_values("m", kind="stable").head(9)
    ),
    "running total between": lambda g: (
        g.sort_values("m", kind="stable").assign(x=lambda d: d["n"].cumsum()).head(9)
    ),
    "filter before": lambda g: g[g["n"] > 2].sort_values("m", kind="stable").head(9),
    "labels to a column": lambda g: (
        g.sort_values("n", kind="stable").head(9).reset_index()
    ),
    "used twice": lambda g: _top_used_twice(g),
}


def _top_used_twice(g):
    top = g.sort_values("n", ascending=False, kind="stable").head(9)
    return pd.DataFrame({"sum": [top["n"].sum(), len(top), len(top[top["m"] > 1])]})


@pytest.mark.parametrize("keys", ["i", "s", "t", "z", "f", "c", "is", "sti", "fsi"])
@pytest.mark.parametrize("storage", ["numpy", "numpy_nullable", "pyarrow"])
@pytest.mark.parametrize("top", _TOPS)
@pytest.mark.parametrize("few", [0, 10_000])
def test_top_of_groups(monkeypatch, keys, storage, top, few):
    from pandas.lazy.capture import rows

    monkeypatch.setattr(rows, "_MIN_GROUPS_TO_RANK", 0)
    monkeypatch.setattr(rows, "_FEW_ROWS", few)
    placed = []
    original = rows._Resorted.top

    def spy(self, *args):
        out = original(self, *args)
        placed.append(out is not None)
        return out

    monkeypatch.setattr(rows._Resorted, "top", spy)
    df = _groups_frame(np.random.default_rng(len(keys)), storage)

    def program(df, _, as_index=False):
        groups = df.groupby(list(keys), as_index=as_index).agg(
            n=("v", "sum"), m=("v", "max"), d=("w", "max")
        )
        return _TOPS[top](groups)

    got, session = _run(program, df, None)
    tm.assert_frame_equal(got, program(df, None), check_dtype=False)
    if top in ("head", "offset", "nlargest", "two columns", "columns after"):
        # floats, categories and pandas' own time zone type have to come after
        # keys that tell the groups apart, or else the sort is kept
        kept_sorted = "fc" if storage == "pyarrow" else "fcz"
        assert placed == [not set(keys) & set(kept_sorted)]
    if top.startswith("running total"):
        assert True not in placed

    # keys as labels: no numbers to find, one sort all the same
    got, session = _run(lambda *args: program(*args, as_index=True), df, None)
    tm.assert_frame_equal(got, program(df, None, as_index=True), check_dtype=False)


# --- values computed over the same rows more than once ---


def _count_queries(monkeypatch):
    from pandas.lazy.capture import rows

    queries = []
    original = rows._collect

    def spy(query, *args):
        queries.append(query)
        return original(query, *args)

    monkeypatch.setattr(rows, "_collect", spy)
    return queries


@pytest.mark.parametrize("dtype", ["int64", "int8", "uint64", "float64", "Int64"])
@pytest.mark.parametrize("extreme", [False, True])
def test_shifted_sums(monkeypatch, dtype, extreme):
    values = [100, 120, 3, 27]
    if extreme and dtype in ("int64", "Int64"):
        values = [2**63 - 1, 2**62, -5, 2**63 - 9]
    x = pd.Series(values, dtype=dtype)
    if dtype == "Int64":
        x[2] = pd.NA
    df = pd.DataFrame({"x": x, "k": [1, 0, 1, 1]})
    queries = _count_queries(monkeypatch)
    cap = Capture()
    frame = cap.frame(df)
    shifts = [0, 1, 7, 120, -3] if dtype != "uint64" else [0, 1, 7]

    def program(d):
        kept = d[d["k"] == 1]["x"]
        with np.errstate(all="ignore"):
            return [
                *((kept + i).sum() for i in shifts),
                *((3 + kept).sum(), (kept - 2).sum(), kept.sum()),
                *((kept + 1.5).sum(), (kept + 1).mean(), (kept + 1).sum()),
            ]

    got = program(frame)
    expected = program(df)
    assert [type(v) for v in got] == [type(v) for v in expected]
    assert got == expected
    assert not cap.fallbacks
    if dtype == "int64":
        assert len(queries) <= 4  # both parts, with + 1.5, mean, rows kept


def test_values_are_kept_by_what_they_compute(monkeypatch):
    df = pd.DataFrame({"x": [1.0, -0.0, np.nan], "b": [True, False, True]})
    queries = _count_queries(monkeypatch)
    frame = Capture().frame(df)
    for _ in range(3):
        assert frame["x"].sum() == 1.0
        assert frame["x"].count() == 2
        assert frame["x"].max() == 1.0
    assert len(queries) == 3
    # equal in Python, different here
    assert (frame["x"] + 1).sum() == 3.0
    assert (frame["x"] * 0.0).min() == 0.0
    assert np.isinf((1 / (frame["b"] * 0.0)).max())
    assert np.isinf((1 / (frame["b"] * -0.0)).min())
    assert (1 / (frame["b"] * -0.0)).min() < 0
    # the column of that name holds something else now
    frame["x"] = frame["x"] * 2
    assert frame["x"].sum() == 2.0
    assert frame[frame["b"]]["x"].sum() == 2.0
    assert frame[~frame["b"]]["x"].sum() == 0.0


def test_values_of_a_changed_source():
    df = pd.DataFrame({"x": [1, 2]})
    frame = Capture().frame(df)
    assert frame["x"].sum() == 3
    df.loc[0, "x"] = 10
    assert frame["x"].sum() == 3
    frame.loc[frame["x"] == 1, "x"] = 5
    assert frame["x"].sum() == 7


def test_membership_values_are_not_confused():
    df = pd.DataFrame({"x": np.arange(3000)})
    frame = Capture().frame(df)
    one, two = list(range(2000)), [*range(1000), -1, *range(1001, 2000)]
    assert frame["x"].isin(one).sum() == 2000
    assert frame["x"].isin(two).sum() == 1999


@pytest.mark.parametrize("unique", [True, False])
@pytest.mark.parametrize("by", ["f", "v"])
def test_top_of_groups_told_apart_by_the_first_key(monkeypatch, unique, by):
    from pandas.lazy.capture import rows

    monkeypatch.setattr(rows, "_MIN_GROUPS_TO_RANK", 0)
    rng = np.random.default_rng(0)
    n = 500
    df = pd.DataFrame(
        {
            "a": rng.permutation(n) if unique else rng.integers(0, 9, n),
            "b": rng.permutation(n) / 7,
            "c": pd.Categorical(rng.choice(list("xyz"), n)),
            "v": rng.integers(0, 4, n),
            "f": np.where(rng.random(n) < 0.99, np.nan, rng.random(n)),
        }
    )
    placed = []
    original = rows._Resorted.top
    monkeypatch.setattr(
        rows._Resorted,
        "top",
        lambda *args: placed.append(original(*args)) or placed[-1],
    )

    def program(df, _, n):
        out = df.groupby(["a", "b", "c"], as_index=False, observed=True)
        return out.agg(t=(by, "max")).sort_values("t", kind="stable").head(n)

    for n in (1, 3, 4, 5, 6, 7, 20, 60):
        got, session = _run(functools.partial(program, n=n), df, None)
        tm.assert_frame_equal(got, program(df, None, n), check_dtype=False)
        assert not session.fallbacks
        assert (placed.pop() is not None) == unique


def test_groups_too_few_to_rank_are_computed_once(monkeypatch):
    df = pd.DataFrame({"a": [3, 1, 3, 2], "v": [1, 2, 3, 4]})
    queries = _count_queries(monkeypatch)

    def program(d):
        sizes = d.groupby("a").size().reset_index(name="n")
        return sizes.sort_values("n", ascending=False, kind="stable").head(2)

    got = program(Capture().frame(df)).to_pandas()
    tm.assert_frame_equal(got, program(df))
    grouped = [q for q in queries if "Aggregate" in q.explain()]
    assert len(grouped) == 1


@pytest.mark.parametrize("inclusive", ["both", "neither", "left", "right"])
@pytest.mark.parametrize("dtype", ["int64", "float64", "Int64", "int64[pyarrow]"])
def test_between(inclusive, dtype):
    x = pd.Series([1, 2, 3, 4, 5], dtype=dtype)
    if dtype != "int64":
        x[3] = pd.NA if dtype != "float64" else np.nan
    df = pd.DataFrame({"x": x})
    cap = Capture()
    got = cap.frame(df)["x"].between(2, 4, inclusive=inclusive)
    expected = df["x"].between(2, 4, inclusive=inclusive)
    assert not cap.fallbacks
    tm.assert_series_equal(got.to_pandas(), expected)
    with pytest.raises(ValueError, match="Inclusive has to be"):
        cap.frame(df)["x"].between(2, 4, inclusive="no")


def test_merges_select_plain_columns():
    # the optimizer lifts these above the next join, but not aliases
    from pandas.lazy.ir import FieldRef
    from pandas.lazy.plan import Project

    cap = Capture()
    a = cap.frame(pd.DataFrame({"k": [1, 2], "s": [1, 2]}))
    b = cap.frame(pd.DataFrame({"k": [1, 2], "o": [1, 2]}))
    c = cap.frame(pd.DataFrame({"o": [1, 2], "p": [1.0, 2.0]}))
    out = a.merge(b, on="k")[["o", "s"]].merge(c, on="o")
    selection = out._rows.plain._plan.left
    assert isinstance(selection, Project)
    assert all(isinstance(expr._ir, FieldRef) for expr in selection.exprs)
    expected = pd.DataFrame({"o": [1, 2], "s": [1, 2], "p": [1.0, 2.0]})
    tm.assert_frame_equal(out.to_pandas(), expected)


@pytest.mark.parametrize("inverted", [False, True])
@pytest.mark.parametrize("missing", [False, True])
def test_isin_a_column_of_the_same_name(inverted, missing):
    a = pd.DataFrame({"k": [1.0, 2.0, 3.0, 2.0], "v": [1, 2, 3, 4]})
    b = pd.DataFrame({"k": [2.0, np.nan if missing else 5.0, 2.0], "v": [9, 8, 7]})

    def program(a, b):
        test = a["k"].isin(b["k"])
        kept = a[~test if inverted else test]
        own = a[a["v"].isin(a[a["k"] == 2.0]["v"])]
        flagged = a.assign(flag=test, v=a["v"] + 1)
        return kept, own, flagged

    cap = Capture()
    got = program(cap.frame(a), cap.frame(b))
    for left, right in zip(got, program(a, b), strict=True):
        tm.assert_frame_equal(left.to_pandas(), right)
    # missing floats match each other in eager and in no join
    assert bool(cap.fallbacks) == missing


# --- windows, ranks, counts and joins with missing values ---


def _windows_of(kind, seed):
    rng = np.random.default_rng(seed)
    n = 80
    df = pd.DataFrame(
        {
            "k": rng.choice([1.0, 2.0, 3.0, np.nan], n),
            "g": rng.choice(["x", "y", None], n),
            "v": rng.choice([-np.inf, -1.5, -0.0, 0.0, 2.0, np.inf, np.nan], n),
        }
    ).astype({"g": "str"})
    if kind != "numpy":
        df = df.astype({"k": "Int64", "v": "Float64", "g": "string"})
    if kind == "arrow":
        df = df.convert_dtypes(dtype_backend="pyarrow").astype(
            {"k": "int64[pyarrow]", "g": "string[pyarrow]"}
        )
        df["v"] = df["v"].astype("double[pyarrow]")
    return df


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("by", ["k", "g", ["k", "g"]])
@pytest.mark.parametrize("kind", ["numpy", "masked", "arrow"])
def test_windows_with_missing_values(kind, by, seed):
    df = _windows_of(kind, seed)
    session, cap = _captured(df)
    grouped, captured = df.groupby(by)["v"], cap.groupby(by)["v"]
    for method in ("average", "min", "max", "dense"):
        for ascending in (True, False):
            for pct in (True, False):
                options = {"method": method, "ascending": ascending, "pct": pct}
                got = captured.rank(**options).to_pandas()
                tm.assert_series_equal(got, grouped.rank(**options))
                got = cap["v"].rank(**options).to_pandas()
                tm.assert_series_equal(got, df["v"].rank(**options))
    for func in ("cumsum", "cummin", "cummax", "shift", "cumcount"):
        got = getattr(captured, func)().to_pandas()
        tm.assert_series_equal(got, getattr(grouped, func)())
    assert session.fallbacks == []


def test_group_value_counts_keep_equal_counts_in_order():
    df = pd.DataFrame({"k": [2, 1, 1, 1, 1, 2, 2], "g": list("azbzbyy")})
    session, cap = _captured(df)
    got = cap.groupby("k")["g"].value_counts().to_pandas()
    expected = pd.MultiIndex.from_tuples(
        [(1, "z"), (1, "b"), (2, "y"), (2, "a")], names=["k", "g"]
    )
    tm.assert_series_equal(got, pd.Series([2, 2, 2, 1], expected, name="count"))
    assert session.fallbacks == []


@pytest.mark.parametrize("how", ["left", "inner"])
@pytest.mark.parametrize("kind", ["numpy", "masked", "arrow"])
def test_join_with_missing_keys(kind, how):
    df = _windows_of(kind, 0)
    other = _windows_of(kind, 1).head(6).rename(columns={"k": "id", "v": "u"})
    other = other[["id", "u"]].set_index("id")
    session, cap = _captured(df)
    got = cap.join(session.frame(other), on="k", how=how).to_pandas()
    tm.assert_frame_equal(got, df.join(other, on="k", how=how))
    assert session.fallbacks == []


@pytest.mark.parametrize("q", [0, 0.25, 0.5, 1])
def test_quantile(frames, q):
    df, _ = frames
    session, cap = _captured(df)
    tm.assert_almost_equal(cap["v"].quantile(q), df["v"].quantile(q))
    tm.assert_almost_equal(cap["w"].quantile(q), df["w"].quantile(q))
    assert session.fallbacks == []


# --- functions of a group: what must still run as written ---


def _swallows(s):
    try:
        return len(s) + 0.0
    except Exception:
        return -1.0


def _branches(s):
    return s.sum() if s.mean() > 0 else s.min()


def _asks_type(s):
    return s.sum() if isinstance(s.sum(), (int, float, np.number)) else s.min()


def _asks_missing(s):
    return 0 if pd.isna(s.max()) else s.max()


@pytest.mark.parametrize(
    "func",
    [
        _swallows,
        _branches,
        _asks_type,
        _asks_missing,
        lambda s: s.iloc[0],
        lambda s: s.values.sum(),
        lambda s: s[s > 0].sum(),
        lambda s: sum(s),
        lambda s: max(s.max(), 3),
        lambda s: round(s.mean(), 1),
        lambda s: s.sum(skipna=False),
        lambda s: s.std(ddof=0),
        lambda s: np.std(s),
        lambda s: float(s.sum()),
        lambda s: 7,
    ],
)
def test_functions_that_run_in_eager(func):
    df = _frame("plain")
    session, cap = _captured(df)
    got = cap.groupby("k")["w"].agg(func).to_pandas()
    tm.assert_series_equal(got, df.groupby("k")["w"].agg(func))
    assert session.fallbacks != []


def test_a_group_passes_for_a_series_or_a_frame():
    df = _frame("plain")
    session, cap = _captured(df)

    def column(s):
        return s.sum() if isinstance(s, pd.Series) else None

    def rows(g):
        return g["w"].sum() if isinstance(g, pd.DataFrame) else None

    expected = df.groupby("k")["w"].sum()
    tm.assert_series_equal(cap.groupby("k")["w"].agg(column).to_pandas(), expected)
    got = cap.groupby("k").apply(rows).to_pandas()
    tm.assert_series_equal(got, expected.rename(None))
    assert session.fallbacks == []


def test_transform_of_a_frame_may_ask_what_it_got():
    df = _frame("plain")[["k", "v", "w"]]

    def func(x):
        return x - (x.min() if isinstance(x, pd.DataFrame) else 0)

    session, cap = _captured(df)
    got = cap.groupby("k").transform(func).to_pandas()
    tm.assert_frame_equal(got, df.groupby("k").transform(func))
    assert session.fallbacks != []


def test_a_key_that_is_a_column_is_left_out():
    df = _frame("plain")[["k", "v", "w"]]
    for by in (lambda d: d["k"], lambda d: [d["k"], np.arange(60) % 2]):
        session, cap = _captured(df)
        got = cap.groupby(by(cap)).sum().to_pandas()
        tm.assert_frame_equal(got, df.groupby(by(df)).sum())
        got = session.frame(df).groupby(by(df)).sum().to_pandas()
        tm.assert_frame_equal(got, df.groupby(by(df)).sum())
        assert session.fallbacks == []


def test_grouping_by_columns_runs_nothing(monkeypatch):
    _, cap = _captured(_frame("plain"))
    part = cap[cap["w"] > 0]
    queries = _count_queries(monkeypatch)
    grouped = part.groupby(["k", "g"])["w"].sum()
    assert len(queries) == 0
    grouped.to_pandas()
    assert len(queries) == 1


def test_a_traced_function_is_called_once():
    calls = []

    def func(s):
        calls.append(1)
        return s.max() - s.min()

    df = _frame("plain")
    session, cap = _captured(df)
    cap.groupby("k")["w"].agg(func).to_pandas()
    assert calls == [1]
    assert session.fallbacks == []


def test_a_column_assigned_after_grouping_by_an_array():
    df = pd.DataFrame({"v": [1, 2, 3]})
    by = np.array(["a", "b", "a"])

    def program(df):
        grouped = df.groupby(by)
        df["v"] = df["v"] * 10
        df["u"] = 1
        return grouped["v"].sum(), grouped["u"].sum()

    for a, b in zip(capture(program)(df), program(df.copy()), strict=True):
        tm.assert_series_equal(a, b)


def test_group_by_a_series_with_other_labels():
    df = pd.DataFrame({"v": [1, 2, 3]})
    by = pd.Series(["a", "b", "b"], index=[2, 1, 0], name="by")
    got = capture(lambda df: df.groupby(by)["v"].sum())(df)
    tm.assert_series_equal(got, df.groupby(by)["v"].sum())


@pytest.mark.parametrize("missing", [np.nan, None])
def test_keys_from_outside_with_missing_values(missing):
    df = pd.DataFrame({"v": [1.0, 2.0, 3.0, 4.0]})
    by = pd.Series(["b", missing, "a", "b"], name="by")
    session, cap = _captured(df)
    tm.assert_series_equal(
        cap.groupby(by)["v"].sum().to_pandas(), df.groupby(by)["v"].sum()
    )
    func = lambda s: s.fillna(0) * 2
    tm.assert_series_equal(
        cap.groupby(by)["v"].transform(func).to_pandas(),
        df.groupby(by)["v"].transform(func),
    )
    assert session.fallbacks == []


# --- totals that follow each other, computed together ---


def _totals_in_one_statement(df):
    return [df["w"].sum(), df["v"].mean(), df["w"].max(), len(df)]


def _totals_in_lines(df):
    a = df["w"].sum()
    b = (df["v"] * 2 - 1).max()
    share = (df["w"] > 0).mean()
    return a, b, share, len(df), df.k.nunique()


def _length_first(df):
    n = len(df)
    return n, df["w"].min(), 100 * df["w"].sum()


def _totals_of_columns(df):
    w, v = df["w"], df["v"]
    factor = 3
    result = {"w": w.sum(), "v": (factor * v).sum()}
    result["max"] = v.max()
    return list(result.values())


@pytest.mark.parametrize(
    "func",
    [_totals_in_one_statement, _totals_in_lines, _length_first, _totals_of_columns],
)
@pytest.mark.parametrize("filtered", [True, False])
def test_totals_run_as_one_query(monkeypatch, frames, func, filtered):
    df, _ = frames
    expected = func(df[df["w"] > -20] if filtered else df)
    session, cap = _captured(df)
    part = cap[cap["w"] > -20] if filtered else cap
    queries = _count_queries(monkeypatch)
    got = func(part)
    assert len(queries) == 1
    assert session.fallbacks == []
    for a, b in zip(got, expected, strict=True):
        assert not type(a).__module__.startswith("pandas.lazy.capture")
        if pd.isna(b):
            assert pd.isna(a)
        else:
            tm.assert_almost_equal(a, b)


def _name_assigned_in_between(df):
    a = df["w"].sum()
    df = df[df["w"] > 0]
    return a, df["w"].max()


def _branch_in_between(df):
    a = df["w"].sum()
    if a != a + 1:
        return a, 0
    return a, df["v"].max()


def _total_that_fails(df):
    a = df["w"].sum()
    try:
        df["g"].mean()
    except TypeError:
        return a, 1
    return a, 2


def _own_len(df):
    len = lambda x: 7
    return df["w"].sum(), len(df)


@pytest.mark.parametrize(
    "func",
    [_name_assigned_in_between, _branch_in_between, _total_that_fails, _own_len],
)
def test_code_that_looks_like_more_totals(func):
    df = _frame("plain")
    assert func(_captured(df)[1]) == func(df)


def test_totals_without_source():
    code = "def func(df):\n    return df['w'].sum(), df['v'].max()"
    names = {}
    exec(code, names)  # noqa: S102
    df = _frame("plain")
    assert names["func"](_captured(df)[1]) == names["func"](df)


def test_looking_ahead_records_no_fallback():
    # a total that is never asked for must leave no trace, unsupported or not
    session, cap = _captured(_frame("plain"))
    with pytest.raises(ZeroDivisionError):
        a = cap["w"].sum()
        a = a / a - 1 / 0
        cap["g"].mean()
    assert session.fallbacks == []


@pytest.mark.parametrize("storage", ["datetime64[us, UTC]", "timestamp[us, UTC]"])
def test_places_among_times_with_a_zone(storage):
    from pandas.lazy.capture.rows import _integers

    if storage.startswith("timestamp"):
        pa = pytest.importorskip("pyarrow")
        dtype = pd.ArrowDtype(pa.timestamp("us", "UTC"))
    else:
        dtype = storage
    times = pd.Series(pd.to_datetime(["1970-01-01", "1970-01-02"], utc=True))
    out = _integers(times.astype(dtype))
    tm.assert_numpy_array_equal(out, np.array([0, 86_400_000_000]))


class TestObjectsLikePandas:
    """What captured code may do with a frame besides calling its methods."""

    @pytest.fixture
    def df(self):
        return pd.DataFrame(
            {"a": [3, -1, 2, 2], "b": [1.5, np.nan, -2.0, 0.0], "c": [7, 8, 9, 7]},
            index=["w", "x", "y", "z"],
        )

    @staticmethod
    def check(program, df):
        """Both run the same program: ``program(pd, df)``."""
        session = Capture()
        got = unwrap(program(session.pandas, session.frame(df)))
        expected = program(pd, df.copy())
        if isinstance(expected, pd.DataFrame):
            tm.assert_frame_equal(got, expected)
        elif isinstance(expected, pd.Series):
            tm.assert_series_equal(got, expected)
        elif isinstance(expected, pd.Index):
            tm.assert_index_equal(got, expected)
        else:
            tm.assert_almost_equal(got, expected)
        return session

    @pytest.mark.parametrize(
        "program",
        [
            lambda pd, df: -df,
            lambda pd, df: ~(df > 0),
            lambda pd, df: abs(df),
            lambda pd, df: +df,
            lambda pd, df: (df > 0) ^ (df > 1),
            lambda pd, df: (df["a"] > 0) ^ (df["c"] > 7),
            lambda pd, df: divmod(df["c"], 3)[1],
            lambda pd, df: abs(df["a"]),
            lambda pd, df: round(df["b"]),
            lambda pd, df: len(df.groupby("c")),
            lambda pd, df: df.loc(axis=0)["x":"y"],
            lambda pd, df: df["a"].x,
            lambda pd, df: copy.copy(df),
            lambda pd, df: pa.array(df["a"]).to_pylist(),
            lambda pd, df: pa.table(df).to_pandas(),
            lambda pd, df: [w.sum() for w in df["a"].rolling(2)],
            lambda pd, df: df["a"].astype(str).str.cat(df["c"].astype(str)[::-1]),
        ],
    )
    def test_operators_and_protocols(self, df, program):
        self.check(program, df)

    def test_methods_that_change_the_frame(self, df):
        def program(pd, df):
            del df["b"]
            taken = df.pop("c")
            df.insert(0, "first", taken * 2)
            df.insert(1, "one", 1)
            df.insert(1, "other", pd.Series([1.0], index=["y"]))
            df.update(pd.DataFrame({"one": [5]}, index=["w"]))
            return df

        self.check(program, df)

    def test_a_popped_column_does_not_run_the_plan(self, df):
        session = Capture()
        frame = session.frame(df)[["a", "c"]]
        del frame["a"]
        frame.insert(0, "d", frame["c"] + 1)
        assert session.events == {}
        assert list(frame.columns) == ["d", "c"]

    @pytest.mark.parametrize("op", ["iadd", "imul", "isub", "itruediv"])
    def test_in_place_operators_are_seen_under_other_names(self, df, op):
        def program(pd, df):
            column = df["c"]
            assert getattr(operator, op)(column, 2) is column
            return column

        self.check(program, df)

    def test_a_series_changed_by_label(self, df):
        def program(pd, df):
            s = df["a"]
            s.x = 10
            return s

        self.check(program, df)

    @pytest.mark.parametrize("planned", [True, False])
    def test_naming_the_labels(self, df, planned):
        def program(pd, df):
            if planned:
                df = df[df["a"] > 0]
            df.index.name = "key"
            df.columns.name = None
            out = df.reset_index()
            s = df["a"]
            s.index.name = "other"
            return pd.concat([out, s.reset_index()], axis=1)

        self.check(program, df)

    def test_flags_and_attrs_are_kept(self, df):
        session = Capture()
        frame = session.frame(df)
        frame.flags.allows_duplicate_labels = False
        frame.attrs["unit"] = "m"
        out = unwrap(frame)
        assert out.flags.allows_duplicate_labels is False
        assert out.attrs == {"unit": "m"}
        assert df.attrs == {}
        with pytest.raises(pd.errors.DuplicateLabelError, match="duplicates"):
            frame.loc[["w", "w"]]

    @pytest.mark.parametrize(
        "program",
        [
            lambda pd, df: pd.DataFrame.from_dict({"a": [1, 2]}),
            lambda pd, df: pd.DataFrame.from_records([(1, "a")], columns=["n", "t"]),
            lambda pd, df: pd.MultiIndex.from_frame(df[["a", "c"]]),
            lambda pd, df: pd.Index(df["a"]),
            lambda pd, df: pd.Series.sum(df["a"]),
            lambda pd, df: df[["a", "c"]].apply(pd.Series.nunique),
            lambda pd, df: isinstance(df, pd.DataFrame) and isinstance(df.a, pd.Series),
            lambda pd, df: isinstance(df, pd.Series),
            lambda pd, df: pd.api.types.is_numeric_dtype(df["a"]),
            lambda pd, df: df.apply(
                lambda row: pd.Series({"s": row.a + row.c}), axis=1
            ),
            lambda pd, df: df.groupby("c").apply(
                lambda g: g[g.a > pd.Series(0, g.index)]
            ),
        ],
    )
    def test_the_classes_and_what_functions_return(self, df, program):
        self.check(program, df)

    def test_a_partial_keeps_its_name(self, df):
        def program(pd, df):
            low = functools.partial(pd.Series.quantile, q=0.25)
            low.__name__ = "25%"
            return df[["a", "c"]].agg(["min", low])

        self.check(program, df)

    def test_a_series_of_its_own_is_planned(self):
        def program(pd, df):
            s = pd.Series([3.0, np.nan, 1.0, 5.0], index=list("dbca"), name="v")
            s = s[s > 1].sort_values().fillna(0) * 2
            return s.to_frame().reset_index()

        session = self.check(program, pd.DataFrame({"x": [1]}))
        assert session.fallbacks == []

    @pytest.mark.parametrize("n", [2, 10])
    def test_a_slice_without_a_plan(self, n):
        # periods are not a type of the engine
        df = pd.DataFrame({"p": pd.period_range("2020", periods=4, freq="M")})
        self.check(lambda pd, df: df["p"].iloc[1:n], df)
        self.check(lambda pd, df: df.iloc[1:n], df)

    @pytest.mark.parametrize(
        "program",
        [
            lambda pd, df: df.clip(5, 1),
            lambda pd, df: df["a"].clip(2, 0),
            lambda pd, df: df[["b"]].replace(np.nan, None),
            lambda pd, df: pd.Series(list("ab")).replace({"b": None}),
            lambda pd, df: df["b"].replace(1.5, pd.NA),
            lambda pd, df: df["b"].replace({np.nan: 1.0, 1.5: np.nan}),
            lambda pd, df: df.reindex(pd.Series(["w", "z"], name="n")),
            lambda pd, df: df.reindex(columns=pd.Index(["a", "b"], name="n")),
            lambda pd, df: df.reindex(columns=[]),
            lambda pd, df: df.loc[["x", "w"], "a"],
            lambda pd, df: df[df["a"] > 0].loc["w"],
            lambda pd, df: df[df["a"] > 0].at["w", "c"],
            lambda pd, df: df[df["a"] > 0]["a"][["y", "w"]],
            lambda pd, df: df.set_index("c")[["a"]].loc[7],
            lambda pd, df: pd.concat([df, df[["c", "a"]]], join="inner"),
            lambda pd, df: pd.concat(part for part in (df, df)),
            lambda pd, df: pd.concat([df["a"], df["c"]], keys=["p", "q"], names=["n"]),
            lambda pd, df: pd.concat([df[df.a > 0]["a"], df[df.a > 0]["b"]], axis=1),
        ],
    )
    def test_picked_rows_and_joined_frames(self, df, program):
        self.check(program, df)

    def test_a_missing_label_raises(self, df):
        frame = Capture().frame(df)
        for planned in (frame, frame[frame["a"] > 0]):
            for key in ("x2", ["w", "x2"]):
                with pytest.raises(KeyError, match="x2"):
                    planned.loc[key]
            with pytest.raises(IndexError, match="out-of-bounds"):
                planned.iloc[9]
            with pytest.raises(IndexError, match="out-of-bounds"):
                planned["a"].iloc[-9]

    def test_one_row_does_not_run_the_whole_plan(self, df):
        session = Capture()
        frame = session.frame(df)
        sums = frame.groupby("c")["a"].sum()
        assert sums.loc[7] == 5
        assert sums._eager is None
        assert sums.loc[8] == -1  # the second is read from the whole result
        assert sums._eager is not None
        assert session.fallbacks == []

    def test_what_is_direct_and_what_stops_a_plan(self, df):
        session = Capture()
        frame = session.frame(df)
        frame.loc["w", "a"] = 5
        assert {kind for kind, *_ in session.events} == {"direct"}
        kept = frame[frame["a"] > 0]
        kept.loc["w", "a"] = 6
        assert session.fallbacks == ["DataFrame.loc[] ="]


@pytest.mark.parametrize("func", ["sum", "count", "max"])
def test_window_of_integers_for_rows_without_a_group(func):
    # planned as integers, which was taken for "no missing values" by duplicated
    df = _frame("missing")
    days = pd.Grouper(key="t", freq="D")

    def program(df):
        df = df.assign(x=df.groupby([days, "k"])["w"].transform(func))
        return df[~df.duplicated(["k", "x"], keep="last")]

    result = program(Capture().frame(df)).to_pandas()
    tm.assert_frame_equal(result, program(df))
