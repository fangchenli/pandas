"""Code written for eager pandas gives eager's answer when it is captured.

Every program runs twice, on DataFrames and on captured frames. ``PLANNED``
programs must also run without a single eager fallback, so a change that
quietly stops planning a call fails here.
"""

import collections
import warnings

import numpy as np
import pytest

from pandas.errors import Pandas4Warning

import pandas as pd
import pandas._testing as tm
from pandas.lazy.capture import (
    Session,
)
from pandas.lazy.capture.base import unwrap
from pandas.lazy.capture.running import slot_of
from pandas.lazy.frame import LazyDataFrame
from pandas.tests.lazy.capture_cases import (
    KINDS,
    assert_same,
    capture_concat,
    captured_frame,
    example,
    example_frames,
    left_the_plan,
    run_captured,
)

# eager's query says that numexpr, where it is installed, cannot read a type
pytestmark = pytest.mark.filterwarnings("ignore:Engine has switched:RuntimeWarning")


@pytest.fixture(params=KINDS)
def frames(request):
    return example_frames(request.param)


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


def _inplace(df):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", Pandas4Warning)
        df.sort_values(["w", "t"], inplace=True)
        df.reset_index(drop=True, inplace=True)
    return df[df["w"] > 0]


PLANNED = {
    "inplace": lambda df, other: _inplace(df),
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
    "group ranks": lambda df, other: [
        df.groupby("k")["v"].rank(method, ascending=ascending)
        for method in ("average", "min", "max", "dense")
        for ascending in (True, False)
    ],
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
    "ufunc": lambda df, other: np.sqrt(df["w"].abs(), dtype="float64"),
    "group lambda": lambda df, other: df.groupby("k")["w"].agg(lambda s: sum(s)),
    "apply rows": lambda df, other: df.groupby("k").apply(lambda g: g.head(2)),
    "transpose": lambda df, other: df[["k", "w"]].T,
}


def _loc_assignment(df):
    df.loc[df["w"] > 0, "w"] = 0
    return df[df["w"] == 0]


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
    before = df.copy(), other.copy()
    got, session = run_captured(PLANNED[name], df, other)
    tm.assert_frame_equal(df, before[0])
    tm.assert_frame_equal(other, before[1])
    assert_same(got, _as_lazy(expected, name, request.node.callspec.params["frames"]))
    assert left_the_plan(session) == may_fall_back, session.report()


@pytest.mark.parametrize("name", MIXED)
def test_mixed(frames, name):
    df, other = frames
    try:
        expected = MIXED[name](df.copy(), other.copy())
    except Exception as err:
        with pytest.raises(type(err)):
            run_captured(MIXED[name], df, other)
        return
    before = df.copy(), other.copy()
    got, session = run_captured(MIXED[name], df, other)
    tm.assert_frame_equal(df, before[0])
    tm.assert_frame_equal(other, before[1])
    assert_same(got, expected)
    assert left_the_plan(session) or df.empty


# --- results, errors and reuse ---


@pytest.mark.parametrize(
    "func", ["sum", "mean", "min", "max", "count", "std", "var", "median", "nunique"]
)
def test_reductions(frames, func):
    df, _ = frames
    session, cap = captured_frame(df)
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

    got, session = run_captured(program, df, other)
    *expected, count = program(df, other)
    for x, y in zip(got[:-1], expected, strict=True):
        assert_same(x, y)
    assert got[-1] == count
    # missing values match each other in eager, except in masked columns
    assert bool(session.fallbacks) == (None in values and dtype != "Float64")


def test_isin_with_an_array():
    df = example("plain")

    def program(df, _):
        return df[df["k"].isin(df.loc[df["w"] > 40, "k"].unique())]

    got, session = run_captured(program, df, None)
    tm.assert_frame_equal(got, program(df, None))
    assert session.fallbacks == []


def test_a_membership_test_leaves_the_plan_of_its_frame_alone():
    session, cap = captured_frame(example("plain"))
    cap["k"].isin(cap["k"].head(3))
    assert "Join" not in cap._rows.plain.explain()


def test_tables_in_a_dict_are_captured():
    tables = {"a": example("plain"), "b": [example("missing")]}

    def program(t):
        return t["a"].merge(t["b"][0], on="k")["w_x"].sum()

    session = Session()
    assert session.run(program, tables) == program(tables)
    assert session.fallbacks == []


@pytest.mark.parametrize("kind", ["plain", "missing"])
def test_map_with_a_dict(kind):
    df = example(kind)

    def program(df, _):
        return df.assign(
            a=df["g"].map({"x": 1, "y": 2}),
            b=df["g"].map({"x": "one", "z": "two"}),
            c=df["k"].map({1: 0.5, 2.0: 1.5, 9: 7.0}),
            d=df["w"].map({7: "seven"}),
        )

    got, session = run_captured(program, df, None)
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
    df = example("plain")
    got, session = run_captured(lambda df, _: df["g"].map(table), df, None)
    tm.assert_series_equal(got, df["g"].map(table))
    assert session.fallbacks != []


@pytest.mark.parametrize("part", [(None, 3), (2, 9), (50, None), (7, 3), (-3, None)])
def test_rows_by_a_slice(part):
    def program(df, _):
        rows = slice(*part)
        return [df[rows], df["w"][rows], df[df["w"] > 0].iloc[rows]]

    df = example("plain")
    got, session = run_captured(program, df, None)
    for a, b in zip(got, program(df, None), strict=True):
        assert_same(a, b)
    assert session.fallbacks == []

    # labels that a slice may or may not read: eager decides
    df.index = np.arange(len(df)) / 2
    got, session = run_captured(lambda df, _: df[1:4], df, None)
    tm.assert_frame_equal(got, df[1:4])


def test_results_of_an_eager_group_by_combine_with_captured_frames(frames):
    df, _ = frames

    def program(df, other):
        first = df.groupby("k", group_keys=False)["v"].max().reset_index()
        out = first.merge(df[["k", "w"]], on="k")
        rolled = df["k"].rolling(2).sum()
        parts = [part[part["w"] > 0] for _, part in df.groupby("k")]
        return [out, df.assign(r=rolled), *parts]

    got, session = run_captured(program, df, None)
    for a, b in zip(got, program(df, None), strict=True):
        tm.assert_frame_equal(a, b)
    assert session.fallbacks != []


def test_shifted_names_and_periods_of_other_kinds():
    df = example("plain")
    session, cap = captured_frame(df)
    tm.assert_frame_equal(
        cap["v"].to_frame(name=None).to_pandas(), df["v"].to_frame(name=None)
    )
    tm.assert_frame_equal(cap["v"].shift([1, 2]).to_pandas(), df["v"].shift([1, 2]))
    assert len(session.fallbacks) == 2


def test_a_missing_column_raises_where_it_is_named():
    session, cap = captured_frame(example("plain"))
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
    session, cap = captured_frame(df)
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

    assert Session().run(program, *frames) == program(*frames)


def test_repr(frames):
    df, _ = frames
    _, cap = captured_frame(df)
    assert repr(cap[cap["w"] > 0]) == repr(df[df["w"] > 0])


def test_shown_in_a_notebook(frames):
    # a Series had no table, and no column was offered for completion
    df, _ = frames
    session, cap = captured_frame(df)
    kept = cap[cap["w"] > 0]
    names = dir(kept)
    assert {"w", "k", "groupby", "merge"} <= set(names)
    assert not any(name.startswith("_") for name in names)
    assert kept._ipython_key_completions_() == list(df.columns)
    assert "str" in dir(kept["w"]) and "w" not in dir(kept["w"])
    assert str(session.report()) == "nothing was run"
    assert kept._repr_html_() == df[df["w"] > 0]._repr_html_()
    assert kept["w"]._repr_html_() == df[df["w"] > 0]["w"]._repr_html_()


def test_the_source_may_change_after_capture():
    df = example("plain")
    expected = df[df["w"] > 0]
    _, cap = captured_frame(df)
    out = cap[cap["w"] > 0]
    df["w"] = 0
    df.loc[0, "k"] = 99
    tm.assert_frame_equal(out.to_pandas(), expected)


def test_a_returned_result_is_the_callers():
    df = example("plain")
    _, cap = captured_frame(df)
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

    tm.assert_frame_equal(Session().run(program, df), program(df))


def test_pandas_namespace(tmp_path):
    left = pd.DataFrame({"k": [1, 2, 3], "v": [1.0, 2.0, 3.0]})
    path = tmp_path / "left.csv"
    left.to_csv(path, index=False)

    def program(pd):
        df = pd.read_csv(path)
        both = pd.concat([df, df], ignore_index=True)
        right = pd.DataFrame({"k": [1, 3], "name": ["a", "b"]})
        return pd.merge(both, right, on="k").groupby("name")["v"].sum()

    session = Session()
    tm.assert_series_equal(program(session.pandas).to_pandas(), program(pd))
    assert session.fallbacks == []


def test_tied_rows_keep_their_order():
    # eager's default sort is not stable; captured code sorts stably
    df = pd.DataFrame({"a": np.arange(5000) % 3, "b": np.arange(5000)})
    got = Session().run(lambda df: df.sort_values("a"), df)
    tm.assert_frame_equal(got, df.sort_values("a", kind="stable"))


def test_types_of_a_left_join_do_not_depend_on_the_rows():
    left = pd.DataFrame({"k": [1, 2]})
    right = pd.DataFrame({"k": [1, 2], "n": [5, 6]})
    got = Session().run(lambda a, b: a.merge(b, on="k", how="left"), left, right)
    assert got["n"].dtype == "float64"
    tm.assert_frame_equal(got, left.merge(right, on="k", how="left"), check_dtype=False)


def test_filter_on_a_constant_column():
    df = pd.DataFrame({"k": [1, 2]})

    def program(df):
        df["one"] = 1
        return df[df["one"] > 5]

    tm.assert_frame_equal(Session().run(program, df), program(df.copy()))


@pytest.mark.parametrize("dtype", ["float64", "Float64", "double[pyarrow]"])
def test_where_gives_a_missing_value_and_not_a_number(dtype):
    df = pd.DataFrame({"a": pd.Series([1.0, None, 2.0], dtype=dtype), "k": [1, 2, 3]})

    def program(df, _):
        kept = df["a"].where(df["k"] > 1)
        return [kept, kept.fillna(9.0), df["a"].mask(df["k"] > 1).isna().sum()]

    got, session = run_captured(program, df, None)
    assert_same(got, program(df, None))
    assert session.fallbacks == []


# --- going on after a step in eager pandas ---


def test_plan_goes_on_after_a_fallback(monkeypatch):
    df = example("plain")

    def program(df):
        df = df.sort_values(["w", "t"]).drop_duplicates(subset=["k", "w"])
        df["root"] = np.sqrt(df["w"].abs())
        df["place"] = np.arange(len(df))
        df["late"] = df["t"].dt.strftime("%Y") + df["g"]
        return df[df["root"] > 2].groupby("k")["place"].sum()

    session = Session()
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
    df = example("plain")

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

    for got, expected in zip(
        Session().run(program, df), program(df.copy()), strict=True
    ):
        tm.assert_equal(got, expected)


@pytest.mark.parametrize("value", [[1, 2], np.zeros((20, 2)), {"a": 1}])
def test_column_that_eager_refuses(value):
    def program(df):
        df = df[df["w"] > 0]
        df["n"] = value
        return df

    df = example("plain")
    try:
        expected = program(df.copy())
    except Exception as err:
        with pytest.raises(type(err)):
            Session().run(program, df)
    else:
        tm.assert_frame_equal(Session().run(program, df), expected)


@pytest.mark.parametrize("func", ["count", "nunique", "any", "all"])
def test_numeric_only_where_eager_has_none(func):
    df = example("plain")
    try:
        getattr(df.groupby("k"), func)(numeric_only=True)
    except TypeError:
        with pytest.raises(TypeError, match="numeric_only"):
            Session().run(
                lambda df: getattr(df.groupby("k"), func)(numeric_only=True), df
            )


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
    session = Session()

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

    session = Session()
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
    session = Session()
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
    df = example("duplicate labels")
    session, cap = captured_frame(df)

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
    session = Session()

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
    session = Session()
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
    session, cap = captured_frame(df)

    def program(df):
        return df.assign(days=df["d"].dt.days, s=df["d"].dt.total_seconds() / 60)

    tm.assert_frame_equal(program(cap).to_pandas(), program(df), check_exact=True)
    # in eager a remainder of long times in ns is rounded if one is missing
    assert session.fallbacks == ["Series.dt.total_seconds"] * (unit == "ns")


def test_windows_are_computed_once_for_a_total_and_the_rows():
    df = example("duplicate labels")
    session, cap = captured_frame(df)

    def program(df):
        df = df.assign(x=df.groupby("k")["w"].cumsum(), y=df.groupby("k")["w"].shift())
        middle = df["x"].mean()
        node = getattr(getattr(df, "_rows", None), "plain", None)
        return df[df["x"] > middle]["y"].sum(), node

    got, plan = program(cap)
    assert got == program(df)[0]
    slot = slot_of(plan._plan)
    assert slot is not None and {"x", "y"} <= slot.columns


# --- the report ---


def test_report_names_the_lines():
    def program(df):
        df = df.sort_values("w", kind="stable")
        df["root"] = np.sqrt(df["w"].abs(), dtype=float)  # leaves the plan
        df["w"] = df["w"] + 1  # stays in it
        return df["w"].map(lambda value: inner(df, value)).sum()

    def inner(df, value):
        return value + df["w"].max()  # part of the line that calls it

    session = Session()
    session.run(program, example("plain"))
    report = session.report().splitlines()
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
    session = Session()
    pd_ = session.pandas
    df = session.frame(pd.DataFrame({"t": ["01/01/2024", "01/02/2024"]}))
    pd_.to_datetime("2024-01-01")
    assert session.report() == "nothing was run"
    pd_.to_datetime(df["t"].str.strip())
    assert session.fallbacks == ["pandas.to_datetime"]
