"""
The 43 ClickBench queries as ordinary eager pandas code.

``h`` is the ``hits`` table. Column order follows
``lazy_dev/benchmarks/bench_clickbench.py``, whose checks apply.
"""

from __future__ import annotations

import pandas as pd

REFERER_HOST = r"^https?://(?:www\.)?([^/]+)/.*$"


def _one(**values):
    return pd.DataFrame({name: [value] for name, value in values.items()})


def _top(df, by, k=10, offset=0):
    return df.sort_values(by, ascending=False).iloc[offset : offset + k]


def _count(df, by, k=10, offset=0):
    counts = df.groupby(by).size().reset_index(name="c")
    return _top(counts, "c", k, offset)


def _july(h, first="2013-07-01", last="2013-07-31"):
    return (h["CounterID"] == 62) & h["EventDate"].between(
        pd.Timestamp(first), pd.Timestamp(last)
    )


def q1(h):
    return _one(n=len(h))


def q2(h):
    return _one(n=(h["AdvEngineID"] != 0).sum())


def q3(h):
    return _one(s=h["AdvEngineID"].sum(), n=len(h), a=h["ResolutionWidth"].mean())


def q4(h):
    return _one(a=h["UserID"].mean())


def q5(h):
    return _one(u=h["UserID"].nunique())


def q6(h):
    return _one(u=h["SearchPhrase"].nunique())


def q7(h):
    return _one(lo=h["EventDate"].min(), hi=h["EventDate"].max())


def q8(h):
    counts = h[h["AdvEngineID"] != 0]["AdvEngineID"].value_counts()
    return counts.reset_index(name="c")


def q9(h):
    return h.groupby("RegionID")["UserID"].nunique().nlargest(10).reset_index(name="u")


def q10(h):
    return _top(
        h.groupby("RegionID", as_index=False).agg(
            s=("AdvEngineID", "sum"),
            c=("WatchID", "count"),
            a=("ResolutionWidth", "mean"),
            u=("UserID", "nunique"),
        ),
        "c",
    )


def q11(h):
    df = h[h["MobilePhoneModel"] != ""]
    users = df.groupby("MobilePhoneModel")["UserID"].nunique()
    return users.sort_values(ascending=False).head(10).reset_index(name="u")


def q12(h):
    df = h[h["MobilePhoneModel"] != ""]
    users = df.groupby(["MobilePhone", "MobilePhoneModel"])["UserID"].nunique()
    return users.sort_values(ascending=False).head(10).reset_index(name="u")


def q13(h):
    phrases = h.loc[h["SearchPhrase"] != "", "SearchPhrase"]
    return phrases.value_counts().head(10).reset_index(name="c")


def q14(h):
    df = h[h["SearchPhrase"] != ""]
    users = df.groupby("SearchPhrase")["UserID"].nunique()
    return users.nlargest(10).reset_index(name="u")


def q15(h):
    return _count(h[h["SearchPhrase"] != ""], ["SearchEngineID", "SearchPhrase"])


def q16(h):
    return h["UserID"].value_counts().head(10).reset_index(name="c")


def q17(h):
    return _count(h, ["UserID", "SearchPhrase"])


def q18(h):
    counts = h.groupby(["UserID", "SearchPhrase"], sort=False).size()
    return counts.head(10).reset_index(name="c")


def q19(h):
    df = h[["UserID", "SearchPhrase"]].copy()
    df["m"] = h["EventTime"].dt.minute
    return _count(df, ["UserID", "m", "SearchPhrase"])


def q20(h):
    return h.loc[h["UserID"] == 435090932899640449, ["UserID"]]


def q21(h):
    return _one(n=h["URL"].str.contains("google", regex=False).sum())


def q22(h):
    df = h[h["URL"].str.contains("google", regex=False) & (h["SearchPhrase"] != "")]
    out = df.groupby("SearchPhrase").agg(url=("URL", "min"), c=("URL", "count"))
    return _top(out, "c").reset_index()


def q23(h):
    df = h[
        h["Title"].str.contains("Google", regex=False)
        & ~h["URL"].str.contains(".google.", regex=False)
        & (h["SearchPhrase"] != "")
    ]
    out = df.groupby("SearchPhrase").agg(
        url=("URL", "min"),
        title=("Title", "min"),
        c=("URL", "count"),
        u=("UserID", "nunique"),
    )
    return _top(out, "c").reset_index()


def q24(h):
    df = h[h["URL"].str.contains("google", regex=False)]
    return df.sort_values("EventTime").head(10)


def q25(h):
    df = h[h["SearchPhrase"] != ""]
    return df.sort_values("EventTime").head(10)[["SearchPhrase"]]


def q26(h):
    phrases = h.loc[h["SearchPhrase"] != "", ["SearchPhrase"]]
    return phrases.sort_values("SearchPhrase").head(10)


def q27(h):
    df = h[h["SearchPhrase"] != ""]
    return df.sort_values(["EventTime", "SearchPhrase"]).head(10)[["SearchPhrase"]]


def q28(h):
    df = h.loc[h["URL"] != "", ["CounterID", "URL"]]
    df["length"] = df["URL"].str.len()
    out = df.groupby("CounterID")["length"].agg(["mean", "count"])
    return _top(out[out["count"] > 100000], "mean", k=25).reset_index()


def q29(h):
    df = h.loc[h["Referer"] != "", ["Referer"]]
    df["k"] = df["Referer"].str.replace(REFERER_HOST, r"\1", regex=True)
    df["length"] = df["Referer"].str.len()
    out = df.groupby("k").agg(
        l=("length", "mean"), c=("length", "count"), r=("Referer", "min")
    )
    return _top(out[out["c"] > 100000], "l", k=25).reset_index()


def q30(h):
    width = h["ResolutionWidth"].astype("int64")
    return _one(**{f"s{i}": (width + i).sum() for i in range(90)})


def _refreshes(df, by):
    return _top(
        df.groupby(by, as_index=False).agg(
            c=("UserID", "count"), r=("IsRefresh", "sum"), a=("ResolutionWidth", "mean")
        ),
        "c",
    )


def q31(h):
    return _refreshes(h[h["SearchPhrase"] != ""], ["SearchEngineID", "ClientIP"])


def q32(h):
    return _refreshes(h[h["SearchPhrase"] != ""], ["WatchID", "ClientIP"])


def q33(h):
    return _refreshes(h, ["WatchID", "ClientIP"])


def q34(h):
    return h["URL"].value_counts().head(10).reset_index(name="c")


def q35(h):
    return _count(h[["URL"]].assign(one=1), ["one", "URL"])


def q36(h):
    df = h[["ClientIP"]].copy()
    for i in (1, 2, 3):
        df[f"ip{i}"] = df["ClientIP"] - i
    return _count(df, ["ClientIP", "ip1", "ip2", "ip3"])


def q37(h):
    df = h[
        _july(h) & (h["DontCountHits"] == 0) & (h["IsRefresh"] == 0) & (h["URL"] != "")
    ]
    return _count(df, "URL")


def q38(h):
    df = h[
        _july(h)
        & (h["DontCountHits"] == 0)
        & (h["IsRefresh"] == 0)
        & (h["Title"] != "")
    ]
    return _count(df, "Title")


def q39(h):
    df = h[
        _july(h) & (h["IsRefresh"] == 0) & (h["IsLink"] != 0) & (h["IsDownload"] == 0)
    ]
    return _count(df, "URL", offset=1000)


def q40(h):
    df = h[_july(h) & (h["IsRefresh"] == 0)].copy()
    direct = (df["SearchEngineID"] == 0) & (df["AdvEngineID"] == 0)
    df["Src"] = df["Referer"].where(direct, "")
    keys = ["TraficSourceID", "SearchEngineID", "AdvEngineID", "Src", "URL"]
    return _count(df, keys, offset=1000)


def q41(h):
    df = h[
        _july(h)
        & (h["IsRefresh"] == 0)
        & h["TraficSourceID"].isin([-1, 6])
        & (h["RefererHash"] == 3594120000172545465)
    ]
    return _count(df, ["URLHash", "EventDate"], offset=100)


def q42(h):
    df = h[
        _july(h)
        & (h["IsRefresh"] == 0)
        & (h["DontCountHits"] == 0)
        & (h["URLHash"] == 2868770270353813622)
    ]
    return _count(df, ["WindowClientWidth", "WindowClientHeight"], offset=10000)


def q43(h):
    df = h[
        _july(h, "2013-07-14", "2013-07-15")
        & (h["IsRefresh"] == 0)
        & (h["DontCountHits"] == 0)
    ]
    minutes = df["EventTime"].dt.floor("min").rename("M")
    return df.groupby(minutes).size().reset_index(name="c").iloc[1000:1010]


QUERIES = {n: globals()[f"q{n}"] for n in range(1, 44)}
