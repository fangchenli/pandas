"""DuckDB gives for the text of eager code what the code gives.

``CAPTURE_SEEDS=2000`` for a long run.
"""

import os
import re

import numpy as np
import pytest

import pandas as pd
from pandas.lazy import SQLWriteError
from pandas.lazy.capture import (
    CaptureError,
    capture,
)
from pandas.tests.lazy import sql_cases
from pandas.tests.lazy.capture_cases import sql_of
from pandas.tests.lazy.plan_cases import rows

pa = pytest.importorskip("pyarrow")
pytest.importorskip("sqlglot", minversion="30.41.0")
duckdb = pytest.importorskip("duckdb")

pytestmark = [
    # eager's query, where numexpr is installed
    pytest.mark.filterwarnings("ignore:Engine has switched:RuntimeWarning"),
]
SEEDS = range(int(os.environ.get("CAPTURE_SEEDS", "100")))


def run(text, tables):
    with duckdb.connect() as con:
        for name, df in tables.items():
            con.register(name, pa.Table.from_pandas(df, preserve_index=False))
        return con.execute(text).df()


def as_table(result):
    """What ``to_query`` promises for a result of eager code."""
    if not isinstance(result, (pd.DataFrame, pd.Series)):
        return pd.DataFrame({"value": [result]})
    if isinstance(result, pd.Series):
        result = result.to_frame("value" if result.name is None else result.name)
    # (the rows of a table of totals have names)
    if result.index.names != [None] or result.index.dtype == "str":
        result = result.reset_index()
    texts = {
        name: "str"
        for name, dtype in result.dtypes.items()
        if isinstance(dtype, (pd.PeriodDtype, pd.CategoricalDtype))
    }
    missing = result.isna()
    return result.astype(texts).mask(missing) if texts else result


def example(rng):
    n = 40
    time = pd.Timestamp("2024-01-30") + pd.to_timedelta(rng.integers(0, 90, n), "D")
    df = pd.DataFrame(
        {
            "row": np.arange(n),
            "k": rng.integers(0, 6, n),
            "g": pd.Series(rng.choice(["x", "Y ", "z", "x-y"], n), dtype="str"),
            "v": rng.integers(-20, 20, n) / 4,
            "w": rng.integers(-30, 30, n),
            "t": time.astype("datetime64[us]"),
        }
    )
    if rng.random() < 0.7:
        df.loc[rng.random(n) < 0.2, "v"] = np.nan
        df.loc[rng.random(n) < 0.2, "g"] = np.nan
        df.loc[rng.random(n) < 0.2, "t"] = pd.NaT
    if rng.random() < 0.3:
        df = df.convert_dtypes(dtype_backend="pyarrow")
        df["t"] = df["t"].astype("timestamp[us][pyarrow]")
    return df


def other_table(df):
    other = pd.DataFrame({"k": [0, 1, 2, 3, 3], "name": list("abcde")})
    return other.astype({"k": df["k"].dtype, "name": df["g"].dtype})


def _written_with_numpy(df, n):
    df = df.copy()
    small = df["w"] < n
    if n % 2:
        df["v"] = np.where(
            small, df["w"], np.where(df["k"] == 2, df["w"] * 0.5, np.nan)
        )
    else:
        df["g"] = np.select([small, df["w"] < n + 9], ["small", "middle"], "large")
        df["g"] = df["g"].astype("str")
    return df


def _periods(times, freq):
    return times.astype("datetime64[us]").dt.to_period(freq)  # Arrow's have none


def _map_of_unique_keys(df, other, n):
    names = other.drop_duplicates("k").set_index("k")["name"]
    return df.assign(g=df["k"].map(names))


def _map_of_group_totals(df, other, n):
    return df.assign(v=df["g"].map(df.groupby("g")["w"].mean()))


def _within_quartiles(df, other, n):
    low, high = df["w"].quantile([0.25, 0.75])
    return df[df["w"].between(low - 1, high + (high - low) * 0.5)]


def _share_of_totals(df, other, n):
    totals = df.agg({"w": "max", "k": "count"})
    return df.assign(v=df["w"] / (totals["w"] + 50) + totals["k"])


def _binned(df, other, n):
    size = pd.cut(df["w"], [-20, n - 0.5, 16, 40], labels=["low", "mid", "high"])
    return df.assign(g=size.astype(df["g"].dtype))


def _in_named_quantiles(df, other, n):
    size = pd.qcut(df["w"], [0, 0.3, 0.9, 1], labels=["low", "mid", "high"])
    return df.assign(g=size.astype(df["g"].dtype))


def _with_last_before(df, other, n):
    days = df[df["k"] < 3].groupby("t", as_index=False).agg(x=("w", "max"))
    out = pd.merge_asof(
        df.dropna(subset=["t"]).sort_values(["t", "row"]),
        days,
        on="t",
        direction="backward" if n % 2 else "forward",
        allow_exact_matches=n > 0,
    )
    return out.assign(v=out["x"] * 1.0).drop(columns="x")


def _with_last_of_group(df, other, n):
    days = df.dropna(subset=["g", "t"]).groupby(["t", "g"], as_index=False)["w"].sum()
    rows = df.dropna(subset=["t"]).sort_values(["t", "row"])[["row", "t", "g", "w"]]
    return pd.merge_asof(rows, days, on="t", by="g", allow_exact_matches=n > 0)


# steps from a frame to a frame, with columns k, g, v, w, t and row
STEPS = [
    lambda df, other, n: df[df["w"] > n],
    lambda df, other, n: df[(df["v"] < n) | df["g"].isna()],
    lambda df, other, n: df[~df["g"].isin(["x", "z"])],
    lambda df, other, n: df[df["k"].isin(other["k"])],
    lambda df, other, n: df[~df["k"].isin(other[other["name"] > "b"]["k"].unique())],
    lambda df, other, n: df[df["w"] > df["w"].mean()],
    lambda df, other, n: df[df["v"] >= 0.5 * df.loc[df["w"] > n, "v"].max()],
    lambda df, other, n: df[df["w"] * df.shape[0] > df["w"].sum()],
    lambda df, other, n: df.query(f"w > {n} or k == [1, 3]"),
    lambda df, other, n: df.dropna(subset=["v"]),
    lambda df, other, n: df.assign(v=df["v"].fillna(df["v"].median())),
    lambda df, other, n: df.assign(v=df["w"] - df["v"] * 2),
    lambda df, other, n: df.assign(v=(df["w"] / 7).round(2)),
    lambda df, other, n: df.assign(v=df["v"].where(df["w"] > n)),
    lambda df, other, n: _written_with_numpy(df, n),
    lambda df, other, n: df.assign(v=df["v"].clip(upper=df["w"].mean())),
    lambda df, other, n: df.assign(w=df["w"].clip(-10, 10)),
    lambda df, other, n: df.assign(w=df["w"].abs() // 7),
    lambda df, other, n: df.assign(g=df["g"].str.strip().str.lower()),
    lambda df, other, n: df.assign(g=df["g"].str[:1] + "!"),
    lambda df, other, n: df.assign(k=df["t"].dt.month.fillna(0).astype(df["k"].dtype)),
    lambda df, other, n: df.assign(v=df.groupby("k")["v"].transform("mean")),
    lambda df, other, n: df.assign(w=df.groupby("k")["w"].transform("max")),
    lambda df, other, n: df.assign(w=df.groupby("k")["w"].rank("min").astype("int64")),
    lambda df, other, n: df.drop_duplicates(),
    lambda df, other, n: df.sort_values(["w", "row"], ascending=n > 0),
    lambda df, other, n: df.merge(other, on="k").drop(columns="name"),
    lambda df, other, n: (
        df.merge(other, on="k", how="left")
        .assign(g=lambda d: d["name"].fillna("none"))
        .drop(columns="name")
    ),
    lambda df, other, n: (
        df.merge(df.groupby("k", as_index=False).agg(top=("w", "max")), on="k")
        .query("w == top")
        .drop(columns="top")
    ),
    lambda df, other, n: df.rename(columns={"v": "x"}).rename(columns={"x": "v"}),
    lambda df, other, n: df.reset_index(drop=True),
    lambda df, other, n: df.assign(v=np.log(df["w"].abs() + 1)),
    lambda df, other, n: df.assign(v=np.sqrt(df["v"] ** 2 + n**2)),
    lambda df, other, n: df.assign(v=np.maximum(df["v"], n)),
    lambda df, other, n: df.assign(w=np.minimum(df["w"], df["k"])),
    lambda df, other, n: df.assign(v=np.sign(df["w"]) * np.floor(df["w"] / 3)),
    lambda df, other, n: df[np.logical_or(df["w"] > n, df["k"] == 2)],
    lambda df, other, n: df.assign(v=(df["t"].max() - df["t"]).dt.days * 1.0),
    lambda df, other, n: df.assign(t=_periods(df["t"], "M").dt.to_timestamp()),
    lambda df, other, n: df.assign(
        v=pd.cut(df["w"], [-30, n, 15, 29], labels=False, include_lowest=True)
    ),
    _map_of_unique_keys,
    _map_of_group_totals,
    _within_quartiles,
    _share_of_totals,
    _binned,
    lambda df, other, n: df.assign(g=df["g"].str.title()),
    lambda df, other, n: df.assign(g=df["g"].str.capitalize()),
    lambda df, other, n: df.assign(g=df["g"].str.split("-", expand=True)[n % 2]),
    lambda df, other, n: df.assign(g=df["g"].str.split("-", n=1, expand=True)[1]),
    lambda df, other, n: df.assign(g=df["g"].str.extract(r"(\w+)-(\w)")[n % 2]),
    lambda df, other, n: df.assign(g=df["g"].astype("category")),
    lambda df, other, n: df.assign(v=pd.qcut(df["w"], n % 3 + 2, labels=False)),
    _in_named_quantiles,
    _with_last_before,
    lambda df, other, n: df.assign(t=df["t"] + pd.to_timedelta(df["w"], unit="h")),
    lambda df, other, n: df.assign(v=df[["w", "v", "k"]].mean(axis=1)),
    lambda df, other, n: df.assign(
        v=df.apply(lambda r: r["w"] * 2.5 if r["k"] > 2 else r["w"] - n, axis=1)
    ),
    lambda df, other, n: df[df["w"] * len(df) > n * len(other)],
]
# those for which the rows need an order
ORDERED_STEPS = [
    lambda df, other, n: df.head(abs(n) + 5),
    lambda df, other, n: df.tail(abs(n) + 5),
    lambda df, other, n: df.iloc[3:30],
    lambda df, other, n: df.sort_values("k", kind="stable", ascending=n > 0),
    lambda df, other, n: df.nlargest(9, "w"),
    lambda df, other, n: df.drop_duplicates(["k"], keep="first"),
    lambda df, other, n: df.drop_duplicates(["k", "g"], keep="last"),
    lambda df, other, n: df.assign(v=df.groupby("k")["v"].shift(1)),
    lambda df, other, n: df.assign(w=df.groupby("k")["w"].cumsum()),
    lambda df, other, n: df.assign(w=df["w"].cumsum()),
    lambda df, other, n: df.assign(k=df.groupby("k").cumcount()),
    lambda df, other, n: df.assign(v=df["w"].rolling(3).mean()),
    lambda df, other, n: df.assign(v=df["v"].ffill()),
    lambda df, other, n: df.groupby("k").head(2),
    lambda df, other, n: df[df["row"] != df["row"].iloc[0]],
    lambda df, other, n: df.drop(df[df["w"] > n].index),
    lambda df, other, n: df[df.index.isin(df[df["v"] > 0].index) == (n > 0)],
    lambda df, other, n: df.loc[df.groupby("k")["w"].idxmax()],
    lambda df, other, n: df.drop(df.groupby("g")["w"].idxmin()),
    lambda df, other, n: df.assign(v=df[df["w"] > n]["w"] * 0.5),
    lambda df, other, n: df.assign(v=df["v"].interpolate()),
    lambda df, other, n: df.assign(
        v=df.groupby("k")["v"].transform(lambda s: s.interpolate())
    ),
]
RESULTS = [
    lambda df, n: pd.concat([df[df["w"] > n], df[df["k"] == 2]]).sort_values(
        ["row", "g", "v", "w", "k"]
    ),
    lambda df, n: df,
    lambda df, n: df[["k", "w"]].drop_duplicates(),
    lambda df, n: df["w"].sum(),
    lambda df, n: df["w"].max() - df["w"].min() + 1,
    lambda df, n: df.shape[0] * 2,
    lambda df, n: {"n": df.shape[0], "most": df["w"].max(), "mean": df["w"].mean()},
    lambda df, n: pd.DataFrame({"part": [100.0 * df["w"].sum() / 7], "n": [n]}),
    lambda df, n: df["v"].mean(),
    lambda df, n: df["g"].nunique(),
    lambda df, n: (df["w"] > n).sum(),
    lambda df, n: df.groupby("k")["w"].sum(),
    lambda df, n: df.groupby("g")["v"].mean(),
    lambda df, n: df.groupby(["k", "g"])["v"].count(),
    lambda df, n: df.groupby("k").size(),
    lambda df, n: df.groupby("g", dropna=False)["w"].agg(["min", "sum"]),
    lambda df, n: df.groupby("k")["v"].sum() / df.groupby("k")["v"].count().sum(),
    lambda df, n: df.groupby("k").agg(n=("g", "nunique"), t=("t", "max")).reset_index(),
    lambda df, n: df.groupby(["k", "g"], as_index=False)["w"].max(),
    lambda df, n: df.groupby(df["w"] > n)["v"].median(),
    lambda df, n: df.groupby("k")["w"].agg(lambda s: s.max() - s.min()),
    lambda df, n: df.groupby("k").filter(lambda d: d["w"].sum() > n)[["row", "w"]],
    lambda df, n: df.groupby("k")["w"].sum().nlargest(2) if n > 99 else df["k"],
    lambda df, n: df.set_index("row")["w"] * 2,
    lambda df, n: df["g"].str.len(),
    lambda df, n: df["t"].dt.strftime("%Y-%m"),
    lambda df, n: df.groupby(_periods(df["t"], "M" if n > 0 else "Q"))["w"].sum(),
    lambda df, n: _periods(df["t"], "M").astype(str),
    lambda df, n: df.groupby([_periods(df["t"], "M"), "k"])["v"].count(),
    lambda df, n: df.groupby(["k", pd.Grouper(key="t", freq="MS")])["w"].sum(),
    lambda df, n: df.groupby(["g", pd.Grouper(key="t", freq="QS")])["w"].max(),
    lambda df, n: df["t"].dt.day_name(),
    lambda df, n: (df["t"] - pd.Timestamp("2024-02-01")).dt.days,
    lambda df, n: (df["t"] - pd.Timestamp("2024-02-01")) / pd.Timedelta(days=7),
    lambda df, n: df.groupby(
        pd.cut(df["w"], [-30, n, 15, 29], labels=["low", "mid", "high"]), observed=True
    )["v"].agg(["count", "max"]),
    lambda df, n: df.groupby(pd.cut(df["w"], [-30, n, 15]), observed=True).size(),
    lambda df, n: df.assign(
        size=pd.cut(df["w"], [-20, n, 16], right=False, labels=["s", "b"])
    ).sort_values(["size", "row"]),
    lambda df, n: np.round(df["w"].mean(), 2),
    lambda df, n: round(np.sqrt((df["w"] ** 2).mean()), 3),
    lambda df, n: _sizes(df).unstack(fill_value=0),
    lambda df, n: _sizes(df).unstack("k", fill_value=n),
    lambda df, n: _known(df).groupby(["g", "k"])["v"].mean().unstack(fill_value=n),
    lambda df, n: _known(df).pivot_table(index="g", columns="k", values="v"),
    lambda df, n: _known(df).pivot_table(
        index=["k", "t"], columns="g", values="w", aggfunc="sum", fill_value=0
    ),
    lambda df, n: (
        _known(df)
        .assign(high=lambda d: d["w"] > n)
        .pivot_table(index="k", columns="high", values="v", aggfunc="max")
        .query("k > 1")
    ),
    lambda df, n: _known(df).pipe(
        lambda d: pd.crosstab(d["g"], d["k"], normalize=[False, True, "columns"][n % 3])
    ),
    lambda df, n: _shares(_known(df)),
    lambda df, n: pd.get_dummies(_known(df), columns=["g", "k"]),
    lambda df, n: pd.get_dummies(_known(df)["g"], dtype=int).sum(axis=1),
    lambda df, n: _growth(df),
    lambda df, n: df.assign(
        size=pd.cut(df["w"], [-np.inf, n, np.inf], labels=["low", "high"])
    ),
    lambda df, n: df[["w", "v", "k"]].describe(),
    lambda df, n: df[["w", "v"]].describe().round(2).T,
    lambda df, n: df[["w", "v", "t"]].describe()[["v"]],
    lambda df, n: df[["w", "v", "k"]].agg(["min", "max", "sum"]),
    lambda df, n: df[["w", "v", "k"]].corr(),
    lambda df, n: df[["w", "v", "k"]].corr()["w"].round(3).to_frame("with_w"),
    lambda df, n: pd.DataFrame(
        {"missing": df.isna().sum(), "share": df.isna().mean(), "n": df.nunique()}
    ).sort_values("missing", ascending=n > 0, kind="stable"),
    lambda df, n: df.groupby("k")[["w", "v"]].max().stack(),
    lambda df, n: df.groupby(["g", "k"])[["row", "w"]].sum().stack().reset_index(),
    lambda df, n: df.groupby("k")["v"].describe().round(3).stack(),
    lambda df, n: df.groupby("g")["w"].sum().sort_values(kind="stable").to_frame(),
    lambda df, n: _with_last_of_group(df, None, n),
    lambda df, n: _by_time(df)["w"].resample(FREQUENCIES[n % 7]).sum(),
    lambda df, n: _by_time(df)["v"].resample(FREQUENCIES[n % 7]).agg(["mean", "count"]),
    lambda df, n: (
        df.resample(FREQUENCIES[n % 7], on="t")
        .agg({"w": "max", "v": "sum"})
        .query("w > 1")
    ),
    lambda df, n: df.groupby(pd.Grouper(key="t", freq=FREQUENCIES[n % 7])).size(),
    lambda df, n: _by_time(df).groupby("k").resample(FREQUENCIES[n % 7])["w"].sum(),
    lambda df, n: (
        _by_time(df).groupby(["g", "k"]).resample("W")["v"].mean().reset_index()
    ),
    lambda df, n: _with_mean_of_weeks(_by_time(df)["w"].resample("D").sum(), n),
    lambda df, n: _by_time(df)["v"].rolling(f"{abs(n) + 1}D").sum(),
    lambda df, n: _by_time(df)[["w", "v"]].rolling("90h", min_periods=n % 3 + 1).mean(),
    lambda df, n: _by_time(df)["v"].rolling("9D").count(),
    lambda df, n: _by_time(df).groupby("k")["w"].rolling(f"{abs(n) + 1}D").min(),
    lambda df, n: (
        _by_time(df).groupby("g")["v"].rolling("20D").max().groupby("g").mean()
    ),
    lambda df, n: _least_from_the_top(df, n),
    lambda df, n: _by_time(df).pipe(lambda d: d[d.index > pd.Timestamp("2024-02-20")]),
    lambda df, n: _by_time(df.assign(t=df["t"].astype("datetime64[us]"))).pipe(
        lambda d: d.groupby(d.index.month if n > 0 else d.index.day_name())["w"].sum()
    ),
    lambda df, n: df.groupby("k")["w"].sum().rank(pct=True).sort_index(),
    lambda df, n: df.groupby("g")[["w", "row"]].sum().sum(axis=1),
    lambda df, n: {"n": len(df["w"].unique()) if n > 99 else 1, "v": df["v"].min()},
]


FREQUENCIES = ["D", "W", "MS", "ME", "QS", "12h", "W-TUE"]


def _by_time(df):
    return df.dropna(subset=["t"]).sort_values(["t", "row"]).set_index("t")


def _with_mean_of_weeks(days, n):
    return pd.DataFrame({"day": days, "week": days.rolling(7, min_periods=3).mean()})


def _least_from_the_top(df, n):
    top = df["w"].max()
    return df.groupby("k").agg(
        far=("w", lambda s: (top - s.max()) * n), n=("w", "size")
    )


EAGER_RAISES = (
    "Bin edges must be unique|positional indexer is out-of-bounds|"
    # (the first two: ``resample`` of groups by Arrow times)
    "Setting a MultiIndex dtype|class .pandas.Index.>|__round__"
)
COLUMN_VALUES = {
    "g": ["x", "Y ", "z", "x-y"],
    "k": [3, 0, 1, 2, 5, 4],
    "high": [True, False],
}


def _known(df):
    """The rows with the values that ``COLUMN_VALUES`` names."""
    return df[df["g"].isin(COLUMN_VALUES["g"]) & df["k"].isin(range(6))]


def _sizes(df):
    return _known(df).groupby(["k", "g"]).size()


def _shares(df):
    counts = pd.crosstab(df["k"], df["g"])
    return counts.div(counts.sum(axis=1), axis=0).round(3)


def _growth(df):
    out = _known(df).groupby(["g", "k"])["w"].sum().unstack()
    out["more"] = out[1] - out[0] * 2
    return out


def with_values(trace, code, *args, **options):
    """What ``trace`` gives, with the values for the columns that the code makes."""
    values = {}
    while True:
        try:
            return trace(code, *args, column_values=values, **options)
        except CaptureError as err:
            named = re.search("values of '(.+?)' become columns", str(err))
            if named is None or named[1] in values:
                raise
            values[named[1]] = COLUMN_VALUES[named[1]]


def without_unseen_values(got, expected):
    """``got`` without the columns of values that no row had, which say nothing."""
    named = {str(value) for values in COLUMN_VALUES.values() for value in values}
    more = [name for name in got if name not in {*map(str, expected.columns)}]
    for name in more:
        assert name in named or name[2:] in named
        assert got[name].nunique(dropna=False) <= 1
    return got.drop(columns=more)


def program(seed, ordered):
    """Functions of the frames by a random choice, one after the other."""
    r = np.random.default_rng(seed)
    choices = STEPS + ORDERED_STEPS * 2 if ordered else STEPS
    steps = [
        (choices[i], int(r.integers(-15, 15)))
        for i in r.integers(len(choices), size=r.integers(0, 5))
    ]
    last, n = RESULTS[r.integers(len(RESULTS))], int(r.integers(-15, 15))

    def run_all(df, other):
        for step, number in steps:
            df = step(df, other, number)
        return last(df, n)

    return run_all


@pytest.mark.parametrize("ordered", [False, True])
@pytest.mark.parametrize("seed", SEEDS)
def test_random_code(seed, ordered):
    rng = np.random.default_rng(seed)
    df = example(rng)
    other = other_table(df)
    code = program(seed, ordered)
    order = {"df": "row", "other": "name"} if ordered else None
    try:
        text = with_values(
            sql_of,
            code,
            df,
            other,
            row_order=order,
            not_null="data" if seed % 2 else None,
        )
    except (CaptureError, SQLWriteError) as err:
        pytest.skip(str(err).replace("\n", " "))
    try:
        result = code(df, other)
    except KeyError:
        pytest.skip("a column for a value that no row has")
    except (ValueError, IndexError, TypeError) as err:
        assert re.search(EAGER_RAISES, str(err)), text
        pytest.skip(str(err))
    if isinstance(result, dict):
        result = pd.DataFrame({name: [value] for name, value in result.items()})
    got = run(text, {"df": df, "other": other})
    expected = as_table(result)
    got = without_unseen_values(got, expected)
    if len(got) == len(expected) == 0:
        return  # (eager's index of no groups may have lost its levels)
    assert list(got.columns) == [str(name) for name in expected.columns]
    got, expected = rows(got), rows(expected)
    if not ordered:
        got, expected = sorted(got), sorted(expected)
    assert got == expected, text
    tables = {"df": df, "other": other}
    known, read = (
        function(text, tables)
        for function in (sql_cases.duckdb_rows, sql_cases.lazy_rows)
    )
    if not ordered:
        known, read = map(sql_cases.in_any_order, (known, read))
    assert read == known, text


@pytest.mark.parametrize("ordered", [False, True])
@pytest.mark.parametrize("seed", SEEDS)
def test_random_code_as_one_plan(seed, ordered):
    """The engine gives for the query what eager pandas gives for the code."""
    rng = np.random.default_rng(seed)
    df = example(rng)
    other = other_table(df)
    code = program(seed, ordered)
    try:
        query = with_values(capture, code, df, other)
    except CaptureError as err:
        pytest.skip(str(err).replace("\n", " "))
    try:
        result = code(df, other)
    except KeyError:
        pytest.skip("a column for a value that no row has")
    except (ValueError, IndexError, TypeError) as err:
        if "Setting a MultiIndex dtype" in str(err):
            pytest.skip("eager pandas fails to resample no rows of some groups")
        with pytest.raises((ValueError, IndexError, TypeError)):
            query.collect()
        pytest.skip(str(err))
    if isinstance(result, dict):
        result = pd.DataFrame({name: [value] for name, value in result.items()})
    expected = as_table(result)
    got = without_unseen_values(query.collect(), expected)
    if len(got) == len(expected) == 0:
        return
    assert list(got.columns) == [str(name) for name in expected.columns]
    assert rows(got) == rows(expected)
