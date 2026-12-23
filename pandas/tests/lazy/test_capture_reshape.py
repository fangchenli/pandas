"""``melt``, ``pivot_table``, ``crosstab``, ``cut`` and ``qcut``, captured."""

import os

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy.capture import (
    Capture,
    reshape,
)
from pandas.tests.lazy.capture_cases import (
    KINDS,
    assert_same,
    example,
)

BINS = [-50, -10, 0, 20, 50]
NAMES = ["low", "under", "over", "high"]


def _plain(value):
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    return value.to_pandas() if hasattr(value, "to_pandas") else value


def _check(program, df, *, planned=True):
    """``program(pd, df)``, which eager may refuse."""
    session = Capture()
    try:
        expected = program(pd, df)
    except (TypeError, ValueError, KeyError, AssertionError, IndexError) as err:
        with pytest.raises(type(err)):
            _plain(program(session.pandas, session.frame(df)))
        return
    got = _plain(program(session.pandas, session.frame(df)))
    assert_same(got, _plain(expected))
    if planned:
        assert session.fallbacks == []


MELTED = {
    "all": lambda pd, df: df[["v", "w"]].melt(),
    "ids": lambda pd, df: df.melt(id_vars=["k", "g"], value_vars=["v", "w"]),
    "one": lambda pd, df: pd.melt(df, "k", "v"),
    "names": lambda pd, df: df.melt(
        "g", ["w", "v"], var_name="what", value_name="much"
    ),
    "labels kept": lambda pd, df: df.melt("k", ["v", "w"], ignore_index=False),
    "then groups": lambda pd, df: (
        df.melt("k", ["v", "w"]).groupby(["k", "variable"])["value"].sum()
    ),
    "then a part": lambda pd, df: df.melt(["k", "g"], ["v", "w"]).loc[
        lambda d: d["value"] > 1
    ],
    "after a filter": lambda pd, df: df[df["w"] > 0].melt("k", ["v", "w"]),
    "after a group-by": lambda pd, df: (
        df.groupby("k", as_index=False)[["v", "w"]].sum().melt("k")
    ),
    "missing column": lambda pd, df: df.melt("k", ["nothing"]),
    "a name of another column": lambda pd, df: df.melt("k", ["v"], value_name="w"),
    "names twice": lambda pd, df: df.melt("k", ["v"], var_name="k"),
}


@pytest.mark.parametrize("name", MELTED)
@pytest.mark.parametrize("kind", ["plain", "missing", "labels", "duplicate labels"])
def test_melt(kind, name):
    _check(MELTED[name], example(kind))


@pytest.mark.parametrize("name", MELTED)
@pytest.mark.parametrize("kind", ["masked", "arrow", "empty"])
def test_melt_of_other_types(kind, name):
    _check(MELTED[name], example(kind), planned=False)


def test_melt_uses_the_name_of_the_columns():
    df = example("plain")[["k", "v", "w"]].rename_axis(columns="field")
    _check(lambda pd, df: df.melt("k"), df)


TABLES = {
    "counts": lambda pd, df: pd.crosstab(df["k"], df["g"]),
    "two by one": lambda pd, df: pd.crosstab([df["k"], df["w"] > 0], df["g"]),
    "names": lambda pd, df: pd.crosstab(
        df["k"], df["g"], rownames=["a"], colnames=["b"]
    ),
    "one name twice": lambda pd, df: pd.crosstab(df["k"], df["k"]),
    "margins": lambda pd, df: pd.crosstab(df["k"], df["g"], margins=True),
    "named margins": lambda pd, df: pd.crosstab(
        df["g"], df["w"] // 20, margins=True, margins_name="total"
    ),
    "values": lambda pd, df: pd.crosstab(
        df["k"], df["g"], values=df["v"], aggfunc="mean"
    ),
    "sums": lambda pd, df: pd.crosstab(
        df["k"], df["g"], values=df["w"], aggfunc="sum", margins=True
    ),
    "gaps": lambda pd, df: pd.crosstab(df["w"], df["g"]),
    "gaps with margins": lambda pd, df: pd.crosstab(df["w"], df["g"], margins=True),
    "a bin": lambda pd, df: pd.crosstab(pd.cut(df["w"], BINS, labels=NAMES), df["g"]),
    "pivot margins": lambda pd, df: df.pivot_table(
        index="k", columns="g", values="w", aggfunc="sum", margins=True
    ),
    "pivot margins and gaps": lambda pd, df: df.pivot_table(
        index="w", columns="g", values="k", aggfunc="max", margins=True, fill_value=0
    ),
    "pivot of two": lambda pd, df: pd.pivot_table(
        df, index="k", columns="g", values=["w", "v"], aggfunc="count", margins=True
    ),
    "pivot rows alone": lambda pd, df: df.pivot_table(
        index=["k", "g"], values="w", aggfunc="sum", margins=True
    ),
} | {
    f"share of {how} {margins}": lambda pd, df, how=how, margins=margins: pd.crosstab(
        df["k"], df["g"], normalize=how, margins=margins
    )
    for how in ("index", "columns", "all", True, 0)
    for margins in (False, True)
}


@pytest.mark.parametrize("name", TABLES)
@pytest.mark.parametrize("kind", KINDS)
def test_tables(kind, name):
    values = name in ("sums", "pivot of two")
    planned = kind == "plain" or (kind in ("missing", "labels") and not values)
    _check(TABLES[name], example(kind), planned=planned)


@pytest.mark.parametrize("name", TABLES)
def test_tables_by_eager(name):
    df = example("missing")
    session = Capture()
    TABLES[name](session.pandas, session.frame(df))


CUT = {
    "edges": lambda pd, s: pd.cut(s, BINS),
    "labels": lambda pd, s: pd.cut(s, BINS, labels=NAMES),
    "numbers": lambda pd, s: pd.cut(s, BINS, labels=False),
    "left": lambda pd, s: pd.cut(s, BINS, right=False),
    "lowest": lambda pd, s: pd.cut(s, BINS, include_lowest=True),
    "a number of bins": lambda pd, s: pd.cut(s, 4),
    "with the edges": lambda pd, s: pd.cut(s, 4, retbins=True),
    "few": lambda pd, s: pd.cut(s, [0, 10], labels=False),
    "infinite": lambda pd, s: pd.cut(s, [-np.inf, 0, np.inf]),
    "same edge": lambda pd, s: pd.cut(s, [0, 0, 5], duplicates="drop"),
    "same edge raises": lambda pd, s: pd.cut(s, [0, 0, 5]),
    "not in order": lambda pd, s: pd.cut(s, [5, 0]),
    "wrong labels": lambda pd, s: pd.cut(s, BINS, labels=["a"]),
    "equal labels": lambda pd, s: pd.cut(
        s, BINS, labels=["a", "b", "a", "b"], ordered=False
    ),
    "quarters": lambda pd, s: pd.qcut(s, 4),
    "tenths": lambda pd, s: pd.qcut(s, 10, labels=False, duplicates="drop"),
    "given parts": lambda pd, s: pd.qcut(s, [0, 0.1, 0.9, 1]),
    "quarters and edges": lambda pd, s: pd.qcut(s, 4, labels=NAMES, retbins=True),
}


@pytest.mark.parametrize("many", [False, True])
@pytest.mark.parametrize("name", CUT)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("column", ["v", "w"])
def test_bins(monkeypatch, column, kind, name, many):
    if many:
        monkeypatch.setattr(reshape, "_MANY_ROWS", 1)
    _check(lambda pd, df: CUT[name](pd, df[column]), example(kind))


@pytest.mark.parametrize("bins", [3, pd.date_range("2024-01-01", periods=4, freq="ME")])
def test_bins_of_times(bins):
    _check(lambda pd, df: pd.cut(df["t"], bins), example("missing"))


def test_bins_go_on_with_the_plan():
    df = example("plain")

    def program(pd, df):
        df = df[df["w"] > -40]
        df["bin"] = pd.cut(df["w"], BINS, labels=NAMES)
        return df.groupby("bin", observed=True)["v"].agg(["mean", "count"])

    _check(program, df)
    _check(lambda pd, df: df.groupby(pd.qcut(df["v"], 5, labels=False))["w"].sum(), df)


@pytest.mark.parametrize("seed", range(int(os.environ.get("CAPTURE_SEEDS", "60"))))
def test_random_bins(monkeypatch, seed):
    monkeypatch.setattr(reshape, "_MANY_ROWS", 1)
    rng = np.random.default_rng(seed)
    values = rng.integers(-20, 20, 80) / rng.choice([1, 1, 4, 3])
    series = pd.Series(values if seed % 3 else values.astype("int64"), name="x")
    if seed % 5 == 1:
        series[rng.random(80) < 0.2] = np.nan
    edges = sorted({*(rng.integers(-24, 24, 6) / rng.choice([1, 4])).tolist()})
    for bins in (edges, int(rng.integers(1, 9))):
        for how in (
            {"right": bool(rng.integers(2))},
            {"include_lowest": True, "labels": False},
        ):
            tm.assert_series_equal(
                reshape.cut(series, bins, **how)[0], pd.cut(series, bins, **how)
            )
    parts = int(rng.integers(1, 12))
    for how in ({"duplicates": "drop"}, {"duplicates": "drop", "labels": False}):
        got, given = reshape.qcut(series, parts, **how)
        expected, given_by_eager = pd.qcut(series, parts, retbins=True, **how)
        tm.assert_series_equal(got, expected)
        tm.assert_numpy_array_equal(given, given_by_eager)


STACKED = {
    "all": lambda df: df[["v", "w"]].stack(),
    "with a label for the values": lambda df: df[["v", "w"]].stack().reset_index(),
    "after a filter": lambda df: df[df["w"] > 0][["v", "w"]].stack(),
    "then groups": lambda df: df[["v", "w"]].stack().groupby(level=1).sum(),
    "then groups of a function": lambda df: (
        df[["v", "w"]].stack().groupby(level=1).agg(lambda s: s.max() - s.min())
    ),
    "and back": lambda df: (
        df.groupby(["k", "g"])["w"].sum().unstack().stack().unstack()
    ),
    "a frame's own unstack": lambda df: (
        df.groupby(["k", "g"])[["v", "w"]].sum().unstack("g")
    ),
    "a frame of one level": lambda df: df[["v", "w"]].unstack(),
}


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name", STACKED)
def test_stack(kind, name):
    _check(lambda _, df: STACKED[name](df), example(kind))


UNNAMED = {
    "sum": lambda s: s.groupby(level=0).sum(),
    "several": lambda s: s.groupby(level=[0, 1]).agg(["min", "max"]),
    "by name": lambda s: s.groupby("value0").cumsum(),
    "size": lambda s: s.groupby(level=1).size(),
    "function": lambda s: s.groupby(level=1).apply(lambda x: x.max() - x.min()),
    "rows": lambda s: s.groupby(level=1).head(2),
    "by itself": lambda s: s.groupby(s > 0.5).mean(),
    "labels": lambda s: s.reset_index(level=0),
}


@pytest.mark.parametrize("name", UNNAMED)
def test_groups_of_a_series_without_a_name(name):
    rng = np.random.default_rng(0)
    levels = [rng.integers(0, 5, 60), rng.integers(0, 4, 60)]
    index = pd.MultiIndex.from_arrays(levels, names=["value0", None])
    df = pd.DataFrame({"v": rng.random(60)}, index=index)
    _check(lambda _, df: UNNAMED[name](df["v"].rename(None)), df)


def test_parts_of_a_series_without_a_name():
    df = pd.DataFrame({"v": [1, 2, 3], "k": [0, 0, 1]})
    session = Capture()
    grouped = session.frame(df)["v"].rename(None).groupby(np.array([0, 0, 1]))
    assert [part.name for _, part in grouped] == [None, None]
    assert len(grouped) == 2
