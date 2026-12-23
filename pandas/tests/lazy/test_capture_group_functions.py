"""Functions of a group (``udf.py`` and ``group_*.py`` of capture) against eager."""

import os

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.core import nanops
from pandas.lazy.capture import Capture
from pandas.lazy.capture.base import unwrap
from pandas.tests.lazy.capture_cases import (
    KINDS,
    assert_same,
    captured_frame,
    example,
    run_captured,
)

NOW = pd.Timestamp("2025-01-01")
LIMITS = {"low": -20, "high": 20}
pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")


def _share(g):
    total = g["w"].sum()
    if total == 0:
        return 0.0
    return g.loc[g["w"] > 0, "w"].sum() / total


def _grade(g):
    if len(g) > 11:
        return "large"
    return "small" if g["w"].mean() > 0 else "low"


def _summary(g):
    out = {}
    out["n"] = len(g)
    out["days"] = (g["t"].max() - g["t"].min()).days
    out["up"] = g.loc[g["w"] > 0, "v"].mean()
    return pd.Series(out)


def _clipped(g):
    return g["w"].clip(LIMITS["low"], LIMITS["high"]).sum()


def _never_negative(x):
    return x if x > 0 else 0


def _twice(g):
    g = g[g["w"] > -30]
    return g.loc[g["w"] < 30, "w"].sum()


def _uses_another(g):
    return _never_negative(g["w"].sum())


# functions of the rows of a group
OF_ROWS = {
    "len": len,
    "len of a part": lambda g: len(g[g["w"] > 0]),
    "shape": lambda g: g.shape[0] * 2,
    "share": _share,
    "grade": _grade,
    "summary": _summary,
    "clipped": _clipped,
    "calls another": _uses_another,
    "twice": _twice,
    "loc": lambda g: g.loc[g["w"] > 0, "v"].sum(),
    "part of a part": lambda g: g[(g["w"] > -30) & (g["w"] < 30)]["w"].median(),
    "text of a part": lambda g: g[g["w"] > 0]["g"].nunique(),
    "where text": lambda g: g.loc[g["g"] == "x", "w"].sum(),
    "first text": lambda g: g.loc[g["w"] > 0, "g"].min(),
    "times of a part": lambda g: g[g["w"] < 20]["t"].max(),
    "average": lambda g: np.average(g["w"], weights=g["w"].abs() + 1),
    "corr": lambda g: g["v"].corr(g["w"]),
    "latest": lambda g: g.sort_values("t")["w"].iloc[-1],
    "earliest": lambda g: g.sort_values("t", ascending=False)["w"].iloc[-1],
    "lowest": lambda g: g.sort_values("w")["t"].iloc[0],
    "value at the largest": lambda g: g.loc[g["w"].idxmax(), "t"],
    "empty part": lambda g: g[g["w"] > 45].empty,
    "ratio": lambda g: g["w"].sum() / len(g),
    "both": lambda g: g["w"].min() > -49 and g["w"].max() < 49,
}

# functions of a column of a group: the column, and the function
OF_COLUMN = {
    "size": ("w", lambda s: s.size),
    "quantile": ("v", lambda s: s.quantile(0.9)),
    "between quantiles": ("v", lambda s: s.quantile(0.75) - s.quantile(0.25)),
    "ddof": ("v", lambda s: s.std(ddof=0)),
    "np.std": ("v", np.std),
    "np.median": ("v", lambda s: np.median(s)),
    "np.percentile": ("w", lambda s: np.percentile(s, 30)),
    "days": ("t", lambda s: (NOW - s.max()).days),
    "since": ("t", lambda s: NOW - s.max()),
    "seconds": ("t", lambda s: (s.max() - s.min()).total_seconds()),
    "in weeks": ("t", lambda s: (s.max() - s.min()) / pd.Timedelta(days=7)),
    "month": ("t", lambda s: s.max().month),
    "first": ("v", lambda s: s.iloc[0]),
    "last": ("w", lambda s: s.iloc[-1]),
    "third": ("w", lambda s: s.iloc[2]),
    "third from the end": ("t", lambda s: s.iloc[-3]),
    "first of a part": ("w", lambda s: s[s < 40].iloc[0]),
    "last there": ("v", lambda s: s.dropna().iloc[-1]),
    "mode": ("g", lambda s: s.mode().iloc[0]),
    "mode of numbers": ("w", lambda s: s.mode()[0]),
    "top": ("g", lambda s: s.value_counts().index[0]),
    "top by place": ("g", lambda s: s.value_counts().idxmax()),
    "top count": ("g", lambda s: s.value_counts().iloc[0]),
    "part": ("w", lambda s: s[s > 0].sum()),
    "max of a part": ("w", lambda s: s[s > 45].max()),
    "mean there": ("v", lambda s: s.dropna().mean()),
    "where": ("w", lambda s: s.where(s > 0, 0).sum()),
    "branch": ("w", lambda s: s.sum() if s.mean() > 0 else s.min()),
    "or zero": ("v", lambda s: s.sum() if s.sum() > 0 else 0.0),
    "builtin max": ("w", lambda s: max(s.max(), 3)),
    "float": ("w", lambda s: float(s.sum())),
    "round": ("w", lambda s: round(s.sum() / 3, 1)),
    "abs": ("w", lambda s: abs(s.sum())),
}


def _check(program, df, *, planned):
    session, cap = captured_frame(df)
    try:
        expected = program(df)
    except (
        *(TypeError, ValueError, IndexError, KeyError, AttributeError),
        ZeroDivisionError,
    ) as err:
        with pytest.raises(type(err)):
            got = program(cap)
            getattr(got, "to_pandas", lambda: None)()
        return
    got = program(cap)
    got = got.to_pandas() if hasattr(got, "to_pandas") else got
    if df.empty:
        # eager gives something like the group-by's own columns without having
        # called the function; the plan gives what it does for other rows
        assert len(got) == 0
        return
    # eager may store what a function gives in the type of the column
    strict = all(isinstance(dtype, np.dtype) for dtype in df.dtypes[["v", "w"]])
    compare = (
        tm.assert_series_equal
        if isinstance(expected, pd.Series)
        else tm.assert_frame_equal
    )
    compare(got, expected, check_dtype=strict)
    if planned:
        assert session.fallbacks == []


def _by_eager(kind, name):
    # a missing time or value that eager has its own answer or error for
    return kind in ("masked", "arrow", "empty") or (
        kind == "missing" and name in ("latest", "earliest")
    )


@pytest.mark.parametrize("name", OF_ROWS)
@pytest.mark.parametrize("kind", KINDS)
def test_functions_of_the_rows(kind, name):
    planned = not _by_eager(kind, name) and not (
        kind == "duplicate labels" and name == "value at the largest"
    )
    _check(
        lambda df: df.groupby("k").apply(OF_ROWS[name]), example(kind), planned=planned
    )


@pytest.mark.parametrize("name", OF_COLUMN)
@pytest.mark.parametrize("kind", KINDS)
def test_functions_of_a_column(kind, name):
    column, func = OF_COLUMN[name]
    _check(
        lambda df: df.groupby("k")[column].agg(func),
        example(kind),
        planned=not _by_eager(kind, name),
    )


@pytest.mark.parametrize("kind", ["plain", "missing", "labels", "duplicate labels"])
@pytest.mark.parametrize(
    "func",
    [
        lambda s: s - s.mean() if len(s) > 9 else s,
        lambda s: (s > 0).sum() / len(s),
        lambda s: s[s > 0].sum(),
        lambda s: s.where(s > 0, 0) / s.std(ddof=0),
        lambda s: s.max() if s.max() > 48 else s.min(),
    ],
)
def test_transform_with_a_part_or_a_branch(kind, func):
    _check(lambda df: df.groupby("k")["w"].transform(func), example(kind), planned=True)


@pytest.mark.parametrize(
    "func",
    [
        lambda s: s.shift(1).rolling(2, min_periods=1).mean(),
        lambda s: s - s.shift(1).sum(),
        lambda s: s.cumsum().rank(),
        lambda s: s.diff().shift(1).cumsum(),
    ],
)
@pytest.mark.parametrize("kind", KINDS)
def test_transform_with_windows_of_windows(kind, func):
    _check(lambda df: df.groupby("k")["w"].transform(func), example(kind), planned=True)


@pytest.mark.parametrize("func", ["min", "max"])
def test_time_zone_with_missing_times_from_an_end(func):
    df = example("missing")
    df["t"] = df["t"].dt.tz_localize("Europe/Berlin")
    _check(lambda df: df["t"] - getattr(df["t"], func)(), df, planned=True)


METHODS = {
    "agg size": lambda df: df.groupby("k").agg(n=("v", "size"), m=("v", "mean")),
    "one size": lambda df: df.groupby("k")["v"].agg("size"),
    "size of the rows": lambda df: df.groupby("k").agg("size"),
    "size in a list": lambda df: df.groupby("k")["v"].agg(["size", "mean"]),
    "functions in a list": lambda df: df.groupby("k")["w"].agg(
        ["sum", np.mean, lambda s: s.max() - s.min(), lambda s: s.nunique()]
    ),
    "one function in a list": lambda df: df.groupby("k")["w"].agg([lambda s: s.max()]),
    "describe": lambda df: df.groupby("k")["w"].describe(),
    "describe floats": lambda df: df.groupby("k")["v"].describe(),
    "tail": lambda df: df.groupby("k").tail(2),
    "tail of one": lambda df: df.groupby("k")["v"].tail(3),
    "tail by text": lambda df: df.groupby("g").tail(2),
    "nth": lambda df: df.groupby("k").nth(1),
    "nth last": lambda df: df.groupby("g")["w"].nth(-2),
    "filter by size": lambda df: df.groupby("k").filter(lambda g: len(g) > 9),
    "filter by mean": lambda df: df.groupby("g").filter(lambda g: g["w"].mean() > 0),
    "filter one": lambda df: df.groupby("g")["w"].filter(lambda s: s.sum() > 0),
    "nlargest": lambda df: df.groupby("k")["w"].nlargest(3),
    "nlargest floats": lambda df: df.groupby("k")["v"].nlargest(3),
    "nsmallest by text": lambda df: df.groupby("g")["v"].nsmallest(2),
    "count down": lambda df: df.groupby("k").cumcount(ascending=False),
    "transform size": lambda df: df.groupby("k")["w"].transform("size"),
    "from the median": lambda df: df.groupby("k")["v"].transform(
        lambda s: (s - s.median()) / (s.quantile(0.75) - s.quantile(0.25))
    ),
    "median of a part": lambda df: (
        df[df["w"] > 0].groupby("k")["v"].transform("median")
    ),
    "different ones of a part": lambda df: (
        df[df["w"] > 0].groupby("k")[["g", "w"]].transform("nunique")
    ),
    "last of a part": lambda df: df[df["w"] > 0].groupby("k").transform("last"),
    "sem": lambda df: df.groupby("k")["v"].sem(),
}


@pytest.mark.parametrize("name", METHODS)
@pytest.mark.parametrize("kind", KINDS)
def test_methods(kind, name):
    _check(METHODS[name], example(kind), planned=kind in ("plain", "missing", "labels"))


# --- what a function may not do ---

SEEN = []
COUNT = 0


def _appends(s):
    SEEN.append(1)
    return s.sum()


def _counts(s):
    global COUNT
    COUNT += 1
    return s.sum() + COUNT


def _random(s):
    return s.sum() + np.random.default_rng(0).integers(0, 9)


@pytest.mark.parametrize("func", [_appends, _counts, _random])
def test_a_function_that_changes_something_runs_in_eager(func):
    global COUNT
    df = example("plain")
    COUNT = 0
    SEEN.clear()
    expected = df.groupby("k")["w"].agg(func)
    seen, COUNT = len(SEEN), 0
    SEEN.clear()
    session, cap = captured_frame(df)
    tm.assert_series_equal(cap.groupby("k")["w"].agg(func).to_pandas(), expected)
    assert session.fallbacks != []
    assert len(SEEN) == seen


def test_a_part_without_rows():
    df = pd.DataFrame({"k": [1, 1, 2, 2], "w": [5, 1, -1, -2], "v": [1.5, 2, 3, 4]})
    for func, planned in [
        (lambda g: g.loc[g["w"] > 0, "w"].max(), True),
        (lambda g: g.loc[g["w"] > 0, "v"].mean(), True),
        (lambda g: g.loc[g["w"] > 0, "w"].sum(), True),
        (lambda g: g.loc[g["w"] > 0, "v"].count(), True),
        # Python's own numbers with Bottleneck, which raise an error
        (
            lambda g: g["w"].sum() / g.loc[g["w"] > 0, "w"].count(),
            not nanops._USE_BOTTLENECK,
        ),
        (lambda g: 6 / len(g[g["w"] > 0]) if len(g[g["w"] > 0]) else 0.0, True),
        # ZeroDivisionError, or IndexError, which eager has to raise
        (lambda g: 6 / len(g[g["w"] > 0]), False),
        (lambda g: g.loc[g["w"] > 0, "w"].iloc[0], False),
    ]:
        _check(lambda df, func=func: df.groupby("k").apply(func), df, planned=planned)


def test_large_integers_of_a_part():
    big = 2**60 + 1
    df = pd.DataFrame({"k": [1, 1, 2], "w": [big, big + 1, 3], "v": [1, 0, 1]})
    for func in (
        lambda g: g.loc[g["v"] > 0, "w"].max(),
        lambda g: g.loc[g["v"] > 0, "w"].iloc[0],
        lambda g: g.loc[g["v"] > -1, "w"].nunique(),
    ):
        _check(lambda df, func=func: df.groupby("k").apply(func), df, planned=False)


# --- random functions ---


class _Writer:
    """Writes the source of a function of a group."""

    def __init__(self, rng):
        self.rng = rng

    def pick(self, *items):
        return items[self.rng.integers(len(items))]

    def rows(self):
        rows = self.pick("g", "g", f"g[{self.test()}]", f"g.loc[{self.test()}]")
        return rows

    def test(self):
        column, bound = self.pick("v", "w"), self.rng.integers(-9, 9)
        test = f"g['{column}'] {self.pick('>', '<=', '!=')} {bound}"
        if self.rng.random() < 0.2:
            return f"({test}) {self.pick('&', '|')} (g['g'] == 'x')"
        return test

    def column(self):
        column = f"{self.rows()}['{self.pick('v', 'w')}']"
        return column + self.pick("", "", "", ".dropna()", ".abs()")

    def value(self, depth=0):
        if depth < 2 and self.rng.random() < 0.35:
            op = self.pick("+", "-", "*", "/")
            return f"({self.value(depth + 1)} {op} {self.value(depth + 1)})"
        if self.rng.random() < 0.15:
            return self.pick("2", "0.5", "1", "-3")
        if self.rng.random() < 0.15:
            return f"len({self.rows()})"
        return self.column() + self.pick(
            *(".sum()", ".mean()", ".min()", ".max()", ".count()", ".median()"),
            *(".std()", ".std(ddof=0)", ".nunique()", ".quantile(0.3)", ".var()"),
            *(".iloc[0]", ".iloc[-1]", ".mode()[0]", ".value_counts().index[0]"),
        )

    def function(self):
        value = self.value()
        if self.rng.random() < 0.3:
            test = f"{self.value()} {self.pick('>', '<', '==')} {self.value()}"
            value = f"{value} if {test} else {self.value()}"
        return f"lambda g: {value}"


@pytest.mark.parametrize("seed", range(int(os.environ.get("CAPTURE_SEEDS", "60"))))
def test_random_filters(seed):
    rng = np.random.default_rng(seed)
    df = example("missing" if seed % 3 == 0 else "plain")
    for _ in range(3):
        writer = _Writer(rng)
        by = writer.pick("k", "g", ["k", "g"])
        source = f"lambda g: {writer.value()} > {rng.integers(-5, 5)}"
        func = eval(source)
        try:
            expected = df.groupby(by).filter(func)
        except (ZeroDivisionError, IndexError, KeyError) as err:
            with pytest.raises(type(err)):
                captured_frame(df)[1].groupby(by).filter(func).to_pandas()
            continue
        got = captured_frame(df)[1].groupby(by).filter(func).to_pandas()
        tm.assert_frame_equal(got, expected, obj=source)


@pytest.mark.parametrize("seed", range(int(os.environ.get("CAPTURE_SEEDS", "60"))))
def test_random_functions(seed):
    rng = np.random.default_rng(seed)
    df = example("missing" if seed % 3 == 0 else "plain")
    by = [["k"], ["g"], ["k", "g"]][seed % 4 % 3]
    by = by if seed % 2 else by[0]
    if seed % 5 == 0:
        df["g"] = df["g"].astype("category").cat.add_categories("none")
    options = {"observed": seed % 10 == 0}
    for _ in range(4):
        source = _Writer(rng).function()
        func = eval(source)
        try:
            expected = df.groupby(by, **options).apply(func)
        except (ZeroDivisionError, IndexError, KeyError) as err:
            with pytest.raises(type(err)):
                captured_frame(df)[1].groupby(by, **options).apply(func).to_pandas()
            continue
        got = captured_frame(df)[1].groupby(by, **options).apply(func)
        got = got.to_pandas() if hasattr(got, "to_pandas") else got
        # whole numbers beside floats: the plan does not look which there are
        tm.assert_series_equal(got, expected, check_dtype=False, obj=source)


@pytest.mark.parametrize("name", ["v", None])
def test_function_that_gives_a_group_or_nothing(name):
    series = pd.Series([1, 2, 3, 4], index=list("abcd"), name=name)
    keys = np.array([1, 1, 2, 2])

    def program(df, _):
        return (
            df["v"]
            .rename(name)
            .groupby(keys)
            .apply(lambda x: None if x.iloc[0] == 3 else x)
        )

    df = series.to_frame("v")
    got, _ = run_captured(program, df, None)
    tm.assert_series_equal(got, program(df, None))


def _spread(s):
    return s.max() - s.min()


@pytest.mark.parametrize(
    "funcs",
    [[np.mean, lambda s: s.max()], [lambda s: s.min()], ["sum", _spread]],
    ids=["one of two", "alone", "named"],
)
def test_names_of_several_functions(funcs):
    df = example("plain")
    got = unwrap(Capture().frame(df).groupby("g")["v"].agg(funcs))
    assert_same(got, df.groupby("g")["v"].agg(funcs))


@pytest.mark.parametrize("dtype", ["bool", "boolean", "bool[pyarrow]"])
@pytest.mark.parametrize(
    "func",
    [
        lambda s: (s > s.mean()).sum(),
        lambda s: s.mean() * 100,
        lambda s: s.sum() / len(s),
        lambda s: s[s].count(),
        lambda s: s.any(),
    ],
)
def test_functions_of_booleans(dtype, func):
    df = example("plain")
    df["b"] = (df["w"] > 0).astype(dtype)

    def program(df):
        return df.groupby("k")["b"].agg(func)

    try:
        expected = program(df)
    except TypeError:
        with pytest.raises(TypeError):
            unwrap(program(Capture().frame(df)))
        return
    assert_same(unwrap(program(Capture().frame(df))), expected)
