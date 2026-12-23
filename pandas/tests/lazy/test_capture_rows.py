"""Steps that make something of each row alone, and rows dropped by label."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy.capture import Capture
from pandas.tests.lazy.capture_cases import (
    KINDS,
    example,
)
from pandas.tests.lazy.test_capture_reshape import _check


def _table(df):
    return df.pivot_table("w", "k", "g", aggfunc="sum")


def _shares(table):
    return table.div(table.sum(axis=1), axis=0)


STEPS = {
    "round": lambda pd_, df: df["v"].round(1),
    "round to tens": lambda pd_, df: df["w"].round(-1),
    "round a frame": lambda pd_, df: df[["v", "w"]].round(1),
    "round some columns": lambda pd_, df: df.round({"v": 1}),
    "round after a filter": lambda pd_, df: (
        df[df["w"] > 0].assign(r=lambda d: d["v"].round(1)).groupby("k")["r"].sum()
    ),
    "round means": lambda pd_, df: (
        df.groupby("k")[["v", "w"]].mean().round(2).reset_index()
    ),
    "round a table": lambda pd_, df: _table(df).round(1),
    "to int": lambda pd_, df: df["v"].fillna(1).astype(int),
    "to int with missing ones": lambda pd_, df: df["v"].astype(int),
    "to small int": lambda pd_, df: df["w"].astype("int8"),
    "to int in a frame": lambda pd_, df: df.astype({"v": int}),
    "to int after a filter": lambda pd_, df: df[df["w"] > 0]["v"].astype(int),
    "log1p": lambda pd_, df: np.log1p(df["v"].abs()),
    "log after a filter": lambda pd_, df: (
        df[df["w"] > 0].assign(log=lambda d: np.log(d["w"])).groupby("g")["log"].mean()
    ),
    "exp of a frame": lambda pd_, df: np.exp(df[["v"]]),
    "maximum of two": lambda pd_, df: np.maximum(df["v"], df["w"]),
    "maximum with a value": lambda pd_, df: np.maximum(df["v"], 0),
    "numbers only": lambda pd_, df: df.sum(axis=1, numeric_only=True),
    "a total in a group-by": lambda pd_, df: (
        df.assign(total=df[["v", "w"]].sum(axis=1)).groupby("k")["total"].sum()
    ),
    "a total in a table": lambda pd_, df: _table(df).assign(
        total=lambda table: table.sum(axis="columns")
    ),
    "shares": lambda pd_, df: _shares(df[["v", "w"]]),
    "shares in a table": lambda pd_, df: _shares(_table(df)).round(3),
    "divided by a value": lambda pd_, df: df[["v", "w"]].div(2),
    "without the mean": lambda pd_, df: df[["v"]].sub(df[["v"]].mean()),
    "by month": lambda pd_, df: (
        df.assign(month=df["t"].dt.to_period("M").astype(str))
        .groupby("month")["w"]
        .sum()
    ),
}


@pytest.mark.parametrize("name", STEPS)
@pytest.mark.parametrize("kind", KINDS)
def test_steps(kind, name):
    if (kind, name) == ("arrow", "by month"):
        pytest.skip("eager has no to_period for times of Arrow")
    planned = kind in ("plain", "labels", "duplicate labels")
    _check(STEPS[name], example(kind), planned=planned)


@pytest.mark.parametrize(
    "name", ["sum", "mean", "min", "max", "std", "median", "count", "any", "all"]
)
@pytest.mark.parametrize("kind", KINDS)
def test_totals_of_rows(kind, name):
    _check(
        lambda pd_, df: getattr(df[["v", "w"]], name)(axis=1),
        example(kind),
        planned=kind == "plain",
    )


DROPPED = {
    "of a filter": lambda pd_, df: df.drop(df[df["w"] > 20].index),
    "from a filter": lambda pd_, df: (
        df[df["w"] > 0].drop(df[df["w"] > 30].index).groupby("g")["w"].sum()
    ),
    "one": lambda pd_, df: df.drop(df.index[3]),
    "twice": lambda pd_, df: df.drop(index=[df.index[1], df.index[1]])[["v"]],
    "none": lambda pd_, df: df.drop([]),
    "from groups": lambda pd_, df: df.groupby("k")[["v"]].sum().drop([2, 3]),
    "the rest of a sample": lambda pd_, df: df.drop(df.nlargest(9, "w").index),
}


@pytest.mark.parametrize("name", DROPPED)
@pytest.mark.parametrize("kind", ["plain", "missing", "labels"])
def test_drop_rows(kind, name):
    _check(DROPPED[name], example(kind))


NOT_DROPPED = {
    "a label of no row": lambda pd_, df: df.drop([-5]),
    "of another type": lambda pd_, df: df.drop("zz"),
    "of several rows": lambda pd_, df: df.set_index("g").drop("x"),
    "of a level": lambda pd_, df: df.set_index(["g", "k"]).drop("x"),
    "and a column": lambda pd_, df: df.drop(index=[df.index[0]], columns="v"),
    "a label of no row, ignored": lambda pd_, df: df.drop([-5], errors="ignore"),
}


@pytest.mark.parametrize("name", NOT_DROPPED)
@pytest.mark.parametrize("kind", ["plain", "duplicate labels"])
def test_drop_rows_in_eager(kind, name):
    _check(NOT_DROPPED[name], example(kind), planned=False)


def test_a_cast_fails_at_its_line():
    session = Capture()
    df = session.frame(pd.DataFrame({"x": [1.5, np.nan]}))
    with pytest.raises(pd.errors.IntCastingNaNError, match="non-finite"):
        df["x"].astype(int)


def test_the_plan_goes_on_from_a_step():
    session = Capture()
    df = example("plain")

    def program(df):
        df = df[df["w"] > 0]
        df = df.assign(log=np.log(df["w"]), whole=df["v"].astype(int))
        return df[df["whole"] == 0].groupby("k")["log"].sum()

    tm.assert_series_equal(program(session.frame(df)).to_pandas(), program(df))
    # the rows of the filter once, for both steps, and then the group-by
    assert session.fallbacks == []


ANY_ALL = {
    "a column": lambda df, func: getattr(df["m"], func)(),
    "of no rows": lambda df, func: getattr(df[df["w"] > 99]["w"].notna(), func)(),
    "a test": lambda df, func: getattr(df["m"] > 1, func)(),
    "columns": lambda df, func: getattr(df[["m", "v"]], func)(),
    "groups": lambda df, func: getattr(df.groupby("k")[["m", "v"]], func)(),
    "groups of a test": lambda df, func: (
        df.assign(m=df["m"] > 1).groupby("k").agg(m=("m", func), w=("w", "sum"))
    ),
}


@pytest.mark.parametrize("func", ["any", "all"])
@pytest.mark.parametrize("name", ANY_ALL)
@pytest.mark.parametrize("kind", ["plain", "masked", "arrow"])
def test_any_and_all_of_missing_values(kind, name, func):
    df = example(kind)
    df["m"] = df["v"].where(df["v"] > 99)
    program = ANY_ALL[name]
    if isinstance(program(df, func), (pd.DataFrame, pd.Series)):
        _check(lambda pd_, df: program(df, func), df)
    else:
        assert bool(program(Capture().frame(df), func)) is bool(program(df, func))
