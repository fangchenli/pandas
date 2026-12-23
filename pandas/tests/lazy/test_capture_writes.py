"""What is written to a frame after something was made of it."""

import pytest

import pandas as pd
from pandas.lazy.capture import Capture
from pandas.lazy.capture.base import unwrap
from pandas.tests.lazy.capture_cases import (
    KINDS,
    assert_same,
    example,
)


def _zeros(df, made):
    df["v"] = 0
    return made


# each changes ``df`` between a group-by, bins or a copy and what is asked of it
WRITTEN = {
    "column": lambda df: _zeros(df, df.groupby("g")["v"]).sum(),
    "columns": lambda df: _zeros(df, df.groupby("g")[["v"]]).sum(),
    "frame": lambda df: _zeros(df, df.groupby("g"))["v"].sum(),
    "no column": lambda df: _zeros(df, df.groupby("g")[[]]).sum(),
    "function": lambda df: _zeros(df, df.groupby("g")["v"]).agg(lambda s: s.max()),
    "windows": lambda df: _zeros(df, df.groupby("g")["v"]).cumsum(),
    "eager": lambda df: _zeros(df, df.groupby("g")["v"]).sem(),
    "a new key": lambda df: _zeros(df, df.groupby(df["w"] > 0)["v"]).sum(),
    "rolling": lambda df: _zeros(df, df["v"].rolling(3)).sum(),
}


@pytest.mark.parametrize("name", WRITTEN)
@pytest.mark.parametrize("kind", KINDS)
def test_values_written_after_grouping(kind, name):
    df = example(kind)
    expected = WRITTEN[name](df.copy())
    got = unwrap(WRITTEN[name](Capture().frame(df)))
    assert_same(got, expected)


@pytest.mark.parametrize("ordered", [True, False])
@pytest.mark.parametrize("of", ["resample", "Grouper", "column"])
def test_bins_keep_the_rows_they_were_made_of(of, ordered):
    # eager sees the new values of some bins, if the times were in order
    df = example("plain")
    df = df if ordered else df.sample(frac=1, random_state=0)
    captured = Capture().frame(df)
    if of == "Grouper":
        made = captured.groupby(pd.Grouper(key="t", freq="W"))
    else:
        made = captured.resample("W", on="t")
        made = made["w"] if of == "column" else made
    captured["w"] = 1
    captured["t"] = captured["t"] + pd.Timedelta("30D")
    got = made.sum() if of == "column" else made["w"].sum()
    assert_same(unwrap(got), df.resample("W", on="t")["w"].sum())


@pytest.mark.parametrize(
    "change",
    [
        lambda df: df.dropna(inplace=True),
        lambda df: df.drop(columns="v", inplace=True),
        lambda df: df.rename(columns={"v": "z"}, inplace=True),
    ],
    ids=["rows", "column", "name"],
)
@pytest.mark.filterwarnings("ignore:The inplace keyword")
def test_groups_of_a_column_keep_it(change):
    def program(df):
        made = df.groupby("g")["v"]
        change(df)
        return made.sum(), df

    df = example("missing")
    expected = program(df.copy())
    for got, one in zip(program(Capture().frame(df)), expected, strict=True):
        assert_same(unwrap(got), one)


QUERIED = {
    "query": lambda df, low: df.query("w > @low and k.isin([1, 2])"),
    "keyword": lambda df, low: df.query(expr="w > @low", engine="python"),
    "eval": lambda df, low: df.eval("(w + @low).abs()"),
    "given": lambda df, low: df.query("w > @high", local_dict={"high": low}),
    "assigned": lambda df, low: df.eval("n = w.abs() + @low"),
}


@pytest.mark.parametrize("name", QUERIED)
@pytest.mark.parametrize("kind", ["plain", "labels"])
def test_names_of_the_caller_where_eager_reads_the_text(kind, name):
    df = example(kind)
    session = Capture()
    got = unwrap(QUERIED[name](session.frame(df), 5))
    assert_same(got, QUERIED[name](df, 5))
    assert session.fallbacks


@pytest.mark.parametrize("text", ["w + 1", "w * 2 > 4", "w + k", "-w"])
def test_eval_names_its_result_as_eager_does(text):
    df = example("plain")
    assert_same(unwrap(Capture().frame(df).eval(text)), df.eval(text))
