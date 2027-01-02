"""Steps that notebooks often have, in one plan: each equals eager pandas."""

import re

import numpy as np
import pytest

import pandas as pd
from pandas import DataFrame
from pandas.lazy.capture import (
    CaptureError,
    capture,
)
from pandas.lazy.capture.compared import differences


@pytest.fixture
def df():
    rng = np.random.default_rng(3)
    n = 60
    texts = ["Airport x", "a.b", "A,b,c", "", "b", "12", "ß", None]
    return DataFrame(
        {
            "k": rng.integers(0, 5, n),
            "i": rng.integers(-4, 5, n),
            "f": np.where(rng.random(n) < 0.2, np.nan, rng.integers(0, 5, n) / 2),
            "g": rng.random(n),
            "b": rng.random(n) < 0.5,
            "s": rng.choice(np.array(texts, dtype=object), n),
            "d": pd.Timestamp("2020") + pd.to_timedelta(rng.integers(0, 99, n), "D"),
        }
    ).astype({"s": "str"})


def check(code, *tables):
    got = capture(code, *tables).collect()
    want = code(*(table.copy() for table in tables))
    assert differences(want, got) == []
    return got


@pytest.mark.parametrize("periods", [1, 2, -1])
def test_pct_change(df, periods):
    check(lambda df: df.assign(r=df["f"].pct_change(periods)), df)
    check(lambda df: df.assign(r=df["i"].pct_change(periods)), df)
    check(lambda df: df.assign(r=df.groupby("k")["f"].pct_change(periods)), df)
    check(lambda df: df[["f", "g"]].pct_change(periods), df)


@pytest.mark.parametrize(
    "name",
    "add sub mul div truediv floordiv mod rsub radd rmul eq ne lt le gt ge".split(),
)
def test_operators_by_name(df, name):
    check(lambda df: df.assign(r=getattr(df["f"], name)(2)), df)
    check(lambda df: df.assign(r=getattr(df["f"], name)(df["g"])), df)
    check(lambda df: df.assign(r=getattr(df["f"], name)(2, fill_value=1)), df)
    if not name.startswith("r"):
        check(lambda df: getattr(df[["i", "f"]], name)(2), df)
        check(lambda df: getattr(df[["i", "f"]], name)(df["g"], axis=0), df)


def test_operator_on_other_rows(df):
    with pytest.raises(CaptureError, match="other rows"):
        capture(lambda df: df["f"].add(df[df["b"]]["g"]), df)


def test_columns_by_name_and_type(df):
    check(lambda df: df.add_prefix("x_"), df)
    check(lambda df: df.add_suffix("_x"), df)
    check(lambda df: df.filter(["g", "missing", "i"]), df)
    check(lambda df: df.filter(regex="^[a-g]$"), df)
    got = check(lambda df: df.rename(columns={"g": "fg"}).filter(like="f"), df)
    assert [*got.columns] == ["f", "fg"]
    for kind in ("number", "bool", "datetime", ["number", "bool"], "str"):
        check(lambda df, kind=kind: df.select_dtypes(kind), df)
        check(lambda df, kind=kind: df.select_dtypes(exclude=kind), df)


@pytest.mark.parametrize("pattern", ["A", "a.b", "^a|B$"])
@pytest.mark.parametrize(
    "options",
    [
        {"case": False},
        {"na": True},
        {"na": False, "case": False},
        {"case": False, "regex": False},
        {"flags": re.IGNORECASE},
        {"flags": re.IGNORECASE, "regex": False},
    ],
)
def test_contains(df, pattern, options):
    check(lambda df: df.assign(r=df["s"].str.contains(pattern, **options)), df)


def test_contains_refused(df):
    for options in ({"flags": re.MULTILINE}, {"case": False, "pat": "ß"}):
        given = {"pat": "a", **options}
        with pytest.raises(CaptureError, match="contains"):
            capture(lambda df, given=given: df["s"].str.contains(**given), df)


def test_text(df):
    for pattern in (",", "[ab]", "a|b", "."):
        check(lambda df, p=pattern: df.assign(r=df["s"].str.count(p)), df)
    for place in (0, 1, -1, -2, 9, -9):
        check(lambda df, i=place: df.assign(r=df["s"].str[i]), df)
        check(lambda df, i=place: df.assign(r=df["s"].str.get(i)), df)
    for name in "isalnum isalpha isdigit isnumeric isspace islower isupper".split():
        check(lambda df, n=name: df.assign(r=getattr(df["s"].str, n)()), df)
    check(lambda df: df.assign(r=df["s"].str.zfill(4)), df)


@pytest.mark.parametrize("how", ["left", "right", "inner", "outer"])
def test_merge_with_indicator(df, how):
    other = DataFrame({"k": [1, 2, 2, 7], "w": [1.0, 2.0, 3.0, 4.0]})

    def code(df, other):
        return df.merge(other, on="k", how=how, indicator=True)

    check(code, df, other)
    check(lambda df, other: code(df, other)["_merge"].value_counts(), df, other)

    def alone(df, other):
        out = df.merge(other, on="k", how=how, indicator="side")
        return out[out["side"] == "left_only"].drop(columns="side")

    check(alone, df, other)


def test_merge_with_validate(df):
    def code(df, validate):
        sums = df.groupby("k", as_index=False)["g"].sum()
        return df.merge(sums, on="k", validate=validate)

    for validate in ("m:1", "many_to_one", "m:m"):
        query = capture(code, df, validate)
        assert differences(code(df, validate), query.collect()) == []
    with pytest.raises(CaptureError, match="left table are there once"):
        capture(code, df, "1:1")
    with pytest.raises(CaptureError, match="right table are there once"):
        capture(lambda a, b: a.merge(b, on="k", validate="m:1"), df, df)


def test_several_columns_at_once(df):
    def filled(df):
        df[["f", "g"]] = df[["f", "g"]].fillna(0)
        return df

    def turned(df):
        df[["f", "g", "new"]] = df[["g", "f", "i"]]
        return df

    def one_value(df):
        df[["f", "new"]] = 1
        return df

    def where(df):
        df.loc[df["f"] > 1, ["f", "g", "i"]] = np.nan
        return df

    for code in (filled, turned, one_value, where):
        check(code, df)


def test_fill_with_whole_numbers(df):
    check(lambda df: df.assign(r=df["f"].fillna(df["i"])), df)
    check(lambda df: df.assign(r=df.groupby("k")["i"].diff().fillna(df["i"])), df)


@pytest.mark.parametrize("places", [[0.9, 0.1], [0.5], [0.01, 0.999], []])
def test_describe_percentiles(df, places):
    check(lambda df: df["f"].describe(percentiles=places), df)
    check(lambda df: df[["i", "f"]].describe(percentiles=places), df)
