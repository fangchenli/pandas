"""Functions given to ``map`` and ``apply``, and text split into parts."""

import math
import re

import numpy as np
import pytest

from pandas.compat import PY314

import pandas as pd
import pandas._testing as tm
from pandas.lazy.capture import Session

pytestmark = pytest.mark.filterwarnings("ignore:.*encountered:RuntimeWarning")

FACTOR = 3
CODES = {1: "one", 2: "two"}
NUMBERS = {"a": 10, "b": 20}
CHOSEN = {1, 3, 5}
seen = []


@pytest.fixture
def df():
    rng = np.random.default_rng(3)
    n = 200
    return pd.DataFrame(
        {
            "i": rng.integers(-20, 20, n),
            "j": rng.integers(1, 9, n),
            "f": rng.normal(size=n) * 50,
            "gaps": np.where(rng.random(n) < 0.2, np.nan, rng.integers(-5, 5, n) / 2),
            "text": rng.choice(["ab@x.com", "Cd", "e f", " zz ", "b", ""], n),
            "letter": pd.Series(rng.choice(["a", "b"], n)).where(rng.random(n) > 0.2),
            "flag": rng.random(n) < 0.5,
            "day": pd.Timestamp("2020-01-01")
            + pd.to_timedelta(rng.integers(0, 900, n), unit="D"),
            "small": rng.integers(0, 9, n).astype("int16"),
        },
        index=rng.permutation(n),
    )


def check(run, df, planned=True):
    """``run`` gives the same captured; ``planned``: without eager pandas."""
    expected = run(df.copy())
    session = Session()
    result = run(session.frame(df.copy())).to_pandas()
    if isinstance(expected, pd.DataFrame):
        tm.assert_frame_equal(result, expected, check_exact=True)
    else:
        tm.assert_series_equal(result, expected, check_exact=True)
    assert (not session.fallbacks) == planned, session.report()


def grade(x):
    if x > 10:
        return "a"
    elif x > 0:
        return "b"
    return "c"


def inverse(x):
    try:
        return 1 / x
    except ZeroDivisionError:
        return 0.0


def summed(x):
    out = 0
    for i in range(3):
        out += x * i
    return out


def positive(x):
    if x > 0:
        return x


def tripled(x):
    return x * FACTOR


def shout(x):
    try:
        return x.upper() + "!"
    except AttributeError:
        return "?"


def double_length(x):
    if not isinstance(x, str):
        return -1
    return len(x) * 2


def remembered(x):
    seen.append(x)
    return x


def too_large(x):
    if x > 1000:
        raise ValueError("too large")
    return x + 1


def many_ways(x):
    for i in range(100):
        if x == i:
            return i
    return -1


@pytest.mark.parametrize(
    "column, func",
    [
        *(("i", func) for func in (grade, inverse, summed, positive, tripled, abs)),
        ("i", too_large),
        ("i", float),
        ("i", lambda x: tripled(x) + 1),
        ("i", lambda x: 3 - x // 4 + x % 7),
        ("i", lambda x: 7 // x if x else 0),
        ("i", lambda x: max(x, 3) - min(x, 0, -3)),
        ("i", lambda x: x in (1, 2, 3)),
        ("i", lambda x: x in {1, 2, 3}),
        ("i", lambda x: x in CHOSEN),
        ("i", lambda x: CODES.get(x, "many")),
        ("i", lambda x: 0 < x < 5),
        ("i", lambda x: not x),
        ("i", lambda x: x and 5),
        pytest.param(
            "i",
            lambda x: any(x == i for i in (1, 2)),
            marks=pytest.mark.skipif(PY314, reason="any() is a loop in its bytecode"),
        ),
        ("i", lambda x: 0 if x < 0 else x * 0.5),
        ("i", lambda x: int(x / 3) + round(x / 7, 2)),
        ("i", lambda x: isinstance(x, int)),
        ("i", lambda x: isinstance(x, (float, str))),
        ("i", lambda x: math.sqrt(x) if x >= 0 else np.nan),
        ("i", lambda x: "a" if x is None else "b"),
        ("i", lambda x: x**2),
        ("f", round),
        ("f", int),
        ("f", lambda x: round(x * 1.1, 1)),
        *((name, lambda x: x // 3 + x % 3) for name in ("f", "gaps")),
        *((name, grade) for name in ("f", "gaps", "small")),
        ("gaps", lambda x: 0 if pd.isna(x) else x),
        ("gaps", lambda x: int(x) if x == x else -1),
        ("gaps", lambda x: x if pd.notnull(x) and x > 0 else None),
        ("gaps", lambda x: 1 if x else 0),
        ("gaps", lambda x: np.isnan(x) or math.isnan(x)),
        ("text", len),
        ("text", str.upper),
        ("text", lambda x: x.title().strip()),
        ("text", lambda x: "@" in x or x.startswith("C")),
        ("text", lambda x: x.replace("b", "Z")[:2]),
        ("text", lambda x: x[-1] if len(x) > 0 else "none"),
        ("text", lambda x: x + "/" + x),
        ("text", bool),
        ("letter", shout),
        ("letter", double_length),
        ("letter", lambda x: NUMBERS[x] if x in NUMBERS else 0),
        ("letter", lambda x: x == "a"),
        ("letter", lambda x: x != "a"),
        ("letter", lambda x: "" if pd.isna(x) else x),
        ("flag", lambda x: "y" if x else "n"),
        ("flag", int),
        ("day", lambda x: x.year * 100 + x.month),
        ("day", lambda x: "end" if x.weekday() >= 5 else "week"),
        ("day", lambda x: x > pd.Timestamp("2021-01-01")),
        ("small", lambda x: x * 10_000),
    ],
)
def test_map_planned(df, column, func):
    check(lambda df: df[column].map(func), df)


@pytest.mark.parametrize(
    "column, func",
    [
        ("i", remembered),
        ("i", many_ways),
        ("i", str),
        ("i", lambda x: x * 10**18),  # beyond 64 bits
        ("i", lambda x: True if x > 0 else 0),
        ("i", lambda x: f"{x}"),
        ("i", lambda x: type(x) is int),
        ("i", lambda x: [x]),
        ("i", lambda x: (x > 0, x, -x)),
        ("f", lambda x: x is np.nan),
        ("f", np.log),
        ("text", lambda x: x.split("@")[0]),
        ("flag", lambda x: x + 1),
        ("flag", lambda x: ~x),
        ("day", lambda x: x.date()),
    ],
)
def test_map_in_eager(df, column, func):
    check(lambda df: df[column].map(func), df, planned=False)


@pytest.mark.parametrize(
    "column, func, error",
    [
        ("i", lambda x: 1 / x, ZeroDivisionError),
        ("gaps", int, ValueError),
        ("letter", str.upper, TypeError),
        ("letter", lambda x: x.upper(), AttributeError),
        ("text", lambda x: x[0], IndexError),
        ("i", lambda x: CODES[x], KeyError),
    ],
)
def test_map_raises(df, column, func, error):
    captured = Session().frame(df)
    for frame in (df, captured):
        with pytest.raises(error):
            frame[column].map(func)


def test_function_runs_as_often_as_in_eager(df):
    seen.clear()
    Session().frame(df)["i"].map(remembered)
    assert seen == df["i"].tolist()


def test_map_options(df):
    check(lambda df: df["letter"].map(str.upper, na_action="ignore"), df)
    check(lambda df: df["letter"].map(len, na_action="ignore"), df)
    check(lambda df: df["i"].apply(lambda x, a, b=1: x * a + b, args=(3,), b=5), df)


def test_text_of_other_letters():
    # Python and Arrow differ in how they change such text
    df = pd.DataFrame({"t": ["STRASSE", "\u0130x", "\x1cb"]})
    check(lambda df: df["t"].map(lambda x: x.lower().strip()), df, planned=False)


ROWS = [
    lambda row: row["i"] * 2 if row["j"] > 2 else row["i"],
    lambda row: row.i + row.j,
    lambda row: row["i"] / row["j"],
    lambda row: max(row["i"], row["j"]),
    lambda row: round(row["i"] / row["j"], 2),
    lambda row: isinstance(row["i"], int),
]
FLOATS = [
    *ROWS,
    lambda row: row["f"] * row["gaps"] if not pd.isna(row["gaps"]) else row["i"],
    lambda row: row["f"] / row["gaps"],
    lambda row: round(row["gaps"] * 1.5, 1),
    lambda row: ~(row["f"] > 1),
    lambda row: np.nan if row.i > 0 else row.f,
]
MIXED = [
    *ROWS[:4],
    lambda row: row["text"] if row["flag"] else "no",
    lambda row: row["text"].upper() if row["i"] > 0 else None,
    lambda row: row["letter"] == row["text"],
    lambda row: row.day.year - 2000 + row["i"],
    lambda row: len(row["text"]) * row["i"],
    lambda row: row["flag"] and row["i"] > 0,
]


@pytest.mark.parametrize(
    "columns, func",
    [
        *((["i", "j"], func) for func in ROWS),
        *((["i", "j", "f", "gaps"], func) for func in FLOATS),
        *((None, func) for func in MIXED),
    ],
)
def test_apply_to_rows(df, columns, func):
    df = df if columns is None else df[columns]
    check(lambda df: df.apply(func, axis=1), df)


@pytest.mark.parametrize(
    "func",
    [
        lambda row: row.sum(),
        lambda row: row.name,
        lambda row: row,
        lambda row: row["i"] * 2**61,
    ],
)
def test_apply_to_rows_in_eager(df, func):
    check(lambda df: df.apply(func, axis=1), df[["i", "j"]], planned=False)


def test_apply_to_no_rows(df):
    # eager gives the frame itself for a function that fails without values
    check(lambda df: df.apply(lambda row: row["i"] / 2, axis=1), df[:0], planned=False)


@pytest.mark.parametrize(
    "func",
    [
        lambda column: column.max() - column.min(),
        lambda column: column / column.sum(),
        lambda column: column.fillna(0),
        lambda column: column.isna().sum(),
    ],
)
def test_apply_to_columns(df, func):
    run = lambda df: df[["i", "j", "gaps"]].apply(func)
    expected = run(df)
    result = run(Session().frame(df)).to_pandas()
    tm.assert_equal(result, expected)


@pytest.fixture
def text():
    rng = np.random.default_rng(1)
    values = [
        "2020-01-05T10",
        "a-b",
        "",
        "-",
        "x",
        "--y--",
        "é-ü",
        "q\n",
        "f-12",
        "a.b",
    ]
    column = pd.Series(rng.choice(values, 300)).where(rng.random(300) > 0.1)
    other = column.sample(frac=1, random_state=1).to_numpy()
    return pd.DataFrame({"t": column, "u": other, "k": rng.integers(0, 5, 300)})


@pytest.mark.parametrize(
    "run",
    [
        lambda df: df["t"].str.split("-", expand=True),
        lambda df: df["t"].str.split("-", n=1, expand=True),
        lambda df: df["t"].str.split("--", expand=True),
        lambda df: df["t"].str.split(".", expand=True),
        lambda df: df[df["k"] > 1]["t"].str.split("-", expand=True)[0].fillna("?"),
        lambda df: df.assign(a=df["t"].str.split("-").str[0]).groupby("a")["k"].sum(),
        lambda df: df["t"].str.extract(r"([a-z]+)-(\d+)"),
        lambda df: df["t"].str.extract(r"(?P<word>[a-z]+)-(?P<number>\d+)"),
        lambda df: df["t"].str.extract(r"(?P<word>[a-z]+)", expand=False),
        lambda df: df["t"].str.extract(r"(\w)$"),
        lambda df: df["t"].str.extract(r"(?:x|y)([(-])"),
        lambda df: df["t"].str.extract(r"((\d)\d)"),
        lambda df: df["t"].str.cat(df["u"]),
        lambda df: df["t"].str.cat([df["u"], df["t"]], sep="/"),
        lambda df: df["t"].str.cat(df["u"], sep="/", na_rep="?"),
    ],
)
def test_parts_of_text(text, run):
    check(run, text)


@pytest.mark.parametrize(
    "run",
    [
        lambda df: df["t"].str.split(expand=True),
        lambda df: df["t"].str.split(r"-\d", expand=True),
        lambda df: df["t"].str.split("|", regex=True).str[0],
        lambda df: df["t"].str.split("-").str[0:1],
        lambda df: df["t"].str.split("-"),
        lambda df: df["t"].str.split("-").explode(),
        # a group without a part in the match is missing
        lambda df: df["t"].str.extract(r"([a-z])?(\d)"),
        lambda df: df["t"].str.extract(r"(a)|(b)"),
        lambda df: df["t"].str.extract(r"([A-Z])", flags=re.I),
        lambda df: df["t"].str.cat(df[df["k"] > 2]["u"], sep="-"),
    ],
)
def test_parts_of_text_in_eager(text, run):
    check(run, text, planned=False)


@pytest.mark.parametrize("at", [0, 1, -1, -2, 9])
def test_one_part_of_text(text, at):
    session = Session()
    result = session.frame(text)["t"].str.split("-").str[at].to_pandas()
    # eager gives objects, or floats if every value is missing
    expected = text["t"].str.split("-").str[at].astype("str")
    tm.assert_series_equal(result, expected)
    assert not session.fallbacks
