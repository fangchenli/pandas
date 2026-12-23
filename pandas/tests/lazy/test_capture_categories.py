"""Categoricals, ``get_dummies`` and ``idxmax``, captured."""

import numpy as np
import pytest

from pandas.errors import Pandas4Warning

import pandas as pd
import pandas._testing as tm
from pandas.lazy.capture import Capture
from pandas.tests.lazy.capture_cases import (
    KINDS,
    assert_same,
    example,
)
from pandas.tests.lazy.test_capture_reshape import _check

ORDER = pd.CategoricalDtype(["z", "x", "other", "y"], ordered=True)


def _categorical(df, dtype="category"):
    return df.assign(c=df["g"].astype(dtype))


CATEGORIES = {
    "of the values": lambda pd_, df: df["g"].astype("category"),
    "given": lambda pd_, df: df["g"].astype(ORDER),
    "only ordered": lambda pd_, df: df["g"].astype(pd.CategoricalDtype(ordered=True)),
    "of numbers": lambda pd_, df: df["k"].astype("category"),
    "in a frame": lambda pd_, df: df.astype({"g": "category", "k": "category"}),
    "a class": lambda pd_, df: df.assign(
        c=pd_.Categorical(df["g"], categories=["y", "x", "z"], ordered=True)
    ),
    "codes": lambda pd_, df: _categorical(df)["c"].cat.codes,
    "categories": lambda pd_, df: list(_categorical(df)["c"].cat.categories),
    "ordered": lambda pd_, df: _categorical(df, ORDER)["c"].cat.ordered,
    "renamed": lambda pd_, df: _categorical(df, ORDER)["c"].cat.rename_categories(
        {"x": "X"}
    ),
    "other order": lambda pd_, df: _categorical(df, ORDER)["c"].cat.reorder_categories(
        ["y", "other", "x", "z"]
    ),
    "not all of them": lambda pd_, df: _categorical(df, ORDER)[
        "c"
    ].cat.reorder_categories(["x"]),
    "set": lambda pd_, df: _categorical(df)["c"].cat.set_categories(["y", "x"]),
    "removed": lambda pd_, df: _categorical(df, ORDER)["c"].cat.remove_categories("x"),
    "unused": lambda pd_, df: (
        _categorical(df, ORDER).loc[lambda d: d["w"] > 40, "c"]
    ).cat.remove_unused_categories(),
    "as text": lambda pd_, df: _categorical(df)["c"].astype(str),
    "then a filter": lambda pd_, df: _categorical(df, ORDER).loc[
        lambda d: d["c"] > "z", ["k", "c"]
    ],
    "then a group-by": lambda pd_, df: (
        _categorical(df, ORDER).groupby("c", observed=False)["w"].sum()
    ),
    "counts": lambda pd_, df: _categorical(df, ORDER)["c"].value_counts(),
    "counts of a part": lambda pd_, df: (
        _categorical(df, ORDER).loc[lambda d: d["w"] > 0, "c"].value_counts()
    ),
    "counts by category": lambda pd_, df: (
        _categorical(df, ORDER).loc[lambda d: d["w"] > 0, "c"].value_counts(sort=False)
    ),
    "shares of a part": lambda pd_, df: (
        _categorical(df, ORDER)
        .loc[lambda d: d["w"] > 0, "c"]
        .value_counts(normalize=True, ascending=True)
    ),
}


@pytest.mark.parametrize("name", CATEGORIES)
@pytest.mark.parametrize("kind", ["plain", "missing", "duplicate labels", "empty"])
def test_categories(kind, name):
    # without a text there are no categories, and eager tells the type
    planned = (kind, name) != ("empty", "as text")
    _check(CATEGORIES[name], example(kind), planned=planned)


@pytest.mark.parametrize("categories", [[1, 2], ["x", "y"]])
def test_text_that_is_no_category(categories):
    dtype = pd.CategoricalDtype(categories)
    df = example("missing")
    with tm.assert_produces_warning(Pandas4Warning, match="not in that dtype"):
        expected = df["g"].astype(dtype)
    with tm.assert_produces_warning(
        Pandas4Warning, match="not in that dtype", check_stacklevel=False
    ):
        got = Capture().frame(df)["g"].astype(dtype)
    assert_same(got.to_pandas(), expected)


@pytest.mark.parametrize("name", CATEGORIES)
@pytest.mark.parametrize("kind", ["masked", "arrow"])
def test_categories_of_other_text(kind, name):
    _check(CATEGORIES[name], example(kind), planned=False)


@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("different", [3, 300])
def test_categories_in_parts(monkeypatch, different, missing):
    monkeypatch.setattr("pandas.lazy.capture.parse._MIN_ROWS_OF_A_PART", 50)
    rng = np.random.default_rng(1)
    text = pd.Series([f"n{i}é" for i in rng.integers(0, different, 1000)], dtype="str")
    if missing:
        text[rng.random(1000) < 0.3] = np.nan
    dtype = pd.CategoricalDtype([f"n{i}é" for i in range(different, -1, -1)])
    session = Capture()
    captured = session.frame(pd.DataFrame({"a": text}))["a"]
    for to in ("category", dtype):
        made = captured.astype(to)
        assert_same(made.to_pandas(), text.astype(to).rename("a"))
        assert_same(
            made.astype(str).to_pandas(), text.astype(to).astype(str).rename("a")
        )
    assert session.fallbacks == []


def test_a_categorical_is_a_real_one():
    pd_ = Capture()
    made = pd_.pandas.Categorical(pd_.frame(example("plain"))["g"])
    assert type(made) is pd.Categorical
    assert isinstance(made, pd_.pandas.Categorical)


def test_no_categories_of_text():
    with pytest.raises(AttributeError, match="cat"):
        Capture().frame(example("plain"))["g"].cat
    assert not hasattr(Capture().frame(example("plain"))["g"], "cat")


DUMMIES = {
    "frame": lambda pd_, df: pd_.get_dummies(df[["w", "g"]]),
    "column": lambda pd_, df: pd_.get_dummies(df["g"]),
    "prefix": lambda pd_, df: pd_.get_dummies(df["g"], prefix="is", prefix_sep="-"),
    "numbers": lambda pd_, df: pd_.get_dummies(df["g"], dtype=int),
    "missing too": lambda pd_, df: pd_.get_dummies(df["g"], dummy_na=True),
    "all but the first": lambda pd_, df: pd_.get_dummies(df[["g"]], drop_first=True),
    "columns": lambda pd_, df: pd_.get_dummies(
        df[["g", "w", "k"]], columns=["k", "g"], prefix={"g": "a", "k": "b"}
    ),
    "missing numbers": lambda pd_, df: pd_.get_dummies(df["k"], "k", dummy_na=True),
    "of a category": lambda pd_, df: pd_.get_dummies(
        _categorical(df, ORDER)[["w", "c"]]
    ),
    "of a category alone": lambda pd_, df: pd_.get_dummies(
        _categorical(df, ORDER)["c"]
    ),
    "then a group-by": lambda pd_, df: (
        pd_.get_dummies(df[["k", "g"]]).groupby("k").sum()
    ),
    "of a part": lambda pd_, df: pd_.get_dummies(df[df["w"] > 0][["g", "w"]]).loc[
        lambda d: d["w"] > 9
    ],
    "beside the rest": lambda pd_, df: pd_.concat(
        [df, pd_.get_dummies(df["g"])], axis=1
    ),
    "too few prefixes": lambda pd_, df: pd_.get_dummies(
        df, columns=["k", "g"], prefix=["a"]
    ),
}


@pytest.mark.parametrize("name", DUMMIES)
@pytest.mark.parametrize("kind", KINDS)
def test_get_dummies(kind, name):
    planned = kind in ("plain", "missing", "labels") and "few" not in name
    _check(DUMMIES[name], example(kind), planned=planned)


@pytest.mark.parametrize(
    "how", [{"sparse": True}, {"columns": ("g",)}, {"columns": ["nothing"]}]
)
def test_dummies_of_eager(how):
    _check(
        lambda pd_, df: pd_.get_dummies(df[["g", "w"]], **how),
        example("plain"),
        planned=False,
    )


def test_dummies_named_like_a_column():
    df = example("plain").assign(g_x=1)
    _check(lambda pd_, df: pd_.get_dummies(df[["g", "g_x"]]), df, planned=False)


PLACES = {
    "labels": lambda pd_, df: df.groupby("k")["v"].idxmax(),
    "rows": lambda pd_, df: df.loc[df.groupby("k")["w"].idxmin()],
    "columns": lambda pd_, df: df.loc[df.groupby(["k", "g"])["v"].idxmax(), ["g", "v"]],
    "one column": lambda pd_, df: df.loc[df.groupby("g")["t"].idxmax(), "w"],
    "then more": lambda pd_, df: (
        df.loc[df.groupby("g")["w"].idxmax()]
        .reset_index(drop=True)
        .assign(x=lambda d: d["w"] * 2)
    ),
    "unsorted": lambda pd_, df: df.loc[df.groupby("k", sort=False)["w"].idxmax()],
    "several": lambda pd_, df: df.groupby("k")[["v", "w"]].idxmax(),
    "labels changed": lambda pd_, df: df.loc[
        df.groupby("k")["w"].idxmax().sort_values()
    ],
}


@pytest.mark.parametrize("name", PLACES)
@pytest.mark.parametrize("filtered", [False, True])
@pytest.mark.parametrize("kind", KINDS)
def test_idxmax(kind, filtered, name):
    def program(pd_, df):
        return PLACES[name](pd_, df[df["w"] > -20] if filtered else df)

    planned = filtered and kind in ("plain", "labels") and name in [*PLACES][:5]
    _check(program, example(kind), planned=planned)


@pytest.mark.parametrize("func", ["idxmax", "idxmin"])
def test_idxmax_of_ties_and_missing_groups(func):
    df = pd.DataFrame(
        {"k": [1, 1, 2, 2, 2, 9], "v": [0.0, -0.0, np.nan, 3, 3, 1], "keep": [1] * 6}
    )

    def program(pd_, df):
        kept = df[df["keep"] > 0]
        return kept.loc[getattr(kept.groupby("k")["v"], func)()]

    _check(program, df)
    df.loc[5, "v"] = np.nan  # a group without a value, for which eager raises
    _check(program, df)
    df.loc[5, "k"] = np.nan
    _check(program, df.assign(k=df["k"]))


def test_rows_of_idxmax_are_one_query():
    session = Capture()
    df = session.frame(example("plain"))
    part = df[df["w"] > -20]
    best = part.loc[part.groupby("k")["w"].idxmax()].reset_index(drop=True)
    assert session.events.total() == 0
    best.to_pandas()
    assert [kind for kind, *_ in session.events.elements()] == ["run"]


def test_labels_changed_in_place_pick_other_rows():
    df = example("plain")
    expected = df[df["w"] > -20]
    labels = expected.groupby("k")["w"].idxmax()
    labels[:] = expected.index[:1][0]
    part = Capture().frame(df)
    part = part[part["w"] > -20]
    mine = part.groupby("k")["w"].idxmax()
    mine[:] = expected.index[:1][0]
    assert_same(part.loc[mine].to_pandas(), expected.loc[labels])
