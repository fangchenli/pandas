"""Categoricals, ``get_dummies`` and ``idxmax``, captured."""

import numpy as np
import pytest

from pandas.errors import Pandas4Warning

import pandas as pd
import pandas._testing as tm
from pandas.lazy.capture import Capture
from pandas.lazy.capture.base import unwrap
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
    monkeypatch.setattr("pandas.lazy.backends.text_reading._MIN_ROWS_OF_A_PART", 50)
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


def _with_bins(kind, of):
    """The example with a categorical ``b`` that the engine does not know."""
    df = example(kind)
    if of == "intervals":
        return df.assign(b=pd.cut(df["w"], [-40, -10, 0, 25, 60]))
    if of == "intervals of times":
        return df.assign(b=pd.cut(df["t"], 3))
    times = df["t"].dt.floor("20D")
    if of == "periods":
        times = times.dt.to_period("M")
    return df.assign(b=times.astype("category"))


BINS = {
    "a filter": lambda pd_, df: df[df["w"] > 0],
    "missing ones": lambda pd_, df: df[df["b"].isna()],
    "observed groups": lambda pd_, df: df.groupby("b", observed=True)["w"].sum(),
    "all groups": lambda pd_, df: (
        df[df["w"] > 20].groupby("b", observed=False)["w"].agg(["sum", "count"])
    ),
    "two keys": lambda pd_, df: df.groupby(["g", "b"], observed=True)["w"].max(),
    "a table": lambda pd_, df: (
        df.groupby(["b", "k"], observed=True)["w"].sum().unstack()
    ),
    "groups as columns": lambda pd_, df: df.groupby("b", observed=True, as_index=False)[
        "w"
    ].sum(),
    "groups filtered": lambda pd_, df: (
        df.groupby("b", observed=True)["w"].sum().loc[lambda s: s > 0].reset_index()
    ),
    "a window": lambda pd_, df: (
        df["w"] - df.groupby("b", observed=True)["w"].transform("max")
    ),
    "a join": lambda pd_, df: df.merge(
        df.groupby("b", observed=True)["w"].max().reset_index(name="most"), on="b"
    ),
    "sorted": lambda pd_, df: df.sort_values("b", ascending=False, kind="stable"),
    "first of each": lambda pd_, df: df.drop_duplicates("b"),
    "counts": lambda pd_, df: df[df["w"] > 0]["b"].value_counts(),
    "stacked": lambda pd_, df: pd_.concat([df, df[df["w"] > 0]]),
    "as an index": lambda pd_, df: df[df["w"] > 0].set_index("b")["w"] * 2,
    "its codes": lambda pd_, df: df["b"].cat.codes,
    "its types": lambda pd_, df: [df.dtypes["b"], df["b"].dtype],
    "equal to itself": lambda pd_, df: df["b"] == df["b"],
}


@pytest.mark.parametrize("name", BINS)
@pytest.mark.parametrize("of", ["intervals", "intervals of times", "times", "periods"])
@pytest.mark.parametrize("kind", ["plain", "missing", "duplicate labels"])
def test_bins(kind, of, name):
    df = _with_bins(kind, of)
    missing_in_index = name == "two keys" and kind == "missing"
    _check(BINS[name], df, planned=not missing_in_index)


OTHER_BINS = {
    "a value": lambda pd_, df: df[df["b"] == df["b"].cat.categories[1]],
    "a number": lambda pd_, df: df["b"] == -(2**62),
    "less than": lambda pd_, df: df["b"] < df["b"].cat.categories[1],
    "one of": lambda pd_, df: df["b"].isin(list(df["b"].cat.categories[:2])),
    "other numbers": lambda pd_, df: df["b"] == df["k"],
    "reversed": lambda pd_, df: (
        df["b"] == df["b"].cat.reorder_categories(list(df["b"].cat.categories[::-1]))
    ),
    "plus": lambda pd_, df: df["b"] + df["b"],
    "times": lambda pd_, df: df["b"] * 2,
    "abs": lambda pd_, df: df["b"].abs(),
    "filled": lambda pd_, df: df["b"].fillna(df["b"].cat.categories[0]),
    "replaced": lambda pd_, df: df["b"].where(df["w"] > 0, df["b"].cat.categories[0]),
    "mapped": lambda pd_, df: df["b"].map(str),
    "of each row": lambda pd_, df: df.apply(lambda row: str(row["b"]), axis=1),
    "as text": lambda pd_, df: df["b"].astype(str),
    "the largest": lambda pd_, df: df["b"].max(),
    "one row": lambda pd_, df: df["b"].iloc[4],
    "other categories": lambda pd_, df: pd_.concat(
        [df["b"], df["b"].cat.remove_categories([df["b"].cat.categories[0]])]
    ),
}


@pytest.mark.parametrize("name", OTHER_BINS)
@pytest.mark.parametrize("of", ["intervals", "periods"])
def test_bins_beside_other_values(of, name):
    # the numbers that stand for the bins must not be seen
    _check(OTHER_BINS[name], _with_bins("plain", of), planned=False)


@pytest.mark.parametrize("func", ["abs", "__add__", "__mul__"])
@pytest.mark.parametrize("key", ["g", "k"])
def test_no_arithmetic_with_categories(key, func):
    df = example("plain").astype({key: "category"})
    args = {"abs": (), "__add__": (df[key],), "__mul__": (2,)}[func]
    _check(lambda pd_, df: getattr(df[key], func)(*args), df)


@pytest.mark.parametrize("name", ["corr", "sum", "mean"])
def test_categories_are_no_numbers(name):
    df = example("plain").astype({"k": "category"})[["k", "v", "w"]]
    df = df.assign(b=pd.cut(df["w"], 3))
    _check(lambda pd_, df: getattr(df, name)(numeric_only=True), df)


def test_bins_of_no_or_of_many_categories():
    times = pd.Series(pd.date_range("2024", periods=10_001, freq="h"))
    many = pd.DataFrame({"b": times.astype("category"), "w": 1})
    none = many.iloc[:0].assign(b=lambda df: df["b"].cat.remove_unused_categories())
    for df in (many, none):
        _check(lambda pd_, df: df[df["w"] > 0], df, planned=False)
        _check(lambda pd_, df: df.set_index("b").reset_index(), df, planned=False)


@pytest.mark.parametrize("dtype", ["category", ORDER])
@pytest.mark.parametrize("keys", ["c", ["k", "c"]])
@pytest.mark.parametrize("func", ["sum", lambda s: s.max() - s.min()])
def test_a_missing_category_is_a_group(dtype, keys, func):
    df = _categorical(example("missing"), dtype)

    def program(df):
        return df.groupby(keys, dropna=False, observed=True)["w"].agg(func)

    assert_same(unwrap(program(Capture().frame(df))), program(df))


WRITES = {
    "fillna": lambda c, w, new: c.fillna(new),
    "where": lambda c, w, new: c.where(w > 0, new),
    "mask": lambda c, w, new: c.mask(w > 0, new),
    "replace": lambda c, w, new: c.replace("x", new),
}


@pytest.mark.parametrize("name", WRITES)
@pytest.mark.parametrize("new", ["y", "none"])
def test_only_categories_are_written(name, new):
    df = _categorical(example("missing"))
    captured = Capture().frame(df)
    if new == "none":
        with pytest.raises(TypeError, match="new category"):
            unwrap(WRITES[name](captured["c"], captured["w"], new))
    else:
        got = unwrap(WRITES[name](captured["c"], captured["w"], new))
        assert_same(got, WRITES[name](df["c"], df["w"], new))


@pytest.mark.parametrize("method", ["upper", "len"])
def test_text_methods_of_categories(method):
    df = _categorical(example("missing"))
    got = unwrap(getattr(Capture().frame(df)["c"].str, method)())
    tm.assert_series_equal(got, getattr(df["c"].str, method)())
