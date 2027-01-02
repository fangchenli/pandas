"""Which queries captured code runs: what is kept, combined or not computed."""

import functools

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy.capture import (
    Session,
    capture,
)
from pandas.lazy.plan import Join
from pandas.tests.lazy.capture_cases import (
    KINDS,
    captured_frame,
    count_queries,
    example,
    example_frames,
    left_the_plan,
    run_captured,
)

# eager's query says that numexpr, where it is installed, cannot read a type
pytestmark = pytest.mark.filterwarnings("ignore:Engine has switched:RuntimeWarning")


@pytest.fixture(params=KINDS)
def frames(request):
    return example_frames(request.param)


def _joins(plan):
    return isinstance(plan, Join) + sum(_joins(child) for child in plan.children())


def test_rows_are_computed_once_for_later_results(monkeypatch):
    from pandas.lazy.frame import LazyDataFrame

    ran = []
    collect = LazyDataFrame.collect

    def spy(self, **kwargs):
        ran.append(_joins(self._plan))
        return collect(self, **kwargs)

    monkeypatch.setattr(LazyDataFrame, "collect", spy)
    other = pd.DataFrame({"k": [0, 1, 2], "name": list("abc")})
    df = example("missing")
    _, cap = captured_frame(df)
    joined = cap.merge(other, on="k")
    expected = df.merge(other, on="k")

    assert joined["w"].sum() == expected["w"].sum()
    assert ran == [1]
    # the second result keeps the joined column it reads
    assert joined["w"].max() == expected["w"].max()
    assert joined["w"].min() == expected["w"].min()
    assert sum(ran) == 2
    # a column not kept so far is added
    assert joined["name"].max() == expected["name"].max()
    tm.assert_frame_equal(joined[["name", "w"]].to_pandas(), expected[["name", "w"]])
    assert sum(ran) == 3


def test_kept_rows_have_their_labels():
    # first two results without the index, then one with it
    df = example("labels")
    _, cap = captured_frame(df)
    part, expected = cap[cap["w"] > 0], df[df["w"] > 0]
    assert part["w"].sum() == part["w"].sum()
    tm.assert_frame_equal(part.to_pandas(), expected)

    df = example("plain")
    other = pd.DataFrame({"k": [0, 1, 2], "name": list("abc")})
    _, cap = captured_frame(df)
    part, expected = cap.merge(other, on="k"), df.merge(other, on="k")
    part, expected = part[part["w"] > 0], expected[expected["w"] > 0]
    assert part["w"].sum() == part["w"].sum()
    tm.assert_frame_equal(part.to_pandas(), expected)
    by = ["w", "t"]
    tm.assert_frame_equal(part.sort_values(by).to_pandas(), expected.sort_values(by))


# --- rows computed once ---


def test_text_in_use_is_computed_once(monkeypatch):
    df = example("plain")
    queries = count_queries(monkeypatch)
    session, cap = captured_frame(df)
    text = cap["g"].str.upper()
    counts = text.value_counts()
    counts.to_pandas()
    text.isna().sum()

    def makes_text(plan):
        return "str_upper" in str(getattr(plan, "exprs", "")) or any(
            makes_text(child) for child in plan.children()
        )

    assert sum(makes_text(query._plan) for query in queries) == 1
    tm.assert_series_equal(text.to_pandas(), df["g"].str.upper())
    assert not session.fallbacks


def test_groups_in_use_are_computed_once(monkeypatch):
    df = example("plain")
    queries = count_queries(monkeypatch)
    _, cap = captured_frame(df)
    sums = cap.groupby("k", as_index=False)["w"].sum()
    top = sums.sort_values("w", kind="stable").head(2)
    assert len(top.to_pandas()) == 2
    n = len(queries)
    sums.to_pandas()
    assert all(not hasattr(q._plan.input, "group_by") for q in queries[n:])
    tm.assert_frame_equal(sums.to_pandas(), df.groupby("k", as_index=False)["w"].sum())


@pytest.mark.parametrize(
    "change", ["none", "missing", "infinite", "tiny", "close", "one value"]
)
def test_corr(change):
    df = example("plain")[["v", "w", "k"]].fillna(1.0)
    left = change in ("infinite", "tiny", "close")
    if change == "missing":
        df.loc[3, "v"] = np.nan
    elif change == "infinite":
        df.loc[3, "v"] = np.inf
    elif change == "tiny":
        df["v"] *= 1e-170
    elif change == "close":
        df["v"] = 1.35951 + (df["k"] > 1) * 7e-16
    elif change == "one value":
        df["v"] = 0.1
    session = Session()
    got = session.frame(df).corr().to_pandas()
    tm.assert_frame_equal(got, df.corr())
    assert left_the_plan(session) == left


# --- what takes no query, or a smaller one ---


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("empty", [False, True])
def test_shares_of_missing_values(kind, empty):
    df = example(kind)
    df = df[:0] if empty else df
    session, cap = captured_frame(df)

    def program(df):
        part = df[df["k"] > 1]
        return [
            *(df.isna().sum(), df.isna().mean(), df.notna().sum(), df.notna().mean()),
            *(part["w"].isna().mean(), part["w"].isna().sum(), part.notna().sum()),
        ]

    for got, expected in zip(program(cap), program(df), strict=True):
        if isinstance(expected, pd.Series):
            tm.assert_series_equal(got.to_pandas(), expected)
        else:
            assert isinstance(got, float) == isinstance(expected, float)
            assert got == expected or (np.isnan(got) and np.isnan(expected))
    assert session.fallbacks == []


@pytest.mark.parametrize("kind", ["plain", "missing", "labels", "masked", "arrow"])
def test_columns_that_are_there_take_no_query(monkeypatch, kind):
    df = example(kind)
    _, cap = captured_frame(df)
    planned = cap[cap["k"] > 0].assign(x=cap["w"] * 2)
    first = planned.to_pandas()

    def refuse(*args, **kwargs):
        raise AssertionError("a query")

    monkeypatch.setattr("pandas.lazy.capture.running.collect", refuse)
    expected = df[df["k"] > 0].assign(x=df["w"] * 2)
    got = planned[["x", "k"]].rename(columns={"x": "y"}).to_pandas()
    tm.assert_frame_equal(got, expected[["x", "k"]].rename(columns={"x": "y"}))
    # writing to one result changes neither the other nor what is kept
    got.iloc[0, 0] = 77
    first.iloc[1, 0] = first.iloc[0, 0]
    tm.assert_series_equal(planned["x"].to_pandas(), expected["x"])
    tm.assert_frame_equal(planned[["x", "k"]].to_pandas(), expected[["x", "k"]])


# --- values computed over the same rows more than once ---


@pytest.mark.parametrize("dtype", ["int64", "int8", "uint64", "float64", "Int64"])
@pytest.mark.parametrize("extreme", [False, True])
def test_shifted_sums(monkeypatch, dtype, extreme):
    values = [100, 120, 3, 27]
    if extreme and dtype in ("int64", "Int64"):
        values = [2**63 - 1, 2**62, -5, 2**63 - 9]
    x = pd.Series(values, dtype=dtype)
    if dtype == "Int64":
        x[2] = pd.NA
    df = pd.DataFrame({"x": x, "k": [1, 0, 1, 1]})
    queries = count_queries(monkeypatch)
    cap = Session()
    frame = cap.frame(df)
    shifts = [0, 1, 7, 120, -3] if dtype != "uint64" else [0, 1, 7]

    def program(d):
        kept = d[d["k"] == 1]["x"]
        with np.errstate(all="ignore"):
            return [
                *((kept + i).sum() for i in shifts),
                *((3 + kept).sum(), (kept - 2).sum(), kept.sum()),
                *((kept + 1.5).sum(), (kept + 1).mean(), (kept + 1).sum()),
            ]

    got = program(frame)
    expected = program(df)
    assert [type(v) for v in got] == [type(v) for v in expected]
    assert got == expected
    assert not cap.fallbacks
    if dtype == "int64":
        assert len(queries) <= 4  # both parts, with + 1.5, mean, rows kept


def test_values_are_kept_by_what_they_compute(monkeypatch):
    df = pd.DataFrame({"x": [1.0, -0.0, np.nan], "b": [True, False, True]})
    queries = count_queries(monkeypatch)
    frame = Session().frame(df)
    for _ in range(3):
        assert frame["x"].sum() == 1.0
        assert frame["x"].count() == 2
        assert frame["x"].max() == 1.0
    assert len(queries) == 3
    # equal in Python, different here
    assert (frame["x"] + 1).sum() == 3.0
    assert (frame["x"] * 0.0).min() == 0.0
    assert np.isinf((1 / (frame["b"] * 0.0)).max())
    assert np.isinf((1 / (frame["b"] * -0.0)).min())
    assert (1 / (frame["b"] * -0.0)).min() < 0
    # the column of that name holds something else now
    frame["x"] = frame["x"] * 2
    assert frame["x"].sum() == 2.0
    assert frame[frame["b"]]["x"].sum() == 2.0
    assert frame[~frame["b"]]["x"].sum() == 0.0


def test_values_of_a_changed_source():
    df = pd.DataFrame({"x": [1, 2]})
    frame = Session().frame(df)
    assert frame["x"].sum() == 3
    df.loc[0, "x"] = 10
    assert frame["x"].sum() == 3
    frame.loc[frame["x"] == 1, "x"] = 5
    assert frame["x"].sum() == 7


def test_membership_values_are_not_confused():
    df = pd.DataFrame({"x": np.arange(3000)})
    frame = Session().frame(df)
    one, two = list(range(2000)), [*range(1000), -1, *range(1001, 2000)]
    assert frame["x"].isin(one).sum() == 2000
    assert frame["x"].isin(two).sum() == 1999


@pytest.mark.parametrize("unique", [True, False])
@pytest.mark.parametrize("by", ["f", "v"])
def test_top_of_groups_told_apart_by_the_first_key(monkeypatch, unique, by):
    from pandas.lazy.capture import top_rows

    monkeypatch.setattr(top_rows, "_MIN_GROUPS_TO_RANK", 0)
    rng = np.random.default_rng(0)
    n = 500
    df = pd.DataFrame(
        {
            "a": rng.permutation(n) if unique else rng.integers(0, 9, n),
            "b": rng.permutation(n) / 7,
            "c": pd.Categorical(rng.choice(list("xyz"), n)),
            "v": rng.integers(0, 4, n),
            "f": np.where(rng.random(n) < 0.99, np.nan, rng.random(n)),
        }
    )
    placed = []
    original = top_rows.Resorted.top
    monkeypatch.setattr(
        top_rows.Resorted,
        "top",
        lambda *args: placed.append(original(*args)) or placed[-1],
    )

    def program(df, _, n):
        out = df.groupby(["a", "b", "c"], as_index=False, observed=True)
        return out.agg(t=(by, "max")).sort_values("t", kind="stable").head(n)

    for n in (1, 3, 4, 5, 6, 7, 20, 60):
        got, session = run_captured(functools.partial(program, n=n), df, None)
        tm.assert_frame_equal(got, program(df, None, n), check_dtype=False)
        assert not session.fallbacks
        assert (placed.pop() is not None) == unique


def test_groups_too_few_to_rank_are_computed_once(monkeypatch):
    df = pd.DataFrame({"a": [3, 1, 3, 2], "v": [1, 2, 3, 4]})
    queries = count_queries(monkeypatch)

    def program(d):
        sizes = d.groupby("a").size().reset_index(name="n")
        return sizes.sort_values("n", ascending=False, kind="stable").head(2)

    got = program(Session().frame(df)).to_pandas()
    tm.assert_frame_equal(got, program(df))
    grouped = [q for q in queries if "Aggregate" in q.explain()]
    assert len(grouped) == 1


@pytest.mark.parametrize("inclusive", ["both", "neither", "left", "right"])
@pytest.mark.parametrize("dtype", ["int64", "float64", "Int64", "int64[pyarrow]"])
def test_between(inclusive, dtype):
    x = pd.Series([1, 2, 3, 4, 5], dtype=dtype)
    if dtype != "int64":
        x[3] = pd.NA if dtype != "float64" else np.nan
    df = pd.DataFrame({"x": x})
    cap = Session()
    got = cap.frame(df)["x"].between(2, 4, inclusive=inclusive)
    expected = df["x"].between(2, 4, inclusive=inclusive)
    assert not cap.fallbacks
    tm.assert_series_equal(got.to_pandas(), expected)
    with pytest.raises(ValueError, match="Inclusive has to be"):
        cap.frame(df)["x"].between(2, 4, inclusive="no")


def test_merges_select_plain_columns():
    # the optimizer lifts these above the next join, but not aliases
    from pandas.lazy.ir import FieldRef
    from pandas.lazy.plan import Project

    cap = Session()
    a = cap.frame(pd.DataFrame({"k": [1, 2], "s": [1, 2]}))
    b = cap.frame(pd.DataFrame({"k": [1, 2], "o": [1, 2]}))
    c = cap.frame(pd.DataFrame({"o": [1, 2], "p": [1.0, 2.0]}))
    out = a.merge(b, on="k")[["o", "s"]].merge(c, on="o")
    selection = out._rows.plain._plan.left
    assert isinstance(selection, Project)
    assert all(isinstance(expr._ir, FieldRef) for expr in selection.exprs)
    expected = pd.DataFrame({"o": [1, 2], "s": [1, 2], "p": [1.0, 2.0]})
    tm.assert_frame_equal(out.to_pandas(), expected)


@pytest.mark.parametrize("inverted", [False, True])
@pytest.mark.parametrize("missing", [False, True])
def test_isin_a_column_of_the_same_name(inverted, missing):
    a = pd.DataFrame({"k": [1.0, 2.0, 3.0, 2.0], "v": [1, 2, 3, 4]})
    b = pd.DataFrame({"k": [2.0, np.nan if missing else 5.0, 2.0], "v": [9, 8, 7]})

    def program(a, b):
        test = a["k"].isin(b["k"])
        kept = a[~test if inverted else test]
        own = a[a["v"].isin(a[a["k"] == 2.0]["v"])]
        flagged = a.assign(flag=test, v=a["v"] + 1)
        return kept, own, flagged

    cap = Session()
    got = program(cap.frame(a), cap.frame(b))
    for left, right in zip(got, program(a, b), strict=True):
        tm.assert_frame_equal(left.to_pandas(), right)
    # missing floats match each other in eager and in no join
    assert bool(cap.fallbacks) == missing


# --- totals that follow each other, computed together ---


def _totals_in_one_statement(df):
    return [df["w"].sum(), df["v"].mean(), df["w"].max(), len(df)]


def _totals_in_lines(df):
    a = df["w"].sum()
    b = (df["v"] * 2 - 1).max()
    share = (df["w"] > 0).mean()
    return a, b, share, len(df), df.k.nunique()


def _length_first(df):
    n = len(df)
    return n, df["w"].min(), 100 * df["w"].sum()


def _totals_of_columns(df):
    w, v = df["w"], df["v"]
    factor = 3
    result = {"w": w.sum(), "v": (factor * v).sum()}
    result["max"] = v.max()
    return list(result.values())


@pytest.mark.parametrize(
    "func",
    [_totals_in_one_statement, _totals_in_lines, _length_first, _totals_of_columns],
)
@pytest.mark.parametrize("filtered", [True, False])
def test_totals_run_as_one_query(monkeypatch, frames, func, filtered):
    df, _ = frames
    expected = func(df[df["w"] > -20] if filtered else df)
    session, cap = captured_frame(df)
    part = cap[cap["w"] > -20] if filtered else cap
    queries = count_queries(monkeypatch)
    got = func(part)
    assert len(queries) == 1
    assert session.fallbacks == []
    for a, b in zip(got, expected, strict=True):
        assert not type(a).__module__.startswith("pandas.lazy.capture")
        if pd.isna(b):
            assert pd.isna(a)
        else:
            tm.assert_almost_equal(a, b)


def _name_assigned_in_between(df):
    a = df["w"].sum()
    df = df[df["w"] > 0]
    return a, df["w"].max()


def _branch_in_between(df):
    a = df["w"].sum()
    if a != a + 1:
        return a, 0
    return a, df["v"].max()


def _total_that_fails(df):
    a = df["w"].sum()
    try:
        df["g"].mean()
    except TypeError:
        return a, 1
    return a, 2


def _own_len(df):
    len = lambda x: 7
    return df["w"].sum(), len(df)


@pytest.mark.parametrize(
    "func",
    [_name_assigned_in_between, _branch_in_between, _total_that_fails, _own_len],
)
def test_code_that_looks_like_more_totals(func):
    df = example("plain")
    assert func(captured_frame(df)[1]) == func(df)


def test_totals_without_source():
    code = "def func(df):\n    return df['w'].sum(), df['v'].max()"
    names = {}
    exec(code, names)  # noqa: S102
    df = example("plain")
    assert names["func"](captured_frame(df)[1]) == names["func"](df)


def test_looking_ahead_records_no_fallback():
    # a total that is never asked for must leave no trace, unsupported or not
    session, cap = captured_frame(example("plain"))
    with pytest.raises(ZeroDivisionError):
        a = cap["w"].sum()
        a = a / a - 1 / 0
        cap["g"].mean()
    assert session.fallbacks == []


@pytest.mark.parametrize("storage", ["datetime64[us, UTC]", "timestamp[us, UTC]"])
def test_places_among_times_with_a_zone(storage):
    from pandas.lazy.capture.top_rows import _integers

    if storage.startswith("timestamp"):
        pa = pytest.importorskip("pyarrow")
        dtype = pd.ArrowDtype(pa.timestamp("us", "UTC"))
    else:
        dtype = storage
    times = pd.Series(pd.to_datetime(["1970-01-01", "1970-01-02"], utc=True))
    out = _integers(times.astype(dtype))
    tm.assert_numpy_array_equal(out, np.array([0, 86_400_000_000]))


# --- the top rows of a group-by, labelled without sorting the groups ---


def _groups_frame(rng, storage):
    n = 400
    df = pd.DataFrame(
        {
            "i": rng.integers(-9, 9, n) * 10**17,
            "s": rng.choice(["", "a", "B", "ab", "é", "z\x00", "日本", "~"], n),
            "t": pd.Timestamp("2020-01-01")
            + pd.to_timedelta(rng.integers(0, 9, n), "h"),
            "f": rng.integers(-3, 3, n) / 2,
            "v": rng.integers(0, 3, n),
            "w": np.where(rng.random(n) < 0.8, np.nan, rng.integers(0, 3, n)),
        }
    )
    df["z"] = df["t"].dt.tz_localize("Asia/Tokyo")
    df["c"] = df["s"].astype(pd.CategoricalDtype(sorted(set(df["s"]))[::-1]))
    if storage == "numpy":
        return df
    return df.convert_dtypes(dtype_backend=storage)


_TOPS = {
    "head": lambda g: g.sort_values("n", ascending=False, kind="stable").head(7),
    "ascending": lambda g: g.sort_values("n", kind="stable").head(12),
    "offset": lambda g: g.sort_values("n", kind="stable").iloc[5:9],
    "past the end": lambda g: g.sort_values("n", kind="stable").iloc[100000:100009],
    "none": lambda g: g.sort_values("n", kind="stable").head(0),
    "two columns": lambda g: g.sort_values(
        ["n", "m"], ascending=[False, True], kind="stable"
    ).head(9),
    "missing values": lambda g: g.sort_values("d", kind="stable").head(60),
    "nlargest": lambda g: g.nlargest(6, "n"),
    "columns after": lambda g: (
        g.sort_values("n", kind="stable").head(9).assign(x=lambda d: d["n"] * 2)
    ),
    "columns before": lambda g: (
        g.assign(x=g["n"] > 4).sort_values(["x", "m"], kind="stable").head(9)[["x"]]
    ),
    "running total before": lambda g: (
        g.assign(x=g["n"].cumsum()).sort_values("m", kind="stable").head(9)
    ),
    "running total between": lambda g: (
        g.sort_values("m", kind="stable").assign(x=lambda d: d["n"].cumsum()).head(9)
    ),
    "filter before": lambda g: g[g["n"] > 2].sort_values("m", kind="stable").head(9),
    "labels to a column": lambda g: (
        g.sort_values("n", kind="stable").head(9).reset_index()
    ),
    "used twice": lambda g: _top_used_twice(g),
}


def _top_used_twice(g):
    top = g.sort_values("n", ascending=False, kind="stable").head(9)
    return pd.DataFrame({"sum": [top["n"].sum(), len(top), len(top[top["m"] > 1])]})


@pytest.mark.parametrize("keys", ["i", "s", "t", "z", "f", "c", "is", "sti", "fsi"])
@pytest.mark.parametrize("storage", ["numpy", "numpy_nullable", "pyarrow"])
@pytest.mark.parametrize("top", _TOPS)
@pytest.mark.parametrize("few", [0, 10_000])
def test_top_of_groups(monkeypatch, keys, storage, top, few):
    from pandas.lazy.capture import top_rows

    monkeypatch.setattr(top_rows, "_MIN_GROUPS_TO_RANK", 0)
    monkeypatch.setattr(top_rows, "_FEW_ROWS", few)
    placed = []
    original = top_rows.Resorted.top

    def spy(self, *args):
        out = original(self, *args)
        placed.append(out is not None)
        return out

    monkeypatch.setattr(top_rows.Resorted, "top", spy)
    df = _groups_frame(np.random.default_rng(len(keys)), storage)

    def program(df, _, as_index=False):
        groups = df.groupby(list(keys), as_index=as_index).agg(
            n=("v", "sum"), m=("v", "max"), d=("w", "max")
        )
        return _TOPS[top](groups)

    got, session = run_captured(program, df, None)
    tm.assert_frame_equal(got, program(df, None), check_dtype=False)
    if top in ("head", "offset", "nlargest", "two columns", "columns after"):
        # floats, categories and pandas' own time zone type have to come after
        # keys that tell the groups apart, or else the sort is kept
        kept_sorted = "fc" if storage == "pyarrow" else "fcz"
        assert placed == [not set(keys) & set(kept_sorted)]
    if top.startswith("running total"):
        assert True not in placed

    # keys as labels: no numbers to find, one sort all the same
    got, session = run_captured(lambda *args: program(*args, as_index=True), df, None)
    tm.assert_frame_equal(got, program(df, None, as_index=True), check_dtype=False)


@pytest.mark.parametrize("kind", KINDS)
def test_results_numbered_anew(kind):
    df = example(kind).rename_axis(None)
    dated = df.set_axis(pd.date_range("2020", periods=len(df)))
    named = df.rename_axis("row")

    def program(df, dated, named):
        some = df[df["w"] > 0]
        return {
            "rows": some,
            "column": some["w"],
            "sorted": [df.sort_values("w", ascending=False, kind="stable").head(3)],
            "numbered": df.head(3),
            "alone": (some[["k"]].tail(2), len(some)),
            # labels that are data stay
            "keys": df.groupby("k")["w"].sum(),
            "both": df.groupby(["k", "g"], observed=True)["w"].sum(),
            "totals": df[["w", "k"]].sum(),
            "dates": dated[dated["w"] > 0],
            "named": named[named["w"] > 0],
        }

    got = Session(ignore_index=True).run(program, df, dated, named)
    expected = program(df, dated, named)
    for name in ("rows", "column", "numbered"):
        expected[name] = expected[name].reset_index(drop=True)
    expected["sorted"][0] = expected["sorted"][0].reset_index(drop=True)
    alone, n = expected["alone"]
    expected["alone"] = alone.reset_index(drop=True), n
    assert got.pop("alone")[1] == expected.pop("alone")[1]
    (one,), (other,) = got.pop("sorted"), expected.pop("sorted")
    tm.assert_frame_equal(one, other, check_dtype=False)
    for name, value in expected.items():
        tm.assert_equal(got[name], value, check_dtype=False, check_freq=False)


def test_no_query_looks_for_labels_that_are_ignored(monkeypatch):
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"a": rng.integers(0, 40_000, 90_000), "v": 1})

    def program(df):
        sizes = df.groupby("a").size().reset_index(name="n")
        return sizes.sort_values("n", ascending=False, kind="stable").head(10)

    queries = count_queries(monkeypatch)
    got = Session(ignore_index=True).run(program, df)
    assert len(queries) == 1
    tm.assert_frame_equal(got, program(df).reset_index(drop=True))
    # the result itself keeps them, for whoever asks without the option
    top = program(Session().frame(df))
    tm.assert_frame_equal(top.to_pandas(ignore_index=True), got)
    tm.assert_frame_equal(top.to_pandas(), program(df))
    tm.assert_frame_equal(top.to_pandas(ignore_index=True), got)
