"""Group-bys in captured code: keys, categories, windows, bins and functions."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy.capture import (
    Session,
    capture,
)
from pandas.lazy.capture.base import unwrap
from pandas.tests.lazy.capture_cases import (
    KINDS,
    assert_same,
    captured_frame,
    count_queries,
    example,
    example_frames,
    left_the_plan,
    run_captured,
    timed,
)

# eager's query says that numexpr, where it is installed, cannot read a type
pytestmark = pytest.mark.filterwarnings("ignore:Engine has switched:RuntimeWarning")


@pytest.fixture(params=KINDS)
def frames(request):
    return example_frames(request.param)


@pytest.mark.parametrize("sort", [True, False])
@pytest.mark.parametrize("observed", [True, False])
def test_group_by_category(sort, observed):
    df = example("missing")
    df["g"] = df["g"].astype(pd.CategoricalDtype(["z", "unused", "x", "y"]))

    def program(df, _):
        return df.groupby(["g"], sort=sort, observed=observed)["w"].max()

    got, session = run_captured(program, df, None)
    tm.assert_series_equal(got, program(df, None))
    # unsorted, eager puts the categories without a row last
    assert bool(session.fallbacks) == (not observed and not sort)


_OF_CATEGORIES = {
    "one": lambda df: df.groupby("g", observed=False).agg(
        **{f: ("w", f) for f in ["sum", "count", "min", "mean", "nunique", "prod"]},
        first=("t", "first"),
        text=("s", "max"),
        total=("v", "sum"),
        large=("w", "median"),
    ),
    "whole numbers past a float": lambda df: (
        df.assign(w=df["w"] + 2**60).groupby("g", observed=False)["w"].sum()
    ),
    "truth": lambda df: (
        df.assign(b=df["w"] > 0)
        .groupby("g", observed=False)
        .agg(any=("b", "any"), all=("b", "all"), n=("b", "sum"))
    ),
    "two": lambda df: df.groupby(["h", "g"], observed=False)["w"].agg(["sum", "min"]),
    "with values": lambda df: df.groupby(["k", "g"], observed=False)["v"].sum(),
    "with text that may be missing": lambda df: df.groupby(
        ["g", "s"], observed=False, as_index=False
    )["w"].max(),
    "size": lambda df: df.groupby(["g", "k"], observed=False).size(),
    "infinite": lambda df: (
        df.assign(v=np.inf * df["w"]).groupby("g", observed=False)["v"].sum()
    ),
    "function": lambda df: df.groupby("g", observed=False)["w"].agg(
        lambda s: s.max() - s.min()
    ),
    "windows": lambda df: df.groupby("g", observed=False)["w"].transform("sum"),
    # not every pair of k and s occurs
    "pairs that occur": lambda df: (
        df.head(9).groupby(["k", "s", "g"], observed=False)["w"].sum()
    ),
    "in between": lambda df: (
        df.head(9).groupby(["k", "g", "h"], observed=False)["w"].sum()
    ),
    "top": lambda df: (
        df.groupby("g", observed=False, as_index=False)["w"]
        .count()
        .sort_values("w", ascending=False, kind="stable")
        .head(2)
    ),
}


@pytest.mark.parametrize("name", _OF_CATEGORIES)
@pytest.mark.parametrize("kind", ["missing", "masked", "arrow"])
@pytest.mark.parametrize("ordered", [True, False])
def test_a_group_for_every_category(name, kind, ordered):
    df = example(kind)
    df["s"] = df["g"]
    df["g"] = (
        df["g"]
        .astype("str")
        .astype(pd.CategoricalDtype(["z", "unused", "x", "y"], ordered=ordered))
    )
    df["h"] = pd.Categorical(np.arange(len(df)) % 2, categories=[1, 7, 0])
    program = _OF_CATEGORIES[name]
    got, session = run_captured(lambda df, _: program(df), df, None)
    expected = program(df)
    check = tm.assert_series_equal
    if isinstance(expected, pd.DataFrame):
        check = tm.assert_frame_equal
    if name == "infinite":  # eager makes the NaN of inf - inf a missing value
        got, expected = got.astype("float64"), expected.astype("float64")
    # lazy's types: the nullable ones of masked and Arrow columns
    check(got, expected, check_dtype=kind == "missing")
    assert session.fallbacks == []


@pytest.mark.parametrize(
    "dtype",
    [
        *("str", "string", "string[pyarrow]", "float64", "float32", "Float64"),
        *("Int64", "UInt8", "int8[pyarrow]", "boolean", "bool[pyarrow]"),
        *("datetime64[us]", "datetime64[ns, UTC]", "timestamp[us][pyarrow]"),
        *("timedelta64[s]", "duration[ms][pyarrow]"),
    ],
)
@pytest.mark.parametrize("sort", [True, False])
def test_missing_keys_of_every_type(dtype, sort):
    values = [1, 0, None, 1, None, 0, 1]
    if "str" in dtype:
        keys = pd.Series(["b", "", None, "b", None, "", "b"], dtype=dtype)
    elif "time" in dtype and "delta" not in dtype:
        zone = "UTC" if "UTC" in dtype else None
        keys = pd.Series(pd.to_datetime(values, unit="D")).dt.tz_localize(zone)
    elif "delta" in dtype or "duration" in dtype:
        keys = pd.Series(pd.to_timedelta(values, unit="s"))
    else:
        keys = pd.Series(values, dtype="Float64")
    df = pd.DataFrame({"k": keys.astype(dtype), "v": range(7)})

    def program(df, _):
        grouped = df.groupby("k", dropna=False, sort=sort)
        return [
            grouped["v"].sum(),
            df["k"].drop_duplicates(),
            grouped["v"].agg(["min", "count"]).reset_index(),
        ]

    got, session = run_captured(program, df, None)
    for a, b in zip(got, program(df, None), strict=True):
        assert_same(a, b)
    assert session.fallbacks == []


def test_group_value_counts_in_order_of_appearance():
    # as eager documents; its sort by group is not stable
    df = pd.DataFrame({"k": [1, 0, 1, 0, 0, 1, 0], "g": list("bzayzbx")})
    got, session = run_captured(
        lambda d, _: d.groupby("k").g.value_counts(sort=False), df, 0
    )
    assert got.to_dict() == {
        (0, "z"): 2,
        (0, "y"): 1,
        (0, "x"): 1,
        (1, "b"): 2,
        (1, "a"): 1,
    }
    assert list(got.index) == [(0, "z"), (0, "y"), (0, "x"), (1, "b"), (1, "a")]
    assert session.fallbacks == []


# --- bins of time ---


BINNED = {
    "grouper": lambda df, f: df.groupby(pd.Grouper(key="t", freq=f))["v"].mean(),
    "grouper in a list": lambda df, f: df.groupby([pd.Grouper(key="t", freq=f)])[
        ["n", "v"]
    ].max(),
    "grouper first": lambda df, f: df.groupby(pd.Grouper(key="t", freq=f))[
        ["v", "g"]
    ].first(),
    "grouper first in a list": lambda df, f: df.groupby([pd.Grouper(key="t", freq=f)])[
        "v"
    ].first(),  # by row, in eager
    "resample last": lambda df, f: df.set_index("t").resample(f)["v"].last(),
    "resample first and more": lambda df, f: df.resample(f, on="t").agg(
        {"n": "first", "v": "sum", "g": "last"}
    ),
    "resample sorted": lambda df, f: (
        df.sort_values("t", kind="stable").resample(f, on="t")["g"].first()
    ),
    "resample ohlc": lambda df, f: df.set_index("t")["n"].resample(f).ohlc(),
    "resample groups first": lambda df, f: (
        df.set_index("t").groupby("k").resample(f)["v"].first()
    ),
    "grouper size": lambda df, f: df.groupby(pd.Grouper(key="t", freq=f)).size(),
    "grouper and key": lambda df, f: df.groupby(["g", pd.Grouper(key="t", freq=f)])[
        ["n", "v"]
    ].agg({"n": "first", "v": "max"}),
    "grouper window": lambda df, f: df.groupby([pd.Grouper(key="t", freq=f), "k"])[
        "n"
    ].cumsum(),
    "resample": lambda df, f: df.set_index("t").resample(f)["n"].max(),
    "resample on": lambda df, f: df.resample(f, on="t").sum(numeric_only=True),
    "resample size": lambda df, f: df.set_index("t").resample(f)["v"].size(),
    "resample a series": lambda df, f: (
        df.set_index("t")["n"].resample(f).agg(["min", "std", "nunique", "sum"])
    ),
    "resample by column": lambda df, f: (
        df.set_index("t").resample(f).agg({"n": "sum", "v": "median", "g": "max"})
    ),
    "resample named": lambda df, f: df.resample(f, on="t").agg(
        a=("n", "sum"), b=("v", "var")
    ),
    "resample groups": lambda df, f: (
        df.set_index("t").groupby("k").resample(f)["v"].mean()
    ),
    "resample groups of two keys": lambda df, f: (
        df.groupby(["g", "k"]).resample(f, on="t")["n"].count()
    ),
}


@pytest.mark.parametrize("kind", ["plain", "missing", "masked"])
@pytest.mark.parametrize("name", BINNED)
@pytest.mark.parametrize(
    "freq",
    ["h", "D", "6h", "7D", "7h", "W", "W-WED", "ME", "MS", "QE-MAR", "BME", "YS"],
)
def test_bins_of_time(kind, name, freq):
    df = timed(kind)
    session = Session()
    got = unwrap(BINNED[name](session.frame(df), freq))
    # eager's index has no freq where some times are missing
    tm.assert_equal(got, BINNED[name](df, freq), check_freq=False)
    # eager counts these from the first day of each group
    by_group = name.startswith("resample groups") and freq in ("7D", "7h")
    assert left_the_plan(session) == by_group


@pytest.mark.filterwarnings("ignore:The '.*' keyword does not take effect")
@pytest.mark.parametrize("zone", [None, "UTC", "America/New_York"])
@pytest.mark.parametrize(
    "freq", ["h", "D", "5h", "3D", "W", "ME", "2MS", "SME", "10YS"]
)
@pytest.mark.parametrize(
    "where",
    [
        {},
        {"closed": "right"},
        {"closed": "left", "label": "right"},
        {"origin": "epoch"},
        {"origin": "end"},
        {"offset": "2h"},
    ],
    ids=str,
)
def test_where_bins_are(zone, freq, where):
    df = timed("plain")
    df["t"] = df["t"].dt.tz_localize(zone)

    def program(df):
        times = pd.Grouper(key="t", freq=freq, **where)
        return [
            df.resample(freq, on="t", **where)["n"].sum(),
            df.set_index("t")["v"].resample(freq, **where).apply(np.mean),
            df.groupby(times)["n"].agg(["max", "count"]),
            df.groupby(["k", times])["n"].sum(),
            df.set_index("t").groupby([pd.Grouper(freq=freq, **where), "k"]).size(),
        ]

    session = Session()
    for got, expected in zip(program(session.frame(df)), program(df), strict=True):
        tm.assert_equal(unwrap(got), expected, check_freq=False)
    ignored = where.get("origin") == "end" and freq not in ("h", "5h")
    assert left_the_plan(session) == ignored


@pytest.mark.parametrize("name", ["ffill", "bfill", "asfreq", "nearest"])
@pytest.mark.parametrize("freq", ["h", "D", "W"])
def test_rows_at_the_labels_of_bins(name, freq):
    df = timed("plain").drop_duplicates("t").set_index("t").sort_index()

    def program(df):
        some = df[df["n"] > 0]
        return [
            getattr(some.resample(freq), name)(),
            getattr(some["v"].resample(freq), name)(),
            some["v"].asfreq(freq),
            some.asfreq(freq, method="ffill"),
        ]

    session = Session()
    for got, expected in zip(program(session.frame(df)), program(df), strict=True):
        tm.assert_equal(unwrap(got), expected)
    assert session.fallbacks == []


def test_bins_go_on_with_the_rows():
    df = timed("plain")

    def program(df):
        some = df[df["n"] > 0]
        months = some.resample("ME", on="t")["n"].sum()
        some = some.assign(n=some["n"] * 2, t=some["t"] + pd.Timedelta(days=40))
        return months, some.resample("ME", on="t")["n"].sum(), some

    session = Session()
    for got, expected in zip(program(session.frame(df)), program(df), strict=True):
        tm.assert_equal(unwrap(got), expected)
    assert not left_the_plan(session)


@pytest.mark.parametrize(
    "program",
    [
        lambda df: df.resample("D", on="t")["v"].first(min_count=2),
        lambda df: df.resample("D", on="t")[["v", "n"]].ohlc(),
        lambda df: df.set_index("t")["v"].resample("D").ohlc(numeric_only=True),
        lambda df: (
            df.drop_duplicates("t")
            .set_index("t")
            .sort_index()
            .groupby("k")
            .resample("D")["v"]
            .ffill()
        ),
        lambda df: df.resample("D", on="t")["v"].apply(np.median),
        lambda df: df.groupby("k").resample("ME", on="t", closed="left")["n"].sum(),
        lambda df: df.groupby(pd.Grouper(key="t", freq="D"))["n"].cumsum(),
        lambda df: df.groupby(pd.Grouper(key="t", freq="D"), sort=False)["n"].sum(),
        lambda df: df[:0].resample("D", on="t")["n"].sum(),
        lambda df: len(df.resample("D", on="t")),
    ],
)
def test_bins_by_eager(program):
    df = timed("plain")
    session = Session()
    tm.assert_equal(unwrap(program(session.frame(df))), program(df))
    assert left_the_plan(session)


def test_bins_with_a_sum_that_is_missing():
    df = timed("plain")
    df.loc[[0, 1], "v"] = [np.inf, -np.inf]
    df["t"] = df["t"].dt.normalize()

    def program(df):
        return df.resample("D", on="t")["v"].sum()

    tm.assert_series_equal(Session().run(program, df), program(df))


def test_key_changed_after_grouping_by_time():
    df = timed("plain")

    def program(df):
        grouped = df.groupby(["k", pd.Grouper(key="t", freq="D")])
        df["k"] = 0
        return grouped["n"].agg(lambda s: s.iloc[0])

    tm.assert_series_equal(Session().run(program, df), program(df.copy()))


# --- windows of a number of rows ---


def _back_beside(df):
    df["r"] = df.groupby("g")["v"].rolling(3).mean().reset_index(level=0, drop=True)
    df["n"] += 1
    return df


ROLLED = {
    "a series": lambda df: df["v"].rolling(3).mean(),
    "a frame": lambda df: df[["n", "v"]].rolling(3, min_periods=1).std(ddof=0),
    "several functions": lambda df: df["n"].rolling(4).agg(["sum", "median"]),
    "groups": lambda df: df.groupby("g")["v"].rolling(3).mean(),
    "groups by two keys": lambda df: (
        df.groupby(["g", "k"])[["n", "v"]].rolling(3, min_periods=1).max()
    ),
    "groups, missing keys too": lambda df: (
        df.groupby("g", dropna=False)["v"].rolling(2, min_periods=1).count()
    ),
    "groups by column": lambda df: (
        df.groupby("k").rolling(3).agg({"n": "min", "v": "var"})
    ),
    "filtered groups": lambda df: df[df["n"] > 20].groupby("k")["n"].rolling(2).sum(),
    "a function": lambda df: df.groupby("g")["v"].transform(
        lambda s: s - s.rolling(5, min_periods=1).mean()
    ),
    "beside the rows": _back_beside,
    "beside sorted rows": lambda df: _back_beside(
        df.sort_values(["g", "n"], kind="stable")
    ),
    "one level": lambda df: (
        df.groupby("k")["v"].rolling(2).sum().reset_index(level="k")
    ),
    "forward": lambda df: df.groupby("g")["v"].ffill(),
    "backward": lambda df: df.groupby("k")[["v", "n"]].bfill(limit=1),
    "forward by name": lambda df: df.groupby("g")["v"].transform("ffill"),
}


@pytest.mark.parametrize("kind", ["plain", "missing", "masked"])
@pytest.mark.parametrize("name", ROLLED)
def test_rolling(kind, name):
    df = timed(kind).drop(columns="t")
    session = Session()
    got = unwrap(ROLLED[name](session.frame(df)))
    tm.assert_equal(got, ROLLED[name](df.copy()))
    assert not session.fallbacks


@pytest.mark.parametrize(
    "program",
    [
        lambda df: df.groupby("k", sort=False)["v"].rolling(2).sum(),
        lambda df: df.groupby("k", as_index=False)["v"].rolling(2).sum(),
        lambda df: df.groupby("k")["v"].rolling(3, center=True).sum(),
        lambda df: df.set_index("t").sort_index(kind="stable")["v"].rolling("2D").sum(),
        lambda df: df["v"].rolling(3).apply(np.max, raw=True),
        lambda df: df.astype({"g": "category"}).groupby("g")["v"].rolling(2).sum(),
        lambda df: df.set_index("k").groupby("k")["v"].rolling(2).sum(),
        lambda df: pd.Series([len(part) for part in df["v"].rolling(3)]),
    ],
)
def test_rolling_by_eager(program):
    df = timed("plain")
    session = Session()
    tm.assert_equal(unwrap(program(session.frame(df))), program(df))
    assert left_the_plan(session)


def test_windows_beside_rows_with_repeated_labels():
    df = timed("plain").set_index("k", drop=False).rename_axis(None)
    with pytest.raises(ValueError, match="duplicate labels"):
        unwrap(_back_beside(Session().frame(df)))


# --- windows, ranks, counts and joins with missing values ---


def _windows_of(kind, seed):
    rng = np.random.default_rng(seed)
    n = 80
    df = pd.DataFrame(
        {
            "k": rng.choice([1.0, 2.0, 3.0, np.nan], n),
            "g": rng.choice(["x", "y", None], n),
            "v": rng.choice([-np.inf, -1.5, -0.0, 0.0, 2.0, np.inf, np.nan], n),
        }
    ).astype({"g": "str"})
    if kind != "numpy":
        df = df.astype({"k": "Int64", "v": "Float64", "g": "string"})
    if kind == "arrow":
        df = df.convert_dtypes(dtype_backend="pyarrow").astype(
            {"k": "int64[pyarrow]", "g": "string[pyarrow]"}
        )
        df["v"] = df["v"].astype("double[pyarrow]")
    return df


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("by", ["k", "g", ["k", "g"]])
@pytest.mark.parametrize("kind", ["numpy", "masked", "arrow"])
def test_windows_with_missing_values(kind, by, seed):
    df = _windows_of(kind, seed)
    session, cap = captured_frame(df)
    grouped, captured = df.groupby(by)["v"], cap.groupby(by)["v"]
    for method in ("average", "min", "max", "dense"):
        for ascending in (True, False):
            for pct in (True, False):
                options = {"method": method, "ascending": ascending, "pct": pct}
                got = captured.rank(**options).to_pandas()
                tm.assert_series_equal(got, grouped.rank(**options))
                got = cap["v"].rank(**options).to_pandas()
                tm.assert_series_equal(got, df["v"].rank(**options))
    for func in ("cumsum", "cummin", "cummax", "shift", "cumcount"):
        got = getattr(captured, func)().to_pandas()
        tm.assert_series_equal(got, getattr(grouped, func)())
    assert session.fallbacks == []


def test_group_value_counts_keep_equal_counts_in_order():
    df = pd.DataFrame({"k": [2, 1, 1, 1, 1, 2, 2], "g": list("azbzbyy")})
    session, cap = captured_frame(df)
    got = cap.groupby("k")["g"].value_counts().to_pandas()
    expected = pd.MultiIndex.from_tuples(
        [(1, "z"), (1, "b"), (2, "y"), (2, "a")], names=["k", "g"]
    )
    tm.assert_series_equal(got, pd.Series([2, 2, 2, 1], expected, name="count"))
    assert session.fallbacks == []


@pytest.mark.parametrize("how", ["left", "inner"])
@pytest.mark.parametrize("kind", ["numpy", "masked", "arrow"])
def test_join_with_missing_keys(kind, how):
    df = _windows_of(kind, 0)
    other = _windows_of(kind, 1).head(6).rename(columns={"k": "id", "v": "u"})
    other = other[["id", "u"]].set_index("id")
    session, cap = captured_frame(df)
    got = cap.join(session.frame(other), on="k", how=how).to_pandas()
    tm.assert_frame_equal(got, df.join(other, on="k", how=how))
    assert session.fallbacks == []


@pytest.mark.parametrize("q", [0, 0.25, 0.5, 1])
def test_quantile(frames, q):
    df, _ = frames
    session, cap = captured_frame(df)
    tm.assert_almost_equal(cap["v"].quantile(q), df["v"].quantile(q))
    tm.assert_almost_equal(cap["w"].quantile(q), df["w"].quantile(q))
    assert session.fallbacks == []


# --- functions of a group: what must still run as written ---


def _swallows(s):
    try:
        return s.values.sum() + 0.0
    except Exception:
        return -1.0


def _asks_type(s):
    return s.sum() if isinstance(s.sum(), (int, float, np.number)) else s.min()


def _asks_missing(s):
    return 0 if pd.isna(s.max()) else s.max()


@pytest.mark.parametrize(
    "func",
    [
        _swallows,
        _asks_type,
        _asks_missing,
        lambda s: s.values.sum(),
        lambda s: sum(s),
        lambda s: round(s.mean(), -1),
        lambda s: ",".join(map(str, s)),
        lambda s: s.iloc[:3].sum(),
        lambda s: s.sum(skipna=False),
        lambda s: 7,
    ],
)
def test_functions_that_run_in_eager(func):
    df = example("plain")
    session, cap = captured_frame(df)
    got = cap.groupby("k")["w"].agg(func).to_pandas()
    tm.assert_series_equal(got, df.groupby("k")["w"].agg(func))
    assert session.fallbacks != []


def test_a_group_passes_for_a_series_or_a_frame():
    df = example("plain")
    session, cap = captured_frame(df)

    def column(s):
        return s.sum() if isinstance(s, pd.Series) else None

    def rows(g):
        return g["w"].sum() if isinstance(g, pd.DataFrame) else None

    expected = df.groupby("k")["w"].sum()
    tm.assert_series_equal(cap.groupby("k")["w"].agg(column).to_pandas(), expected)
    got = cap.groupby("k").apply(rows).to_pandas()
    tm.assert_series_equal(got, expected.rename(None))
    assert session.fallbacks == []


def test_transform_of_a_frame_may_ask_what_it_got():
    df = example("plain")[["k", "v", "w"]]

    def func(x):
        return x - (x.min() if isinstance(x, pd.DataFrame) else 0)

    session, cap = captured_frame(df)
    got = cap.groupby("k").transform(func).to_pandas()
    tm.assert_frame_equal(got, df.groupby("k").transform(func))
    assert session.fallbacks != []


def test_a_key_that_is_a_column_is_left_out():
    df = example("plain")[["k", "v", "w"]]
    for by in (lambda d: d["k"], lambda d: [d["k"], np.arange(60) % 2]):
        session, cap = captured_frame(df)
        got = cap.groupby(by(cap)).sum().to_pandas()
        tm.assert_frame_equal(got, df.groupby(by(df)).sum())
        got = session.frame(df).groupby(by(df)).sum().to_pandas()
        tm.assert_frame_equal(got, df.groupby(by(df)).sum())
        assert session.fallbacks == []


def test_grouping_by_columns_runs_nothing(monkeypatch):
    _, cap = captured_frame(example("plain"))
    part = cap[cap["w"] > 0]
    queries = count_queries(monkeypatch)
    grouped = part.groupby(["k", "g"])["w"].sum()
    assert len(queries) == 0
    grouped.to_pandas()
    assert len(queries) == 1


def test_a_column_assigned_after_grouping_by_an_array():
    df = pd.DataFrame({"v": [1, 2, 3]})
    by = np.array(["a", "b", "a"])

    def program(df):
        grouped = df.groupby(by)
        df["v"] = df["v"] * 10
        df["u"] = 1
        return grouped["v"].sum(), grouped["u"].sum()

    for a, b in zip(Session().run(program, df), program(df.copy()), strict=True):
        tm.assert_series_equal(a, b)


def test_group_by_a_series_with_other_labels():
    df = pd.DataFrame({"v": [1, 2, 3]})
    by = pd.Series(["a", "b", "b"], index=[2, 1, 0], name="by")
    got = Session().run(lambda df: df.groupby(by)["v"].sum(), df)
    tm.assert_series_equal(got, df.groupby(by)["v"].sum())


@pytest.mark.parametrize("missing", [np.nan, None])
def test_keys_from_outside_with_missing_values(missing):
    df = pd.DataFrame({"v": [1.0, 2.0, 3.0, 4.0]})
    by = pd.Series(["b", missing, "a", "b"], name="by")
    session, cap = captured_frame(df)
    tm.assert_series_equal(
        cap.groupby(by)["v"].sum().to_pandas(), df.groupby(by)["v"].sum()
    )
    func = lambda s: s.fillna(0) * 2
    tm.assert_series_equal(
        cap.groupby(by)["v"].transform(func).to_pandas(),
        df.groupby(by)["v"].transform(func),
    )
    assert session.fallbacks == []


@pytest.mark.parametrize("func", ["sum", "count", "max"])
def test_window_of_integers_for_rows_without_a_group(func):
    # planned as integers, which was taken for "no missing values" by duplicated
    df = example("missing")
    days = pd.Grouper(key="t", freq="D")

    def program(df):
        df = df.assign(x=df.groupby([days, "k"])["w"].transform(func))
        return df[~df.duplicated(["k", "x"], keep="last")]

    result = program(Session().frame(df)).to_pandas()
    tm.assert_frame_equal(result, program(df))


def test_a_column_of_grouped_windows_by_attribute():
    df = example("plain")

    def program(df, _):
        return df.groupby("k").rolling(3).w.sum(), df.rolling(3).w.sum()

    got, session = run_captured(program, df, None)
    for a, b in zip(got, program(df, None), strict=True):
        tm.assert_series_equal(a, b)
    assert session.fallbacks == []


@pytest.mark.parametrize("level", [0, 1, -1, "b"])
def test_group_by_levels(level):
    # a level called 1 that is not the one at position 1
    df = example("plain").set_index(["k", "g"]).rename_axis([1, "b"])
    got, session = run_captured(
        lambda df, _: df.groupby(level=level)["w"].sum(), df, None
    )
    tm.assert_series_equal(got, df.groupby(level=level)["w"].sum())
    assert session.fallbacks == []


def test_largest_objects_of_bins():
    df = example("missing").astype({"g": object}).sample(frac=1, random_state=0)
    df = df.dropna(subset=["g", "t"])

    def program(df):
        return df.resample("W", on="t")["g"].max()

    assert_same(unwrap(program(Session().frame(df))), program(df))
