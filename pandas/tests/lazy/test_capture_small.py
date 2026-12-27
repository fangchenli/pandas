"""Steps on small tables, which captured code leaves to eager pandas at once."""

import itertools
import operator

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy.capture import (
    Capture,
    small,
)
from pandas.lazy.capture.base import unwrap

pytest.importorskip("pyarrow")

pytestmark = pytest.mark.allow_conversion


@pytest.fixture(autouse=True)
def small_tables(monkeypatch):
    monkeypatch.setattr(small, "SMALL_ROWS", 10_000)


@pytest.fixture
def df():
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "k": rng.integers(0, 5, 60),
            "v": rng.random(60),
            "s": [f"{'ab'[i % 2]}-{i}" for i in range(60)],
            "t": pd.date_range("2024-01-01", periods=60),
        }
    )


def kinds_of(session):
    return {kind for kind, _, _ in session.events}


def _written(d):
    d = d.copy()
    d["w"] = d["v"] * 2
    d.loc[d["k"] > 2, "w"] = 0.0
    d.iloc[0, 1] = 5.0
    d.insert(0, "first", 1)
    d.pop("s")
    del d["t"]
    d["w"] += 1
    return d


PROGRAMS = {
    "array": lambda pd, d: (d["v"] * np.ones(60)).sum(),
    "lookup": lambda pd, d: d.set_index("s").loc["a-2"]["v"],
    "one_value": lambda pd, d: d.loc[d["v"].idxmax(), "s"],
    "slice": lambda pd, d: d["v"][10:20],
    "totals_of_rows": lambda pd, d: d[["k", "v"]].apply(
        lambda x: x / d[["k", "v"]].apply("sum", axis=1)
    ),
    "groups": lambda pd, d: [g.loc[g["v"].idxmax(), "s"] for _, g in d.groupby("k")],
    "list": lambda pd, d: list(d["s"]),
    "filter": lambda pd, d: d[(d["v"] > 0.5) & d["s"].str.startswith("a")],
    "text": lambda pd, d: d["s"].str.split("-").str[1].astype(int).rename("n"),
    "times": lambda pd, d: d.assign(m=d["t"].dt.month).groupby("m")["v"].mean(),
    "merge": lambda pd, d: d.merge(d, on="k").sort_values(["s_x", "s_y"]),
    "concat": lambda pd, d: pd.concat([d.head(3), d.tail(3)]),
    "numpy": lambda pd, d: np.sqrt(d["v"]) + np.where(d["k"] > 2, 1, 0),
    "left_join": lambda pd, d: d.merge(d[["k"]].drop_duplicates(), on="k", how="left"),
    "query": lambda pd, d: d.query("k > 2 and v < 0.5").eval("x = v + k"),
    "written": lambda pd, d: _written(d),
    "resample": lambda pd, d: d.resample("W", on="t")["v"].agg(["sum", "max"]),
    "rolling": lambda pd, d: d["v"].rolling(3).mean(),
    "named": lambda pd, d: d["v"].rename("x").to_frame().reset_index(),
    "function": lambda pd, d: d.groupby("k")["v"].agg(lambda v: v.max() - v.min()),
}


# whose types or order could depend on the values, or which are not in the list
PLANNED = {
    "text",
    "times",
    "filter",
    "concat",
    "left_join",
    "resample",
    "rolling",
    "function",
}


@pytest.mark.parametrize("name", PROGRAMS)
def test_as_eager(df, name):
    session, program = Capture(), PROGRAMS[name]
    got = unwrap(program(session.pandas, session.frame(df)))
    tm.assert_equal(got, program(pd, df))
    assert name in PLANNED or "run" not in kinds_of(session)


@pytest.mark.parametrize("name", [None, "n", 0])
@pytest.mark.parametrize("given", [(), (None,), ("x",)])
def test_name_of_the_column_of_a_series(name, given):
    def program(d):
        return [
            series(d).to_frame(*given)
            for series in (
                lambda d: d.iloc[:, 0].rename(name),
                lambda d: (d.iloc[:, 0] * 2).rename(name),
                lambda d: d.mean(),
                lambda d: d.groupby("a").size(),
            )
        ]

    df = pd.DataFrame({"a": [3.0, 1.0]})
    for left, right in zip(
        unwrap(program(Capture().frame(df))), program(df), strict=True
    ):
        tm.assert_frame_equal(left, right)


def test_a_missing_column(df):
    with pytest.raises(KeyError, match="nope"):
        Capture().frame(df)["nope"]


def test_beside_a_table_that_is_not_small(df, monkeypatch):
    large = pd.concat([df] * 3, ignore_index=True)
    monkeypatch.setattr(small, "SMALL_ROWS", 100)
    session = Capture()
    names = session.frame(df[["k"]].drop_duplicates().assign(n=1))
    got = session.frame(large).merge(names, on="k")
    assert kinds_of(session) <= {"direct"}
    assert got._eager is None
    kept = session.frame(df)[session.frame(large)["v"].head(60) > 0.5]
    assert ("direct", "DataFrame.__getitem__", "few rows") not in session.events
    tm.assert_frame_equal(kept.to_pandas(), df[df["v"] > 0.5])


def test_a_join_that_may_be_large():
    df = pd.DataFrame({"k": 1, "v": range(2_000)})
    joined = Capture().frame(df).merge(Capture().frame(df), on="k")
    assert joined._eager is None
    assert len(joined) == 4_000_000


def test_a_function_of_each_row():
    df = pd.DataFrame({"a": range(60), "b": 2.0})
    got = Capture().frame(df).apply(lambda r: r["a"] * r["b"], axis=1)
    assert got._eager is None
    tm.assert_series_equal(got.to_pandas(), df["a"] * df["b"])


def spread(v):
    return v.max() - v.min()


class TestGroups:
    @pytest.fixture
    def groups(self):
        return pd.DataFrame({"k": np.arange(15) % 5, "v": 1.5, "w": 2})

    def test_a_function_of_each_group(self, groups):
        for column in (operator.itemgetter("v"), operator.attrgetter("v")):
            got = column(Capture().frame(groups).groupby("k")).agg(spread)
            assert got._eager is None
            expected = column(groups.groupby("k")).agg(spread)
            tm.assert_series_equal(got.to_pandas(), expected)

    @pytest.mark.parametrize("func", [spread, "sum"])
    @pytest.mark.parametrize("used_before", [False, True])
    def test_a_column_written_after_grouping(self, groups, func, used_before):
        def program(df):
            grouped = df.groupby("k")
            before = grouped["v"]
            first = before.agg(func) if used_before else None
            df["v"] = np.arange(len(df), dtype="float64")
            df.loc[0, "w"] = 7
            df["k"] = 0
            return [first, before.agg(func), grouped["v"].agg(func), grouped.agg(func)]

        got = unwrap(program(Capture().frame(groups)))
        for left, right in zip(got, program(groups), strict=True):
            tm.assert_equal(left, right)

    WRITES = {
        "column": lambda d: d.__setitem__("v", np.arange(len(d)) * 1.0),
        "key": lambda d: d.__setitem__("k", 0),
        "planned": lambda d: d.__setitem__("v", d["v"].where(d["k"] > 2) * 2),
        "some rows": lambda d: d.loc.__setitem__((d["k"] > 2, "v"), 9.0),
        "column of some rows": lambda d: d.loc.__setitem__((d["k"] > 2, "z"), 9.0),
        "insert": lambda d: d.insert(0, "n", 1),
        "pop": lambda d: d.pop("w"),
        "sort": lambda d: d.sort_values("v"),
    }

    @pytest.mark.parametrize("func", [spread, "sum"])
    @pytest.mark.parametrize("small_integers", [False, True])
    @pytest.mark.parametrize("writes", [*itertools.permutations(WRITES, 2)])
    def test_writes_after_grouping(self, groups, writes, func, small_integers):
        def program(df):
            if small_integers:  # these are grouped by a plan
                df["w"] = df["w"].astype("int8")
            grouped = df.groupby("k")
            before = grouped["v"]
            for name in writes:
                self.WRITES[name](df)
            return [before.agg(func), grouped["v"].agg(func), df]

        got = unwrap(program(Capture().frame(groups)))
        for left, right in zip(got, program(groups.copy()), strict=True):
            tm.assert_equal(left, right)


def test_later_writes_change_no_earlier_result(df):
    frame = Capture().frame(df)
    column, part = frame["v"], frame.head(3)
    frame.loc[0, "v"] = 9.0
    column[1] = 8.0
    assert part.loc[0, "v"] == df.loc[0, "v"]
    assert frame.loc[1, "v"] == df.loc[1, "v"]
    assert column[0] == df.loc[0, "v"]


def test_a_plan_reads_the_table_as_it_was(df):
    frame = Capture().frame(df)
    ordered = frame.sort_values("v")
    assert ordered._eager is None
    frame["v"] = 0.0
    frame.loc[0, "k"] = 9
    tm.assert_frame_equal(ordered.to_pandas(), df.sort_values("v"))


class TestTypesDoNotDependOnTheNumberOfRows:
    """What eager pandas makes of small tables has the type a plan gives it."""

    STEPS = {
        "left join": lambda d: d.merge(d[["k"]].drop_duplicates(), on="k", how="left"),
        "sum of small integers": lambda d: d.groupby("k")["i"].sum(),
        "ties": lambda d: d.sort_values("k"),
        "length of text": lambda d: d["s"].str.len(),
        "values that are not in line": lambda d: d["k"] + d["k"].sort_values(),
        "a function of a value": lambda d: d["k"].map(lambda k: 1 if k < 9 else 1.5),
        "largest": lambda d: d["k"].max(),
        "count of small floats": lambda d: d["v"].astype("float32").nunique(),
        "whole parts of small floats": lambda d: d["v"].astype("float32") // 0.25,
        "a column of some rows": lambda d: d.loc[d["k"] < 9, "k"].reindex(d.index),
    }

    @pytest.mark.parametrize("name", STEPS)
    def test_as_planned(self, df, name, monkeypatch):
        df["i"] = df["k"].astype("int8")
        step, small_way = self.STEPS[name], Capture()
        got = unwrap(step(small_way.frame(df)))
        monkeypatch.setattr(small, "SMALL_ROWS", 0)
        planned = unwrap(step(Capture().frame(df)))
        assert type(got) is type(planned)
        if isinstance(planned, (pd.DataFrame, pd.Series)):
            tm.assert_equal(got, planned)
