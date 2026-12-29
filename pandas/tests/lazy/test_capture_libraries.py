"""Stand-ins handed to code that was written for DataFrames, and steps found
to matter when public notebooks ran through capture."""

import copy
import pickle
import subprocess
import sys

import numpy as np
import pytest

from pandas.errors import Pandas4Warning

import pandas as pd
import pandas._testing as tm
from pandas.lazy.capture import Capture


@pytest.fixture
def df():
    return pd.DataFrame(
        {"a": [1.0, None, 3.0, 2.0], "b": [4, 5, 6, 7], "c": ["x", "y", None, "x"]},
        index=[3, 1, 0, 2],
    )


@pytest.fixture
def session():
    return Capture()


def test_is_an_instance_of_what_it_stands_for(session, df):
    frame = session.frame(df)
    assert isinstance(frame, pd.DataFrame)
    assert isinstance(frame["a"], pd.Series)
    assert not isinstance(frame, pd.Series)
    assert not isinstance(frame["a"], pd.DataFrame)


@pytest.mark.parametrize("planned", [True, False])
@pytest.mark.parametrize(
    "func",
    [
        lambda df: pd.concat([df, df]),
        lambda df: pd.concat([df["a"], df["b"]], axis=1),
        lambda df: pd.DataFrame(df),
        lambda df: pd.DataFrame({"x": df["a"], "y": df["b"]}),
        lambda df: pd.Series(df["a"]),
        lambda df: pd.merge(df, df, on="b"),
        lambda df: pd.isna(df),
        lambda df: pd.get_dummies(df),
        lambda df: pd.crosstab(df["b"], df["c"]),
        lambda df: pd.melt(df, "b"),
        lambda df: pd.cut(df["b"], 2),
        lambda df: pd.unique(df["b"]),
    ],
)
def test_pandas_itself_takes_them(session, df, func, planned):
    # a library calls pandas with what it was given
    def made(df):
        return df[df["b"] > 4] if planned else df

    got = func(made(session.frame(df)))
    tm.assert_equal(got, func(made(df)))


def test_operators_with_real_ones_stay_captured(session, df):
    frame = session.frame(df)
    for got in (df["a"] + frame["b"], frame["b"] + df["a"]):
        assert type(got) is type(frame["a"])
        tm.assert_series_equal(got.to_pandas(), df["a"] + df["b"])


def test_copies_and_other_processes(session, df):
    frame = session.frame(df)
    for one, real in ((frame, df), (frame["a"], df["a"])):
        sent = pickle.loads(pickle.dumps(one))
        assert type(sent) is type(real)
        tm.assert_equal(sent, real)
        assert type(copy.deepcopy(one)) is type(one)


@pytest.mark.filterwarnings("ignore:.*deprecated:DeprecationWarning")  # (matplotlib's)
def test_plots_by_kind(session, df):
    pytest.importorskip("matplotlib").use("Agg")
    frame = session.frame(df)
    assert len(frame.plot.bar().patches) == len(df.plot.bar().patches)
    assert len(frame[["a"]].plot(kind="bar").patches) == len(df)
    frame["b"].plot.hist(bins=3)


def test_eval_reads_names_of_the_caller(session, df):
    pd_ = session.pandas
    left = session.frame(df[["a", "b"]])
    right = left * 2  # noqa: F841
    got = pd_.eval("left + right").to_pandas()
    # numexpr, if it is installed, gives floats
    tm.assert_frame_equal(got, df[["a", "b"]] * 3, check_dtype=False)
    got = pd_.eval("x + left", local_dict={"x": left})
    tm.assert_frame_equal(got.to_pandas(), df[["a", "b"]] * 2, check_dtype=False)


# --- windows of a whole frame, then other rows ---


WINDOWS = {
    "shift": lambda df: df.shift(1),
    "shift back": lambda df: df.shift(-1),
    "diff": lambda df: df.diff(),
    "cumsum": lambda df: df.cumsum(),
}
AFTER = {
    "dropna": lambda df: df.dropna(),
    "dropna subset": lambda df: df.dropna(subset=["b"]),
    "mask": lambda df: df[df["b"] > 1],
    "query": lambda df: df.query("a > 0"),
    "head": lambda df: df.head(2),
    "iloc": lambda df: df.iloc[1:3],
    "sort": lambda df: df.sort_values("b"),
    "drop": lambda df: df.drop(1),
    "column": lambda df: df["b"].dropna().tail(2),
    "unique": lambda df: df.drop_duplicates("a"),
}


@pytest.mark.parametrize("after", AFTER)
@pytest.mark.parametrize("window", WINDOWS)
def test_windows_read_the_rows_before(session, df, window, after):
    def program(df):
        return AFTER[after](WINDOWS[window](df[["a", "b"]]))

    got = program(session.frame(df)).to_pandas()
    tm.assert_equal(got, program(df), check_dtype=False)


# --- arguments ---


@pytest.mark.parametrize(
    "kwargs",
    [
        *({"how": "any"}, {"how": "all"}, {"thresh": 2}, {"thresh": 0}, {"axis": 0}),
        *({"axis": "index", "subset": "a"}, {"how": "all", "subset": ["a", "c"]}),
        *({"axis": 1}, {"axis": "columns", "how": "all"}, {"axis": 1, "thresh": 4}),
        *({"axis": 1, "thresh": 3}, {"how": "any", "ignore_index": True}),
    ],
)
def test_dropna(session, df, kwargs):
    df["d"] = np.nan
    got = session.frame(df).dropna(**kwargs)
    assert session.fallbacks == []
    tm.assert_frame_equal(got.to_pandas(), df.dropna(**kwargs))


def test_dropna_refuses_what_eager_refuses(session, df):
    with pytest.raises(ValueError, match="invalid how"):
        session.frame(df).dropna(how="some")
    with pytest.raises(TypeError, match="cannot set both"):
        session.frame(df).dropna(how="any", thresh=1)


@pytest.mark.filterwarnings("ignore:The inplace keyword")
def test_inplace_is_planned(session, df):
    def program(df):
        df = df.copy()
        df["e"] = df["b"] * 2
        assert df.dropna(subset=["a"], inplace=True) is None
        assert df.drop("b", axis=1, inplace=True) is None
        df.rename(columns={"a": "z"}, inplace=True)
        assert df.fillna({"c": "?"}, inplace=True) is df
        z = df["z"]
        assert z.clip(upper=2, inplace=True) is z
        df["y"] = z
        df.sort_values("z", ascending=False, inplace=True)
        df.set_index("c", inplace=True)
        return df

    got = program(session.frame(df))
    assert "DataFrame.dropna" not in session.fallbacks
    tm.assert_frame_equal(got.to_pandas(), program(df))


def test_inplace_warns(session, df):
    frame = session.frame(df)
    with tm.assert_produces_warning(Pandas4Warning, match="inplace keyword"):
        frame.dropna(inplace=True)
    with tm.assert_produces_warning(None):
        frame.fillna(0, inplace=True)


def test_take(session, df):
    frame = session.frame(df)
    tm.assert_frame_equal(frame.take([2, -1]).to_pandas(), df.take([2, -1]))
    # flags are the positions 0 and 1
    got = frame["b"].take([False, True])
    tm.assert_series_equal(got.to_pandas(), df["b"].take([0, 1]))
    got = frame[frame["b"] > 4]["b"].take(np.array([1]))
    tm.assert_series_equal(got.to_pandas(), df[df["b"] > 4]["b"].take([1]))
    tm.assert_frame_equal(frame.take([1], axis=1).to_pandas(), df.take([1], axis=1))


def test_numbers_as_times(session, df):
    frame = session.frame(df).assign(b=lambda df: df["b"] * 10)
    got = session.pandas.to_datetime(frame["b"], unit="s")
    assert session.fallbacks == []
    tm.assert_series_equal(got.to_pandas(), pd.to_datetime(df["b"] * 10, unit="s"))


def test_a_column_written_in_a_loop_leaves_its_old_values(session, df):
    def program(df):
        totals = []
        df = df.copy()
        for i in range(100):
            mask = df["b"] > 4 + i % 3
            df["p"] = np.where(mask, i, -i)
            df["q"] = df["p"] * 2
            totals.append(df[mask]["q"].sum())
        return totals, df

    totals, got = program(session.frame(df))
    expected, frame = program(df)
    assert totals == expected
    tm.assert_frame_equal(got.to_pandas(), frame)
    assert got._plan()[0].n_added <= 40


def test_unstack_keeps_the_order_of_the_keys(session, df):
    def program(pd, df):
        b = df.sort_index()["b"]
        both = pd.concat([b, b * 2, b], keys=["one", "two", "three"])
        return both[both > 5].unstack()

    got = program(session.pandas, session.frame(df)).to_pandas()
    tm.assert_frame_equal(got, program(pd, df))


def test_capture_does_not_need_sqlglot():
    # only writing SQL does
    code = "import sys; sys.modules['sqlglot'] = None; import pandas.lazy.capture"
    subprocess.run([sys.executable, "-c", code], check=True)
