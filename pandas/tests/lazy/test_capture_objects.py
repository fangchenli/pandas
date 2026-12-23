"""What captured code may do with a frame besides calling its methods."""

import copy
import functools
import operator

import numpy as np
import pyarrow as pa
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy.capture import (
    Capture,
)
from pandas.lazy.capture.base import unwrap

# eager's query says that numexpr, where it is installed, cannot read a type
pytestmark = pytest.mark.filterwarnings("ignore:Engine has switched:RuntimeWarning")


class TestObjectsLikePandas:
    """What captured code may do with a frame besides calling its methods."""

    @pytest.fixture
    def df(self):
        return pd.DataFrame(
            {"a": [3, -1, 2, 2], "b": [1.5, np.nan, -2.0, 0.0], "c": [7, 8, 9, 7]},
            index=["w", "x", "y", "z"],
        )

    @staticmethod
    def check(program, df):
        """Both run the same program: ``program(pd, df)``."""
        session = Capture()
        got = unwrap(program(session.pandas, session.frame(df)))
        expected = program(pd, df.copy())
        if isinstance(expected, pd.DataFrame):
            tm.assert_frame_equal(got, expected)
        elif isinstance(expected, pd.Series):
            tm.assert_series_equal(got, expected)
        elif isinstance(expected, pd.Index):
            tm.assert_index_equal(got, expected)
        else:
            tm.assert_almost_equal(got, expected)
        return session

    @pytest.mark.parametrize(
        "program",
        [
            lambda pd, df: -df,
            lambda pd, df: ~(df > 0),
            lambda pd, df: abs(df),
            lambda pd, df: +df,
            lambda pd, df: (df > 0) ^ (df > 1),
            lambda pd, df: (df["a"] > 0) ^ (df["c"] > 7),
            lambda pd, df: divmod(df["c"], 3)[1],
            lambda pd, df: abs(df["a"]),
            lambda pd, df: round(df["b"]),
            lambda pd, df: len(df.groupby("c")),
            lambda pd, df: df.loc(axis=0)["x":"y"],
            lambda pd, df: df["a"].x,
            lambda pd, df: copy.copy(df),
            lambda pd, df: pa.array(df["a"]).to_pylist(),
            lambda pd, df: pa.table(df).to_pandas(),
            lambda pd, df: [w.sum() for w in df["a"].rolling(2)],
            lambda pd, df: df["a"].astype(str).str.cat(df["c"].astype(str)[::-1]),
        ],
    )
    def test_operators_and_protocols(self, df, program):
        self.check(program, df)

    def test_methods_that_change_the_frame(self, df):
        def program(pd, df):
            del df["b"]
            taken = df.pop("c")
            df.insert(0, "first", taken * 2)
            df.insert(1, "one", 1)
            df.insert(1, "other", pd.Series([1.0], index=["y"]))
            df.update(pd.DataFrame({"one": [5]}, index=["w"]))
            return df

        self.check(program, df)

    def test_a_popped_column_does_not_run_the_plan(self, df):
        session = Capture()
        frame = session.frame(df)[["a", "c"]]
        del frame["a"]
        frame.insert(0, "d", frame["c"] + 1)
        assert session.events == {}
        assert list(frame.columns) == ["d", "c"]

    @pytest.mark.parametrize("op", ["iadd", "imul", "isub", "itruediv"])
    def test_in_place_operators_are_seen_under_other_names(self, df, op):
        def program(pd, df):
            column = df["c"]
            assert getattr(operator, op)(column, 2) is column
            return column

        self.check(program, df)

    def test_a_series_changed_by_label(self, df):
        def program(pd, df):
            s = df["a"]
            s.x = 10
            return s

        self.check(program, df)

    @pytest.mark.parametrize("planned", [True, False])
    def test_naming_the_labels(self, df, planned):
        def program(pd, df):
            if planned:
                df = df[df["a"] > 0]
            df.index.name = "key"
            df.columns.name = None
            out = df.reset_index()
            s = df["a"]
            s.index.name = "other"
            return pd.concat([out, s.reset_index()], axis=1)

        self.check(program, df)

    def test_flags_and_attrs_are_kept(self, df):
        session = Capture()
        frame = session.frame(df)
        frame.flags.allows_duplicate_labels = False
        frame.attrs["unit"] = "m"
        out = unwrap(frame)
        assert out.flags.allows_duplicate_labels is False
        assert out.attrs == {"unit": "m"}
        assert df.attrs == {}
        with pytest.raises(pd.errors.DuplicateLabelError, match="duplicates"):
            frame.loc[["w", "w"]]

    @pytest.mark.parametrize(
        "program",
        [
            lambda pd, df: pd.DataFrame.from_dict({"a": [1, 2]}),
            lambda pd, df: pd.DataFrame.from_records([(1, "a")], columns=["n", "t"]),
            lambda pd, df: pd.MultiIndex.from_frame(df[["a", "c"]]),
            lambda pd, df: pd.Index(df["a"]),
            lambda pd, df: pd.Series.sum(df["a"]),
            lambda pd, df: df[["a", "c"]].apply(pd.Series.nunique),
            lambda pd, df: isinstance(df, pd.DataFrame) and isinstance(df.a, pd.Series),
            lambda pd, df: isinstance(df, pd.Series),
            lambda pd, df: pd.api.types.is_numeric_dtype(df["a"]),
            lambda pd, df: df.apply(
                lambda row: pd.Series({"s": row.a + row.c}), axis=1
            ),
            lambda pd, df: df.groupby("c").apply(
                lambda g: g[g.a > pd.Series(0, g.index)]
            ),
        ],
    )
    def test_the_classes_and_what_functions_return(self, df, program):
        self.check(program, df)

    def test_a_partial_keeps_its_name(self, df):
        def program(pd, df):
            low = functools.partial(pd.Series.quantile, q=0.25)
            low.__name__ = "25%"
            return df[["a", "c"]].agg(["min", low])

        self.check(program, df)

    def test_a_series_of_its_own_is_planned(self):
        def program(pd, df):
            s = pd.Series([3.0, np.nan, 1.0, 5.0], index=list("dbca"), name="v")
            s = s[s > 1].sort_values().fillna(0) * 2
            return s.to_frame().reset_index()

        session = self.check(program, pd.DataFrame({"x": [1]}))
        assert session.fallbacks == []

    @pytest.mark.parametrize("n", [2, 10])
    def test_a_slice_without_a_plan(self, n):
        # periods are not a type of the engine
        df = pd.DataFrame({"p": pd.period_range("2020", periods=4, freq="M")})
        self.check(lambda pd, df: df["p"].iloc[1:n], df)
        self.check(lambda pd, df: df.iloc[1:n], df)

    @pytest.mark.parametrize(
        "program",
        [
            lambda pd, df: df.clip(5, 1),
            lambda pd, df: df["a"].clip(2, 0),
            lambda pd, df: df[["b"]].replace(np.nan, None),
            lambda pd, df: pd.Series(list("ab")).replace({"b": None}),
            lambda pd, df: df["b"].replace(1.5, pd.NA),
            lambda pd, df: df["b"].replace({np.nan: 1.0, 1.5: np.nan}),
            lambda pd, df: df.reindex(pd.Series(["w", "z"], name="n")),
            lambda pd, df: df.reindex(columns=pd.Index(["a", "b"], name="n")),
            lambda pd, df: df.reindex(columns=[]),
            lambda pd, df: df.loc[["x", "w"], "a"],
            lambda pd, df: df[df["a"] > 0].loc["w"],
            lambda pd, df: df[df["a"] > 0].at["w", "c"],
            lambda pd, df: df[df["a"] > 0]["a"][["y", "w"]],
            lambda pd, df: df.set_index("c")[["a"]].loc[7],
            lambda pd, df: pd.concat([df, df[["c", "a"]]], join="inner"),
            lambda pd, df: pd.concat(part for part in (df, df)),
            lambda pd, df: pd.concat([df["a"], df["c"]], keys=["p", "q"], names=["n"]),
            lambda pd, df: pd.concat([df[df.a > 0]["a"], df[df.a > 0]["b"]], axis=1),
        ],
    )
    def test_picked_rows_and_joined_frames(self, df, program):
        self.check(program, df)

    def test_a_missing_label_raises(self, df):
        frame = Capture().frame(df)
        for planned in (frame, frame[frame["a"] > 0]):
            for key in ("x2", ["w", "x2"]):
                with pytest.raises(KeyError, match="x2"):
                    planned.loc[key]
            with pytest.raises(IndexError, match="out-of-bounds"):
                planned.iloc[9]
            with pytest.raises(IndexError, match="out-of-bounds"):
                planned["a"].iloc[-9]

    def test_one_row_does_not_run_the_whole_plan(self, df):
        session = Capture()
        frame = session.frame(df)
        sums = frame.groupby("c")["a"].sum()
        assert sums.loc[7] == 5
        assert sums._eager is None
        assert sums.loc[8] == -1  # the second is read from the whole result
        assert sums._eager is not None
        assert session.fallbacks == []

    def test_what_is_direct_and_what_stops_a_plan(self, df):
        session = Capture()
        frame = session.frame(df)
        frame.loc["w", "a"] = 5
        assert {kind for kind, *_ in session.events} == {"direct"}
        kept = frame[frame["a"] > 0]
        kept.loc["w", "a"] = 6
        assert session.fallbacks == ["DataFrame.loc[] ="]


@pytest.mark.parametrize("planned", [False, True])
@pytest.mark.parametrize(
    "labels", [pd.date_range("2013", periods=4), range(4), list("wxyz")]
)
def test_one_value_of_a_frame(labels, planned):
    df = pd.DataFrame({"a": range(4), "b": [0.5, 1, 2, 3]}, index=labels)
    frame = Capture().frame(df)
    frame = frame * 1 if planned else frame
    assert frame.at[df.index[1], "b"] == 1
    assert frame.iat[2, 1] == 2
    assert frame.loc[df.index[3], "a"] == 3
    assert frame["a"].at[df.index[3]] == 3
