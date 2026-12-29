"""The arguments of the public API: the forms a method takes, and what a
wrong one raises.

A wrong argument is refused when the query is written, not when it runs,
and a column that is not there raises the same ``KeyError`` from every
method.
"""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    lit,
    when,
)


def _frame():
    return pd.DataFrame(
        {
            "a": [3, 1, 2, 1],
            "b": [1.5, None, 2.5, 3.5],
            "s": ["x", "y", "x", "z"],
        }
    )


def _lazy():
    return _frame().lazy()


class TestNamesOneByOneOrAsAList:
    @pytest.mark.parametrize(
        "one_by_one, as_list",
        [
            (lambda f: f.select("a", "s"), lambda f: f.select(["a", "s"])),
            (lambda f: f.sort("a", "b"), lambda f: f.sort(["a", "b"])),
            (lambda f: f.distinct("a"), lambda f: f.distinct(["a"])),
            (lambda f: f.drop("a", "b"), lambda f: f.drop(["a", "b"])),
            (lambda f: f.drop_nulls("b"), lambda f: f.drop_nulls(["b"])),
            (
                lambda f: f.group_by("a", "s").agg(col("b").sum().alias("t")),
                lambda f: f.group_by(["a", "s"]).agg([col("b").sum().alias("t")]),
            ),
            (
                lambda f: f.with_columns(
                    (col("a") + 1).alias("c"), (col("a") * 2).alias("d")
                ),
                lambda f: f.with_columns(
                    [(col("a") + 1).alias("c"), (col("a") * 2).alias("d")]
                ),
            ),
        ],
    )
    def test_same_query(self, one_by_one, as_list):
        tm.assert_frame_equal(as_list(_lazy()).collect(), one_by_one(_lazy()).collect())

    def test_a_keyword_names_its_expression(self):
        frame = _lazy()
        tm.assert_frame_equal(
            frame.select("a", c=col("a") + 1).collect(),
            frame.select("a", (col("a") + 1).alias("c")).collect(),
        )
        tm.assert_frame_equal(
            frame.with_columns(b=col("b") * 2, c=lit(1)).collect(),
            frame.with_columns((col("b") * 2).alias("b"), lit(1).alias("c")).collect(),
        )
        tm.assert_frame_equal(
            frame.agg(t=col("b").sum()).collect(),
            frame.agg(col("b").sum().alias("t")).collect(),
        )
        tm.assert_frame_equal(
            frame.group_by("s").agg(t=col("b").sum()).collect(),
            frame.group_by("s").agg(col("b").sum().alias("t")).collect(),
        )

    def test_a_keyword_takes_an_expression(self):
        with pytest.raises(TypeError, match="c= takes an expression, got int"):
            _lazy().with_columns(c=1)

    def test_a_cast_keeps_the_name_of_its_column(self):
        got = _lazy().select(col("a").cast("float64"), "s").collect()
        assert list(got.columns) == ["a", "s"]
        assert got["a"].dtype == "float64"
        got = _lazy().with_columns(col("a").cast("float64")).collect()
        assert list(got.columns) == ["a", "b", "s"]
        assert got["a"].dtype == "float64"

    def test_rename_by_a_function(self):
        assert _lazy().rename(str.upper).columns == ["A", "B", "S"]
        with pytest.raises(TypeError, match="rename takes a dict"):
            _lazy().rename(["A", "B", "S"])


class TestUnpivot:
    def test_index_given_as_one_name(self):
        # a name of several letters was read as a list of letters, and an
        # empty one as no index
        frame = pd.DataFrame({"sum": [1, 2], "": [3, 4], "b": [5, 6]})
        got = frame.lazy().unpivot(on="b", index="sum").collect()
        assert got.to_dict("list") == {
            "sum": [1, 2],
            "variable": ["b", "b"],
            "value": [5, 6],
        }
        got = frame.lazy().unpivot(on="b", index="").collect()
        assert list(got.columns) == ["", "variable", "value"]
        assert got[""].tolist() == [3, 4]


class TestColumnLabels:
    @pytest.mark.parametrize(
        "frame, told",
        [
            (pd.DataFrame(np.zeros((2, 2))), r"the label 0 \(int\)"),
            (pd.DataFrame({1: [1], "a": [2]}), r"the label 1 \(int\)"),
            (
                pd.DataFrame(
                    [[1, 2]],
                    columns=pd.MultiIndex.from_tuples([("a", "x"), ("a", "y")]),
                ),
                "MultiIndex",
            ),
        ],
    )
    def test_labels_that_are_not_text_are_refused(self, frame, told):
        with pytest.raises(TypeError, match=f"names columns by text.*{told}"):
            frame.lazy()

    def test_the_fix_the_message_names_works(self):
        frame = pd.DataFrame(np.zeros((2, 2)))
        assert frame.rename(columns=str).lazy().columns == ["0", "1"]


class TestUnknownColumn:
    @pytest.mark.parametrize(
        "query",
        [
            lambda f: f.select("nope"),
            lambda f: f.filter(col("nope") > 0),
            lambda f: f.with_columns((col("nope") + 1).alias("c")),
            lambda f: f.sort("nope"),
            lambda f: f.sort(col("nope") + 1),
            lambda f: f.top_k(2, by="nope"),
            lambda f: f.distinct("nope"),
            lambda f: f.drop("nope"),
            lambda f: f.drop_nulls("nope"),
            lambda f: f.rename({"nope": "x"}),
            lambda f: f.cast({"nope": "float64"}),
            lambda f: f.unpivot(on="nope"),
            lambda f: f.group_by("nope"),
            lambda f: f.group_by("a").agg(col("nope").sum().alias("t")),
            lambda f: f.select(col("b").sum().over("nope").alias("t")),
            lambda f: f.join(f, on="nope"),
        ],
    )
    def test_one_error_when_the_query_is_written(self, query):
        with pytest.raises(KeyError, match="Column 'nope' not found in schema"):
            query(_lazy())

    def test_a_name_must_be_text(self):
        with pytest.raises(TypeError, match="Expected a column name, got int"):
            _lazy().drop(1)


class TestJoinArguments:
    @pytest.mark.parametrize("how", ["semi", "anti"])
    def test_semi_and_anti(self, how):
        other = pd.DataFrame({"a": [1, 5]})
        got = _lazy().join(other, on="a", how=how).collect()
        kept = _frame()["a"].isin([1, 5])
        expected = _frame()[kept if how == "semi" else ~kept]
        tm.assert_frame_equal(got, expected.reset_index(drop=True))

    @pytest.mark.parametrize("how", ["full", "left_anti", "asof", "INNER", None])
    def test_how(self, how):
        with pytest.raises(ValueError, match="how must be one of"):
            _lazy().join(_lazy(), on="a", how=how)

    @pytest.mark.parametrize("on", [[], col("a"), [col("a")], 1])
    def test_keys_are_names(self, on):
        with pytest.raises(TypeError, match="on takes a column name or a list"):
            _lazy().join(_lazy(), on=on)

    @pytest.mark.parametrize("suffix", ["_r", ("a", "b", "c"), (None, "_r")])
    def test_suffix(self, suffix):
        # "_r" gave the columns "s_" and "sr"
        with pytest.raises(TypeError, match="suffix takes two texts"):
            _lazy().join(_lazy(), on="a", suffix=suffix)

    def test_on_and_left_on(self):
        with pytest.raises(ValueError, match="not both"):
            _lazy().join(_lazy(), on="a", left_on="a", right_on="a")

    @pytest.mark.parametrize("other", [[1, 2], pd.Series([1, 2], name="a")])
    def test_other(self, other):
        with pytest.raises(TypeError, match="join takes a LazyDataFrame"):
            _lazy().join(other, on="a")


class TestRowCounts:
    @pytest.mark.parametrize(
        "query",
        [
            lambda f, n: f.head(n),
            lambda f, n: f.tail(n),
            lambda f, n: f.limit(n),
            lambda f, n: f.top_k(n, by="a"),
            lambda f, n: f.bottom_k(n, by="a"),
            lambda f, n: f.group_by("s").head(n),
        ],
    )
    def test_whole_and_not_negative(self, query):
        assert len(query(_lazy(), np.int64(1)).collect()) >= 1
        with pytest.raises(TypeError, match="must be a whole number of rows"):
            query(_lazy(), 2.5)
        with pytest.raises(ValueError, match="must be non-negative"):
            query(_lazy(), -1)

    def test_positions_are_whole(self):
        with pytest.raises(TypeError, match="offset must be a whole number"):
            _lazy().slice(1.5)
        with pytest.raises(TypeError, match="length must be a whole number"):
            _lazy().slice(1, 1.5)
        with pytest.raises(TypeError, match="n must be a whole number"):
            _lazy().gather_every(1.5)


class TestNamesOfEagerPandas:
    @pytest.mark.parametrize(
        "name, here",
        [("merge", "join"), ("groupby", "group_by"), ("sort_values", "sort")],
    )
    def test_frame(self, name, here):
        with pytest.raises(AttributeError, match=f"it is called {here} here"):
            getattr(_lazy(), name)

    def test_column_as_attribute_or_item(self):
        with pytest.raises(AttributeError, match=r"col\('a'\)"):
            _lazy().a
        with pytest.raises(TypeError, match="is not indexed"):
            _lazy()["a"]

    def test_expression(self):
        with pytest.raises(AttributeError, match="it is called is_null here"):
            col("a").isna()
        assert not hasattr(col("a"), "nothing_like_it")

    def test_when_without_otherwise(self):
        with pytest.raises(AttributeError, match=r"finish it with \.otherwise"):
            when(col("a") > 1).then(1).alias("x")


WRONG = {
    "shift 1.5": (lambda: col("a").shift(1.5), TypeError, "periods must be a whole"),
    "diff text": (lambda: col("a").diff("1"), TypeError, "periods must be a whole"),
    "lag 1.5": (lambda: col("a").lag(1.5), TypeError, "n must be a whole"),
    "rolling -1": (lambda: col("a").rolling_mean(-1), ValueError, "window must be"),
    "rolling 1.5": (lambda: col("a").rolling_sum(1.5), TypeError, "window must be"),
    "min_periods": (
        lambda: col("a").rolling_sum(2, min_periods=-1),
        ValueError,
        "min_periods must be at least 0",
    ),
    "quantile 1.5": (lambda: col("a").quantile(1.5), ValueError, "q must be from 0"),
    "quantile list": (
        lambda: col("a").quantile([0.1, 0.5]),
        TypeError,
        "q must be one number",
    ),
    "interpolation": (
        lambda: col("a").quantile(0.5, "bogus"),
        ValueError,
        "interpolation must be one of",
    ),
    "inclusive": (
        lambda: col("a").between(1, 2, "bogus"),
        ValueError,
        "inclusive must be one of",
    ),
    "round 1.5": (lambda: col("a").round(1.5), TypeError, "decimals must be"),
    "ddof": (lambda: col("a").std(ddof=-1), ValueError, "ddof must be at least 0"),
    "cast name": (lambda: col("a").cast("floaty"), TypeError, "is not a dtype"),
    "cast None": (lambda: col("a").cast(None), TypeError, "None is not a dtype"),
    "isin text": (lambda: col("a").isin("abc"), TypeError, "isin takes a list"),
    "isin column": (lambda: col("a").isin(col("b")), TypeError, "isin takes a list"),
    "pattern": (lambda: col("s").str.contains(5), TypeError, "pattern must be text"),
    "prefix": (lambda: col("s").str.startswith(5), TypeError, "pattern must be text"),
    "fill": (lambda: col("s").str.center(5, "ab"), TypeError, "one character"),
    "width": (lambda: col("s").str.zfill("5"), TypeError, "width must be a whole"),
    "side": (lambda: col("s").str.pad(5, "x"), ValueError, "side must be one of"),
    "slice": (lambda: col("s").str.slice(1.5), TypeError, "start must be a whole"),
    "repeat": (lambda: col("s").str.repeat(-1), ValueError, "repeats must be"),
    "form": (lambda: col("s").str.normalize("NFX"), ValueError, "form must be"),
}


@pytest.mark.parametrize("name", list(WRONG))
def test_wrong_argument_is_refused_when_written(name):
    make, error, told = WRONG[name]
    with pytest.raises(error, match=told):
        make()


class TestConstants:
    """A constant is one value. An array beside a column was matched to the
    rows by position, also after a filter or a sort had moved them."""

    @pytest.mark.parametrize(
        "make",
        [
            lambda: lit([1, 2, 3, 4]),
            lambda: lit(np.arange(4)),
            lambda: col("a") + np.arange(4),
            lambda: np.arange(4) * col("a"),
            lambda: col("a") + pd.Series([1, 2, 3, 4]),
            lambda: pd.Series([1, 2, 3, 4]) + col("a"),
            lambda: col("a") > [1, 2, 3, 4],
            lambda: col("a").fill_null([0]),
            lambda: when(col("a") > 1).then([1]).otherwise(0),
        ],
    )
    def test_an_array_is_refused(self, make):
        with pytest.raises(TypeError, match="a constant in an expression is one"):
            make()

    def test_numpy_numbers_and_functions(self):
        frame = _lazy()
        got = frame.select(
            (np.int64(2) * col("a")).alias("twice"),
            (np.int64(2) < col("a")).alias("more"),
            np.sqrt(col("b")).alias("root"),
            np.abs(-col("a")).alias("size"),
            col("a").abs().alias("abs"),
        ).collect()
        expected = pd.DataFrame(
            {
                "twice": [6, 2, 4, 2],
                "more": [True, False, False, False],
                "root": np.sqrt(_frame()["b"]),
                "size": [3, 1, 2, 1],
                "abs": [3, 1, 2, 1],
            }
        )
        tm.assert_frame_equal(got, expected)
        with pytest.raises(TypeError, match="np.sin cannot be applied"):
            np.sin(col("a"))

    @pytest.mark.parametrize(
        "values",
        [
            [1, 3],
            (1, 3),
            {1, 3},
            frozenset([1, 3]),
            np.array([1, 3]),
            pd.Series([1, 3]),
            pd.Index([1, 3]),
            range(1, 4, 2),
            {1: "x", 3: "y"}.keys(),
        ],
    )
    def test_isin_takes_any_list_of_values(self, values):
        got = _lazy().filter(col("a").isin(values)).collect()
        assert got["a"].tolist() == [3, 1, 1]

    def test_text_functions_take_what_eager_takes(self):
        got = (
            _lazy()
            .select(
                col("s").str.startswith(("x", "z")).alias("starts"),
                col("s").str.repeat(col("a")).alias("repeated"),
            )
            .collect()
        )
        assert got["starts"].tolist() == [True, False, True, True]
        assert got["repeated"].tolist() == ["xxx", "y", "xx", "z"]
