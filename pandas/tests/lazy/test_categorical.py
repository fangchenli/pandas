"""Categorical columns: the plan names the CategoricalDtype, and every mode
returns it, with the column's categories in their order, for as long as an
operation hands the column on as it is."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
import pandas.lazy as pl
from pandas.lazy import col
from pandas.lazy.backends.convert import LazyFallbackWarning

pytest.importorskip("pyarrow")

pytestmark = pytest.mark.filterwarnings(
    "ignore::pandas.lazy.backends.convert.LazyFallbackWarning"
)

MODES = {
    "default": {"use_physical_planner": False},
    "default unoptimized": {"use_physical_planner": False, "optimize": False},
    "physical": {"use_physical_planner": True},
    "physical unoptimized": {"use_physical_planner": True, "optimize": False},
}
COLUMNS = ["text", "ordered", "number", "bins", "mixed"]


def _frame(missing):
    rng = np.random.default_rng(0)
    rows = 60
    frame = pd.DataFrame(
        {
            "k": rng.integers(0, 5, rows),
            "x": rng.normal(size=rows),
            "text": pd.Categorical(rng.choice(list("pqr"), rows)),
            # categories in an order of their own, not the values' order
            "ordered": pd.Categorical(
                rng.choice(list("abc"), rows), categories=list("cba"), ordered=True
            ),
            "number": pd.Categorical(rng.integers(0, 4, rows)),
            # categories Arrow has no type for: intervals (what ``pd.cut``
            # gives) and text mixed with numbers
            "bins": pd.cut(rng.normal(size=rows), 3),
            "mixed": pd.Categorical(
                rng.choice(np.array([1, "a", 2.5], dtype=object), rows),
                categories=["a", 2.5, 1],
            ),
        }
    )
    if missing:
        for name in COLUMNS:
            frame.loc[rng.random(rows) < 0.2, name] = np.nan
    return frame


def _check(query, dtype=None, column=None):
    """Every mode returns the planned dtypes and the same rows."""
    planned = {
        name: field.to_pandas_dtype() for name, field in query.schema.fields.items()
    }
    if column is not None:
        assert planned[column] == dtype
    results = {mode: query.collect(**kwargs) for mode, kwargs in MODES.items()}
    by = list(planned)
    reference = results["default"].sort_values(by, ignore_index=True)
    for mode, got in results.items():
        assert dict(got.dtypes) == planned, mode
        for name, dtype in planned.items():
            if isinstance(dtype, pd.CategoricalDtype):
                # also in the same order (an unordered dtype compares equal
                # to one with its categories in another order)
                assert list(got[name].cat.categories) == list(dtype.categories)
        tm.assert_frame_equal(got.sort_values(by, ignore_index=True), reference)
    return results["default"]


OPERATIONS = {
    "select": lambda f, c: f.select(c, "x"),
    "filter": lambda f, c: f.filter(col("x") > 0),
    "sort": lambda f, c: f.sort(c),
    "head": lambda f, c: f.head(5),
    "tail": lambda f, c: f.tail(5),
    "reverse": lambda f, c: f.reverse(),
    "distinct": lambda f, c: f.select(c).distinct(),
    "group key": lambda f, c: f.group_by(c).agg(col("x").sum().alias("s")),
    "grouped first": lambda f, c: f.group_by("k").agg(col(c).first().alias(c)),
    "grouped last": lambda f, c: f.group_by("k").agg(col(c).last().alias(c)),
    "whole first": lambda f, c: f.select(col(c).first().alias(c)),
    "whole last": lambda f, c: f.select(col(c).last().alias(c)),
    "shift": lambda f, c: f.select(col(c).shift(1).alias(c)),
    "ffill": lambda f, c: f.select(col(c).ffill().alias(c)),
    "when": lambda f, c: f.select(
        pl.when(col("x") > 0).then(col(c)).otherwise(col(c)).alias(c)
    ),
    "concat": lambda f, c: pl.concat([f, f]),
    "self join": lambda f, c: f.join(
        f.select(c, col("x").alias("x2")).distinct(c), on=c
    ),
    "join a group-by": lambda f, c: f.join(
        f.group_by(c).agg(col("x").min().alias("m")), on=c
    ),
}


@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("column", COLUMNS)
@pytest.mark.parametrize("operation", OPERATIONS)
def test_the_column_stays_its_categorical(missing, column, operation):
    frame = _frame(missing)
    query = OPERATIONS[operation](frame.lazy(), column)
    _check(query, frame[column].dtype, column)


@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("how", ["inner", "left", "outer"])
def test_join_payload(missing, how):
    frame = _frame(missing)
    other = (
        frame[["k", "text", "ordered"]]
        .drop_duplicates("k")
        .rename(columns={"text": "t2", "ordered": "o2"})
    )
    other = other[other["k"] < 3]
    got = _check(frame.lazy().join(other.lazy(), on="k", how=how))
    assert got["t2"].dtype == frame["text"].dtype
    assert got["o2"].dtype == frame["ordered"].dtype


def test_extremes_of_an_ordered_categorical():
    frame = _frame(False)
    dtype = frame["ordered"].dtype
    got = _check(
        frame.lazy()
        .group_by("k")
        .agg(col("ordered").min().alias("lo"), col("ordered").max().alias("hi")),
    )
    eager = frame.groupby("k", observed=True)["ordered"].agg(["min", "max"])
    got = got.sort_values("k", ignore_index=True)
    assert got["lo"].dtype == dtype
    assert got["lo"].tolist() == eager["min"].tolist()
    assert got["hi"].tolist() == eager["max"].tolist()
    whole = _check(frame.lazy().select(col("ordered").max().alias("hi")).head(1))
    assert whole["hi"].dtype == dtype
    assert whole["hi"].iloc[0] == frame["ordered"].max()


def test_extremes_of_an_unordered_categorical_are_refused():
    query = _frame(False).lazy().select(col("text").max().alias("hi"))
    for kwargs in MODES.values():
        with pytest.raises(TypeError, match="not ordered"):
            query.collect(**kwargs)


def test_operations_on_the_values_drop_the_categorical():
    frame = _frame(False)
    got = _check(
        frame.lazy().select(
            col("text").str.upper().alias("upper"),
            (col("text") == "p").alias("is_p"),
            col("text").is_null().alias("missing"),
            col("text").count().alias("n"),
        )
    )
    assert not any(isinstance(t, pd.CategoricalDtype) for t in got.dtypes)
    assert got["upper"].tolist() == frame["text"].str.upper().tolist()


@pytest.mark.parametrize(
    "first, second, expected",
    [
        (["a", "b"], ["c"], "str"),
        (["a", None], ["c"], "str"),
        ([1, 2], [3], "float64"),
        ([1, None], [3], "float64"),
        ([True, None], [False], "boolean"),
    ],
)
def test_concat_of_different_categories(first, second, expected):
    # eager makes one plain column of the values too, typed from the data
    # (int64 without a missing value); lazy always leaves room for one
    a = pd.DataFrame({"c": pd.Categorical(first)})
    b = pd.DataFrame({"c": pd.Categorical(second)})
    got = _check(pl.concat([a.lazy(), b.lazy()]))
    assert str(got["c"].dtype) == expected
    eager = pd.concat([a, b], ignore_index=True)["c"]
    assert got["c"].isna().tolist() == eager.isna().tolist()
    assert got["c"].dropna().tolist() == eager.dropna().tolist()


def test_concat_of_the_same_categories():
    dtype = pd.CategoricalDtype(["b", "a"], ordered=True)
    a = pd.DataFrame({"c": pd.Categorical(["a", "b"], dtype=dtype)})
    b = pd.DataFrame({"c": pd.Categorical(["b"], dtype=dtype)})
    got = _check(pl.concat([a.lazy(), b.lazy()]), dtype, "c")
    assert got["c"].tolist() == ["a", "b", "b"]


def test_bins_of_cut_are_planned():
    # the categories are intervals, which Arrow has no type for: the plan
    # names the categorical and the reference evaluator runs it
    values = pd.Series(np.random.default_rng(1).normal(size=200))
    frame = pd.DataFrame({"bin": pd.cut(values, 4), "x": values})
    query = frame.lazy().group_by("bin").agg(col("x").sum().alias("x"))
    assert query.schema.fields["bin"].to_pandas_dtype() == frame["bin"].dtype
    with tm.assert_produces_warning(LazyFallbackWarning, match="categories"):
        with pd.option_context("compute.lazy.fallback_warnings", True):
            got = query.collect()
    expected = frame.groupby("bin", observed=True).sum().reset_index()
    tm.assert_frame_equal(got.sort_values("bin", ignore_index=True), expected)


@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("column", ["text", "ordered", "number"])
@pytest.mark.parametrize("func", ["eq", "ne"])
def test_comparison_with_a_value_on_the_codes(missing, column, func):
    frame = _frame(missing)
    for value in [*frame[column].cat.categories, "absent", 99]:
        query = frame.lazy().select(
            getattr(col(column), f"__{func}__")(value).alias("hit")
        )
        expected = getattr(frame[column], f"__{func}__")(value).to_numpy()
        for mode, kwargs in MODES.items():
            got = query.collect(**kwargs)["hit"].to_numpy()
            tm.assert_numpy_array_equal(got, expected, err_msg=mode)


def test_comparison_on_the_codes_of_two_dictionaries():
    # a concat of different categories: one dictionary a piece
    first = pd.DataFrame({"c": pd.Categorical(["a", "b", None])})
    second = pd.DataFrame({"c": pd.Categorical(["b", "c", "b"])})
    query = pl.concat([first.lazy(), second.lazy()]).filter(col("c") == "b")
    got = query.collect()
    assert list(got["c"].astype(object)) == ["b", "b", "b"]


def test_statistics_of_a_categorical_from_its_codes():
    from pandas.lazy.optimize.cardinality import compute_column_stats

    codes = np.random.default_rng(0).integers(-1, 40, 200_000)
    column = pd.Series(pd.Categorical.from_codes(codes, [f"k{i}" for i in range(50)]))
    stats = compute_column_stats(column)
    assert stats.ndv == 40
    assert stats.null_count == pytest.approx((codes == -1).sum(), rel=0.1)
    small = compute_column_stats(column.head(100))
    assert small.ndv == column.head(100).nunique()


@pytest.mark.parametrize("ordered", [True, False])
def test_grouped_categorical_on_codes(ordered):
    # groups with a missing value first, groups of only missing values
    rng = np.random.default_rng(3)
    rows = 5_000
    codes = rng.integers(-1, 30, rows)
    keys = rng.integers(0, 400, rows)
    codes[keys < 10] = -1
    categories = [f"c{i:02d}" for i in range(40)][::-1]
    frame = pd.DataFrame(
        {
            "k": keys,
            "c": pd.Categorical.from_codes(codes, categories, ordered=ordered),
        }
    )
    funcs = ["first", "count", "last", "n_unique"] + (["min", "max"] if ordered else [])
    query = (
        frame.lazy()
        .group_by("k")
        .agg(*(getattr(col("c"), f)().alias(f) for f in funcs))
    )
    got = _check(query).set_index("k").sort_index()
    grouped = frame.groupby("k", observed=True)["c"]
    for f in funcs:
        expected = grouped.agg("nunique" if f == "n_unique" else f)
        tm.assert_series_equal(got[f], expected, check_names=False)


@pytest.mark.parametrize("physical", [True, False])
def test_dictionary_of_unsigned_indices(physical):
    # Arrow allows unsigned indices, which cannot hold the -1 of a missing row
    import pyarrow as pa

    indices = pa.array([0, 1, None, 1, 0, 2], pa.uint8())
    column = pa.DictionaryArray.from_arrays(indices, pa.array(["x", "y", "z"]))
    frame = pd.DataFrame(
        {"g": [1, 1, 2, 2, 3, 3], "c": pd.arrays.ArrowExtensionArray(column)}
    )
    funcs = ["first", "last", "n_unique", "count"]
    got = (
        frame.lazy()
        .group_by("g")
        .agg(*(getattr(col("c"), f)().alias(f) for f in funcs))
        .sort("g")
        .collect(use_physical_planner=physical)
    )
    assert got["first"].tolist() == ["x", "y", "x"]
    assert got["last"].tolist() == ["y", "y", "z"]
    assert got["n_unique"].tolist() == [2, 1, 2]
    assert got["count"].tolist() == [2, 1, 2]
    by_value = frame.lazy().group_by("c").agg(col("g").sum().alias("s")).collect()
    assert by_value.set_index("c")["s"].to_dict() == {"x": 4, "y": 3, "z": 3}


@pytest.mark.parametrize("physical", [True, False])
def test_filled_categorical_sorts_by_its_categories(physical):
    # Arrow's fill_null of a dictionary orders it by appearance
    frame = pd.DataFrame(
        {"g": pd.Categorical(["z", None, "w", "x", "z"], list("wxyz")), "v": range(5)}
    )
    filled = frame.lazy().select(col("g").fill_null("w").alias("g"), col("v"))
    got = filled.sort("g").collect(use_physical_planner=physical)
    assert got["g"].tolist() == ["w", "w", "x", "z", "z"]
    summed = (
        filled.group_by("g")
        .agg(col("v").sum().alias("s"))
        .sort("g")
        .collect(use_physical_planner=physical)
    )
    assert summed["g"].tolist() == ["w", "x", "z"]


@pytest.mark.parametrize("ordered", [False, True])
def test_join_on_numbers_in_key_order(ordered):
    # both sides in key order go to pandas' merge, which could not build its
    # join index from an Arrow dictionary of numbers
    keys = pd.Categorical([5, 6, 6, 7], ordered=ordered)
    frame = pd.DataFrame({"q": keys, "k": [1, 2, 3, 4]})
    least = frame.lazy().group_by("q").agg(col("k").min().alias("m"))
    got = _check(frame.lazy().join(least, on="q"))
    assert got["m"].tolist() == [1, 2, 2, 4]
