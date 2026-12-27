"""Columns of whole numbers as one (backends/numpy/words.py)."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col
from pandas.lazy.backends.numpy import words


@pytest.fixture(params=[False, True])
def many_parts(request, monkeypatch):
    """The parts of a large column with few rows, on several threads."""
    if request.param:
        monkeypatch.setattr(words, "_PART_ROWS", 16)
        monkeypatch.setattr(words, "_MIN_ROWS", 50)


@pytest.mark.parametrize("n", [1, 2, 700, 20_000])
@pytest.mark.parametrize("n_values", [1, 30, 2**62])
def test_first_of_words(many_parts, n, n_values):
    rng = np.random.default_rng(n)
    values = rng.integers(0, n_values, n).astype(np.uint64)
    expected = np.sort(np.unique(values, return_index=True)[1])
    assert words.first_of_words(values).tolist() == expected.tolist()


@pytest.mark.parametrize(
    "values, ends",
    [
        ([3, 1, 2], (1, 3)),
        ([3.0, np.nan, -2.0], (-2, 3)),
        ([True, False], (0, 1)),
        ([-0.0, 0.0], (0, 0)),
        ([1.5, 2.0], None),
        ([1.0, 2.0, 2.5], None),
        ([1.0, np.inf], None),
        ([np.nan, np.nan], None),
        ([2**53], None),
        ([2.0**53], None),
        ([-(2**63), 2**63 - 1], None),
        ([], None),
        (["a"], None),
    ],
)
def test_whole_range(many_parts, values, ends):
    assert words.whole_range(np.array(values)) == ends


@pytest.mark.parametrize("dtype", ["i1", "i2", "i4", "i8", "u1", "u2", "u4", "u8"])
def test_int_range(dtype):
    ends = np.iinfo(dtype)
    assert words.int_range(np.array([ends.max] * 3, dtype)) == (ends.max, ends.max)
    both = np.array([ends.max, ends.min, 1], dtype)
    assert words.int_range(both) == (ends.min, ends.max)


@pytest.mark.parametrize("descending", [False, True])
def test_order_of_words(many_parts, descending):
    rng = np.random.default_rng(8)
    keys = [
        rng.integers(-3, 4, 500).astype(np.int16),
        np.where(rng.random(500) < 0.2, np.nan, rng.integers(-50, 9, 500)),
        rng.random(500) < 0.5,
    ]
    found = words.in_one_word(keys, descending=[descending] * 3)
    frame = pd.DataFrame(dict(enumerate(keys)))
    order = frame.sort_values([0, 1, 2], ascending=not descending, kind="stable").index
    tm.assert_numpy_array_equal(np.argsort(found, kind="stable"), order.to_numpy())
    assert words.in_one_word(keys, most_bits=10) is None


@pytest.mark.parametrize("n", [300, 30_000])
def test_distinct_of_several_columns(many_parts, n):
    rng = np.random.default_rng(n)
    frame = pd.DataFrame(
        {
            "a": np.where(rng.random(n) < 0.1, np.nan, rng.integers(0, 40, n)),
            "b": rng.random(n) < 0.5,
            "c": rng.integers(-9, 9, n),
            "row": np.arange(n),
        }
    )
    frame.loc[::50, "a"] = -0.0
    by = ["a", "b", "c"]
    tm.assert_frame_equal(
        frame[by].lazy().distinct().collect(),
        frame[by].drop_duplicates(ignore_index=True),
    )
    # (one that is no whole number)
    frame.loc[n - 1, "a"] = 0.5
    tm.assert_frame_equal(
        frame.lazy().distinct(*by).collect(),
        frame.drop_duplicates(by, ignore_index=True),
    )


@pytest.mark.parametrize("how", ["outer", "left"])
@pytest.mark.parametrize("gaps", [(), ("left",), ("right",), ("left", "right")])
def test_join_whose_order_and_columns_nobody_sees(how, gaps):
    # (TPC-DS q97)
    rng = np.random.default_rng(4)
    tables = {}
    for side, n in (("left", 9_000), ("right", 5_000)):
        table = pd.DataFrame(
            {
                "a": rng.integers(0, 90, n),
                "b": rng.integers(0, 90, n),
                "flag": rng.integers(0, 2, n),
            }
        )
        if side in gaps:
            table["a"] = table["a"].mask(rng.random(n) < 0.05)
        tables[side] = table.add_suffix(f"_{side}").drop_duplicates(ignore_index=True)
    on = [[f"{name}_{side}" for name in ("a", "b", "flag")] for side in tables]
    query = (
        tables["left"]
        .lazy()
        .join(tables["right"].lazy(), left_on=on[0], right_on=on[1], how=how)
        .select(
            col("b_left").is_null().alias("no_left"),
            col("b_right").is_null().alias("no_right"),
        )
        .group_by("no_left", "no_right")
        .agg(col("no_left").count().alias("n"))
        .sort("no_left", "no_right")
    )
    merged = tables["left"].merge(
        tables["right"], left_on=on[0], right_on=on[1], how=how
    )
    expected = (
        pd.DataFrame(
            {"no_left": merged["b_left"].isna(), "no_right": merged["b_right"].isna()}
        )
        .groupby(["no_left", "no_right"])
        .size()
        .reset_index(name="n")
    )
    tm.assert_frame_equal(query.collect(), expected, check_dtype=False)
