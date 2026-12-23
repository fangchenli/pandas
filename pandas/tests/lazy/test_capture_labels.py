"""Choices and tables of columns share their values and tell writes of it."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy.capture.labels import (
    index_of,
    select,
    side_by_side,
    table,
    types_of,
)
from pandas.tests.lazy.capture_cases import (
    KINDS,
    example,
)


@pytest.mark.parametrize("labels", [["a", "b"], ["a", 1], [1, 2], [True, 1.5], []])
def test_index_of(labels):
    tm.assert_index_equal(index_of(labels, "name"), pd.Index(labels, name="name"))
    tm.assert_index_equal(index_of(labels), pd.Index(labels))


def test_index_of_is_not_shared():
    first = index_of(["a", "b"])
    first.name = "changed"
    assert index_of(["a", "b"]).name is None


@pytest.mark.parametrize("kind", KINDS)
def test_same_as_pandas(kind):
    df = example(kind)
    names = ["w", "g", "k"]
    tm.assert_frame_equal(select(df, names), df[names])
    renamed = select(df, names, ["x", 1, "z"])
    tm.assert_frame_equal(renamed, df[names].set_axis(["x", 1, "z"], axis=1))
    parts = [df[["w", "k"]], df[["g"]], df[["v", "t"]]]
    tm.assert_frame_equal(side_by_side(parts), pd.concat(parts, axis=1))
    columns = [df["t"], df["k"]]
    tm.assert_frame_equal(table(columns, ["t", "k"], df.index), df[["t", "k"]])
    assert types_of(df) == list(df.dtypes)


@pytest.mark.parametrize(
    "make",
    [
        lambda df: select(df, ["a", "b"]),
        lambda df: side_by_side([df, df.rename(columns={"a": "c", "b": "d"})]),
        lambda df: table([df["a"], df["b"]], ["a", "b"], df.index),
    ],
)
def test_writes_do_not_reach_the_other(make):
    df = pd.DataFrame({"a": np.arange(3), "b": np.arange(3)})
    out = make(df)
    assert np.shares_memory(out["a"].to_numpy(), df["a"].to_numpy())
    out.iloc[0, 0] = 99
    df.iloc[1, 1] = 77
    assert df["a"].tolist() == [0, 1, 2]
    assert out["a"].tolist() == [99, 1, 2]
    assert out["b"].tolist() == [0, 1, 2]
