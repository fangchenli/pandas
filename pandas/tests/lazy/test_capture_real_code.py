"""What public notebooks run into (see lazy_dev/capture)."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy.capture import Capture
from pandas.lazy.capture.base import unwrap


@pytest.fixture
def sales():
    return pd.DataFrame({"y": [1, 1, 2], "g": ["f", "m", "f"], "n": [1, 2, 3]})


def _same(func, df):
    session = Capture()
    got = unwrap(func(session.pandas, session.frame(df.copy())))
    tm.assert_equal(got, func(pd, df.copy()))
    return session


@pytest.mark.parametrize(
    "step",
    [
        lambda column, k: (column * np.full(3, k)).sum(),
        lambda column, k: (column * np.full(3, k) + column).sum(),
        lambda column, k: (column + column * np.full(3, k)).max(),
        lambda column, k: (column * np.full(3, k)).quantile(0.5),
    ],
)
def test_arrays_in_a_loop(sales, step):
    # each product was one more column of the rows, below all of the later plans
    def program(pd_, df):
        column = df["n"] / 10
        return pd_.Series([step(column, k) for k in range(300)])

    _same(program, sales)


def test_rows_keep_few_columns_of_a_loop(sales):
    session = Capture()
    df = session.frame(sales)
    column = df["n"] / 10
    for k in range(100):
        (column * np.full(3, k) + column).sum()
    assert column._rows.n_added < 50


def test_many_arrays_assigned(sales):
    def program(pd_, df):
        for k in range(90):
            df[f"c{k}"] = df["n"] * np.full(3, k)
        return df[["n", "c7", "c89"]].sort_values("c7", ascending=False)

    _same(program, sales)


def test_the_name_of_the_columns_is_cleared(sales):
    def program(pd_, df):
        table = df.pivot_table(index="y", columns="g", values="n")
        table.columns.name = None
        return table.reset_index()

    _same(program, sales)


def test_column_with_an_underscore(sales):
    def program(pd_, df):
        both = df.merge(df, on="y", how="outer", indicator=True)
        return both._merge.astype(str)

    _same(program, sales)
    with pytest.raises(AttributeError, match="_nothing"):
        Capture().frame(sales)._nothing


@pytest.mark.parametrize("keys", [["y"], [[1, 2, 1]]])
def test_class_of_groups(sales, keys):
    frame, series = pd.api.typing.DataFrameGroupBy, pd.api.typing.SeriesGroupBy
    groups = Capture().frame(sales).groupby(*keys)
    assert isinstance(groups, frame)
    assert not isinstance(groups, series)
    assert isinstance(groups[["n"]], frame)
    assert isinstance(groups["n"], series)
    assert not isinstance(groups["n"], frame)


def test_functions_of_the_real_pandas(sales):
    real = pd
    _same(lambda _, df: real.pivot_table(df, index=["y"], values=["n"]), sales)


def test_finalize_passes_attrs_on(sales):
    given = sales.copy()
    given.attrs["source"] = "a file"
    out = Capture().frame(sales).__finalize__(given)
    assert unwrap(out).attrs == {"source": "a file"}


@pytest.mark.parametrize("key", [slice(1, 3), slice(None, None, 2), slice(-2, None)])
def test_slice_of_ready_rows(sales, key):
    session = _same(lambda _, df: df["n"][key] + 1, sales)
    assert session.fallbacks == []
