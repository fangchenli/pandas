"""Queries over columns of less common types, found wrong by random queries."""

import datetime

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    scan,
)
from pandas.lazy.engine import group_batches
from pandas.lazy.optimize.constant_keys import ConstantKeyRemoval
from pandas.lazy.physical import batching

BUDGETS = [None, 30_000]


def _collect(query, budget):
    return query.collect(**({} if budget is None else {"memory_budget": budget}))


@pytest.fixture
def small_batches(monkeypatch):
    monkeypatch.setattr(batching, "MIN_STREAM_ROWS", 50)
    monkeypatch.setattr(batching, "STREAM_ROWS", 500)


@pytest.fixture(params=["no value", "few", "many"])
def categories(request, tmp_path):
    """Files of a categorical column, each with its own categories."""
    names = [f"c{i}" for i in range(300 if request.param == "many" else 3)]
    path = tmp_path / "files"
    path.mkdir()
    for i, used in enumerate([names[:0], names[:2], names, names[1:]]):
        if request.param == "no value":
            used = names[:0]
        codes = np.arange(900) % max(len(used), 1)
        column = pa.DictionaryArray.from_arrays(
            pa.array(codes, pa.int32(), mask=codes >= len(used)),
            pa.array(used, pa.string()),
        )
        rows = np.arange(900) + 900 * i
        pq.write_table(
            pa.table({"c": column, "row": rows}),
            path / f"{i}.parquet",
            row_group_size=250,
        )
    return path


@pytest.mark.parametrize("budget", BUDGETS)
@pytest.mark.parametrize(
    "query",
    [
        lambda t: t,
        lambda t: t.filter(col("row") % 7 == 0),
        lambda t: t.group_by("c").agg(col("row").sum().alias("s")),
        lambda t: t.select("c").distinct(),
        lambda t: t.sort("row", descending=True),
    ],
    ids=["all", "filter", "groups", "distinct", "sort"],
)
def test_categorical_of_several_files(categories, query, budget, small_batches):
    got = _collect(query(scan(f"{categories}/*.parquet")), budget)
    assert isinstance(got["c"].dtype, pd.CategoricalDtype)
    texts = pq.read_table(categories).to_pandas()
    texts["c"] = texts["c"].astype("str")
    expected = query(texts.lazy()).collect(optimize=False, use_physical_planner=False)
    got["c"] = got["c"].astype("str")
    tm.assert_frame_equal(got, expected)


def test_groups_of_two_row_groups_with_other_categories(categories, monkeypatch):
    monkeypatch.setattr(group_batches, "_SOME_GROUPS_MIN_ROWS", 0)
    monkeypatch.setattr(group_batches, "_FEW_GROUPS", 0)
    monkeypatch.setattr(group_batches, "_SOME_GROUPS", 1)
    query = scan(f"{categories}/*.parquet").group_by("c")
    query = query.agg(col("row").sum().alias("s"))
    total = pq.read_table(categories).to_pandas().dropna()["row"].sum()
    assert query.collect(memory_budget=10**9)["s"].sum() == total


def test_missing_categories_in_two_samples(tmp_path, monkeypatch):
    # (Arrow leaves the code of a missing value unset in the groups of a sample)
    monkeypatch.setattr(group_batches, "_SOME_GROUPS_MIN_ROWS", 0)
    monkeypatch.setattr(group_batches, "_FEW_GROUPS", 0)
    monkeypatch.setattr(group_batches, "_SOME_GROUPS", 1)
    rng = np.random.default_rng(0)
    schema = pa.schema(
        [("g", pa.int64()), ("c", pa.dictionary(pa.int32(), pa.string()))]
    )
    with pq.ParquetWriter(tmp_path / "t.parquet", schema) as writer:
        for n_values in (22, 50, 30, 40):
            codes = pa.array(
                rng.integers(0, n_values, 1_000),
                pa.int32(),
                mask=rng.random(1_000) < 0.4,
            )
            names = pa.array([f"c{i}" for i in rng.permutation(n_values)])
            column = pa.DictionaryArray.from_arrays(codes, names)
            writer.write_table(
                pa.table([rng.integers(0, 40, 1_000), column], schema=schema)
            )
    query = scan(tmp_path / "t.parquet").group_by("g", "c")
    got = query.agg(col("g").count().alias("n")).collect(memory_budget=10**9)
    frame = pq.read_table(tmp_path / "t.parquet").to_pandas()
    expected = frame.groupby(["g", "c"], sort=False, observed=True).size()
    assert got["n"].tolist() == expected.tolist()


def test_filter_beside_a_date_column(tmp_path, monkeypatch, small_batches):
    # a sample of the rows is filtered with all columns at hand, the date among them
    monkeypatch.setattr(group_batches, "_TABLE_MIN_ROWS", 0)
    monkeypatch.setattr(group_batches, "_FEW_GROUPS", 0)
    n = 4_000
    days = pa.array(np.arange(n) % 900, pa.int32()).cast(pa.date32())
    table = pa.table({"d": days, "g": np.arange(n), "row": np.arange(n)})
    pq.write_table(table, tmp_path / "t.parquet", row_group_size=500)
    rows, dates = col("row") < 3_000, col("d") >= datetime.date(1971, 1, 1)
    conditions = [rows, dates, rows & dates]
    for condition in conditions:
        got = (
            scan(tmp_path / "t.parquet")
            .filter(condition)
            .group_by("d", "g")
            .agg(col("row").sum().alias("s"))
            .collect(memory_budget=10**9)
        )
        keep = pd.Series(True, index=range(n))
        if condition is not conditions[1]:
            keep &= np.arange(n) < 3_000
        if condition is not conditions[0]:
            keep &= np.arange(n) % 900 >= 365
        frame = table.to_pandas()[keep]
        assert got["s"].tolist() == frame["row"].tolist()
        assert got["d"].tolist() == frame["d"].tolist()


@pytest.fixture
def with_nan():
    """An Arrow column with NaN beside missing values, and with those only."""
    k = np.arange(6_000) % 5_500
    values = np.where(k % 5 == 0, np.nan, k / 2)
    hidden = k % 50 == 0
    long = pa.array(k * 10**6, pa.duration("us"))
    columns = {
        "k": k,
        "long": long,
        "t": [f"t{i}" for i in k],
        "u": k.astype("uint64") + np.uint64(2**63),
    }
    return tuple(
        pa.table({**columns, "v": pa.array(values, mask=hidden, from_pandas=missing)})
        for missing in (False, True)
    )


@pytest.mark.parametrize("budget", BUDGETS)
@pytest.mark.parametrize("other", [None, ("u", "sum"), ("t", "n_unique")])
@pytest.mark.parametrize("func", ["mean", "sum", "count", "max", "first", "median"])
@pytest.mark.parametrize("key", ["k", "long"])
def test_nan_of_an_arrow_column(
    with_nan, key, func, other, budget, small_batches, tmp_path
):
    found = []
    for i, table in enumerate(with_nan):
        pq.write_table(table, tmp_path / f"{i}.parquet", row_group_size=1_000)
        aggs = [getattr(col("v"), func)().alias("m")]
        if other is not None:
            aggs.append(getattr(col(other[0]), other[1])().alias("o"))
        source = scan(tmp_path / f"{i}.parquet", dtype_backend="pyarrow")
        found.append(_collect(source.group_by(key).agg(*aggs), budget))
    tm.assert_frame_equal(*found)
    assert found[0]["m"].isna().sum() == (0 if func in ("sum", "count") else 1_100)


@pytest.mark.parametrize("dtype", ["int64[pyarrow]", "double[pyarrow]", "Int64"])
def test_sum_of_missing_values_beside_a_distinct_count(dtype):
    k = np.arange(40) % 4
    frame = pd.DataFrame(
        {
            "t": pd.Series([f"t{i}" for i in k], dtype="str"),
            "v": pd.array([None if i == 0 else i for i in k], dtype=dtype),
        }
    )
    got = (
        frame.lazy()
        .group_by("t")
        .agg(col("v").sum().alias("s"), col("t").n_unique().alias("n"))
        .collect()
    )
    expected = frame.groupby("t", sort=False)["v"].sum().reset_index(name="s")
    tm.assert_frame_equal(got[["t", "s"]], expected)


def test_projections_above_constant_keys_are_kept():
    # (a freed one would leave its id to another projection)
    from pandas.lazy import lit

    query = pd.DataFrame({"g": [1, 1, 2], "v": [1, 2, 3]}).lazy()
    query = query.with_columns(lit(1).alias("one")).group_by("one", "g")
    query = query.agg(col("v").sum().alias("s")).sort("s").filter(col("s") > 0)
    removal = ConstantKeyRemoval()
    removal.optimize(query._plan)
    assert len(removal._added) == 3
    assert all(id(project) == key for key, (project, _) in removal._added.items())
