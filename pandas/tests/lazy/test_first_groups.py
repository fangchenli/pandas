"""Group-bys under a limit without a sort: rows of groups that come after the wanted
ones are left out (planning/first_groups.py)."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    lit,
    scan,
)
from pandas.lazy.backends.numpy import core
from pandas.lazy.planning import first_groups

pytest.importorskip("pyarrow")

N = 5_000


@pytest.fixture(autouse=True)
def low_gates(monkeypatch):
    monkeypatch.setattr(first_groups, "_MIN_ROWS", 1)
    monkeypatch.setattr(first_groups, "_SAMPLE_ROWS", 200)


@pytest.fixture
def tests(monkeypatch):
    """The conditions that were added."""
    found = []
    add = first_groups._with_test

    def noted(source, test):
        found.append(test._ir.args[0].name)
        return add(source, test)

    monkeypatch.setattr(first_groups, "_with_test", noted)
    return found


def _frame():
    rng = np.random.default_rng(3)
    user = rng.integers(0, 400, N)
    text = np.array(["", "a", "é", "long text"], dtype=object)[rng.integers(0, 4, N)]
    text[rng.random(N) < 0.2] = None
    return pd.DataFrame(
        {
            "user": user * 10**15 - 2 * 10**17,
            "small": user.astype(np.int16),
            "name": pd.Series([f"n{u}" if u % 7 else None for u in user], dtype="str"),
            "text": pd.Series(text, dtype="str"),
            "float": np.where(user % 5 == 0, np.nan, user / 2),
            "day": pd.Timestamp("2024-01-01") + pd.to_timedelta(user % 50, unit="D"),
            "few": user % 3,
            "x": rng.normal(size=N),
            "row": np.arange(N),
        }
    )


@pytest.fixture(scope="module")
def frame():
    return _frame()


@pytest.fixture(scope="module", params=["memory", "file"])
def table(request, frame, tmp_path_factory):
    if request.param == "memory":
        return frame.lazy()
    path = tmp_path_factory.mktemp("groups") / "x.parquet"
    frame.to_parquet(path, row_group_size=450)
    return scan(str(path))


def _expected(frame, keys, k, offset=0):
    grouped = frame.groupby(keys, sort=False).agg(
        n=("row", "count"), total=("x", "sum"), first=("row", "first")
    )
    return grouped.reset_index().iloc[offset : offset + k].reset_index(drop=True)


AGGS = (
    col("row").count().alias("n"),
    col("x").sum().alias("total"),
    col("row").first().alias("first"),
)


@pytest.mark.parametrize(
    "keys, tested",
    [
        (["user"], "user"),
        (["small", "text"], "small"),
        (["text", "name"], "name"),
        (["name", "day"], "name"),
        (["day", "few", "user"], "user"),
        (["user", "float"], None),
        (["few"], None),
        (["text"], None),
        (["day"], None),
    ],
)
@pytest.mark.parametrize("k", [1, 10])
def test_first_groups(table, frame, tests, keys, tested, k):
    result = table.group_by(*keys).agg(*AGGS).head(k).collect()
    tm.assert_frame_equal(result, _expected(frame, keys, k))
    if k == 10:  # (one group may be few rows of any table)
        assert tests == ([] if tested is None else [tested])


def test_offset_and_more_steps(table, frame, tests):
    query = (
        table.filter(col("text") != "a")
        .with_columns((col("x") * 2).alias("twice"), col("user").alias("who"))
        .filter(col("row") % 3 != 1)
        .group_by("who", "text")
        .agg(col("twice").sum().alias("t"), col("few").n_unique().alias("u"))
        .slice(3, 5)
    )
    some = frame[(frame["text"] != "a") & (frame["row"] % 3 != 1)]
    grouped = some.assign(twice=some["x"] * 2, who=some["user"]).groupby(
        ["who", "text"], sort=False
    )
    expected = grouped.agg(t=("twice", "sum"), u=("few", "nunique")).reset_index()
    result = query.collect()
    tm.assert_frame_equal(result, expected.iloc[3:8].reset_index(drop=True))
    assert tests == ["user"]


@pytest.mark.parametrize(
    "change",
    [
        # what a row holds, or whether it is there, depends on others
        lambda t: t.with_columns(col("row").shift(1).alias("row")),
        lambda t: t.with_columns(col("x").cum_sum().alias("x")),
        lambda t: t.filter(col("x") > col("x").mean()),
        lambda t: t.sort("x"),
        lambda t: t.head(4_000),
        # the key is computed
        lambda t: t.with_columns((col("user") + 1).alias("user")),
        # the first rows have too few groups
        lambda t: t.filter(col("row") >= 190),
    ],
    ids=["shift", "cumsum", "mean", "sort", "head", "computed", "late rows"],
)
def test_not_where_other_rows_count(table, monkeypatch, tests, change):
    query = change(table).group_by("user").agg(*AGGS).head(10)
    result = query.collect()
    assert tests == []
    monkeypatch.setattr(first_groups, "_MIN_ROWS", 1 << 40)
    tm.assert_frame_equal(result, query.collect())


def test_a_changed_table_is_read_again(tests):
    # the values are those of the run, not of an earlier one
    values = np.arange(1_000) % 100
    held = np.column_stack([values, np.ones(1_000, dtype=np.int64)])
    frame = pd.DataFrame(held, columns=["k", "x"], copy=False)
    query = frame.lazy().group_by("k").agg(col("x").sum().alias("n")).head(3)
    assert query.collect()["k"].tolist() == [0, 1, 2]
    held[:, 0] = values[::-1]
    assert query.collect()["k"].tolist() == [99, 98, 97]
    assert tests == ["k", "k"]


def test_limit_after_a_filter_on_the_groups(table, frame, tests):
    query = table.group_by("user").agg(*AGGS).filter(col("n") > lit(14)).head(4)
    expected = _expected(frame, ["user"], N)
    expected = expected[expected["n"] > 14].head(4).reset_index(drop=True)
    tm.assert_frame_equal(query.collect(), expected)
    assert tests == []


@pytest.mark.parametrize(
    "names", [["user"], ["text", "float"], ["few"], ["day", "few"]]
)
@pytest.mark.parametrize("k", [1, 4, 30])
def test_distinct(table, frame, monkeypatch, names, k):
    read = []
    limited = first_groups._limited
    monkeypatch.setattr(
        first_groups, "_limited", lambda s: read.append(None) or limited(s)
    )
    query = table.filter(col("row") % 2 == 0).select(*names).distinct().slice(1, k)
    some = frame[frame["row"] % 2 == 0][names].drop_duplicates()
    expected = some.iloc[1 : k + 1].reset_index(drop=True)
    tm.assert_frame_equal(query.collect(), expected)
    assert len(read) == 1
    result = table.select(*names).distinct().head(k).collect()
    expected = frame[names].drop_duplicates().head(k).reset_index(drop=True)
    tm.assert_frame_equal(result, expected)
    result = table.distinct(*names).head(k).collect()
    expected = frame.drop_duplicates(names).head(k).reset_index(drop=True)
    tm.assert_frame_equal(result, expected)


@pytest.mark.parametrize("dtype", ["i1", "i2", "i4", "i8", "u1", "u2", "u4", "u8"])
@pytest.mark.parametrize("step", [1, 3])
def test_isin_of_a_few_integers(monkeypatch, dtype, step):
    monkeypatch.setattr(core, "_ISIN_HASHED_MIN_ROWS", 1)
    monkeypatch.setattr(core, "_ISIN_PARALLEL_MIN_ROWS", 100)
    info = np.iinfo(dtype)
    rng = np.random.default_rng(1)
    pool = rng.integers(info.min, info.max, 90, dtype=dtype, endpoint=True)
    pool[:2] = info.min, info.max
    column = rng.choice(pool, 3_000)[::step]
    for n in (1, 2, 40, 64, 70):
        result = core.numpy_isin(column, values=pool[:n].tolist())
        tm.assert_numpy_array_equal(result, np.isin(column, pool[:n]))
        if n < 65:
            assert core._hashed_isin(column, pool[:n]) is not None
