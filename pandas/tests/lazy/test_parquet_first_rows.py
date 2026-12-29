"""The first rows of a sort over a Parquet scan, read from the row groups that can hold
them (physical/scan/first_rows.py), a few rows read without the rest of their row
groups (parquet_late.py), and texts of which only empty ones are dropped
(parquet_filter.py)."""

import datetime as dt

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    scan,
)
from pandas.lazy.physical.scan import (
    first_rows,
    parquet_filter,
    parquet_late,
)

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

N = 6_000
GROUP = 300


@pytest.fixture(autouse=True)
def low_gates(monkeypatch):
    monkeypatch.setattr(first_rows, "_MIN_ROWS", 1)
    monkeypatch.setattr(parquet_late, "_FEW_OF_MIN_ROWS", 1)
    monkeypatch.setattr(parquet_filter, "_SHARED_TEXT_MIN_ROWS", 1)


@pytest.fixture
def read(monkeypatch):
    """How many row groups each scan was left with."""
    found = []
    narrowed = first_rows.with_first_rows

    def counted(scan, *args):
        out = narrowed(scan, *args)
        found.append(len(out.matching_groups()))
        return out

    monkeypatch.setattr("pandas.lazy.physical.scan.parquet.with_first_rows", counted)
    return found


def _table():
    rng = np.random.default_rng(5)
    # each row group has a range of its own, in no order, with ties across them
    starts = rng.permutation(N // GROUP).repeat(GROUP) * 50
    value = starts + rng.integers(0, 60, N)
    holes = rng.random(N) < 0.1
    seconds = pa.array(value * 86_400, pa.int64())
    floats = value / 4
    floats[holes] = np.nan
    return pa.table(
        {
            "int": value,
            "narrow": pa.array(value, pa.int16()),
            "unsigned": pa.array(value, pa.uint32()),
            "float": pa.array(value / 4 - 90),
            "nan": pa.array(floats),
            "holes": pa.array(value, pa.int64(), mask=holes),
            "s": seconds.cast(pa.timestamp("s")),
            "ms": seconds.cast(pa.timestamp("s")).cast(pa.timestamp("ms")),
            "us": pa.array(value * 7 - 10_000, pa.timestamp("us")),
            "ns": pa.array(value * 7 - 10_000, pa.timestamp("ns")),
            "ns_holes": pa.array(value * 7, pa.timestamp("ns"), mask=holes),
            "zoned": pa.array(value * 7, pa.timestamp("us", "America/New_York")),
            "date": pa.array(value.astype("int32")).cast(pa.date32()),
            "text": pa.array([f"{v:05d}" for v in value]),
            "some": pa.array(rng.choice(["", "a", "bc", "é"], N)),
            "row": np.arange(N),
        }
    )


@pytest.fixture(scope="module")
def path(tmp_path_factory):
    out = tmp_path_factory.mktemp("first") / "x.parquet"
    pq.write_table(_table(), out, row_group_size=GROUP)
    return str(out)


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    out = tmp_path_factory.mktemp("files")
    for i in range(3):
        part = _table().slice(i * 2_000, 2_000)
        pq.write_table(part, out / f"{i}.parquet", row_group_size=GROUP)
    return str(out / "*.parquet")


def _whole(query, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(first_rows, "_MIN_ROWS", 1 << 40)
        m.setattr(parquet_late, "_FEW_OF_MIN_ROWS", 1 << 40)
        m.setattr(parquet_filter, "_SHARED_TEXT_MIN_ROWS", 1 << 40)
        return query.collect()


KEYS = [n for n in _table().column_names if n not in ("text", "some", "row")]


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("k", [1, 10, 700])
def test_first_rows(path, read, monkeypatch, key, descending, k):
    query = scan(path).sort(key, descending=descending).head(k)
    result = query.collect()
    assert len(read) == 1
    if k < 100 and key != "unsigned":
        # (unsigned numbers are left alone)
        assert read[0] < 10
    tm.assert_frame_equal(result, _whole(query, monkeypatch))
    frame = pd.read_parquet(path)
    expected = frame.sort_values(key, ascending=not descending, kind="stable")
    assert result["row"].tolist() == expected["row"].head(k).tolist()


@pytest.mark.parametrize("descending", [False, True])
def test_several_files(folder, read, monkeypatch, descending):
    query = scan(folder).sort("us", descending=descending).head(20)
    tm.assert_frame_equal(query.collect(), _whole(query, monkeypatch))
    assert read[0] < 10


@pytest.mark.parametrize("key", ["int", "nan", "ns_holes"])
@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize(
    "test",
    [
        col("some") != "",
        col("some") == "bc",
        col("text").str.contains("77", regex=False),
        col("row") % 1_999 == 3,  # fewer rows than are wanted
        col("int") > 400,
        col("row") < 0,
    ],
    ids=["not empty", "text", "contains", "few", "above", "none"],
)
def test_filtered(path, monkeypatch, key, descending, test):
    by = [key, "some", "row"]
    query = scan(path).filter(test).sort(*by, descending=[descending] * 3).head(12)
    tm.assert_frame_equal(query.collect(), _whole(query, monkeypatch))
    narrow = query.select("some", key)
    tm.assert_frame_equal(narrow.collect(), _whole(narrow, monkeypatch))


@pytest.mark.parametrize("optimize", [True, False])
def test_row_numbers_of_the_file(path, optimize):
    query = scan(path).sort("int").head(5)
    result = query.collect(preserve_index=True, optimize=optimize)
    assert result.index.tolist() == result["row"].tolist()
    result = query.reset_index().collect(optimize=optimize)
    assert result.iloc[:, 0].tolist() == result["row"].tolist()


@pytest.mark.parametrize("first", [True, False])
def test_read_for_another_part_of_the_query_too(path, monkeypatch, first):
    top = scan(path).sort("int").head(5).select("int", "row")
    every = scan(path).group_by("int").agg(col("row").max().alias("last"))
    query = top.join(every, on="int") if first else every.join(top, on="int")
    query = query.sort("row")
    result = query.collect()
    assert len(result) == 5
    tm.assert_frame_equal(result, _whole(query, monkeypatch))
    frame = pd.read_parquet(path)
    last = frame.groupby("int")["row"].max()
    assert result["last"].tolist() == last[result["int"]].tolist()


def test_every_row_group_alike(tmp_path, read):
    # the bound would rule out nothing: no rows are read for it
    frame = pd.DataFrame({"x": np.tile(np.arange(100), 20)})
    frame.to_parquet(tmp_path / "x.parquet", row_group_size=100)
    result = scan(str(tmp_path / "x.parquet")).sort("x").head(5).collect()
    assert result["x"].tolist() == [0] * 5
    assert read == [20]


def test_missing_values_only(tmp_path, monkeypatch):
    values = [None] * 100 + list(range(300))
    table = pa.table({"x": pa.array(values, pa.int64()), "row": range(400)})
    pq.write_table(table, tmp_path / "x.parquet", row_group_size=100)
    query = scan(str(tmp_path / "x.parquet")).sort("x").head(350)
    tm.assert_frame_equal(query.collect(), _whole(query, monkeypatch))


@pytest.mark.parametrize("kind", [pa.string(), pa.large_string()])
def test_without_empty_texts(kind):
    texts = pa.array(["", "ab", "", "é", "c", "", "ddd"], kind)
    table = pa.table({"t": texts, "i": range(7)})
    for part in (table, table.slice(1), table.slice(2, 4)):
        for keep in ([1, 3], [1, 2, 3], [0, 3]):
            rows = pa.array(keep)
            taken = parquet_filter._gathered(part.combine_chunks(), rows)
            taken.validate(full=True)
            assert taken.equals(part.take(rows))
    shared = parquet_filter._without_empty(table.column("t"), np.array([1, 3, 4, 6]))
    assert shared.to_pylist() == ["ab", "é", "c", "ddd"]
    assert shared.buffers()[2].address == texts.buffers()[2].address
    assert parquet_filter._without_empty(table.column("t"), np.array([1, 4])) is None


def test_only_the_index_is_left():
    frame = pd.DataFrame({"s": [3, 1, 2], "t": list("abc")})
    for keys in ("s", ["s", "t"]):
        some = frame[["s"]] if keys == "s" else frame
        result = some.lazy().set_index(keys).collect()
        tm.assert_frame_equal(result, some.set_index(keys))


def test_dates_out_of_order_of_their_rows(tmp_path):
    days = [dt.date(2020, 1, 1) + dt.timedelta(i // 50 * 10) for i in range(500)]
    table = pa.table({"d": days[::-1], "row": range(500)})
    pq.write_table(table, tmp_path / "x.parquet", row_group_size=50)
    result = scan(str(tmp_path / "x.parquet")).sort("d").head(3).collect()
    assert result["row"].tolist() == [450, 451, 452]
