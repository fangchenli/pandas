"""
Number columns of a file read whole, each thread writing to its place in the result
(``PhysicalParquetScan._read_numbers``), the memory of results, and what is kept of
files between queries (``backends/parquet_files.py``).
"""

import os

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
from pandas.lazy.backends import (
    convert,
    parquet_files,
)
from pandas.lazy.physical import scans

N = 5_000


@pytest.fixture(autouse=True)
def small(monkeypatch):
    monkeypatch.setattr(scans, "_PLACED_MIN_ROWS", 1)
    monkeypatch.setattr(scans, "_PLACED_ROWS", 700)
    monkeypatch.setattr(convert, "_PARALLEL_JOIN_MIN_BYTES", 1)


@pytest.fixture
def placed(monkeypatch):
    """The columns read by ``_read_numbers``, a set a scan."""
    found = []
    whole = scans.PhysicalParquetScan._read_numbers

    def recorded(self, dataset):
        out = whole(self, dataset)
        found.append(set(out))
        return out

    monkeypatch.setattr(scans.PhysicalParquetScan, "_read_numbers", recorded)
    return found


@pytest.fixture
def frame():
    rng = np.random.default_rng(1)
    ints = rng.integers(-100, 100, N)
    floats = rng.normal(size=N)
    floats[rng.random(N) < 0.1] = np.nan
    days = pd.Series(pd.Timestamp("2020") + pd.to_timedelta(ints, unit="D"))
    out = pd.DataFrame(
        {
            "i8": ints.astype("int8"),
            "text": pd.Series([f"t{i}" for i in ints], dtype="str"),
            "i64": ints * 10**15,
            "u32": (ints + 100).astype("uint32"),
            "f64": floats,
            "f32": floats.astype("float32"),
            "bool": ints > 0,
            "day": days,
            "ns": days.astype("M8[ns]"),
            "zone": days.dt.tz_localize("UTC"),
            "gap": days.where(ints > 0),
            "masked": pd.array(ints, dtype="Int64"),
        }
    )
    return out


NUMBERS = {"i8", "i64", "u32", "f64", "f32", "day", "ns", "gap"}


@pytest.mark.parametrize("row_group_size", [130, 1_000, N])
def test_as_eager_reads(frame, tmp_path, placed, row_group_size):
    path = tmp_path / "t.parquet"
    frame.to_parquet(path, index=False, row_group_size=row_group_size)
    result = scan(path).collect()
    tm.assert_frame_equal(result, pd.read_parquet(path))
    # (those of the other columns read none)
    assert placed == [NUMBERS, set()]


def test_all_numbers(frame, tmp_path, placed):
    path = tmp_path / "t.parquet"
    frame.to_parquet(path, index=False, row_group_size=900)
    result = scan(path).select("f64", "i8").collect()
    tm.assert_frame_equal(result, pd.read_parquet(path)[["f64", "i8"]])
    assert placed == [{"f64", "i8"}]


def test_row_numbers(frame, tmp_path, placed):
    path = tmp_path / "t.parquet"
    frame.to_parquet(path, index=False, row_group_size=900)
    result = scan(path).select("i8", "text").reset_index().collect()
    expected = pd.read_parquet(path)[["i8", "text"]].reset_index()
    tm.assert_frame_equal(result, expected)
    assert placed[0] == {"i8"}


@pytest.mark.parametrize("statistics", [True, False])
@pytest.mark.parametrize("kind", [pa.int32(), pa.float64(), pa.timestamp("us")])
def test_missing(tmp_path, placed, statistics, kind):
    rng = np.random.default_rng(2)
    values = pa.array(rng.integers(0, 9, N), mask=rng.random(N) < 0.2)
    if pa.types.is_timestamp(kind):
        values = values.cast(pa.int64())
    table = pa.table({"x": values.cast(kind), "y": np.arange(N)})
    path = tmp_path / "t.parquet"
    pq.write_table(table, path, row_group_size=600, write_statistics=statistics)
    result = scan(path).collect()
    expected = pd.read_parquet(path)
    if statistics or kind != pa.int32():
        tm.assert_frame_equal(result, expected)
    else:
        # (integers that turn out to have missing values: all read as before)
        tm.assert_series_equal(result["y"], expected["y"])
        assert result["x"].isna().sum() == expected["x"].isna().sum()
        assert placed == [set()]


def test_files_of_other_types(tmp_path, placed):
    pq.write_table(pa.table({"x": [1, 2], "y": [1, 2]}), tmp_path / "a.parquet")
    other = pa.table({"x": pa.array([3], pa.int32()), "y": [3]})
    pq.write_table(other, tmp_path / "b.parquet")
    result = scan(str(tmp_path / "*.parquet")).collect()
    expected = pd.DataFrame({"x": [1, 2, 3], "y": [1, 2, 3]})
    tm.assert_frame_equal(result, expected)
    assert placed[0] == {"y"}


@pytest.mark.parametrize("kept_open", [0, 32])
def test_many_files(frame, tmp_path, placed, kept_open, monkeypatch):
    monkeypatch.setattr(scans, "_FILES_KEPT_OPEN", kept_open)
    frame = frame[["i8", "f64", "text"]]
    for i in range(10):
        part = frame.iloc[i * N // 10 : (i + 1) * N // 10]
        part.to_parquet(tmp_path / f"{i}.parquet", index=False, row_group_size=90)
    result = scan(str(tmp_path / "*.parquet")).collect()
    tm.assert_frame_equal(result, frame)
    assert placed[0] == {"i8", "f64"}


class TestMemoryOfTheResult:
    @pytest.fixture
    def path(self, frame, tmp_path):
        frame.to_parquet(tmp_path / "t.parquet", index=False, row_group_size=900)
        return tmp_path / "t.parquet"

    @pytest.mark.parametrize(
        "query",
        [
            lambda t: t.select("i64", "f64"),
            lambda t: t.select("i64", col("i64").alias("b"), col("i64").alias("c")),
            lambda t: t.select("i64", col("i64").cast("int64[pyarrow]").alias("b")),
            lambda t: t.select("f64", "text", "masked", "zone", "bool"),
            lambda t: t.with_columns((col("i64") + 0).alias("b")),
            lambda t: t.with_columns(col("f64").fill_null(0.0).alias("b")),
            lambda t: t.limit(10),
            lambda t: t.filter(col("i8") > 5),
            lambda t: t.reset_index(),
        ],
    )
    def test_columns_do_not_share_it(self, path, query):
        result = query(scan(path)).collect()
        before = result.copy(deep=True)
        for i, dtype in enumerate(result.dtypes):
            if dtype.kind not in "iuf" or not isinstance(dtype, np.dtype):
                continue
            result.isetitem(i, result.iloc[:, i])
            result.iloc[0, i] = 7
            rest = [j for j in range(result.shape[1]) if j != i]
            tm.assert_frame_equal(result.iloc[:, rest], before.iloc[:, rest])
            result.iloc[0, i] = before.iloc[0, i]

    def test_two_results(self, path):
        first, second = (scan(path).select("i64", "f64").collect() for _ in range(2))
        first.iloc[:, 0] = 0
        tm.assert_frame_equal(second, pd.read_parquet(path)[["i64", "f64"]])

    def test_not_copied(self, path, monkeypatch):
        copied = []
        monkeypatch.setattr(convert, "_copied", lambda x: copied.append(x) or x.copy())
        scan(path).select("i64", "f64").collect()
        assert not copied
        scan(path).select("i64", col("i64").alias("b")).collect()
        assert len(copied) == 2

    def test_a_frame_is_copied(self, frame):
        frame = frame[["i64"]].copy()
        result = frame.lazy().select("i64").collect()
        result.iloc[0, 0] = 7
        assert frame.iloc[0, 0] != 7

    def test_alone_in_memory(self):
        whole = np.arange(100)
        fixed = np.arange(5)
        fixed.flags.writeable = False
        columns = {
            "alone": np.arange(5),
            "a": whole[:60],
            "b": whole[50:],
            "fixed": fixed,
            "small": np.arange(100)[:5],
        }
        assert convert._alone_in_memory(columns) == {"alone"}
        assert convert._alone_in_memory({"a": whole[:60]}) == {"a"}


class TestKept:
    @pytest.fixture(autouse=True)
    def empty(self, monkeypatch):
        parquet_files._kept.clear()
        monkeypatch.setattr(parquet_files, "_SETTLED", 0)

    def test_once(self, tmp_path):
        path = tmp_path / "t"
        path.write_text("a")
        calls = []

        def make():
            calls.append(1)
            return len(calls)

        assert [parquet_files.kept("x", [str(path)], make) for _ in range(3)] == [1] * 3
        assert parquet_files.kept("y", [str(path)], make) == 2
        path.write_text("ab")
        assert parquet_files.kept("x", [str(path)], make) == 3

    def test_not_for_a_new_file(self, tmp_path, monkeypatch):
        monkeypatch.setattr(parquet_files, "_SETTLED", 10**12)
        path = tmp_path / "t"
        path.write_text("a")
        made = iter(range(9))
        for i in range(3):
            assert parquet_files.kept("x", [str(path)], lambda: next(made)) == i
        old = path.stat().st_mtime - 10**6
        os.utime(path, (old, old))  # (its status has still just changed)
        assert parquet_files.kept("x", [str(path)], lambda: next(made)) == 3

    def test_not_kept(self, tmp_path):
        made = iter(range(9))
        for i, paths in enumerate(
            [[], [str(tmp_path)], ["s3://a/b"], [str(tmp_path / "none")]] * 2
        ):
            assert parquet_files.kept("x", paths, lambda: next(made)) == i
        assert not parquet_files._kept

    def test_changed_while_read(self, tmp_path):
        path = tmp_path / "t"
        path.write_text("a")
        parquet_files.kept("x", [str(path)], lambda: path.write_text("abc"))
        assert not parquet_files._kept

    def test_most(self, tmp_path, monkeypatch):
        monkeypatch.setattr(parquet_files, "_MOST_FILES", 2)
        paths = [tmp_path / str(i) for i in range(20)]
        for path in paths:
            path.write_text("a")
            parquet_files.kept("x", [str(path)], lambda: 1)
        names = [files[0] for _, files in parquet_files._kept]
        assert names == [str(path) for path in paths[-8:]]
        assert parquet_files.kept("x", list(map(str, paths)), lambda: 5) == 5

    def test_another_file_of_the_name(self, tmp_path):
        path = tmp_path / "t.parquet"
        query = scan(path) if path.exists() else None
        for frame in (
            pd.DataFrame({"x": [1, 2, 3]}),
            pd.DataFrame({"x": [1.5, None, 3], "y": ["a", "b", "c"]}),
            pd.DataFrame({"x": np.arange(3_000)}),
        ):
            frame.to_parquet(path, index=False, row_group_size=1_000)
            for _ in range(2):
                query = scan(path)
                tm.assert_frame_equal(query.collect(), pd.read_parquet(path))
                result = query.filter(col("x") > 1).collect()
                expected = pd.read_parquet(path).query("x > 1")
                tm.assert_frame_equal(result, expected.reset_index(drop=True))


@pytest.mark.parametrize(
    "query",
    [
        lambda t: t.select("i8", "text").reset_index(),
        lambda t: t.select("i8", "text").set_index("text"),
        lambda t: t.select("i8", "text").group_by("text").head(2),
        lambda t: t.sort("i64").select("i8", "text").reset_index(),
    ],
)
def test_columns_nothing_reads(frame, tmp_path, query):
    # (not below a node that needs all that its input has either)
    path = tmp_path / "t.parquet"
    frame.to_parquet(path, index=False)
    plan = query(scan(path))._get_optimized_plan()
    while plan.children():
        (plan,) = plan.children()
    assert set(plan.columns) in ({"i8", "text"}, {"i8", "text", "i64"})
    tm.assert_frame_equal(query(scan(path)).collect(), query(frame.lazy()).collect())
