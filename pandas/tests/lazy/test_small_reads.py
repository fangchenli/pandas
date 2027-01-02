"""
The small files of a query read side by side (pandas/lazy/engine/small_reads.py), and
the fixed costs of a scan.
"""

import threading

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    concat,
    scan,
)
from pandas.lazy.backends import parquet_files
from pandas.lazy.engine import pipeline
from pandas.lazy.physical import PhysicalParquetScan
from pandas.lazy.physical.groupby.keys import _whole_float_codes
from pandas.lazy.physical.scan.parquet import _arrow_mask
from pandas.lazy.physical.scan.tasks import (
    read_in_order,
    tasks_of,
)


@pytest.fixture(autouse=True)
def four_threads():
    with pd.option_context("compute.lazy.threads", 4):
        yield


@pytest.fixture
def frames():
    rng = np.random.default_rng(0)
    sales = {"a": rng.integers(0, 40, 3000), "b": rng.integers(0, 30, 3000), "v": 1.5}
    return {
        "sales": pd.DataFrame(sales),
        "first": pd.DataFrame({"k": range(40), "x": range(40)}),
        "second": pd.DataFrame({"j": range(30), "t": ["p", "q", None] * 10}),
    }


@pytest.fixture
def files(frames, tmp_path):
    for name, frame in frames.items():
        frame.to_parquet(tmp_path / f"{name}.parquet", row_group_size=500)
    return {name: str(tmp_path / f"{name}.parquet") for name in frames}


@pytest.fixture
def started(monkeypatch):
    """The scans that are read ahead."""
    found = []
    start = pipeline.start_small_reads

    def noted(graph, context):
        scans = start(graph, context)
        found.extend(scans)
        return scans

    monkeypatch.setattr(pipeline, "start_small_reads", noted)
    return found


def _joined(tables):
    rows = tables["sales"].join(tables["first"], left_on="a", right_on="k")
    return rows.join(
        tables["second"].filter(col("t") == "p"), left_on="b", right_on="j"
    )


def test_joined_files(frames, files, started):
    query = _joined({name: scan(path) for name, path in files.items()})
    expected = _joined({name: frame.lazy() for name, frame in frames.items()})
    tm.assert_frame_equal(query.collect(), expected.collect())
    assert len(started) >= 2
    # nothing is left behind, and the same plan runs again
    assert all(node.ahead is None for node in started)
    tm.assert_frame_equal(query.collect(), expected.collect())


def test_files_one_after_the_other(files, started):
    concat([scan(files["first"]), scan(files["first"])]).collect()
    with pd.option_context("compute.lazy.threads", 1):
        _joined({name: scan(path) for name, path in files.items()}).collect()
    assert started == []


def test_error_of_a_read(files, started, monkeypatch):
    read = PhysicalParquetScan._read_whole

    def fails(self, context):
        if "second" in str(self.path):
            raise RuntimeError("no such luck")
        return read(self, context)

    monkeypatch.setattr(PhysicalParquetScan, "_read_whole", fails)
    query = _joined({name: scan(path) for name, path in files.items()})
    with pytest.raises(RuntimeError, match="no such luck"):
        query.collect()
    assert len(started) >= 2
    assert all(node.ahead is None for node in started)


def _tasks(path):
    return tasks_of(list(ds.dataset(path).get_fragments()), None, 500)


def _read(file, task, use_threads):
    return {"a": file.read_row_groups(task[1]).column(0)}


def test_reader_that_stops_early(files):
    # the other tasks end or are cancelled before it returns, and the threads stay
    running = []

    def read(file, task, use_threads):
        running.append(task)
        try:
            return _read(file, task, use_threads)
        finally:
            running.remove(task)

    tasks = _tasks(files["sales"])
    assert len(tasks) == 6
    for _ in range(3):
        rows = read_in_order(tasks, read, lambda task: None, ["a"], "")
        next(rows)
        rows.close()
        assert running == []
    alive = threading.active_count()
    whole = [r["a"] for r in read_in_order(tasks, read, lambda task: None, ["a"], "")]
    assert [len(part) for part in whole] == [500] * 6
    assert threading.active_count() <= alive


@pytest.mark.parametrize("name, n_tasks", [("sales", 6), ("first", 1)])
def test_error_of_a_task(files, name, n_tasks):
    def read(file, task, use_threads):
        raise RuntimeError("no such luck")

    tasks = _tasks(files[name])
    assert len(tasks) == n_tasks
    with pytest.raises(RuntimeError, match="no such luck"):
        list(read_in_order(tasks, read, lambda task: None, ["a"], ""))


def test_columns_of_a_file_are_found_once(tmp_path, monkeypatch):
    path = str(tmp_path / "wide.parquet")
    pd.DataFrame({f"c{i}": [i] for i in range(20)}).to_parquet(path)
    built = []
    build = pq.ParquetFile._build_nested_paths
    monkeypatch.setattr(
        pq.ParquetFile, "_build_nested_paths", lambda s: built.append(1) or build(s)
    )
    monkeypatch.setattr(parquet_files, "_SETTLED", 0, raising=False)
    for _ in range(3):
        file = parquet_files.LocalFile(path)
        assert file.read(["c3", "c7"]).to_pydict() == {"c3": [3], "c7": [7]}
    assert len(built) == 1
    # another file in its place has other columns
    pd.DataFrame({"c7": ["x"], "c3": ["yy"]}).to_parquet(path)
    assert parquet_files.LocalFile(path).read(["c3"]).to_pydict() == {"c3": ["yy"]}


def test_mask_of_an_arrow_test():
    dates = pa.array([1, None, 5, 9, None, 3], type=pa.date32())
    table = pa.table({"d": pa.chunked_array([dates, dates[:2]]), "x": range(8)})
    test = pc.field("d") >= pa.scalar(3, type=pa.date32())
    mask = _arrow_mask(table, test, col("d") >= 3)
    assert mask.tolist() == [False, False, True, True, False, True, False, False]
    mask = _arrow_mask(table.slice(0, 0), test, col("d") >= 3)
    assert mask.tolist() == []


def test_rows_counted_by_a_column_that_is_read(files):
    query = scan(files["sales"]).filter(col("b") > 7).agg(col("a").count().alias("n"))
    assert "columns=['b']" in query.explain()
    expected = (pd.read_parquet(files["sales"])["b"] > 7).sum()
    assert query.collect()["n"].tolist() == [expected]


def test_whole_floats_as_codes():
    codes, space = _whole_float_codes(np.array([4.0, np.nan, 2.0, 4.0, -0.0]))
    assert codes.tolist() == [4, -1, 2, 4, 0]
    assert space == 5
    codes, space = _whole_float_codes(np.array([-3.0, np.nan, -5.0]))
    assert codes.tolist() == [2, -1, 0]
    assert space == 3
    for other in ([1.5, 2.0], [1.0, np.inf], [1.0, 1e18], [np.nan, np.nan]):
        assert _whole_float_codes(np.array(other)) is None
    # one that a sample does not show
    many = np.zeros(100_000)
    many[77_777] = 0.5
    assert _whole_float_codes(many) is None


@pytest.mark.parametrize("missing", [False, True])
def test_group_by_whole_floats(missing):
    rng = np.random.default_rng(0)
    key = rng.integers(-50, 50, 5000).astype(float)
    if missing:
        key[::9] = np.nan
    frame = pd.DataFrame({"k": key, "g": rng.integers(0, 3, 5000), "v": 1})
    query = frame.lazy().group_by("k", "g").agg(col("v").sum().alias("n"))
    expected = query.collect(optimize=False, use_physical_planner=False)
    tm.assert_frame_equal(query.collect(), expected)
