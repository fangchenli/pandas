"""Parts of files at URLs that are kept in memory for the next query."""

import io
import os
from urllib.parse import (
    unquote,
    urlsplit,
)

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm

pytest.importorskip("pyarrow")

import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.fs as pafs

from pandas.lazy import (
    col,
    csv_pieces,
    fetch,
    file_cache,
    files,
    scan,
)
from pandas.lazy.backends import (
    budget,
    csv_reader,
    parquet_files,
)
from pandas.lazy.backends.budget import MemoryBudget
from pandas.lazy.distributed import LocalWorkers
from pandas.lazy.file_cache import (
    Range,
    Version,
)
from pandas.lazy.physical.scan import tasks

LONG_AGO = 1_600_000_000


class _Counted(io.RawIOBase):
    """A file that writes down how many bytes are read."""

    def __init__(self, path, asked):
        self._file = open(path, "rb")
        self._asked = asked

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self._file.tell()

    def seek(self, *args):
        return self._file.seek(*args)

    def size(self):
        return os.fstat(self._file.fileno()).st_size

    def read(self, n=-1):
        data = self._file.read(n)
        self._asked.append(len(data))
        return data

    def close(self):
        self._file.close()
        super().close()


class _Store(pafs.FileSystemHandler):
    """A store in a local folder."""

    def __init__(self, folder):
        self.files = pafs.SubTreeFileSystem(str(folder), pafs.LocalFileSystem())
        self.folder = folder
        self.asked = []

    def get_type_name(self):
        return "store"

    def normalize_path(self, path):
        return path

    def get_file_info(self, paths):
        return self.files.get_file_info(paths)

    def get_file_info_selector(self, selector):
        return self.files.get_file_info(selector)

    def open_input_file(self, path):
        return pa.PythonFile(_Counted(self.folder / path, self.asked), mode="r")

    open_input_stream = open_input_file

    def _not_done(self, *args, **kwargs):
        raise NotImplementedError

    copy_file = create_dir = delete_dir = delete_dir_contents = _not_done
    delete_file = delete_root_dir_contents = move = _not_done
    open_append_stream = open_output_stream = _not_done


@pytest.fixture(autouse=True)
def downloads(monkeypatch, tmp_path):
    """Files at ``file://`` URLs in a store. Returns the bytes of each read."""
    handler = _Store(tmp_path)
    store = pafs.PyFileSystem(handler)
    root = urlsplit(tmp_path.as_uri()).path

    def inside(url):
        path = urlsplit(url, allow_fragments=False).path
        return store, unquote(path.removeprefix(root)).strip("/")

    for module in (files, csv_pieces, csv_reader, parquet_files, tasks):
        monkeypatch.setattr(module, "filesystem_of", inside)
    parquet_files._kept.clear()
    files.look_again()
    file_cache.clear()
    with pd.option_context("compute.lazy.file_cache", "100MB"):
        yield handler.asked
    file_cache.clear()


def _frame(seed=0, n=3_000):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "k": rng.integers(0, 20, n),
            "x": rng.random(n),
            "name": rng.choice(["a", "bb", "ccc"], n),
            "y": rng.random(n),
        }
    )


def _write(frame, path, changed=LONG_AGO):
    if path.suffix == ".csv":
        frame.to_csv(path, index=False)
    else:
        frame.to_parquet(path, row_group_size=500, index=False)
    os.utime(path, (changed, changed))
    files.look_again()
    return path.as_uri()


@pytest.mark.parametrize("ending", ["parquet", "csv"])
def test_second_query_downloads_nothing(tmp_path, downloads, ending, monkeypatch):
    # (a file in several parts)
    monkeypatch.setattr(csv_reader, "_URL_PART_BYTES", 10_000)
    frame = _frame()
    rows = scan(_write(frame, tmp_path / f"t.{ending}"))
    for query in (rows, rows.filter(col("k") >= 0), rows.sort("x").head(5)):
        expected = query.collect()
        downloads.clear()
        tm.assert_frame_equal(query.collect(), expected)
        assert sum(downloads) == 0
    tm.assert_frame_equal(rows.collect(), frame)


@pytest.mark.parametrize("share", [0, 0.5])
def test_dataset_larger_than_what_is_fetched_at_once(
    tmp_path, downloads, monkeypatch, share
):
    # kept if it may stay between queries anyway (TPC-H q10's customer texts)
    monkeypatch.setattr(tasks, "_MOST_AT_ONCE", 1)
    monkeypatch.setattr(tasks, "_SHARE_AT_ONCE", share)
    frame = _frame()
    url = _write(frame, tmp_path / "t.parquet")
    store, path = tasks.filesystem_of(url)
    dataset = ds.dataset(path, filesystem=store, format="parquet")
    for fragment in dataset.get_fragments():
        fragment.ensure_complete_metadata()
    for _ in range(2):
        downloads.clear()
        table = tasks.fetched_dataset(dataset, ["name", "x"], url).to_table(
            columns=["name", "x"]
        )
        assert table.num_rows == len(frame)
    assert (sum(downloads) == 0) is (share > 0)


def test_only_new_columns_are_downloaded(tmp_path, downloads, monkeypatch):
    # (columns are not read with the small ones between them)
    monkeypatch.setattr(fetch, "_HOLE_BYTES", 0)
    frame = _frame()
    rows = scan(_write(frame, tmp_path / "t.parquet"))

    def sizes(*names):
        downloads.clear()
        expected = frame[list(names)]
        tm.assert_frame_equal(rows.select(*names).collect(), expected)
        return sum(downloads)

    x = sizes("x")
    y = sizes("x", "y")
    assert 0 < y < x * 1.1
    assert sizes("y", "x") == 0
    both = sizes("x", "k", "name", "y")
    assert 0 < both < x
    assert sizes("name", "y", "k", "x") == 0


def test_kept_parts_between_new_ones(tmp_path, downloads):
    # close parts are one request, but not with a kept one between them
    frame = _frame()
    rows = scan(_write(frame, tmp_path / "t.parquet"))
    for names in (["x"], ["name"], ["k", "x", "y"], ["k", "x", "name", "y"]):
        tm.assert_frame_equal(rows.select(*names).collect(), frame[names])


@pytest.mark.parametrize("ending", ["parquet", "csv"])
def test_changed_file(tmp_path, downloads, ending):
    path = tmp_path / f"t.{ending}"
    for i in range(3):
        frame = _frame(i)
        rows = scan(_write(frame, path, LONG_AGO + 10 * i))
        for _ in range(2):
            tm.assert_frame_equal(rows.collect(), frame)


def test_file_that_just_changed_is_not_kept(tmp_path, downloads):
    frame = _frame()
    path = tmp_path / "t.parquet"
    frame.to_parquet(path, row_group_size=500, index=False)
    for _ in range(2):
        downloads.clear()
        tm.assert_frame_equal(scan(path.as_uri()).collect(), frame)
        assert sum(downloads) > 0
    assert file_cache.held() == 0


def test_same_path_in_another_store():
    data = pa.py_buffer(b"0123456789")
    here = Version("abfs://data@one/t", LONG_AGO, 10)
    file_cache.keep(here, 0, data, [Range(2, 5)])
    assert file_cache.find(here, Range(2, 5)).to_pybytes() == b"234"
    for other in (
        Version("abfs://data@two/t", LONG_AGO, 10),
        Version("abfs://data@one/t", LONG_AGO + 1, 10),
        Version("abfs://data@one/t", LONG_AGO, 11),
    ):
        assert file_cache.find(other, Range(2, 5)) is None


def test_oldest_goes_first():
    file = Version("abfs://data@one/t", LONG_AGO, 1_000)
    parts = [Range(i * 100, i * 100 + 100) for i in range(10)]
    data = pa.py_buffer(bytes(range(100)))
    with pd.option_context("compute.lazy.file_cache", 300):
        for part in parts[:3]:
            file_cache.keep(file, part.start, data, [part])
        assert file_cache.find(file, parts[0]) is not None
        file_cache.keep(file, parts[3].start, data, [parts[3]])
        found = [file_cache.find(file, part) is not None for part in parts[:4]]
        assert found == [True, False, True, True]
        # too large to be kept at all
        big = pa.py_buffer(bytes(301))
        file_cache.keep(file, 400, big, [Range(400, 701)])
        assert file_cache.held() == 300
        # kept once
        file_cache.keep(file, parts[3].start, data, [parts[3]])
        assert file_cache.held() == 300
    with pd.option_context("compute.lazy.file_cache", 150):
        assert file_cache.held() == 100


def test_off(tmp_path, downloads):
    frame = _frame()
    url = _write(frame, tmp_path / "t.parquet")
    scan(url).collect()
    assert file_cache.held() > 0
    with pd.option_context("compute.lazy.file_cache", 0):
        assert file_cache.held() == 0
        for _ in range(2):
            downloads.clear()
            tm.assert_frame_equal(scan(url).collect(), frame)
            assert sum(downloads) > 0
        assert file_cache.held() == 0


@pytest.mark.parametrize("value", [-1, "many", True, False, [1]])
def test_option_is_checked(value):
    with pytest.raises((ValueError, TypeError)):
        pd.set_option("compute.lazy.file_cache", value)


def test_gives_way_to_queries(monkeypatch):
    free = [1_000]
    monkeypatch.setattr(budget, "available_memory", lambda: free[0])
    monkeypatch.setattr(file_cache, "available_memory", lambda: free[0])
    monkeypatch.setattr(file_cache, "_LOOK_EVERY", -1)
    file = Version("abfs://data@one/t", LONG_AGO, 1_000)
    with pd.option_context("compute.lazy.file_cache", None):
        before = MemoryBudget.from_setting(None).limit
        for i in range(4):
            part = Range(i * 100, i * 100 + 100)
            file_cache.keep(file, part.start, pa.py_buffer(bytes(100)), [part])
            free[0] = 1_000 - file_cache.held()
        assert file_cache.held() == 300
        # what is kept counts as free
        now = MemoryBudget.from_setting(None)
        assert now.limit == before
        free[0] = 100
        now.trim()
        assert file_cache.held() == 100


def test_samples_of_a_group_by(tmp_path, downloads):
    frame = _frame(n=40_000)
    rows = scan(_write(frame, tmp_path / "t.parquet"))
    query = rows.filter(col("x") > 0.1).group_by("name", "k")
    query = query.agg(col("y").sum().alias("s")).sort("name", "k")
    expected = query.collect()
    downloads.clear()
    tm.assert_frame_equal(query.collect(), expected)
    assert sum(downloads) == 0


def test_workers_keep_nothing(tmp_path):
    frame = _frame()
    url = _write(frame, tmp_path / "t.parquet")
    with LocalWorkers(2) as workers:
        for _ in range(2):
            tm.assert_frame_equal(scan(url).collect(workers=workers), frame)
    assert file_cache.held() == 0
