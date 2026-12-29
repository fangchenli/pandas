"""Scans of files at a URL give what scans of the same local files give.

``file://`` URLs go the way of any store's: through Arrow's filesystem of the URL.
"""

from pathlib import Path

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm

pytest.importorskip("pyarrow")

import pyarrow as pa
import pyarrow.parquet as pq

from pandas.lazy import (
    col,
    files,
    scan,
)
from pandas.lazy.distributed import LocalWorkers


def _rows(n=4_000):
    rng = np.random.default_rng(5)
    return pd.DataFrame(
        {
            "k": rng.integers(0, 20, n),
            "x": rng.integers(0, 1_000, n) / 4,
            "name": rng.choice(["a", "b,c", 'd"e', "é"], n),
            "day": pd.Timestamp("2020-01-01")
            + pd.to_timedelta(rng.integers(0, 900, n), unit="D"),
        }
    )


@pytest.fixture(scope="module", params=["parquet", "csv"])
def stored(request, tmp_path_factory):
    """A folder of files with names that a URL has to quote, and their format."""
    folder = tmp_path_factory.mktemp("a folder") / "rows of%20 day"
    folder.mkdir()
    frame = _rows()
    for i in range(3):
        rows = frame.iloc[i::3]
        path = folder / f"part #{i} 50%.{request.param}"
        if request.param == "csv":
            rows.to_csv(path, index=False)
        else:
            table = pa.Table.from_pandas(rows, preserve_index=False)
            pq.write_table(table, path, row_group_size=400)
    (folder / "_SUCCESS").write_text("")
    return folder, request.param


@pytest.fixture(scope="module")
def workers():
    with LocalWorkers(2) as runtime:
        yield runtime


def _query(path, file_format):
    return (
        scan(path, format=file_format)
        .filter(col("x") > 20)
        .group_by("k", "name")
        .agg(col("x").sum().alias("total"), col("x").count().alias("n"))
        .sort("k", "name")
    )


def _paths(folder, file_format):
    """The files as a local pattern, and as URLs."""
    # as_uri quotes; a pattern keeps its star
    url = folder.as_uri()
    return f"{folder}/*.{file_format}", [
        url,
        url + "/",
        f"{url}/*.{file_format}",
        f"{folder.parent.as_uri()}/rows*/part*",
    ]


def test_folder_and_pattern(stored):
    local, urls = _paths(*stored)
    expected = _query(local, stored[1]).collect()
    assert len(expected) == 80
    for url in urls:
        tm.assert_frame_equal(_query(url, stored[1]).collect(), expected)


def test_order_of_rows(stored):
    local, urls = _paths(*stored)
    expected = scan(local).collect()
    for url in urls:
        tm.assert_frame_equal(scan(url, format=stored[1]).collect(), expected)


def test_one_file(stored):
    folder, file_format = stored
    path = min(folder.glob("part*"))
    expected = _query(str(path), file_format).collect()
    tm.assert_frame_equal(_query(path.as_uri(), None).collect(), expected)


def test_one_file_first_rows(stored):
    path = min(stored[0].glob("part*"))
    expected = scan(str(path)).head(7).collect()
    tm.assert_frame_equal(scan(path.as_uri()).head(7).collect(), expected)


def test_local_folder(stored):
    folder, file_format = stored
    expected = scan(f"{folder}/*.{file_format}").collect()
    result = scan(str(folder), format=file_format).collect()
    tm.assert_frame_equal(result, expected)


def test_on_workers(stored, workers):
    local, urls = _paths(*stored)
    expected = _query(local, stored[1]).collect()
    for url in [str(stored[0]), *urls[1:3]]:
        result = _query(url, stored[1]).collect(workers=workers, strict=True)
        tm.assert_frame_equal(result, expected)


@pytest.mark.parametrize("name", ["", "/*.parquet", "/nothing/*.parquet"])
def test_no_files(tmp_path, name):
    with pytest.raises(FileNotFoundError, match="No files found"):
        scan(tmp_path.as_uri() + name, format="parquet").collect()


def test_files_listed_as_glob_lists_them(tmp_path):
    for name in ["b/2.csv", "b/1.csv", "a/3.csv", ".c/4.csv", "b/.5.csv", "b/x/6.csv"]:
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text("x\n1\n")
    for pattern in ["*/*.csv", "b/*", "*/1*", "b*/x/*.csv", ".*/*.csv"]:
        local = [
            path for path in files.files_at(f"{tmp_path}/{pattern}") if ".csv" in path
        ]
        urls = files.files_at(f"{tmp_path.as_uri()}/{pattern}")
        paths = [Path(files.filesystem_of(url)[1]) for url in urls]
        assert paths == [Path(path) for path in local]


def test_long_ranges(tmp_path, monkeypatch):
    monkeypatch.setattr(files, "_REQUEST_BYTES", 1_000)
    data = np.random.default_rng(1).bytes(12_345)
    (tmp_path / "f").write_bytes(data)
    url = (tmp_path / "f").as_uri()
    for start, stop in [(0, 12_345), (17, 9_018), (5, 5), (3_000, 4_000)]:
        assert files.read_range(url, start, stop).to_pybytes() == data[start:stop]


def test_csv_read_with_several_requests(stored, monkeypatch):
    monkeypatch.setattr(files, "_REQUEST_BYTES", 1_000)
    local, urls = _paths(*stored)
    expected = scan(local).collect()
    tm.assert_frame_equal(scan(urls[2]).collect(), expected)


def test_format_from_url():
    from pandas.lazy.scan import _infer_format

    assert _infer_format("abfs://a@b.net/x.parquet?enable_tls=false") == "parquet"
    assert _infer_format("s3://b/x.CSV?region=x.pq") == "csv"
    assert _infer_format("s3://b.csv/x") is None
