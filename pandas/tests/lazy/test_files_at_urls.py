"""Scans of files at a URL give what scans of the same local files give.

``file://`` URLs go the way of any store's: through Arrow's filesystem of the URL.
"""

from pathlib import Path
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
import pyarrow.fs as pafs
import pyarrow.parquet as pq

from pandas.lazy import (
    col,
    csv_pieces,
    fetch,
    files,
    scan,
)
from pandas.lazy.backends import (
    csv_reader,
    parquet_files,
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


@pytest.fixture(autouse=True, params=["local", "store"])
def _store(request, monkeypatch, tmp_path_factory):
    """What Arrow has for ``file://``, or a filesystem that it does not take for the
    local one: files there are fetched ahead."""
    if request.param == "store":
        drive = Path(tmp_path_factory.getbasetemp()).anchor
        store = pafs.SubTreeFileSystem(Path(drive).as_posix(), pafs.LocalFileSystem())
        before = f"/{drive[:-1]}" if drive[:-1] else ""  # (/C: of Windows)

        def inside(url):
            path = unquote(urlsplit(url, allow_fragments=False).path)
            return store, path.removeprefix(before).strip("/")

        for module in (files, csv_pieces, csv_reader, parquet_files):
            monkeypatch.setattr(module, "filesystem_of", inside)
        parquet_files._kept.clear()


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
        assert urls == [Path(path).as_uri() for path in local]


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


@pytest.fixture
def many(tmp_path):
    """A table of ten files with small row groups, as a folder's URL and a frame."""
    rng = np.random.default_rng(3)
    n = 20_000
    frame = pd.DataFrame(
        {
            "k": rng.integers(0, 50, n),
            "s": rng.choice(["x", "yy", "zzz"], n),
            "unread": rng.random(n),
            "v": rng.random(n),
        }
    )
    for i in range(10):
        rows = frame.iloc[i * n // 10 : (i + 1) * n // 10]
        rows.to_parquet(tmp_path / f"{i}.parquet", row_group_size=300, index=False)
        (tmp_path / "csv").mkdir(exist_ok=True)
        rows.to_csv(tmp_path / "csv" / f"{i}.csv", index=False)
    return tmp_path, frame


@pytest.mark.parametrize("request_bytes", [1 << 22, 500])
@pytest.mark.parametrize("ahead_bytes", [1 << 25, 1])
def test_fetched_ahead(many, monkeypatch, request_bytes, ahead_bytes):
    folder, frame = many
    monkeypatch.setattr(fetch, "_REQUEST_BYTES", request_bytes)
    monkeypatch.setattr(fetch, "AHEAD_BYTES", ahead_bytes)
    rows = scan(f"{folder.as_uri()}/*.parquet")
    tm.assert_frame_equal(rows.collect(), frame)
    kept = frame[(frame["v"] > 0.9) & (frame["s"] != "x")]
    result = rows.filter((col("v") > 0.9) & (col("s") != "x")).select("k", "s")
    expected = kept[["k", "s"]].reset_index(drop=True)
    tm.assert_frame_equal(result.collect().reset_index(drop=True), expected)
    totals = rows.group_by("k").agg(col("v").count().alias("n")).sort("k").collect()
    assert totals["n"].tolist() == frame.groupby("k").size().tolist()
    tm.assert_frame_equal(rows.head(5).collect(), frame.head(5))


@pytest.mark.parametrize("part_bytes", [1 << 24, 1_000, 7])
def test_csv_fetched_ahead(many, monkeypatch, part_bytes):
    folder, frame = many
    if part_bytes == 7:
        frame = frame.head(60)
        folder = folder / "few"
        folder.mkdir()
        frame.to_csv(folder / "0.csv", index=False)
    else:
        folder = folder / "csv"
    monkeypatch.setattr(csv_reader, "_URL_PART_BYTES", part_bytes)
    monkeypatch.setattr(csv_reader, "_PLACE_BYTES", 10)
    rows = scan(folder.as_uri(), format="csv")
    tm.assert_frame_equal(rows.filter(col("k") >= 0).collect(), frame)


def test_a_file_is_asked_for_once(many, monkeypatch):
    # a plan does not read what the one before has read
    asked = []
    start = files.open_lines
    monkeypatch.setattr(files, "open_lines", lambda p: asked.append(p) or start(p))
    monkeypatch.setattr(parquet_files, "_SETTLED", 0)
    url = (many[0] / "csv").as_uri()
    for _ in range(2):
        assert scan(url, format="csv")._plan.estimate_row_count() > 1_000
        assert len(asked) == 8
