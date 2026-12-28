"""Results that workers write as the Parquet files of a folder."""

import json

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm

pytest.importorskip("pyarrow")

import pyarrow.parquet as pq

from pandas.lazy import (
    col,
    cost,
    files,
    scan,
)
from pandas.lazy.distributed import LocalWorkers


@pytest.fixture(scope="module")
def workers():
    with LocalWorkers(2, n_partitions=3) as runtime:
        yield runtime


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    rng = np.random.default_rng(3)
    n = 3_000
    frame = pd.DataFrame(
        {
            "k": rng.integers(0, 500, n),
            "x": np.arange(n),
            # a zero in the last rows only
            "divisor": np.r_[np.ones(n - 1, dtype=np.int64), 0],
            "name": rng.choice(["a", "b", "ccc"], n),
            # no value in the first two thirds
            "late": pd.array([None] * 2_500 + ["z"] * 500, dtype=object),
            "day": pd.Timestamp("2020-01-01")
            + pd.to_timedelta(rng.integers(0, 90, n), unit="D"),
        }
    )
    path = tmp_path_factory.mktemp("source") / "rows.parquet"
    frame.to_parquet(path, row_group_size=100)
    return str(path)


@pytest.fixture(params=["path", "url"])
def target(request, tmp_path):
    """A folder that is not there yet, as a path or a URL."""
    folder = tmp_path / "out put"
    return folder, folder if request.param == "path" else folder.as_uri()


def _files(folder):
    return sorted(path.name for path in folder.iterdir())


def _read(folder):
    return pd.concat(
        [pd.read_parquet(path) for path in sorted(folder.glob("*.parquet"))],
        ignore_index=True,
    )


def test_sorted_rows_over_files(source, workers, target, monkeypatch):
    # (so few rows would be sorted by one worker)
    monkeypatch.setattr(cost, "MERGE_ON_ONE_MAX_ROWS", 10)
    folder, path = target
    query = scan(source).filter(col("x") > 50).sort("k", "x")
    query.sink_parquet(path, workers=workers, strict=True)
    names = _files(folder)
    assert names[0] == "_SUCCESS"
    assert [name[:10] for name in names[1:]] == [f"part-{i:05}" for i in range(3)]
    expected = query.collect()
    tm.assert_frame_equal(_read(folder), expected)
    result = scan(path, format="parquet").sort("k", "x").collect(workers=workers)
    tm.assert_frame_equal(result, expected)


def test_group_by_and_join(source, workers, target):
    folder, path = target
    sums = scan(source).group_by("k").agg(col("x").sum().alias("total"))
    query = scan(source).join(sums, on="k").select("k", "x", "total", "name", "day")
    query.sink_parquet(path, workers=workers, strict=True)
    result = _read(folder).sort_values("x", ignore_index=True)
    expected = query.collect().sort_values("x", ignore_index=True)
    tm.assert_frame_equal(result, expected)


def test_same_types_in_every_file(source, workers, target):
    folder, path = target
    query = scan(source).select(
        "x", "late", (col("x") // col("divisor")).alias("quotient")
    )
    query.sink_parquet(path, workers=workers)
    schemas = [pq.read_schema(path) for path in sorted(folder.glob("*.parquet"))]
    assert len(schemas) == 3
    assert all(schema.equals(schemas[0]) for schema in schemas)
    assert str(schemas[0].field("quotient").type) == "double"
    assert "string" in str(schemas[0].field("late").type)
    columns = json.loads(schemas[0].metadata[b"pandas"])["columns"]
    assert columns[2]["numpy_type"] == "float64"
    tm.assert_frame_equal(_read(folder), query.collect())


def test_no_rows(source, workers, target):
    folder, path = target
    query = scan(source).filter(col("x") < col("x") - 1).select("k", "name", "day")
    query.sink_parquet(path, workers=workers)
    assert len(_files(folder)) == 2
    assert len(_read(folder)) == 0
    assert _read(folder)["day"].dtype == query.collect()["day"].dtype


def test_folder_with_files(source, workers, target):
    folder, path = target
    query = scan(source).select("x")
    query.sink_parquet(path, workers=workers)
    first = _files(folder)
    with pytest.raises(FileExistsError, match="overwrite=True"):
        query.sink_parquet(path, workers=workers)
    assert _files(folder) == first
    # also from a query that reads the folder
    (folder / "notes.txt").write_text("stays")
    again = scan(f"{path}/*.parquet").select((col("x") * 2).alias("x"))
    again.sink_parquet(path, workers=workers, overwrite=True)
    second = _files(folder)
    assert set(first) & set(second) == {"_SUCCESS"}
    assert "notes.txt" in second
    assert _read(folder)["x"].tolist() == list(range(0, 6_000, 2))


def _fail(values):
    raise RuntimeError("no such value")


def test_failure_leaves_the_folder(source, workers, target):
    folder, path = target
    scan(source).select("x").sink_parquet(path, workers=workers)
    before = _files(folder)
    broken = scan(source).select(col("x").rolling_apply(3, _fail).alias("x"))
    with pytest.raises(RuntimeError, match="no such value"):
        broken.sink_parquet(path, workers=workers, overwrite=True)
    assert _files(folder) == before
    assert _read(folder)["x"].tolist() == list(range(3_000))


def test_frame_in_memory_is_written_here(workers, target):
    folder, path = target
    frame = pd.DataFrame({"a": [3, 1, 2]})
    frame.lazy().sort("a").sink_parquet(path, workers=workers)
    assert _read(folder)["a"].tolist() == [1, 2, 3]
    assert _files(folder)[0] == "_SUCCESS"


def test_arguments(workers, tmp_path):
    query = pd.DataFrame({"a": [1]}).lazy()
    with pytest.raises(ValueError, match="overwrite needs workers"):
        query.sink_parquet(tmp_path / "f", overwrite=True)
    with pytest.raises(ValueError, match="memory_budget"):
        query.sink_parquet(tmp_path / "f", workers=workers, memory_budget="1GB")
    with open(tmp_path / "f", "wb") as file, pytest.raises(ValueError, match="folder"):
        query.sink_parquet(file, workers=workers)


def test_names_in_urls():
    url = "abfs://c@a.dfs.core.windows.net/out/x%20y?enable_tls=false"
    path = files.joined(url, "part-0.parquet")
    assert path == url.replace("?", "/part-0.parquet?")
    assert files.name_of(path) == "part-0.parquet"
    assert files.name_of(url) == "x y"


def test_memory_is_shared_by_the_workers(monkeypatch):
    from pandas.lazy.backends import budget

    whole = budget.MemoryBudget.from_setting(None).limit
    monkeypatch.setattr(budget, "_shared_by", 4)
    assert budget.MemoryBudget.from_setting(None).limit < whole / 3
    with pd.option_context("compute.lazy.memory_budget", "1GB"):
        assert budget.MemoryBudget.from_setting(None).limit == 250_000_000
    # one that a query asks for is its own
    assert budget.MemoryBudget.from_setting("1GB").limit == 1_000_000_000


def test_small_budget(source, tmp_path):
    query = scan(source).group_by("x").agg(col("k").sum().alias("k")).sort("x")
    with LocalWorkers(2, memory_budget="200kB") as workers:
        query.sink_parquet(tmp_path / "out", workers=workers)
        tm.assert_frame_equal(query.collect(workers=workers), query.collect())
    tm.assert_frame_equal(_read(tmp_path / "out"), query.collect())
    with pytest.raises(ValueError, match="cannot read"):
        LocalWorkers(2, memory_budget="much")
