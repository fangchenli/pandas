"""A Parquet scan read in one piece gives what the scan read batch by batch
gives, and a limit still stops the read early."""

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
from pandas.lazy.physical.base import ExecutionContext
from pandas.lazy.physical.scan import parquet_info as scans
from pandas.lazy.physical.scan.parquet import PhysicalParquetScan

PHYSICAL = [
    {"use_physical_planner": True},
    {"use_physical_planner": True, "optimize": False},
]


def _frame(n=5000, seed=0):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "id": np.arange(n, dtype=np.int64),
            "small": rng.integers(0, 20, n).astype(np.int16),
            "value": rng.normal(size=n),
            "text": rng.choice(["alpha", "beta", "a.b", "", "gamma delta"], n),
            "when": pd.Timestamp("2021-03-01")
            + pd.to_timedelta(rng.integers(0, 50_000, n), unit="min"),
            "flag": rng.integers(0, 2, n).astype(bool),
            # missing values only in the later row groups
            "holes": pd.array(
                [None if i > n // 2 and i % 5 == 0 else i for i in range(n)],
                dtype="Int64",
            ),
            "gaps": [np.nan if i % 7 == 0 else float(i) for i in range(n)],
        }
    )
    frame.loc[::11, "text"] = None
    return frame


@pytest.fixture(scope="module")
def frame():
    return _frame()


@pytest.fixture(scope="module")
def one_file(frame, tmp_path_factory):
    path = tmp_path_factory.mktemp("whole") / "one.parquet"
    frame.to_parquet(path, index=False, row_group_size=700)
    return str(path)


@pytest.fixture(scope="module")
def many_files(frame, tmp_path_factory):
    folder = tmp_path_factory.mktemp("whole_many")
    step = 1300
    for i, start in enumerate(range(0, len(frame), step)):
        frame.iloc[start : start + step].to_parquet(
            folder / f"part-{i:02d}.parquet", index=False, row_group_size=400
        )
    return str(folder / "part-*.parquet")


@pytest.fixture(params=["one_file", "many_files"])
def path(request):
    return request.getfixturevalue(request.param)


@pytest.fixture
def in_batches(monkeypatch):
    """Make every scan too large to read in one piece."""

    def switch():
        monkeypatch.setattr(scans, "whole_read_budget", lambda: 0)

    return switch


QUERIES = {
    "everything": lambda h: h,
    "columns": lambda h: h.select("id", "text"),
    "pushed_filter": lambda h: h.filter(col("small") < 5).select("id", "value"),
    "range_filter": lambda h: h.filter((col("id") >= 1000) & (col("id") < 1900)),
    "regex_filter": lambda h: h.filter(
        col("text").str.contains("a.*a", regex=True)
    ).select("id", "text"),
    "missing_compare": lambda h: h.filter(col("gaps") != 14.0).select("id", "gaps"),
    "not_filter": lambda h: h.filter(~(col("gaps") > 100.0)).select("id", "gaps"),
    "null_filter": lambda h: h.filter(col("holes").is_null()).select("id", "holes"),
    "nothing": lambda h: h.filter(col("id") < 0),
    "nothing_regex": lambda h: h.filter(col("text").str.contains("z{9}", regex=True)),
    "computed": lambda h: h.with_columns((col("value") * 2).alias("twice")).filter(
        col("flag")
    ),
    "grouped": lambda h: (
        h.filter(col("small") > 3)
        .group_by("small")
        .agg(
            col("value").sum().alias("total"),
            col("holes").count().alias("n"),
            col("when").max().alias("last"),
        )
    ),
    "whole_frame": lambda h: h.agg(
        col("id").count().alias("n"), col("gaps").mean().alias("mean")
    ),
    "sorted": lambda h: h.sort("value").select("id", "value"),
    "joined": lambda h: h.select("id", "small").join(
        h.filter(col("flag")).select("id", "text"), on="id"
    ),
    "head": lambda h: h.head(37),
    "head_past_a_batch": lambda h: h.head(1500),
    "filter_head": lambda h: h.filter(col("small") == 3).head(12),
    "regex_head": lambda h: h.filter(col("text").str.contains("^g", regex=True)).head(
        9
    ),
    "tail": lambda h: h.tail(21),
}


@pytest.mark.parametrize("name", list(QUERIES))
@pytest.mark.parametrize("mode", PHYSICAL, ids=["physical", "physical-plain"])
@pytest.mark.parametrize("backend", [None, "pyarrow"])
def test_whole_read_matches_batches(name, mode, backend, path, in_batches):
    query = QUERIES[name](scan(path, dtype_backend=backend))
    whole = query.collect(**mode)
    in_batches()
    batched = query.collect(**mode, batch_size=512)
    tm.assert_frame_equal(whole, batched)


@pytest.mark.parametrize("name", ["everything", "pushed_filter", "computed", "head"])
@pytest.mark.parametrize("mode", PHYSICAL, ids=["physical", "physical-plain"])
def test_whole_read_matches_read_parquet(name, mode, one_file):
    result = QUERIES[name](scan(one_file)).collect(**mode)
    expected = QUERIES[name](pd.read_parquet(one_file).lazy()).collect(**mode)
    tm.assert_frame_equal(
        result.reset_index(drop=True), expected.reset_index(drop=True)
    )


def _scan_node(path, **kwargs):
    schema = scan(path)._schema
    return PhysicalParquetScan(path=path, schema=schema, **kwargs), schema


class TestWhenTheScanReadsWhole:
    def test_a_file_that_fits(self, one_file):
        node, _ = _scan_node(one_file)
        assert node.reads_whole()

    def test_a_limit_reads_batches(self, one_file):
        node, _ = _scan_node(one_file, limit=10)
        assert not node.reads_whole()

    def test_a_file_past_the_budget_reads_batches(self, one_file, monkeypatch):
        node, _ = _scan_node(one_file)
        monkeypatch.setattr(scans, "whole_read_budget", lambda: 1000)
        assert not node.reads_whole()
        # one narrow column of the same file fits a budget the file does not
        full = scans._decoded_size(pq.ParquetFile(one_file).metadata, None)
        narrow = scans._decoded_size(pq.ParquetFile(one_file).metadata, ("small",))
        assert 0 < narrow < full
        monkeypatch.setattr(scans, "whole_read_budget", lambda: narrow * 2)
        assert PhysicalParquetScan(
            path=one_file, schema=node.schema, columns=("small",)
        ).reads_whole()
        assert not node.reads_whole()

    def test_unknown_memory_reads_whole(self, one_file, monkeypatch):
        node, _ = _scan_node(one_file)
        monkeypatch.setattr(scans, "whole_read_budget", lambda: None)
        assert node.reads_whole()

    def test_one_batch_for_the_whole_file(self, one_file, frame):
        node, _ = _scan_node(one_file)
        batches = list(node.execute_batches(ExecutionContext()))
        assert len(batches) == 1
        assert len(batches[0]["id"]) == len(frame)
        assert not isinstance(batches[0]["text"], pa.ChunkedArray)

    def test_a_limit_above_asks_for_batches(self, one_file):
        node, _ = _scan_node(one_file)
        context = ExecutionContext(batch_size=256)
        context.stop_early = True
        first = next(iter(node.execute_batches(context)))
        assert len(first["id"]) <= 256

    def test_the_batch_api_keeps_batches(self, one_file, frame):
        batches = list(
            scan(one_file).collect(
                use_physical_planner=True, streaming=True, batch_size=512
            )
        )
        assert len(batches) > 1
        tm.assert_frame_equal(
            pd.concat(batches, ignore_index=True)[["id"]], frame[["id"]]
        )

    def test_the_limit_flag_is_put_back(self, one_file):
        from pandas.lazy.physical.limit import PhysicalLimit

        node, _ = _scan_node(one_file)
        limit = PhysicalLimit(input=node, n=5, offset=0, schema=node.schema)
        context = ExecutionContext()
        rows = sum(len(b["id"]) for b in limit.execute_batches(context))
        assert rows == 5
        assert context.stop_early is False


def test_empty_file(tmp_path):
    path = str(tmp_path / "empty.parquet")
    pd.DataFrame(
        {"a": np.array([], dtype=np.int64), "b": pd.Series([], dtype="str")}
    ).to_parquet(path, index=False)
    result = scan(path).collect(use_physical_planner=True)
    assert list(result.columns) == ["a", "b"]
    assert len(result) == 0
    assert result["a"].dtype == np.int64
