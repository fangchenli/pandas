"""A filtered Parquet scan that reads the predicate's columns first and the
other columns late (physical/scan/parquet_late.py) gives what reading every
column and then filtering gives."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    scan,
)
from pandas.lazy.physical import late
from pandas.lazy.physical.scan import parquet_late

PHYSICAL = [
    {"use_physical_planner": True},
    {"use_physical_planner": True, "optimize": False},
]


def _frame(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "key": rng.integers(0, 1000, n).astype(np.int32),
            "id": np.arange(n, dtype=np.int64),
            "value": rng.normal(size=n),
            "text": rng.choice(["alpha", "beta", "a.b", "", "gamma delta"], n),
            "url": [f"http://site{i % 97}.example/{i}" for i in range(n)],
            "when": pd.Timestamp("2021-03-01")
            + pd.to_timedelta(rng.integers(0, 50_000, n), unit="min"),
            "flag": rng.integers(0, 2, n).astype(bool),
            # missing values only in the later row groups
            "holes": pd.array(
                [None if i > n // 2 and i % 5 == 0 else i for i in range(n)],
                dtype="Int64",
            ),
            "gaps": [
                np.nan if i > n // 2 and i % 7 == 0 else float(i) for i in range(n)
            ],
        }
    )
    frame.loc[::11, "text"] = None
    return frame


@pytest.fixture(scope="module")
def frame():
    return _frame()


@pytest.fixture(scope="module")
def one_file(frame, tmp_path_factory):
    path = tmp_path_factory.mktemp("late") / "one.parquet"
    frame.to_parquet(path, index=False, row_group_size=700)
    return str(path)


@pytest.fixture(scope="module")
def many_files(frame, tmp_path_factory):
    folder = tmp_path_factory.mktemp("late_many")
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
def counted(monkeypatch):
    """Count the late reads (columns, rows) the scan makes."""
    reads = []
    original = parquet_late.ParquetRows.read

    def read(self, names, rows):
        reads.append((list(names), len(rows)))
        return original(self, names, rows)

    monkeypatch.setattr(parquet_late.ParquetRows, "read", read)
    return reads


# A few rows, many rows, none, and a predicate Arrow cannot take (a regex).
PREDICATES = {
    "few": lambda: col("key") == 7,
    "few_two_columns": lambda: (col("key") < 12) & (col("value") > 0),
    "many": lambda: col("key") < 600,
    "none": lambda: col("key") > 5000,
    "regex": lambda: col("url").str.contains(r"site1[0-2]\.", regex=True),
    "literal": lambda: col("url").str.contains("site42.", regex=False),
}

QUERIES = {
    "all": lambda h, p: h.filter(p),
    "top": lambda h, p: h.filter(p).sort("when", "id").head(5),
    "top_desc": lambda h, p: h.filter(p).sort("value", descending=True).head(3),
    "top_by_text": lambda h, p: h.filter(p).sort("url", "id").head(4),
    "top_by_tested": lambda h, p: h.filter(p).sort("key", "id").head(6),
    "top_of_some": lambda h, p: (
        h.filter(p)
        .select("id", "text", "when", "holes")
        .sort("holes", "id", descending=True)
        .head(7)
    ),
    "top_after_filter": lambda h, p: (
        h.filter(p).filter(col("flag")).sort("gaps", "id").head(9)
    ),
    "top_large": lambda h, p: h.filter(p).sort("id").head(4000),
    "some_columns": lambda h, p: h.filter(p).select("id", "text", "holes"),
    "computed": lambda h, p: h.filter(p).select(
        (col("value") * 2).alias("twice"), col("text"), (col("gaps") + 1).alias("g1")
    ),
    "grouped": lambda h, p: (
        h.filter(p)
        .group_by("text")
        .agg(
            col("value").sum().alias("v"),
            col("holes").max().alias("h"),
            col("id").count().alias("n"),
        )
        .sort("text")
    ),
    "filtered_again": lambda h, p: h.filter(p).filter(col("flag")).head(50),
    "whole_agg": lambda h, p: h.filter(p).agg(
        col("gaps").sum().alias("g"), col("id").max().alias("i")
    ),
}


def _eager(frame, name, pred):
    data = frame.lazy()
    return QUERIES[name](data, PREDICATES[pred]()).collect(use_physical_planner=False)


@pytest.mark.parametrize("mode", PHYSICAL, ids=["opt", "no_opt"])
@pytest.mark.parametrize("pred", sorted(PREDICATES))
@pytest.mark.parametrize("name", sorted(QUERIES))
def test_late_matches_read_then_filter(name, pred, mode, path):
    query = QUERIES[name](scan(path), PREDICATES[pred]())
    with pd.option_context("compute.lazy.late_gather", False):
        expected = query.collect(**mode)
    result = query.collect(**mode)
    tm.assert_frame_equal(result, expected)


@pytest.mark.parametrize("pred", sorted(PREDICATES))
@pytest.mark.parametrize("name", sorted(QUERIES))
def test_late_matches_eager(name, pred, one_file, frame):
    result = QUERIES[name](scan(one_file), PREDICATES[pred]()).collect(
        use_physical_planner=True
    )
    expected = _eager(frame, name, pred)
    tm.assert_frame_equal(
        result.reset_index(drop=True), expected.reset_index(drop=True)
    )


@pytest.mark.parametrize("backend", ["numpy_nullable", "pyarrow"])
@pytest.mark.parametrize("pred", ["few", "many", "regex"])
def test_dtype_backends(backend, pred, one_file):
    query = scan(one_file, dtype_backend=backend).filter(PREDICATES[pred]())
    query = query.sort("id").head(40)
    with pd.option_context("compute.lazy.late_gather", False):
        expected = query.collect(use_physical_planner=True)
    tm.assert_frame_equal(query.collect(use_physical_planner=True), expected)


class TestWhatIsRead:
    def test_top_k_reads_the_kept_rows_together(self, one_file, counted):
        query = scan(one_file).filter(col("key") == 7).sort("when").head(3)
        query.collect(use_physical_planner=True)
        # the sort key for the matching rows, then the 7 other columns at
        # the 3 kept rows in one read
        assert counted == [
            (["when"], counted[0][1]),
            (["id", "value", "text", "url", "flag", "holes", "gaps"], 3),
        ]

    def test_many_matches_under_a_top_k(self, one_file, counted):
        scan(one_file).filter(col("key") < 600).sort("id").head(2).collect(
            use_physical_planner=True
        )
        assert counted[-1][1] == 2

    def test_no_top_k_reads_whole(self, one_file, counted):
        scan(one_file).filter(col("key") == 7).collect(use_physical_planner=True)
        assert counted == []

    def test_no_match_reads_nothing_else(self, one_file, counted):
        result = (
            scan(one_file).filter(col("key") > 5000).collect(use_physical_planner=True)
        )
        assert counted == []
        assert len(result) == 0

    def test_option_off_reads_whole(self, one_file, counted):
        with pd.option_context("compute.lazy.late_gather", False):
            scan(one_file).filter(col("key") == 7).sort("when").head(3).collect(
                use_physical_planner=True
            )
        assert counted == []

    def test_wide_predicate_reads_whole(self, one_file, counted):
        # the predicate's column is the widest: putting the rest off saves
        # too little
        scan(one_file).filter(col("url").str.contains("site4")).select(
            "url", "key"
        ).sort("key").head(3).collect(use_physical_planner=True)
        assert counted == []

    def test_late_columns_are_made(self, one_file):
        before = late.stats["made"]
        scan(one_file).filter(col("key") == 7).sort("when").head(3).collect(
            use_physical_planner=True
        )
        assert late.stats["made"] > before


class TestRows:
    def _rows(self, one_file):
        import pyarrow.dataset as ds

        dataset = ds.dataset(one_file, format="parquet")

        def convert(table, names):
            return {n: table.column(n).to_numpy() for n in names}

        return parquet_late.ParquetRows.of(dataset, convert)

    def test_any_order_and_repeats(self, one_file, frame):
        rows = self._rows(one_file)
        wanted = np.array([5999, 3, 3, 4200, 0, 701, 699, 5999], dtype=np.intp)
        got = rows.read(["id", "value"], wanted)
        tm.assert_numpy_array_equal(got["id"], frame["id"].to_numpy()[wanted])
        tm.assert_numpy_array_equal(got["value"], frame["value"].to_numpy()[wanted])

    def test_no_rows(self, one_file, frame):
        # what a join above a top-k may leave: an error before
        got = self._rows(one_file).read(["text", "id"], np.empty(0, dtype=np.intp))
        assert got["id"].dtype == "int64"
        assert len(got["id"]) == len(got["text"]) == 0

    def test_compose_shares_rows(self, one_file):
        rows = self._rows(one_file)
        base = np.arange(10, dtype=np.intp)
        idx = np.array([1, 3])
        a = rows.compose(base, idx)
        assert rows.compose(base, idx) is a
        tm.assert_numpy_array_equal(a, np.array([1, 3], dtype=np.intp))

    def test_take_sorted_across_batches(self):
        import pyarrow as pa

        table = pa.Table.from_batches(
            [pa.record_batch({"a": pa.array(range(i, i + 4))}) for i in range(0, 16, 4)]
        )
        rows = np.array([0, 5, 6, 15])
        got = parquet_late.take_sorted(table, rows)
        assert got.column("a").to_pylist() == [0, 5, 6, 15]
