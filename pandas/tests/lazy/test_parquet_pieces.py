"""Scanning some row groups of a Parquet source."""

import pickle

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col
from pandas.lazy.frame import LazyDataFrame

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

from pandas.lazy.parquet_pieces import find_pieces
from pandas.lazy.physical import PhysicalParquetScan
from pandas.lazy.plan import ParquetSource

N_PER_FILE = 1000


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """Three files of six row groups; only the last file has a null."""
    path = tmp_path_factory.mktemp("pieces")
    rng = np.random.default_rng(0)
    for i in range(3):
        numbers = pd.array(np.arange(N_PER_FILE) + i * N_PER_FILE, dtype="Int64")
        if i == 2:
            numbers[5] = pd.NA
        table = pa.table(
            {
                "a": rng.integers(0, 9, N_PER_FILE),
                "b": pa.array(numbers),
                "s": [f"x{k % 7}" for k in range(N_PER_FILE)],
                "wide": ["z" * 50] * N_PER_FILE,
            }
        )
        pq.write_table(table, path / f"f{i}.parquet", row_group_size=170)
    return path


@pytest.fixture(params=["glob", "folder", "file"])
def source(request, folder):
    path = {"glob": "*.parquet", "folder": "", "file": "f2.parquet"}[request.param]
    return ParquetSource(str(folder / path))


def frame(source):
    return LazyDataFrame(source, source.resolve_schema())


def run(query):
    return query.collect(use_physical_planner=True)


@pytest.mark.parametrize("n", [1, 2, 7, 40])
def test_split_covers_every_row_group_once_in_order(source, n):
    pieces = find_pieces(source.path)
    parts = pieces.split(n)
    assert len(parts) == n

    def groups(some):
        return [(p.file, g) for part in some for p in part.files for g in p.row_groups]

    assert groups(parts) == groups([pieces])
    assert sum(part.num_rows for part in parts) == pieces.num_rows
    if n <= 2:
        # about equal: within one row group of each other
        sizes = [part.num_rows for part in parts]
        assert max(sizes) - min(sizes) <= 2 * 170


@pytest.mark.parametrize("n", [1, 3, 40])
@pytest.mark.parametrize(
    "query",
    [
        lambda f: f,
        lambda f: f.select("s"),
        lambda f: f.filter(col("a") > 4),
        lambda f: f.filter(col("a") > 4).select("b"),
        # not a predicate Arrow takes: applied after the read
        lambda f: f.filter(col("s").str.contains("x[12]", regex=True)).select("b"),
        lambda f: f.filter(col("a") > 100),
    ],
    ids=["all", "column", "filter", "filter_column", "regex", "nothing"],
)
def test_parts_together_are_the_whole(source, query, n):
    # pickled, as they would be for another process
    pieces = pickle.loads(pickle.dumps(find_pieces(source.path)))
    parts = [run(query(frame(source.part(part)))) for part in pieces.split(n)]
    whole = run(query(frame(source)))
    # the column with a null in one file has one type in every part
    assert all(part.dtypes.equals(whole.dtypes) for part in parts)
    tm.assert_frame_equal(pd.concat(parts, ignore_index=True), whole)


def test_limits_and_footers_stay_in_the_part(source):
    for part in find_pieces(source.path).split(4):
        some = frame(source.part(part))
        rows = run(some)
        assert some._plan.estimate_row_count() == len(rows)
        assert some._plan.column_statistics("a").row_count == len(rows)

        tm.assert_frame_equal(run(some.head(200)), rows.head(200))
        top = run(some.filter(col("a") > 4).top_k(5, by="b"))
        expected = rows[rows["a"] > 4].nlargest(5, "b").reset_index(drop=True)
        tm.assert_frame_equal(top, expected)

        # answered from the footers of the part's row groups
        counted = run(some.agg(col("a").count().alias("n"), col("a").min().alias("m")))
        assert counted.values.tolist() == [[len(rows), rows["a"].min()]]


def test_every_part_is_read_as_the_first_file(tmp_path):
    for i, dtype in enumerate([pa.int64(), pa.int32()]):
        table = pa.table({"a": pa.array([i, i + 1], type=dtype)})
        pq.write_table(table, tmp_path / f"f{i}.parquet")
    source = ParquetSource(str(tmp_path / "*.parquet"))
    parts = [run(frame(source.part(p))) for p in find_pieces(source.path).split(2)]
    assert [part["a"].dtype for part in parts] == ["int64", "int64"]
    assert [part["a"].tolist() for part in parts] == [[0, 1], [1, 2]]


def test_groups_of_a_part_are_sampled_from_the_part(folder):
    # a group-by over a worker's part judges by them whether to take batches, as one
    # over the whole files does
    source = ParquetSource(str(folder / "*.parquet"))
    part = find_pieces(source.path).split(2)[1]
    scan = PhysicalParquetScan(
        path=source.path, schema=source.resolve_schema(), pieces=part
    )
    groups, rows = scan.group_sample(["b"], 50)
    first = part.files[0]
    file = pq.ParquetFile(first.file)
    expected = file.read_row_group(first.row_groups[0], ["b"])["b"].to_pylist()[:50]
    assert rows == 50
    assert sorted(groups["b"].to_pylist()) == expected


def test_footers_are_read_once(tmp_path):
    for i in range(3):
        pq.write_table(pa.table({"a": [i, i + 1]}), tmp_path / f"f{i}.parquet")
    path = str(tmp_path / "*.parquet")
    parts = find_pieces(path).split(2)
    again = pickle.loads(pickle.dumps(parts[0]))
    assert [meta.num_rows for meta, _ in again.metadata()] == [2]
    for file in tmp_path.iterdir():
        file.unlink()
    # what the files hold is known without them, in the parts too
    for part in [*parts, again]:
        assert sum(meta.num_rows for meta, _ in part.metadata()) == part.num_rows
        for fragment in part.dataset().get_fragments():
            assert fragment.metadata.row_group(0).column(0).statistics.has_min_max
