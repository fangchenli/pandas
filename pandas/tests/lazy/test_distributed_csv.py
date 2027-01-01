"""CSV files read in parts, and sorts on computed keys."""

from dataclasses import replace
import itertools
import pickle

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    cost,
    csv_pieces,
    scan,
)

pytest.importorskip("pyarrow")
from pyarrow import csv

from pandas.lazy.backends import csv_reader
from pandas.lazy.backends.csv_reader import OtherTypesInPart
from pandas.lazy.csv_pieces import (
    CSVFormat,
    find_csv_pieces,
)
from pandas.lazy.distributed import (
    LocalWorkers,
    parts,
    plan_distributed,
)
from pandas.lazy.distributed.run import collect_on
from pandas.lazy.distributed.simulate import simulate
from pandas.lazy.plan import CSVSource
from pandas.tests.lazy.distributed_cases import Simulated


@pytest.fixture(autouse=True)
def cut_small_files(monkeypatch):
    monkeypatch.setattr(csv_pieces, "MIN_BYTES_TO_CUT", 0)
    monkeypatch.setattr(cost, "MERGE_ON_ONE_MAX_ROWS", 0)


def check(query, n=4):
    """The result on ``n`` partitions is the engine's."""
    workers = Simulated(n)
    plan = query._get_optimized_plan()
    result = collect_on(workers, plan, ordered=True, strict=False)
    tm.assert_frame_equal(result, query.collect(use_physical_planner=True))
    return workers


def pieces(path, **changes):
    options = {"sep": ",", "header": True, "skip_rows": 0, "block_size": 1 << 20}
    return find_csv_pieces(str(path), CSVFormat(**(options | changes)))


@pytest.fixture
def table():
    n = 200
    rng = np.random.default_rng(3)
    df = pd.DataFrame(
        {
            "id": np.arange(n),
            "k": rng.integers(0, 7, n),
            "x": rng.normal(size=n).round(3),
            "s": rng.choice(["one", "two, with a comma", 'a "quoted" one', None], n),
            "t": pd.date_range("2020-01-01", periods=n, freq="h"),
        }
    )
    df.loc[::9, "x"] = np.nan
    return df


# ---------------------------------------------------------------------------
# Where files are cut
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize("n", [1, 2, 3, 7, 50])
def test_every_line_is_in_one_part(tmp_path, newline, n):
    lines = [f"{i},{'x' * (i % 13)}" for i in range(20)]
    path = tmp_path / "t.csv"
    path.write_bytes(newline.join(["a,b", *lines, ""]).encode())
    whole = pieces(path)
    parts = whole.split(n)
    assert len(parts) == n
    read = [
        value
        for part in parts
        for _, batch in part.batches()
        for value in batch.column("a").to_pylist()
    ]
    assert read == list(range(20))
    ranges = [r for part in parts for r in part.parts]
    assert ranges[0].start == len("a,b" + newline)
    assert ranges[-1].stop == path.stat().st_size
    assert all(a.stop == b.start for a, b in itertools.pairwise(ranges))
    assert len(ranges) == min(n, len(ranges))


def test_files_are_shared_out_in_order(tmp_path):
    for i in range(5):
        frame = pd.DataFrame({"a": np.arange(30) + 100 * i})
        frame.to_csv(tmp_path / f"{i}.csv", index=False)
    whole = pieces(tmp_path / "*.csv")
    expected = [100 * i + j for i in range(5) for j in range(30)]
    for n in (1, 2, 3, 5, 9):
        parts = whole.split(n)
        read = [
            value
            for part in parts
            for _, batch in part.batches()
            for value in batch.column("a").to_pylist()
        ]
        assert read == expected


def test_what_is_not_cut(tmp_path, monkeypatch):
    frame = pd.DataFrame({"a": np.arange(100)})
    frame.to_csv(tmp_path / "t.csv.gz", index=False)
    frame.to_csv(tmp_path / "t.csv", index=False)
    parts = pieces(tmp_path / "t.csv.gz").split(3)
    assert sorted(len(part.parts) for part in parts) == [0, 0, 1]
    monkeypatch.setattr(csv_pieces, "MIN_BYTES_TO_CUT", 1 << 20)
    parts = pieces(tmp_path / "t.csv").split(3)
    assert sorted(len(part.parts) for part in parts) == [0, 0, 1]
    (tmp_path / "twice.csv").write_text("a,a\n1,2\n")
    assert pieces(tmp_path / "twice.csv") is None
    assert pieces(tmp_path / "missing.csv") is None


@pytest.mark.parametrize("block_size", [40, 64, 100, 1000, 1 << 20])
@pytest.mark.parametrize("suffix", ["", ".gz"])
def test_types_are_those_of_the_first_block(tmp_path, block_size, suffix):
    path = tmp_path / f"t.csv{suffix}"
    frame = pd.DataFrame({"a": [*range(12), 1.5], "b": [None] * 12 + ["x"]})
    frame["a"] = frame["a"].astype(object)
    frame.to_csv(path, index=False)
    whole = pieces(path, block_size=block_size)
    options = csv.ReadOptions(block_size=block_size)
    assert whole.first == csv.open_csv(path, options).schema


@pytest.mark.parametrize("n", [1, 3])
def test_a_later_value_of_another_type(tmp_path, n, monkeypatch):
    lines = ["i,x,text", *(f"{i},{i},t" for i in range(200)), "200,1.5,t", ""]
    (tmp_path / "t.csv").write_text("\n".join(lines))
    monkeypatch.setattr("pandas.lazy.physical.scan.csv.BLOCK_BYTES", 1024)
    monkeypatch.setattr("pandas.lazy.distributed.csv_files.BLOCK_BYTES", 1024)
    query = scan(tmp_path / "t.csv")
    if n == 1:
        # not cut, so read as the engine does
        monkeypatch.setattr(csv_pieces, "MIN_BYTES_TO_CUT", 1 << 20)
    check(query, n)
    check(query.select("i", "text"), n)


# ---------------------------------------------------------------------------
# Same result as the engine
# ---------------------------------------------------------------------------

QUERIES = {
    "all": lambda f: f,
    "filter": lambda f: f.filter(col("x") > 0).select("id", "s"),
    "group": lambda f: f.group_by("k").agg(
        col("x").sum().alias("s"), col("id").max().alias("m")
    ),
    "group_text": lambda f: f.group_by("s").agg(col("id").count().alias("n")),
    "sort": lambda f: f.sort("x"),
    "top_k": lambda f: f.sort("x").head(5),
    "head": lambda f: f.head(7),
    "row_number": lambda f: f.select("id", col("x").shift(1).alias("before")),
    "join": lambda f: f.join(
        f.filter(col("id") < 40).select("k", col("x").alias("y")), on="k"
    ),
    "dates": lambda f: f.filter(col("t") > pd.Timestamp("2020-01-04")),
}


@pytest.mark.parametrize("n", [1, 3, 8])
@pytest.mark.parametrize("name", QUERIES)
def test_query(tmp_path, table, name, n):
    table.to_csv(tmp_path / "t.csv", index=False)
    check(QUERIES[name](scan(tmp_path / "t.csv")), n)


@pytest.mark.parametrize("n", [1, 3, 8])
def test_several_files(tmp_path, table, n):
    for i, (start, stop) in enumerate(((0, 20), (20, 150), (150, 151), (151, 200))):
        table[start:stop].to_csv(tmp_path / f"{i}.csv", index=False)
    query = scan(tmp_path / "*.csv")
    check(query, n)
    check(QUERIES["group"](query), n)


@pytest.mark.parametrize(
    "text, options",
    [
        ("a;b\n1;2\n3;4\n5;6\n", {"sep": ";"}),
        ("1,2\n3,4\n5,6\n", {"header": False}),
        ('a "comment"\n\na,b\n1,2\n3,4\n', {"skip_rows": 1}),
        ("\n\na,b\n1,2\n\n3,4\n5,6", {}),
        ("a,b\n", {}),
        ("a,b\n1,2", {}),
        ("a,b\n1.5,\n2.5,\n3.5,\n", {}),
        ("a,b\n1,2000-01-01\n2,2000-01-02\n3,\n", {}),
        ("a,b\n1,\n2,\n3,x\n", {}),
    ],
)
@pytest.mark.parametrize("n", [2, 5])
def test_formats(tmp_path, text, options, n):
    (tmp_path / "t.csv").write_text(text)
    check(scan(tmp_path / "t.csv", **options), n)


def test_the_first_rows_are_read_on_one_worker(tmp_path, table):
    table.to_csv(tmp_path / "t.csv", index=False)
    source = scan(tmp_path / "t.csv", n_rows=30)
    plan = plan_distributed(source._get_optimized_plan())
    assert not any(stage.split for stage in plan.stages)
    check(scan(tmp_path / "t.csv").join(source.select("k", col("id").alias("i")), "k"))


# ---------------------------------------------------------------------------
# Quotes and line breaks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("chunk", [1, 2, 7, 1 << 20])
@pytest.mark.parametrize("n", [2, 3, 6])
def test_line_breaks_in_values(tmp_path, n, chunk, monkeypatch):
    monkeypatch.setattr(csv_pieces, "_CHUNK", chunk)
    texts = ["plain", "two\nlines", 'a "word"', '"', "\n", '"\n"', "a,b\n1,2\n", ""]
    results = set()
    for seed in range(30):
        rng = np.random.default_rng(seed)
        frame = pd.DataFrame({"a": range(12), "b": rng.choice(texts, 12)})
        path = tmp_path / f"{seed}.csv"
        frame.to_csv(path, index=False)
        query = scan(path)
        try:
            check(query, n)
        except NotImplementedError:
            results.add("refused")
        else:
            results.add("same")
    assert results == {"refused", "same"}


def test_values_that_start_inside_of_quotes(tmp_path):
    # the parts after the cuts have numbers where the file has text
    text = "9,9\n" * 400
    (tmp_path / "t.csv").write_text(f'a,b\nx,"{text}"\ny,"z"\n')
    query = scan(tmp_path / "t.csv")
    with pytest.raises(NotImplementedError):
        check(query, 4)
    assert query.schema.names == ["a", "b"]
    assert query.collect()["a"].tolist() == ["x", "y"]


def test_a_quote_inside_of_a_value(tmp_path):
    (tmp_path / "t.csv").write_text('a,b\n1,5" pipe\n2,"x"\n3,y\n4,z\n')
    check(scan(tmp_path / "t.csv"), 2)


# ---------------------------------------------------------------------------
# Missing values that show late
# ---------------------------------------------------------------------------


@pytest.fixture
def late_nulls(tmp_path, monkeypatch):
    """A file whose first block has no missing value."""
    n = 400
    frame = pd.DataFrame({"i": np.arange(n), "k": np.arange(n) % 3})
    frame["b"] = frame["i"] % 2 == 0
    frame = frame.astype(object)
    frame.loc[300, "i"] = None
    frame.loc[390, "b"] = None
    frame.to_csv(tmp_path / "t.csv", index=False)
    find = csv_pieces.find_csv_pieces

    def with_small_blocks(path, csv_format, known=frozenset()):
        small = CSVFormat(csv_format.sep, csv_format.header, csv_format.skip_rows, 512)
        return find(path, small, known)

    monkeypatch.setattr(
        "pandas.lazy.distributed.csv_files.find_csv_pieces", with_small_blocks
    )
    key = CSVSource.key

    def with_few_rows(source):
        found = key(source)
        return found._replace(format=replace(found.format, block_size=512))

    monkeypatch.setattr(CSVSource, "key", with_few_rows)
    return scan(tmp_path / "t.csv")


@pytest.mark.parametrize(
    "query",
    [
        lambda f: f,
        lambda f: f.group_by("k").agg(col("i").sum().alias("s")),
        lambda f: f.sort("i", descending=True),
    ],
)
def test_starts_again_with_the_right_types(late_nulls, query):
    workers = check(query(late_nulls), 4)
    assert len(workers.plans) > 1


def test_no_second_start_for_missing_values_seen(tmp_path):
    # parts with and without one are both as planned
    frame = pd.DataFrame({"i": np.arange(400.0), "k": np.arange(400) % 3})
    frame.loc[3, "i"] = None
    frame["i"] = frame["i"].astype("Int64")
    frame.to_csv(tmp_path / "t.csv", index=False)
    query = scan(tmp_path / "t.csv")
    assert len(check(query, 4).plans) == 1
    assert len(check(query.sort("i", descending=True), 4).plans) == 1


def test_missing_values_in_other_files(tmp_path, monkeypatch):
    monkeypatch.setattr(csv_reader, "_LOOK_AT_MORE_BYTES", 1)
    for i in range(20):
        frame = pd.DataFrame({"i": range(50), "b": True, "t": "x"}).astype(object)
        if i == 4:
            frame.loc[7] = [None, None, None]
        frame.to_csv(tmp_path / f"{i:02}.csv", index=False)
    query = scan(f"{tmp_path}/*.csv")
    assert len(check(query, 4).plans) == 1


def test_says_which_types_the_columns_have(late_nulls):
    plan = plan_distributed(late_nulls._get_optimized_plan())
    with pytest.raises(OtherTypesInPart, match="other types") as info:
        simulate(plan, 1)
    assert info.value.types.keys() <= {"i", "b"}
    copy = pickle.loads(pickle.dumps(info.value))
    assert (copy.key, copy.types) == (info.value.key, info.value.types)
    assert str(copy) == str(info.value)


def test_worker_processes(tmp_path, table):
    # larger than MIN_BYTES_TO_CUT, which workers do not have changed
    frame = pd.concat([table] * 400, ignore_index=True).astype({"id": object})
    frame["id"] = np.arange(len(frame))
    frame["late"] = frame["id"].astype(object)
    frame.loc[79_000, "late"] = None
    frame.to_csv(tmp_path / "t.csv", index=False)
    assert (tmp_path / "t.csv").stat().st_size > 3 << 20
    query = scan(tmp_path / "t.csv").filter(col("k") > 2)
    with LocalWorkers(2, threads=1) as workers:
        for q in (query, query.group_by("k").agg(col("late").sum().alias("s"))):
            with tm.assert_produces_warning(None):
                result = q.collect(workers=workers)
            tm.assert_frame_equal(result, q.collect(use_physical_planner=False))
        rows = [run.rows for run in workers.stage_runs if run.stage == 1]
        assert len(rows) == 2 and all(rows), workers.stage_runs


# ---------------------------------------------------------------------------
# Sorts on computed keys
# ---------------------------------------------------------------------------

KEYS = {
    "number": [col("x") * -2],
    "equal keys": [col("k") % 3],
    "text": [col("s").str.upper()],
    "bool": [col("x") > 0],
    "date": [col("t").dt.hour],
    "beside a name": [col("k") % 3, "x"],
    "after a name": ["k", col("x") ** 2],
    "alias": [(col("x") * 2).alias("id")],
    "same name": [(-col("x")).alias("x")],
}


@pytest.mark.parametrize("n", [2, 5])
@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("name", KEYS)
def test_sort(tmp_path, table, name, descending, n):
    table.to_parquet(tmp_path / "t.parquet", row_group_size=11)
    query = scan(tmp_path / "t.parquet").sort(*KEYS[name], descending=descending)
    plan = plan_distributed(query._get_optimized_plan())
    assert next(e.kind for e in plan.exchanges) == "range"
    check(query, n)


def test_number_of_parts_of_filtered_files(tmp_path, monkeypatch):
    frame = pd.DataFrame({"k": np.arange(500), "x": np.arange(500) % 10})
    for i in range(4):
        frame.to_csv(tmp_path / f"{i}.csv", index=False)
    rows = scan(str(tmp_path / "*.csv")).filter(col("x") > 3)
    monkeypatch.setattr(cost, "BROADCAST_MAX_ROWS", 0)
    plan = plan_distributed(rows.join(rows, on="k")._get_optimized_plan())
    # as if the filter dropped no row: 2,000 of two values, about
    monkeypatch.setattr(parts, "PART_BYTES", 2_000 * 16 / 40)
    assert 30 <= parts.parts_for(plan, 2) <= 50
