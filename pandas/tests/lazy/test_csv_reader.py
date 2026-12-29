"""CSV files are read by eager pandas' parser, a part of the file per thread
(pandas/lazy/backends/csv_reader.py): the parts may be cut inside of quotes, and
later rows may not fit the types that the first ones show."""

import os

import numpy as np
import pytest

from pandas.errors import ParserError

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    scan,
)
from pandas.lazy.backends import csv_reader
from pandas.lazy.csv_pieces import CSVFormat
from pandas.lazy.frame import LazyDataFrame
from pandas.lazy.physical import fused

N = 300


@pytest.fixture(params=[60, 1000])
def small_parts(request, monkeypatch):
    """Parts of so many bytes, and types from the first 200 bytes."""
    monkeypatch.setattr(csv_reader, "PART_BYTES", request.param)
    monkeypatch.setattr(csv_reader, "_FIRST_PART_BYTES", 1)
    monkeypatch.setattr(csv_reader, "_LAST_PART_BYTES", 1)
    real = CSVFormat.first_rows

    def first_rows(self, file, columns=None):
        small = CSVFormat(self.sep, self.header, self.skip_rows, 200)
        return real(small, file, columns)

    monkeypatch.setattr(CSVFormat, "first_rows", first_rows)


def written(tmp_path, values, name="t.csv", **kwargs):
    path = tmp_path / name
    frame = pd.DataFrame({"n": np.arange(len(values)), "v": values}, dtype=object)
    frame.to_csv(path, index=False, **kwargs)
    return path


def late(first, *last):
    return [first(i) for i in range(N - len(last))] + list(last)


LATE = {
    "a whole number missing": late(int, None, 7),
    "a fraction": late(int, 0.5, 7),
    "a text among numbers": late(int, "x", 7),
    "a fraction, then a text": late(int, 0.5, *range(100), "x"),
    "a number no integer holds": late(int, 2**70, 7),
    "a bool missing": late(lambda i: i % 3 == 0, None, True),
    "a number among bools": late(lambda i: i % 3 == 0, 12, True),
    "a text among dates": late(lambda i: f"2020-01-{i % 28 + 1:02}", "x"),
    "a time among dates": late(
        lambda i: f"2020-01-{i % 28 + 1:02}", "2020-01-02 03:04:05"
    ),
    "parts of seconds": late(
        lambda i: f"2020-01-02 03:04:{i % 60:02}", "2020-01-02 03:04:05.5"
    ),
    "a fraction among times with an offset": late(
        lambda i: f"2020-01-02 03:04:{i % 60:02}+01:00", "2020-01-02 03:04:05.5Z"
    ),
    "a time without its offset": late(
        lambda i: f"2020-01-02 03:04:{i % 60:02}Z", "2020-01-02 03:04:05"
    ),
    "a time of day missing": late(lambda i: f"03:04:{i % 60:02}", None),
    "a text among times of day": late(lambda i: f"03:04:{i % 60:02}", "x"),
    "numbers after missing values": late(lambda i: None, 3, 4),
    "texts after missing values": late(lambda i: None, "x", "y"),
    "bools after missing values": late(lambda i: None, True, False),
    "numbers among texts": late(lambda i: f"id{i}", *range(100)),
    "nothing": late(lambda i: None),
}


@pytest.mark.parametrize("dtype_backend", [None, "pyarrow", "numpy_nullable"])
@pytest.mark.parametrize("name", LATE)
@pytest.mark.filterwarnings("ignore:Series.values returning")  # (Arrow 16)
def test_types_of_later_rows(tmp_path, small_parts, name, dtype_backend):
    path = written(tmp_path, LATE[name])
    options = {} if dtype_backend is None else {"dtype_backend": dtype_backend}
    expected = pd.read_csv(path, engine="pyarrow", **options)
    query = scan(path, dtype_backend=dtype_backend)
    if name == "nothing" and dtype_backend == "numpy_nullable":
        # (eager's Int64 of a column without a value)
        expected["v"] = np.full(N, None, object)
    tm.assert_frame_equal(query.collect(), expected)

    streamed = pd.concat(list(query.collect(streaming=True)), ignore_index=True)
    assert streamed["n"].tolist() == list(range(N))
    assert streamed["v"].isna().tolist() == expected["v"].isna().tolist()

    query.sink_parquet(tmp_path / "out.parquet")
    result = pd.read_parquet(tmp_path / "out.parquet")
    assert result["v"].isna().tolist() == expected["v"].isna().tolist()

    result = query.group_by("v").agg(col("n").sum().alias("s")).sort("s").collect()
    grouped = expected.groupby("v")["n"].sum().sort_values()
    assert result["s"].tolist() == grouped.tolist()


def test_types_are_remembered(tmp_path, small_parts, monkeypatch):
    path = written(tmp_path, LATE["a whole number missing"])
    # (a file that has just changed may change again)
    os.utime(path, (1, 1))
    monkeypatch.setattr("pandas.lazy.backends.parquet_files._SETTLED", 0)
    again = []
    real = LazyDataFrame._with_types_of
    monkeypatch.setattr(
        LazyDataFrame,
        "_with_types_of",
        lambda self, error: again.append(error) or real(self, error),
    )
    query = scan(path)
    total = query.agg(col("v").sum().alias("s"))
    first = total.collect()
    assert len(again) == 1
    tm.assert_frame_equal(query.agg(col("v").sum().alias("s")).collect(), first)
    assert scan(path).schema["v"].numpy_dtype == np.dtype("int64")
    tm.assert_frame_equal(scan(path).agg(col("v").sum().alias("s")).collect(), first)
    assert len(again) == 1


def test_a_file_object_is_not_written_twice(tmp_path, small_parts):
    path = written(tmp_path, LATE["a fraction"])
    with open(tmp_path / "out.parquet", "wb") as file:
        with pytest.raises(ValueError, match="later rows of .*t.csv do not have"):
            scan(path).sink_parquet(file)


def test_other_types_after_wider_ones_in_the_file(tmp_path, small_parts, monkeypatch):
    # the first attempt ends as a time follows missing values, the next one at a date
    monkeypatch.setattr(csv_reader, "PART_BYTES", 1)
    n = 200
    frame = pd.DataFrame(
        {
            "time": [None] * 3 + ["03:04:05"] * (n - 3),
            "date": [None] * (n - 1) + ["2020-01-02"],
        }
    )
    path = tmp_path / "a.csv"
    frame.to_csv(path, index=False)
    scan(path).sink_parquet(tmp_path / "a.parquet")
    result = pd.read_parquet(tmp_path / "a.parquet")
    tm.assert_frame_equal(result, pd.read_csv(path, engine="pyarrow"))


def test_many_columns_with_other_types_later(tmp_path, small_parts, monkeypatch):
    # each in its own part, all found by the second read
    frame = pd.DataFrame({f"c{i}": np.arange(N) for i in range(8)}, dtype=object)
    for i in range(8):
        frame.loc[100 + 20 * i, f"c{i}"] = None
    frame.to_csv(tmp_path / "t.csv", index=False)
    again = []
    real = LazyDataFrame._with_types_of
    monkeypatch.setattr(
        LazyDataFrame,
        "_with_types_of",
        lambda self, error: again.append(error) or real(self, error),
    )
    result = scan(tmp_path / "t.csv").collect()
    tm.assert_frame_equal(result, pd.read_csv(tmp_path / "t.csv"))
    assert len(again) <= 2


@pytest.mark.parametrize("lineterminator", ["\n", "\r\n"])
def test_line_breaks_in_quotes(tmp_path, small_parts, lineterminator):
    texts = ["a\nb", 'say "x"\n', "\n\n\n", "plain", "a,b", '"', None]
    values = [texts[i % 7] for i in range(N)]
    # (one that goes on for many parts, with other types than those of the columns)
    values[150] = "1,2\n" * 500
    path = written(tmp_path, values, lineterminator=lineterminator)
    expected = pd.read_csv(path)
    tm.assert_frame_equal(scan(path).collect(), expected)
    result = scan(path).filter(col("n") % 2 == 1).select("n").collect()
    assert result["n"].tolist() == list(range(1, N, 2))
    for n in (0, 1, 149, 152, N):
        tm.assert_frame_equal(scan(path).head(n).collect(), expected.head(n))


@pytest.mark.parametrize("columns", [["a"], ["b"], ["c"]])
@pytest.mark.parametrize("size", [5, 9, 14, 33])
@pytest.mark.parametrize("text", ['"line\nbreak",{0}', '"line\nbreak"', "{0}{0}"])
def test_parts_that_do_not_reach_a_column(tmp_path, monkeypatch, columns, size, text):
    # a parser must not give the rows it failed on with those of its next part
    monkeypatch.setattr(csv_reader, "PART_BYTES", size)
    monkeypatch.setattr(csv_reader, "_LAST_PART_BYTES", 1)
    path = tmp_path / "t.csv"
    rows = [f"{i}," + text.format(i) for i in range(60)]
    path.write_text("\n".join(["a,b,c", *rows, "60,x,60"]))
    expected = pd.read_csv(path, usecols=columns)
    tm.assert_frame_equal(scan(path).select(*columns).collect(), expected)


def test_line_breaks_in_the_first_row_without_header(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text('"a\n\nb",1\nc,2\n', newline="")
    result = scan(path, header=False).collect()
    assert result.iloc[:, 0].tolist() == ["a\n\nb", "c"]
    assert result.iloc[:, 1].tolist() == [1, 2]


def test_a_quote_that_does_not_end(tmp_path, small_parts):
    path = written(tmp_path, [f"x{i}" for i in range(N)])
    with open(path, "a") as file:
        file.write('300,"x\n' + "301,y\n" * 50)
    with pytest.raises(ParserError, match="from line .*EOF inside string"):
        scan(path).collect()


def test_a_row_with_too_many_values(tmp_path, small_parts):
    path = written(tmp_path, list(range(N)))
    with open(path, "a") as file:
        file.write("300,1,2\n")
    with pytest.raises(ParserError, match="t.csv, from line .*saw 3"):
        scan(path).collect()


def test_a_row_with_too_few_values_as_eager(tmp_path, small_parts):
    path = written(tmp_path, list(range(N)))
    with open(path, "a") as file:
        file.write("300\n301,5\n")
    tm.assert_frame_equal(scan(path).collect(), pd.read_csv(path))


@pytest.mark.parametrize("rows", ["3\n4,5\n", "4,5\n3\n", "3\n6\n"])
@pytest.mark.parametrize("columns", [["a", "b"], ["b"]])
def test_too_few_values_in_the_first_block(tmp_path, rows, columns):
    path = tmp_path / "t.csv"
    path.write_text("a,b\n" + rows)
    expected = pd.read_csv(path, usecols=columns)
    tm.assert_frame_equal(scan(path).select(*columns).collect(), expected)


def test_a_first_row_longer_than_the_header(tmp_path):
    # eager takes the first column for an index then
    path = tmp_path / "t.csv"
    path.write_text("a,b\n1,2,3\n4,5,6\n")
    with pytest.raises(ValueError, match="Expected 2 columns, got 3"):
        scan(path)


def test_several_files(tmp_path, small_parts):
    written(tmp_path, [], "0.csv")
    written(tmp_path, list(range(N)), "1.csv")
    written(tmp_path, [1.5, None], "2.csv")
    # (its columns in another order)
    frame = pd.DataFrame({"v": [7, 8], "n": [0, 1]})
    frame.to_csv(tmp_path / "3.csv", index=False)
    result = scan(tmp_path / "*.csv").collect()
    assert result.columns.tolist() == ["n", "v"]
    assert result["n"].dtype == np.dtype("int64")
    expected = pd.Series([*range(N), 1.5, None, 7, 8], name="v", dtype="float64")
    tm.assert_series_equal(result["v"], expected)


@pytest.mark.parametrize("skip_rows", [0, 3])
@pytest.mark.parametrize("sep", [",", ";", "\t"])
def test_without_header(tmp_path, small_parts, sep, skip_rows):
    path = tmp_path / "t.csv"
    frame = pd.DataFrame({"f0": np.arange(N), "f1": np.arange(N) / 4})
    with open(path, "w") as file:
        file.write("not a row\n" * skip_rows)
        frame.to_csv(file, index=False, header=False, sep=sep)
    query = scan(path, sep=sep, header=False, skip_rows=skip_rows)
    tm.assert_frame_equal(query.collect(), frame)


@pytest.mark.parametrize("name", ["t.csv", "t.csv.gz"])
@pytest.mark.parametrize("memory_budget", [None, 50_000])
def test_queries(tmp_path, small_parts, name, memory_budget):
    # (Arrow reads the compressed file)
    rng = np.random.default_rng(1)
    frame = pd.DataFrame(
        {
            "k": rng.integers(0, 9, 1000),
            "t": rng.choice(["a", "bb", "ccc"], 1000),
            "x": rng.integers(0, 100, 1000),
        }
    )
    frame = pd.concat([frame] * 4, ignore_index=True)
    frame.to_csv(tmp_path / name, index=False)
    source = scan(tmp_path / name, format="csv")
    kept = frame[frame["x"] > 30]

    def check(query, expected, sort=True):
        result = query.collect(memory_budget=memory_budget)
        if sort:
            by = list(expected.columns)
            expected = expected.sort_values(by, ignore_index=True)
            result = result.sort_values(by, ignore_index=True)
        tm.assert_frame_equal(result, expected.reset_index(drop=True))

    big = source.filter(col("x") > 30)
    for keys in (["k"], ["t"], ["k", "t"]):
        expected = kept.groupby(keys, as_index=False).agg(s=("x", "sum"))
        check(big.group_by(*keys).agg(col("x").sum().alias("s")), expected)
        check(big.select(*keys).distinct(), kept[keys].drop_duplicates())
    check(big, kept, sort=False)
    check(source.sort("x", "k", "t"), frame.sort_values(["x", "k", "t"]), sort=False)
    window = col("x").sum().over("k").alias("w")
    expected = kept.assign(w=kept.groupby("k")["x"].transform("sum"))
    check(big.with_columns(window), expected, sort=False)
    check(
        source.agg(col("x").sum().alias("s")), pd.DataFrame({"s": [frame["x"].sum()]})
    )


@pytest.mark.parametrize("memory_budget", [None, 100_000])
def test_filters_below_a_chain_of_joins(
    tmp_path, small_parts, monkeypatch, memory_budget
):
    # the filter of a chain's table only marked its rows, which were lost as the
    # parts of the file were put together
    monkeypatch.setattr(fused, "_CHAIN_SELECTION_MIN_ROWS", 1)
    n = 5000
    rng = np.random.default_rng(3)
    df = pd.DataFrame(
        {"id": np.arange(n), "x": rng.integers(0, 100, n), "y": rng.random(n)}
    )
    path = tmp_path / "a.csv"
    df.to_csv(path, index=False)
    table = scan(path)
    result = (
        table.select("id", "x")
        .join(table.filter(col("x") < 5).select("id"), on="id")
        .join(table.filter(col("y") < 0.5).select("id"), on="id")
        .collect(memory_budget=memory_budget)
    )
    expected = df.loc[(df["x"] < 5) & (df["y"] < 0.5), ["id", "x"]]
    tm.assert_frame_equal(
        result.sort_values("id", ignore_index=True), expected.reset_index(drop=True)
    )
