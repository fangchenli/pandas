"""Files that are empty, differ from one another or are not well formed."""

import glob

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    concat,
    scan,
)

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

MODES = [{}, {"use_physical_planner": False}, {"memory_budget": 200_000}]
QUERIES = {
    "all": (lambda lf: lf, lambda df: df),
    "filter": (lambda lf: lf.filter(col("i") > 1), lambda df: df[df["i"] > 1]),
    "aggregate": (
        lambda lf: lf.agg(col("i").sum().alias("t"), col("s").count().alias("n")),
        lambda df: pd.DataFrame({"t": [df["i"].sum()], "n": [df["s"].count()]}),
    ),
    "group": (
        lambda lf: lf.group_by("s").agg(col("i").sum().alias("t")).sort("s"),
        lambda df: df.groupby("s", as_index=False).agg(t=("i", "sum")),
    ),
    "head": (lambda lf: lf.head(2), lambda df: df.head(2)),
}


def _frame():
    return pd.DataFrame(
        {
            "i": [1, 2, 3, 4],
            "f": [1.5, None, 3.5, 4.5],
            "s": ["a", "b", None, "d"],
        }
    )


def _table(frame):
    return pa.Table.from_pandas(frame, preserve_index=False)


def _no_rows(path):
    _frame().iloc[:0].to_parquet(path)


def _no_row_groups(path):
    pq.ParquetWriter(path, _table(_frame()).schema).close()


def _row_groups_without_rows(path):
    with pq.ParquetWriter(path, _table(_frame()).schema) as writer:
        writer.write_table(_table(_frame().iloc[:0]))
        writer.write_table(_table(_frame()))
        writer.write_table(_table(_frame().iloc[:0]))


def _a_row_a_group(path):
    _frame().to_parquet(path, row_group_size=1)


def _one_row(path):
    _frame().iloc[:1].to_parquet(path)


@pytest.mark.parametrize(
    "write",
    [_no_rows, _no_row_groups, _row_groups_without_rows, _a_row_a_group, _one_row],
)
@pytest.mark.parametrize("query", list(QUERIES))
def test_parquet_files_with_few_rows(tmp_path, write, query):
    path = str(tmp_path / "x.parquet")
    write(path)
    lazy, eager = QUERIES[query]
    expected = eager(pd.read_parquet(path)).reset_index(drop=True)
    for mode in MODES:
        got = lazy(scan(path)).collect(**mode)
        tm.assert_frame_equal(got, expected, check_dtype=len(expected) > 0)


class TestFilesThatDiffer:
    @pytest.mark.parametrize(
        "second",
        [
            lambda df: df.assign(i=df["i"] + 0.5),
            lambda df: df.assign(i=df["i"].astype(str)),
            lambda df: df.assign(i=df["i"] > 2),
            lambda df: df.assign(i=pd.to_datetime("2024-01-01")),
        ],
    )
    def test_other_kind_of_type_is_refused(self, tmp_path, second):
        # the readers of one file took the file's own type: a sum, a filter
        # and a plain read of such files gave values of different types, and
        # times were read as whole numbers
        _frame().to_parquet(tmp_path / "1.parquet")
        second(_frame()).to_parquet(tmp_path / "2.parquet")
        lazy = scan(str(tmp_path / "*.parquet"))
        for query in (
            lazy,
            lazy.agg(col("i").sum().alias("t")),
            lazy.filter(col("i") > 2),
        ):
            with pytest.raises(ValueError, match="types that do not go together"):
                query.collect()

    def test_other_width_is_read(self, tmp_path):
        first = _frame()
        second = first.assign(
            i=first["i"].astype("int32") + 10, f=first["f"].astype("float32")
        )
        first.to_parquet(tmp_path / "1.parquet")
        second.to_parquet(tmp_path / "2.parquet")
        both = pd.concat([first, second], ignore_index=True)
        lazy = scan(str(tmp_path / "*.parquet"))
        for mode in MODES:
            tm.assert_frame_equal(lazy.collect(**mode), both, check_dtype=False)
            got = lazy.agg(col("i").sum().alias("t"), col("f").sum().alias("u"))
            assert got.collect(**mode).iloc[0].tolist() == [60, 19.0]

    @pytest.mark.parametrize("listed", [sorted, lambda files: sorted(files)[::-1]])
    def test_a_column_a_later_file_lacks_is_missing(
        self, tmp_path, listed, monkeypatch
    ):
        # as read_parquet reads the folder, in whatever order the folder is listed
        found = glob.glob
        monkeypatch.setattr(
            glob, "glob", lambda *args, **kw: listed(found(*args, **kw))
        )
        _frame().to_parquet(tmp_path / "1.parquet")
        _frame()[["i", "f"]].to_parquet(tmp_path / "2.parquet")
        expected = pd.read_parquet(tmp_path)
        lazy = scan(str(tmp_path / "*.parquet"))
        for mode in MODES:
            tm.assert_frame_equal(lazy.collect(**mode), expected)
            got = lazy.filter(col("s").is_null()).agg(col("i").sum().alias("t"))
            assert got.collect(**mode)["t"].tolist() == [13]

    def test_a_column_spelled_in_two_ways_is_refused(self, tmp_path):
        # the later file's rows read as missing, and a sum left them out
        pd.DataFrame({"n": [1], "fee": [1.25]}).to_parquet(tmp_path / "1.parquet")
        pd.DataFrame({"n": [2], "Fee": [1.75]}).to_parquet(tmp_path / "2.parquet")
        lazy = scan(str(tmp_path / "*.parquet"))
        for mode in MODES:
            for query in (lazy, lazy.agg(col("fee").sum().alias("t"))):
                with pytest.raises(ValueError, match="spell a column in two ways"):
                    query.collect(**mode)
        files = sorted(glob.glob(str(tmp_path / "*.parquet")))
        both = concat([scan(file).rename(str.lower) for file in files])
        assert both.agg(col("fee").sum().alias("t")).collect()["t"].tolist() == [3.0]

    def test_a_query_that_reads_other_columns_runs(self, tmp_path):
        frames = [
            pd.DataFrame({"n": [1, 2], "v": [0.5, 1.5], "fee": [1.25, 1.0]}),
            pd.DataFrame({"n": [3, 4], "v": [2.5, 3.5], "Fee": [1.75, 2.0]}),
        ]
        for i, frame in enumerate(frames):
            frame.to_parquet(tmp_path / f"{i}.parquet")
        lazy = scan(str(tmp_path / "*.parquet"))
        expected = pd.concat(frames, ignore_index=True)[["n", "v"]]
        reads_it = lazy.filter(col("fee") > 1).select("n")
        for mode in MODES:
            tm.assert_frame_equal(lazy.select("n", "v").collect(**mode), expected)
            kept = lazy.filter(col("n") > 1).select("v").collect(**mode)
            assert kept["v"].tolist() == [1.5, 2.5, 3.5]
            total = lazy.agg(col("v").sum().alias("t")).collect(**mode)
            assert total["t"].tolist() == [8.0]
            with pytest.raises(ValueError, match="spell a column in two ways"):
                reads_it.collect(**mode)
            # in one query, a scan that reads it beside one that does not
            joined = lazy.select("n", "v").join(lazy.select("n", "fee"), on="n")
            with pytest.raises(ValueError, match="spell a column in two ways"):
                joined.collect(**mode)


class TestTimesComparedWithText:
    """``col("t") >= "2023-03-01"``, which eager pandas reads as a time beside a
    ``datetime64`` column. Arrow, which tests the row groups of a file, does not."""

    TESTS = {
        ">=": lambda c: c >= "2023-03-01",
        "<": lambda c: c < "2023-02-01 12:30",
        "==": lambda c: c == "2023-02-03 04:00:00",
        "!=": lambda c: c != "2023-02-03",
        "a month": lambda c: c >= "2023-03",
        "not": lambda c: ~(c >= "2023-03-01"),
        "or": lambda c: (c < "2023-01-05") | (c >= "2023-03-25"),
        "no time": lambda c: c >= "soon",
        "a zone in the text": lambda c: c >= "2023-03-01T00:00:00+02:00",
    }

    @staticmethod
    def _file(tmp_path, kind):
        times = pd.date_range("2023-01-01", periods=2_000, freq="h")
        column = {
            "zoned": lambda: times.tz_localize("UTC"),
            "date": lambda: times.date,
        }.get(kind, lambda: times.as_unit(kind))()
        df = pd.DataFrame({"t": column, "v": np.arange(len(times))})
        path = str(tmp_path / "times.parquet")
        df.to_parquet(path, row_group_size=300)
        return path

    @pytest.mark.parametrize("test", TESTS)
    @pytest.mark.parametrize("backend", [None, "pyarrow", "numpy_nullable"])
    @pytest.mark.parametrize("kind", ["us", "ns", "s", "zoned", "date"])
    def test_as_eager(self, tmp_path, kind, backend, test):
        path = self._file(tmp_path, kind)
        options = {} if backend is None else {"dtype_backend": backend}
        df = pd.read_parquet(path, **options)
        func = self.TESTS[test]
        lazy = scan(path, **options).filter(func(col("t"))).select("v")
        try:
            expected = df[func(df["t"])][["v"]].reset_index(drop=True)
        except TypeError:
            for mode in MODES:
                with pytest.raises(TypeError, match="omparison|not supported"):
                    lazy.collect(**mode)
            return
        for mode in MODES:
            tm.assert_frame_equal(lazy.collect(**mode), expected)

    def test_the_row_groups_are_still_tested(self, tmp_path):
        from pandas.lazy.physical.scan.arrow_filter import ArrowFilter

        lazy = scan(self._file(tmp_path, "us"))
        made = ArrowFilter(lazy.schema, None).of(col("t") >= "2023-03-01")
        assert "2023-03-01 00:00:00" in str(made)
        assert ArrowFilter(lazy.schema, None).of(col("v") >= "5") is None


class TestWhatScanTakes:
    def test_folder(self, tmp_path):
        _frame().to_parquet(tmp_path / "1.parquet")
        _frame().to_parquet(tmp_path / "2.parquet")
        got = scan(str(tmp_path)).collect()
        tm.assert_frame_equal(got, pd.read_parquet(tmp_path))

    @pytest.mark.parametrize("n", [1, 4, 5, 9])
    def test_first_rows_of_a_folder(self, tmp_path, n):
        # the folder itself was opened as a file
        _frame().to_parquet(tmp_path / "1.parquet")
        _frame().to_parquet(tmp_path / "2.parquet")
        expected = pd.read_parquet(tmp_path).head(n)
        for mode in MODES:
            tm.assert_frame_equal(scan(str(tmp_path)).head(n).collect(**mode), expected)

    @pytest.mark.parametrize("ending", ["parquet", "csv"])
    @pytest.mark.parametrize(
        "pattern, found",
        [("f?", [1, 2, 3]), ("f[12]", [1, 2]), ("f[!1]", [2, 3]), ("f*", [1, 2, 3])],
    )
    def test_patterns(self, tmp_path, ending, pattern, found):
        # only a pattern with a star was taken for one
        for i in (1, 2, 3):
            frame = pd.DataFrame({"n": [i]})
            if ending == "csv":
                frame.to_csv(tmp_path / f"f{i}.csv", index=False)
            else:
                frame.to_parquet(tmp_path / f"f{i}.parquet")
        lazy = scan(str(tmp_path / f"{pattern}.{ending}"))
        for mode in MODES:
            assert lazy.collect(**mode)["n"].tolist() == found
            total = lazy.agg(col("n").sum().alias("t")).collect(**mode)
            assert total["t"].tolist() == [sum(found)]

    def test_file_named_like_a_pattern(self, tmp_path):
        pd.DataFrame({"n": [7]}).to_parquet(tmp_path / "f[1].parquet")
        pd.DataFrame({"n": [1]}).to_parquet(tmp_path / "f1.parquet")
        assert scan(str(tmp_path / "f[1].parquet")).collect()["n"].tolist() == [7]

    def test_pattern_that_matches_nothing(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="f\\[89\\]"):
            scan(str(tmp_path / "f[89].parquet"))

    def test_folder_of_csv_files(self, tmp_path):
        _frame().to_csv(tmp_path / "1.csv", index=False)
        _frame().to_csv(tmp_path / "2.csv", index=False)
        got = scan(str(tmp_path)).collect()
        assert got["i"].tolist() == [1, 2, 3, 4, 1, 2, 3, 4]

    def test_folder_of_several_formats(self, tmp_path):
        _frame().to_parquet(tmp_path / "1.parquet")
        _frame().to_csv(tmp_path / "2.csv", index=False)
        with pytest.raises(ValueError, match="Cannot infer file format"):
            scan(str(tmp_path))

    def test_list_of_paths(self, tmp_path):
        with pytest.raises(TypeError, match=r"concat\(\[scan\(path\)"):
            scan([str(tmp_path / "1.parquet"), str(tmp_path / "2.parquet")])

    def test_csv_header_with_a_name_twice(self, tmp_path):
        # the second of the two columns was dropped
        path = tmp_path / "x.csv"
        path.write_text("a,a,b\n1,2,3\n")
        with pytest.raises(ValueError, match=r"more than one column named \['a'\]"):
            scan(str(path))

    def test_parquet_file_with_a_name_twice(self, tmp_path):
        path = str(tmp_path / "x.parquet")
        table = pa.Table.from_arrays([pa.array([1]), pa.array([2])], names=["a", "a"])
        pq.write_table(table, path)
        with pytest.raises(ValueError, match=r"more than one column named \['a'\]"):
            scan(path)

    @pytest.mark.parametrize(
        "text",
        ["a,b\n1,2\n3,4", "a,b\r\n1,2\r\n3,4\r\n", "a,b\n1,2\n\n3,4\n\n", "a,b\n"],
        ids=["no newline at the end", "crlf", "blank lines", "header only"],
    )
    def test_csv_layouts(self, tmp_path, text):
        path = tmp_path / "x.csv"
        path.write_bytes(text.encode())
        expected = pd.read_csv(path)
        for mode in MODES[:2]:
            got = scan(str(path)).collect(**mode)
            tm.assert_frame_equal(got, expected, check_dtype=len(expected) > 0)
            assert np.array_equal(got.columns, ["a", "b"])


class TestCSVText:
    TEXT = "zip,n,day,b\n01001,1,2024-01-05,TRUE\n,2,2024-01-06,false\n00210,3,,\n"

    @pytest.mark.parametrize("backend", [None, "numpy_nullable", "pyarrow"])
    def test_columns_read_as_text(self, tmp_path, backend):
        # codes with leading zeros were numbers before a query could cast them
        path = tmp_path / "x.csv"
        path.write_text(self.TEXT)
        kinds = {"zip": str, "day": "str", "b": str}
        options = {} if backend is None else {"dtype_backend": backend}
        expected = pd.read_csv(path, dtype=kinds, **options)
        lazy = scan(str(path), dtype=kinds, **options)
        for mode in MODES:
            # (under a backend the text is that backend's, as any text of the scan)
            got = lazy.collect(**mode)
            tm.assert_frame_equal(got, expected, check_dtype=backend is None)
            kept = lazy.filter(col("zip").str.startswith("0")).select("n")
            assert kept.collect(**mode)["n"].tolist() == [1, 3]

    def test_text_of_many_rows_in_several_files(self, tmp_path):
        rng = np.random.default_rng(0)
        for i in range(3):
            codes = [f"{k:05d}" for k in rng.integers(0, 99_999, 60_000)]
            frame = pd.DataFrame({"zip": codes, "n": np.arange(60_000)})
            frame.to_csv(tmp_path / f"{i}.csv", index=False)
        expected = pd.concat(
            [pd.read_csv(tmp_path / f"{i}.csv", dtype={"zip": str}) for i in range(3)],
            ignore_index=True,
        )
        lazy = scan(str(tmp_path / "*.csv"), dtype={"zip": str})
        for mode in MODES:
            tm.assert_frame_equal(lazy.collect(**mode), expected)

    @pytest.mark.parametrize(
        "dtype, error, match",
        [
            ({"zip": "int64"}, ValueError, "cast the column after the scan"),
            ({"nope": str}, ValueError, "does not have"),
            (["zip"], TypeError, "mapping of column names"),
        ],
    )
    def test_what_dtype_takes(self, tmp_path, dtype, error, match):
        path = tmp_path / "x.csv"
        path.write_text(self.TEXT)
        with pytest.raises(error, match=match):
            scan(str(path), dtype=dtype)

    def test_dtype_is_for_csv(self, tmp_path):
        _frame().to_parquet(tmp_path / "x.parquet")
        with pytest.raises(ValueError, match="dtype is for CSV files"):
            scan(str(tmp_path / "x.parquet"), dtype={"s": str})

    @pytest.mark.parametrize("query", [lambda lf: lf, lambda lf: lf.select("a")])
    def test_text_that_is_not_utf8_raises(self, tmp_path, query):
        # as read_csv: it came back as bytes, which no text is equal to, so a
        # filter found no rows
        path = tmp_path / "x.csv"
        path.write_bytes("a,b\n1,caf\xe9\n2,x\n".encode("latin1"))
        with pytest.raises(UnicodeDecodeError, match="can't decode byte 0xe9"):
            pd.read_csv(path)
        with pytest.raises(UnicodeDecodeError, match="can't decode byte 0xe9"):
            query(scan(str(path))).collect()
