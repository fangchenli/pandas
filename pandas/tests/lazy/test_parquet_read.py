"""Reading a Parquet file whole: chunked columns joined on all cores
(backends/arrow/chunks.py) and substring filters tested by the engine's
kernels row group by row group (``PhysicalParquetScan._read_whole``)."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    scan,
)
from pandas.lazy.backends.arrow import chunks
from pandas.lazy.physical.scans import PhysicalParquetScan

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")


def _arrays():
    words = [None if i % 7 == 0 else "ab"[: i % 3] * (i % 5) for i in range(100)]
    ints = [None if i % 7 == 0 else i for i in range(100)]
    yield pa.array(words, type=pa.string())
    yield pa.array(words, type=pa.large_string())
    yield pa.array([None if w is None else w.encode() for w in words], pa.binary())
    yield pa.array(ints, type=pa.int64())
    yield pa.array(ints, type=pa.int16())
    yield pa.array(ints, type=pa.float32())
    yield pa.array(ints, type=pa.int64()).cast(pa.timestamp("us"))
    yield pa.array(ints, type=pa.int32()).view(pa.date32())
    yield pa.array([None if i % 7 == 0 else i % 2 == 0 for i in range(100)])


class TestOneChunk:
    @pytest.fixture(autouse=True)
    def _always_parallel(self, monkeypatch):
        monkeypatch.setattr(chunks, "_PARALLEL_MIN_BYTES", 0)

    @pytest.mark.parametrize("arr", list(_arrays()), ids=lambda a: str(a.type))
    @pytest.mark.parametrize(
        "pieces",
        [
            [(3, 20), (30, 0), (40, 50), (95, 5)],
            [(1, 6), (8, 6)],  # no missing value
            [(0, 0), (0, 0)],
        ],
    )
    def test_same_as_combine_chunks(self, arr, pieces):
        chunked = pa.chunked_array(
            [arr.slice(start, n) for start, n in pieces], type=arr.type
        )
        got = chunks.one_chunk(chunked)
        got.validate(full=True)
        assert got.equals(chunked.combine_chunks())
        assert got.null_count == chunked.null_count

    def test_single_chunk_is_kept(self):
        arr = pa.array([1, 2, 3])
        assert chunks.one_chunk(pa.chunked_array([arr])) is not None
        assert chunks.one_chunk(arr) is arr


@pytest.fixture(scope="module")
def pages(tmp_path_factory):
    rng = np.random.default_rng(11)
    n = 120_000
    frame = pd.DataFrame(
        {
            "url": pd.array(
                [
                    f"http://site{i % 97}.example/{'google' if i % 13 == 0 else 'x'}"
                    for i in range(n)
                ],
                dtype="str",
            ),
            "phrase": pd.array(rng.choice(["", "cats", "dogs"], n), dtype="str"),
            "v": rng.integers(0, 1_000, n),
        }
    )
    out = tmp_path_factory.mktemp("pages") / "pages.parquet"
    pq.write_table(
        pa.Table.from_pandas(frame, preserve_index=False), out, row_group_size=10_000
    )
    return frame, str(out)


class TestTextSearch:
    @pytest.fixture
    def by_row_groups(self, monkeypatch):
        calls = []
        batches = PhysicalParquetScan._row_group_batches

        def spy(self, dataset, rows):
            calls.append(rows)
            return batches(self, dataset, rows)

        monkeypatch.setattr(PhysicalParquetScan, "_row_group_batches", spy)
        return calls

    @pytest.mark.parametrize(
        "query",
        [
            lambda lf: lf.filter(col("url").str.contains("google", regex=False)),
            lambda lf: lf.filter(
                col("url").str.contains("google", regex=False)
                & (col("phrase") != "")
                & (col("v") < 500)
            ),
            lambda lf: lf.filter(~col("url").str.contains("site1", regex=False)),
            lambda lf: lf.filter(col("url").str.contains("nowhere", regex=False)),
            lambda lf: (
                lf.filter(col("url").str.contains("google", regex=False))
                .group_by("phrase")
                .agg(col("v").sum().alias("s"), col("url").min().alias("u"))
            ),
        ],
    )
    def test_same_as_in_memory(self, pages, by_row_groups, query):
        frame, path = pages
        expected = query(frame.lazy()).collect()
        got = query(scan(path)).collect()
        tm.assert_frame_equal(got, expected)
        # (read whole: a task a row group; the group-by over few groups
        # takes batches of more)
        assert len(by_row_groups) == 1

    def test_other_filters_stay_with_arrow(self, pages, by_row_groups):
        frame, path = pages
        got = scan(path).filter(col("phrase") == "cats").collect()
        expected = frame.lazy().filter(col("phrase") == "cats").collect()
        tm.assert_frame_equal(got, expected)
        assert by_row_groups == []


class TestRowNumbersAfterFilter:
    # eager reads the file and then filters: the kept rows keep their row
    # numbers in the file
    @pytest.mark.parametrize("budget", [None, "1MB"])
    @pytest.mark.parametrize(
        "query",
        [
            lambda lf: lf.filter(col("v") < 100),
            lambda lf: lf.filter(col("url").str.contains("google", regex=False)),
            lambda lf: lf.filter(col("phrase") == "cats").select("v"),
            lambda lf: lf.filter(col("v") < 100).head(7),
        ],
    )
    def test_same_as_in_memory(self, pages, query, budget):
        frame, path = pages
        expected = query(frame.lazy()).reset_index().collect()
        got = query(scan(path)).reset_index().collect(memory_budget=budget)
        tm.assert_frame_equal(got, expected)


class TestGroupShare:
    # a group-by over a file it fits whole reads it in pieces only when its
    # groups are few (engine/pipeline.py ``_few_groups``)
    def test_share_of_a_sample(self, pages):
        _, path = pages
        physical = PhysicalParquetScan(path=path, schema=scan(path)._schema)
        assert physical.group_share(["phrase"], 10_000) == pytest.approx(3 / 10_000)
        assert physical.group_share(["v"], 10_000) == pytest.approx(0.1, abs=0.01)
        assert physical.group_share(["not a column"], 10_000) is None


class TestCut:
    # a filter on the reading threads cuts an Arrow column into slices when
    # the kept rows lie in a few runs (``scans._cut``)
    @pytest.mark.parametrize("seed", range(30))
    def test_rows_kept(self, seed):
        from pandas.lazy.physical.scans import _cut

        rng = np.random.default_rng(seed)
        n = int(rng.integers(1, 60))
        mask = np.ones(n, dtype=bool)
        mask[rng.integers(0, n, int(rng.integers(0, 4)))] = False
        if seed % 3 == 0:
            mask = rng.random(n) < 0.5
        words = pa.array([f"w{i}" for i in range(n)])
        text = pa.chunked_array([words]) if seed % 2 else words
        out = _cut({"s": text, "x": np.arange(n)}, mask, None)
        kept = np.flatnonzero(mask)
        if not len(kept):
            assert out is None
            return
        assert out["s"].to_pylist() == [f"w{i}" for i in kept]
        tm.assert_numpy_array_equal(out["x"], kept)


class TestStreamedGroupBy:
    # a group-by that takes the batches of a scan (few groups): the
    # row-wise steps below it run on the reading threads, and the mean of a
    # 64-bit integer or Arrow column merges partial float sums instead of
    # holding every row (ClickBench q28, the mean of a text length)
    @pytest.fixture
    def path(self, tmp_path):
        rng = np.random.default_rng(4)
        n = 40_000
        df = pd.DataFrame(
            {
                "k": rng.integers(0, 4, n),
                "i": rng.integers(-5, 50, n),
                "big": rng.integers(2**62, 2**63 - 1, n),
                "s": pd.array(rng.choice(["ab", "cde", None, ""], n), dtype="str"),
                "a": pd.array(rng.integers(0, 9, n), dtype="int64[pyarrow]"),
            }
        )
        df.loc[df["k"] == 2, "a"] = None
        out = tmp_path / "x.parquet"
        pq.write_table(
            pa.Table.from_pandas(df, preserve_index=False), out, row_group_size=3000
        )
        return str(out)

    @pytest.mark.parametrize("budget", [None, "16KB"])
    def test_same_as_in_memory(self, path, budget):
        def query(lf):
            return (
                lf.filter(col("s") != "")
                .with_columns((col("i") * 2).alias("i2"))
                .group_by("k")
                .agg(
                    col("i2").mean().alias("m"),
                    col("big").mean().alias("b"),
                    col("s").str.len().mean().alias("l"),
                    col("a").mean().alias("am"),
                    col("i").max().alias("x"),
                )
            )

        expected = query(pd.read_parquet(path).lazy()).collect()
        got = query(scan(path)).collect(memory_budget=budget)
        tm.assert_frame_equal(got, expected, check_exact=False, rtol=1e-12)
        assert got["am"].dtype == "double[pyarrow]"
        assert got["am"].isna().sum() == 1


class TestRegexRowsInPython:
    # rows a pattern needs Python's ``re`` for (here: a trailing newline)
    # are answered in the chunks that hold them; the other chunks are kept
    # as they are (regex_compat.answer_in_python)
    @pytest.mark.parametrize("chunked", [False, True])
    def test_replace(self, chunked):
        import re

        from pandas.lazy.backends.arrow.core import arrow_str_replace

        pattern = r"^https?://(?:www\.)?([^/]+)/.*$"
        values = [
            "http://a.ru/x",
            "https://www.b.com/y\n",
            None,
            "ftp://c/z",
            "http://d.org/\n",
            "",
            "http://e.net/q",
        ] * 5
        arr = pa.array(values, type=pa.large_string())
        if chunked:
            arr = pa.chunked_array([arr.slice(i, 4) for i in range(0, len(values), 4)])
        got = arrow_str_replace(arr, pattern, r"\1", python_regex=True)
        compiled = re.compile(pattern)
        expected = [None if v is None else compiled.sub(r"\1", v) for v in values]
        assert got.to_pylist() == expected
