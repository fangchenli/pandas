"""Parquet files put together from columns that were encoded side by side
(pandas/lazy/parquet_sink.py), read back and compared with pyarrow's own."""

import decimal
import io
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    scan,
)

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("pyarrow.dataset")

from pandas.lazy import parquet_sink
from pandas.lazy.parquet_sink import (
    ParquetSink,
    _footer,
    _repeats,
    thrift_bytes,
    thrift_struct,
)


def _table(n=5_000, seed=0):
    rng = np.random.default_rng(seed)
    v = rng.integers(0, 50, n)
    missing = rng.random(n) < 0.1
    days = pa.array(v, mask=missing).cast(pa.int32())
    text = pa.array([f"text {x}" for x in v], mask=missing)
    return pa.table(
        {
            "int": rng.integers(-(2**62), 2**62, n),
            "null int": pa.array(v, mask=missing),
            "small": pa.array(v, pa.int8()),
            "unsigned": pa.array(v, pa.uint64()),
            "float": pa.array(rng.normal(size=n), pa.float32()),
            "double": np.where(missing, np.nan, v / 7),
            "bool": pa.array(v > 9, mask=missing),
            "text": text,
            "long text": text.cast(pa.large_string()),
            "binary": text.cast(pa.binary()),
            "date": days.cast(pa.date32()),
            "time": pa.array(v, pa.timestamp("ns", "UTC")),
            "span": pa.array(v, pa.duration("us")),
            "decimal": pa.array([decimal.Decimal(int(x)) / 4 for x in v]),
            "category": text.dictionary_encode(),
            "list": pa.array([[int(x)] * (x % 4) if x % 5 else None for x in v]),
            "struct": pa.array([{"a": int(x), "b": {"c": str(x)}} for x in v]),
            "nothing": pa.nulls(n),
        }
    )


def _check(got, expected):
    assert got.column_names == expected.column_names
    for name in expected.column_names:
        a, b = got.column(name), expected.column(name)
        if pa.types.is_floating(b.type):
            assert a.type == b.type
            tm.assert_numpy_array_equal(a.to_numpy(), b.to_numpy())
        else:
            assert a.equals(b), name


def _written(table, steps=(1_700,), **kwargs):
    out = io.BytesIO()
    with ParquetSink(out, **kwargs) as sink:
        start = i = 0
        while start < len(table) or not i:
            step = steps[i % len(steps)]
            sink.write(table.slice(start, step))
            start, i = start + step, i + 1
    return out.getvalue()


class TestFooter:
    def test_unchanged_through_a_struct(self):
        out = io.BytesIO()
        pq.write_table(_table(), out, row_group_size=200, write_page_index=True)
        file = pa.py_buffer(out.getvalue())
        start, fields = _footer(file)
        data = file[start : file.size - 8].to_pybytes()
        assert thrift_bytes(fields) == data

    def test_far_and_backward_fields(self):
        fields = {1: (6, -(2**63)), 40: (8, b"x" * 300), 41: (1, False), 300: (3, 7)}
        # (the type of a boolean is its value)
        fields[41] = (2, False)
        assert thrift_struct(thrift_bytes(fields)) == fields

    def test_unknown_type(self):
        with pytest.raises(ValueError, match="type 13"):
            thrift_struct(b"\x1d\x00")


class TestFile:
    @pytest.mark.parametrize("compression", ["snappy", "zstd", None])
    @pytest.mark.parametrize("row_group_size", [1, 700, 5_000])
    def test_same_as_pyarrow(self, compression, row_group_size):
        table = _table(40 if row_group_size == 1 else 5_000)
        data = _written(table, compression=compression, row_group_size=row_group_size)
        got = pq.ParquetFile(io.BytesIO(data))
        _check(got.read(), table)
        out = io.BytesIO()
        pq.write_table(
            table, out, compression=compression, row_group_size=row_group_size
        )
        expected = pq.ParquetFile(out).metadata
        assert got.schema_arrow.equals(pq.read_schema(out), check_metadata=True)
        meta = got.metadata
        assert meta.num_rows == len(table)
        assert meta.created_by == expected.created_by
        assert meta.schema.equals(expected.schema)
        for i in range(meta.num_row_groups):
            group = meta.row_group(i)
            assert 0 < group.num_rows <= row_group_size
            for j in range(meta.num_columns):
                a, b = group.column(j), expected.row_group(0).column(j)
                assert a.path_in_schema == b.path_in_schema
                assert a.compression == b.compression
                assert a.is_stats_set == b.is_stats_set
        if meta.num_row_groups == expected.num_row_groups:
            for i in range(meta.num_row_groups):
                for j in range(meta.num_columns):
                    a = meta.row_group(i).column(j)
                    b = expected.row_group(i).column(j)
                    assert a.statistics == b.statistics
                    assert a.num_values == b.num_values

    def test_offsets(self):
        # each column chunk lies where the footer says, none over another
        data = _written(_table(), row_group_size=900)
        meta = pq.ParquetFile(io.BytesIO(data)).metadata
        at = 4
        for i in range(meta.num_row_groups):
            for j in range(meta.num_columns):
                chunk = meta.row_group(i).column(j)
                first = chunk.data_page_offset
                if chunk.has_dictionary_page:
                    first = min(first, chunk.dictionary_page_offset)
                # (Arrow 16 writes something after each)
                assert at <= first < at + 200
                at = first + chunk.total_compressed_size
        assert at < len(data)

    def test_rows_found_by_statistics(self, tmp_path):
        path = tmp_path / "x.parquet"
        with ParquetSink(path, row_group_size=1_000) as sink:
            sink.write(pa.table({"a": np.arange(10_000), "b": np.arange(10_000) % 7}))
        got = pq.read_table(path, filters=[("a", ">=", 8_990)], columns=["b"])
        assert got.column("b").to_pylist() == [x % 7 for x in range(8_990, 10_000)]
        frame = scan(str(path)).filter(col("a") < 3).collect()
        assert frame["b"].tolist() == [0, 1, 2]

    def test_small_batches_share_a_row_group(self):
        table = _table()
        data = _written(table, steps=(3, 40, 0, 1))
        got = pq.ParquetFile(io.BytesIO(data))
        assert got.metadata.num_row_groups == 1
        _check(got.read(), table)

    def test_row_groups_are_filled(self):
        table = pa.table({"a": np.arange(10_000)})
        data = _written(table, steps=(700,), row_group_size=1_000)
        got = pq.ParquetFile(io.BytesIO(data))
        _check(got.read(), table)
        assert got.metadata.num_row_groups <= 15

    @pytest.mark.parametrize("limit", [1, 50_000, None])
    def test_limit(self, limit, monkeypatch):
        monkeypatch.setattr(parquet_sink, "_MIN_GROUP_ROWS", 100)
        table = _table()
        got = pq.read_table(io.BytesIO(_written(table, (150, 9), limit=limit)))
        _check(got, table)

    def test_no_rows(self):
        table = _table(100).slice(0, 0)
        got = pq.read_table(io.BytesIO(_written(table)))
        _check(got, table)

    def test_nothing_written(self, tmp_path):
        with ParquetSink(tmp_path / "x.parquet"):
            pass
        assert not list(tmp_path.iterdir())

    def test_batch_of_another_type_is_cast(self):
        out = io.BytesIO()
        with ParquetSink(out) as sink:
            sink.write(pa.table({"a": pa.array([1, 2], pa.int64())}))
            sink.write(pa.table({"a": pa.array([3], pa.int8())}))
        assert pq.read_table(out).column("a").to_pylist() == [1, 2, 3]

    def test_uri(self, tmp_path):
        table = _table(50)
        path = tmp_path / "x.parquet"
        with ParquetSink(path.as_uri()) as sink:
            sink.write(table)
        _check(pq.read_table(path), table)

    def test_file_object_stays_open(self):
        out = io.BytesIO()
        with ParquetSink(out) as sink:
            sink.write(_table(10))
        assert not out.closed


class TestDictionary:
    @pytest.mark.parametrize(
        "values, expected",
        [
            (lambda rng, n: rng.permutation(n), False),
            (lambda rng, n: np.arange(n), False),
            (lambda rng, n: rng.normal(size=n), False),
            (lambda rng, n: rng.integers(0, 1_000, n), True),
            (lambda rng, n: rng.integers(0, 90_000, n), True),
            (lambda rng, n: rng.integers(0, 400_000, n), False),
            (lambda rng, n: np.arange(n) // 500, True),
            (lambda rng, n: np.arange(n).astype(str), False),
            (lambda rng, n: (np.arange(n) % 77).astype(str), True),
            (lambda rng, n: pd.array(np.arange(n) % 5 > 2), True),
        ],
    )
    def test_made_where_values_repeat(self, values, expected):
        rng = np.random.default_rng(3)
        column = pa.chunked_array([pa.array(values(rng, 500_000))])
        assert _repeats(column) is expected
        # (pyarrow's own file, which tries one everywhere, is no smaller)
        name = pa.table({"a": column})
        out = io.BytesIO()
        pq.write_table(name, out)
        assert len(_written(name, (500_000,))) <= 1.02 * len(out.getvalue())

    def test_mostly_missing(self):
        n = 100_000
        column = pa.array(np.arange(n), mask=np.arange(n) % 1_000 != 5)
        table = pa.table({"a": column, "b": pa.nulls(n, pa.int64())})
        _check(pq.read_table(io.BytesIO(_written(table, (n,)))), table)


class TestErrors:
    def test_of_the_query(self, tmp_path):
        path = tmp_path / "x.parquet"
        with pytest.raises(RuntimeError, match="query"):
            with ParquetSink(path) as sink:
                sink.write(_table(100))
                raise RuntimeError("query")
        # what was written does not pass for the whole result
        with pytest.raises(pa.ArrowInvalid):
            pq.read_table(path)

    def test_of_the_encoding(self, tmp_path, monkeypatch):
        def fail(*args):
            raise RuntimeError("encoding")

        monkeypatch.setattr(parquet_sink, "_encoded", fail)
        with pytest.raises(RuntimeError, match="encoding"):
            with ParquetSink(tmp_path / "x.parquet", row_group_size=10) as sink:
                sink.write(_table(1_000))

    def test_of_the_file(self):
        class Full(io.BytesIO):
            def write(self, data):
                if self.tell() > 1_000:
                    raise OSError("no space left")
                return super().write(data)

        with pytest.raises(OSError, match="no space"):
            with ParquetSink(Full(), row_group_size=100, limit=10_000) as sink:
                for _ in range(50):
                    sink.write(_table(1_000))

    def test_unknown_compression(self, tmp_path):
        with pytest.raises(pa.ArrowException, match="nope"):
            pd.DataFrame({"a": [1]}).lazy().sink_parquet(
                tmp_path / "x.parquet", compression="nope"
            )
        assert not list(tmp_path.iterdir())

    def test_process_ends_after_a_failed_write(self, tmp_path):
        # The scan's reading thread was waited for as the interpreter shut
        # down, when it no longer ran: the process never ended
        path = tmp_path / "in.parquet"
        n = 400_000
        pd.DataFrame({"a": np.arange(n), "b": np.arange(n) % 9}).to_parquet(
            path, row_group_size=20_000
        )
        code = f"""
        from pandas.lazy import parquet_sink, scan
        from pandas.lazy.physical import batching
        batching.MIN_STREAM_ROWS = 1000

        def fail(*args):
            raise RuntimeError("encoding")

        parquet_sink._encoded = fail
        parquet_sink._MIN_GROUP_ROWS = 1000
        try:
            scan({str(path)!r}).sink_parquet(
                {str(tmp_path / "out.parquet")!r}, memory_budget="200KB"
            )
        except RuntimeError as error:
            kept = error
            print("raised")
        """
        done = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(code)],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
        assert "raised" in done.stdout


@pytest.mark.parametrize("budget", ["200KB", "100MB"])
def test_sink_of_a_filtered_scan(tmp_path, budget):
    # few rows of each batch are left, and they do not each get a row group
    n = 100_000
    frame = pd.DataFrame({"a": np.arange(n), "b": np.arange(n) % 1_000 / 4})
    frame.to_parquet(tmp_path / "in.parquet", row_group_size=2_000)
    out = tmp_path / "out.parquet"
    query = scan(str(tmp_path / "in.parquet")).filter(col("b") == 2.0)
    query.sink_parquet(out, memory_budget=budget)
    expected = frame[frame["b"] == 2.0].reset_index(drop=True)
    tm.assert_frame_equal(pd.read_parquet(out), expected)
    assert pq.ParquetFile(out).metadata.num_row_groups == 1
