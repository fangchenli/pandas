"""Row groups of a filtered Parquet scan read with the filter's columns
first (physical/scan/parquet_filter.py), and the categoricals and masked floats
that such a scan reads."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    scan,
)
from pandas.lazy.backends.convert import concat_parts
from pandas.lazy.backends.numpy import slices
from pandas.lazy.physical import fused
from pandas.lazy.physical.scan import (
    parquet as scans,
    parquet_filter,
)

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

N = 4_000
DAY = pd.Timestamp("1970-01-01")


def _with_missing(values, every):
    return [None if i % every == 0 else v for i, v in enumerate(values)]


@pytest.fixture(scope="module")
def path(tmp_path_factory):
    rng = np.random.default_rng(3)
    modes = np.array(["AIR", "MAIL", "SHIP", "REG AIR", "", "é"])
    days = rng.integers(0, 60, N) * 86400 * 10**6
    x = rng.integers(-40, 40, N) / 4
    x[::17] = np.nan
    table = pa.table(
        {
            "mode": pa.array(_with_missing(rng.choice(modes, N).tolist(), 11)),
            # each row group has a value of its own in its dictionary
            "part": pa.array([f"p{i // 500}" for i in range(N)], pa.large_string()),
            "none": pa.array([None] * N, pa.string()),
            "wide": pa.array([f"http://x/{i}" for i in range(N)]),
            "cat": pa.array(rng.choice(modes, N).tolist()).dictionary_encode(),
            "i": rng.integers(-20, 20, N),
            # missing values in the last row groups only
            "late": pa.array(
                [None if i > 3_000 and i % 3 == 0 else i % 9 for i in range(N)]
            ),
            "t2": np.arange(N),
            "x": x,
            "y": pa.array(_with_missing(x.tolist(), 5), pa.float64()),
            "t": pa.array(days.tolist(), pa.timestamp("us")),
            "u": pa.array((days + 86400 * 10**6).tolist(), pa.timestamp("us")),
        }
    )
    out = tmp_path_factory.mktemp("filter") / "x.parquet"
    pq.write_table(table, out, row_group_size=500)
    return str(out)


FILTERS = {
    "text_equal": col("mode") == "AIR",
    "text_not_equal": col("mode") != "AIR",
    "text_isin": col("mode").isin(["MAIL", "é"]),
    "text_missing": col("mode").is_null(),
    "text_contains": col("mode").str.contains("AI", regex=False),
    "text_length": col("mode").str.len() > 3,
    "text_not": ~(col("mode") == "AIR"),
    "two_texts": (col("mode") == "AIR") & (col("part") != "p2"),
    "one_group": col("part") == "p3",
    "texts_compared": col("mode") > col("part"),
    "pairs_of_texts": ((col("mode") == "AIR") & (col("part") == "p2"))
    | ((col("mode") == "é") & (col("part") != "p5")),
    "pairs_missing": (col("mode").is_null()) | (col("part") == "p1"),
    "pairs_and_more": ((col("mode") == "AIR") | (col("part") == "p2"))
    & (col("part") != "p3")
    & (col("i") > 0),
    "few_dropped": ~col("wide").isin([f"http://x/{i}" for i in (0, 7, 8, 3_999)]),
    "one_run": (col("t2") >= 700) & (col("t2") < 2_900),
    "all_missing": col("none") == "a",
    "all_missing_kept": col("none").is_null(),
    "text_or_number": (col("mode") == "AIR") | (col("i") > 15),
    "text_and_numbers": (col("mode") == "AIR") & (col("i") >= -5) & (col("i") < 9),
    "wide_text": col("wide").str.contains("99", regex=False),
    "dates": (col("t") >= DAY + pd.Timedelta(days=9))
    & (col("t") < DAY + pd.Timedelta(days=20))
    & (col("t") < col("u")),
    "late_missing": col("late") > 4,
    "late_not": ~(col("late") > 4),
    "nan": col("x") != 2.5,
    "nan_and_missing": ~(col("y") > 0),
    "cat_equal": col("cat") == "MAIL",
    "cat_starts": col("cat").str.startswith("A"),
    "none_kept": col("i") > 1_000,
    "all_kept": col("i") < 1_000,
}


@pytest.fixture(params=[1, 1 << 19], ids=["a_group_a_task", "one_task"])
def task_rows(request, monkeypatch):
    monkeypatch.setattr(scans, "_TASK_ROWS", request.param)
    monkeypatch.setattr(parquet_filter, "_ROWS_PER_GAP", 100)
    # the kernels of large inputs on these small ones
    monkeypatch.setattr(fused, "_CONJUNCT_MIN_ROWS", 1)
    monkeypatch.setattr(slices, "_KERNEL_NONZERO_MIN_ROWS", 1)


@pytest.mark.parametrize("backend", [None, "numpy_nullable", "pyarrow"])
@pytest.mark.parametrize("name", list(FILTERS))
def test_same_as_in_memory(path, task_rows, name, backend):
    kwargs = {} if backend is None else {"dtype_backend": backend}
    frame = pd.read_parquet(path, **kwargs)
    source = scan(path, **kwargs)
    for query in (
        lambda lf: lf.filter(FILTERS[name]),
        lambda lf: lf.filter(FILTERS[name]).select("wide", "mode", "x"),
        lambda lf: lf.filter(FILTERS[name]).reset_index(),
        lambda lf: lf.filter(FILTERS[name]).select("i", "y").head(9),
    ):
        try:
            expected = query(frame.lazy()).collect()
        except (TypeError, AttributeError) as err:
            # (``.str`` of an Arrow dictionary column, as eager)
            with pytest.raises(type(err)):
                query(source).collect()
            continue
        tm.assert_frame_equal(query(source).collect(), expected)


def test_values_tested_once(path, monkeypatch):
    monkeypatch.setattr(scans, "_TASK_ROWS", 1)
    monkeypatch.setattr("pandas.lazy.threads._configured", 1)
    tested = []
    test_table = scans.PhysicalParquetScan._test_table

    def spy(self, table, predicate, among):
        tested.extend(table.column("mode").to_pylist())
        return test_table(self, table, predicate, among)

    monkeypatch.setattr(scans.PhysicalParquetScan, "_test_table", spy)
    got = scan(path).filter(col("mode") == "AIR").select("i").collect()
    assert len(got) == (pd.read_parquet(path)["mode"] == "AIR").sum()
    # six values and a missing one, for eight row groups
    assert len(tested) == len(set(tested)) == 7


@pytest.mark.parametrize("most", [1, 1 << 12])
def test_pairs_tested_once(path, monkeypatch, most):
    monkeypatch.setattr(parquet_filter, "_MOST_COMBINATIONS", most)
    tested = []
    test_table = scans.PhysicalParquetScan._test_table

    def spy(self, table, predicate, among):
        tested.append(table.num_rows)
        return test_table(self, table, predicate, among)

    monkeypatch.setattr(scans.PhysicalParquetScan, "_test_table", spy)
    kept = (col("mode") == "AIR") | (col("part") == "p2")
    result = scan(path).filter(kept).collect()
    expected = pd.read_parquet(path).lazy().filter(kept).collect()
    tm.assert_frame_equal(result, expected)
    if most == 1:
        assert sum(tested) == N
    else:
        # (seven modes, a missing one too, with each part and a missing one; some twice
        # where two threads meet them at once)
        assert 7 * 9 <= sum(tested) <= 7 * 2 * 8


@pytest.mark.parametrize("missing", [[], [0], [499], [3, 4, 9], [*range(100, 400)]])
def test_rows_taken(monkeypatch, missing):
    monkeypatch.setattr(parquet_filter, "_ROWS_PER_GAP", 100)
    table = pa.table({"i": range(500), "t": [f"t{i}" for i in range(500)]})
    rows = pa.array([i for i in range(500) if i not in missing])
    assert parquet_filter._taken(table, rows).equals(table.take(rows))


def test_least_values(tmp_path):
    # (told without reading: a sample of a column of many texts takes long)
    n = 5_000
    few = [f"some text {i % 7}" for i in range(n)]
    many = [f"some other text {i:>60}" for i in range(n)]
    frame = pd.DataFrame({"few": few, "many": many, "i": range(n), "j": 1})
    frame.to_parquet(tmp_path / "x.parquet", compression=None)
    node = scans.PhysicalParquetScan(
        str(tmp_path / "x.parquet"), scan(tmp_path / "x.parquet")._schema
    )
    for name in frame:
        share = node.least_values([name])
        assert (share > 0.01) == (name in ("many", "i"))
        assert share <= 1.5
    assert node.least_values(["other"]) == 0


@pytest.mark.filterwarnings("ignore:The .future.infer_string.")
def test_types_kept_with_the_options(path):
    before = scan(path)._schema
    with pd.option_context("future.infer_string", False):
        assert scan(path)._schema != before
    assert scan(path)._schema == before


def test_other_columns_not_read_where_nothing_is_kept(path, monkeypatch):
    monkeypatch.setattr(scans, "_TASK_ROWS", 1)
    read = []
    read_row_groups = pq.ParquetFile.read_row_groups

    def spy(self, groups, columns=None, **kwargs):
        read.append((tuple(groups), tuple(columns)))
        return read_row_groups(self, groups, columns=columns, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "read_row_groups", spy)
    # (Arrow's statistics cannot rule a row group out for a length)
    keep = (col("wide").str.len() < 11) & (col("i") > -100)
    got = scan(path).filter(keep).select("t").collect()
    assert len(got) == 10
    assert [r for r in read if r[1] == ("t",)] == [((0,), ("t",))]


def test_coded_columns(path):
    file = pq.ParquetFile(path)
    names = file.schema_arrow.names
    got = list(parquet_filter.coded_columns(file.metadata, file.schema_arrow, names))
    # not the wide text, nor the categorical, which is read as it is
    assert set(got) == {"mode", "part", "none"}


@pytest.mark.parametrize("backend", ["numpy_nullable", "pyarrow"])
def test_dtypes_pandas_wrote(path, tmp_path, task_rows, backend):
    # named in the file's pandas metadata, read without ``dtype_backend``
    out = str(tmp_path / "x.parquet")
    pd.read_parquet(path, dtype_backend=backend).drop(columns="cat").to_parquet(
        out, row_group_size=900
    )
    frame = pd.read_parquet(out)
    assert not isinstance(frame["i"].dtype, np.dtype)
    for name, keep in FILTERS.items():
        if name.startswith("cat") or name in ("texts_compared", "all_missing"):
            continue
        got = scan(out).filter(keep).collect()
        expected = frame.lazy().filter(keep).collect()
        tm.assert_frame_equal(got, expected, obj=name)


@pytest.mark.parametrize("budget", [None, "16KB"])
@pytest.mark.parametrize(
    "query",
    [
        lambda lf: lf,
        lambda lf: lf.filter(col("i") > 2),
        lambda lf: lf.filter(col("i") > 1_000),
        lambda lf: lf.filter(col("part") == "p1"),
        lambda lf: lf.select("cat").head(3),
    ],
)
def test_categorical(path, query, budget):
    # the plan took the categories of the file's schema (none) for the
    # column's, and every value came back missing
    got = query(scan(path)).collect(memory_budget=budget)
    expected = query(pd.read_parquet(path).lazy()).collect()
    if len(got) == 3:
        # (a limit stops reading before the other row groups' categories)
        got["cat"], expected["cat"] = (f["cat"].astype(str) for f in (got, expected))
    tm.assert_frame_equal(got, expected)


def test_nan_in_masked_float_is_missing(tmp_path):
    out = str(tmp_path / "x.parquet")
    pq.write_table(pa.table({"x": [1.0, np.nan, None, 5.0]}), out)
    source = scan(out, dtype_backend="numpy_nullable")
    frame = pd.read_parquet(out, dtype_backend="numpy_nullable")
    got = source.select((col("x") != 5).alias("y")).collect()
    expected = frame.lazy().select((col("x") != 5).alias("y")).collect()
    tm.assert_frame_equal(got, expected)
    for keep in (col("x") != 5, ~(col("x") > 2), col("x").is_null()):
        for query in (
            lambda lf, keep=keep: lf.filter(keep),
            # (a small limit is read through Arrow's own filter)
            lambda lf, keep=keep: lf.filter(keep).head(2),
        ):
            tm.assert_frame_equal(
                query(source).collect(), query(frame.lazy()).collect()
            )


def test_codes_mask():
    from pandas._libs.lazy_fused_agg import codes_mask

    codes = np.array([0, 2, 1, 2], dtype=np.int32)
    table = np.array([1, 0, 1], dtype=np.uint8)
    out = np.empty(4, dtype=np.uint8)
    codes_mask(codes, table, out, False)
    assert out.tolist() == [1, 1, 0, 1]
    out[0] = 0
    codes_mask(codes, table, out, True)
    assert out.tolist() == [0, 1, 0, 1]
    for bad in (3, -1):
        with pytest.raises(IndexError, match="outside"):
            codes_mask(np.array([bad], dtype=np.int32), table, out[:1], False)
    with pytest.raises(ValueError, match="one code"):
        codes_mask(codes, table, out[:2], False)


def test_large_parts_joined(monkeypatch):
    monkeypatch.setattr("pandas.lazy.backends.convert._PARALLEL_JOIN_MIN_BYTES", 1)
    parts = [np.arange(5), np.arange(0), np.arange(3) * 2]
    tm.assert_numpy_array_equal(concat_parts(parts), np.concatenate(parts))
    mixed = [np.arange(5), np.arange(3) / 2]
    tm.assert_numpy_array_equal(concat_parts(mixed), np.concatenate(mixed))


@pytest.mark.parametrize("backend", [None, "pyarrow", "numpy_nullable"])
@pytest.mark.parametrize("small", [False, True])
def test_columns_that_only_the_filter_reads(tmp_path, monkeypatch, backend, small):
    # they are read, but not cut to the rows it keeps
    rng = np.random.default_rng(1)
    n = 3_000
    frame = pd.DataFrame(
        {
            "key": np.arange(n),
            "kind": rng.choice(["a", "b", "c"], n),
            "size": rng.integers(0, 9, n) + 0.5,
            "text": [f"t{i % 700}" for i in range(n)],
        }
    )
    frame.loc[::50, ["kind", "size"]] = None
    path = tmp_path / "f.parquet"
    frame.to_parquet(path, row_group_size=n if small else 400)
    seen = set()
    convert = scans.PhysicalParquetScan._engine_arrays

    def noted(self, table, numbers):
        seen.update(table.column_names)
        return convert(self, table, numbers)

    monkeypatch.setattr(scans.PhysicalParquetScan, "_engine_arrays", noted)

    def query(table):
        kept = table.filter((col("kind") == "b") & (col("size") > 3) & (col("key") > 9))
        return kept.select((col("key") * 2).alias("twice"), col("text"))

    if backend is None:
        result = query(scan(path)).collect()
        eager = pd.read_parquet(path)
    else:
        result = query(scan(path, dtype_backend=backend)).collect()
        eager = pd.read_parquet(path, dtype_backend=backend)
    tm.assert_frame_equal(result, query(eager.lazy()).collect())
    assert not seen & {"kind", "size"}
    everything = scan(path, dtype_backend=backend).filter(col("kind") == "b").collect()
    expected = eager[(eager["kind"] == "b").fillna(False).astype(bool)]
    tm.assert_frame_equal(everything, expected.reset_index(drop=True))
