"""Texts of Parquet files of version 2, whose row groups may have a dictionary or a
delta encoding (as DuckDB writes them). Arrow raises where codes are asked for and a
page has the latter."""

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


def _joined(first, second):
    """The bytes of one file with the row group of each of the two."""
    from pandas.lazy import parquet_sink as sink

    end, footer = sink._footer(first)
    end_2, other = sink._footer(second)
    kind, n = footer[sink._NUM_ROWS]
    footer[sink._NUM_ROWS] = kind, n + other[sink._NUM_ROWS][1]
    (group,) = other[sink._ROW_GROUPS][1][1]
    sink._moved(group[sink._COLUMNS][1][1], end - len(sink._MAGIC))
    group.pop(sink._GROUP_OFFSET, None)
    group.pop(sink._ORDINAL, None)
    footer[sink._ROW_GROUPS][1][1].append(group)
    tail = sink.thrift_bytes(footer)
    start = first.to_pybytes()[:end] + second.to_pybytes()[len(sink._MAGIC) : end_2]
    return start + tail + len(tail).to_bytes(4, "little") + sink._MAGIC


@pytest.fixture(scope="module", params=["DELTA_LENGTH_BYTE_ARRAY", "DELTA_BYTE_ARRAY"])
def path(request, tmp_path_factory):
    rng = np.random.default_rng(0)
    n = 6000
    texts = np.array(["", "ship", "air", "rail", "a longer text"], dtype=object)
    table = pa.table({"s": texts[rng.integers(0, 5, n)], "x": rng.integers(0, 90, n)})
    files = []
    for part, options in (
        (table.slice(0, n // 2), {}),
        (
            table.slice(n // 2),
            {"use_dictionary": False, "column_encoding": {"s": request.param}},
        ),
    ):
        out = pa.BufferOutputStream()
        pq.write_table(part, out, version="2.6", data_page_version="2.0", **options)
        files.append(out.getvalue())
    path = tmp_path_factory.mktemp("v2") / "t.parquet"
    path.write_bytes(_joined(*files))
    assert pq.read_table(path).equals(table)
    with pytest.raises(OSError, match="Not yet implemented"):
        pq.read_table(path, read_dictionary=["s"])
    return str(path)


@pytest.mark.parametrize("backend", [None, "pyarrow"])
@pytest.mark.parametrize(
    "query",
    [
        lambda t: t.group_by("s").agg(col("x").sum().alias("x")),
        lambda t: t.group_by("s", "x").agg(col("x").count().alias("n")).head(9),
        lambda t: t.group_by("x").agg(col("s").n_unique().alias("n")),
        lambda t: t.filter(col("s") == "air"),
        lambda t: t.filter(col("s").str.contains("ai", regex=False)).select("x"),
        lambda t: t.filter(col("x") < 5).select("s"),
        lambda t: t.select("s").distinct(),
        lambda t: t.sort("s", "x").head(20),
        lambda t: t.agg(col("s").n_unique().alias("n"), col("s").max().alias("m")),
    ],
)
def test_dictionary_beside_delta(path, query, backend):
    options = {} if backend is None else {"dtype_backend": backend}
    frame = pd.read_parquet(path, **options)
    result = query(scan(path, **options)).collect()
    tm.assert_frame_equal(result, query(frame.lazy()).collect(), check_dtype=False)
