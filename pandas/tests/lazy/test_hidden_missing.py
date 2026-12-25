"""Missing values that a file does not tell of before it is read: in a CSV file after
its first block, in a Parquet file without statistics. Its schema gives such a column
as int64 or bool, which have none, so no rewrite may rely on that."""

from dataclasses import replace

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

N = 150_000


@pytest.fixture(scope="module")
def table():
    rng = np.random.default_rng(0)
    late = np.arange(N) >= N - 40_000
    return pa.table(
        {
            "g": rng.integers(0, 7, N),
            "whole": pa.array(
                rng.integers(0, 50, N), mask=late & (rng.random(N) < 0.5)
            ),
            "yes": pa.array(rng.random(N) < 0.5, mask=late & (rng.random(N) < 0.5)),
            "row": np.arange(N),
        }
    )


@pytest.fixture(scope="module", params=["csv", "parquet"])
def source(request, table, tmp_path_factory):
    path = tmp_path_factory.mktemp("hidden") / f"t.{request.param}"
    if request.param == "csv":
        table.to_pandas(types_mapper=pd.ArrowDtype).to_csv(path, index=False)
        # (the first block does not reach the missing values)
        assert path.stat().st_size > 1.5 * (1 << 20)
    else:
        pq.write_table(table, path, write_statistics=False, row_group_size=20_000)
    return scan(path)


QUERIES = {
    "count": lambda t: t.group_by("g").agg(col("whole").count().alias("n")),
    "counts": lambda t: t.group_by("g").agg(
        col("yes").count().alias("n"), col("row").sum().alias("s")
    ),
    "counts of the key": lambda t: t.group_by("whole").agg(
        col("yes").count().alias("n")
    ),
    "difference": lambda t: t.with_columns((col("whole") - col("whole")).alias("d")),
    "equal to itself": lambda t: t.filter(col("whole") == col("whole")),
    "not less than itself": lambda t: t.filter(~(col("whole") < col("whole"))),
    "distinct": lambda t: t.distinct("whole", "yes"),
    "joined": lambda t: t.join(
        t.filter(col("row") < 50).select("whole").distinct(), on="whole", how="semi"
    ),
    "grouped above a join": lambda t: (
        t.join(
            t.filter(col("row") > N - 90).select("whole", col("row").alias("r")),
            on="whole",
        )
        .group_by("whole")
        .agg(col("r").count().alias("n"), col("row").count().alias("m"))
    ),
}


# (a join by a float holds its tables)
@pytest.mark.filterwarnings("ignore:lazy. a join will hold")
@pytest.mark.parametrize("budget", [None, 4_000_000])
@pytest.mark.parametrize("name", QUERIES)
def test_same_as_in_memory(source, table, name, budget):
    query = QUERIES[name]
    got = query(source).collect(**({} if budget is None else {"memory_budget": budget}))
    expected = query(table.to_pandas().lazy()).collect(
        optimize=False, use_physical_planner=False
    )
    by = list(got.columns)
    got, expected = (
        frame.astype(dict.fromkeys(by, "float64")).sort_values(by, ignore_index=True)
        for frame in (got, expected)
    )
    tm.assert_frame_equal(got, expected)


@pytest.mark.parametrize("budget", [None, 4_000_000])
def test_types_do_not_depend_on_the_batches(table, budget, tmp_path):
    pq.write_table(table, tmp_path / "t.parquet", write_statistics=False)
    some = scan(tmp_path / "t.parquet").filter(col("row") < 1_000)
    for query in (some, some.distinct("whole", "yes")):
        kw = {} if budget is None else {"memory_budget": budget}
        types = query.collect(**kw).dtypes
        assert types.to_dict() == table.slice(0, N).to_pandas().dtypes.to_dict()


def test_columns_that_cannot_be_missing(table, tmp_path):
    schema = pa.schema([pa.field("g", pa.int64()), pa.field("v", pa.int64(), False)])
    known = pa.table([table["g"], table["row"]], schema=schema)
    pq.write_table(known, tmp_path / "t.parquet", write_statistics=False)
    source = scan(tmp_path / "t.parquet")._plan
    assert source.may_hide_missing()
    assert not replace(source, columns=("v",)).may_hide_missing()


@pytest.mark.parametrize("operator", ["floor_divide", "modulo"])
@pytest.mark.parametrize("keys", [["k"], ["k", "t"], []])
def test_whole_numbers_divided_by_zero(operator, keys):
    # planned as integers, so their count was a count of rows
    frame = pd.DataFrame(
        {"k": [1, 1, 2, 2], "t": list("abaa"), "i": [0, 3, 0, 4], "d": [0, 0, 2, 2]}
    )
    divided = (
        col("i") // col("d") if operator == "floor_divide" else col("i") % col("d")
    )
    query = frame.lazy().with_columns(divided.alias("w"))
    counts = [col("w").count().alias("n"), col("d").sum().alias("s")]
    query = query.group_by(*keys).agg(*counts) if keys else query.agg(*counts)
    result = query.collect()
    expected = query.collect(optimize=False, use_physical_planner=False)
    tm.assert_frame_equal(result, expected)
    assert result["n"].sum() == (3 if operator == "floor_divide" else 2)


def test_a_number_divided_by_zero_is_not_equal_to_itself():
    frame = pd.DataFrame({"i": [0, 3, 0], "d": [0, 0, 2]})
    divided = col("i") // col("d")
    result = frame.lazy().select(
        (divided == divided).alias("same"), (divided * 0).alias("zero")
    )
    expected = pd.DataFrame({"same": [False, True, True], "zero": [np.nan, np.nan, 0]})
    tm.assert_frame_equal(result.collect(), expected)
