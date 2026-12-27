"""SQL on the lazy engine gives the rows that DuckDB gives: written queries over
two small tables, and random ones over tables with NULLs in every storage.

``LAZY_SQL_SEEDS`` sets the number of random queries (default 100); a failure
shows its query.
"""

import datetime
import os
import random

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.tests.lazy.sql_cases import (
    QUERIES,
    STORAGES,
    duckdb_rows,
    in_any_order,
    lazy_rows,
    random_query,
    random_table,
    sets_the_order,
    stored,
    written_tables,
)

pytest.importorskip("pyarrow")
pytest.importorskip("sqlglot", minversion="30.41.0")
duckdb = pytest.importorskip("duckdb")

from pandas.lazy import (
    col,
    sql,
)
from pandas.lazy.optimize import join_reorder

# (a join of two storages converts the key of one)
pytestmark = pytest.mark.allow_conversion


def _with_objects(table):
    """Text and booleans as pandas before version 3 kept them."""
    texts = table.select_dtypes(["string", "boolean"])
    return table.assign(**{name: texts[name].astype(object) for name in texts})


@pytest.mark.parametrize("backend", ["as written", "pyarrow", "objects"])
@pytest.mark.parametrize("query", QUERIES)
def test_written_query(query, backend):
    tables = written_tables()
    if backend == "objects":
        tables = {name: _with_objects(table) for name, table in tables.items()}
    if backend == "pyarrow":
        tables = {
            name: table.convert_dtypes(dtype_backend="pyarrow")
            for name, table in tables.items()
        }
    result, expected = lazy_rows(query, tables), duckdb_rows(query, tables)
    if not sets_the_order(query):
        result, expected = in_any_order(result), in_any_order(expected)
    assert result == expected


@pytest.mark.parametrize("seed", range(int(os.environ.get("LAZY_SQL_SEEDS", "100"))))
def test_random_query(seed, tmp_path, monkeypatch):
    if seed % 2:
        # the order of the joins is chosen only for large tables
        monkeypatch.setattr(join_reorder, "_MIN_REORDER_ROWS", 0)
    r = random.Random(seed)
    # one table in five queries is stored unlike the others
    storage = STORAGES[seed % 4] if seed % 5 else None
    known, lazy = {}, {}
    for name in "tuv":
        data = random_table(r, r.choice([0, 0.2, 0.4]))
        known[name], lazy[name] = stored(
            data, storage or r.choice(STORAGES), tmp_path / f"{name}.parquet"
        )
    query = random_query(r)
    try:
        expected = duckdb_rows(query, known)
    except duckdb.Error as err:
        pytest.skip(f"DuckDB: {err}")
    result = lazy_rows(query, lazy)
    assert in_any_order(result) == in_any_order(expected), query


@pytest.mark.parametrize("step", ["", "sort", "filter", "join"])
@pytest.mark.parametrize(
    "query",
    [
        "SELECT i FROM t WHERE x = '2019-03-05'",
        "SELECT i FROM t WHERE x <> '2019-03-05'",
        "SELECT i FROM t WHERE x IN ('2019-03-05', '2019-03-09')",
        "SELECT i FROM t WHERE x >= '2019-03-06'",
        "SELECT i FROM t WHERE x BETWEEN '2019-03-01' AND '2019-03-08'",
        "SELECT CASE WHEN x = '2019-03-05' THEN '2000-01-01' ELSE x END FROM t",
        "SELECT coalesce(x, '2019-01-01'), nullif(x, '2019-03-05') FROM t",
        "SELECT max(x), count(DISTINCT x) FROM t",
    ],
)
@pytest.mark.parametrize(
    "values",
    [
        ["2019-03-09", "2019-03-05", None],
        ["2019-03-05", 5, None],
        [1.5, None, "2019-03-05"],
        [None, datetime.date(2019, 3, 5), datetime.date(2019, 3, 9)],
        [None, None, None],
    ],
    ids=["text", "text and a number", "a number and text", "dates", "nothing"],
)
def test_objects_beside_text_that_looks_like_a_date(values, query, step):
    t = pd.DataFrame({"x": pd.Series(values, dtype=object), "i": range(3)})
    given = t.lazy()
    if step == "sort":
        given = given.sort("i")
    elif step == "filter":
        given = given.filter(col("i") >= 0)
    elif step == "join":
        given = given.join(t[["i"]].assign(j=1).lazy(), on="i")

    def rows(cells):
        return in_any_order([tuple(map(_as_text, row)) for row in cells])

    got = sql(query, t=given).collect()
    assert rows(got.itertuples(index=False)) == rows(duckdb.sql(query).fetchall())


def _as_text(cell):
    return None if pd.isna(cell) else str(cell)


@pytest.mark.parametrize("pattern", ["2019%", "%-05", "%9-03%"])
def test_like_of_objects(pattern):
    values = ["2019-03-09", "2020-03-05", None]
    t = pd.DataFrame({"x": pd.Series(values, dtype=object), "i": range(3)})
    for query in (
        f"SELECT i FROM t WHERE x LIKE '{pattern}'",
        f"SELECT i FROM t WHERE NOT x LIKE '{pattern}'",
    ):
        got = sql(query, t=t).collect()["i"].tolist()
        assert got == [i for (i,) in duckdb.sql(query).fetchall()]


_FREE_JOINS = "t JOIN u ON t.a = u.a JOIN v ON u.b = v.b JOIN w ON t.c = w.c"


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize(
    "query",
    [
        "SELECT t.i, u.i, v.i, x.i FROM {} LEFT JOIN x ON x.a = t.a AND x.i > v.i",
        "SELECT t.i, u.i, v.i, x.i FROM {} FULL JOIN x ON x.a = t.a AND x.i > v.i",
        "SELECT t.i, u.i, v.i, x.i FROM {} ASOF JOIN x ON x.a = t.a AND v.i >= x.i",
        "SELECT t.i, u.i, v.i FROM {} WHERE EXISTS "
        "(SELECT 1 FROM x WHERE x.a = t.a AND x.i > v.i AND x.b > u.b)",
        "SELECT t.i, u.i, v.i, sum(v.i) OVER (PARTITION BY t.a ORDER BY u.i "
        "RANGE BETWEEN 5 PRECEDING AND 3 FOLLOWING) FROM {}",
    ],
)
def test_rows_numbered_above_reordered_joins(seed, query, monkeypatch):
    # (the numbers are made once, and read by both sides of a join)
    monkeypatch.setattr(join_reorder, "_MIN_REORDER_ROWS", 0)
    rng = np.random.default_rng(seed)
    tables = {}
    for name in "tuvwx":
        rows = 30 if name == "x" else rng.choice([1, 3, 60, 90])
        columns = {c: rng.integers(0, rng.choice([3, 8, 20]), rows) for c in "abc"}
        tables[name] = pd.DataFrame({"i": np.arange(rows), **columns})
    connection = duckdb.connect()
    for name, table in tables.items():
        connection.register(name, table)
    query = query.format(_FREE_JOINS)
    result = sql(query, **tables).collect().astype("Int64")
    expected = connection.execute(query).df().astype("Int64")
    result.columns = expected.columns = range(expected.shape[1])
    by = list(expected.columns)
    tm.assert_frame_equal(
        result.sort_values(by, ignore_index=True),
        expected.sort_values(by, ignore_index=True),
    )
