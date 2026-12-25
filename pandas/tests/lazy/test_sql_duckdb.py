"""SQL on the lazy engine gives the rows that DuckDB gives: written queries over
two small tables, and random ones over tables with NULLs in every storage.

``LAZY_SQL_SEEDS`` sets the number of random queries (default 100); a failure
shows its query.
"""

import os
import random

import pytest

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
join_order = pytest.importorskip("pandas.lazy.sql_frontend.join_order")

# (a join of two storages converts the key of one)
pytestmark = pytest.mark.allow_conversion


@pytest.mark.parametrize("backend", ["as written", "pyarrow"])
@pytest.mark.parametrize("query", QUERIES)
def test_written_query(query, backend):
    tables = written_tables()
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
        monkeypatch.setattr(join_order, "_MANY_ROWS", 0)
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
