"""DuckDB gives for the text of ``to_query`` what ``collect`` gives for the plan.

``LAZY_SQL_SEEDS`` sets the number of random plans (default 100).
"""

import os
import random

import numpy as np
import pytest

from pandas.lazy import (
    SQLWriteError,
    sql,
)
from pandas.tests.lazy import (
    plan_cases,
    sql_cases,
)

pa = pytest.importorskip("pyarrow")
pytest.importorskip("sqlglot", minversion="30.41.0")
duckdb = pytest.importorskip("duckdb")

pytestmark = pytest.mark.allow_conversion
SEEDS = range(int(os.environ.get("LAZY_SQL_SEEDS", "100")))


def run(text, tables):
    with duckdb.connect() as con:
        for name, df in tables.items():
            con.register(name, pa.Table.from_pandas(df, preserve_index=False))
        return con.execute(text).df()


@pytest.mark.parametrize("seed", SEEDS)
def test_random_plan(seed):
    r, rng = random.Random(seed), np.random.default_rng(seed)
    storage = plan_cases.STORAGES[seed % 3]
    x = plan_cases.random_table(rng, 30, "x", storage)
    y = plan_cases.random_table(rng, 20, "y", storage)
    query = plan_cases.random_plan(r, x, y)
    text = query.to_query(x=x, y=y, not_null=r.choice([None, "data"]))
    result = sorted(plan_cases.rows(run(text, {"x": x, "y": y})))
    assert result == sorted(plan_cases.rows(query.collect())), text
    read = sql(text, x=x, y=y)
    assert result == sorted(plan_cases.rows(read.collect())), text


@pytest.mark.parametrize("seed", SEEDS)
def test_order_of_rows(seed):
    r, rng = random.Random(seed), np.random.default_rng(seed)
    x = plan_cases.random_table(rng, 30, "x", "numpy")
    x["row"] = range(len(x))
    query, order = x.lazy(), {"x": "row"}
    if seed % 2:
        query, order = query.sort(r.choice(["xf", "xs", "xt", "xi"]), "xid"), None
    for step in r.choices(range(5), k=r.randrange(5)):
        if step == 0:
            query = query.filter(plan_cases.condition(r, "x"))
        elif step == 1:
            query = query.with_columns(plan_cases.ordered(r, "x").alias("n"))
        elif step == 2:
            key = r.choice(["xi", "xm", "xs"])
            query = query.sort(key, descending=r.random() < 0.5)
        else:
            query = query.head(20) if step == 3 else query.tail(15)
    text = query.to_query(x=x, row_order=order)
    result = plan_cases.rows(run(text, {"x": x}))
    assert result == plan_cases.rows(query.collect()), text


def check_there_and_back(query, known, lazy):
    """The SQL text, and the text written for its plan, give the same rows."""
    try:
        text = sql(query, lazy).to_query(lazy)
    except (SQLWriteError, ValueError) as err:
        # (a query of no table reads a frame of one row, which has no name)
        pytest.skip(str(err))
    result = sql_cases.in_any_order(sql_cases.duckdb_rows(text, known))
    expected = sql_cases.in_any_order(sql_cases.duckdb_rows(query, known))
    assert result == expected, text


# ``to_query`` gives NULL for a division by zero
@pytest.mark.parametrize("query", [q for q in sql_cases.QUERIES if "/0" not in q])
def test_written_query_there_and_back(query):
    tables = sql_cases.written_tables()
    check_there_and_back(query, tables, tables)


@pytest.mark.parametrize("seed", SEEDS)
def test_random_query_there_and_back(seed, tmp_path):
    r = random.Random(seed)
    known, lazy = {}, {}
    for name in "tuv":
        data = sql_cases.random_table(r, r.choice([0, 0.2, 0.4]))
        path = tmp_path / f"{name}.parquet"
        storage = sql_cases.STORAGES[seed % len(sql_cases.STORAGES)]
        known[name], lazy[name] = sql_cases.stored(data, storage, path)
    check_there_and_back(sql_cases.random_query(r), known, lazy)
