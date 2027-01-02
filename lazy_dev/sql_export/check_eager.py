"""Eager pandas code, made one query by ``capture``, exported and run by DuckDB.

python check_eager.py tpch DIR [N ...]        the TPC-H queries as eager code
python check_eager.py scripts [NAME ...]      the typical scripts: which can be written

The text of the queries that are named is printed.
"""

from collections import Counter
from pathlib import Path
import sys
import warnings

import duckdb

import pandas as pd
import pandas._testing as tm
from pandas.lazy import SQLWriteError
from pandas.lazy.capture import CaptureError
from pandas.tests.lazy.capture_cases import sql_of

here = Path(__file__).parents[1]
sys.path[:0] = [str(here / "benchmarks"), str(here / "capture")]


# for the scripts that make columns of values
_STATUS = ["open", "paid", "void"]
_CITIES = ["London", "Oslo", "Paris"]
COLUMN_VALUES = {
    "monthly_sales": {"category": ["books", "food", "garden", "toys"]},
    "sales_pivot": {"status": _STATUS},
    "by_hour": {"weekend": [False, True]},
    "year_over_year": {"year": [2023, 2024]},
    "features": {
        "job": ["clerk", "driver", "nurse", "other", "teacher"],
        "city": _CITIES,
    },
    "funnel": {"page": ["cart", "home", "item", "pay"]},
    "cross": {"city": _CITIES},
}
# (an order that comes twice is there with the same values)
ROW_ORDER = {
    "clean_orders": {"orders": "order_id"},
    "monthly_sales": {"orders": "order_id"},
    "gaps": {"sensors": ["sensor", "time"]},
    "row_by_row": {"people": ["joined", "income"]},
    "best_rows": {"people": ["joined", "income"]},
}


def as_table(result, in_rows=False):
    if not isinstance(result, (pd.DataFrame, pd.Series)):
        return pd.DataFrame({"value": [result]})
    if isinstance(result, pd.Series):
        labelled = result.index.names == [None] and result.index.dtype == "str"
        if labelled and not in_rows:
            return pd.DataFrame([result.to_dict()])  # a row of totals
        result = result.to_frame("value" if result.name is None else result.name)
    # (the rows of a table of totals have names)
    if result.index.names != [None] or result.index.dtype == "str":
        return result.reset_index()
    return result.reset_index(drop=True)


def tpch(data, shown):
    import bench_tpch
    import queries_tpch

    files = duckdb.connect()
    for name in bench_tpch.TABLES:
        path = f"{data}/{name}.parquet"
        files.execute(f"CREATE TABLE {name} AS SELECT * FROM '{path}'")
    tables, good = bench_tpch.load_tables(files), 0
    con = duckdb.connect()
    for name, df in tables.items():
        con.register(name, df)
    for n, func in sorted(queries_tpch.QUERIES.items()):
        # (nation has one row for each name, of which q20 takes the first)
        text = sql_of(func, tables, row_order={"nation": "n_nationkey"})
        want = as_table(func(tables))
        results = [con.execute(text).df(), files.execute(text).df()]
        for got in results:
            got.columns = want.columns
        checks = [bench_tpch.validate(got, want) for got in results]
        good += all(ok for ok, _ in checks)
        print(f"q{n}: {checks[0]}, over DECIMAL and DATE {checks[1]}")
        if str(n) in shown:
            print(*text, sep="\n\n")
    print(good, "right")


def compare(got, result):
    if isinstance(result, pd.Series) and [*result.index] == [*got.columns]:
        want = pd.DataFrame([result.to_dict()])  # totals are one row
    else:
        want = as_table(result, in_rows="index" in got.columns)
    by = list(want.columns)
    got.columns = want.columns = by
    for name, dtype in want.dtypes.items():
        if isinstance(dtype, pd.CategoricalDtype):
            want[name] = want[name].astype("str")
    tm.assert_frame_equal(
        got.sort_values(by, ignore_index=True),
        want.sort_values(by, ignore_index=True),
        check_dtype=False,
    )


def scripts(shown):
    import typical_scripts

    warnings.simplefilter("ignore")
    data = typical_scripts.make_data(20_000)
    tables = {k: v.reset_index(drop=True) for k, v in data.items()}
    con, count = duckdb.connect(), Counter()
    for name, df in tables.items():
        con.register(name, df)
    for func in typical_scripts.SCRIPTS:
        try:
            text = sql_of(
                func,
                pd,
                tables,
                row_order=ROW_ORDER.get(func.__name__),
                column_values=COLUMN_VALUES.get(func.__name__),
            )
        except (SQLWriteError, CaptureError) as err:
            print(f"{func.__name__}: refused, {err}")
            count["refused"] += 1
            continue
        results = func(pd, tables)
        if not isinstance(text, list):
            text, results = [text], [results]
        for query, result in zip(text, results, strict=True):
            compare(con.execute(query).df(), result)
        print(f"{func.__name__}: right")
        count["right"] += 1
        if func.__name__ in shown:
            print(*text, sep="\n\n")
    print(dict(count))


if sys.argv[1] == "tpch":
    tpch(sys.argv[2], sys.argv[3:])
else:
    scripts(sys.argv[2:])
