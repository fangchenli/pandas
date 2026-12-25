"""TPC-H plans written by hand, exported and run by DuckDB (and other dialects parsed).

python check_tpch.py DIR [N ...]   (prints the text of query N)
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
import bench_tpch as B
import duckdb
from pandas.lazy import SQLWriteError

data, show = Path(sys.argv[1]), [int(a) for a in sys.argv[2:]]
known = os.environ.get("NOT_NULL") or None  # "data", or unset
con = duckdb.connect()
for name in B.TABLES:
    con.execute(f"CREATE TABLE {name} AS SELECT * FROM '{data}/{name}.parquet'")
tables = B.load_tables(con)
mem = duckdb.connect()
for name, df in tables.items():
    mem.register(name, df)
good = 0
for n in sorted(B.QUERIES):
    query = B.QUERIES[n][0](tables)
    try:
        text = query.to_query(tables, not_null=known)
        want = query.collect()
        a = B.validate(mem.execute(text).df(), want)
        b = B.validate(con.execute(text).df(), want)  # DECIMAL and DATE columns
        good += a[0]
        print(
            f"q{n}: {a} | own types {b} | {len(text.splitlines())} lines, {text.count(' AS (')} CTEs"
        )
    except SQLWriteError as err:
        print(f"q{n}: cannot: {err}")
    except Exception as err:
        print(f"q{n}: ERROR {type(err).__name__}: {str(err)[:300]}")
    if n in show:
        print(text)
print(good, "right")
