"""TPC-H plans written by hand, exported and run by DuckDB (and other dialects parsed).

python check_tpch.py DIR [raw|optimized] [--show N]
"""

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
import bench_tpch as B
import duckdb
from exporter import CannotExport, to_sql

data, which = Path(sys.argv[1]), sys.argv[2]
show = [int(a) for a in sys.argv[3:]]
con = duckdb.connect()
for name in B.TABLES:
    con.execute(f"CREATE TABLE {name} AS SELECT * FROM '{data}/{name}.parquet'")
tables = B.load_tables(con)
mem = duckdb.connect()
for name, df in tables.items():
    mem.register(name, df)
notes, good = Counter(), 0
for n in sorted(B.QUERIES):
    query = B.QUERIES[n][0](tables)
    try:
        own = Counter()
        text = to_sql(query, tables, optimized=which == "optimized", notes=own)
        notes.update(own)
        want = query.collect()
        a = B.validate(mem.execute(text).df(), want)
        b = B.validate(con.execute(text).df(), want)  # DECIMAL and DATE columns
        good += a[0]
        print(
            f"q{n}: {a} | own types {b} | {len(text.splitlines())} lines, {own['CTEs']} CTEs"
        )
    except CannotExport as err:
        print(f"q{n}: cannot: {err}")
    except Exception as err:
        print(f"q{n}: ERROR {type(err).__name__}: {str(err)[:300]}")
    if n in show:
        print(text)
print(good, "right", dict(notes))
