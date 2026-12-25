"""The TPC-H exports as PostgreSQL's SQL, run by PostgreSQL, over DECIMAL and DATE columns."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
import bench_tpch as B
import duckdb
import psycopg2
import pandas as pd
from exporter import to_sql

data = Path(sys.argv[1])
con = duckdb.connect()
pg = psycopg2.connect(dbname="tpch", user="root", host="/var/run/postgresql")
pg.autocommit = True
cur = pg.cursor()
for name in B.TABLES:
    con.execute(f"CREATE TABLE {name} AS SELECT * FROM '{data}/{name}.parquet'")
    cols = con.execute(f"DESCRIBE {name}").fetchall()
    cur.execute(f"DROP TABLE IF EXISTS {name}")
    cur.execute(
        f"CREATE TABLE {name} ({', '.join(c[0] + ' ' + c[1].replace('VARCHAR', 'TEXT') for c in cols)})"
    )
    con.execute(f"COPY {name} TO '/tmp/{name}.csv' (HEADER false)")
    with open(f"/tmp/{name}.csv") as f:
        cur.copy_expert(f"COPY {name} FROM STDIN CSV", f)
    key = cols[0][0]
    cur.execute(f"CREATE INDEX ON {name} ({key})")
    cur.execute(f"ANALYZE {name}")
cur.execute("SET statement_timeout = '20s'")
tables = B.load_tables(con)
good = 0
for n in sorted(B.QUERIES):
    q = B.QUERIES[n][0](tables)
    text = to_sql(q, tables, dialect="postgres")
    try:
        cur.execute(text)
        got = pd.DataFrame(cur.fetchall(), columns=[d[0] for d in cur.description])
        want = q.collect()
        for c in got:
            if want[c].dtype.kind in "iuf":
                got[c] = got[c].astype(float)
        ok, why = B.validate(got, want)
        good += ok
        if not ok:
            print(n, why)
    except Exception as e:
        print(n, "ERROR", str(e)[:250])
print(good, "of 22 right on PostgreSQL")
