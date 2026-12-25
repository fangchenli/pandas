"""``to_query(dialect="postgres")``, run by PostgreSQL, against ``collect``.

python check_postgres.py tpch DIR       TPC-H over DECIMAL and DATE columns
python check_postgres.py random A B     the random plans of the tests, seeds A to B

Needs psycopg2 and a server. ``PGDATABASE``, ``PGUSER`` and ``PGHOST`` say which;
the tables are temporary.
"""

from collections import Counter
import io
from pathlib import Path
import random
import sys

import numpy as np
import psycopg2

import pandas as pd
from pandas.lazy import SQLWriteError

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))


def frame(cur):
    return pd.DataFrame(cur.fetchall(), columns=[d[0] for d in cur.description])


def fill(cur, name, types, csv):
    columns = ", ".join(f'"{c}" {t}' for c, t in types.items())
    cur.execute(f"DROP TABLE IF EXISTS {name}")
    cur.execute(f"CREATE TEMP TABLE {name} ({columns})")
    cur.copy_expert(f"COPY {name} FROM STDIN CSV NULL 'NULL'", csv)


def tpch(cur, data):
    import bench_tpch as bench
    import duckdb

    con = duckdb.connect()
    for name in bench.TABLES:
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM '{data}/{name}.parquet'")
        described = con.execute(f"DESCRIBE {name}").fetchall()
        types = {c[0]: c[1].replace("VARCHAR", "TEXT") for c in described}
        con.execute(f"COPY {name} TO '/tmp/{name}.csv' (HEADER false, NULLSTR 'NULL')")
        with open(f"/tmp/{name}.csv") as csv:
            fill(cur, name, types, csv)
        cur.execute(f"CREATE INDEX ON {name} ({next(iter(types))})")
        cur.execute(f"ANALYZE {name}")
    cur.execute("SET statement_timeout = '20s'")
    tables, good = bench.load_tables(con), 0
    for n, (make, *_) in sorted(bench.QUERIES.items()):
        query = make(tables)
        try:
            cur.execute(query.to_query(tables, dialect="postgres"))
        except psycopg2.Error as err:
            print(n, "ERROR", str(err)[:250])
            continue
        got, want = frame(cur), query.collect()
        for c in got:
            if want[c].dtype.kind in "iuf":
                got[c] = got[c].astype(float)
        ok, why = bench.validate(got, want)
        good += ok
        if not ok:
            print(n, why)
    print(good, "of 22 right on PostgreSQL")


def rows_of(df):
    from pandas.tests.lazy.plan_cases import rows

    return sorted(rows(df))


def random_plans(cur, first, last):
    from pandas.tests.lazy import plan_cases

    kinds = ["INT", "BIGINT", "DOUBLE PRECISION", "TEXT", "BIGINT", "TIMESTAMP"]
    count = Counter()
    for seed in range(first, last):
        r, rng = random.Random(seed), np.random.default_rng(seed)
        storage, tables = plan_cases.STORAGES[seed % 3], {}
        for name, n in (("x", 30), ("y", 20)):
            df = plan_cases.random_table(rng, n, name, storage)
            csv = io.StringIO(df.to_csv(index=False, header=False, na_rep="NULL"))
            types = dict(zip(df.columns, [*kinds, "BOOLEAN"], strict=True))
            fill(cur, name, types, csv)
            tables[name] = df
        query = plan_cases.random_plan(r, tables["x"], tables["y"])
        text = ""
        try:
            text = query.to_query(tables, dialect="postgres")
            cur.execute(text)
        except SQLWriteError as err:
            count[f"refused: {str(err)[:60]}"] += 1
            continue
        except psycopg2.Error as err:
            state = f"ERROR {str(err)[:120]}"
        else:
            same = rows_of(frame(cur)) == rows_of(query.collect())
            state = "same" if same else "WRONG"
        count[state] += 1
        if state != "same" and count[state] == 1:
            print("seed", seed, storage, state, text, sep="\n")
    for state, n in count.most_common():
        print(n, state)


connection = psycopg2.connect("")
connection.autocommit = True
if sys.argv[1] == "tpch":
    tpch(connection.cursor(), Path(sys.argv[2]))
else:
    random_plans(connection.cursor(), int(sys.argv[2]), int(sys.argv[3]))
