"""``to_query(dialect="postgres")``, run by PostgreSQL, against ``collect``.

python check_postgres.py tpch DIR       TPC-H over DECIMAL and DATE columns
python check_postgres.py eager DIR      the same, for the queries as eager code
python check_postgres.py random A B     the random plans of the tests, seeds A to B
python check_postgres.py code A B       the random eager programs of the tests

Needs psycopg2 and a server. ``PGDATABASE``, ``PGUSER`` and ``PGHOST`` say which;
the tables are temporary.
"""

from collections import Counter
import io
from pathlib import Path
import random
import re
import sys

import numpy as np
import psycopg2

import pandas as pd
from pandas.lazy import SQLWriteError
from pandas.lazy.capture import CaptureError
from pandas.tests.lazy.capture_cases import sql_of

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
sys.path.insert(0, str(Path(__file__).parents[1] / "capture"))
from queries_tpch import QUERIES as EAGER


def frame(cur):
    return pd.DataFrame(cur.fetchall(), columns=[d[0] for d in cur.description])


def fill(cur, name, types, csv):
    columns = ", ".join(f'"{c}" {t}' for c, t in types.items())
    cur.execute(f"DROP TABLE IF EXISTS {name}")
    cur.execute(f"CREATE TEMP TABLE {name} ({columns})")
    cur.copy_expert(f"COPY {name} FROM STDIN CSV NULL 'NULL'", csv)


def tpch(cur, data, eager):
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
    # it expects far fewer groups than there are in q21, and loops for minutes
    cur.execute("SET enable_nestloop = off")
    cur.execute("SET statement_timeout = '60s'")
    tables, good = bench.load_tables(con), 0
    for n, (make, *_) in sorted(bench.QUERIES.items()):
        query = make(tables)
        if eager:
            # (nation has one row for each name, of which q20 takes the first)
            order = {"nation": "n_nationkey"}
            text = sql_of(
                EAGER[n],
                tables,
                dialect="postgres",
                not_null="data",  # else q5 joins for minutes
                row_order=order,
            )
        else:
            text = query.to_query(tables, dialect="postgres")
        try:
            cur.execute(text)
        except psycopg2.Error as err:
            print(n, "ERROR", str(err)[:250])
            continue
        got, want = frame(cur), query.collect()
        got.columns = want.columns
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
        except (SQLWriteError, CaptureError) as err:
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


def random_code(cur, first, last):
    from pandas.tests.lazy import test_capture_to_query_duckdb as cases

    whole, kinds = "BIGINT", {"g": "TEXT", "v": "DOUBLE PRECISION", "t": "TIMESTAMP"}
    count = Counter()
    for seed in range(first, last):
        rng, ordered = np.random.default_rng(seed), seed % 3 > 0
        df = cases.example(rng)
        tables = {"df": df, "other": cases.other_table(df)}
        for name, table in tables.items():
            csv = io.StringIO(table.to_csv(index=False, header=False, na_rep="NULL"))
            types = {c: kinds.get(c, whole) for c in table}
            fill(cur, name, types | ({"name": "TEXT"} if name == "other" else {}), csv)
        code, text = cases.program(seed, ordered), ""
        order = {"df": "row", "other": "name"} if ordered else None
        try:
            text = cases.write(code, **tables, dialect="postgres", row_order=order)
            cur.execute(text)
        except (SQLWriteError, CaptureError) as err:
            count[f"refused: {str(err).splitlines()[0][:80]}"] += 1
            continue
        except psycopg2.Error as err:
            state = f"ERROR {str(err)[:120]}"
        else:
            try:
                result = code(*tables.values())
            except KeyError:
                continue  # a column for a value that no row has
            except (ValueError, IndexError, TypeError) as err:
                if not re.search(cases.EAGER_RAISES, str(err)):
                    raise
                continue
            if isinstance(result, dict):
                result = pd.DataFrame({k: [v] for k, v in result.items()})
            got = frame(cur)
            want = cases.as_table(result, in_rows="index" in got.columns)
            got = cases.without_unseen_values(got, want)
            same = len(got) == len(want) == 0 or rows_of(got) == rows_of(want)
            state = "same" if same else "WRONG"
        count[state] += 1
        if state != "same" and count[state] == 1:
            print("seed", seed, state, text, sep="\n")
    for state, n in count.most_common():
        print(n, state)


connection = psycopg2.connect("")
connection.autocommit = True
if sys.argv[1] in ("tpch", "eager"):
    tpch(connection.cursor(), Path(sys.argv[2]), sys.argv[1] == "eager")
elif sys.argv[1] == "code":
    random_code(connection.cursor(), int(sys.argv[2]), int(sys.argv[3]))
else:
    random_plans(connection.cursor(), int(sys.argv[2]), int(sys.argv[3]))
