"""SQL -> lazy plan (pandas.lazy.sql) -> SQL, against DuckDB's answer for the first text."""

import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
import duckdb
import pandas as pd
from bench_tpcds import rounded
from pandas.lazy import SQLWriteError
from pandas.lazy import sql
from pandas.tests.lazy.sql_cases import cell, in_any_order

data = Path(sys.argv[1])
chosen = sys.argv[2:]
known = os.environ.get("NOT_NULL") or None  # "data", or unset
con = duckdb.connect()
tables = {}
for path in sorted(data.glob("*.parquet")):
    con.execute(f"CREATE TABLE {path.stem} AS SELECT * FROM '{path}'")
    tables[path.stem] = pd.read_parquet(path)
queries = json.loads((data / "queries.json").read_text())
why = Counter()
rows = lambda q: [rounded(map(cell, r)) for r in con.execute(q).fetchall()]
for n in chosen or queries:
    try:
        plan = sql(queries[n], tables)
        text = plan.to_query(tables, not_null=known)
        if chosen:
            print(text)
        got, want = rows(text), rows(queries[n])
        state = (
            "right"
            if in_any_order(got) == in_any_order(want)
            else f"WRONG {len(got)}/{len(want)}"
        )
        if state != "right" and chosen:
            print(got[:3], want[:3])
    except SQLWriteError as err:
        state = f"cannot: {err}"
    except Exception as err:
        state = f"ERROR {type(err).__name__}: {str(err)[:260]}"
    why[state.split("(extra")[0][:110]] += 1
    if state != "right":
        print(n, state)
for k, v in why.most_common():
    print(v, k)
