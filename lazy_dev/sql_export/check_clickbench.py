"""The ClickBench plans written by hand, as SQL, run by DuckDB."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
import bench_clickbench as C
import duckdb
from pandas.lazy import SQLWriteError

path = C.normalized_parquet(Path(sys.argv[1]), 1)
known = os.environ.get("NOT_NULL") or None  # "data", or unset
con = duckdb.connect()
con.execute(f"create table hits as select * from read_parquet('{path}') limit 300000")
h = con.execute("select * from hits").df()
good = 0
for n, f in C.LAZY_PANDAS.items():
    q = f(h.lazy())
    try:
        text = q.to_query(hits=h, not_null=known)
        got = con.execute(text).df()
        ok = C.matches(C.CHECKS[n], got, q.collect())
        good += ok
        if not ok:
            print(n, "WRONG\n", text)
    except SQLWriteError as e:
        print(n, "cannot:", e)
    except Exception as e:
        print(n, "ERROR", str(e)[:300])
print(good, "of", len(C.LAZY_PANDAS), "right")
