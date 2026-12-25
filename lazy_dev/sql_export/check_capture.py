"""TPC-H as eager pandas code: which queries does capture run, and do they export?

Each time captured code needs a result, the plan it runs is exported too, and the
SQL's answer (over the source tables only) is compared with that result.
"""

import sys
from pathlib import Path

for d in ("benchmarks", "capture"):
    sys.path.insert(0, str(Path(__file__).parents[1] / d))
import bench_tpch as B
import duckdb
import queries_tpch
from exporter import CannotExport, to_sql

from pandas.lazy.capture import capture, rows, running

data, show = Path(sys.argv[1]), [int(a) for a in sys.argv[2:]]
con = duckdb.connect()
for name in B.TABLES:
    con.execute(f"CREATE TABLE {name} AS SELECT * FROM '{data}/{name}.parquet'")
tables = B.load_tables(con)
mem = duckdb.connect()
for name, df in tables.items():
    mem.register(name, df)

ran = []
real = running.run


def spy(query, *, of=None):
    out = real(query, of=of)
    ran.append((query, out))
    return out


rows.run = spy

one, whole, total = 0, 0, 0
for n, f in queries_tpch.QUERIES.items():
    ran.clear()
    g = capture(f)
    result = g(tables)
    falls = [e for e in g.last_capture.events if e[0] == "fallback"]
    states = []
    for query, out in ran:
        try:
            text = to_sql(query, tables)
            ok, why = B.validate(
                mem.execute(text).df(),
                out[[c for c in out if not c.startswith("__capture")]],
            )
            states.append("ok" if ok else f"WRONG {why}")
        except CannotExport as err:
            states.append(f"cannot: {err}")
        except Exception as err:
            states.append(f"ERROR {type(err).__name__}: {str(err)[:200]}")
        if n in show:
            print(text)
    one += len(ran) == 1
    whole += len(ran) == 1 and states == ["ok"]
    print(f"q{n}: {len(ran)} queries, eager steps {[e[1] for e in falls]}: {states}")
print(one, "ran as one query;", whole, "of those exported right")
