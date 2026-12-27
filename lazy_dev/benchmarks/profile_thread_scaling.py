"""usage: scale.py DATA THREADS[,THREADS..] [q ...]
Per query: best wall and CPU/wall at each thread count; then per-operator
self wall and cores (serial pipelines) at each thread count."""

import collections
import os
import pathlib
import sys
import time
import warnings

warnings.simplefilter("ignore")
sys.path.insert(0, "lazy_dev/benchmarks")
import bench_tpch
import duckdb

import pandas as pd
from pandas.lazy.physical.base import PhysicalPlan
import pandas.lazy.physical.fused
import pandas.lazy.physical.groupby
import pandas.lazy.physical.join
import pandas.lazy.physical.project_filter
import pandas.lazy.physical.reshape
import pandas.lazy.physical.scan.parquet
import pandas.lazy.physical.sort.sort
import pandas.lazy.physical.sort.top_k

data = pathlib.Path(sys.argv[1])
threads = [int(x) for x in sys.argv[2].split(",")]
qs = [int(x) for x in sys.argv[3:]] or list(range(1, 23))
con = duckdb.connect()
for name in bench_tpch.TABLES:
    con.execute(
        f"CREATE TABLE {name} AS SELECT * FROM read_parquet('{data / (name + '.parquet')}')"
    )
t = bench_tpch.load_tables(con)
con.close()
MINW = float(os.environ.get("MINW", "0.010"))
log = []
stack = []
on = [False]


def wrap(cls):
    orig = cls.__dict__.get("execute")
    if orig is None:
        return

    def ex(self, ctx, *a, **k):
        if not on[0]:
            return orig(self, ctx, *a, **k)
        s = time.perf_counter()
        c = time.process_time()
        stack.append([0.0, 0.0])
        try:
            return orig(self, ctx, *a, **k)
        finally:
            w = time.perf_counter() - s
            cp = time.process_time() - c
            child = stack.pop()
            if stack:
                stack[-1][0] += w
                stack[-1][1] += cp
            log.append(
                (cls.__name__.replace("Physical", ""), w - child[0], cp - child[1])
            )

    cls.execute = ex


def subs(c):
    for s in c.__subclasses__():
        yield s
        yield from subs(s)


for c in set(subs(PhysicalPlan)):
    wrap(c)


def run(q):
    return bench_tpch.QUERIES[q][0](t).collect(use_physical_planner=True)


res = {}
for th in threads:
    pd.set_option("compute.lazy.threads", th)
    for q in qs:
        run(q)
        run(q)
        best = None
        for _ in range(3):
            s = time.perf_counter()
            c = time.process_time()
            run(q)
            w = time.perf_counter() - s
            cp = time.process_time() - c
            if best is None or w < best[0]:
                best = (w, cp)
        res[q, th] = best
print("query " + " ".join(f"{'t%d ms/cores' % th:>16s}" for th in threads))
for q in qs:
    print(
        f"q{q:<4d} "
        + " ".join(
            f"{res[q, th][0] * 1e3:9.1f} {res[q, th][1] / res[q, th][0]:5.2f}c"
            for th in threads
        )
    )
print(
    "total "
    + " ".join(f"{sum(res[q, th][0] for q in qs) * 1e3:9.1f}       " for th in threads),
    flush=True,
)
pd.set_option("compute.lazy.concurrent_pipelines", False)
on[0] = True
ops = {}
for th in threads:
    pd.set_option("compute.lazy.threads", th)
    for q in qs:
        run(q)
        best = None
        for _ in range(3):
            log.clear()
            s = time.perf_counter()
            run(q)
            w = time.perf_counter() - s
            if best is None or w < best[0]:
                best = (w, list(log))
        ops[q, th] = best
print("\nserial pipelines; operator self wall ms / cores per thread count")
agg = collections.defaultdict(lambda: collections.defaultdict(lambda: [0.0, 0.0]))
for q in qs:
    print(f"q{q} total " + " ".join(f"{ops[q, th][0] * 1e3:8.1f}" for th in threads))
    n = len(ops[q, threads[0]][1])
    same = all(
        len(ops[q, th][1]) == n
        and [x[0] for x in ops[q, th][1]] == [x[0] for x in ops[q, threads[0]][1]]
        for th in threads
    )
    for th in threads:
        for name, w, c in ops[q, th][1]:
            agg[name][th][0] += w
            agg[name][th][1] += c
    if same:
        for i in range(n):
            if max(ops[q, th][1][i][1] for th in threads) > MINW:
                print(
                    f"   {ops[q, threads[0]][1][i][0]:22s} "
                    + " ".join(
                        f"{ops[q, th][1][i][1] * 1e3:7.1f} {ops[q, th][1][i][2] / max(ops[q, th][1][i][1], 1e-9):5.2f}c"
                        for th in threads
                    )
                )
    else:
        for th in threads:
            for name, w, c in ops[q, th][1]:
                if w > MINW:
                    print(f"   t{th} {name:22s} {w * 1e3:7.1f} {c / w:5.2f}c")
print("\nby operator")
for name, d in sorted(agg.items(), key=lambda x: -x[1][threads[0]][0])[:16]:
    print(
        f"{name:24s} "
        + " ".join(
            f"{d[th][0] * 1e3:8.0f} {d[th][1] / max(d[th][0], 1e-9):5.2f}c"
            for th in threads
        )
    )
