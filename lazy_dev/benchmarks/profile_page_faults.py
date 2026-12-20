"""Where a query takes its page faults.

usage: profile_page_faults.py DATA THREADS q...   (env REP, TOP, DEPTH)

DATA is a directory of TPC-H parquet files or a pickle of the tables. A
sampler reads each thread's minor-fault count and charges the faults since
the last sample to the Python frame the thread is in.
"""

import collections
import os
import pathlib
import sys
import threading
import time
import warnings

warnings.simplefilter("ignore")
sys.path.insert(0, "lazy_dev/benchmarks")
import bench_tpch

import pandas as pd

data = sys.argv[1]
th = int(sys.argv[2])
qs = [int(x) for x in sys.argv[3:]]
if data.endswith(".pkl"):
    import pickle

    t = pickle.load(open(data, "rb"))
else:
    import duckdb

    con = duckdb.connect()
    d = pathlib.Path(data)
    for name in bench_tpch.TABLES:
        con.execute(
            f"CREATE TABLE {name} AS SELECT * FROM "
            f"read_parquet('{d / (name + '.parquet')}')"
        )
    t = bench_tpch.load_tables(con)
    con.close()
pd.set_option("compute.lazy.threads", th)
REP = int(os.environ.get("REP", "10"))
TOP = int(os.environ.get("TOP", "14"))
DEPTH = int(os.environ.get("DEPTH", "4"))
sys.setswitchinterval(0.0002)
stop = False
active = False
where = collections.Counter()
last: dict = {}


def loc(fr):
    out = []
    while fr is not None and len(out) < DEPTH:
        fn = fr.f_code.co_filename
        if "pandas/lazy" in fn or not out:
            out.append(f"{os.path.basename(fn)}:{fr.f_code.co_name}:{fr.f_lineno}")
        fr = fr.f_back
    return " < ".join(out)


def sampler():
    me = threading.get_native_id()
    pid = os.getpid()
    while not stop:
        time.sleep(0.0003)
        if not active:
            last.clear()
            continue
        frames = sys._current_frames()
        ids = {x.native_id: x.ident for x in threading.enumerate()}
        for tid in os.listdir(f"/proc/{pid}/task"):
            if int(tid) == me:
                continue
            try:
                s = open(f"/proc/{pid}/task/{tid}/stat").read()
            except OSError:
                continue
            flt = int(s[s.rindex(")") + 2 :].split()[7])
            before = last.get(tid)
            last[tid] = flt
            if before is None or flt == before:
                continue
            fr = frames.get(ids.get(int(tid)))
            where[loc(fr) if fr is not None else "(non-python thread)"] += flt - before


threading.Thread(target=sampler, daemon=True).start()
for q in qs:
    f = bench_tpch.QUERIES[q][0]
    for _ in range(3):
        f(t).collect(use_physical_planner=True)
    where.clear()
    active = True
    time.sleep(0.005)
    a = os.times()
    t0 = time.perf_counter()
    for _ in range(REP):
        f(t).collect(use_physical_planner=True)
    wall = (time.perf_counter() - t0) / REP * 1e3
    b = os.times()
    active = False
    time.sleep(0.01)
    total = sum(where.values())
    print(
        f"q{q} {wall:.1f} ms; user {(b.user - a.user) / REP * 1e3:.0f} ms, "
        f"system {(b.system - a.system) / REP * 1e3:.0f} ms, "
        f"{total / REP:.0f} faults per run"
    )
    for k, v in where.most_common(TOP):
        print(f"   {v / REP:8.0f}  {k}")
stop = True
