"""usage: serialwhere.py DATA THREADS q...  ; env REP, TOP, DEPTH
Samples which threads are on a CPU; reports wall share by number of running
threads and where the code is when at most LOW threads run."""

import sys
import warnings
import time
import collections
import os
import pathlib
import threading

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
            f"CREATE TABLE {name} AS SELECT * FROM read_parquet('{d / (name + '.parquet')}')"
        )
    t = bench_tpch.load_tables(con)
    con.close()
pd.set_option("compute.lazy.threads", th)
REP = int(os.environ.get("REP", 30))
TOP = int(os.environ.get("TOP", 12))
DEPTH = int(os.environ.get("DEPTH", 3))
LOW = int(os.environ.get("LOW", 1))
sys.setswitchinterval(0.0002)
stop = False
active = False
hist = collections.Counter()
where = collections.Counter()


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
            continue
        run = []
        for tid in os.listdir(f"/proc/{pid}/task"):
            if int(tid) == me:
                continue
            try:
                s = open(f"/proc/{pid}/task/{tid}/stat").read()
            except OSError:
                continue
            if s[s.rindex(")") + 2] == "R":
                run.append(int(tid))
        hist[min(len(run), th)] += 1
        if len(run) <= LOW:
            frames = sys._current_frames()
            ids = {x.native_id: x.ident for x in threading.enumerate()}
            if not run:
                where["(nothing running)"] += 1
            for tid in run:
                fr = frames.get(ids.get(tid))
                where[loc(fr) if fr is not None else "(non-python thread)"] += 1


s = threading.Thread(target=sampler, daemon=True)
s.start()
for q in qs:
    f = bench_tpch.QUERIES[q][0]
    for _ in range(3):
        f(t).collect(use_physical_planner=True)
    hist.clear()
    where.clear()
    active = True
    t0 = time.perf_counter()
    for _ in range(REP):
        f(t).collect(use_physical_planner=True)
    wall = (time.perf_counter() - t0) / REP * 1e3
    active = False
    time.sleep(0.01)
    n = sum(hist.values())
    print(
        f"q{q} {wall:.1f} ms; running threads share: "
        + " ".join(f"{k}:{hist[k] / n * 100:.0f}%" for k in sorted(hist))
    )
    for k, v in where.most_common(TOP):
        print(f"   {v / n * wall:6.1f} ms  {k}")
stop = True
