"""usage: contention.py [THREADS]

Why some calls do not scale on the free-threaded build: the same call made by
N threads on one shared object against N threads each on data of its own, made
in that thread. Prints N x alone / together (N is perfect)."""

import sys
import threading
import time

from common import build_name
import numpy as np

import pandas as pd

n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
SIZE = 200_000


def strings():
    return pd.Series([f"id{i}" for i in range(SIZE)], dtype=object)


def dates():
    return pd.Series(
        [f"2020-01-{i % 28 + 1:02d} 0{i % 10}:15" for i in range(SIZE // 2)]
    )


def iso():
    return dates().astype(object)


def small():
    return pd.DataFrame({"a": np.arange(10), "b": np.arange(10.0)})


def read(s):
    c = s["b"]
    for i in range(10_000):
        c.iloc[i % 10]


def steps(d):
    for _ in range(150):
        e = d[d["a"] > 3].copy()
        e["z"] = e["a"] * 2 + e["b"]


CASES = {
    "object str.upper": (strings, lambda s: s.str.upper()),
    "object value_counts": (strings, lambda s: s.value_counts()),
    "object ==": (strings, lambda s: s == "id7"),
    "to_datetime, format": (dates, lambda s: pd.to_datetime(s, format="%Y-%m-%d %H:%M", cache=False)),
    "to_datetime, object": (iso, lambda s: pd.to_datetime(s, format="%Y-%m-%d %H:%M", cache=False)),
    "to_datetime, strptime": (dates, lambda s: pd.to_datetime(s, format="%Y-%m-%d 0%H:%M".replace("0%H", "%H"), exact=False, cache=False)),
    "20k scalar iloc": (small, read),
    "small-frame steps": (small, steps),
}


def rate(make, fn, threads, shared):
    best = 1e9
    one = make() if shared else None
    for _ in range(3):
        gate = threading.Barrier(threads + 1)
        done = []

        def work():
            mine = one if shared else make()
            gate.wait()
            s = time.perf_counter()
            fn(mine)
            done.append((s, time.perf_counter()))

        ts = [threading.Thread(target=work) for _ in range(threads)]
        for t in ts:
            t.start()
        gate.wait()
        for t in ts:
            t.join()
        best = min(best, max(e for _, e in done) - min(s for s, _ in done))
    return best


print(build_name(), "threads", n)
for name, (make, fn) in CASES.items():
    alone = rate(make, fn, 1, False)
    print(
        f"{name:24} alone {alone * 1000:7.1f} ms   shared {n * alone / rate(make, fn, n, True):5.2f}"
        f"   own data {n * alone / rate(make, fn, n, False):5.2f}"
    )
