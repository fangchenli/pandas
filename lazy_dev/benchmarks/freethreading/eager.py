"""usage: eager.py TABLES_DIR OUT.json THREADS[,THREADS]

Eager pandas on one build: each operation once on its own (best of several),
then the same call made by N threads at once on frames they share. ``speedup``
is N x (one call alone) / (N calls together): N is perfect, 1 means the calls
took turns."""

import json
import sys

from common import (
    best_of,
    build_name,
    load,
    together,
)
import numpy as np

import pandas as pd

t = load(sys.argv[1])
threads = [int(x) for x in sys.argv[3].split(",")]
li, orders, cust = t["lineitem"].iloc[:2_000_000], t["orders"], t["customer"]
rng = np.random.default_rng(0)
N = 1_000_000
num = pd.DataFrame(rng.random((N, 8)), columns=list("abcdefgh"))
key = pd.DataFrame({"k": rng.integers(0, 100_000, N), "g": rng.integers(0, 50, N),
                    "v": rng.random(N), "w": rng.integers(0, 1000, N)})
dim = pd.DataFrame({"k": rng.permutation(100_000), "x": rng.random(100_000)})
obj = pd.Series([f"id{i}" for i in rng.integers(0, 50_000, 300_000)], dtype=object)
text = orders["o_comment"].iloc[:300_000]
dates = li["l_shipdate"]
nul = key[["g", "w"]].astype("Int64")
small = pd.DataFrame({"a": range(10), "b": np.arange(10.0), "c": list("abcdefghij")})
ptext = pd.Series(pd.date_range("2000", periods=100_000, freq="min").strftime("%Y-%m-%d %H:%M"))
csv = num.iloc[:60_000].to_csv(index=False)
year = pd.Timestamp("1995-01-01")


def q1():
    d = li[li["l_shipdate"] <= pd.Timestamp("1998-09-02")]
    d = d.assign(dp=d["l_extendedprice"] * (1 - d["l_discount"]))
    return d.groupby(["l_returnflag", "l_linestatus"]).agg(
        q=("l_quantity", "sum"), p=("dp", "sum"), m=("l_discount", "mean"))


def q3():
    c = cust[cust["c_mktsegment"] == "BUILDING"][["c_custkey"]]
    o = orders[orders["o_orderdate"] < year]
    l = li[li["l_shipdate"] > year]
    j = c.merge(o, left_on="c_custkey", right_on="o_custkey").merge(
        l, left_on="o_orderkey", right_on="l_orderkey")
    j = j.assign(r=j["l_extendedprice"] * (1 - j["l_discount"]))
    return j.groupby(["l_orderkey", "o_orderdate"], as_index=False)["r"].sum(
        ).nlargest(10, "r")


def small_frames():
    for _ in range(300):
        d = small[small["a"] > 3].copy()
        d["z"] = d["a"] * 2 + d["b"]
        d.sort_values("b").reset_index(drop=True)


def small_groupby():
    for _ in range(100):
        small.groupby("c")["b"].sum()


def scalar_access():
    s = small["b"]
    for i in range(20_000):
        s.iloc[i % 10]


OPS = {
    # numeric work in NumPy / nogil kernels
    "arithmetic (a*b+c)": lambda: num["a"] * num["b"] + num["c"],
    "sum of 8 columns": lambda: num.sum(),
    "filter rows": lambda: num[num["a"] > 0.5],
    "sort_values 1M": lambda: key.sort_values("v"),
    "rolling mean": lambda: key["v"].rolling(50).mean(),
    "groupby sum, int key": lambda: key.groupby("g")["v"].sum(),
    "groupby 100k groups": lambda: key.groupby("k").agg({"v": "sum", "w": "max"}),
    "groupby, nullable Int64": lambda: nul.groupby("g")["w"].sum(),
    "merge 1M x 100k": lambda: key.merge(dim, on="k"),
    "factorize/unique": lambda: key["k"].unique(),
    "pivot_table": lambda: key.pivot_table(index="w", columns="g", values="v"),
    # Python objects
    "object value_counts": lambda: obj.value_counts(),
    "object str.upper": lambda: obj.str.upper(),
    "apply (Python function)": lambda: key["w"].iloc[:300_000].apply(lambda x: x * 2 + 1),
    "groupby.apply (Python)": lambda: key.groupby("w")["v"].apply(lambda s: s.max() - s.min()),
    "iterrows 10k": lambda: [r["v"] for _, r in key.iloc[:10_000].iterrows()],
    # Arrow text and dates
    "str.contains (Arrow)": lambda: text.str.contains("special.*requests"),
    "str.lower (Arrow)": lambda: text.str.lower(),
    "dt.year": lambda: dates.dt.year,
    "to_datetime, text": lambda: pd.to_datetime(ptext),
    # input
    "read_csv 60k x 8": lambda: pd.read_csv(__import__("io").StringIO(csv)),
    # many small operations
    "300 small-frame steps": small_frames,
    "100 small group-bys": small_groupby,
    "20k scalar iloc": scalar_access,
    # whole pipelines
    "TPC-H q1 style": q1,
    "TPC-H q3 style": q3,
}
if __name__ == "__main__":
    res = {"build": build_name(), "one": {}, "together": {}}
    for name, fn in OPS.items():
        res["one"][name] = best_of(fn, 15, budget=1.0)
        for n in threads:
            reps = 5 if res["one"][name] < 150 else 3
            res["together"][f"{n}/{name}"] = min(
                together(lambda i, fn=fn: fn(), n) for _ in range(reps)
            )
    assert build_name() == res["build"], "the GIL came back during the run"
    with open(sys.argv[2], "w") as f:
        json.dump(res, f)
