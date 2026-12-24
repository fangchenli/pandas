"""usage: tpch.py TABLES_DIR OUT.json THREADS[,THREADS] [RUNS]

One build's lazy TPC-H times: one query at a time, best of RUNS, at each
engine thread count. Every result is checked against DuckDB's. JOIN_MORSEL=n
in the environment fixes the join pipelines' morsel size, which otherwise
grows with the thread count to spare the GIL."""

import json
import os
import sys

from common import (
    best_of,
    build_name,
    load,
)

import bench_tpch
import pandas as pd
from pandas.lazy.engine.morsel import jointree

if "JOIN_MORSEL" in os.environ:
    jointree._morsel_rows = lambda: int(os.environ["JOIN_MORSEL"])

data, out = sys.argv[1], sys.argv[2]
threads = [int(x) for x in sys.argv[3].split(",")]
runs = int(sys.argv[4]) if len(sys.argv) > 4 else 7
t = load(data)
res = {"build": build_name(), "times": {}, "bad": {}}
for n in threads:
    pd.set_option("compute.lazy.threads", n)
    for q in sorted(bench_tpch.QUERIES):
        fn = bench_tpch.QUERIES[q][0]
        ok, msg = bench_tpch.validate(
            fn(t).collect(), pd.read_pickle(f"{data}/ref{q}.pkl")
        )
        if not ok:
            res["bad"][q] = msg
        res["times"][f"{n}/q{q}"] = best_of(lambda fn=fn: fn(t).collect(), runs)
assert build_name() == res["build"], "the GIL came back during the run"
with open(out, "w") as f:
    json.dump(res, f)
