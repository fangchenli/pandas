"""usage: tpch_users.py TABLES_DIR OUT.json USERS[,USERS] ENGINE_THREADS[,..]

Many callers at once: USERS Python threads each run all 22 lazy queries over
the same frames (each starting at another query). Reports queries a second,
best of 3, and checks every result against the one-caller result."""

import json
import sys

from common import (
    build_name,
    load,
    together,
)

import bench_tpch
import pandas as pd
import pandas.testing as tm

t = load(sys.argv[1])
queries = [bench_tpch.QUERIES[q][0] for q in sorted(bench_tpch.QUERIES)]
expected = [fn(t).collect() for fn in queries]
res = {"build": build_name(), "qps": {}}


def user(i):
    n = len(queries)
    for k in range(n):
        j = (k + i * 5) % n
        got = queries[j](t).collect()
        tm.assert_frame_equal(got, expected[j], rtol=1e-9)


for engine in [int(x) for x in sys.argv[4].split(",")]:
    pd.set_option("compute.lazy.threads", engine)
    for users in [int(x) for x in sys.argv[3].split(",")]:
        ms = min(together(user, users) for _ in range(3))
        res["qps"][f"{users}u/{engine}t"] = users * len(queries) / ms * 1000
with open(sys.argv[2], "w") as f:
    json.dump(res, f)
